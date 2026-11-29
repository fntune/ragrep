import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from .types import (
    AskRequest, Evidence, Feedback, OperationEvent, PublishedPage, RecordBatch,
    ResultPage, SearchRequest, SettingsDocument, SettingsUpdate, Source,
    SourceConfiguration, SourceList, WriteReceipt,
)


class ServiceError(Exception):
    def __init__(self, code: str, message: str, status: int, retry_after_ms: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after_ms = retry_after_ms


def segment(value: str) -> str:
    return quote(value, safe="")


class KnowledgeClient:
    """Async client. Mutations are never retried implicitly; reuse idempotency keys.

    An injected httpx client is caller-owned and must not follow redirects.
    Closing an Ask iterator or cancelling its task cancels the known operation.
    """

    def __init__(self, base_url: str, token: str, *, client: httpx.AsyncClient | None = None):
        url = urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("base_url must be an HTTP(S) service address without credentials, query, or fragment")
        if not token:
            raise ValueError("A service bearer token is required")
        self._base_url = base_url.rstrip("/")
        self._headers = {"authorization": f"Bearer {token}", "accept": "application/json, text/event-stream"}
        self._owned = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10), follow_redirects=False)

    async def __aenter__(self) -> "KnowledgeClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owned:
            await self._client.aclose()

    @staticmethod
    async def _check(response: httpx.Response) -> None:
        if response.is_success:
            return
        await response.aread()
        try:
            error = response.json().get("error", {})
            if not isinstance(error, dict):
                error = {}
        except (ValueError, AttributeError):
            error = {}
        raise ServiceError(error.get("code", "serviceUnavailable"),
                           error.get("message", f"Service returned HTTP {response.status_code}"),
                           response.status_code, error.get("retryAfterMs"))

    async def _json(self, method: str, path: str, body: Any = None) -> Any:
        try:
            response = await self._client.request(method, self._base_url + path,
                                                  headers=self._headers, json=body, follow_redirects=False)
        except httpx.RequestError as error:
            raise ServiceError("serviceUnavailable", "Knowledge service unavailable", 0) from error
        await self._check(response)
        if response.status_code == 204:
            return None
        try:
            return response.json()
        except ValueError as error:
            raise ServiceError("invalidResponse", "Invalid knowledge service response", response.status_code) from error

    async def search(self, request: SearchRequest) -> ResultPage:
        return await self._json("POST", "/v1/search", request)

    async def page(self, cursor: str) -> ResultPage:
        return await self._json("GET", f"/v1/pages?cursor={segment(cursor)}")

    async def evidence(self, evidence_id: str) -> Evidence:
        return await self._json("GET", f"/v1/evidence/{segment(evidence_id)}")

    async def sources(self) -> SourceList:
        return await self._json("GET", "/v1/sources")

    async def source(self, source_id: str) -> Source:
        return await self._json("GET", f"/v1/sources/{segment(source_id)}")

    async def configure_source(self, source: SourceConfiguration) -> Source:
        return await self._json("PUT", f"/v1/sources/{segment(source['id'])}", source)

    async def record(self, source_id: str, external_id: str) -> ResultPage:
        # URL parsing drops "." and ".." path segments, so the ID goes as base64url.
        encoded = base64.urlsafe_b64encode(external_id.encode()).rstrip(b"=").decode()
        return await self._json("GET", f"/v1/records/{segment(source_id)}/{encoded}")

    async def set_source_enabled(self, source_id: str, enabled: bool) -> Source:
        return await self._json("PUT", f"/v1/sources/{segment(source_id)}/enabled", {"enabled": enabled})

    async def sync_source(self, source_id: str) -> Any:
        return await self._json("POST", f"/v1/sources/{segment(source_id)}/sync", {})

    async def remove_source(self, source_id: str) -> Any:
        return await self._json("DELETE", f"/v1/sources/{segment(source_id)}")

    async def write_records(self, batch: RecordBatch) -> WriteReceipt:
        return await self._json("POST", "/v1/records", batch)

    async def readiness(self, source_id: str) -> dict[str, Any]:
        return await self._json("GET", f"/v1/readiness/{segment(source_id)}")

    async def published(self, source_id: str, cursor: str | None = None) -> PublishedPage:
        query = "" if cursor is None else f"?cursor={segment(cursor)}"
        return await self._json("GET", f"/v1/published/{segment(source_id)}{query}")

    async def feedback(self, feedback: Feedback) -> Any:
        return await self._json("POST", "/v1/feedback", feedback)

    async def reset_feedback(self) -> Any:
        return await self._json("DELETE", "/v1/feedback")

    async def settings(self) -> SettingsDocument:
        return await self._json("GET", "/v1/settings")

    async def capabilities(self) -> dict[str, Any]:
        return await self._json("GET", "/v1/capabilities")

    async def configure_settings(self, settings: SettingsUpdate) -> SettingsDocument:
        return await self._json("PUT", "/v1/settings", settings)

    async def cancel(self, operation_id: str) -> Any:
        return await self._json("POST", f"/v1/operations/{segment(operation_id)}/cancel", {})

    async def ask(self, request: AskRequest) -> AsyncIterator[OperationEvent]:
        operation_id: str | None = None
        completed = False
        try:
            async with self._client.stream("POST", self._base_url + "/v1/ask", json=request,
                                           headers=self._headers, follow_redirects=False) as response:
                await self._check(response)
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    raise ServiceError("invalidResponse", "Expected an Ask event stream", response.status_code)
                lines: list[str] = []
                size = 0
                async for line in response.aiter_lines():
                    size += len(line)
                    if size > 2_000_000:
                        raise ServiceError("invalidResponse", "Ask event exceeds size limit", 200)
                    if line:
                        if line.startswith("data:"):
                            lines.append(line[5:].removeprefix(" "))
                        continue
                    data, lines, size = "\n".join(lines), [], 0
                    if not data:
                        continue
                    try:
                        event = json.loads(data)
                    except ValueError as error:
                        raise ServiceError("invalidResponse", "Malformed Ask event", 200) from error
                    if not isinstance(event, dict) or not isinstance(event.get("operationId"), str) or not isinstance(event.get("sequence"), int) or not isinstance(event.get("type"), str):
                        raise ServiceError("invalidResponse", "Malformed Ask event", 200)
                    operation_id = event["operationId"]
                    completed = event["type"] == "completed"
                    yield event
                    if completed:
                        return
                raise ServiceError("streamInterrupted", "Ask stream ended before completion", 200)
        except httpx.RequestError as error:
            raise ServiceError("streamInterrupted" if operation_id else "serviceUnavailable",
                               "Ask stream interrupted" if operation_id else "Knowledge service unavailable", 0) from error
        finally:
            if operation_id and not completed:
                try:
                    await asyncio.shield(self.cancel(operation_id))
                except (Exception, asyncio.CancelledError):
                    pass
