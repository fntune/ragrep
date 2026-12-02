import json
import tomllib
import unittest
from contextlib import aclosing
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator, ValidationError

import ragrep_client
from ragrep_client import KnowledgeClient, ServiceError


class Chunks(httpx.AsyncByteStream):
    def __init__(self, events):
        self.body = "".join(f"data: {json.dumps(event, ensure_ascii=False)}\r\n\r\n" for event in events).encode()

    async def __aiter__(self):
        for byte in self.body:
            yield bytes([byte])


def event(kind, sequence, data=None):
    return {"operationId": "op", "sequence": sequence, "type": kind, "data": data or {}}


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def test_package_version_matches_pyproject(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        meta = tomllib.loads(pyproject.read_text())
        self.assertEqual(ragrep_client.__version__, meta["project"]["version"])
        self.assertNotIn("__version__", ragrep_client.__all__)

    async def test_shared_contract_fixtures(self):
        repo = Path(__file__).resolve().parents[3]
        fixture = json.loads((repo / "rust/tests/fixtures/knowledge-service-v1.json").read_text())
        schema = json.loads((repo / "docs/contracts/knowledge-service-v1.schema.json").read_text())
        self.assertEqual(fixture["protocolVersion"], 1)
        for case in fixture["cases"]:
            Draft202012Validator({**schema, "$ref": f"#/$defs/{case['schema']}"}).validate(case["value"])
        expected = next(case["value"] for case in fixture["cases"] if case["name"] == "resultPage")
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=expected))) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            result = await client.search({"query": "question"})
            self.assertEqual(result, expected)
            self.assertEqual(result["latencyMs"], 24.75)
            self.assertEqual(result["results"][0]["latencyMs"], 12.5)
            self.assertEqual(await client.page("snapshot-cursor"), expected)
        legacy = next(case["value"] for case in fixture["cases"] if case["name"] == "resultPageWithoutLatency")
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=legacy))) as transport:
            result = await KnowledgeClient("http://localhost:1234", "t", client=transport).search({"query": "question"})
            self.assertNotIn("latencyMs", result)
            self.assertNotIn("latencyMs", result["results"][0])
        validate_page = Draft202012Validator({**schema, "$ref": "#/$defs/ResultPage"})
        for invalid in (-1, "24.75", None):
            with self.assertRaises(ValidationError):
                validate_page.validate({**expected, "latencyMs": invalid})
            with self.assertRaises(ValidationError):
                validate_page.validate({**expected, "results": [{**expected["results"][0], "latencyMs": invalid}]})

    async def test_search_scope_bearer_and_unknown_fields(self):
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"results": [], "futureField": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "test-token", client=transport)
            result = await client.search({"query": "q", "sourceIds": []})
            self.assertTrue(result["futureField"])
            self.assertEqual(json.loads(requests[0].content)["sourceIds"], [])
            self.assertEqual(requests[0].headers["authorization"], "Bearer test-token")
            await client.page("cursor&new=value")
            self.assertEqual(str(requests[1].url), "http://localhost:1234/v1/pages?cursor=cursor%26new%3Dvalue")

    async def test_record_lookup_sends_the_external_id_as_base64url(self):
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"results": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            await client.record("notes", "a/b c")
            await client.record("notes", "..")
            self.assertEqual(requests[0].method, "GET")
            self.assertEqual(
                [request.url.raw_path for request in requests],
                [b"/v1/records/notes/YS9iIGM", b"/v1/records/notes/Li4"],
            )

    async def test_enabled_state_change_sends_only_the_flag(self):
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"configuration": {"id": "a b"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            await client.set_source_enabled("a b", False)
            self.assertEqual(requests[0].method, "PUT")
            self.assertEqual(str(requests[0].url), "http://localhost:1234/v1/sources/a%20b/enabled")
            self.assertEqual(json.loads(requests[0].content), {"enabled": False})

    async def test_errors_and_idempotency_are_preserved(self):
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(503, json={"error": {"code": "busy", "message": "Try later", "retryAfterMs": 500}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            with self.assertRaises(ServiceError) as caught:
                await client.write_records({"sourceId": "notes", "delete": ["1"], "idempotencyKey": "same-on-retry"})
            self.assertEqual((caught.exception.code, caught.exception.status, caught.exception.retry_after_ms), ("busy", 503, 500))
            self.assertEqual(len(requests), 1)
            self.assertEqual(json.loads(requests[0].content)["idempotencyKey"], "same-on-retry")

    async def test_stream_utf8_and_completion(self):
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Chunks([
                event("started", 0), event("answerDelta", 1, {"text": "café 🐈"}), event("completed", 2, {"status": "complete"})]))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            events = [value async for value in client.ask({"question": "q"})]
            self.assertEqual(events[1]["data"]["text"], "café 🐈")
            self.assertEqual(len(requests), 1)

    async def test_closing_stream_cancels_operation(self):
        requests = []

        async def handler(request):
            requests.append(request)
            if request.url.path.endswith("/ask"):
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Chunks([event("started", 0)]))
            return httpx.Response(200, json={"cancelled": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            async with aclosing(client.ask({"question": "q"})) as events:
                async for value in events:
                    self.assertEqual(value["type"], "started")
                    break
            self.assertEqual(requests[1].url.path, "/v1/operations/op/cancel")

    async def test_truncated_stream_raises_and_cancels(self):
        requests = []

        async def handler(request):
            requests.append(request)
            if request.url.path.endswith("/ask"):
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Chunks([event("started", 0)]))
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = KnowledgeClient("http://localhost:1234", "t", client=transport)
            with self.assertRaises(ServiceError) as caught:
                async for _ in client.ask({"question": "q"}):
                    pass
            self.assertEqual(caught.exception.code, "streamInterrupted")
            self.assertEqual(len(requests), 2)


if __name__ == "__main__":
    unittest.main()
