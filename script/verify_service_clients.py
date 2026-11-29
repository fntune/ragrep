#!/usr/bin/env python3
"""Compare HTTP, CLI, MCP, TypeScript, and Python against a temporary service."""

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import quote

import httpx
from ragrep_client import KnowledgeClient, ServiceError

ROOT = Path(__file__).resolve().parents[1]


def result_projection(page):
    return [{key: hit[key] for key in ("record", "title", "snippet")} for hit in page["results"]]


def evidence_projection(evidence):
    return {key: value for key, value in evidence.items() if key != "id"}


def stable(value):
    if isinstance(value, dict):
        return {key: stable(item) for key, item in value.items()
                if key not in ("operationId", "sessionId", "conversationId", "latencyMs")}
    if isinstance(value, list):
        return [stable(item) for item in value]
    return value


def assert_timings(page):
    total = page.get("latencyMs")
    assert type(total) in (int, float) and math.isfinite(total) and total >= 0, page
    for hit in page["results"]:
        latency = hit.get("latencyMs")
        assert type(latency) in (int, float) and math.isfinite(latency) and 0 <= latency <= total, (total, hit)


def assert_empty_page(page):
    assert_timings(page)
    assert page["results"] == [], page


def assert_events(events):
    assert events and events[0]["type"] == "started", events
    assert events[-1]["type"] == "completed" and events[-1]["data"]["status"] == "complete", events
    assert len({event["operationId"] for event in events}) == 1, events
    sequences = [event["sequence"] for event in events]
    assert sequences == sorted(set(sequences)), sequences
    assert not any(event["type"] == "citation" for event in events), events
    assert_empty_page(next(event["data"] for event in events if event["type"] == "results"))


async def stop(child):
    if child.stdin:
        child.stdin.close()
    try:
        await asyncio.wait_for(child.wait(), 15)
    except asyncio.TimeoutError:
        child.kill()
        await child.wait()


async def verify(binary: Path, node: str) -> None:
    assert binary.is_file(), f"Build the service binary first: {binary}"
    sdk_entry = ROOT / "sdk/typescript/dist/index.js"
    assert sdk_entry.is_file(), "Build sdk/typescript first with npm ci --prefix sdk/typescript"
    token = "conformance-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="ragrep-clients-") as directory:
        log_path = Path(directory) / "service.log"
        with log_path.open("wb") as log:
            env = {**os.environ, "RAGREP_NO_DOTENV": "1", "RAGREP_SERVICE_TOKEN": token}
            # The fixture must not connect to an existing native platform host.
            env.pop("RAGREP_PLATFORM_SOCKET", None)
            env.pop("RAGREP_PLATFORM_TOKEN", None)
            child = await asyncio.create_subprocess_exec(str(binary), "service", "--port", "0", "--ready-json",
                "--exit-on-stdin-eof", "--mcp-http", "--data-dir", directory,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, env=env)
            try:
                ready = json.loads(await asyncio.wait_for(child.stdout.readline(), 15))
                address = ready["address"]
                assert ready["protocolVersion"] == 1
                env["RAGREP_SERVICE_URL"] = address
                async with httpx.AsyncClient(base_url=address, headers={"authorization": f"Bearer {token}"}, timeout=30) as http:
                    async def call(method, path, body=None):
                        response = await http.request(method, path, json=body)
                        assert response.is_success, (response.status_code, response.text)
                        return response.json()

                    settings = await call("GET", "/v1/settings")
                    settings["localEmbedding"] = {"provider": "hash", "modelName": "client-conformance"}
                    settings["localModel"] = {"baseUrl": "http://127.0.0.1:9/v1", "model": "unused"}
                    initial_revision = settings["revision"]
                    committed_settings = await call("PUT", "/v1/settings", {**settings, "expectedRevision": initial_revision})
                    assert committed_settings["revision"] == initial_revision + 1, committed_settings
                    stale_settings = {**settings, "learning": not settings["learning"], "expectedRevision": initial_revision}
                    await call("PUT", "/v1/sources/docs", {"name": "Conformance Documents", "pluginId": "records",
                        "profile": "local", "enabled": True, "config": {}, "policy": {"cloudContext": False, "spotlight": False}})
                    await call("POST", "/v1/records", {"sourceId": "docs", "upsert": [
                        {"id": "..", "title": "Alpha", "content": "shared retrieval alpha evidence", "metadata": {"source_url": "https://example.test/one"}},
                        {"id": "Li4", "title": "Beta", "content": "shared retrieval beta evidence", "metadata": {"source_url": "https://example.test/two"}},
                    ], "idempotencyKey": "fixture-records-1"})
                    for _ in range(200):
                        if not (await call("GET", "/v1/readiness/docs"))["pending"]:
                            break
                        await asyncio.sleep(0.1)
                    else:
                        raise AssertionError("fixture publication did not become ready")
                    query = {"query": "shared", "mode": "lexical", "sourceIds": ["docs"], "pageSize": 20}
                    empty_query = {**query, "sourceIds": []}
                    question = {"question": "shared", "sourceIds": [], "target": "local"}
                    baseline = await call("POST", "/v1/search", query)
                    assert len(baseline["results"]) == 2, baseline
                    assert_timings(baseline)
                    record_ids = [hit["record"] for hit in baseline["results"]]
                    exact_ids = [{"sourceId": "docs", "externalId": external_id} for external_id in ("..", "Li4")]
                    assert all(record in record_ids for record in exact_ids), record_ids
                    for record, segment in zip(exact_ids, ("Li4", "TGk0"), strict=True):
                        exact = await call("GET", f"/v1/records/docs/{segment}")
                        assert [hit["record"] for hit in exact["results"]] == [record], exact
                    baseline_evidence = await call("GET", "/v1/evidence/" + baseline["results"][0]["citationId"])
                    empty = await call("POST", "/v1/search", empty_query)
                    assert_empty_page(empty)
                    # One frozen search keeps its timings; independent searches
                    # below are compared by records and validated separately.
                    first_page = await call("POST", "/v1/search", {**query, "pageSize": 1})
                    assert_timings(first_page)
                    cursor = quote(first_page["nextCursor"], safe="")
                    next_page = await call("GET", "/v1/pages?cursor=" + cursor)
                    replayed_page = await call("GET", "/v1/pages?cursor=" + cursor)
                    assert_timings(next_page)
                    assert_timings(replayed_page)
                    assert first_page["latencyMs"] == next_page["latencyMs"] == replayed_page["latencyMs"]
                    assert [hit["latencyMs"] for hit in next_page["results"]] == [hit["latencyMs"] for hit in replayed_page["results"]]
                    error = await http.post("/v1/search", json={"query": ""})
                    assert error.status_code == 400 and error.json()["error"]["code"] == "invalidRequest", error.text
                    raw_ask = await http.post("/v1/ask", json=question)
                    assert raw_ask.is_success, raw_ask.text
                    baseline_events = [json.loads(line[5:].lstrip()) for line in raw_ask.text.splitlines() if line.startswith("data:")]
                    assert_events(baseline_events)

                    def cli(*args, succeeds=True):
                        process = subprocess.run([str(binary), *args], env=env, capture_output=True, text=True, timeout=30)
                        if succeeds:
                            assert process.returncode == 0, process.stderr
                        else:
                            assert process.returncode != 0 and "invalidRequest" in process.stderr, process.stderr
                        return process.stdout

                    cli_page = json.loads(cli("search", "shared", "--mode", "lexical", "--source", "docs", "--json"))
                    cli_evidence = json.loads(cli("knowledge", "evidence", cli_page["results"][0]["citationId"]))
                    assert_empty_page(json.loads(cli("search", "shared", "--mode", "lexical", "--no-sources", "--json")))
                    cli("search", "", "--json", succeeds=False)
                    cli_events = [json.loads(line) for line in cli("ask", "shared", "--target", "local", "--no-sources", "--json").splitlines()]

                    async with KnowledgeClient(address, token) as python:
                        python_page = await python.search(query)
                        python_evidence = await python.evidence(python_page["results"][0]["citationId"])
                        for record in exact_ids:
                            exact = await python.record(record["sourceId"], record["externalId"])
                            assert [hit["record"] for hit in exact["results"]] == [record], exact
                        try:
                            await python.configure_settings(stale_settings)
                            raise AssertionError("Python accepted a stale settings save")
                        except ServiceError as failure:
                            assert (failure.code, failure.status) == ("conflict", 409)
                        assert_empty_page(await python.search(empty_query))
                        try:
                            await python.search({"query": ""})
                            raise AssertionError("Python accepted an invalid request")
                        except ServiceError as failure:
                            assert (failure.code, failure.status) == ("invalidRequest", 400)
                        python_events = [event async for event in python.ask(question)]

                    script = f"""
import {{ KnowledgeClient, ServiceError }} from {json.dumps(sdk_entry.as_uri())};
const client = new KnowledgeClient({{baseUrl:process.env.RAGREP_SERVICE_URL,token:process.env.RAGREP_SERVICE_TOKEN}});
const page = await client.search({json.dumps(query)});
const evidence = await client.evidence(page.results[0].citationId);
const empty = await client.search({json.dumps(empty_query)});
const records = [];
for (const id of ["..", "Li4"]) {{
  records.push((await client.record("docs", id)).results.map(hit => hit.record));
}}
let settingsError;
try {{ await client.configureSettings({json.dumps(stale_settings)}); throw new Error("TypeScript accepted a stale settings save"); }}
catch (failure) {{ if (!(failure instanceof ServiceError)) throw failure; settingsError={{code:failure.code,status:failure.status}}; }}
let error;
try {{ await client.search({{query:""}}); throw new Error("TypeScript accepted invalid query"); }}
catch (failure) {{ if (!(failure instanceof ServiceError)) throw failure; error={{code:failure.code,status:failure.status}}; }}
const events=[]; for await (const event of client.ask({json.dumps(question)})) events.push(event);
process.stdout.write(JSON.stringify({{page,evidence,empty,error,events,records,settingsError}}));
"""
                    node_result = subprocess.run([node, "--input-type=module", "-e", script], env=env, capture_output=True, text=True, timeout=30)
                    assert node_result.returncode == 0, node_result.stderr
                    typescript = json.loads(node_result.stdout)
                    assert_empty_page(typescript["empty"])
                    assert typescript["error"] == {"code": "invalidRequest", "status": 400}
                    assert typescript["records"] == [[record] for record in exact_ids], typescript["records"]
                    assert typescript["settingsError"] == {"code": "conflict", "status": 409}
                    assert await call("GET", "/v1/settings") == committed_settings

                    mcp = await asyncio.create_subprocess_exec(str(binary), "mcp", env=env,
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log)
                    try:
                        request_id = 0

                        async def rpc(method, params):
                            nonlocal request_id
                            request_id += 1
                            request = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
                            mcp.stdin.write((json.dumps(request) + "\n").encode())
                            await mcp.stdin.drain()
                            response = json.loads(await asyncio.wait_for(mcp.stdout.readline(), 30))
                            assert response["id"] == request_id and "result" in response, response
                            return response["result"]

                        await rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "conformance", "version": "1"}})
                        mcp_page = (await rpc("tools/call", {"name": "search", "arguments": query}))["structuredContent"]
                        mcp_evidence = (await rpc("tools/call", {"name": "get_evidence", "arguments": {"id": mcp_page["results"][0]["citationId"]}}))["structuredContent"]
                        assert_empty_page((await rpc("tools/call", {"name": "search", "arguments": empty_query}))["structuredContent"])
                        invalid = await rpc("tools/call", {"name": "search", "arguments": {"query": ""}})
                        assert invalid["isError"] and invalid["structuredContent"]["error"]["code"] == "invalidRequest", invalid
                        mcp_events = (await rpc("tools/call", {"name": "ask", "arguments": question}))["structuredContent"]["events"]
                    finally:
                        await stop(mcp)

                    initialized = await http.post("/mcp", json={"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
                    assert initialized.is_success, initialized.text
                    session_headers = {"mcp-session-id": initialized.headers["mcp-session-id"], "mcp-protocol-version": "2025-11-25"}
                    mcp_http = await http.post("/mcp", headers=session_headers, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search", "arguments": query}})
                    assert mcp_http.is_success, mcp_http.text
                    mcp_http_page = mcp_http.json()["result"]["structuredContent"]
                    assert (await http.delete("/mcp", headers=session_headers)).is_success

                    for name, page in [("CLI", cli_page), ("Python", python_page), ("TypeScript", typescript["page"]), ("MCP stdio", mcp_page), ("MCP HTTP", mcp_http_page)]:
                        assert_timings(page)
                        assert result_projection(page) == result_projection(baseline), (name, page, baseline)
                    for name, evidence in [("CLI", cli_evidence), ("Python", python_evidence), ("TypeScript", typescript["evidence"]), ("MCP stdio", mcp_evidence)]:
                        assert evidence_projection(evidence) == evidence_projection(baseline_evidence), (name, evidence, baseline_evidence)
                    for name, events in [("CLI", cli_events), ("Python", python_events), ("TypeScript", typescript["events"]), ("MCP stdio", mcp_events)]:
                        assert_events(events)
                        assert stable(events) == stable(baseline_events), (name, events, baseline_events)
                    print("PASS: HTTP, CLI, MCP stdio, MCP HTTP, TypeScript, and Python agree on ordered records.")
                    print("PASS: Evidence revisions, empty source scope, typed errors, and Ask event semantics agree across clients.")
                    print("PASS: Page/item search latencies are finite, bounded, and retained on frozen pages across clients.")
                    print("PASS: HTTP and both SDKs distinguish '..' from 'Li4'; both SDKs preserve the settings revision precondition.")
            except BaseException:
                log.flush()
                diagnostic = log_path.read_text(errors="replace")[-5000:]
                if diagnostic:
                    print(diagnostic, file=sys.stderr)
                raise
            finally:
                await stop(child)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "rust/target/debug/ragrep")
    parser.add_argument("--node", default="node")
    arguments = parser.parse_args()
    asyncio.run(verify(arguments.binary.resolve(), arguments.node))
