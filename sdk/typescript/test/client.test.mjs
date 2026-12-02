import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import Ajv2020 from "ajv/dist/2020.js";
import { KnowledgeClient, ServiceError } from "../dist/index.js";

const page = { operationId: "op", sessionId: "session", query: "q", results: [], nextCursor: null, warnings: [], queries: ["q"], futureOptionalField: true };
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const event = (type, sequence, data = {}) => ({ operationId: "op", sequence, type, data });

test("shared v1 fixtures conform to the versioned wire schema and SDK responses", async () => {
  const fixture = JSON.parse(await readFile(new URL("../../../rust/tests/fixtures/knowledge-service-v1.json", import.meta.url), "utf8"));
  const schema = JSON.parse(await readFile(new URL("../../../docs/contracts/knowledge-service-v1.schema.json", import.meta.url), "utf8"));
  const ajv = new Ajv2020({ strict: false }); ajv.addSchema(schema);
  assert.equal(fixture.protocolVersion, 1);
  for (const item of fixture.cases) {
    const validate = ajv.compile({ $ref: `${schema.$id}#/$defs/${item.schema}` });
    assert.equal(validate(item.value), true, `${item.name}: ${JSON.stringify(validate.errors)}`);
  }
  const expected = fixture.cases.find(item => item.name === "resultPage").value;
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async () => json(expected) });
  const result = await client.search({ query: "question" });
  assert.deepEqual(result, expected);
  assert.equal(result.latencyMs, 24.75);
  assert.equal(result.results[0].latencyMs, 12.5);
  assert.deepEqual(await client.page("snapshot-cursor"), expected);

  const legacy = fixture.cases.find(item => item.name === "resultPageWithoutLatency").value;
  const oldClient = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async () => json(legacy) });
  const oldResult = await oldClient.search({ query: "question" });
  assert.equal(oldResult.latencyMs, undefined);
  assert.equal(oldResult.results[0].latencyMs, undefined);

  const validatePage = ajv.compile({ $ref: `${schema.$id}#/$defs/ResultPage` });
  for (const invalid of [-1, "24.75", null]) {
    assert.equal(validatePage({ ...expected, latencyMs: invalid }), false);
    assert.equal(validatePage({ ...expected, results: [{ ...expected.results[0], latencyMs: invalid }] }), false);
  }
});
function stream(events, { split = 7, crlf = true } = {}) {
  const newline = crlf ? "\r\n" : "\n";
  const bytes = new TextEncoder().encode(events.map(e => `data: ${JSON.stringify(e)}${newline}${newline}`).join(""));
  return new Response(new ReadableStream({ start(controller) {
    for (let i = 0; i < bytes.length; i += split) controller.enqueue(bytes.slice(i, i + split));
    controller.close();
  } }), { headers: { "content-type": "text/event-stream" } });
}

test("typed search preserves unknown fields, empty source scope, bearer and encoded cursors", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "test-token", fetch: async (url, options) => { requests.push([url, options]); return json(page); } });
  assert.equal((await client.search({ query: "q", sourceIds: [] })).futureOptionalField, true);
  assert.deepEqual(JSON.parse(requests[0][1].body).sourceIds, []);
  assert.equal(requests[0][1].headers.authorization, "Bearer test-token");
  assert.equal(requests[0][1].redirect, "error");
  await client.page("cursor&new=value");
  assert.equal(requests[1][0], "http://localhost:1234/v1/pages?cursor=cursor%26new%3Dvalue");
});

test("record lookup sends the external ID as base64url, so dot IDs survive URL parsing", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async (url, options) => { requests.push([url, options]); return json(page); } });
  await client.record("notes", "a/b c");
  await client.record("notes", "..");
  await client.record("notes", "é?");
  assert.deepEqual(requests.map(([url]) => new URL(url).pathname), ["/v1/records/notes/YS9iIGM", "/v1/records/notes/Li4", "/v1/records/notes/w6k_"]);
  assert.equal(requests[0][1].method, "GET");
});

test("enabled-state changes send only the enabled flag", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async (url, options) => { requests.push([url, options]); return json({ configuration: { id: "a b" } }); } });
  await client.setSourceEnabled("a b", false);
  assert.equal(requests[0][0], "http://localhost:1234/v1/sources/a%20b/enabled");
  assert.equal(requests[0][1].method, "PUT");
  assert.deepEqual(JSON.parse(requests[0][1].body), { enabled: false });
});

test("service errors retain code, status and retry hint without automatic mutation retry", async () => {
  let calls = 0;
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async () => { calls++; return json({ error: { code: "busy", message: "Try later", retryAfterMs: 500 } }, 503); } });
  await assert.rejects(client.writeRecords({ sourceId: "notes", delete: ["1"], idempotencyKey: "same-on-retry" }), error => error instanceof ServiceError && error.code === "busy" && error.status === 503 && error.retryAfterMs === 500);
  assert.equal(calls, 1);
});

test("Ask parses split UTF-8 and CRLF SSE without cancelling completed operations", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async (url) => { requests.push(url); return stream([event("started", 0), event("answerDelta", 1, { text: "café 🐈" }), event("completed", 2, { status: "complete" })], { split: 1 }); } });
  const events = [];
  for await (const value of client.ask({ question: "q" })) events.push(value);
  assert.equal(events[1].data.text, "café 🐈");
  assert.equal(requests.length, 1);
});

test("breaking an Ask iterator explicitly cancels the server operation", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async (url) => { requests.push(url); return url.endsWith("/ask") ? stream([event("started", 0), event("answerDelta", 1, { text: "x" })]) : json({ cancelled: true }); } });
  for await (const value of client.ask({ question: "q" })) { assert.equal(value.type, "started"); break; }
  assert.equal(requests[1], "http://localhost:1234/v1/operations/op/cancel");
});

test("truncated Ask stream raises a typed error and cancels", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async (url) => { requests.push(url); return url.endsWith("/ask") ? stream([event("started", 0)]) : json({}); } });
  await assert.rejects(async () => { for await (const value of client.ask({ question: "q" })) void value; }, error => error instanceof ServiceError && error.code === "streamInterrupted");
  assert.equal(requests.length, 2);
});

test("all mutations carry explicit idempotency keys unchanged", async () => {
  const requests = [];
  const client = new KnowledgeClient({ baseUrl: "http://localhost:1234", token: "t", fetch: async (url, init) => { requests.push([url, JSON.parse(init.body)]); return json({}); } });
  await client.writeRecords({ sourceId: "notes", upsert: [{ id: "1", content: "hello" }], idempotencyKey: "batch-123" });
  assert.equal(requests[0][1].idempotencyKey, "batch-123");
});
