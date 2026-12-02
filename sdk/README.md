# Knowledge service clients

Both SDKs call the authenticated `/v1` API. They do not own indexes, provider
credentials, policy, query expansion, ranking, learning, or persistence.

The [v1 JSON Schema](../docs/contracts/knowledge-service-v1.schema.json),
[shared fixtures](../rust/tests/fixtures/knowledge-service-v1.json), and [API contract](../docs/KNOWLEDGE-SERVICE.md)
define the common wire format. Rust, TypeScript, and Python tests consume those
fixtures. Unknown optional response fields are preserved by both SDKs.

Search pages and items expose optional `latencyMs` fields. The page value is the
full service-side search duration. An item's value is elapsed search time until
the first completed engine search leg returned that item, so several items may
share a value. Snapshot pagination preserves both timings. These values exclude
client network/rendering and Ask answer generation; absence means an older
service did not report timing. SDKs preserve the values without inventing zeros.

Install the checkout dependencies from its root. Then install each SDK in its consumer project. Python requires version 3.11 or newer.

```sh
npm ci --prefix sdk/typescript
ragrep_root="$PWD"
cd /path/to/consumer-project
npm install "$ragrep_root/sdk/typescript"
python3 -m pip install "$ragrep_root/sdk/python"
```

Start `ragrep service`, then provide its address and token to your client. Local
CLI and Raycast clients can use the owner-only `connection.json` discovery file;
the SDKs take explicit connection parameters so they also work with remote hosts.

```ts
import { KnowledgeClient, ServiceError } from "@ragrep/client";

const client = new KnowledgeClient({
  baseUrl: process.env.RAGREP_SERVICE_URL!,
  token: process.env.RAGREP_SERVICE_TOKEN!,
});
const page = await client.search({ query: "authentication", sourceIds: ["notes"] });
const next = page.nextCursor ? await client.page(page.nextCursor) : undefined;
const controller = new AbortController();
for await (const event of client.ask({ question: "How does authentication work?" }, { signal: controller.signal })) {
  if (event.type === "answerDelta") process.stdout.write(event.data.text);
}
```

```python
import asyncio
import os
from contextlib import aclosing
from ragrep_client import KnowledgeClient, ServiceError

async def main():
    async with KnowledgeClient(os.environ["RAGREP_SERVICE_URL"], os.environ["RAGREP_SERVICE_TOKEN"]) as client:
        page = await client.search({"query": "authentication", "sourceIds": ["notes"]})
        async with aclosing(client.ask({"question": "How does authentication work?"})) as events:
            async for event in events:
                if event["type"] == "answerDelta":
                    print(event["data"]["text"], end="", flush=True)

asyncio.run(main())
```

`sourceIds` omitted or `null` selects all enabled sources; `[]` selects none.
TypeScript stops a known server operation when iteration ends early or its
AbortSignal fires. In Python, use `aclosing` when you may break out of iteration;
task cancellation also cancels the known operation. A truncated event stream
raises `ServiceError` instead of reporting completion.

API failures expose `code`, `status`, and `retryAfterMs` (TypeScript) or
`retry_after_ms` (Python). Local transport failures use status `0`. The clients
never retry mutations implicitly: choose an `idempotencyKey` for each record
batch and reuse that exact key for retries of the same batch.

Methods cover Search, Ask, pages, evidence, direct record lookup (`record`),
sources, source configuration,
enabled state (`setSourceEnabled` / `set_source_enabled`), sync and removal,
record batches, readiness, published records, feedback/reset,
settings, capabilities, and cancellation. Python uses snake_case method
names; request/response dictionaries retain camelCase wire fields.

Verification:

```sh
(cd sdk/typescript && npm ci && npm test)
cd sdk/python && python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m unittest discover -s tests -v
```

For live conformance across every adapter, from the repository root run:

```sh
cargo build --manifest-path rust/Cargo.toml --bin ragrep
sdk/python/.venv/bin/python script/verify_service_clients.py
```

The harness launches a temporary service and hash-embedding worker, writes a
fixture, and compares HTTP, CLI, MCP stdio, MCP HTTP, TypeScript, and Python
results. It also checks exact evidence, explicit empty scope, typed errors,
finite page/item timings and their preservation on snapshot pages, and
model-free Ask event semantics. It requires no provider credentials or models.

Rust applications can use `ragrep::service::KnowledgeRuntime` and
`ragrep::service::types` directly. `KnowledgeRuntime::open(data_dir,
engine_binary, plugin_dir, token)` returns the shared service owner. Bind
`service::http::router(runtime.clone())`, call `set_address` with the actual
listener address, and start `start_maintenance()` before serving. Shut down the
runtime when its owner exits; do not create a second owner for the same data
root. The engine binary must be a Ragrep executable, including when the library
is embedded in another application.

The optional real CPU embedding smoke test downloads MiniLM into the ignored
model cache on first run:

```sh
cargo build --manifest-path rust/Cargo.toml --release --features local-embeddings --bin ragrep
python3 script/verify_local_retrieval.py
```
