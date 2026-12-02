# Source plugins

Ragrep owns source scheduling, persisted checkpoints, retry, raw records, ingestion and index publication. An installable source executable owns discovery, fetching, parsing and normalization. Existing `freshdesk` and `youtube` adapters continue to validate their record formats. The `document` adapter accepts `{id,title,content,metadata}` with string/number provenance metadata.

Source packages contain `plugin.json` and an executable inside the package directory:

```json
{
  "id": "example",
  "version": "1.0.0",
  "protocolVersion": 1,
  "kind": "ragrep-source",
  "runtime": "node",
  "entrypoint": "main.mjs",
  "args": [],
  "configSchema": {"type": "object"},
  "capabilities": ["sync"]
}
```

`runtime` is `node` or `native`. `RAGREP_NODE_PATH` overrides the Node executable. The host validates the protocol version and confines the entrypoint to the package. Node packages supply their own dependencies. Source processes inherit a restricted environment that excludes embedding provider credentials. The knowledge service passes the Chrome profile path variables `CHROME_USER_DATA_DIR`, `CHROME_CONFIG_HOME`, `XDG_CONFIG_HOME`, and `LOCALAPPDATA` to its managed workers. The source host passes these variables only to the `chrome-bookmarks` plugin.

## JSON-RPC over stdio

One JSON object per newline, JSON-RPC `2.0`, integer IDs, protocol responses on stdout and logs on stderr. Reply with `result` or `error`. Exit on stdin EOF or `shutdown`; `cancel` with `{id}` cancels the active operation. The host bounds deadlines, output and failure retry attempts.

- `initialize {protocolVersion:1,...}` → `{protocolVersion:1,capabilities:["sync"]}`.
- `configure {config:...}` validates source-specific configuration.
- `sync {config,checkpoint}` returns one page:

```json
{
  "records": [{"id":"external-id","title":"Title","content":"Body","metadata":{"source_url":"https://example.com/item"}}],
  "deletedIds": [],
  "checkpoint": {"next":"opaque-cursor"},
  "complete": false
}
```

On a final complete inventory, also return `discoveredIds` containing every retained external ID. This permits reconciliation of removed records. Do not supply an incomplete inventory to infer deletions. Explicit `deletedIds` can express known removals. Checkpoints are proposals; plugins never persist or advance host checkpoints themselves. The host journals staged records and checkpoints, resumes interrupted pages, and applies the complete staged synchronization idempotently. It prefixes external IDs with the configured source instance ID and stamps `source_id` metadata.

## Authenticated source API

The server allows source management in open mode. Set `RAGREP_AUTH_TOKEN` to
require a bearer token. In tenant-key mode, use a key with `operator = true`.

| Endpoint | Behavior |
|---|---|
| `GET /knowledge/sources` | `{sources,paused}` |
| `PUT /knowledge/sources/{id}` | Create/configure `{pluginPath,indexId,enabled,config,syncIntervalMs}`; partial edits preserve omitted fields |
| `PUT /knowledge/sources/{id}/configuration` | Replace the whole configuration `{pluginPath,indexId,enabled,config,syncIntervalMs,credentialRef}`; an omitted or null optional field clears its value. The knowledge service uses this route for its managed workers |
| `GET /knowledge/sources/{id}` | `{source}`; `/status` is an alias |
| `POST /knowledge/sources/{id}/sync` | Schedule manual synchronization |
| `DELETE /knowledge/sources/{id}` | Disable immediately and remove owned records; delete state after publication |
| `POST /knowledge/sources/pause` | `{paused:true}` cooperatively stops source work and defers new background index generations until resumed |

Status distinguishes idle, fetching, stored, indexing, ready, failed and unsupported. Configuration projections omit credentials and expose only declared nonsecret scalar editing fields. The raw source state remains private on disk. Publication markers survive process restarts; `GET /knowledge/readiness/{index}?seq=0` exposes `pending` independently of process-local sequence counters. Those counters are wait tokens for a running engine, never durable source cursors.

## Managed engine lifecycle

Use `ragrep serve --host 127.0.0.1 --port 0 --ready-json --exit-on-stdin-eof --config /path/config.toml` with `RAGREP_NO_DOTENV=1` and a fresh `RAGREP_AUTH_TOKEN`. The worker prints one readiness object on stdout. For example:

```json
{"type":"ready","protocolVersion":1,"workerProtocol":3,"address":"http://127.0.0.1:49152"}
```

Read the actual port from `address`. The knowledge service requires worker protocol 3. Diagnostics go to stderr. Closing parent stdin stops the engine and its source workers. `ragrep ingest --exit-on-stdin-eof` also supports managed migration workers. `RAGREP_SOURCES_PAUSED=1` prevents any source fetching before the embedding host sends its explicit activity state.

Applications with their own change feeds can use the raw record, search, and readiness APIs directly. A client can place compatible embeddings in separate `data.index_dir` stores and switch after the new generation publishes.

## Bundled sources

Use `local-folders` to index files from the directories in its `paths` setting.
Use `github` to sync issues and pull requests from the repositories in its
`repositories` setting. The GitHub plugin accepts an `accessToken` through the
credential broker. Both sources report a complete inventory so the host can
remove records that disappeared upstream. The [plugin guide](../plugins/README.md)
lists the other bundled sources and their configuration.

## Live ingestion progress

A sync page may include `progress: {"completed": 20, "total": 100}`. These count enumerated records successfully processed through that page, including checkpoint replay, and are informational rather than a durable cursor. The host rejects completed counts above the total and final pages whose counts are incomplete. Source status persists this progress with a host timestamp, and exposes call-related pause and retry time separately.

Readiness responses include optional `progress` with `stage`, `completed`, `total`, `unit`, `cached`, and `updatedAt`, plus `paused`. Counts are nullable when unknown. Engine stages are preparing, normalizing, chunking, embedding, and publishing. Embedding counts include cache hits and checkpoint-resumed vectors; only validated successful batches advance them. This is per shared index generation, not per source. Progress is ephemeral and cleared after publication/reload; durable publication markers remain the authority after restart. Consumers must check `pending` before treating records as searchable, independent of a process-local sequence or an embedding percentage.


## Managed service credentials and migration

A source may set `credentialRef` to an opaque parent-owned credential reference.
The engine resolves it immediately before `configure` and each `sync` call by
posting `{source_id, credential_ref}` to `RAGREP_CREDENTIAL_BROKER_URL`, authenticated
with `RAGREP_CREDENTIAL_BROKER_TOKEN`. The broker must be a loopback endpoint;
redirects are rejected. Its response is `{credentials: {...}}`. Credentials are
passed beside `config` in the plugin call, never merged into persisted source
settings, checkpoints, or status. An empty `credentialRef` patch clears the
reference. Existing plugins without a reference receive an empty credentials object.

`POST /knowledge/sources/{id}/suspend` accepts an optional `{limit: 100}` body.
It disables and drains the source, resolves any already-journaled raw application,
and returns an immutable snapshot:
`{snapshot_id, source_id, index_id, records, count, next_cursor}`.
Continue with `GET /knowledge/sources/{id}/export?snapshot_id=...&cursor=...&limit=100`.
Snapshots retain canonical raw records, including archived content no longer in
an upstream inventory. They expire after ten minutes or engine restart (HTTP
410); restarting suspension is safe. At most sixteen snapshots are retained.
These operator-only endpoints do not constitute a model-egress fence. A parent
must revoke provider dispatch before restrictive policy changes or migration.

## Desktop retrieval projections

`POST /search` accepts the existing search fields as JSON and additionally:

- `source_ids`: a union allowlist applied before retrieval. Omitted means all
  permitted sources; `[]` means none. The selection binds caches and cursors.
- `mode: "lexical"`: BM25 retrieval without embedding calls. With scores enabled,
  results expose `bm25`; this is a requested mode, not provider degradation.
- `rerank: false`: bypass per-query reranking for callers that rerank a fused pool.

`GET /knowledge/published-records/{index_id}?source_id=...&limit=100&cursor=...`
returns `{generation_id,index_id,records,next_cursor}`. Each record contains
`id`, full `title`, `searchable_text`, scalar `metadata`, and `content_hash`,
plus `assets` (`{id,mime,hash}` of the record's image segments) when it has any;
image segments add no text. This is an ordered published-chunk projection, not
an exact raw-document export;
chunk overlap can remain in the text. Cursors are bound to generation and source
scope; a changed generation returns 410. Consumers must complete an inventory
before inferring removals.

`POST /rerank` takes `{query,documents:[{id,text}],top_k?}` and returns
`{results:[{id,score}],model}`. It is local-only, uses a cached BGE cross-encoder,
and admits at most two jobs with at most 64 documents each. Build with
`local-embeddings`; optionally set `RAGREP_MODEL_CACHE`. Missing feature/model
returns 503 with `code="setup_required"` and `degraded="rerank_unavailable"`.
No cloud fallback occurs. The ordinary hybrid reranker also accepts provider
`fastembed` with model `bge-reranker-base`.
