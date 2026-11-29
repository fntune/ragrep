# ragrep

Rust CLI and server for hybrid retrieval over named indexes (`index_id`).

## Quick Start

```bash
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
./rust/target/release/ragrep --help

ragrep "your search term" -m grep
ragrep "how does X work"
```

Server mode:

```bash
ragrep serve --host 0.0.0.0 --port 8080
curl "http://localhost:8080/search?q=auth&mode=grep&n=5&index=help-articles"
```

CLI via server:

```bash
export RAGREP_SERVER=http://localhost:8080
ragrep "search term" -m grep
```

## Architecture

```text
records -> normalize -> chunk -> embed -> store
                                       |
                             query -> retrieve -> rerank
```

Runtime index layout:

```text
data/index/
  CURRENT
  g/<generation>/
    manifest.json
    chunks.bin          # mapped in place; v2 marks image segments; chunks.msgpack in older generations
    embeddings.bin      # absent in keyword-only generations (index_kind "none")
    embeddings_sq8.bin  # int8 vector mirror, flat and HNSW generations
    bm25.msgpack
    hnsw.bin            # graph-only adjacency, hnsw generations
  embed_cache/{provider}--{model}--{dim}.bin
```

## Rust Layout

`rust/` is a Cargo workspace. Applications can link the engine crate directly. It builds for `aarch64-apple-ios` and has no axum, rig, or clap dependency. See [the engine contract](docs/ENGINE.md).

```text
rust/engine/src/  ragrep-engine: the library
  lib.rs        Engine: open, publish, search, vectors, reload, activate
  config.rs     config types
  embed/        embedders (typed text and image parts), embed cache
  ingest/       Source trait, records -> normalize -> chunk -> embed -> store
  query/        grep, lexical, semantic, hybrid retrieval, filters, RRF
  index/        mmap vector search, chunks, BM25 storage
  search.rs     query execution
rust/src/         ragrep: the binary
  cli/          clap subcommands and terminal output
  serve/        axum HTTP server around the Engine
  service/      personal knowledge service
  source/       source plugins host
  config.rs     config file loading and .env discovery
docs/           operations, benchmarks, decisions, roadmap and ENGINE.md
```

## Commands

```bash
make install              # build release binary
make ingest               # incremental build of all configured indexes
make ingest INDEX=help-articles
make ingest FORCE=1       # re-embed from scratch
make ingest PUBLISH=1     # build and publish the active generation
make query Q="..."        # single query
make serve                # local server on port 8080
make stats                # index statistics
make inspect MODE=raw     # inspect raw data or pipeline output
make check                # cargo fmt + clippy
make test                 # cargo test
```

## Public Contracts

- Declare named indexes in `config.toml` with `[[index]]` blocks. Set `id` and `connector`. Registered connectors are `document`, `freshdesk`, and `youtube`. Set `metadata_indexes` for frequently used equality filters.
- Raw records live at `data/raw/{index_id}/records.jsonl`.
- `ragrep ingest [--force] [--index <index_id>] [--config <path>]` writes the Rust runtime index (no `--index` = all configured indexes).
- Run `ragrep ingest --force` without `--index` to change vector tiling or to rebuild an older generation when the engine requires it. The publication lock prevents a regular ingest or a background publisher with an older configuration from changing tiling. Restart the server with the new configuration. See [engine upgrade rules](docs/ENGINE.md#embedders).
- `ragrep serve` is the production HTTP command (default port 8080).
- A managed engine worker holds an exclusive file lock for its profile from before it loads the index until shutdown completes. The knowledge service requires worker protocol 3. An executable selected by `--engine-binary` must report that version.
- `GET/POST /knowledge/records/{index_id}` and `GET/PUT/DELETE /knowledge/records/{index_id}/{id}` manage raw records. Writes are **eventually consistent**: the raw records persist synchronously and the response returns immediately with `pending` + a `publish_sequence`/`readiness_url`; a background publisher rebuilds + reloads the index off the request path. `refreshed` is always `false` and inline `ingest` stats are gone.
- `GET /knowledge/readiness/{index_id}?seq=N` returns `200` (`"ready"`) once the index's published watermark reaches `N` (the deferred publish for a write of that sequence landed), else `202` (`"pending"`). Poll it after a record write to confirm searchability.
- `/search` accepts an optional `index` filter. The corpus-wide `total_matches` count is opt-in via `total_matches=true` for `semantic`/`hybrid` (it costs an O(n) filter scan). `grep` reports `total_matches` by default for compatibility, but explicit `total_matches=false` switches grep to a page-only path that stops after the requested look-ahead.
- JSON `/search` bodies and batch legs accept `filters`, a list of typed clauses ANDed with `filter`/`after`/`before`: `{"op":"eq","key":..,"value":<string|int|float>}` (same-type equality; uses `metadata_indexes`), `{"op":"contains","key":..,"needle":..}` (case-insensitive substring of a string), `{"op":"range","key":..,"min":..,"max":..}` (inclusive, integer values only). GET query strings do not take it.
- A `/search` or batch-leg `cursor` minted under another tenant allow-list, or whose hits fall outside the current one, returns `410` (`gone:`); the caller restarts from the first page. A cursor minted before cursors recorded their scope returns `410` once, also when the allow-list is unchanged. A request whose explicit `index` the caller may no longer read returns `403` before the cursor is read; the caller stops paginating that index. The cursor of a page with `degraded="embed_unavailable"` continues in BM25 order with the same label, and a batch whose legs all continue such pages makes no embed call.
- `POST /search/batch` runs 1-10 generic search legs over a shared query. Each leg maps to the `/search` contract, has a unique caller-supplied `id`, and paginates with its own opaque cursor.
- `/search` and `/search/batch` degrade instead of failing when the embedder is unavailable: they serve BM25-only results with `degraded="embed_unavailable"` rather than erroring.
- `/live`, `/ready`, `/health`, and `/metrics` are unauthenticated even under bearer/tenant-keyed auth; `/knowledge/*`, `/search`, and `/search/batch` require the bearer when configured.
- `POST /v1/records` uses an idempotency key. A replay of an abandoned batch returns `409` (`conflict`). A new write requires a new key. Delete entries accept the external IDs returned by search, including an empty ID from an older record.
- A source deletion reports its own removal result. Until deletion publishes, `PUT /v1/sources/{id}` returns HTTP 409 with `sourceDeletionPending` when a client tries to reuse the ID. After the cloud fence opens, maintenance starts eligible workers for pending deletions, including profiles with no sources after restart. Maintenance retries shared placement failures while the cloud fence stays closed. It also retries pending Spotlight removals before migration recovery.
- The knowledge service binds a new saved-key reference at startup or during a settings update only if its name contains the endpoint origin digest. It also accepts `env:VARIABLE_NAME`. Enter the key again if a legacy reference has no verified binding.
- `/search` and `ragrep --json` hits carry `modality` (`text` or `image`) and, for an image segment, `asset` (`{id, mime, hash}`). Image segments come only from a `Source` that serves asset bytes; the records API serves none.
- The service skips and counts records without an openable ID when it sends an inventory to the Spotlight host.
- `GET /v1/records/{sourceId}/{externalId}` and Spotlight `v=2` links use the UTF-8 external ID in base64url without padding. SDK callers pass the original ID and the SDK encodes it.
- For `PUT /v1/settings`, send the revision from the initial read as `expectedRevision` on each attempt. After HTTP 409, read the current settings before preparing another save. The macOS Settings pane and Live Search switch use the same save path and receive the same committed settings. See [client settings saves](docs/KNOWLEDGE-CLIENTS.md#settings-saves).
- `PUT /v1/settings` returns HTTP 409 with `cloudDeletionPending` if a save would disable cloud embeddings while a source deletion still needs publication on the cloud profile. The saved settings and revision stay the same. Retry after publication.
- `/search` and `ragrep --json` score fields:
  - `grep`: no score fields.
  - `semantic --scores`: `score`.
  - `hybrid --scores`: `rerank`, `rrf`, `dense`, and `bm25`.

## Verification

Before claiming completion, run the smallest command set that proves the change. For broad changes, use:

```bash
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets --no-deps
cargo test --manifest-path rust/Cargo.toml
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
```
