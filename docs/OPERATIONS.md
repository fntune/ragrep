# Operating ragrep

## Index location

The index directory resolves in this order:

- `RAGREP_INDEX_DIR` if set.
- Otherwise `config.toml` `[data].index_dir`.

The same resolved path is used by `ingest`, local query commands, `stats`, and
`serve`.

The index lives on a durable local volume; there is no remote sync. A fresh
volume with no `CURRENT` starts empty-healthy, and the first `ragrep ingest` (or
record write) publishes a generation that the server picks up via a local reload
(SIGHUP or `POST /knowledge/reload`).

Runtime layout:

```text
data/index/
  CURRENT
  g/
    <generation>/
      manifest.json
      chunks.bin
      bm25.msgpack
      embeddings.bin      # vector indexes
      embeddings_sq8.bin  # int8 mirror for vector indexes
      hnsw.bin            # HNSW indexes
```

Ingest writes the complete generation before it updates `CURRENT`, the active
generation pointer. Older generations with `chunks.msgpack` still load. Rebuild
generations with `hnsw.msgpack` using `ragrep ingest --force`. See the
[engine upgrade rules](ENGINE.md#embedders).

## Record writes and readiness

Record writes are **eventually consistent**. A write persists the raw records
synchronously and returns immediately, then a background publisher rebuilds and
reloads the index off the request path.

A write that changed records responds with `pending: true` and a
`publish_sequence` + `readiness_url`. Poll
`GET /knowledge/readiness/{index_id}?seq={publish_sequence}` until it returns
`200` (`"ready"`) to confirm the publish landed and the records are searchable;
it returns `202` (`"pending"`) until then. The legacy `refreshed` field is always
`false`, and `ingest` stats are no longer returned inline.

Use `POST /knowledge/reload` when an external `ragrep ingest` process publishes
index files while the server is already running. `/health` reports the loaded
chunk count and generation.

## Authentication

- Local `ragrep serve` is unauthenticated by default.
- Set `RAGREP_AUTH_TOKEN` to require `Authorization: Bearer ...` on the
  `/knowledge/*`, `/search`, and `/search/batch` routes. The CLI sends the same
  header when `RAGREP_AUTH_TOKEN` is set in its environment.
- `/live`, `/ready`, `/ready/loaded`, `/health`, and `/metrics` stay
  unauthenticated even under bearer or tenant-keyed auth, so Kubernetes probes,
  traffic-readiness checks, and Prometheus scrapes work.
- Set `RAGREP_API_KEYS_FILE` (a TOML keys file) for per-tenant API keys scoped
  to specific `index_id`s.

## Health and observability

- `/live` reports process liveness.
- `/ready` stays `200` during an empty or degraded-but-serving runtime; inspect
  `chunks`, `generation`, and `embed_circuit` for richer readiness.
- `/ready/loaded` is the strict traffic readiness probe: it returns `200` only
  when a generation is loaded and `chunks > 0`, otherwise `503`.
- `/metrics` exposes Prometheus text. Search, coarse search-stage timing,
  embedder, breaker, request-reject, runtime-reload, index-size, query-cache,
  and deferred-publisher metrics are emitted by `ragrep serve`.
- Request rejects are reported both as the compatibility total
  `ragrep_request_rejected_total{reason}` and as
  `ragrep_request_rejected_source_total{source,reason}` for handler-vs-router
  admission diagnosis.
- Handler search-work admission also reports sampled permit
  capacity/availability and route-level reject permit totals, so overload runs
  can distinguish a true capacity spike from an overly conservative weight model.
- Deferred record publishes expose `ragrep_publish_enqueued_total`,
  `ragrep_publish_attempt_total`, `ragrep_publish_duration_seconds`, and
  `ragrep_publish_pending`; labels use configured `index_id` values only.
- `/admin/metrics` is the bearer-protected dashboard JSON view over the same
  Prometheus recorder. The retrieval console shows publisher and resilience
  signals alongside query latency and cache metrics.
- HTTP responses carry `x-request-id`. If a caller does not provide one, the
  server mints it; request logs include method, path, status, latency, and that
  request id for correlation.

## Container image

The Dockerfile builds the Rust binary and runs:

```bash
ragrep serve --host 0.0.0.0 --port 8080
```

Mount a durable volume at the configured index directory.

## Release artifacts

CI attaches one prebuilt binary to each tagged GitHub Release:
`ragrep-x86_64-unknown-linux-gnu.tar.gz`, with a `.sha256` checksum.

aarch64 Linux, macOS, and Windows binaries are not built in CI. Build from source
on those platforms:

```bash
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
```

## Running for real traffic

- Serve from read-only replicas (`RAGREP_PROFILE=prod`) and build generations
  outside the request path. The index is a local volume with no sync protocol,
  so several replicas that each accept writes will drift apart.
- Route traffic only to replicas where `/ready/loaded` returns `200`. Plain
  `/ready` stays `200` on an empty or degraded process by design.
- Use `dense_kind = "hnsw"` once a corpus is past a few tens of thousands of
  chunks. Keep `flat` for small corpora, exact debugging and recall checks.
- Declare every equality filter you expect in traffic in `metadata_indexes`, so
  filtered queries use an inverted index instead of a scan.
- Keep `[reranker] provider = "none"` unless you have measured that rerank
  improves your results. The rerank client is not pooled yet.
- Pick an auth mode: `RAGREP_AUTH_TOKEN` for a single caller,
  `RAGREP_API_KEYS_FILE` for tenant-scoped keys.
- Size the caches explicitly or accept the defaults:
  `RAGREP_QUERY_CACHE_SIZE`, `RAGREP_DENSE_SEARCH_CACHE_SIZE`,
  `RAGREP_BM25_SCORE_CACHE_SIZE`, `RAGREP_BM25_TOPK_CACHE_SIZE`,
  `RAGREP_METADATA_CANDIDATE_CACHE_SIZE` and `RAGREP_GREP_RESULT_CACHE_SIZE`.
- Set `RAGREP_MAX_INFLIGHT` (default `256`) and `RAGREP_REQUEST_TIMEOUT_MS` from
  your own load test. The default inflight cap is a survival ceiling, not a
  tuned capacity number.

A starting `config.toml` for that posture:

```toml
[embedding]
provider = "voyage"
model_name = "voyage-4"
# Any OpenAI-compatible server (TEI, vLLM, Ollama, LM Studio) works through
# provider = "openai" with base_url; dim declares the width for unknown models.
# base_url = "http://localhost:11434/v1"
# dim = 768

[reranker]
provider = "none"

[retrieval]
dense_kind = "hnsw"
top_k_dense = 20
top_k_bm25 = 20
rrf_k = 60
hnsw_ef_construction = 200
hnsw_ef_search = 512
```

### Traffic classes

Load-test these separately. Their costs do not average well:

| Class | Endpoint | What drives cost |
|---|---|---|
| Warm semantic or hybrid | `/search` | local retrieval and formatting |
| Cold semantic or hybrid | `/search` | embedding provider latency, cache miss rate, provider quota |
| Filtered | `/search?filter=...` | metadata index coverage and filter selectivity |
| Batch | `/search/batch` | leg count and admission weights |
| Grep | `/search?mode=grep` | exact match counting on broad terms |
| Record writes | `/knowledge/records/*` | writer ownership and publish timing |
| Reload | `/knowledge/reload` | generation size and rollout |

### Before production traffic

- A slow or failing embedder degrades to BM25 or rejects, as you intend.
- Query-cache misses at your chosen `RAGREP_MAX_INFLIGHT` stay inside the
  provider's rate limit.
- A corrupt generation is rejected without touching the active one.
- An empty replica never receives user traffic.
- Dashboards cover query latency, degraded searches, request rejects, breaker
  state, cache size, reloads, publisher backlog, chunk count and uptime.
- Alerts fire on high p99, errors, overload rejects, an open embed breaker, zero
  chunks on a traffic target and repeated reload failures.

`make load` drives the release binary with k6 against a synthetic corpus. It is
useful for smoke tests and calibration. Measure capacity with your own corpus,
embedder, and hardware. See [the load test guide](../rust/tests/perf/load/README.md).

## Related

- [Benchmarks](BENCHMARKS.md): how ragrep was measured and how to rerun it.
- [Roadmap](ROADMAP.md): known limits and planned work.
- [Decisions](DECISIONS.md): architecture choices and their consequences.
- [Source plugins](SOURCE-PLUGINS.md): host-managed synchronization.
