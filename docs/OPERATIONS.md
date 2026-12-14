# Operating ragrep

## Index location

The index directory resolves in this order:

- `RAGREP_INDEX_DIR` if set.
- Otherwise `config.toml` `[data].index_dir`.

The same resolved path is used by `ingest`, local query commands, `stats`, and
`serve`. The sample configuration in the repository uses `data/handbook-index`.

### Upgrade from the v0.1.0 sample configuration

The v0.1.0 repository configuration used Voyage and the `help-*` indexes in
`data/index`. To keep serving those records, keep your original configuration,
including local edits, and pass it to both `ragrep serve --config` and
`ragrep ingest --config`. Run these commands from the directory that contains
the original relative data paths. If you used the unmodified v0.1.0 sample,
you can recover it from the release tag:

```sh
git show v0.1.0:config.toml > config.v0.1.0.toml
ragrep serve --config config.v0.1.0.toml
```

Use a separate index directory for the new offline handbook. Unset
`RAGREP_INDEX_DIR` before trying it if the variable points to an existing
deployment. An ingest publishes the indexes declared in its configuration.

The index lives on a durable local volume; there is no remote sync. A fresh
volume with no `CURRENT` starts empty-healthy, and the first `ragrep ingest` (or
record write) publishes a generation that the server picks up via a local reload
(SIGHUP or `POST /knowledge/reload`).

Runtime layout:

```text
data/handbook-index/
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

Add one table per key. Replace the table name below with the 64 lowercase
hex digits of the SHA-256 digest of a new secret token. Hash the token bytes
without a trailing newline. Store only the digest in this file.

```toml
[keys."<SHA-256 digest in lowercase hex>"]
name = "handbook-reader"
allow = [{ index = "handbook" }]
operator = false
```

Clients send the original token as a bearer token. The required `name` labels
the caller. An omitted `allow` grants access to zero indexes. Set `operator`
to `true` to allow management requests under `/admin`. It defaults to `false`.
The server reads the file at startup. When both auth settings are present,
the keys file takes precedence over `RAGREP_AUTH_TOKEN`.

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

## Docker Compose

Use [Compose](../compose.yaml) on one Linux ARM64 or AMD64 host with local
storage. Run these commands from the repository root. Keep the same shell and
project name for each step. Docker Compose v2, OpenSSL, curl and jq are required.

### Start with the sample records

Set a private access token. Keep it in a secret store for later operations.
Both services use the public image `ghcr.io/fntune/ragrep:0.1.2`. Compose selects
the image by its multi-platform SHA-256 digest. No registry login is required.

```bash
export RAGREP_AUTH_TOKEN="$(openssl rand -hex 32)"
docker compose pull server
```

Build the first index with the one-time publisher. Start the HTTP server and
wait until it loads the index. The host port defaults to 8080. Set
`RAGREP_PORT` before startup to select another port.

```bash
docker compose run --rm publisher
docker compose up -d --wait --wait-timeout 60 server
base="http://127.0.0.1:${RAGREP_PORT:-8080}"
auth="Authorization: Bearer $RAGREP_AUTH_TOKEN"
curl -fsS "$base/ready/loaded"
curl -fsS -H "$auth" "$base/search?q=RL-1007&mode=grep" | jq '.results[0].record_id'
```

Expect 8 chunks and `"rate-limits"`. The sample uses deterministic hash
embeddings. It tests installation and keyword search only. The health check
requires both a live process and a loaded index. On a new volume, `/live` and
`/ready` return 200, but `/ready/loaded` returns 503 until the first load.

- Docker publishes the port on 127.0.0.1. Keep the token private. It gives
  access to administration, including generation activation. For remote search,
  use a TLS reverse proxy that allows only the required search routes. Keep
  diagnostics, metrics, reload and administration on a private network.
- The production profile (`RAGREP_PROFILE=prod`) rejects HTTP record and
  source changes with 405. Each service runs as UID 10001 with a read-only
  root filesystem, configuration and record file. The named volume at
  `/app/data` must be writable because v0.1.2 opens lock files for writing.
  The active index uses `/app/data/index`, separate from the image's sample.
- Each service has a limit of 2 CPUs, 2 GiB of memory and 256 processes.
  Measure your peak load during publication. Allow disk space for retained
  generations, a new build, caches and backups. Adjust the shared limits in
  the base file if necessary. Use `docker compose logs server` for startup
  errors. The server restarts automatically unless you stop it.
- Use `docker compose down` to remove the containers and keep the volume.
  Adding `-v` deletes the volume. The publisher runs only on request. A
  second publisher exits with code 75 while another job holds the file lock.

### Optional source build

To build from [the v0.1.2 source](https://github.com/fntune/ragrep/commit/18c87df47b7b0e3fc0bd961f1cfe577bde942092)
instead, set the access token as shown above. Replace the pull command with
the following two commands. Keep the [build configuration](../compose.build.yaml)
in the same shell for all subsequent commands.

```bash
export COMPOSE_FILE=compose.yaml:compose.build.yaml
docker compose build server
```

### Test the image without Compose

To try the eight bundled records without a checkout, use a free port on
the local host. This example removes the container when you stop it.
Use Compose above to retain your own index.

```bash
export RAGREP_AUTH_TOKEN="$(openssl rand -hex 32)"
docker run -d --rm --name ragrep-sample -p 127.0.0.1:8080:8080 \
  -e RAGREP_AUTH_TOKEN -e RAGREP_AUTH_MODE=bearer -e RAGREP_PROFILE=prod \
  ghcr.io/fntune/ragrep:0.1.2
curl -fsS --retry 5 --retry-connrefused http://127.0.0.1:8080/ready/loaded
curl -fsS -H "Authorization: Bearer $RAGREP_AUTH_TOKEN" 'http://127.0.0.1:8080/search?q=RL-1007&mode=grep'
docker stop ragrep-sample
```

### Use your own data and embedding endpoint

Before the first publish, set `RAGREP_RECORDS_FILE` to an absolute path to a
JSONL file that UID 10001 can read. Put one document on each line with a
unique string `id` and nonempty `content`. See the [sample](../examples/quickstart/handbook.jsonl).
This deployment uses one index named `handbook`.

For semantic search, copy the [OpenAI-compatible example](../examples/compose/openai.toml).
Set `base_url` to the service URL reachable from both containers, including
its API prefix. Ragrep appends `/embeddings`. Set `model_name` to the served
model and `dim` to its vector width. Set `RAGREP_CONFIG_FILE` to the absolute
path of your copy. For a private endpoint, supply its key in
`RAGREP_OPENAI_API_KEY`. Both services receive it as `OPENAI_API_KEY`.
The endpoint receives document text and search queries. Use an approved
endpoint. Start with a new Compose project and volume when changing models.

After startup, query with `mode=semantic`. Check the results and check that
`degraded` is absent. A 200 response with `degraded="embed_unavailable"`
means the server used keyword search because embedding failed.

### Publish, reload and roll back

Save the current generation ID, records and configuration. A running container
can retain the old contents of a mounted file. Write each complete update to
a new file that UID 10001 can read. Replace `/path/to/records-v2.jsonl` below
with its absolute path. The server continues to serve the previous generation
until it reloads.

```bash
previous=$(curl -fsS "$base/ready/loaded" | jq -er .generation)
previous_records=${RAGREP_RECORDS_FILE:-"$PWD/examples/quickstart/handbook.jsonl"}
export RAGREP_RECORDS_FILE=/path/to/records-v2.jsonl
docker compose run --rm publisher &&
  curl -fsS -X POST -H "$auth" "$base/knowledge/reload"
curl -fsS "$base/ready/loaded"
```

Compare the loaded generation with the publisher log and run a known search.
The server reads the new index after reload. To mount the new records file
in the server too, run `docker compose up -d --force-recreate --wait server`
after verification. Recreate the server after any configuration or token change.

A failed reload leaves the previous generation in memory. Do not restart
until you restore a valid generation on disk. Stop publisher jobs, list
retained generations and activate the saved ID. This verifies the generation
and changes the disk pointer and the running index. Select the matching
records file again before the next publish.

```bash
curl -fsS -H "$auth" "$base/admin/generations" | jq '.generations[].id'
curl -fsS -X POST -H "$auth" "$base/admin/generations/${previous:?}/activate" &&
  export RAGREP_RECORDS_FILE="${previous_records:?}"
curl -fsS "$base/ready/loaded"
```

### Back up and recover

Stop changes to the records and generation while you take a backup. The
default retention is two generations. Save the input file, configuration,
Compose files and image revision with each backup. Keep secrets separately.
Use a private directory outside the repository for the index archive.

```bash
backup=$(mktemp -d)
docker compose run --rm -T publisher tar -C /app/data -cf - index > "$backup/index.tar"
tar -tf "$backup/index.tar"
```

Copy the archive to durable storage. For recovery, restore the matching files
and settings. Select an unused project name and port so the original volume
remains intact. Restore only a trusted archive into the fresh volume.

```bash
export COMPOSE_PROJECT_NAME="ragrep-restore-$(openssl rand -hex 6)" RAGREP_PORT=8081
docker compose run --rm -T publisher tar -C /app/data -xf - < "$backup/index.tar"
docker compose up -d --wait --wait-timeout 60 server
base="http://127.0.0.1:$RAGREP_PORT"
curl -fsS "$base/ready/loaded"
```

Verify the generation and a known authenticated search before you send
traffic to the replacement. If the archive is unavailable, rebuild from
the saved records with the publisher.

Run [the deployment test](../script/verify_compose.sh) with
`script/verify_compose.sh --source` for the source build or
`script/verify_compose.sh` for the registry image. Each run uses a random
project and port. It deletes only its own test volume.

## Container image

The v0.1.2 image includes the source plugins, Node and Git. It runs
`ragrep serve --host 0.0.0.0 --port 8080` inside the container. Its default
health check uses `/live`. Compose also checks `/ready/loaded`.

Before exposing source management or mounting private code, set
`RAGREP_AUTH_TOKEN` in the container and send it as a bearer token on API
requests. To use the local-folders plugin in code mode, mount a Git working tree with
read access for UID 10001. A read-only mount is sufficient. Set the plugin's
`paths` to the mount path inside the container. If another UID owns a trusted
repository, add its exact container path to Git's `safe.directory` setting.
For a repository mounted at `/mnt/code`, run
`git config --file ./ragrep.gitconfig --add safe.directory /mnt/code`.
Mount that file read-only at `/home/ragrep/.gitconfig`.

## Release artifacts

The release workflow builds CLI archives for Linux x86_64, Linux ARM64 and
Apple Silicon macOS (also packaged via Homebrew: `brew install fntune/tap/ragrep`).
Each `ragrep-<target>.tar.gz` has a matching `.sha256`
file. The Linux x86_64 build uses the baseline x86-64 instruction set, so it
can run on CPUs without AVX2. Use the assets listed on the release you select.
Build from source on other platforms:

```bash
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
```

## Running for real traffic

- Serve from read-only replicas (`RAGREP_PROFILE=prod`) and build generations
  outside the request path. This profile makes HTTP record writes and source
  changes return 405. Leave the variable unset on a writable server. Run
  `ragrep ingest` against the index volume and reload the serving process
  with SIGHUP or `POST /knowledge/reload`. The index is a local volume with no sync protocol,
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
  `RAGREP_HNSW_SEARCH_CACHE_SIZE` sets the number of graph search results
  to cache per HNSW graph (default 1024). Set it to 0 to disable this cache.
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
