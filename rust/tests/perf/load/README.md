# Load Harness - `make load`

Run local HTTP load tests against a release build of `ragrep serve`.
The [Quality And Performance Gates workflow](../../../../.github/workflows/gates.yml)
runs `make performance-gate-smoke` when triggered manually in GitHub Actions.

The harness builds the release binary, prepares or uses a corpus, starts `ragrep serve`, verifies the loaded generation has `chunks > 0`, runs k6 scenarios for ragrep when selected, exports an adapter bundle only when needed, optionally runs competitor adapters, captures `/ready`, `/metrics`, disk usage, and process-tree RSS samples, writes reports under `out/<timestamp>/`, and tears the server down.

## Prereqs

- `k6` installed (`brew install k6`), or set `K6=/path/to/k6`.
- Rust toolchain.
- Python 3.10 or later. Use `python3` from `PATH` or set `PYTHON` to the path
  of a compatible interpreter.

## Profiles

```bash
make load PYTHON=python3
```

The default `LOAD_PROFILE=smoke` uses synthetic support records, the
`hash` embedder, and `reranker.provider = "none"`.

To run a local neural embedder without API calls, opt in to FastEmbed. The first run may download model artifacts into the gitignored `.fastembed_cache/` directory:

```bash
PYTHON=python3 \
PORT=18083 \
LOAD_PROFILE=smoke \
LOAD_EMBEDDING_MODE=fastembed \
LOAD_EMBED_DIM=3072 \
DURATION=1s \
RPS_SEMANTIC=1 \
RPS_HYBRID=1 \
make load
```

```bash
PYTHON=python3 \
PORT=18081 \
LOAD_PROFILE=broad \
DURATION=20s \
LOAD_CORPUS_SIZES=1000,10000,50000 \
LOAD_DENSE_KINDS=flat,hnsw \
RPS_SEMANTIC=50 \
RPS_HYBRID=50 \
RPS_GREP=50 \
RPS_FILTERED=25 \
RPS_BATCH=25 \
make load
```

`LOAD_PROFILE=broad` records capacity measurements. Overload does not fail
a release check.

`LOAD_PROFILE=scale` is the large local capacity profile. It defaults to 100k,
300k, and 1M chunks, HNSW only, `LOAD_EMBEDDING_MODE=synthetic_dense`, and
3072 dimensions:

```bash
PYTHON=python3 \
PORT=18084 \
LOAD_PROFILE=scale \
LOAD_SYSTEMS=ragrep,hnswlib,faiss,usearch,turbovec \
LOAD_ADAPTER_RPS=50 \
LOAD_ADAPTER_TIMEOUT_SECONDS=1800 \
DURATION=20s \
make load
```

For a small local product-adapter wiring check, use:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 make load-product-smoke
```

This runs ragrep plus Qdrant local-client, Weaviate embedded, Milvus Lite, and
Chroma embedded over a 1k/64-dim synthetic corpus. It validates adapter wiring,
native filter modes, and bundle shape before running expensive scale cases. It
is not a managed-service latency benchmark.

`LOAD_PROFILE=custom` uses `LOAD_CORPUS_SIZES`, `LOAD_DENSE_KINDS`, and `LOAD_SCENARIOS` exactly as provided.

## Corpus

Without `RAGREP_CONFIG`, the harness generates raw JSONL for:

- `help-articles` (`freshdesk`)
- `help-offers` (`freshdesk`)
- `help-videos` (`youtube`)

The synthetic distribution is 70% articles, 10% offers, and 20% videos. Records are intentionally short so requested corpus sizes map predictably to chunk counts. Fields cover grep, metadata filters, and `/search/batch`: `portal_id`, `folder_id`, `folder_name`, `status`, `updated_at`, `link`, `video_id`, `playlist_id`, `video_url`, and `thumbnail_url`. Generated configs declare metadata indexes for the hot equality filters used by the scenarios.

To load-test a prepared corpus or real provider, set `RAGREP_CONFIG` to a config whose `index_dir` already holds a built generation:

```bash
RAGREP_CONFIG=/path/to/config.toml VOYAGE_API_KEY=... make load PYTHON=python3
```

## Tunables

| Env var | Default | Purpose |
|---|---:|---|
| `LOAD_PROFILE` | `smoke` | `smoke`, `broad`, `scale`, or `custom` |
| `LOAD_SYSTEMS` | `ragrep` | Comma-separated systems: `ragrep`, `qdrant`, `weaviate`, `milvus`, `chroma`, `lancedb`, `hnswlib`, `faiss`, `usearch`, `turbovec` |
| `LOAD_CORPUS_SIZES` | `120` smoke, `1000,10000,50000` broad, `100000,300000,1000000` scale | Synthetic target chunk counts |
| `LOAD_DENSE_KINDS` | `flat` smoke, `flat,hnsw` broad, `hnsw` scale | Dense backend to write at ingest |
| `LOAD_SCENARIOS` | all scenarios | Comma-separated scenario names |
| `LOAD_OUT_DIR` | `rust/tests/perf/load/out` | Report root |
| `LOAD_WORK_DIR` | temp dir | Optional persistent root for generated raw/index/config files |
| `LOAD_REUSE_GENERATED` | `0` | When `1`, reuse an existing generated config + index under `LOAD_WORK_DIR` instead of regenerating and ingesting |
| `LOAD_EXPORT_BUNDLE` | `auto` | `auto` exports adapter bundles only when non-ragrep systems are selected; use `1` to force export for ragrep-only runs |
| `LOAD_KEEP_RAW` | `0` | Keep raw per-case directories (logs, memory CSVs, exported bundles, adapter stores) after compact `reports/cases/` evidence is written |
| `LOAD_KEEP_FAILED_RAW` | `0` | Keep raw directories for failed cases when `LOAD_KEEP_RAW=0`; useful for one-off debugging, but expensive for scale runs |
| `LOAD_READY_TIMEOUT_SECONDS` | `20` | Startup wait budget before a case is considered not ready; raise for cold large HNSW generations |
| `LOAD_EMBEDDING_MODE` | `hash`, or `synthetic_dense` for `scale` | `hash`, `fastembed`, or `synthetic_dense` for generated corpora |
| `LOAD_EMBED_DIM` | `3072` | FastEmbed runtime dimension after tile expansion, or native synthetic dense dimension |
| `LOAD_HNSW_EF_CONSTRUCTION` | `200` | HNSW graph construction beam written into generated ragrep configs |
| `LOAD_HNSW_EF_SEARCH` | `512` | HNSW search beam written into generated ragrep configs |
| `LOAD_HNSW_EXACT_CANDIDATE_LIMIT` | unset | Optional cutoff above which HNSW uses ANN post-filtering instead of exact-scoring broad candidate sets |
| `LOAD_QUERY_FILE` | `rust/tests/perf/load/queries.txt` | Query file for k6 ragrep scenarios |
| `LOAD_QUERIES` | unset | Inline query override for k6 ragrep scenarios; separate multiple queries with `\|` |
| `LOAD_GREP_QUERY_FILE` | `rust/tests/perf/load/queries_grep_literal.txt` | Literal-term query file for grep; keeps grep from measuring mostly no-hit natural-language phrases |
| `LOAD_GREP_QUERIES` | unset | Inline grep-only query override; falls back to `LOAD_QUERIES` when unset |
| `LOAD_GREP_FILTER` | unset | Optional filter string, for example `portal_id=800`, appended only to the grep scenario |
| `LOAD_GREP_TOTAL_MATCHES` | `true` | Keep grep's exact-count default; set `false` to measure page-only grep with `total_matches=false` |
| `RAGREP_DENSE_SEARCH_CACHE_SIZE` | `1024` | Server-side dense result cache entries per loaded generation; set `0` to measure cold dense search |
| `RAGREP_BM25_SCORE_CACHE_SIZE` | `64` | Server-side full BM25 score-vector cache entries per loaded generation; set `0` to measure cold lexical scoring |
| `RAGREP_BM25_TOPK_CACHE_SIZE` | `1024` | Server-side unrestricted BM25 top-k result cache entries per loaded generation; set `0` to measure repeated top-k selection without caching |
| `RAGREP_METADATA_CANDIDATE_CACHE_SIZE` | `64` | Server-side metadata filter candidate-set cache entries per loaded generation; set `0` to measure cold filter planning |
| `RAGREP_GREP_RESULT_CACHE_SIZE` | `128` | Server-side grep result cache entries per loaded generation; set `0` to measure repeated broad grep without caching |
| `K6` | `k6` | k6 binary path |
| `PORT` | `8080` | Local serve port |
| `DURATION` | `30s` | k6 scenario duration |
| `RPS_SEMANTIC` | `1` smoke, `200` broad/custom | Semantic `/search` arrival rate |
| `RPS_HYBRID` | `1` smoke, `50` broad/custom | Hybrid `/search` arrival rate |
| `RPS_GREP` | `1` smoke, `50` broad/custom | Grep `/search` arrival rate |
| `RPS_FILTERED` | `1` smoke, `25` broad/custom | Filtered hybrid `/search` arrival rate |
| `RPS_BATCH` | `1` smoke, `25` broad/custom | Generic `/search/batch` arrival rate |
| `LOAD_BATCH_LEGS` | `2` | Number of batch legs, clamped by the API to 1-10 |
| `LOAD_ADAPTER_MODES` | `vector,vector_filtered,vector_batch,vector_filtered_batch` | Native competitor feature modes to request |
| `LOAD_ADAPTER_RPS` | `RPS_SEMANTIC` | Competitor adapter load arrival rate |
| `LOAD_ADAPTER_BATCH_SIZE` | `16` | Query-vector batch size for adapter batch modes |
| `LOAD_ADAPTER_FILTER` | `portal_id=800` | Native metadata equality filter for adapter filtered modes |
| `LOAD_ADAPTER_TIMEOUT_SECONDS` | `0` | Optional per-adapter wall-clock timeout; `0` disables timeout |
| `LOAD_MEMORY_INTERVAL_MS` | `1000` | Process-tree RSS sampling interval for ingest, loaded server, scenarios, and adapters; set `0` to disable |
| `LOAD_IDLE_MEMORY_SECONDS` | `2` | Short loaded-idle server sampling window after `/ready` and before k6 scenarios |

Set `RAGREP_AUTH_TOKEN` to run the server in bearer mode and have k6 send `Authorization: Bearer ...`.

Adapter invocation is shared with the bench harness
(`rust/tests/perf/adapters/invoke.sh`). For the ANN lane, `ANN_MODES`,
`ANN_FILTER`, and `ANN_BATCH_SIZE` override the `LOAD_ADAPTER_*` values when
set, alongside the per-engine knobs (`HNSWLIB_*`, `FAISS_*`, `USEARCH_*`,
`TURBOVEC_*`).

## Scenarios

- `semantic` - `/search?mode=semantic&n=5`
- `hybrid` - `/search?mode=hybrid&n=5`
- `grep` - `/search?mode=grep&n=5`
- `filtered` - `/search?mode=hybrid&filter=portal_id=800&n=5`
- `batch` - `POST /search/batch` with 1-10 generic legs over the synthetic indexes

Semantic, hybrid, filtered, and batch scenarios use `queries.txt` by default.
Grep uses `queries_grep_literal.txt` by default because grep is literal
substring search; natural-language question queries often short-circuit as
cheap no-hit searches. Use `LOAD_QUERY_FILE` / `LOAD_QUERIES` for the general
query mix, `LOAD_GREP_QUERY_FILE` /
`LOAD_GREP_QUERIES='support|profile|upload'` for grep-specific mixes, and
`LOAD_GREP_FILTER='portal_id=800'` for filtered grep without editing the
committed fixtures.

## Competitors

`make load` keeps ragrep as the default and adds competitors only when
`LOAD_SYSTEMS` names them. By default, ragrep-only runs skip the shared adapter
bundle so scale reruns do not write multi-GB `vectors.jsonl` files. Runs that
select any non-ragrep system export the shared adapter bundle automatically;
set `LOAD_EXPORT_BUNDLE=1` to force bundle export for a ragrep-only run.

- `documents.jsonl`
- `vectors.jsonl`
- `query_vectors.jsonl`
- `queries.tsv`
- `qrels.json`
- `case.json`

Product adapters use precomputed query vectors and record unsupported requested
feature modes in `systems/<adapter>/case.json`. Direct ANN adapters support the
native `vector`, `vector_filtered`, `vector_batch`, and
`vector_filtered_batch` lanes when the selected library exposes them. Unsupported
lanes are not emulated with client-side post-filtering or loops.

Product adapter execution modes:

- Qdrant defaults to HTTP at `QDRANT_URL`; set `QDRANT_LOCAL_PATH` for
  `qdrant-client` local persisted mode.
- Weaviate defaults to HTTP at `WEAVIATE_URL`; set `WEAVIATE_EMBEDDED_PATH`
  and unique `WEAVIATE_EMBEDDED_PORT` / `WEAVIATE_EMBEDDED_GRPC_PORT` values
  for embedded mode.
- Milvus defaults to REST at `MILVUS_URL`; set `MILVUS_LITE_PATH` for Milvus
  Lite.
- Chroma runs through its embedded Python client.
- LanceDB runs through its embedded Python client; set `LANCEDB_CREATE_INDEX=1`
  when load latency should use a LanceDB vector index rather than exact scans.

Local-client, embedded, and lite modes are useful wiring and parity checks.
They should be reported separately from live product-service latency rows.

## Output

Reports land in `out/<timestamp>/` and are gitignored.

Set `LOAD_WORK_DIR` for repeated scale tuning when ingest/build cost would hide
serving changes. Generated work directories include corpus size, dense backend,
embedding mode/dim, HNSW beams, and exact-candidate limit in their names. A
follow-up run with `LOAD_REUSE_GENERATED=1` reuses a matching existing
`config.toml` and `index/CURRENT`, then reruns serving scenarios and adapter
exports without rebuilding the ragrep generation.

The harness keeps cacheable generated work in `LOAD_WORK_DIR`, but by default
does not keep bulky per-run raw artifacts. After the final `summary.md` and
`scoreboard.json` are written it always copies compact evidence into
`reports/cases/<case>/`, then removes the case directories that contain server
logs, memory CSV samples, exported adapter bundles, and any adapter stores
inside them (the Chroma and LanceDB defaults; stores rooted elsewhere via
`QDRANT_LOCAL_PATH`, `WEAVIATE_EMBEDDED_PATH`, or `MILVUS_LITE_PATH` are never
deleted by the harness). This keeps the files needed to read and re-process the
run while avoiding repeated 100GB+ `out/` growth during scale testing. Set
`LOAD_KEEP_RAW=1` to preserve every raw artifact for offline debugging, or
`LOAD_KEEP_FAILED_RAW=1` to preserve only failed-case raw artifacts. A case
counts as failed for retention if a pre-load stage failed, any k6 scenario
recorded a non-ok status, or any competitor adapter did not complete. A run
that aborts before completion (for example a failed `smoke` case, which exits
immediately) never reaches the cleanup step, so its raw case directories are
retained regardless.

Each case directory contains:

- `case.json` - commit, profile, corpus size, dense kind, embedding mode, runtime dim, HNSW beams, auth mode, config, scenarios, batch leg count, and case status. Pre-load failures record `status`, `failure_stage`, and `failure_reason` here instead of silently dropping the case.
- `ready.json` - loaded runtime readiness payload. This is absent when a case fails before the server reaches a loaded runtime.
- `ready_timing.json` - serve start, ready timestamp, and time-to-ready seconds.
- `disk.json` - case, generated work/index, and bundle disk footprints.
- `memory_ingest.csv` / `memory_ingest.json` - ingest/build process-tree RSS samples and summary when a generation is built.
- `memory_server.csv` / `memory_server.json` - full loaded server lifetime process-tree RSS samples and summary.
- `memory_idle.csv` / `memory_idle.json` - loaded-idle server RSS window before load begins.
- `memory_<scenario>.csv` / `memory_<scenario>.json` - scenario-specific server RSS samples and summary.
- `metrics_before.prom` and `metrics_after.prom` - Prometheus snapshots around the full case.
- `metrics_before_<scenario>.prom` and `metrics_after_<scenario>.prom` - Prometheus snapshots around each k6 scenario.
- `<scenario>.json` - k6 summary export.
- `<scenario>.status` - `ok` or `failed`.
- `server.log` - server stderr/stdout for the case.
- `bundle/` - exported adapter bundle shared with `make bench` when
  `LOAD_EXPORT_BUNDLE=1` or competitor adapters are selected.
- `systems/<adapter>/` - competitor adapter outputs when `LOAD_SYSTEMS` includes non-ragrep systems, including `memory.csv` and `memory_summary.json` for adapter process-tree RSS.

`summary.md` at the run root summarizes commit, machine, command, case outcomes, operational build/load timing, disk footprint, request p50/p95/p99, error rate, dropped iterations, request rejects, process-tree RSS, coarse ragrep stage p50/p95/p99 for each completed case and scenario, plus competitor adapter load rows and p95 deltas against ragrep semantic load for the same case.
Case details also include parsed ingest duration and HNSW build duration when the run produced an ingest log.
`scoreboard.json` at the run root carries the same evidence as machine-readable
data: run metadata plus per-case outcomes, operational timing/footprint,
per-scenario latency/error/reject/stage/memory rows, and adapter lane rows with
p95 deltas against ragrep semantic load.

The `reports/cases/<case>/` tree is written by the cleanup step for every run
that reaches it, whether or not raw retention is enabled; an aborted run keeps
its raw case directories instead and has no reports tree. It keeps compact JSON
and status files: `case.json`, `corpus.json`, readiness/timing, disk summary,
the ingest log, `memory_*.json`, k6 `<scenario>.json` summary exports, scenario
statuses, the case-level and per-scenario metrics snapshots, and adapter
`case.json` / `load-*.json` / `memory_summary.json` files. It deliberately does
not keep generated vectors, documents, query-vector bundles, memory CSV
samples, server logs, or adapter stores; when raw retention is disabled those
are deleted with the case directories after summarization.
`summarize.py --run-dir <run>` re-derives `summary.md` and
`scoreboard.json` at any time: it reads raw case directories when present and
falls back to `reports/cases/` after compaction.

## Interpretation

The default `hash` embedder is for local CPU/allocation behavior only. `fastembed` gives provider-free neural behavior; with `LOAD_EMBED_DIM=3072` it tiles the native 384-dim MiniLM vectors to stress 3072-dim storage/search cost while preserving dot products. `synthetic_dense` generates deterministic dense unit vectors at the requested native dimension, so it is the preferred 1M-scale load/ANN stress mode. HNSW beam overrides, exact-candidate limits, dense result cache sizing, BM25 score cache sizing, and metadata candidate cache sizing are load-test knobs; lowering beams, limiting exact candidate scoring, or using warm retrieval caches can make scale runs faster but changes recall/latency tradeoffs and must be reported with the result. None of these modes proves real provider latency or capacity on your deployment hardware.
Synthetic dense corpora are also not recall evidence for ANN backends: uniform
random high-dim vectors are unnavigable for every HNSW implementation (measured
at 300k x 3072, ef_search=100: faiss-hnsw recall@10 0.067, ragrep hnsw 0.133
against exact results). Matched-settings latency comparisons remain fair —
every graph is equally blind — but recall claims belong to the bench track's
structured-embedding datasets, where ragrep's HNSW reproduces Flat's quality
metrics exactly at production beams.
