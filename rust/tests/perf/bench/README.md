# Standard Dataset Benchmarks

This harness imports standard BEIR-format datasets into ragrep, embeds them
through the normal ingest path, evaluates retrieval against qrels, and runs k6
load over the same query set.

The benchmark tools require Python 3.10 or later. Use `python3` from `PATH`.

Default datasets:

- `scifact`
- `nfcorpus`
- `fiqa`

The full matrix is defined in `matrix.json`. Use `BENCH_DATASETS=matrix` to run
all 10 datasets.

When `BENCH_SPLIT` is unset, each dataset uses the split declared in
`matrix.json` so mixed matrices can include datasets such as MS MARCO `dev`.
Set `BENCH_SPLIT` only when intentionally forcing every selected dataset to the
same split.

Systems:

Competitor adapters need their Python clients installed. `make perf-venv`
builds the canonical environment (uv-managed Python 3.12, deps from
`rust/tests/perf/requirements.txt`, exact versions in `requirements.lock`);
run harnesses against it with `PYTHON=rust/tests/perf/.venv/bin/python3`.

- `BENCH_SYSTEMS=ragrep` is the default baseline.
- `BENCH_SYSTEMS=ragrep,qdrant` also runs the Qdrant adapter against the same
  exported document and query vectors. Set `QDRANT_URL` when Qdrant is not on
  `http://127.0.0.1:6333`. Set `QDRANT_LOCAL_PATH` to use `qdrant-client`
  local persisted mode for wiring smoke runs without a server; that mode is not
  a live Qdrant-server latency measurement.
- `BENCH_SYSTEMS=ragrep,weaviate` also runs the Weaviate adapter against the
  same exported vectors. Set `WEAVIATE_URL`; set `WEAVIATE_API_KEY` for
  authenticated Weaviate Cloud clusters. Set `WEAVIATE_EMBEDDED_PATH` to use
  `weaviate-client` embedded mode for wiring smoke runs without a separate
  service; that mode is not a live Weaviate-service latency measurement.
- `BENCH_SYSTEMS=ragrep,milvus` also runs the Milvus REST adapter against the
  same exported vectors. Set `MILVUS_URL`; set `MILVUS_TOKEN` for authenticated
  deployments. Set `MILVUS_LITE_PATH` to use `pymilvus` plus `milvus-lite` for
  wiring smoke runs without a server; that mode is not a live Milvus-server
  latency measurement.
- `BENCH_SYSTEMS=ragrep,hnswlib,faiss,usearch,turbovec` runs the direct ANN-library
  adapter against the same exported vectors. The selected `PYTHON` must have
  `hnswlib`, `faiss-cpu`, `usearch`, and `turbovec` installed.
- `BENCH_SYSTEMS=ragrep,vespa` also runs the Vespa HTTP adapter against the
  same exported vectors. The adapter writes a Vespa application package under
  its output directory; deploy that package before live runs.
- `BENCH_SYSTEMS=ragrep,opensearch` also runs the OpenSearch k-NN adapter
  against the same exported vectors. Set `OPENSEARCH_URL`; set
  `OPENSEARCH_USERNAME`/`OPENSEARCH_PASSWORD` or `OPENSEARCH_API_KEY` for
  authenticated clusters.
- `BENCH_SYSTEMS=ragrep,lancedb` also runs the LanceDB embedded adapter. The
  selected `PYTHON` must have the `lancedb` package installed.
- `BENCH_SYSTEMS=ragrep,pgvector` also runs the pgvector adapter. The selected
  `PYTHON` must have `psycopg[binary]` and `pgvector` installed, and
  `PGVECTOR_DSN` must point at a Postgres database with the vector extension
  available.
- `BENCH_SYSTEMS=ragrep,chroma` also runs the Chroma embedded adapter. The
  selected `PYTHON` must have the `chromadb` package installed.
- `BENCH_SYSTEMS=ragrep,haystack` also runs the Haystack retrieval-layer
  adapter. The selected `PYTHON` must have `haystack-ai` installed.
- `BENCH_SYSTEMS=ragrep,llamaindex` also runs the LlamaIndex retrieval-layer
  adapter. The selected `PYTHON` must have `llama-index-core` installed.

Comparison lanes:

| Lane | Systems | Latency Meaning |
|---|---|---|
| `product` | `ragrep`, `qdrant`, `milvus`, `weaviate`, `chroma`, `lancedb`, `vespa`, `opensearch`, and `pgvector` | Product retrieval surface over the shared corpus and embeddings. |
| `ann_lower_bound` | `faiss`, `hnswlib`, `usearch`, `turbovec` | Raw ANN-library lower bound over `query_vectors.jsonl`; ragrep is intentionally not given a vector-query bypass. |
| `framework` | `haystack`, `llamaindex` | Framework retrieval-layer overhead over the same precomputed query vectors. |

Provider embeddings are not a load variable in retrieval-only comparisons:

- Competitor adapters read precomputed query embeddings from
  `bundle/query_vectors.jsonl`; `ragrep bench embed-queries` exports that file
  with provider batch APIs when the selected embedder supports them.
- Ragrep load keeps using real `/search`; use `BENCH_RAGREP_LOAD_CACHE=warm` so
  every benchmark query is already in ragrep's query embedding cache before k6
  starts.
- `BENCH_RAGREP_LOAD_CACHE=disabled` is a separate provider-latency drill and
  should not be mixed into retrieval-only scoreboards.

Profiles:

| Profile | Documents | Queries | Duration | RPS | Purpose |
|---|---:|---:|---|---:|---|
| `smoke` | 1,000 plus selected qrel docs | 20 | 1s | 1 | Prove wiring. |
| `standard` | 10,000 plus selected qrel docs | 100 | 30s | 25 | Local comparative baseline. |
| `full` | all docs | all test queries | 60s | 50 | Expensive local run. |

Benchmark modes:

- Ragrep `BENCH_EVAL_MODES` / `BENCH_LOAD_MODES` accept `semantic`, `hybrid`,
  `grep`, `filtered`, and `batch`.
- `filtered` is benchmark shorthand for hybrid `/search` with
  `BENCH_FILTER`, default `folder_id=beir-0`.
- `batch` posts to `/search/batch` with `BENCH_BATCH_LEGS`, default `2`, over
  the same benchmark index.
- Competitor adapters use `BENCH_ADAPTER_MODES`, default `vector`. Requested
  feature modes such as `vector_filtered`, `vector_batch`, and
  `vector_filtered_batch` are recorded as `unsupported` unless the adapter
  emits a native row for that exact mode.

HNSW tuning:

- `BENCH_HNSW_EF_CONSTRUCTION` and `BENCH_HNSW_EF_SEARCH` default to ragrep's
  configured HNSW defaults, `200` and `512`.
- `BENCH_HNSW_EXACT_CANDIDATE_LIMIT` is unset by default, so HNSW exact-scores
  configured candidate sets for recall-first behavior. Set it only when
  deliberately measuring the opt-in broad-candidate ANN fallback; the summary
  records the value for quality/latency comparison.

Ragrep load cache mode:

- `BENCH_RAGREP_LOAD_CACHE=warm` is the default. Before ragrep load starts, the
  harness sends one semantic `/search` per benchmark query so semantic/hybrid
  load measures ragrep retrieval on its own server-side query embedding cache.
  This is the fair comparison against competitor adapters, which run load from
  exported `query_vectors.jsonl`.
- `BENCH_RAGREP_LOAD_CACHE=quality` preserves the older behavior: quality runs
  may warm the cache before load when they use the same semantic/hybrid query
  set, but the harness does not add an explicit warmup pass.
- `BENCH_RAGREP_LOAD_CACHE=disabled` starts ragrep with
  `RAGREP_QUERY_CACHE_SIZE=0`, so repeated semantic/hybrid load calls keep
  hitting the configured provider. Use this only for provider-latency and
  breaker experiments, not for vector-store latency comparisons.

Shared ingest embedding cache:

- `BENCH_SHARED_EMBED_CACHE_DIR` defaults to
  `<BENCH_OUT_DIR>/.embed-cache`. Before each case ingests, the harness seeds
  the case-local `index/embed_cache` from this shared directory; after ingest it
  copies the case cache back. This keeps runtime indexes isolated while avoiding
  repeated provider calls when the same dataset/model is rebuilt for Flat and
  HNSW, or when a quality gate is rerun into the same output root.
- The shared cache key includes embedding mode, model name, runtime dimension,
  and expansion mode. The ragrep cache file also stores the vector dimension in
  its header and fails on mismatch, so a wrong-dimensional cache is not silently
  reused.
- This is a document-ingest cache only. It does not prewarm query-time
  embeddings for load tests; use `BENCH_RAGREP_LOAD_CACHE=warm` for that.
- To force a cold provider-backed ingest, delete the shared cache directory or
  point `BENCH_SHARED_EMBED_CACHE_DIR` at an empty temporary directory.

Quick validation:

```bash
PYTHON=python3 \
PORT=18180 \
BENCH_PROFILE=smoke \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Extensive local baseline:

```bash
PYTHON=python3 \
PORT=18181 \
BENCH_PROFILE=standard \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=flat,hnsw \
BENCH_EMBEDDING_MODE=fastembed \
BENCH_FASTEMBED_MODEL=all-MiniLM-L6-v2 \
BENCH_EMBED_DIM=3072 \
BENCH_EVAL_MODES=semantic,hybrid,grep,filtered,batch \
BENCH_LOAD_MODES=semantic,hybrid,filtered,batch \
BENCH_FILTER=folder_id=beir-0 \
BENCH_BATCH_LEGS=2 \
BENCH_DURATION=30s \
BENCH_RPS=25 \
make bench
```

Full 10-dataset ragrep axis:

```bash
PYTHON=python3 \
PORT=18182 \
BENCH_PROFILE=standard \
BENCH_DATASETS=matrix \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=fastembed \
BENCH_FASTEMBED_MODEL=all-MiniLM-L6-v2 \
BENCH_EMBED_DIM=3072 \
BENCH_EVAL_MODES=semantic,hybrid,grep,filtered,batch \
BENCH_LOAD_MODES=semantic,hybrid,filtered,batch \
BENCH_FILTER=folder_id=beir-0 \
BENCH_BATCH_LEGS=2 \
BENCH_DURATION=30s \
BENCH_RPS=25 \
make bench
```

Qdrant local-client smoke:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
QDRANT_LOCAL_PATH=rust/tests/perf/bench/out/qdrant-local \
PORT=18183 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,qdrant \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=hash \
BENCH_DOC_LIMIT=100 \
BENCH_QUERY_LIMIT=5 \
BENCH_DURATION=1s \
BENCH_RPS=1 \
make bench
```

Milvus Lite smoke:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
MILVUS_LITE_PATH=rust/tests/perf/bench/out/milvus-lite \
PORT=18184 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,milvus \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=hash \
BENCH_DOC_LIMIT=100 \
BENCH_QUERY_LIMIT=5 \
BENCH_DURATION=1s \
BENCH_RPS=1 \
make bench
```

Weaviate embedded smoke:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
WEAVIATE_EMBEDDED_PATH=rust/tests/perf/bench/out/weaviate-embedded \
WEAVIATE_EMBEDDED_PORT=18083 \
WEAVIATE_EMBEDDED_GRPC_PORT=18084 \
PORT=18185 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,weaviate \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=hash \
BENCH_DOC_LIMIT=100 \
BENCH_QUERY_LIMIT=5 \
BENCH_DURATION=1s \
BENCH_RPS=1 \
make bench
```

Direct ANN library smoke:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
PORT=18186 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=hnswlib,faiss,usearch,turbovec \
BENCH_DATASETS=matrix \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=hash \
BENCH_DOC_LIMIT=100 \
BENCH_QUERY_LIMIT=5 \
BENCH_DURATION=1s \
BENCH_RPS=1 \
make bench
```

Direct ANN native feature smoke:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
PORT=18187 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=hnswlib,faiss,usearch,turbovec \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=hash \
BENCH_DOC_LIMIT=100 \
BENCH_QUERY_LIMIT=5 \
BENCH_DURATION=1s \
BENCH_RPS=1 \
ANN_MODES=vector,vector_filtered,vector_batch,vector_filtered_batch \
ANN_FILTER=folder_id=beir-0 \
ANN_BATCH_SIZE=8 \
make bench
```

Prepared standard-dataset records deterministically partition the synthetic
BEIR `folder_id` metadata into values `beir-0..3`; direct ANN filtered lanes
default to `ANN_FILTER=folder_id=beir-0` so the filtered path is selective.
Override `ANN_FILTER` when a dataset has a better native metadata predicate to
test.

ANN feature lanes are native-only: unsupported filtered or batch modes are
recorded in adapter metadata as `unsupported`/`skipped` and omitted from numeric
scoreboards instead of being emulated with client-side post-filtering or loops.
For product and framework adapters, set
`BENCH_ADAPTER_MODES=vector,vector_filtered,vector_batch,vector_filtered_batch`
to record unsupported feature lanes explicitly in adapter metadata unless the
adapter emits a native row for that mode.

Adapter invocation is shared with the load harness
(`rust/tests/perf/adapters/invoke.sh`): every adapter runs under
`perf/adapters/runner.py`, which writes `run.log`, samples adapter process-tree
RSS into `memory.csv`/`memory_summary.json`, records a failure `case.json` when
an adapter dies without writing one, and enforces
`BENCH_ADAPTER_TIMEOUT_SECONDS` (default `0`, disabled).
`BENCH_MEMORY_INTERVAL_MS` (default `1000`) controls the RSS sample interval.
`ANN_MODES`, `ANN_FILTER`, and `ANN_BATCH_SIZE` default to
`BENCH_ADAPTER_MODES`, `BENCH_FILTER`, and `BENCH_BATCH_LEGS` when unset.

`BENCH_FASTEMBED_MODEL` defaults to `all-MiniLM-L6-v2` for benchmark runs
because it supports explicit batching. The quantized `all-MiniLM-L6-v2-q` model
is still useful for tiny smoke tests, but benchmark-scale ingest is slower
because FastEmbed does not allow explicit batching with dynamic quantization.

Voyage benchmark runs:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
RAGREP_EMBED_QUERY_TIMEOUT_MS=30000 \
PORT=18187 \
BENCH_PROFILE=standard \
BENCH_SYSTEMS=ragrep,qdrant,weaviate,milvus,hnswlib,faiss,usearch,turbovec,chroma,lancedb,haystack,llamaindex \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=voyage \
BENCH_VOYAGE_MODEL=voyage-4-large \
BENCH_DOC_LIMIT=20000 \
BENCH_QUERY_LIMIT=200 \
BENCH_EVAL_MODES=semantic,hybrid \
BENCH_LOAD_MODES=semantic,hybrid \
BENCH_RAGREP_LOAD_CACHE=warm \
BENCH_DURATION=60s \
BENCH_RPS=50 \
make bench
```

Voyage mode uses the configured Voyage model's native dimension by default
(`voyage-4-large` currently defaults to 1024 dimensions). Set
`BENCH_VOYAGE_RUNTIME_DIM` only when you intentionally want ragrep to tile the
native vectors to a larger runtime dimension for storage/search cost testing.
For larger provider-backed query exports, set `RAGREP_EMBED_QUERY_TIMEOUT_MS`
high enough for remote embedding latency.

To compare two embedding models (for example `voyage-4` and
`voyage-4-large`) before switching, use `BENCH_DENSE_KINDS=flat,hnsw`,
`BENCH_SYSTEMS=ragrep`, `BENCH_EVAL_MODES=semantic,hybrid`, and
`BENCH_LOAD_MODES=` so the run answers quality first. To evaluate your own
corpus, stage a BEIR-format directory under `BENCH_DATA_DIR`; the importer uses
that local dataset when `<BENCH_DATA_DIR>/<dataset>/corpus.jsonl` already
exists.
Validate the staged corpus before the provider-backed run:

```bash
python3 rust/tests/perf/bench/beir/validate.py \
  --data-dir /path/to/beir-root \
  --dataset my-corpus \
  --split test
```

After both model runs complete, use `rust/tests/perf/bench/compare_quality.py` to
write the cross-run model delta and same-run Flat-to-HNSW delta report:

```bash
python3 rust/tests/perf/bench/compare_quality.py \
  --baseline rust/tests/perf/bench/out/<voyage-4-run> \
  --candidate rust/tests/perf/bench/out/<voyage-4-large-run> \
  --baseline-label voyage-4 \
  --candidate-label voyage-4-large \
  --systems ragrep \
  --modes semantic,hybrid \
  --require-matched-samples \
  --out rust/tests/perf/bench/out/<voyage-4-large-run>/quality-gate.md
```

Full runs can write large local indexes, especially with `runtime_dim=3072`.
During a run each case keeps its prepared bundle under
`rust/tests/perf/bench/out/<timestamp>/<case>/bundle/` so competitor adapters can
reuse the same `documents.jsonl`, `vectors.jsonl`, `query_vectors.jsonl`,
`queries.tsv`, `qrels.json`, `case.json`, raw records, and ragrep config.
`make load` exports the same adapter bundle shape for product-shaped synthetic
capacity runs; the shell runners remain separate, while adapters and summary
helpers share the bundle and feature-mode contracts.

The harness applies the same retention policy as `make load`. After the final
`summary.md` is written it always copies compact evidence into
`reports/cases/<case>/` — `case.json`, `prepared.json`, `ready.json`,
`status.txt`, the ingest log, cache-warm metadata, the metrics snapshots,
`quality-*.json`, `load-*.json`, and adapter `case.json` / `quality-*.json` /
`load-*.json` / `memory_summary.json` files — then deletes the raw case
directories that hold the bundle (including the generated index and raw
records), server and adapter logs, memory CSV samples, and in-case adapter
stores. Set `BENCH_KEEP_RAW=1` to keep every raw artifact, or
`BENCH_KEEP_FAILED_RAW=1` to keep raw artifacts only for failed cases. A case
counts as failed if it did not reach `complete`, a declared quality eval
produced no metrics, a declared k6 load mode produced no or fully-failed
results, or a competitor adapter did not complete. Document embeddings survive
compaction via the shared embed cache, so reruns stay cheap.
`summarize.py --run-dir <run>` and `compare_quality.py` read raw case
directories when present and fall back to `reports/cases/` after compaction, so
the quality gate works on compacted runs. A run that aborts before completion
never reaches the cleanup step and keeps its raw case directories.

Generated summaries group load results by lane and include:

- `latency_scope`: normally `retrieval_only`; `provider_included` only when
  ragrep cache is disabled.
- `query_source`: `ragrep_cache:<mode>` for ragrep or `query_vectors.jsonl` for
  adapters.
- `provider_model` and `provider_dim`: the embedding model and vector dimension
  used for the shared corpus/query vectors.
- `cache_state`: whether ragrep queries were warmed or adapter vectors were
  precomputed.
- `Shared embed cache`: whether the case-local ingest cache was seeded from the
  shared document-embedding cache and how many cache files existed before and
  after ingest.
- `Delta vs ragrep semantic p95`: per-case p95 delta from ragrep semantic load.
- `Ragrep Stage Timing`: coarse Prometheus stage p50/p95/p99 deltas from the
  load window for ragrep rows only. Benchmark runs report scenario `all`.

Important comparison rules:

- Use the same imported corpus, query set, qrels, embedding model, and runtime
  dimension for ragrep and competitors.
- Smoke runs use `qrel_closed_plus_filler` sampling: all positive qrel documents
  for selected queries are included before filler documents are added. Treat
  those metrics as sampled-corpus ranking evidence, not full-corpus recall.
- Treat qrels metrics and load metrics separately. A low-latency system with bad
  recall is not a better retriever.
- Treat provider latency and retrieval latency separately. Competitor adapters
  use precomputed query vectors; comparable ragrep load should use
  `BENCH_RAGREP_LOAD_CACHE=warm`. Use `disabled` for explicit provider-latency
  drills.
- Compare products, ANN libraries, and frameworks in their own lanes. ANN rows
  are useful lower bounds, not product-equivalent competitors, because ragrep
  keeps paying its HTTP/request/search formatting overhead through `/search`.
- `/ready` HTTP 200 is not enough; this harness checks `chunks > 0` and a
  non-empty generation before testing.
- Adapter failures are recorded under `systems/<adapter>/case.json` instead of
  being silently skipped.
