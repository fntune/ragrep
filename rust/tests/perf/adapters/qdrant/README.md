# Qdrant Adapter

The HTTP adapter measures a Qdrant server at `QDRANT_URL`
(default `http://127.0.0.1:6333`).

The HTTP adapter:

- uses Qdrant's REST API directly, with no Python SDK dependency;
- creates one collection per run case;
- ingests `vectors.jsonl` rows as points, using the exported chunk id as point
  payload and a deterministic UUID as the Qdrant point id;
- queries with `query_vectors.jsonl` and the same `top_k` as ragrep quality
  evaluation;
- emits `quality-vector.json` and `load-vector.json`;
- records collection size, ingest time, Qdrant image/version, and HNSW params.

Local-client mode:

- is selected by setting `QDRANT_LOCAL_PATH`;
- requires the selected `PYTHON` to have `qdrant-client` installed;
- uses QdrantClient's local persisted store instead of the REST service;
- records `execution = "local-client"` in `case.json`;
- is useful for adapter smoke and retrieval metric parity, but is not a live
  Qdrant-server latency measurement.

Run it through the main harness:

```bash
PYTHON=python3 \
QDRANT_URL=http://127.0.0.1:6333 \
BENCH_SYSTEMS=ragrep,qdrant \
BENCH_PROFILE=smoke \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Run local-client smoke through the main harness:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
QDRANT_LOCAL_PATH=rust/tests/perf/bench/out/qdrant-local \
BENCH_SYSTEMS=ragrep,qdrant \
BENCH_PROFILE=smoke \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

The adapter writes under
`rust/tests/perf/bench/out/<timestamp>/<case>/systems/qdrant/`. If Qdrant is not
reachable, the harness records a failed adapter `case.json` and keeps the ragrep
case result.
