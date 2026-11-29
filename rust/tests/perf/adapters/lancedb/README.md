# LanceDB Adapter

Install `lancedb` in the Python environment selected by `PYTHON`.

The adapter:

- uses LanceDB's embedded Python SDK;
- creates one local database/table per run case;
- ingests `vectors.jsonl` rows as table rows with `record_id` as the
  qrels-comparable document id;
- queries with `query_vectors.jsonl` and the same `top_k` as ragrep quality
  evaluation;
- emits `quality-vector.json` and `load-vector.json`;
- records LanceDB version, database size, ingest time, metric, and index mode.

Run it through the main harness:

```bash
PYTHON=/path/to/python3-with-lancedb \
BENCH_SYSTEMS=ragrep,lancedb \
BENCH_PROFILE=smoke \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Default mode is exact vector search over the local table. Set
`LANCEDB_CREATE_INDEX=1` to build a LanceDB vector index, and set
`LANCEDB_BYPASS_INDEX=1` when you intentionally want exact ground-truth scans
even when an index exists.

The adapter writes under
`rust/tests/perf/bench/out/<timestamp>/<case>/systems/lancedb/`. If `lancedb` is not
installed, the harness records a failed adapter `case.json` and keeps the ragrep
case result.
