# Chroma Adapter

Install `chromadb` in the Python environment selected by `PYTHON`.

The adapter:

- uses Chroma's local `PersistentClient`;
- creates one collection per run case;
- ingests `vectors.jsonl` rows with caller-supplied embeddings;
- stores scalar payload fields plus the original metadata as `metadata_json`;
- queries with `query_vectors.jsonl` and the same `top_k` as ragrep quality
  evaluation;
- emits `quality-vector.json` and `load-vector.json`;
- records Chroma version, collection space, database size, and ingest time.

Run it through the main harness:

```bash
PYTHON=/path/to/python3-with-chromadb \
BENCH_SYSTEMS=ragrep,chroma \
BENCH_PROFILE=smoke \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

The adapter defaults to `CHROMA_SPACE=cosine`, matching the normalized benchmark
vectors. Use `CHROMA_SPACE=ip` or `CHROMA_SPACE=l2` only for explicit distance
experiments.

The adapter writes under
`rust/tests/perf/bench/out/<timestamp>/<case>/systems/chroma/`. If `chromadb` is not
installed, the harness records a failed adapter `case.json` and keeps the ragrep
case result.
