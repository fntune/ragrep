# pgvector Benchmark Adapter

This adapter imports ragrep's exported document/query vectors into Postgres with
the pgvector extension and runs vector retrieval with precomputed query
embeddings.

Install dependencies in the selected benchmark Python environment:

```bash
python -m pip install "psycopg[binary]" pgvector
```

Run a local Postgres database with the pgvector extension available, then set:

```bash
export PGVECTOR_DSN='postgresql://postgres:postgres@127.0.0.1:5432/ragrep_bench'
```

Example:

```bash
PYTHON=/path/to/python3 \
PORT=18194 \
PGVECTOR_DSN="$PGVECTOR_DSN" \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,pgvector \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Defaults:

- `PGVECTOR_METRIC=cosine`
- `PGVECTOR_INDEX_KIND=hnsw`
- `PGVECTOR_CREATE_EXTENSION=1`

Set `PGVECTOR_INDEX_KIND=none` for exact scan behavior.
