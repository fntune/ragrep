# Milvus Benchmark Adapter

This adapter imports ragrep's exported document/query vectors into Milvus, then
runs vector search with precomputed query embeddings.

Execution modes:

- REST mode uses a live Milvus service through the Milvus v2 REST API.
- Lite mode is selected by `MILVUS_LITE_PATH` and uses `pymilvus` plus
  `milvus-lite` with one local `.db` file per run case.

Lite mode is useful for adapter smoke and vector-quality parity without Docker.
It is not a live Milvus-server latency measurement.

Run Milvus, then set:

```bash
export MILVUS_URL=http://127.0.0.1:19530
```

For authenticated deployments, also set `MILVUS_TOKEN`.

Example:

```bash
PYTHON=python3 \
PORT=18196 \
MILVUS_URL="$MILVUS_URL" \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,milvus \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Defaults:

- `MILVUS_URL=http://127.0.0.1:19530`
- `MILVUS_METRIC=COSINE`

Run Lite mode:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
PORT=18197 \
MILVUS_LITE_PATH=rust/tests/perf/bench/out/milvus-lite \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,milvus \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

The selected Python must have `pymilvus` and `milvus-lite` installed. On current
Python 3.12 environments, Milvus Lite may also require `setuptools<81` because
it imports `pkg_resources`.
