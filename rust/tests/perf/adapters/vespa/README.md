# Vespa Benchmark Adapter

This adapter imports ragrep's exported document/query vectors into a Vespa app
with a dense tensor field and runs `nearestNeighbor` queries at the retrieval
layer.

The adapter writes a Vespa application package under each adapter output
directory as `application/`. Deploy that package before running against a live
Vespa endpoint:

```bash
vespa deploy rust/tests/perf/bench/out/<run>/<case>/systems/vespa/application
export VESPA_ENDPOINT=http://127.0.0.1:8080
```

Example:

```bash
PYTHON=python3 \
PORT=18198 \
VESPA_ENDPOINT="$VESPA_ENDPOINT" \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,vespa \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Defaults:

- `VESPA_ENDPOINT=http://127.0.0.1:8080`
- `VESPA_NAMESPACE=ragrep`
- `VESPA_DOCTYPE=bench`
