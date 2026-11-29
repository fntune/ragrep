# Weaviate Benchmark Adapter

This adapter imports ragrep's exported document/query vectors into Weaviate with
self-provided vectors, then queries with `nearVector`.

Execution modes:

- HTTP mode uses a live Weaviate service through Weaviate's HTTP APIs.
- Embedded mode is selected by `WEAVIATE_EMBEDDED_PATH`; it uses
  `weaviate-client` to start an embedded Weaviate binary, then reuses the same
  HTTP API path as live mode.

Embedded mode is useful for adapter smoke and vector-quality parity without
Docker. It is not a live Weaviate-service latency measurement.

Run a Weaviate instance, then set:

```bash
export WEAVIATE_URL=http://127.0.0.1:8080
```

For Weaviate Cloud, also set `WEAVIATE_API_KEY`.

Example:

```bash
PYTHON=python3 \
PORT=18195 \
WEAVIATE_URL="$WEAVIATE_URL" \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,weaviate \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Defaults:

- `WEAVIATE_DISTANCE=cosine`
- `WEAVIATE_URL=http://127.0.0.1:8080`

Run embedded mode:

```bash
PYTHON=rust/tests/perf/.venv/bin/python3 \
PORT=18198 \
WEAVIATE_EMBEDDED_PATH=rust/tests/perf/bench/out/weaviate-embedded \
WEAVIATE_EMBEDDED_PORT=18083 \
WEAVIATE_EMBEDDED_GRPC_PORT=18084 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,weaviate \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

The selected Python must have `weaviate-client` installed. The first embedded
run may download the Weaviate binary into `WEAVIATE_EMBEDDED_BINARY_PATH` or the
default `rust/tests/perf/bench/out/weaviate-embedded/bin` path.
