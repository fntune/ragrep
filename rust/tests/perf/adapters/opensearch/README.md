# OpenSearch Benchmark Adapter

This adapter imports ragrep's exported document/query vectors into an OpenSearch
index with a `knn_vector` field, then runs vector retrieval with the OpenSearch
`knn` query.

Run OpenSearch with the k-NN plugin enabled, then set:

```bash
export OPENSEARCH_URL=http://127.0.0.1:9200
```

Set `OPENSEARCH_USERNAME` and `OPENSEARCH_PASSWORD`, or `OPENSEARCH_API_KEY`,
for authenticated clusters.

Example:

```bash
PYTHON=python3 \
PORT=18197 \
OPENSEARCH_URL="$OPENSEARCH_URL" \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,opensearch \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Defaults:

- `OPENSEARCH_URL=http://127.0.0.1:9200`
- `OPENSEARCH_METRIC=cosinesimil`
