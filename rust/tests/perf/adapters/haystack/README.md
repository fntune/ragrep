# Haystack Benchmark Adapter

This adapter imports ragrep's exported `vectors.jsonl` and `query_vectors.jsonl`
into Haystack's in-memory document store and runs `InMemoryEmbeddingRetriever`
with precomputed query embeddings.

Install dependency in the selected benchmark Python environment:

```bash
python -m pip install haystack-ai
```

Example:

```bash
PYTHON=/path/to/python3 \
PORT=18193 \
BENCH_PROFILE=smoke \
BENCH_SYSTEMS=ragrep,haystack \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

Set `HAYSTACK_SIMILARITY=cosine|dot_product` to choose the in-memory store
similarity function. The default is `cosine`.
