# LlamaIndex Adapter

Install `llama-index-core` in the Python environment selected by `PYTHON`.

The adapter:

- uses LlamaIndex `TextNode`, `SimpleVectorStore`, and `VectorStoreQuery`;
- ingests `vectors.jsonl` rows as nodes with caller-supplied embeddings;
- queries with `query_vectors.jsonl`;
- evaluates retrieved `record_id` values against qrels;
- emits `quality-vector.json` and `load-vector.json`;
- records LlamaIndex version, vector-store query mode, ingest time, and corpus
  size.

This is intentionally a retrieval-layer benchmark. It does not score LLM answer
generation, response synthesis, tool use, or prompt quality.

Run it through the main harness:

```bash
PYTHON=/path/to/python3-with-llama-index-core \
BENCH_SYSTEMS=ragrep,llamaindex \
BENCH_PROFILE=smoke \
BENCH_DATASETS=scifact \
BENCH_DENSE_KINDS=hnsw \
make bench
```

The adapter defaults to `LLAMAINDEX_MODE=default`, matching LlamaIndex's simple
vector-store query path.
