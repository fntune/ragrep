# Benchmarks

The benchmark tools require Python 3.10 or later. Use `python3` from `PATH`.

[See the Mac and Linux SciFact measurements](SCIFACT.md) for real model latency, CPU time, memory, and labeled relevance. The scripts for those measurements require Python 3.11 or later.

## 1. Offline latency

Measured 2026-11-29 on `7f650c6`, using synthetic vectors and offline requests.
This table is a historical baseline. The grep timings use the previous workload.

- **Machine:** a Linux cloud VM, Intel Xeon @ 2.10 GHz, 4 vCPU, 15 GB RAM.
  The benchmark client runs on the same 4 cores as the server.
- **Toolchain:** rustc 1.97.0, Python 3.13.
- **Corpus:** the version of `rust/tests/perf/load/generate_corpus.py` at that revision, with the
  `synthetic_dense` embedder: deterministic 1024-dimension unit vectors.
- **Index:** flat (exact) or HNSW (`ef_construction` 200, `ef_search` 512).
- **Load:** 2,000 measured requests per mode after 200 warm-up requests,
  4 concurrent HTTP connections, top 10 results, full HTTP round trip.
- **Caches off:** every server-side cache is set to 0, including the query
  embedding cache and the HNSW and dense result caches, so each request does
  the full search.
- **Filter:** `hybrid + filter` uses `portal_id=800`, which matches about half
  the corpus. That is a broad filter; selective filters are cheaper.

p50 / p95 latency in ms, caches off:

| Chunks | Index | Ingest | Index size | semantic | hybrid | hybrid + filter | grep |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | flat | 0.4 s | 58 MB | 5.1 / 13.9 | 5.4 / 15.6 | 3.4 / 8.4 | 1.3 / 3.0 |
| 10,000 | hnsw | 2.5 s | 59 MB | 2.0 / 3.9 | 2.2 / 4.3 | 3.0 / 6.7 | 1.2 / 2.8 |
| 100,000 | flat | 4.4 s | 580 MB | 36.9 / 107 | 37.4 / 115 | 31.1 / 83 | 3.1 / 19.4 |
| 100,000 | hnsw | 58.6 s | 594 MB | 3.1 / 6.2 | 3.3 / 6.7 | 31.4 / 92 | 3.5 / 21 |
| 300,000 | flat | 17.4 s | 1,746 MB | 94.5 / 308 | 97.2 / 258 | 84.3 / 183 | 10.1 / 65 |
| 300,000 | hnsw | 228.0 s | 1,787 MB | 3.3 / 6.0 | 4.4 / 7.9 | 26.7 / 50 | 8.5 / 54 |

What it shows:

- **HNSW keeps semantic search near 3 ms p50 from 100,000 to 300,000 chunks,**
  while flat (exact) search grows with the corpus. The price is build time:
  about 4 minutes for 300,000 chunks on this machine, against 17 seconds flat.
- With HNSW, hybrid adds 0.2 to 1.1 ms p50 over semantic for the BM25 pass
  and fusion.
- A broad filter costs more than an unfiltered query with HNSW, because HNSW
  filters after the vector search. Declare hot filter keys in
  `metadata_indexes` and prefer selective filters.
- `grep` counts every match by default, so broad terms scan the corpus.
- With caches on, repeated queries answer in about 0.8 to 1 ms p50 at 3,300
  to 4,700 requests per second. Most of that is loopback HTTP and the Python
  client.

What it does not show:

- Retrieval quality. Synthetic vectors say nothing about relevance; see part 2.
- ragrep's HNSW recall on this corpus, which was not measured. For context,
  hnswlib with the same parameters (M 16) on the same exported vectors reached
  recall@10 of 0.88 at 100,000 and 0.79 at 300,000 chunks. Random unit vectors
  are a hard case for HNSW.
- Variance. Each row is one run, with 12 distinct queries and 6 grep terms
  repeated.

The current command uses a new corpus and grep term list. It does not reproduce
the historical table. Run the current workload with:

```bash
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
python3 scripts/bench/latency.py --chunks 10000,100000,300000 --dense flat,hnsw --caches off
```

`make bench-latency` runs a smaller default. Add `--caches on,off` for both
cache states. For an in-process lower bound with FAISS and hnswlib on the same
vectors (needs `numpy`, `faiss-cpu` and `hnswlib`), run
`python3 scripts/bench/ann_lower_bound.py` on a flat index's `embeddings.bin`. Its
numbers have no HTTP, BM25 or fusion, so they are not product equivalents.

## 2. Retrieval quality against vector databases

Recorded on 2026-06-09 with real embeddings on three BEIR datasets. Rerunning it
needs a Voyage API key, the BEIR downloads and the competitor Python packages.

- **Embeddings:** Voyage `voyage-4-large`, native 1024 dimensions. Every system
  gets the same document and query vectors.
- **Sample:** 200 queries per dataset that have relevance labels, plus their
  labeled documents and filler up to 20,000 documents.
- **ragrep:** HNSW (`ef_construction` 200, `ef_search` 512), queried through its
  normal `/search` path.
- **Machine:** macOS. The exact hardware was not recorded with this run.

| Dataset | ragrep semantic nDCG@10 | ragrep hybrid nDCG@10 | Vector systems nDCG@10 |
|---|---:|---:|---:|
| SciFact | 0.8117 | 0.6596 | 0.8127 |
| NFCorpus | 0.4280 | 0.3780 | 0.4234 to 0.4294 |
| FiQA | 0.7969 | 0.4860 | 0.7975 to 0.8023 |

"Vector systems" is the range across the other systems in the run that scored
these queries on the same vectors: Qdrant (local client), Weaviate (embedded),
Milvus Lite, Chroma, LanceDB, Haystack, LlamaIndex, FAISS, hnswlib, USearch and
TurboVec. LlamaIndex failed to import for FiQA in that environment.

What this shows and what it does not:

- ragrep's dense retrieval matches the vector systems given the same vectors,
  within 0.006 nDCG@10. That is the expected result: it shows ragrep's HNSW and
  result formatting lose nothing, not that ragrep ranks better.
- Hybrid scored lower than semantic here. These BEIR queries are mostly
  natural-language questions, so fusing in BM25 likely adds more noise than
  signal. Hybrid is meant for corpora full of identifiers, codes and names.
  Measure on your own data before choosing a default mode.
- This run also recorded latency at 50 requests per second, but ragrep's rows
  were served from its warm result caches while the other systems searched each
  time. Those numbers are not a like-for-like comparison, so they are left out
  until a rerun with ragrep's caches off (`BENCH_RAGREP_LOAD_CACHE=disabled`
  plus `RAGREP_HNSW_SEARCH_CACHE_SIZE=0` and `RAGREP_DENSE_SEARCH_CACHE_SIZE=0`).

To rerun it (see [the harness README](../rust/tests/perf/bench/README.md) for
every option):

```bash
make perf-venv                       # competitor adapters, Python 3.12 via uv
export VOYAGE_API_KEY=...
PYTHON=rust/tests/perf/.venv/bin/python3 \
RAGREP_EMBED_QUERY_TIMEOUT_MS=30000 \
BENCH_PROFILE=standard \
BENCH_SYSTEMS=ragrep,qdrant,weaviate,milvus,hnswlib,faiss,usearch,turbovec,chroma,lancedb,haystack,llamaindex \
BENCH_DATASETS=scifact,nfcorpus,fiqa \
BENCH_DENSE_KINDS=hnsw \
BENCH_EMBEDDING_MODE=voyage \
BENCH_VOYAGE_MODEL=voyage-4-large \
BENCH_DOC_LIMIT=20000 \
BENCH_QUERY_LIMIT=200 \
BENCH_EVAL_MODES=semantic,hybrid \
BENCH_LOAD_MODES=semantic,hybrid \
BENCH_RAGREP_LOAD_CACHE=warm \
BENCH_DURATION=60s \
BENCH_RPS=50 \
make bench                           # needs k6 on PATH
```

## Rules for adding results

- Feed every system the same precomputed vectors.
- Keep lexical, vector, hybrid, filtered and batch scenarios separate. A system
  gets no credit for a path it did not run.
- Report ragrep flat and HNSW as separate rows.
- Keep vector databases, ANN libraries and RAG frameworks in separate lanes.
  ANN rows are lower bounds, not product equivalents.
- Say whether caches were warm, cold or off.
- Record overloads and failed runs instead of tuning them away.
- Write down the date, commit, machine and command with every table.

The adapters for OpenSearch, Vespa and pgvector exist but have not run against
live services, so they have no rows here yet.
