# Roadmap and known limits

## Known limits

- **Accepted work is not cancellable.** Search runs on blocking threads. A
  request that times out at the HTTP layer can keep using a thread, CPU and
  embedding-provider quota until its provider call returns. Admission control
  sheds excess load early, but it does not stop work it already accepted.
- **The inflight cap is a ceiling, not a tuned number.** `RAGREP_MAX_INFLIGHT`
  defaults to `256`. Pick your own value from a load test on your corpus,
  embedder and hardware.
- **Flat dense search scales with corpus size.** The default `dense_kind =
  "flat"` is exact and fast for small corpora, but its latency grows with
  `chunks x dim`. Switch to `hnsw` for large corpora. HNSW builds are much
  slower (minutes at a few hundred thousand chunks), and HNSW applies filters
  after the vector search, with overfetch.
- **Exact grep counts scan the corpus.** Default `grep` reports
  `total_matches`, which scans every eligible chunk for broad terms. Pass
  `total_matches=false` over HTTP for a page-only path that stops early.
- **Rerank is not hardened.** The Voyage reranker builds a client per call and
  has no load coverage. It is on whenever `config.toml` has no `[reranker]`
  table; set `provider = "none"` to turn it off.
- **One writer per index.** The index is a local volume with no replication
  protocol. Serve from read-only replicas (`RAGREP_PROFILE=prod`) and publish
  generations from one place.
- **Prebuilt CLI platforms.** The release workflow targets Linux x86_64,
  Linux ARM64 and Apple Silicon macOS. Other platforms need a source build.

## Planned

- Deadline-aware search: carry a per-request budget through embedding, rerank
  and retrieval so timed-out work stops promptly.
- A pooled, load-tested rerank client.
- A documented index-distribution recipe for several read-only replicas
  (shared volume, copy-on-boot, or object storage).
- Parallel batch legs with a calibrated admission model.
- Live-service benchmark rows for OpenSearch, Vespa and pgvector.
