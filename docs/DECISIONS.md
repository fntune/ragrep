# Decisions

## 2026-11-15: Embed Images As Segments, With Bytes From The Caller

- **Decision:** A document carries `assets` (`id`, `image/*` mime, sha256 hex); the chunker makes one image segment with empty text per asset. `chunks.bin` version 2 adds one asset byte per record, plus the asset strings for an image segment; version 1 and `chunks.msgpack` still load. A publish asks `Source::asset` for the bytes of the images its embed cache misses, checks their sha256, and leaves out (and counts in `skipped_assets`) the segments whose bytes the source does not serve; a keyword engine never asks. The embed cache key is the sha256 of the key format, provider, model, dim, task format and the segment's part: the text the embedder sends, or the image mime and hash. The cache file name carries the dim, and a save removes the file of the old key layout. `gemini-embedding-2` takes the task as a text prefix, `outputDimensionality`, one `Content` per input, and inline image parts, at most 6 images per call.
- **Why:** The caller controls access to attachment bytes and can decrypt them before delivery. A text-only key gave every image segment the same key because its text is empty. A key that omits the dimension or task format can reuse incompatible vectors. The first HTTP 400 from `batchEmbedContents` with an image switches that embedder to one `embedContent` call per image input.
- **Measurement:** `ragrep bench keyword`, the same 100,000 records, five runs each of the binary before (8bfadcf) and after, alternated, load average 4.7-11.5. `chunks.bin` grows from 126.85 to 126.95 MB, the asset byte of each record. Publish 3.8-4.3 s for both. Lexical p95 0.30-0.34 ms before, 0.31-0.36 ms after. Footprint one second after the fourth republish: 224-254 MB before (median 229), 225-358 MB after (median 233); the 358 MB run repeats the 354 MB that the record below measured before this change. Peak footprint of the process: 362-390 MB before, 367-455 MB after.
- **Consequences:** A text reranker still scores an image segment by its empty text in hybrid search; rerank only text candidates if image recall in hybrid matters. The bytes of every new image of one publish stay in memory until the embed call returns.

## 2026-11-15: Map Chunks And Stage Publishes Off The Malloc Heap

- **Decision:** A generation stores its chunks in a versioned `chunks.bin` that the runtime maps and reads in place; the manifest names the chunk format, and a `chunks.msgpack` generation still loads, as a heap copy in the same format. A publish stages chunk records in anonymous mappings instead of a chunk list and unmaps them before it builds the new runtime. BM25 and the trigram grep index stay on the heap.
- **Why:** macOS malloc keeps freed blocks dirty and counted in the footprint, large blocks too: dropping 130 MB of 16 MiB heap blocks lowered malloc's `allocated` by 130 MB and the footprint by 0. The same drop from anonymous mappings lowered the footprint by 126 MB. Mapped chunk pages are clean file pages, outside the footprint.
- **Measurement:** `ragrep bench keyword`, the same 100,000 records, load average 9.5-13.8. Publish 4.4-4.6 s, republish 4.0-4.9 s, lexical p95 0.32-0.33 ms. Footprint one second after each of four republishes: 177-354 MB with the default allocator (two runs), 177-228 MB with `MallocAggressiveMadvise=1`. Peak during a republish: 247-479 MB. A 12-round run settled from 198 to 366 MB, about 1.5 MB more each round after the third.
- **Consequences:** The live heap after a publish is 138 MB (BM25 78 MB, grep and metadata indexes 60 MB). The allocator retains freed blocks, which also contribute to the footprint.

## 2026-11-15: Retain Fewer Generations In An Embedded Index

- **Decision:** An embedded caller sets `data.retain_generations = 1`; each publish prunes the embed cache to the new generation's content and serves the chunks and BM25 it built without reading them back. Do not call `malloc_zone_pressure_relief`.
- **Why:** With one retained generation, deleted text leaves the index directory at the next publish (unit test). Pressure relief changed the footprint by at most 1 MB, and never lowered it, in four macOS republishes, and libmalloc compiles its small-block relief out on iOS (`CONFIG_MADVISE_PRESSURE_RELIEF 0` in `src/platform.h`).
- **Measurement:** `ragrep bench keyword`, 100,000 synthetic records, macOS arm64 under load average 16-22. Publish 4.0-4.6 s, republish 4.2-6.6 s, lexical p95 0.31-0.33 ms. Footprint one second after each republish: 480-809 MB with the default allocator, 475-513 MB with `MallocAggressiveMadvise=1` (the iOS default). Before these changes it grew from 512 to 1,187 MB over four republishes.
- **Cause:** The live heap is about 355 MB: chunks 218 MB (101 MB of text), BM25 77 MB, trigram grep index 57 MB, metadata and position indexes 3 MB. A publish builds the new runtime while queries still read the old one, so the heap holds two runtimes, and the allocator keeps most of the freed pages.

## 2026-06-05: Observability is Prometheus-first

- **Decision:** Metrics come from `/metrics` and `/admin/metrics`. No
  OpenTelemetry for now.
- **Why:** Operators need reliable counters, gauges and histograms more than
  distributed tracing.
- **Consequences:** Metric names and label cardinality are part of the public
  operating contract. Request correlation uses `x-request-id` in edge logs.

## 2026-06-05: `/ready` reports process readiness, not a loaded corpus

- **Decision:** `/ready` returns `200` for an empty or degraded but serving
  process.
- **Why:** Probes should not flap a process that can still serve BM25 fallback
  or is waiting for its first generation.
- **Consequences:** Anything that needs searchable data checks `chunks` and
  `generation`, or uses the stricter endpoint below.

## 2026-06-08: Traffic readiness uses `/ready/loaded`

- **Decision:** `GET /ready/loaded` returns `200` only when a generation is
  loaded and `chunks > 0`. `/ready` stays permissive.
- **Why:** Load balancers need a non-2xx signal for an empty replica, and
  changing `/ready` would break its existing contract.
- **Consequences:** Point load-balancer health checks and rollout promotion at
  `/ready/loaded` when traffic needs data.

## 2026-06-05: Serving replicas are read-only unless a write model is chosen

- **Decision:** `RAGREP_PROFILE=prod` read-only serving is the expected
  production posture.
- **Why:** The index lives on a local volume with no sync protocol, so several
  replicas that each accept writes would diverge.
- **Consequences:** Horizontal serving needs a chosen way to distribute
  generations and reload replicas.

## 2026-06-05: Flat is the simple default, not a scaling promise

- **Decision:** `dense_kind = "flat"` stays the default.
- **Why:** Flat is exact and easy to reason about. HNSW should be chosen with
  recall and latency evidence for a given corpus.
- **Consequences:** Benchmarks report flat and HNSW as separate rows.

## 2026-06-05: The built-in load harness is for smoke tests and calibration

- **Decision:** `make load` is a release-binary smoke and calibration harness.
- **Why:** By default it uses a small synthetic corpus, no rerank and a narrow
  endpoint mix.
- **Consequences:** Green `make load` output is not capacity evidence for a
  real corpus or deployment.

## 2026-06-05: The inflight cap stays configurable

- **Decision:** Protected routes default to `256` inflight requests, overridden
  with `RAGREP_MAX_INFLIGHT`.
- **Why:** An overload crash first blamed on the cap came from expensive
  filtered work queueing behind non-cancellable blocking tasks. After filtered
  retrieval moved to candidate-restricted scoring, a 50k-chunk filtered stress
  run passed at `128` and `256` with no HTTP failures.
- **Consequences:** Capacity still needs per-deployment calibration with real
  provider latency, a real corpus and cancellation-aware search.

## 2026-06-05: Benchmark against runnable open-source systems

- **Decision:** The comparison matrix uses systems that run locally without
  extra services: Qdrant (local client), Weaviate (embedded), Milvus Lite,
  Chroma, LanceDB, Haystack, LlamaIndex, and the ANN libraries hnswlib, FAISS,
  USearch and TurboVec.
- **Why:** Counting OpenSearch, Vespa or pgvector without a live service would
  overstate what was measured.
- **Consequences:** Those three adapters exist but stay out of the published
  tables until they run against live services. Proprietary hosted services are
  out of scope.
