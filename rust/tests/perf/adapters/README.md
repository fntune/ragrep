# Benchmark Adapter Contract

Adapters make one retrieval system consume the same prepared benchmark bundle and
emit comparable output. The matrix is defined in `../matrix.json`.

Each adapter should implement the same three phases:

1. `ingest`: load `documents.jsonl` and vectors into the system.
2. `query`: run top-k retrieval for every query in `queries.tsv`.
3. `load`: run the same query set under fixed RPS/duration and export k6-style
   latency/error metrics when possible.

Prepared bundle paths are recorded in each case's `prepared.json`:

- `documents_jsonl`: neutral document rows with `id`, `title`, `text`, and
  `metadata`.
- `vectors.jsonl`: ragrep-served chunk rows with `vector`, `record_id`,
  `chunk id`, text, title, and metadata. The first row has `kind="manifest"`.
- `query_vectors.jsonl`: query rows embedded through the same configured
  ragrep embedder. The first row has `kind="manifest"`.
- `queries_tsv`: `query_id<TAB>query text`.
- `qrels_json`: relevance judgments keyed by query id.
- `records.jsonl`: ragrep-specific raw records, for the ragrep adapter only.

Adapter output should match the ragrep evaluator shape:

- `quality-<mode>.json`: per-query hits plus aggregate retrieval metrics.
  Metrics include `precision@5/10/100`, `recall@5/10/100`, `success@5/10`,
  `mrr@10`, `map@100`, and `ndcg@10`.
- `load-<mode>.json`: request duration, request count, and error-rate metrics.
- `case.json`: system version, dataset, corpus size, query count, qrels count,
  embedding model/dim, index size, ingest time, hardware/runtime notes.

Every adapter `case.json`, including failure records, should also declare:

- `lane`: `product`, `ann_lower_bound`, or `framework`.
- `latency_scope`: `retrieval_only` for adapter load rows.
- `query_source`: `query_vectors.jsonl`.
- `provider_model` and `provider_dim`: copied from the vector manifest when the
  adapter reaches ingest.
- `cache_state`: `precomputed_query_vectors`.

Do not give a system credit for a path it did not run. Vector-only systems and
direct ANN libraries get vector rows. Systems with lexical/vector fusion get
separate lexical, vector, and hybrid rows. Full RAG frameworks should be
evaluated at the retrieval layer before any generation/LLM answer scoring.

Feature-specific benchmark lanes must be native. If an adapter is asked for a
filtered, batch, or filtered-batch mode and the underlying system does not expose
that feature in its own search API, the adapter should record the mode as
`unsupported` or `skipped` in `case.json` and omit it from numeric scoreboards.
Do not emulate native filtering with client-side post-filtering, and do not
emulate native batch APIs with a Python loop unless that mode is explicitly
labeled as client-composed rather than a scoreboard row.
The benchmark runner records `BENCH_ADAPTER_MODES` in adapter metadata and marks
missing requested feature rows as unsupported, so scoreboards do not imply that
an adapter ran a lane it never emitted.

Standard-dataset bundles deterministically partition their synthetic BEIR
`folder_id` metadata into values `beir-0..3` so filtered lanes can use a
selective predicate without depending on a real product portal id.
