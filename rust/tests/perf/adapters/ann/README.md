# Direct ANN Library Adapter

Runs local vector-library baselines against the prepared benchmark bundle.

Supported engines:

- `hnswlib`
- `faiss`
- `usearch`
- `turbovec`

The adapter consumes `vectors.jsonl`, `query_vectors.jsonl`, and `qrels.json`
from the same bundle used by ragrep and the other systems. It writes:

- `quality-vector.json`
- `load-vector.json`
- `case.json`

Measurements cover in-process vector search.

Supported modes are requested with `--modes` / `ANN_MODES`:

- `vector`: plain top-k vector search.
- `vector_filtered`: native filtered vector search only.
- `vector_batch`: native multi-query batch search only.
- `vector_filtered_batch`: native filtered multi-query batch search only.

Unsupported feature modes are recorded as `unsupported` or `skipped` in
`case.json` and are not emitted into numeric scoreboards. The adapter does not
post-filter results or loop single-query calls to fake native feature support.

Filtered modes use `--filter key=value`. The benchmark runner defaults this to
`folder_id=beir-0`, a deterministic synthetic BEIR metadata partition emitted
in standard-dataset bundles.
