# ragrep Adapter

The baseline runs through [the benchmark script](../../bench/run.sh). It:

- imports BEIR-format datasets through `beir/prepare.py`;
- writes ragrep raw records and config;
- runs `ragrep ingest`;
- starts `ragrep serve`;
- evaluates `/search` against qrels with `evaluate.py`;
- runs k6 load through `search.js`.

The baseline exports `documents.jsonl` for other adapters.
