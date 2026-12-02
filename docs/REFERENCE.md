# Reference

## Search options

```bash
ragrep "rate limit handling"              # hybrid by default
ragrep "deploy process" -m grep           # exact substring
ragrep "sales pipeline" -m semantic       # dense only
ragrep "refunds" --index handbook         # scope to one named index
ragrep "release notes" --after 2w         # relative date filter
ragrep "auth" -f team=support             # metadata filter, repeatable
ragrep "config" -n 20                     # top 20
ragrep "auth" --json --scores             # JSON with score fields
ragrep "auth" --full                      # whole chunk text
```

Query a remote server instead of a local index:

```bash
export RAGREP_SERVER=http://ragrep.example:8080
export RAGREP_AUTH_TOKEN=...              # if the server requires it
ragrep "query"
```

JSON score fields are stable: `grep` has none, `semantic --scores` has `score`,
and `hybrid --scores` has `rerank`, `rrf`, `dense` and `bm25`. Every hit has
`modality`: `text`, or `image` for an image segment of a document asset; an
image hit also has `asset` (`id`, `mime`, `hash`).

ragrep reads `config.toml` from `--config`, `RAGREP_CONFIG`, `./config.toml`,
then `${HOME}/.config/ragrep/config.toml`. The CLI reads both `.env` files when
present. It reads the working directory's `.env` first, then
`${HOME}/.config/ragrep/.env`. Each file sets only variables that are absent from
the environment. Set `RAGREP_NO_DOTENV=1` to skip both files.
See [`.env.example`](../.env.example).

## Named indexes and connectors

A server hosts any number of named indexes, each declared in `config.toml`:

```toml
[[index]]
id = "handbook"
connector = "document"
metadata_indexes = ["team"]

[[index]]
id = "help-videos"
connector = "youtube"
metadata_indexes = ["playlist_id"]
```

- `id` is a path-safe slug. Raw records live at `data/raw/{id}/records.jsonl`.
- `connector` is the record shape; it validates and normalizes records.
- `metadata_indexes` lists keys you filter on often, so ragrep builds inverted
  indexes for them. Other keys still filter, through a scan.
- All indexes on a server share one embedder.

| Connector | Required fields |
|-----------|-----------------|
| `document` | `id`, `content`; optional `title` and scalar `metadata` |
| `freshdesk` | `id`, `content` |
| `youtube` | `video_id` or `id`, plus one of `content`, `title` or `description` |

```bash
ragrep ingest                        # all configured indexes
ragrep ingest --index handbook       # one index
ragrep ingest --force                # re-embed everything
ragrep stats                         # chunks per index
```

To add a connector, see [CONTRIBUTING](../CONTRIBUTING.md#adding-a-connector).
Source plugins that fetch from upstream systems are in
[Source plugins](SOURCE-PLUGINS.md).

## HTTP API

```bash
ragrep serve --host 0.0.0.0 --port 8080
```

```bash
curl "http://localhost:8080/search?q=auth+flow&mode=hybrid&n=5&index=handbook"

# One query across several indexes, with per-leg overrides
curl -X POST "http://localhost:8080/search/batch" \
  -H 'content-type: application/json' \
  -d '{"q":"refunds","defaults":{"mode":"hybrid","n":5},"legs":[{"id":"docs","index":"handbook","filter":"team=support"},{"id":"videos","index":"help-videos","n":3}]}'

# Write a record; it becomes searchable after a background publish
curl -X PUT "http://localhost:8080/knowledge/records/handbook/backups" \
  -H 'content-type: application/json' \
  -d '{"title":"Backups","content":"Database snapshots run every six hours and are kept for 35 days."}'

# Pick up a generation published by an external `ragrep ingest`
curl -X POST "http://localhost:8080/knowledge/reload"
```

Both `GET /search` and `POST /search` accept the following options.

| Option | Use |
|---|---|
| `q`, `mode` | Supply the search text. The HTTP default is `grep` for substring matches. Use `lexical` for BM25 without an embedding call, `semantic` for vector search, or `hybrid` for combined results. |
| `index`, `filter`, `after`, `before` | Select a named index and restrict results by metadata or date. |
| `n`, `offset`, `cursor` | Set the page size (1–200). Use a zero-based offset or pass the previous page’s `next_cursor` with the same query. Omit `offset` when using a cursor. Restart at the first page if the server returns HTTP 410. |
| `total_matches` | Grep counts substring matches by default. Set this to `false` to stop after the page and one extra hit. For semantic and hybrid search, `true` counts chunks in the filter scope and can require a full scan. |
| `scores`, `metadata`, `context`, `full` | Control score fields, metadata and how much matching text the response includes. |

JSON requests also accept `filters`, a list of clauses. Every clause and each
supplied date or metadata filter must match. Use `eq` for typed equality,
`contains` for a case-insensitive substring and `range` for inclusive integer
bounds. Batch search legs accept the same clauses.

```json
{"q":"account","mode":"lexical","filters":[{"op":"eq","key":"team","value":"identity"}]}
```

A write that changed records answers with `pending: true` and a
`readiness_url`; poll it until it returns `200`. Details are in
[Operations](OPERATIONS.md#record-writes-and-readiness).

`ragrep serve` also serves a retrieval console at `/`. CI release builds embed
it. A source build shows a placeholder page until you run `make build-ui`
(needs Node) and rebuild.

## Providers

| Provider | Model | Env var |
|----------|---------------|---------|
| `voyage` | `voyage-4` | `VOYAGE_API_KEY` |
| `openai` | set in `config.toml` | `OPENAI_API_KEY` |
| `gemini` | set in `config.toml` | `GEMINI_API_KEY` |
| `fastembed` | `all-MiniLM-L6-v2-q` or `all-MiniLM-L6-v2` | none |
| `hash` | any string | none; deterministic and lexical, for offline use and tests |

In `[embedding]`, set `base_url` to override the HTTP provider endpoint. For
example, set `provider = "openai"` to use an OpenAI-compatible server such
as Ollama, vLLM, TEI or LM Studio. The key is optional with a custom endpoint.
Set `dim` to the model’s native vector width if the model is unknown to
Ragrep. Set `concurrency` to the number of document embedding requests that
may run at once (1–64, default 1). Higher values also select the shorter
request interval for paid providers. This setting applies to HTTP providers.

Reranking supports Voyage `rerank-2.5` and local FastEmbed
(`provider = "fastembed"`, `model_name = "bge-reranker-base"`). Build with
`--features local-embeddings` to use either local model provider. Allow the
first run to download the selected models or supply a populated model cache.
Set `provider = "none"` to turn reranking off.
It applies to `hybrid` queries only. If `config.toml` has no `[reranker]`
table, the reranker defaults to Voyage. It then sends each hybrid query and its
top candidate passages to Voyage when `VOYAGE_API_KEY` is set. Without the key,
the server answers in fusion order with `degraded: "rerank_unavailable"`.
Set `provider = "none"` to keep hybrid search fully local.

If `config.toml` has no `[embedding]` table, the embedder also defaults to
Voyage `voyage-4`.

## Upgrading an index with vectors

Read the [engine upgrade rules](ENGINE.md#embedders) before you change
the embedding configuration. When the engine requires a rebuild or you
change vector tiling, run `ragrep ingest --force` without `--index`. Start
or restart the server with the configuration that built the new generation.
