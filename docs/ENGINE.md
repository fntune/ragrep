# Engine library

`ragrep-engine`, in `rust/engine`, is the retrieval library used by the
`ingest`, `serve`, and `service` commands. An application can link it to run
search in its own process. The library has no axum, rig, or clap dependency.
It supports the `aarch64-apple-ios` target.

The knowledge service encodes external record IDs for HTTP lookup and checks
settings revisions on writes. See the [client guide](KNOWLEDGE-CLIENTS.md)
for these client contracts.

## Engine

All calls are synchronous. The caller owns its threads.

| Call | What it does |
| --- | --- |
| `Engine::open(cfg, embedder)` | Loads the active generation of `cfg.index_dir()`. With `None` the engine is keyword only. |
| `publish(index_id, &source, mark, progress)` | Reads all documents of one index from `source`, writes a new generation that stores `mark`, and serves it. |
| `mark()` | The mark of the served generation. A caller stores its change sequence here, so it knows which changes the index includes. |
| `search(&Query, allow)` | Runs one query against the served generation. `allow` limits it to those index ids. |
| `vectors(record_ids)` | The stored chunk vectors of those records. Empty for a keyword-only engine. |
| `ingest`, `reload`, `activate` | Write without serving, re-read `CURRENT`, and serve a retained generation. The server uses these. |

Two locks order the writes. The reload lock is a mutex inside one `Engine`.
The publish lock is an exclusive file lock on the index directory, so it also
orders writes from other processes, such as `ragrep ingest`. Each call holds
them as follows:

| Call | Reload lock | Publish lock |
| --- | --- | --- |
| `publish` | From the start to the in-memory swap | From the read of the active generation to the mapping of the new one; released before the swap |
| `activate` | From the start to the in-memory swap | From the start to the in-memory swap |
| `reload` | From the read of `CURRENT` to the in-memory swap | A shared file lock during the load only |
| `ingest` | Not taken | From the read of the active generation to the write of `CURRENT` |

Both locks are always taken in this order, reload lock first. On one engine,
no call can therefore serve an older generation than the one it wrote or
activated. Another process can write `CURRENT` between the release of the
publish lock and the swap; the next `reload` serves that generation.
`data.retain_generations` (default 2) sets how many generations stay on disk.
The embed cache keeps only the keys that the new generation uses, so removed
content leaves the cache at the next publish. A publish that clears the index
removes the embed cache and the embed checkpoints of failed publishes.

A publish of one index keeps the chunks of every other index in the active
generation, also an index that the configuration no longer names. The engine
uses the same embedder identity check when it loads a generation and when it
copies rows. If the identity matches, each kept chunk copies its own row,
even when the cache has a different row for that input. The publish checks
the active chunk file and any vector file it copies against their SHA-256
values. If a check fails, `CURRENT`, the file that selects the active
generation, does not change. If the identity differs, the engine uses
compatible cached vectors or embeds the kept chunks again. It uses their
stored text. If a kept image needs a new vector and `asset` cannot supply
its bytes, the publish fails before `CURRENT` changes.

## Source

```rust
pub trait Source {
    fn documents(&self, target: &Target, emit: &mut dyn FnMut(Document) -> Result<()>) -> Result<()>;
    fn asset(&self, document: &str, asset: &Asset) -> Result<Option<Vec<u8>>> { Ok(None) }
    fn permits(&self, document: &str, asset: &Asset) -> Result<bool> {
        // reads the bytes through `asset` and checks their sha256
    }
}
```

- `documents` gives every document of the target index. When an id repeats,
  the last document wins. The server implementation is `ingest::records::Jsonl`,
  which reads `data/raw/{index_id}/records.jsonl`.
- The engine trims whitespace from both ends of a raw record ID when it stores
  or deletes the record. The knowledge service adds the source prefix to the
  external ID. An older whitespace-only external ID can thus become `source:`
  in storage. Search returns an empty external ID for that record, and the
  service accepts it in a batch delete.
- `asset` gives the bytes of image `asset` of the document whose `id` is
  `document`. Asset ids are unique only within a document. The engine asks once
  for each image segment that its embed cache does not have, also when two
  documents declare the same hash, and never when it has no embedder. `None`
  leaves out the image segment of that document only and adds one to
  `IngestStats.skipped_assets`. Bytes whose sha256 is not the asset's `hash`
  fail the publish.
- `permits` says whether image `asset` of document `document` may be in the
  index. The engine asks it, in place of `asset`, for each image segment of the
  published index whose vector it already has (from the embed cache, or from a
  kept index with the same image). `false` leaves that segment out, as `None`
  from `asset` does. The default reads the bytes through `asset` and checks
  them as a publish that embeds them does, so bytes whose sha256 is not the
  asset's `hash` fail the publish with a warm cache and with a cold one. A
  source that can decide without the bytes overrides it, and then answers for
  the bytes it would serve. Kept chunks of other indexes are not asked.
- A publish holds at most 32 MiB of image bytes in its batch
  (`ingest::pipeline::IMAGE_BYTES_PER_EMBED`), plus the one image that it reads
  next: it reads that image before it knows its size, then embeds and drops the
  batch when the image does not fit. The peak is therefore below 32 MiB plus
  the largest image. One image larger than 32 MiB is embedded alone.

The engine never reads attachment files itself. The caller decrypts them and
decides again, at that call, whether the image may go to the provider.

## Documents and segments

A `Document` has `id`, `index_id`, `record_id`, `title`, `content`, typed
`metadata` (string, integer or float) and `assets`. An `Asset` is
`{ id, mime, hash }`: an id that is unique in its document, an `image/*` media
type and the lowercase hex sha256 of the bytes. The engine stores this
description, not the bytes.

The chunker splits `content` into text segments and makes one image segment
for each asset. An image segment has empty text. Gemini Embedding 2 accepts PNG
and JPEG; other image types are left out by the caller.

## Embedders

`Embedder::embed_inputs` takes `Input { title, parts }` with
`Part::Text(&str)` or `Part::Image { mime, bytes }`. The default implementation
accepts one text part and rejects images, so only an embedder that supports
images receives them.

For `gemini-embedding-2` the Gemini embedder sends:

- a query as `task: search result | query: {text}`;
- a text segment as `title: {title} | text: {text}` (`title: none` with no title);
- an image as one `inline_data` part;
- `outputDimensionality`, and one `Content` for each input.

At most 6 images and 12 MiB of image bytes (16 MiB as base64) go in one
call, and the embedder encodes the images of one call at a time. One larger
image goes in a call alone. Google does not document
image parts in that endpoint, so the first HTTP 400 from a batch call that
carries an image moves that embedder to one `embedContent` call for each image.
Text stays in batches. Requests for `gemini-embedding-001` are unchanged. The
API key goes in the `x-goog-api-key` header, never in the URL. The provider
clients (Gemini, OpenAI, Voyage) follow no redirect, so a key and document
content never go to a host other than the configured one; a redirect fails the
call.

`embed::gemini::Embedder::with_send_check` takes a shared callback that returns
`Result<()>` immediately before each Gemini HTTP send, including rate-limit
retries and image fallback. A refusal returns `embed::gemini::SendRefused` with
the caller's error as its source and skips the send, retry, and fallback.
A checkpoint write failure adds diagnostic context to the refusal. Concurrent
queries that share a computation can downcast the refusal to the same type.
A refusal leaves the provider failure count unchanged and releases an unused
circuit breaker probe. A guard registered by the callback stays alive until
response handling completes.

The embed cache is `<index_dir>/embed_cache/{provider}--{model}--{dim}.bin`. A
key is the sha256 of the key format version (4), provider, model, dimensions,
the native dimension of a tiling embedder (0 for a native one), task format,
and then the text that the embedder sends or the image's media type and hash.
A change of model, dimensions, tiling or task format therefore never reuses an
old vector.

An embedder with `embedding.dim_expansion = "tile"` keeps its model name and
reports its native dimension through `Embedder::tiled_from`. The generation
manifest stores it as `embedder.tiled_from`; it is absent for native vectors.
The tiling wrapper rejects an embedder that already reports a tiled dimension.
The query cache file `{provider}--{model}--{dim}--{native|tile<d>}--i2.bin` and
the embed checkpoint name carry it too. Tiled vectors and native vectors of the
same length therefore have different identities, also when a native model has a
name such as `foo+tile768`. An `Embedder` that wraps another one must forward
`tiled_from`; the default is `None` (native).

The generation manifest records this identity rule as `embedder.identity`
(version 2). Version 1 named a tiled embedder's model `{model}+tile{d}`, and a
manifest with no `identity` (version 0) did not record tiling. A generation of
either version can hold tiled vectors under a native identity: a scoped publish
of version 1 could copy old rows that passed a sampled check. Tiling writes each
row as `k` exact repeats of its first `D / k` values, for a factor `k >= 2` that
divides `D`, and a native embedder does not. The engine serves an old
generation to a native embedder with the same provider, model and dimension
`D` only when no stored row is such a repeat. It reads every row once, at each
load, until the next publish writes version 2; a zero row does not count,
because it ranks the same in both cases. The engine then treats the generation
as version 2 in memory. The manifest on disk is not rewritten on open. When one
row repeats, or when the configured embedder tiles, `Engine::open`, `reload`
and `activate` fail with `index::manifest::Rebuild`. Its message names the
rebuild step. A version 1 generation whose model is `{model}+tile{d}` gives the
same error to the tiling embedder of `{model}` from `d`.

Use `ragrep ingest --force` without `--index` when the engine requires a
rebuild or when you change vector tiling. This applies to a legacy generation
that contains a nonzero repeated row and to a legacy native generation when
the new configuration uses tiling. The publisher checks the active generation
under the publication lock before it reads source records. A scoped ingest,
a regular full ingest, and a background publisher all refuse a tiling change.
After a forced rebuild, restart the server with the configuration that built
the new generation. A worker with the old configuration leaves pending writes
queued if their publication would change tiling.

An embedded caller uses `index::store::clear_index` to clear the index
directory and then publishes every index again. Keyword-only generations
have no embedder and load unchanged.

The same row check applies to the embed cache of a native embedder. An entry
under a previous key format (2 or 3) serves the current key when its vector is
not a repeat for any tile factor; otherwise it misses and the input is embedded
again. A tiling embedder reuses no entry of a previous format. The next publish
saves the entry under the current key. Opening the engine removes the previous
query cache files (`{provider}--{model}.bin` and
`{provider}--{model}--{dim}--i1.bin`). A forced ingest removes the legacy
query caches for the requested embedder. It also removes legacy cache files
for the active generation's tiled identity, even when the new configuration
uses native vectors. This includes the old document and query cache files
under the version 1 model name, `{model}+tile{d}`.
Embed checkpoints are named by the embedder identity, so a checkpoint from
before the rule is not resumed.

## Generations

A generation with no embedder (`index_kind` `none`) has no vector files. On
such an engine, `semantic` and `hybrid` queries run as `lexical` and make no
provider call. `chunks.bin` (magic `RGCHUNKS`) is mapped from disk; version 2
adds one byte for each record that marks an image segment. Version 1 and
`chunks.msgpack` generations still load.
New tiled generations set `chunks.format` to `bin_tiled` in the manifest.
The chunk file still uses version 2. Older readers reject the new format
marker before they can serve tiled vectors as native. Earlier tiled
generations with the `bin` marker are still readable by a matching embedder.
Rebuild an active unmarked tiled generation to add the marker before a binary
rollback.

The HTTP worker reads the pending publication marker under the raw records
writer lock. It releases that lock before ingest. After it loads the new
generation, it clears the marker only if it still matches the value it read.
This prevents an attempt from clearing a marker for a raw write that was still
in progress when it read the records.

A managed HTTP worker takes an exclusive file lock for its profile before it
opens the engine. It holds the lock through shutdown, including the final
publication and cache flush. A replacement then loads the published deletion.
If the previous worker exited before publication completed, the replacement
finds the pending marker and can publish the deletion. This lock is separate
from the engine publication lock described above. Worker protocol 3 requires
this startup order and the marker ordering.

## Queries and results

`search::Query` is the `/search` contract: `q`, `mode` (`lexical`, `grep`,
`semantic`, `hybrid`), `n`, `offset` or `cursor`, `index`, `filter`, `after`,
`before` and typed `filters` (`eq`, `contains`, `range`; see `AGENTS.md`).
The engine resolves relative ages against the current UTC date. It returns
`query::filters::InvalidDate` for an invalid date or an age outside the
supported date range.

`search::Output.next_cursor` is set exactly when `has_more` is true and a
generation is published: a snapshot cursor for reranked `hybrid`, else a
positional cursor at the last hit. Pass it back as `cursor` with the same
query. A cursor is bound to the `allow` list it was minted with; another list
fails the call with an error that starts with `gone:`, also when every
remaining hit is still permitted, because a snapshot page repeats the
`total_matches` of the old scope. Each hit of a snapshot continuation must
also pass the request's filters; otherwise the call fails with `gone:` too.
After `gone:`, the caller restarts from the first page. Two more cases need a
restart:

- A cursor minted before cursors recorded their scope has no `scope` field. It
  fails with `gone:` once, also when the allow-list has not changed. The first
  page then mints a cursor with a scope.
- A request with an explicit `index` that `allow` no longer permits fails with
  `search::Forbidden` (HTTP 403) before the engine reads the cursor. The caller
  stops paginating that index; a restart with the same `index` fails the same
  way.

A `semantic` or `hybrid` page that BM25 ranked because the embedder was
unavailable has `degraded = "embed_unavailable"`. Its cursor records that, and
the following pages are ranked by BM25 and carry the same label, also after
the embedder is back, so a page does not continue another ranking.

`search::needs_embedding(runtime, q, allow)` tells whether a query ranks by the
query embedding. It is `false` for `grep` and `lexical`, for empty
`source_ids`, and for a continuation that is served without the embedding: a
snapshot page, a page that BM25 ranked, or a cursor that the search rejects.
`/search/batch` embeds the shared query only when one leg needs it, so a batch
of keyword continuations in an outage makes no provider call.

Each hit has its record, chunk, metadata, scores, `modality` (`text` or
`image`) and, for an image hit, its `asset`. A text reranker scores an image
segment by its empty text, so image hits rank low in reranked `hybrid`
results. Callers that fuse several engines use `query::fuse::rrf(lists, k)`.

When an application publishes to multiple indexes from a change feed, it can
discard a change only after all relevant indexes record its sequence in their
publication marks. If the application must hide deleted or expired records
before the next publish, check each result against the source of record.
Use `ragrep bench keyword` to measure publication time, query latency, and
memory on a synthetic keyword-only index.
