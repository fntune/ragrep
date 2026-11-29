# Knowledge service v1

The portable Rust knowledge service owns Search/Ask, source policy, learning,
evidence, and durable changes. Clients use the same camelCase JSON contract.
Existing `ragrep serve` and positional CLI searches retain the engine contract.

## Launch and authentication

`ragrep service --data-dir PATH --port 0 --ready-json --exit-on-stdin-eof`
binds loopback. `RAGREP_SERVICE_TOKEN` supplies the bearer; otherwise a random
owner-only token is created in the service data directory. Readiness stdout is
`{"type":"ready","protocolVersion":1,"address":"http://127.0.0.1:PORT"}`.
`/live` is public; all `/v1` routes require the bearer. `connection.json` is an
owner-only local discovery file. Engine workers have separate ephemeral tokens.
Engine workers are this executable unless `--engine-binary PATH` names another
one. At startup the service runs `PATH serve --worker-protocol` with the same
permitted environment as a worker (`PATH`, `HOME`, temporary directories,
`LANG`, certificate paths, `RAGREP_NODE_PATH` and model caches) and a 10-second
deadline. The service requires worker protocol 3. It exits with an error if
the probe reports a different version, including protocol 2, or takes too long.
If a worker reports a different version in its readiness line, the service
stops it and returns `setupRequired`. The public service readiness line still
reports `protocolVersion` 1.

Each managed worker takes an exclusive file lock for its profile before it
loads the index. It holds the lock until shutdown completes. After a service
crash, a replacement waits while the previous worker completes its shutdown.
This lets the replacement see a deletion that the previous worker published
during shutdown. If a model change requires moving the old index, the service
returns `busy` while the previous worker holds the lock. Retry after it exits.
The local and cloud profiles have separate locks. When
upgrading from protocol 2, stop the previous service and its workers before
starting the new service. A protocol 2 worker does not take the profile lock.
`script/build_and_run.sh` waits up to 60 seconds for the bundled `ragrep serve`
workers to exit after it stops the app, and it stops the install if one still runs.

For headless local generation, pass `--ollama /absolute/path/to/ollama`. The
service starts a private loopback runtime with cloud forwarding disabled,
refuses to reuse an occupied port, and revokes local-model admission if its child
exits. Pull a local model into that runtime before asking questions:

```sh
OLLAMA_HOST=127.0.0.1:11435 ollama pull gemma3:4b
```

Release archives include the `plugins` directory. Keep it beside the executable,
install it under `share/ragrep/plugins`, or pass `--plugin-dir` explicitly.

## Search and Ask

`POST /v1/search` accepts:

```json
{"query":"question","sourceIds":["my-source"],"experience":"enhanced","mode":"hybrid","pageSize":20,"after":null,"before":null}
```

`sourceIds` omitted/null means all enabled sources; `[]` means no sources.
Experience is `standard`, `enhanced`, or `liveEnhanced`. Mode is `hybrid`,
`semantic`, `grep`, or `lexical`. Source/date scope cannot be expanded by a model.
`after` and `before` take a `YYYY-MM-DD` date or a relative age such as `7d`,
`2w`, `3m`, or `1y`. A month is 30 days and a year is 365 days. The service
resolves a relative age against the current UTC date when the request arrives
and sends only the resulting `YYYY-MM-DD` date to the engine. Search and Ask
return `invalidRequest` for any other value, including an age whose date falls
outside the calendar range.
It returns a final `ResultPage`:

```json
{"operationId":"uuid","sessionId":"uuid","query":"question","latencyMs":24.75,"results":[{"id":"result-id","record":{"sourceId":"my-source","externalId":"upstream-id"},"title":"Title","snippet":"Excerpt","sourceUrl":"https://example.test","metadata":{},"citationId":"uuid","latencyMs":12.5}],"nextCursor":null,"warnings":[],"queries":["question"]}
```

`ResultPage.latencyMs` is the full service-side search duration in milliseconds.
Each item's `latencyMs` measures elapsed time from the same search start until
the earliest completed engine search leg returned that candidate. Items returned
by the same leg may share a timing. Values are finite and nonnegative, and each
item's latency is at most the page latency. They exclude client network/rendering
time and Ask answer generation. Older service versions may omit these fields;
clients treat missing timings as unavailable.

`GET /v1/pages?cursor=OPAQUE` continues frozen ordering. `GET /v1/evidence/{id}`
returns `{id,record,title,excerpt,contentRevision,passageHash,sourceUrl,metadata}`.
Evidence keeps the exact retrieved excerpt rather than resolving a mutable chunk
ordinal. A source/policy change invalidates affected sessions.
Pagination retains the original search's page and item timings; it does not
replace them with the time spent fetching a later page.

`POST /v1/ask` accepts `{question,sourceIds?,after?,before?,conversationId?,target?}`.
Target is `auto` (default), `local`, or `provider`. The response is SSE; each
`data:` JSON object has `operationId`, `sequence`, `type`, and `data`:

* `started`: `{}`.
* `progress`: `{stage}`.
* `results`: ResultPage.
* `citation`: Evidence.
* `answerDelta`: `{text}`.
* `warning`: `{code,message}`.
* `completed`: `{status:"complete"|"cancelled"|"failed",conversationId?}`.

`POST /v1/operations/{id}/cancel` suppresses further output and stops new work.
Already dispatched engine work remains counted until it settles.

## Sources and records

`GET /v1/source-summaries` returns `{catalogRevision,sources:[{id,name,enabled,policy}]}`
in source ID order. It reads the catalog without loading worker status or counting
records. Use `catalogRevision` to detect configuration and permission changes that
invalidate earlier retrieval snapshots, including record-level policy changes.

`GET /v1/sources` returns `{sources:[Source],plugins:[Plugin]}`. A source is:

```json
{"id":"my-source","name":"My source","pluginId":"local-folders","profile":"local","enabled":true,"config":{},"credentialRef":null,"syncIntervalMs":900000,"policy":{"cloudContext":false,"spotlight":false},"state":"idle","records":0,"error":null}
```

`PUT /v1/sources/{id}` accepts the configuration fields above (name, pluginId,
profile, enabled, config, credentialRef, syncIntervalMs, policy). Secret values
must use credential references. `PUT /v1/sources/{id}/enabled` accepts
`{enabled}` and changes only the enabled state, so a client that shows an older
configuration cannot restore a permission that another client revoked. During a
profile move it changes the enabled state of the pending configuration and
keeps the move; during a removal it returns `conflict`.
`POST /v1/sources/{id}/sync` schedules refresh;
`DELETE /v1/sources/{id}` removes the source. Its search records can remain in
a worker's index until publication completes. A configuration request that
reuses the removed ID returns HTTP 409 with `sourceDeletionPending` while
publication is pending. Retry after the deletion publishes. The reservation
survives a restart and prevents the old search records from appearing under the
reused ID. Other pending writes to an affected profile can extend the wait.
`GET /v1/sources/{id}` returns a source. Plugin descriptors include `id`, `name`,
`configSchema`, and `supported`.
When a plugin declares `credentialNames`, its descriptor includes that string
array. An empty array means the plugin declares no credential inputs.

`POST /v1/records` accepts `{sourceId,upsert:[{id,title,content,metadata}],delete:[],idempotencyKey}`.
Writes return `{sourceId,pending,publishSequence,readinessUrl}` after raw storage.
The service journals each write before it reaches an engine. It recovers an
unfinished write before it accepts a newer write for the same source. A retry
of a completed write returns the saved receipt and applies no changes. The
service validates all records in a batch before it sends the first page. If a
page fails after an earlier page reached an engine, the write stays journaled.
A pause first tries to finish that write. The pause can proceed if recovery
fails. When a pause or a forget revokes permission for a journaled upsert, the
service records the batch as abandoned and permits the next write. Pages that completed before
recovery may already have changed records. A replay with the original key
returns `409` with `conflict` and applies no changes, including after the source
is enabled again. A new write requires a new key. The same rule applies when
source removal abandons a pending batch or an older service left a key with
neither a receipt nor a pending payload. If the service can confirm that a batch
failed before dispatch, retry with its original key.

Use the search result's `record.externalId` as the entry in `delete`. This
includes an empty string for an older record whose external ID was only
whitespace. New records still require a nonempty ID.

`GET /v1/records/{sourceId}/{externalId}` opens one record directly. The
`externalId` segment always uses the UTF-8 external ID in base64url without
padding. URL parsers drop `.` and `..` path segments even when they are
percent-encoded. A segment that does not decode returns `invalidRequest`. The
service trims trailing whitespace from the ID, as the engine does when it
stores a record, and checks permission for that ID: a paused source or a
forgotten record returns `policyChanged`; a source that is not in the catalog,
such as a fully removed one, and an absent record return `notFound`. If a
permission change commits while the lookup reads raw storage, a lookup that
finds a row returns `policyChanged`. A lookup that finds no row returns
`notFound`. A successful lookup returns a `ResultPage` with one result. Its
`citationId` opens the record content through `GET /v1/evidence/{id}`.
`GET /v1/readiness/{sourceId}` returns publication state from the owning engine.
`GET /v1/published/{sourceId}?cursor=...` returns a complete-generation projection
`{generationId,records:[{id,title,searchableText,metadata,contentHash}],nextCursor}`
for opted-in Spotlight donation. A permission opt-out returns an empty inventory.

## Feedback

`POST /v1/feedback` accepts `{citationId,query,verdict:"relevant"|"irrelevant"|"helpful"|"unhelpful"}`.
`DELETE /v1/feedback` resets personal learning.

## Settings and platform host

`GET /v1/settings` returns the committed Settings with a `revision`;
`PUT /v1/settings` accepts a full Settings and returns the saved Settings with
their new `revision`:

```json
{"localEmbedding":{"provider":"fastembed","modelName":"all-MiniLM-L6-v2-q","baseUrl":null,"dim":null,"credentialRef":null},"cloudEmbedding":null,"localModel":{"baseUrl":"http://127.0.0.1:11434/v1","model":"gemma3:4b","credentialRef":null},"providerModel":null,"learning":true,"liveSearch":{"enabled":false,"target":"local","debounceMs":700,"minChars":3},"revision":3}
```

`revision` is durable and starts at 0. Each successful `PUT` adds 1, also when
the document does not change. A `GET` reads the last committed document and its
revision together; a `PUT` that has not committed yet is not visible, and a
`GET` after it commits returns its revision or a higher one. A `PUT` may carry
an optional `expectedRevision`. When it is not the current revision, the
service returns `409` `conflict` and changes nothing. A `PUT` without
`expectedRevision` replaces the settings without this check, and the service
ignores a `revision` field in a `PUT` body, so a client can send back the
document it read. Keep the original `expectedRevision` on each retry of the
same draft. After `409`, read the current settings before making a new edit.
A higher revision after a lost response only establishes that a write committed.
The macOS Settings pane and Live Search switch use the same revision check.
Both receive the committed document after a save. A successful switch also
keeps the pane's unsaved edits to other fields. The app reads the current
settings if it cannot confirm a save or if the service returns `409`.
When that read succeeds, both views use the current document. If the read
fails, saving stays disabled until a read succeeds. The app deletes newly staged keys only when the
write did not run or the first attempt received a definite rejection. It keeps
keys that a client can reuse from an earlier settings document.

Cloud embedding uses the same shape as localEmbedding. Model connections use
`baseUrl`, `model`, `credentialRef`, and optional `provider` (`openai` by default,
or `anthropic`). Secret values are never returned. Sensitive
settings changes are fenced before workers are restarted.
If a save would set `cloudEmbedding` to `null` while a source deletion still
needs publication on the cloud profile, the service returns HTTP 409 with
`cloudDeletionPending`. The saved settings and revision stay the same. Keep
cloud embeddings configured until maintenance publishes the deletion, then
retry the save. If an older service already disabled cloud embeddings, restore
the previous cloud embedding settings so maintenance can finish the deletion.
The service binds each `credentialRef` to the first origin that receives its
key: the scheme, host and port of `baseUrl`, or `default:<provider>` when an
embedding has no `baseUrl`. It keeps the binding in the catalog after the
connection is removed. A settings update that names a bound reference at another
origin, in any of the four connections, returns `invalidRequest`; store the key
under a new reference first. At startup and during a settings update, the
service binds an unbound reference only when it is `env:VARIABLE_NAME` or
when its name has the form
`<prefix>:<sha256 hex of the origin>:<32 hex digits>`, as the macOS app names a
new key. Any other unbound reference returns `setupRequired`; enter the key
again so the client stores it under a new reference. Dispatch checks the binding
again: it returns `policyChanged` without sending the key when the binding does
not match, and `setupRequired` when the reference has no binding. Startup
leaves an unverified legacy reference unbound so the settings API remains
available for key re-entry.

`ModelGateway` uses Rig's model layer for answer generation, query expansion,
and outbound HTTP embeddings. Generation uses the selected provider's protocol
at the configured `baseUrl`: OpenAI-compatible Chat Completions (including
OpenRouter and the owned local Ollama runtime), or Anthropic Messages.
The local model must remain OpenAI-compatible. For Haiku 5.5, use
`provider: "anthropic"`, `baseUrl: "https://api.anthropic.com"`, and
`model: "claude-haiku-5-5"`; OpenRouter uses `provider: "openai"`,
`baseUrl: "https://openrouter.ai/api/v1"`, and `model: "anthropic/claude-haiku-5.5"`.
Haiku requests omit sampling parameters and disable thinking for short query
expansions and grounded answers. Anthropic structured expansion uses its JSON
schema output format. Embedding adapters preserve the OpenAI, Voyage, and Gemini
worker contracts. Native FastEmbed inference stays in the retrieval engine.

Ragrep builds prompts and selects evidence before dispatch. Rig handles provider
encoding, response decoding, and model streams; its agent loop, vector stores,
and conversation memory are not enabled. The gateway still resolves credential
references, checks source policy and revision, and holds dispatch admission
until a request finishes or is cancelled. Local dispatch never falls back to a
cloud provider. Model requests use a bounded timeout and reject HTTP redirects.
Content telemetry is disabled, and the service logger filters Rig SDK events
even with `RUST_LOG=trace` because provider trace logs can contain complete
prompts or embedding inputs. Applications embedding the Rust runtime should
apply the same filter to their own tracing subscriber.

The Rust macOS host supplies an authenticated owner-only Unix socket configured by
`RAGREP_PLATFORM_SOCKET` and `RAGREP_PLATFORM_TOKEN`. One request per connection,
UTF-8 JSON followed by a newline; one newline-delimited response. Requests have
`{version:1,token,action,params}`. Responses are `{result:...}` or
`{error:{code,message}}`. Supported actions: `capabilities`, `credential.read`
(`{reference}` -> `{credentials:{...}}`), `spotlight.replace`
(`{sourceId,records,generation,index,last}`), and `spotlight.remove`
(`{sourceId}`). Capability lists are explicit; absent capabilities return
`setupRequired` and preserve pending work.

The service sends each record to the host as `{id,title,searchableText}`, with
the external record ID, a title of at most 4 KiB, and searchable text of at
most 1 MiB. Before it publishes, it asks the host for `capabilities`. A host
that lists `spotlight.batches` receives the inventory as one generation in
batches of at most 1000 records and 8 MiB of records. Index 0 starts a
generation and the host accepts only the next index of that generation. The
host keeps the batches and changes nothing in Spotlight until the batch with
`last:true`; it then donates the whole inventory and deletes items absent from
it. An interrupted generation leaves the previous inventory in place, and the
next index 0 discards it. A host without `spotlight.batches` receives one
complete request without `generation`, with no record count limit, and only
when the records fit in 63 MiB;
a larger source is not published to that host and the service logs the reason.
A record that cannot fit in one batch alone is left out and logged. The
service skips records with an empty or whitespace-only external ID and logs
their count for the source. This lets the host publish the remaining
records. Each `spotlight.replace` request carries `linkVersion: 2`, which says that this
service opens version 2 record links. For such a service the host links items
to `ragrep://record/{sourceId}?v=2&id={base64url externalId}&query={title}`; for
a service that does not send `linkVersion` it makes the older
`ragrep://record/{sourceId}?id={externalId}&query={title}`. The app opens a
`v=2` link through `GET /v1/records/{sourceId}/{base64url externalId}`, also when
the title is blank or `query` is absent. Version 2 uses only base64url without
padding, also for IDs that consist of dots. The app opens an older link by a title
search scoped to the source, and selects the result with that external ID, or
else the result whose ID with the source prefix matches. A removed
source keeps a durable removal marker until the host confirms
`spotlight.remove`. A pause or opt-out records the marker when the change first
takes effect, including when the service journals a move. A pause during a move
from an older service also checks if the previous owner could have donated
items. The service clears the marker when the source returns to Spotlight.
Maintenance retries deletions before migration recovery.

## Errors and compatibility

Errors use `{error:{code,message,retryAfterMs?}}`. Codes include `invalidRequest`,
`unauthorized`, `notFound`, `setupRequired`, `serviceUnavailable`, `busy`,
`sessionExpired`, `policyChanged`, `conflict`, `sourceDeletionPending`, and
`cloudDeletionPending`.
All SDKs ignore unknown optional response fields. Durable mutations use
idempotency keys. Source IDs are stable across profile moves; raw engine
identifiers and credentials are not public client responsibilities.

## Recovery and limits

The service admits up to 32 Search/Ask operations, runs at most four engine
searches concurrently, and serializes generation. Cancelled queued work never
starts; an already dispatched engine request retains its slot until it settles.
Result/evidence/conversation snapshots expire after ten minutes and are bounded
to 128 sessions. Standard retrieval keeps up to 200 results; enhanced retrieval
reranks a fused set of up to 32 passages before grouping records.

Profile moves keep a durable raw snapshot, source identity, and staged cutover
journal. Recovery resumes the recorded stage. The service starts the destination
engine before it records a move, so a profile that cannot start returns
`setupRequired` and leaves the source in place. Before cutover, a configuration
with the previous profile cancels the move. The original records stay in the
previous profile until cutover; the placement check does not move them.
Cancellation first restores from the snapshot any original that is missing,
then removes the copied records from the destination.

Raw engine writes go in pages of at most 500 records and 4 MiB.
A single record larger than 4 MiB goes alone in its own page, up to the engine
request limit of 40 MiB less 1 KiB; a larger record makes the whole batch
`invalidRequest` before any page is written. A write that fits in one page sends
its deletes and upserts in that page. A larger write puts only deletes or only
upserts in each page, and the delete pages go first. A cloud dispatch fence survives a
restart; it opens only after restricted records and their derived notes have
been reconciled and the previous publisher has stopped. Archived upstream
records survive migration even when they are no longer available for refetch.
Source removal uses the same durable recovery path. Removal before cutover
cancels a pending move first. Each maintenance pass, the first one at startup,
uses the legacy catalog identifiers `uptodo` and `screenshots` to remove retired
sources and their raw records through that path. The service rejects new sources
of those kinds. Each retired source is removed on its own, and a failed one is retried on
the next pass. Each journal entry recovers on its own: a failed move or removal
keeps its entry, and the cloud fence stays closed while a restrictive entry
remains. A deletion reports the result of that source's removal. A configuration
or pause can commit its changes and then return an error from shared record
placement. Read the current source before retrying. Maintenance retries
shared placement failures with the cloud fence closed. When a retired
source has already switched profiles, its removal replaces the move and
deletes the records from both profiles. A pending move of a retired source
does not resume while its removal waits to be journaled. When the journal
settles, the service resumes only the workers that are running. A worker that
starts later starts unpaused. A removal starts the worker of a profile only
when that profile owns the source or holds its records. After the cloud fence
opens, maintenance starts workers for profiles with deletions still to publish,
including profiles with no remaining sources. The cloud worker requires cloud
embedding settings. Spotlight deletion retries for removed sources run before
migration recovery in each maintenance pass. Record writes return `busy` while
their source is migrating.

Embedding model/dimension changes currently require an empty profile with no
pending migration or inherited local records. Move or remove its sources first;
the service rejects incompatible in-place changes rather than opening old
vectors with a new model. Native embedding and reranking model caches live in
`DATA_DIR/models`. HTTP embedding providers, including local compatible servers,
use the service credential gateway; workers hold only revocable capabilities.
Engine workers also check the vector identity in each generation that they
load. The [engine upgrade rules](ENGINE.md#embedders) describe the generations
that require a rebuild.

Headless credentials can use `env:VARIABLE_NAME`; the variable contains either a
raw token or a JSON credential object. macOS clients store credential objects in
Keychain and send only their reference. Linux/headless deployments return
`setupRequired` for native Spotlight capabilities when no host bridge is
configured.
