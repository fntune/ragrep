# CLI and MCP clients

These adapters call the portable knowledge service; they contain no retrieval or
policy implementation. Start `ragrep service` first, or launch the native host.
Local discovery uses `connection.json` in `RAGREP_DATA_DIR` or the platform's
default data directory. Override it with `--connection-file` or
`RAGREP_CONNECTION_FILE`. Remote clients use `--service-url` / `RAGREP_SERVICE_URL`
and `--token` / `RAGREP_SERVICE_TOKEN`.

```sh
ragrep search "authentication" --source notes --json
ragrep ask "How does authentication work?" --source notes --target local
ragrep sources
ragrep sources get notes
ragrep sources sync notes
ragrep sources configure notes --file source.json
ragrep knowledge page OPAQUE_CURSOR
ragrep knowledge evidence CITATION_ID
ragrep knowledge records --file batch-with-idempotency-key.json
ragrep knowledge readiness notes
```

`ragrep search` uses the knowledge API; existing positional `ragrep "query"`
retains the engine CLI. The words `service`, `search`, `ask`, `sources`,
`knowledge`, and `mcp` are now subcommands. When a command line with one of
these words is not valid for its subcommand, such as `ragrep search -m grep`
or `ragrep -m grep search`, the CLI runs it as the old positional engine search
with that word as the term. Search options may come before or after the word.
A command line that is valid for the subcommand, such as a bare
`ragrep sources`, runs the subcommand; put the term after `--` to search for
the word: `ragrep -m grep -- sources`. `--source` is repeatable. Omit it for enabled sources, or
pass `--no-sources` for an explicit empty scope. `ragrep ask --json` prints one
service SSE event per output line. Ctrl-C sends operation cancellation.

If a positional search reports that an older vector generation requires a
rebuild, run `ragrep ingest --force` without `--index` using the intended
engine configuration. Use the same command to change vector tiling. See the
[engine upgrade rules](ENGINE.md#embedders).

Human-readable search output shows total search latency and a `found in` timing
for every item. JSON output, both MCP transports, and Ask `results` events retain
the service's `latencyMs` fields on the result page and each item. Page latency
is the full service-side search duration; item latency is elapsed search time
until that candidate was first retrieved. Timings stay fixed across snapshot
pages. Older responses without timing fields are displayed without timings.

`ragrep knowledge --help` exposes the API for scripts, including source
management, settings, feedback/reset, published records, and cancellation. The
direct record lookup, `GET /v1/records/{sourceId}/{externalId}`, is available
over HTTP and through the SDK `record` method. For HTTP, percent-encode the
source ID as one path segment. Encode the UTF-8 bytes of the external ID as
base64url without padding. For example, the external ID `..` uses `Li4` in
`GET /v1/records/notes/Li4`. Spotlight `v=2` links use the same encoding for
their `id` parameter. Pass the original IDs to the SDK `record` method. The
SDK encodes them. JSON input accepts
`--file -` for stdin. Durable writes require an idempotency key; retries reuse it.

## Record writes and lookups

Use the original idempotency key when a record batch response is lost. If the
retry returns `conflict` because the service abandoned the batch or cannot
determine its result, check the current records. Earlier pages may have changed
them. Use a new key for a new write.

For batch deletion, send the external ID from the search result. An empty
external ID is valid in a batch delete for an older record. The service skips
such records when it sends an inventory to the Spotlight host. If a pause commits
during a direct lookup, the lookup can return `policyChanged` when it found the
record or `notFound` when it found no row.

If a source configuration returns HTTP 409 with `sourceDeletionPending`,
retry after the old source's deletion publishes. Maintenance resumes pending
deletion publication after restart once the cloud fence opens. It can start a
worker even when the profile has no remaining sources. If a configuration or
pause returns an error from shared record placement, read the current source
before retrying. The source change can commit before the placement check.

## Settings saves

Read `GET /v1/settings` before editing. For `PUT /v1/settings`, send the
full edited settings and set `expectedRevision` to the `revision` from that
read. Keep the same `expectedRevision` on each attempt to save that draft.
This check prevents an older draft from replacing a newer save. It is an
optimistic concurrency check. The macOS Settings pane and Live Search switch
share this save and reload path.

If the service returns HTTP 409 (`conflict`), read the current settings and
apply the intended changes to that document before saving again. Use the
revision from the new read for the new draft. When a response is lost, a
later read tells you what settings are current. A higher revision can come
from any writer, so the read cannot confirm which request committed.

If disabling cloud embeddings returns HTTP 409 with `cloudDeletionPending`,
wait for maintenance to publish the source deletion. The rejected save leaves
the settings and revision unchanged. Read the current settings before
preparing the next save.

The TypeScript `configureSettings` and Python `configure_settings` methods
send `expectedRevision` when you include it in the settings object. They
return the conflict to the caller.

## MCP stdio

Configure an MCP client with this executable and arguments:

```json
{
  "mcpServers": {
    "ragrep": {
      "command": "/absolute/path/to/ragrep",
      "args": ["mcp", "--connection-file", "/absolute/path/to/connection.json"]
    }
  }
}
```

The adapter exposes `search`, `ask`, `get_evidence`, `source_status`, and
`feedback`. The feedback tool description requires explicit user intent. Ask
returns the same event sequence as the SDK, including citations, warnings, and
completion status.
MCP cancellation notifications cancel the matching Ask operation. Standard
output contains only newline-delimited JSON-RPC messages.

The server negotiates the MCP initialization family through version
`2025-11-25`; newer SDKs can use their initialization fallback. The implementation
follows the [MCP tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)
and [transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
contracts.

## Optional MCP HTTP

`ragrep service --mcp-http` enables authenticated JSON-RPC POSTs at `/mcp`. It is
disabled by default. Use the same service bearer and an MCP protocol version
supported above. Browser Origin headers must match the service origin. Responses
are JSON; notifications return 202. Initialization returns `Mcp-Session-Id`, which
the client sends on later requests. DELETE `/mcp` closes that session and cancels
its active Ask operations. Sessions expire after 30 minutes without a request.
The adapter isolates request IDs per session, limits concurrent work, and keeps
cancellation available at capacity.

See the [v1 wire schema](contracts/knowledge-service-v1.schema.json),
[SDKs](../sdk/README.md), and [Raycast extension](../integrations/raycast/README.md).
