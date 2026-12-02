# Ragrep source packages

These packages implement the engine's version-1 JSON-RPC stdio source protocol. They emit generic `document` records and need a `document` index. The engine owns durable checkpoints, retries, and publication. Credentials are transient `configure` / `sync` parameters and must never be placed in `config`.

The bundled source packages use version 1.0.0 independently of the Ragrep binary. A change to a plugin version resets saved checkpoints for that source. AIE Talks remains an optional source for the public talk catalog. It runs when configured.

Keep the `sdk` directory inside `plugins` when you install the packages. They require Node 22 or later and use only its standard library. Slack, Confluence, and Google Drive are unsupported.

| Package | Configuration | Transient credentials |
| --- | --- | --- |
| `aietalks` | Optional `pageSize` from 1 to 20 (default 10) | None |
| `local-folders` | `paths: string[]`, `mode: "memory" | "code"`; optional `extensions`, `pageSize`, `maxFileBytes` | None |
| `claude-code` | Optional `paths` (transcript/export directories), `projects` (directory names), `excludeSessions`, `pageSize`, `maxFileBytes` | None |
| `chrome-bookmarks` | Optional `profiles` (profile directories or Bookmarks files), `fetchPages`, `pageSize` | None |
| `youtube` | `likes` (default true), `playlists` (IDs/URLs), `importFiles`, `transcripts` (video-ID to local file mapping), `pageSize` | `accessToken` for API collections; imports work without credentials |
| `jira` | `site`, `jql`; optional `pageSize`, `fullSyncIntervalHours` | `accessToken` (API token) and `email`, or an OAuth `accessToken` |
| `github` | `repositories: ["owner/repo"]`; optional `pageSize`, `fullSyncIntervalHours`, `apiBase` | `accessToken` |
| `notion` | `pages` and/or `dataSources` (IDs); optional `pageSize`, `apiBase` | `accessToken` |

`token` is accepted as a credential alias for `accessToken`. `credentialNames` in manifests describes the expected names. The host/service is responsible for acquiring and refreshing credentials. All metadata values are strings or numbers. Every record carries `source_kind`, provenance where available, and a hash of normalized content; the host adds its stable `source_id` namespace.

## Synchronization and retention

- YouTube, Jira, and GitHub discovery return resumable upstream pagination checkpoints. Notion persists its page/block/data-source traversal and performs one upstream page request per sync call. Checkpoints contain source descriptors/state, never access tokens.
- Jira and GitHub poll changes after the last completed scan with a ten-minute overlap. GitHub includes separate conversation-comment and review-comment update feeds. A full inventory runs initially and every 24 hours (configurable). Only a completed full inventory permits inferred deletion.
- Jira email/API-token credentials call the tenant site directly. OAuth access tokens resolve the selected site through `accessible-resources` and use Atlassian's `api.atlassian.com/ex/jira/{cloudId}` gateway; record links still open the tenant site. This follows the [Jira OAuth 3LO request contract](https://developer.atlassian.com/cloud/jira/platform/oauth-2-3lo-apps/).
- Notion traverses selected roots and data sources, including nested blocks and child pages/databases. It does not mistake global search for a complete workspace inventory. Failed/unauthorized/not-found reads fail the scan without inventing deletions.
- Claude uses version-tolerant transcript parsing, deduplicates UUIDs, ignores unknown/internal event types, and tolerates an incomplete final JSONL line. Local Markdown/text exports are also supported. It never infers deletion when a transcript disappears. To forget a previously archived session, the service must delete the record and preserve an exclusion. `excludeSessions` prevents reimport but alone does not delete archived engine records.
- Memory mode preserves each normalized JSONL record's content and upstream URL. Code mode requires a Git working tree and respects Git ignore rules. Both exclude secret filename patterns, generated/runtime directories, binary data, and symlinks. Files larger than the configured limit are excluded. A file deleted after discovery keeps its previous record until the next inventory, so the scan finishes instead of retrying the missing file.
- With no `profiles` setting, Chrome bookmarks reads the stable Chrome `Default` profile. On macOS it reads `~/Library/Application Support/Google/Chrome/Default`. On Linux it checks `CHROME_USER_DATA_DIR` for the user data directory first. Otherwise it looks for `google-chrome` under `CHROME_CONFIG_HOME`, `XDG_CONFIG_HOME`, or `~/.config`, in that order. On Windows it looks for `Google\Chrome\User Data\Default` under `LOCALAPPDATA`, with `~/AppData/Local` as the fallback. Set these environment variables on the Ragrep service or `ragrep serve` process. For a different profile, including one selected with a Chrome command-line flag, set `profiles` to the Profile Path from `chrome://version`. [Chromium profile directory reference](https://chromium.googlesource.com/chromium/src/+/HEAD/docs/user_data_dir.md).
- Chrome bookmarks retain titles, URLs, and folders if extraction fails. Public page extraction uses no browser cookies or source credentials, validates all DNS answers and redirects, and pins the chosen public address.
- YouTube supports likes and explicit accessible playlists. `WL`/Watch Later is rejected with an import explanation. Imports accept JSON video arrays (`id`/`videoId`/`url`, optional `title`, `description`, `transcript`), URL lists, and URL-containing CSVs. Explicit local `.vtt`, `.srt`, or text transcripts are supported. No arbitrary-video transcript-download API is assumed.

Source disappearance during enumeration, API errors, malformed data, cancellation, and pagination cycles never authorize mass deletion. A checkpoint whose upstream cursor has expired needs a host-level reset that discards unfinished staging before starting a new inventory.

## Authoring a source

Import `serve`/`main`, `document`, and `SnapshotSource` from `../sdk/index.mjs`. Implement `configure` and either `discover` or resumable `discoverPage`, plus `fetchRecord`. For custom traversals, implement `sync(checkpoint, config, signal, credentials)` directly. Checkpoints are proposals; the host commits them durably alongside staging. Check `AbortSignal` before work, do not log credentials/response bodies, and emit `discoveredIds` only for a complete authoritative inventory.

`SnapshotSource` supports a `beginRun` / `finishRun` hook for durable incremental watermarks. A run with `full: false` never returns a deletion inventory. The credential-safe HTTP helper rejects redirects and bounds response size, timeout, and retries. Public bookmark extraction uses the stricter `fetchPublicPage` helper.

## Verification

```sh
node --test plugins/sdk/sources.test.mjs plugins/aietalks/main.test.mjs
```

Tests use local temporary fixtures and injected API responses. They exercise restart-safe paging, incremental/full reconciliation, Git ignore behavior, archived transcripts, API failure, nested Notion blocks, both PR comment families, imports, public-network restrictions, and the actual stdio entrypoint. No user accounts are contacted.
