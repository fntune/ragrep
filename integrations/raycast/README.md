# Ragrep for Raycast

Search knowledge, expand a query on demand, ask with streamed answers, inspect
exact evidence, record feedback, and synchronize sources through the TypeScript SDK.

From this directory run `npm ci --prefix ../../sdk/typescript`, `npm ci`,
`npm run build`, and `npm run dev` to install the extension into Raycast for
development. The build uses the local `../../sdk/typescript` package.
`npm run typecheck` validates the UI source. Run `npm test` with Node 22.6 or later to check Markdown rendering.

Before a Store submission, publish the client to npm, replace the local dependency with its published version, and update the lockfile. Confirm that the submitting Raycast account controls the `fntune` author profile.

Run Ragrep first. By default the extension reads the owner-only discovery file
at `${HOME}/Library/Application Support/Ragrep/connection.json`. For another data
directory, select its connection file in extension preferences. For a remote
service, set both Service URL and Service Token; the token preference uses the
password field type. Service and provider credentials are separate.

Search uses Standard mode as you type, with a source scope dropdown and frozen
pagination. The results header shows total search latency; each item shows how
long after search start it was first retrieved. Timings stay fixed when loading
more results and are hidden for older services that do not report them.
**Expand Search Query** explicitly requests Enhanced search. Choose
**Ask This Question** to start answer generation. Closing the answer view or
choosing **Cancel Answer** cancels its service operation.

The extension follows Raycast's [List](https://developers.raycast.com/api-reference/user-interface/list),
[Preferences](https://developers.raycast.com/api-reference/preferences), and
[manifest](https://developers.raycast.com/information/manifest) contracts.
