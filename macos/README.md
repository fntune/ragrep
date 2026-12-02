# Ragrep for macOS

The GPUI app is a Rust client of the portable knowledge service. Its embedded Rust
`RagrepHost.app` owns the Rust service process, Keychain access,
Spotlight publication, and the private local model runtime. Closing the main
window leaves the background host running. Quit the host from its menu bar item.

The window follows system appearance and becomes opaque when you enable
Reduce Transparency. Select a sidebar source to limit search, or choose
**All sources** in the toolbar. Use a result's actions menu to copy its
excerpt or give relevance feedback.

## Build and run

Requirements: Apple Silicon, macOS 26 or newer, Xcode with its macOS SDK,
XcodeGen, Rust/Cargo 1.99.0 (selected by `rust-toolchain.toml`), Python 3, and
Node.js 22 or newer. Cargo builds the app and host. XcodeGen and Xcode build
only the bundled Apple App Intents extension.

From the repository root:

```sh
./script/build_and_run.sh             # build, install, launch
./script/build_and_run.sh --build     # create a local app bundle
./script/build_and_run.sh --test      # Rust desktop contract tests
./script/build_and_run.sh --verify    # launch and check authenticated readiness
./script/build_and_run.sh --logs      # launch and stream dev.ragrep logs
./script/build_and_run.sh --debug     # launch in lldb
```

Build mode writes `macos/build/Build/Products/Debug/Ragrep.app`. The installed application and its processes stay available during this build. Launch modes stop the running app and host, install the new bundle at `/Applications/Ragrep.app`, then use that copy. The script enables
`local-embeddings`, bundles source plugins and Node with its non-system
libraries, and signs the app, host, and Shortcuts extension for development.
`RAGREP_NODE_EXECUTABLE=/absolute/path/to/node` selects another Node runtime.
`RAGREP_SKIP_RUST_BUILD=1` reuses an already-built release service during desktop
iteration; that binary must support the `service` subcommand.

The desktop executable and host use Cargo's optimized release profile by
default. Set `RAGREP_DESKTOP_PROFILE=profiling` to retain line tables for
Instruments, or `RAGREP_DESKTOP_PROFILE=dev` for an unoptimized build. Set
`RAGREP_UI_TIMING_FILE` to a new absolute path to record timings when launching
with the build script. Each tab-separated row contains a stage, start time, and
duration in microseconds. Input-to-paint ends at CPU paint completion. Use
Instruments to measure display presentation separately.

## Developer ID distribution

The development build uses ad hoc signatures. To distribute a disk image, confirm control of the `dev.ragrep` bundle identifiers and the associated domain. Install a Developer ID Application certificate and store the Apple notarization credentials in a `notarytool` keychain profile.

```sh
export RAGREP_SIGNING_IDENTITY='Developer ID Application: Organization (TEAMID)'
export RAGREP_NOTARY_PROFILE='ragrep-notary'
./script/distribute_macos.sh
```

This command signs the runtime libraries, Node, the service, the extension, the host, and the app. It enables the hardened runtime and grants the JIT entitlement to Node. It submits the app to Apple, attaches the accepted ticket, and checks it with Gatekeeper. It then submits and staples the disk image at `macos/build/Ragrep-<architecture>.dmg`. The build uses the host architecture. Test the disk image on each supported Mac architecture before distribution.

The host bundle includes license and notice files from the selected Node distribution and from Homebrew packages that supply its dynamic libraries. For other library layouts, put the original notices under `$RAGREP_RUNTIME_NOTICES/<original-binary-filename>/`. The distribution build requires notices for each bundled runtime binary supplied by a third party. Review the notices against the selected versions before release.

## First use

1. Add a source in **Sources**. Each source has its own embedding profile,
   provider-context permission, Spotlight permission, and refresh interval.
   Plugin fields come from the plugin's declared configuration schema.
   macOS may ask for Files and Folders access when the selected source lives in
   a protected location. Allow access for Ragrep or its background host when prompted.
2. Choose **Anthropic**, **OpenRouter**, or **OpenAI compatible** in Settings when
   using a provider. The Anthropic and OpenRouter presets select Haiku 5.5 and keep
   separate credentials in macOS Keychain. Service settings contain credential
   references, never API keys. Cloud embeddings and provider answers are configured
   separately. In Ask, select **Provider · Haiku 5.5** to use the configured
   provider; only sources that allow provider AI context contribute evidence.
   **Automatic** uses a provider only when all selected evidence permits it,
   otherwise it uses the local model.
3. For local answers, install Ollama, then choose **Settings → Start local
   runtime**. Select a local model and choose **Download model** if needed.
   Model downloads need network access and disk space. Save Settings after the
   runtime starts. Ragrep owns a separate loopback instance on port 11435 with
   `OLLAMA_NO_CLOUD=1`; it does not attach to an unknown service using that port.
4. Enable **Live enhanced search** if wanted. Its model target, typing pause,
   and minimum query length are service settings. A provider target receives
   typed queries; source content remains governed by each source's permission.

The default local embedding model downloads on first use. Provider keys,
models, and accounts are not provisioned by the app. Search can display degraded
retrieval warnings while an embedding or answer model is unavailable.

## System surfaces and local state

**Start Ragrep at login** registers the embedded host through `SMAppService`.
If macOS requires approval, the app exposes **Approve in Login Items settings**.
The bundled App Intents extension provides **Search Ragrep** and **Ask Ragrep** shortcuts.
The extension is the only Swift target. It opens `ragrep://` URLs. A search
link runs a search. An Ask link fills the composer. Any app or website can
open an Ask link, so you must submit it before Ragrep can send evidence to a
model. Spotlight requires permission per source. Ragrep uses a named index
and records the last published identifiers on disk.

By default, Ragrep stores application state in `~/Library/Application Support/Ragrep`.

- `macos-connection.json`: owner-only app connection and platform tokens.
- `platform.sock`: owner-only platform RPC socket, with same-user peer checks.
- `service.log` and `local-model.log`: process diagnostics.
- `spotlight-ledger.json`: the last successful published identifiers per source.
- `spotlight-links.json`: durable routes used when Spotlight activates the helper;
  it forwards the selected result to the main app after a restart.
- The service's catalog, records, profiles, and durable operation state.

Set `RAGREP_DATA_DIR` to a non-empty path to override the default. The app propagates
that path to its host. The service binds an ephemeral loopback port, receives a
fresh bearer from the host, and exits when the host's input pipe closes. The host
restarts failed service processes. The app reconnects when discovery changes.
The helper removes ordinary API-key/config environment overrides and disables
`.env` discovery so the desktop profile uses its own settings.
