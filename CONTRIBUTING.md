# Contributing to ragrep

Open an issue before you start a large change. See the [roadmap](docs/ROADMAP.md)
for planned work. The [code of conduct](CODE_OF_CONDUCT.md) applies to contributors.

## Setup

```bash
git clone https://github.com/fntune/ragrep
cd ragrep
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
./rust/target/release/ragrep --help
```

For provider work, copy `.env.example` to `.env`. Uncomment and set the keys for the providers you use.
To require bearer authentication, generate a token with `openssl rand -hex 32` and set
`RAGREP_AUTH_TOKEN` to that value in the server's `.env` and in the client environment.

## Run the checks

```bash
make check
make test

# direct commands
cargo fmt --manifest-path rust/Cargo.toml --all --check
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets --no-deps -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --locked
```

`make hooks` installs the pre-commit check for Rust formatting.

Run the checks for each component you change from the repository root.

| Component | Checks |
|---|---|
| Web console | `npm ci --prefix ui`, then `npm run typecheck --prefix ui` and `npm run build --prefix ui`. |
| Source plugins | `node --test plugins/sdk/sources.test.mjs plugins/aietalks/main.test.mjs`. |
| TypeScript SDK | `npm ci --prefix sdk/typescript`, then `npm test --prefix sdk/typescript`. |
| Python SDK | In a Python 3.11+ virtual environment, run `python3 -m pip install './sdk/python[test]'` and `python3 -m unittest discover -s sdk/python/tests`. |
| Raycast | Build the TypeScript SDK, then run `npm ci --prefix integrations/raycast`, `npm test --prefix integrations/raycast` and `npm run build --prefix integrations/raycast`. |
| macOS app and host | On macOS, run `./script/build_and_run.sh --test`. See [build requirements](macos/README.md). |
| CLI, server or demo | Run `make demo-smoke` to ingest the handbook and search it over HTTP. |

If a change can affect latency, run `make bench-latency` before and after and put both results in the PR.

## Conventions

- Keep changes close to the relevant Rust module.
- Prefer direct, typed data flow over broad abstractions.
- Validate at API, env, IO, and filesystem boundaries.
- Do not swallow errors; surface file, line, plugin, and instance context with `anyhow::Context`.
- Add comments only for non-obvious constraints or compatibility behavior.
- Keep public JSON and CLI output stable for scripts.

## Where things live

```text
rust/src/
  cli/          clap subcommands and terminal output
  serve/        axum HTTP server
  service/      personal knowledge service and versioned API
  source/       source plugin host
  config.rs     config loading and .env discovery
rust/engine/src/
  ingest/       records -> normalize -> chunk -> embed -> store
  query/        grep, semantic, hybrid retrieval
  index/        mmap vector search, chunks, BM25 storage
docs/           operations, benchmarks, decisions and roadmap
script/         app build, packaging and client verification
scripts/        benchmarks, CLI demo and README image renderer
plugins/        source packages and shared SDK
macos/          native desktop app, host and Shortcuts extension
sdk/            TypeScript and Python clients
integrations/   Raycast extension and agent integrations
ui/             retrieval console SPA (Vite + React; embedded and served at /)
```

## Adding a connector

1. Add a module under `rust/engine/src/ingest/plugin/`.
2. Register the connector in `rust/engine/src/ingest/plugin/mod.rs`.
3. Define accepted record id fields, validation, list filtering, and normalization there.
4. Keep external API sync outside ragrep; applications write records into plugin instances.
5. Document the raw record shape in [`docs/REFERENCE.md`](docs/REFERENCE.md#named-indexes-and-connectors).
6. Add focused tests for valid records, rejected records, and instance-scoped behavior.

## Filing issues

Use the bug report or feature request template. Report security issues privately; see [SECURITY.md](SECURITY.md).
