# Contributing to ragrep

Open an issue before you start a large change. See the [roadmap](docs/ROADMAP.md) for planned work.

## Setup

```bash
git clone https://github.com/fntune/ragrep
cd ragrep
cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
./rust/target/release/ragrep --help
```

For provider work, copy `.env.example` to `.env` and set the keys for the providers you use.

## Run the checks

```bash
make check
make test

# direct commands
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets --no-deps
cargo test --manifest-path rust/Cargo.toml
```

`make hooks` installs the pre-commit check for Rust formatting.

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
  config.rs     config loading and .env discovery
rust/engine/src/
  ingest/       records -> normalize -> chunk -> embed -> store
  query/        grep, semantic, hybrid retrieval
  index/        mmap vector search, chunks, BM25 storage
docs/           operations, benchmarks, decisions and roadmap
scripts/        offline latency benchmark and README image renderer
plugins/        source packages and shared SDK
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
