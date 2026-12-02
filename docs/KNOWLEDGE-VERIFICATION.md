# Knowledge service verification

Use the Rust fixture suites to check service recovery, source policy, model
admission, provider credentials, cancellation, and trace-log privacy. The client
checks compare HTTP, CLI, MCP stdio and HTTP, TypeScript, and Python. They cover
records, evidence, explicit empty scope, errors, and streamed Ask events. The
SDK suites validate shared schema fixtures and accept older responses that
omit search timings. Source-plugin tests use temporary data and fixture API
responses.

The managed Chrome source test also uses Node from `PATH`. It runs the bundled
bookmark adapter against temporary profiles through the service and its worker.

Run from the repository root:

```sh
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets --no-deps -- -D warnings
cargo clippy --manifest-path rust/Cargo.toml --all-targets --features local-embeddings --no-deps -- -D warnings
cargo test --manifest-path rust/Cargo.toml
cargo check --manifest-path rust/Cargo.toml -p ragrep-engine --target aarch64-apple-ios
cargo build --manifest-path rust/Cargo.toml --release --features local-embeddings --bin ragrep
node --test plugins/sdk/sources.test.mjs plugins/aietalks/main.test.mjs
npm ci --prefix sdk/typescript
npm test --prefix sdk/typescript
uv run --no-project --with jsonschema --with-editable ./sdk/python python -m unittest discover -s sdk/python/tests
uv run --no-project --with-editable ./sdk/python python script/verify_service_clients.py --binary rust/target/release/ragrep
python3 script/verify_local_retrieval.py
./script/build_and_run.sh --test
```

The local retrieval check uses CPU MiniLM. Local answer generation requires
Ollama and a downloaded model. The macOS packaging check uses ad-hoc signatures.
Distribution signing and notarization require a Developer ID.
