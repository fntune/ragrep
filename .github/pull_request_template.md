## What this changes

<!-- What a user or operator sees before and after. One or two sentences each. -->

Before:

After:

## How

<!-- The approach, and anything a reviewer should look at closely. -->

## Checks

- [ ] `cargo fmt --manifest-path rust/Cargo.toml --check`
- [ ] `cargo clippy --manifest-path rust/Cargo.toml --all-targets --no-deps`
- [ ] `cargo test --manifest-path rust/Cargo.toml`
- [ ] Docs updated if CLI flags, config keys, HTTP routes or JSON output changed
