# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-30

First public release.

### Added

- `ragrep` CLI: ingest JSONL records into an on-disk index, then search in `hybrid`, `semantic` or `grep` mode. Hybrid fuses dense vectors and BM25 with Reciprocal Rank Fusion.
- `ragrep serve`: an HTTP API with bearer or tenant-key auth, metrics, readiness probes, batch search, cursors and typed metadata filters.
- Flat and HNSW vector indexes, atomic index generations, and an embedding cache keyed by content hash.
- Embedding providers: Voyage, OpenAI and compatible servers, Gemini (text and images), local fastembed, and the offline `hash` embedder.
- `ragrep-engine`: the same index and search as a Rust library, with a `Source` trait, keyword-only engines and iOS support.
- `ragrep service`: a personal knowledge service with source plugins, per-source permissions, Ask with citations, and TypeScript and Python SDKs, an MCP server and a versioned HTTP contract.
- The macOS app with a background host, Keychain, Spotlight and Shortcuts, and a Raycast extension.
- Linux x86_64 release binaries.

[0.1.0]: https://github.com/fntune/ragrep/releases/tag/v0.1.0
