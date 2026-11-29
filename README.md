# ragrep

Search documents, tickets, and notes from one Rust binary with an on-disk index. Hybrid search combines dense vector results and BM25 keyword results in one ranked list.

[Install](#install) · [Quick start](#quick-start) · [Claude Code](#use-it-from-claude-code) · [Benchmarks](docs/BENCHMARKS.md) · [Reference](docs/REFERENCE.md) · [Operations](docs/OPERATIONS.md)

[![CI](https://github.com/fntune/ragrep/actions/workflows/ci.yml/badge.svg)](https://github.com/fntune/ragrep/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/fntune/ragrep)](https://github.com/fntune/ragrep/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![grep finds nothing for "I can't log in"; ragrep's hybrid search returns the sign-in page, and the exact code RL-1007 still ranks first](docs/assets/hero.svg)

<sub>Real output from the quick start below: 8 sample records and the offline `hash` embedder. Rendered by [`scripts/demo/render_hero.py`](scripts/demo/render_hero.py).</sub>

**3.3 ms median, 6.0 ms p95** for semantic search over **300,000 chunks** with every cache off: HNSW index, synthetic 1024-dim vectors, full HTTP round trip, 4 concurrent clients on a 4-vCPU cloud VM. [How it was measured](docs/BENCHMARKS.md#1-offline-latency).

**Status:** early (0.1). CI builds and tests on Linux x86_64.

## Install

Build from source with Rust stable:

```bash
git clone https://github.com/fntune/ragrep && cd ragrep
cargo install --path rust --locked
```

The checkout pins Rust 1.99.0 in `rust-toolchain.toml`; Rustup selects it
automatically. The minimum compiler version is 1.97.1, required by Rig.

Run `ragrep --version` to verify the install. See the [releases page](https://github.com/fntune/ragrep/releases) for binary archives.

## Quick start

This runs offline, with no API key, in a fresh directory:

```bash
mkdir ragrep-demo && cd ragrep-demo
base=https://raw.githubusercontent.com/fntune/ragrep/main/examples/quickstart
curl -fsSLO "$base/config.toml"                    # uses the offline hash embedder
mkdir -p data/quickstart/raw/handbook
curl -fsSL "$base/handbook.jsonl" -o data/quickstart/raw/handbook/records.jsonl   # 8 sample records
ragrep ingest                                      # chunk, embed, publish an index
```

Then search it:

```bash
ragrep "I can't log in"                    # hybrid: finds "How sign-in works"
ragrep "I can't log in" -m grep            # exact substring: 0 matches
ragrep "RL-1007"                           # exact codes still rank first
ragrep "account" -f team=identity --json   # metadata filter, JSON for scripts and agents
```

Serve the same index over HTTP:

```bash
ragrep serve --port 8080 &                                           # JSON API on port 8080
curl "http://localhost:8080/search?q=refund+policy&mode=hybrid&n=3"  # the same search, as JSON
```

The `hash` embedder shows the workflow, not real semantic quality. For that, set `[embedding] provider` to `voyage`, `openai` or `gemini` and put the key in `.env`, or point `openai` at a model server on your own machine. See [Providers](docs/REFERENCE.md#providers).

## Use it from Claude Code

Install the skill so Claude Code can use `ragrep --json`:

```bash
mkdir -p "${HOME}/.claude/skills/ragrep"
curl -fsSL https://raw.githubusercontent.com/fntune/ragrep/main/integrations/claude-code/ragrep/SKILL.md -o "${HOME}/.claude/skills/ragrep/SKILL.md"
```

For Codex, Cursor or any agent that reads `AGENTS.md`, add a line like this:

```markdown
To search project knowledge, run `ragrep "<question>" --json -n 8` and cite results by title and id.
```

The knowledge service also supports [MCP clients](docs/KNOWLEDGE-CLIENTS.md).

## Why not grep, or a vector database?

| | grep / ripgrep | Vector database | ANN library | ragrep |
|---|---|---|---|---|
| Finds a passage that uses other words | No | Yes | Yes | Yes |
| Ranks exact codes and names first | Yes | Only with hybrid set up | No | Yes, BM25 fused with dense |
| What you run | A binary | A service plus a client SDK | A library in your code | One binary: CLI and HTTP server |
| Chunking, embedding, incremental re-index | Not needed | You write it | You write it | Built in |
| Filters, dates, several indexes | Paths and globs | Yes | You write it | Yes |
| Auth, metrics, readiness probes | No | Varies | No | Built in |

## How it works

```mermaid
flowchart LR
  R[JSONL records, HTTP writes or a source plugin] --> C[Chunk]
  C --> E[Embed, cached by content hash]
  E --> G[(New generation on disk: vectors + BM25)]
  G -->|atomic flip of CURRENT| S[Live index]
  Q[Query] --> D[Dense search, flat or HNSW]
  Q --> B[BM25]
  S -.-> D
  S -.-> B
  D --> F[Reciprocal Rank Fusion]
  B --> F
  F --> X[Optional rerank]
  X --> O[Results]
```

- **Paraphrase and exact tokens in one list.** Dense vectors catch other wordings, BM25 catches codes, SKUs and function names, and Reciprocal Rank Fusion merges the two lists by rank, so neither score needs calibrating.
- **No half-built indexes.** Each ingest writes a new generation directory, then flips `CURRENT`.
- **Re-index only what changed.** A content-hash cache skips chunks that were already embedded.
- **Three modes.** `hybrid` (default), `semantic` (dense only) and `grep` (exact substring).

## Benchmarks

See benchmark methods, limitations, and commands in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Latency**, p50 / p95 in ms, caches off, over HTTP with 4 concurrent clients on a 4-vCPU cloud VM, synthetic 1024-dim vectors (2026-11-29). HNSW is an approximate nearest-neighbor graph index; flat is exact search.

| Chunks | Index | semantic | hybrid | hybrid + broad filter | grep |
|---:|---|---:|---:|---:|---:|
| 10,000 | flat | 5.1 / 13.9 | 5.4 / 15.6 | 3.4 / 8.4 | 1.3 / 3.0 |
| 300,000 | flat | 94.5 / 308 | 97.2 / 258 | 84.3 / 183 | 10.1 / 65 |
| 100,000 | hnsw | 3.1 / 6.2 | 3.3 / 6.7 | 31.4 / 92 | 3.5 / 21 |
| 300,000 | hnsw | **3.3 / 6.0** | **4.4 / 7.9** | 26.7 / 50 | 8.5 / 54 |

The grep timings use the previous workload. The current command,
`python3 scripts/bench/latency.py --caches off`, uses a new corpus and grep term
list. It does not reproduce this historical baseline. Synthetic vectors measure
speed, not relevance.

**Quality against vector databases** on BEIR, every system fed the same Voyage `voyage-4-large` vectors, 200 labeled queries per dataset (2026-06-09):

| Dataset | ragrep semantic nDCG@10 | Other systems, same vectors |
|---|---:|---:|
| SciFact | 0.812 | 0.813 |
| NFCorpus | 0.428 | 0.423 to 0.429 |
| FiQA | 0.797 | 0.798 to 0.802 |

Given the same vectors, ragrep's dense search matches Qdrant, Weaviate, Milvus Lite, Chroma, FAISS, hnswlib and the rest within 0.006 nDCG@10, and adds BM25, filters, auth and an HTTP API.

## Limits

- CI ships release binaries for Linux x86_64 only. Other platforms need a source build.
- The default `flat` index slows down as your corpus grows. Set `dense_kind = "hnsw"` for large corpora; HNSW builds take about 4 minutes for 300,000 chunks on 4 vCPUs.
- A broad metadata filter is slow with HNSW, because HNSW filters after the vector search.
- Hybrid is not always better than semantic. On the BEIR question sets above it scored lower, so measure on your own data.
- One writer per index, and no built-in replication. Serve read-only replicas from a published generation.
- A request that times out does not cancel search work already accepted.

The full list, and what is planned, is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Your data stays local

The index, the embedding cache and the raw records live in directories you choose, and ragrep sends no telemetry. Outbound calls go only to the embedding and rerank providers you configure, and to the upstream systems of any source plugin you install.

Watch the reranker: if `config.toml` has no `[reranker]` table, it defaults to Voyage, and each hybrid query and its top passages go to Voyage whenever `VOYAGE_API_KEY` is set. With the offline `hash` embedder or a local OpenAI-compatible server (Ollama, vLLM, TEI, LM Studio), plus `[reranker] provider = "none"`, nothing leaves the machine. The quick start config already sets both.

## Personal knowledge service and macOS app

The portable Rust service adds Search/Ask, source permissions, grounded citations,
query expansion, and personal feedback. The GPUI desktop app and Rust background
host integrate with Keychain and Spotlight. A separate App Intents extension
supplies the macOS Shortcuts actions.

```bash
cargo build --manifest-path rust/Cargo.toml --release --features local-embeddings --bin ragrep
./rust/target/release/ragrep service --ready-json
# In another terminal:
./rust/target/release/ragrep search "onboarding decisions" --experience enhanced
./rust/target/release/ragrep ask "What changed, and why?"
```

Use [macOS setup](macos/README.md) to build and run the desktop app. Developer clients
include [TypeScript and Python SDKs, CLI and MCP](docs/KNOWLEDGE-CLIENTS.md), a
[versioned HTTP contract](docs/KNOWLEDGE-SERVICE.md), and a
[Raycast extension](integrations/raycast/README.md). Source setup and import fallbacks
are documented in [the plugin guide](plugins/README.md). Model downloads and source
account credentials are configured explicitly in Settings. See the
[verification guide](docs/KNOWLEDGE-VERIFICATION.md) for local checks and setup limits.

## Docs

- [Reference](docs/REFERENCE.md): search flags, named indexes and connectors, HTTP API, providers, index upgrades.
- [Engine](docs/ENGINE.md): the `ragrep-engine` library contract for embedding the engine in another application.
- [Operations](docs/OPERATIONS.md): auth, readiness, metrics, on-disk layout, container image.
- [Benchmarks](docs/BENCHMARKS.md), [Source plugins](docs/SOURCE-PLUGINS.md), [Roadmap](docs/ROADMAP.md), [Decisions](docs/DECISIONS.md).

## Development

```bash
git clone https://github.com/fntune/ragrep && cd ragrep
make hooks      # once per clone: rustfmt pre-commit hook
make check      # fmt and clippy
make test       # cargo test
```

See [CONTRIBUTING](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
