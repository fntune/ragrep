SHELL := /usr/bin/env bash
-include .env
export
.PHONY: help install ingest query stats inspect check hooks test clean serve \
        e2e eval load bench bench-validate quality-gate quality-gate-smoke \
        performance-gate-smoke load-product-smoke demo-smoke build-ui dev \
        perf-venv bench-latency

CONFIG ?= config.toml
LOG_LEVEL ?= INFO
INDEX_DIR ?= data/index
PYTHON ?= python
RAGREP := cargo run --manifest-path rust/Cargo.toml --

help:
	@echo "ragrep — Rust hybrid retrieval pipeline"
	@echo ""
	@echo "Setup:"
	@echo "  install          Build the release binary"
	@echo ""
	@echo "Pipeline:"
	@echo "  ingest           Build a generation (INDEX=<id> for one named index)"
	@echo "  query            Query the index (Q='question')"
	@echo "  stats            Show index statistics"
	@echo "  inspect          Inspect raw data and pipeline output"
	@echo ""
	@echo "Server:"
	@echo "  serve            Run local search server on port 8080"
	@echo ""
	@echo "Development:"
	@echo "  hooks            Install git pre-commit hook (local rustfmt check)"
	@echo "  check            Run linting and type checking"
	@echo "  test             Run tests"
	@echo "  bench            Run standard-dataset retrieval/load benchmark"
	@echo "  bench-latency    Offline latency benchmark (no API keys, no k6)"
	@echo "  bench-validate   Validate BEIR-format benchmark input"
	@echo "  quality-gate     Run two benchmark passes and strict quality comparison"
	@echo "  quality-gate-smoke  Run deterministic CI-sized quality gate"
	@echo "  performance-gate-smoke  Run deterministic CI-sized load gate"
	@echo "  load-product-smoke  Run local product-adapter load smoke"
	@echo "  perf-venv        Build the competitor-adapter Python env (uv, Python 3.12)"
	@echo "  demo-smoke       Run the live demo ingest/server/API/metrics/dashboard smoke"
	@echo "  build-ui         Build the dashboard SPA (ui/ -> ui/dist)"
	@echo "  dev              Run the dashboard Vite dev server (proxies API to :8080)"
	@echo "  clean            Remove data/index/ directory"
	@echo ""
	@echo "Dashboard:"
	@echo "  The retrieval console is served by 'ragrep serve' at /. The release"
	@echo "  binary embeds ui/dist; 'make install' builds it first."
	@echo ""
	@echo "Search:"
	@echo "  ragrep <term> [-n 5] [--index help-articles] [--full]"
	@echo "  ragrep <term> --server http://localhost:8080"

install: build-ui
	cargo build --manifest-path rust/Cargo.toml --release --bin ragrep

build-ui:
	cd ui && npm ci && npm run build

# Vite dev server with API proxy to a locally-running `ragrep serve`.
# Run `make serve` in another shell.
dev:
	cd ui && npm run dev

serve:
	$(RAGREP) serve --config $(CONFIG) --port 8080

INGEST_ARGS :=
ifdef FORCE
INGEST_ARGS += --force
endif
ifdef INDEX
INGEST_ARGS += --index $(INDEX)
endif

ingest:
	$(RAGREP) ingest --config $(CONFIG) $(INGEST_ARGS)

query:
ifdef Q
	$(RAGREP) "$(Q)" --config $(CONFIG)
else
	$(RAGREP)
endif

stats:
	$(RAGREP) stats --config $(CONFIG)

INSPECT_ARGS :=
ifdef INDEX
INSPECT_ARGS += --index $(INDEX)
endif
ifdef GREP
INSPECT_ARGS += --grep "$(GREP)"
endif
ifdef N
INSPECT_ARGS += -n $(N)
endif
ifdef FULL
INSPECT_ARGS += --full
endif

inspect:
	$(RAGREP) inspect $(MODE) --config $(CONFIG) $(INSPECT_ARGS)

check:
	cargo fmt --manifest-path rust/Cargo.toml --check
	cargo clippy --manifest-path rust/Cargo.toml --all-targets --no-deps

hooks:
	git config core.hooksPath .githooks
	@echo "git hooks installed (core.hooksPath -> .githooks)"

test:
	cargo test --manifest-path rust/Cargo.toml

# Integration tests: e2e drives ingest → search via the public crate API
# without spawning the binary. eval reports recall@5 / MRR against a small
# committed smoke fixture (see rust/tests/fixtures/eval.json).
e2e:
	cargo test --manifest-path rust/Cargo.toml --test e2e

eval:
	cargo test --manifest-path rust/Cargo.toml --test eval -- --nocapture

# Release-only load gate (needs k6). Builds, serves a corpus, runs the k6
# scripts, writes reports to rust/tests/perf/load/out/, tears down. Not in `make
# test` / CI (k6 + a real corpus aren't there). See rust/tests/perf/load/README.md.
load:
	@bash rust/tests/perf/load/run.sh

# Competitor-adapter Python environment for the perf harness. Run harnesses
# against it with PYTHON=rust/tests/perf/.venv/bin/python.
perf-venv:
	uv venv rust/tests/perf/.venv --python 3.12
	uv pip install --python rust/tests/perf/.venv/bin/python -r rust/tests/perf/requirements.txt
	uv pip freeze --python rust/tests/perf/.venv/bin/python > rust/tests/perf/requirements.lock

# Standard-dataset benchmark harness (needs k6 + Python). Imports BEIR-format
# corpora, ingests through ragrep, evaluates qrels metrics, and runs load over
# the same query set. See rust/tests/perf/bench/README.md.
bench:
	@bash rust/tests/perf/bench/run.sh

# Offline latency benchmark: synthetic corpus, no network, stdlib Python only.
BENCH_LATENCY_ARGS ?= --chunks 10000 --dense flat,hnsw --caches off
bench-latency:
	cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
	python3 scripts/bench/latency.py $(BENCH_LATENCY_ARGS)

bench-validate:
	@datasets="$(BENCH_DATASETS)"; \
	if [ -z "$$datasets" ]; then datasets="scifact"; fi; \
	if [ "$$datasets" = "matrix" ]; then \
	  datasets="$$( $(PYTHON) rust/tests/perf/bench/matrix.py --list datasets --csv )"; \
	fi; \
	for dataset in $${datasets//,/ }; do \
	  $(PYTHON) rust/tests/perf/bench/beir/validate.py \
	    --data-dir "$${BENCH_DATA_DIR:-rust/tests/perf/bench/data}" \
	    --dataset "$$dataset" \
	    --split "$${BENCH_SPLIT:-test}"; \
	done

quality-gate:
	@bash rust/tests/perf/bench/quality_gate.sh

quality-gate-smoke:
	@PYTHON="$${PYTHON:-python}" \
	BENCH_DATA_DIR="$${BENCH_DATA_DIR:-rust/tests/perf/bench/fixtures/tiny-beir}" \
	BENCH_DATASETS="$${BENCH_DATASETS:-smoke-support}" \
	BENCH_SPLIT="$${BENCH_SPLIT:-test}" \
	BENCH_PROFILE=smoke \
	BENCH_SYSTEMS=ragrep \
	BENCH_DENSE_KINDS=flat,hnsw \
	BENCH_EMBEDDING_MODE=hash \
	BENCH_DOC_LIMIT=0 \
	BENCH_QUERY_LIMIT=0 \
	BENCH_EVAL_MODES=semantic,hybrid \
	BENCH_LOAD_MODES= \
	BENCH_DURATION=0s \
	BENCH_RPS=0 \
	QUALITY_MODELS=bench-hash-a,bench-hash-b \
	QUALITY_OUT_DIR="$${QUALITY_OUT_DIR:-rust/tests/perf/bench/out/quality-gate-smoke}" \
	bash rust/tests/perf/bench/quality_gate.sh

performance-gate-smoke:
	@PYTHON="$${PYTHON:-python}" \
	PORT="$${PORT:-18080}" \
	LOAD_PROFILE=smoke \
	LOAD_SYSTEMS=ragrep \
	LOAD_EMBEDDING_MODE=hash \
	LOAD_CORPUS_SIZES="$${LOAD_CORPUS_SIZES:-120}" \
	LOAD_DENSE_KINDS="$${LOAD_DENSE_KINDS:-flat}" \
	LOAD_SCENARIOS="$${LOAD_SCENARIOS:-semantic,hybrid,grep,filtered,batch}" \
	DURATION="$${DURATION:-1s}" \
	RPS_SEMANTIC="$${RPS_SEMANTIC:-1}" \
	RPS_HYBRID="$${RPS_HYBRID:-1}" \
	RPS_GREP="$${RPS_GREP:-1}" \
	RPS_FILTERED="$${RPS_FILTERED:-1}" \
	RPS_BATCH="$${RPS_BATCH:-1}" \
	LOAD_OUT_DIR="$${LOAD_OUT_DIR:-rust/tests/perf/load/out/performance-gate-smoke}" \
	bash rust/tests/perf/load/run.sh

load-product-smoke:
	@PYTHON="$${PYTHON:-python}" \
	PORT="$${PORT:-18860}" \
	LOAD_PROFILE=custom \
	LOAD_CORPUS_SIZES="$${LOAD_CORPUS_SIZES:-1000}" \
	LOAD_DENSE_KINDS="$${LOAD_DENSE_KINDS:-hnsw}" \
	LOAD_EMBEDDING_MODE="$${LOAD_EMBEDDING_MODE:-synthetic_dense}" \
	LOAD_EMBED_DIM="$${LOAD_EMBED_DIM:-64}" \
	LOAD_HNSW_EF_CONSTRUCTION="$${LOAD_HNSW_EF_CONSTRUCTION:-16}" \
	LOAD_HNSW_EF_SEARCH="$${LOAD_HNSW_EF_SEARCH:-64}" \
	LOAD_SYSTEMS="$${LOAD_SYSTEMS:-ragrep,qdrant,weaviate,milvus,chroma}" \
	QDRANT_LOCAL_PATH="$${QDRANT_LOCAL_PATH:-/tmp/ragrep-product-smoke/qdrant-local}" \
	WEAVIATE_EMBEDDED_PATH="$${WEAVIATE_EMBEDDED_PATH:-/tmp/ragrep-product-smoke/weaviate-embedded}" \
	WEAVIATE_EMBEDDED_PORT="$${WEAVIATE_EMBEDDED_PORT:-18861}" \
	WEAVIATE_EMBEDDED_GRPC_PORT="$${WEAVIATE_EMBEDDED_GRPC_PORT:-18862}" \
	MILVUS_LITE_PATH="$${MILVUS_LITE_PATH:-/tmp/ragrep-product-smoke/milvus-lite}" \
	LOAD_ADAPTER_MODES="$${LOAD_ADAPTER_MODES:-vector,vector_filtered,vector_batch,vector_filtered_batch}" \
	LOAD_ADAPTER_RPS="$${LOAD_ADAPTER_RPS:-1}" \
	LOAD_ADAPTER_BATCH_SIZE="$${LOAD_ADAPTER_BATCH_SIZE:-2}" \
	LOAD_ADAPTER_TIMEOUT_SECONDS="$${LOAD_ADAPTER_TIMEOUT_SECONDS:-300}" \
	DURATION="$${DURATION:-1s}" \
	LOAD_SCENARIOS="$${LOAD_SCENARIOS:-semantic}" \
	RPS_SEMANTIC="$${RPS_SEMANTIC:-1}" \
	LOAD_OUT_DIR="$${LOAD_OUT_DIR:-rust/tests/perf/load/out/product-local-smoke}" \
	bash rust/tests/perf/load/run.sh

demo-smoke:
	@bash scripts/demo/smoke.sh

clean:
	@echo "Removing data/index/..."
	rm -rf data/index/
	@echo "Clean complete"
