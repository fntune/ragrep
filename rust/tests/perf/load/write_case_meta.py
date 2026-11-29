#!/usr/bin/env python
"""Write case metadata for the load-result summarizer."""

import argparse
import json
import platform
import subprocess
from pathlib import Path


def git_value(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--corpus-size", required=True)
    parser.add_argument("--dense-kind", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--auth-mode", required=True)
    parser.add_argument("--rerank-mode", required=True)
    parser.add_argument("--embedding-mode", required=True)
    parser.add_argument("--runtime-dim", default="")
    parser.add_argument("--dim-expansion", default="")
    parser.add_argument("--duration", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--batch-legs", type=int, required=True)
    parser.add_argument("--systems", default="ragrep")
    parser.add_argument("--adapter-modes", default="")
    parser.add_argument("--adapter-rps", default="")
    parser.add_argument("--adapter-batch-size", type=int, default=0)
    parser.add_argument("--adapter-filter", default="")
    parser.add_argument("--adapter-timeout-seconds", default="")
    parser.add_argument("--memory-interval-ms", type=int, default=1000)
    parser.add_argument("--idle-memory-seconds", type=float, default=2.0)
    parser.add_argument("--bundle-exported", default="")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--reuse-generated", default="")
    parser.add_argument("--hnsw-ef-construction", default="")
    parser.add_argument("--hnsw-ef-search", default="")
    parser.add_argument("--hnsw-exact-candidate-limit", default="")
    parser.add_argument("--status", default="complete")
    parser.add_argument("--failure-stage", default="")
    parser.add_argument("--failure-reason", default="")
    parser.add_argument("--command", required=True)
    args = parser.parse_args()

    data = {
        "profile": args.profile,
        "corpus_size": args.corpus_size,
        "dense_kind": args.dense_kind,
        "config": args.config,
        "chunks": args.chunks,
        "generation": args.generation,
        "auth_mode": args.auth_mode,
        "rerank_mode": args.rerank_mode,
        "embedding_mode": args.embedding_mode,
        "runtime_dim": int(args.runtime_dim) if args.runtime_dim else None,
        "dim_expansion": args.dim_expansion or None,
        "duration": args.duration,
        "scenarios": [s.strip() for s in args.scenarios.split(",") if s.strip()],
        "batch_legs": args.batch_legs,
        "systems": [s.strip() for s in args.systems.split(",") if s.strip()],
        "adapter_modes": [s.strip() for s in args.adapter_modes.split(",") if s.strip()],
        "adapter_rps": float(args.adapter_rps) if args.adapter_rps else None,
        "adapter_batch_size": args.adapter_batch_size or None,
        "adapter_filter": args.adapter_filter or None,
        "adapter_timeout_seconds": float(args.adapter_timeout_seconds)
        if args.adapter_timeout_seconds
        else None,
        "memory_interval_ms": args.memory_interval_ms,
        "idle_memory_seconds": args.idle_memory_seconds,
        "bundle_exported": args.bundle_exported == "1",
        "work_dir": args.work_dir or None,
        "reuse_generated": args.reuse_generated == "1",
        "hnsw_ef_construction": int(args.hnsw_ef_construction)
        if args.hnsw_ef_construction
        else None,
        "hnsw_ef_search": int(args.hnsw_ef_search) if args.hnsw_ef_search else None,
        "hnsw_exact_candidate_limit": int(args.hnsw_exact_candidate_limit)
        if args.hnsw_exact_candidate_limit
        else None,
        "status": args.status,
        "failure_stage": args.failure_stage or None,
        "failure_reason": args.failure_reason or None,
        "command": args.command,
        "commit": git_value(["rev-parse", "--short", "HEAD"]),
        "branch": git_value(["branch", "--show-current"]),
        "machine": platform.platform(),
    }
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
