#!/usr/bin/env python3
"""Offline latency benchmark for `ragrep serve`.

Generates a deterministic synthetic corpus with the repo's load generator,
ingests it with a deterministic local embedder (no network, no API keys),
starts the server, and measures end-to-end HTTP latency per search mode at a
fixed client concurrency.

The embedder is synthetic, so these numbers describe latency, throughput,
ingest time and index size. They say nothing about retrieval quality; see
docs/BENCHMARKS.md for quality runs on BEIR datasets with real embeddings.

Usage:
    cargo build --release --manifest-path rust/Cargo.toml --bin ragrep
    python3 scripts/bench/latency.py --chunks 10000,100000 --dense flat,hnsw --caches on,off
"""

import argparse
import http.client
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "rust/tests/perf/load/generate_corpus.py"
QUERIES = [line for line in (ROOT / "rust/tests/perf/load/queries.txt").read_text().splitlines() if line.strip()]
GREP_TERMS = ["profile", "account", "article", "folder", "support", "transcript"]

MODES = {
    "grep": (GREP_TERMS, {"mode": "grep"}),
    "semantic": (QUERIES, {"mode": "semantic"}),
    "hybrid": (QUERIES, {"mode": "hybrid"}),
    "hybrid+filter": (QUERIES, {"mode": "hybrid", "filter": "portal_id=800"}),
}


CACHE_VARS = [
    "RAGREP_QUERY_CACHE_SIZE",
    "RAGREP_HNSW_SEARCH_CACHE_SIZE",
    "RAGREP_DENSE_SEARCH_CACHE_SIZE",
    "RAGREP_BM25_SCORE_CACHE_SIZE",
    "RAGREP_BM25_TOPK_CACHE_SIZE",
    "RAGREP_METADATA_CANDIDATE_CACHE_SIZE",
    "RAGREP_GREP_RESULT_CACHE_SIZE",
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1))))
    return ordered[k]


def get(conn: http.client.HTTPConnection, path: str) -> int:
    conn.request("GET", path)
    resp = conn.getresponse()
    resp.read()
    return resp.status


def wait_ready(port: int, proc: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ragrep serve exited with {proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            if get(conn, "/ready/loaded") == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("server did not become ready")


def run_mode(port: int, mode: str, requests: int, concurrency: int, n: int) -> dict:
    queries, params = MODES[mode]
    paths = [
        "/search?" + urllib.parse.urlencode({"q": q, "n": n, **params})
        for q in queries
    ]
    latencies: list[float] = []
    errors = 0
    lock = threading.Lock()
    counter = iter(range(requests))

    def worker() -> None:
        nonlocal errors
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        while True:
            with lock:
                i = next(counter, None)
            if i is None:
                break
            start = time.perf_counter()
            try:
                status = get(conn, paths[i % len(paths)])
            except OSError:
                status = 0
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            elapsed = (time.perf_counter() - start) * 1000
            with lock:
                if status == 200:
                    latencies.append(elapsed)
                else:
                    errors += 1

    wall = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - wall
    if not latencies:
        return {"mode": mode, "requests": requests, "errors": errors}
    return {
        "mode": mode,
        "requests": requests,
        "errors": errors,
        "qps": round(len(latencies) / wall, 1),
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(pct(latencies, 95), 2),
        "p99_ms": round(pct(latencies, 99), 2),
    }


def bench_case(binary: Path, work: Path, chunks: int, dense: str, args: argparse.Namespace) -> dict:
    case = work / f"{chunks}-{dense}"
    raw, index, config = case / "raw", case / "index", case / "config.toml"
    subprocess.run(
        [sys.executable, str(GENERATOR), "--chunks", str(chunks), "--dense-kind", dense,
         "--embedding-mode", "synthetic_dense", "--embed-dim", str(args.dim),
         "--raw-dir", str(raw), "--index-dir", str(index), "--config", str(config),
         "--meta", str(case / "meta.json")],
        check=True,
    )
    env = {**os.environ, "RUST_LOG": "warn"}
    start = time.perf_counter()
    subprocess.run([str(binary), "ingest", "--config", str(config)], check=True,
                   env=env, stdout=subprocess.DEVNULL)
    ingest_s = time.perf_counter() - start

    rows = []
    for caches in args.caches.split(","):
        serve_env = dict(env)
        if caches == "off":
            serve_env.update({k: "0" for k in CACHE_VARS})
        port = free_port()
        proc = subprocess.Popen(
            [str(binary), "serve", "--host", "127.0.0.1", "--port", str(port), "--config", str(config)],
            env=serve_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_ready(port, proc, args.ready_timeout)
            for mode in MODES:
                run_mode(port, mode, args.warmup, args.concurrency, args.n)
                rows.append({"caches": caches, **run_mode(port, mode, args.requests, args.concurrency, args.n)})
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    return {
        "chunks": chunks,
        "dense_kind": dense,
        "dim": args.dim,
        "ingest_s": round(ingest_s, 1),
        "index_mb": round(dir_size(index) / 1e6, 1),
        "modes": rows,
    }


def markdown(results: list[dict]) -> str:
    lines = [
        "| Chunks | Dense | Caches | Ingest s | Index MB | Mode | QPS | p50 ms | p95 ms | p99 ms | Errors |",
        "|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for case in results:
        for row in case["modes"]:
            lines.append(
                f"| {case['chunks']:,} | {case['dense_kind']} | {row['caches']} | {case['ingest_s']} | "
                f"{case['index_mb']} | {row['mode']} | {row.get('qps', '-')} | "
                f"{row.get('p50_ms', '-')} | {row.get('p95_ms', '-')} | "
                f"{row.get('p99_ms', '-')} | {row['errors']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", default="10000,100000", help="comma-separated corpus sizes")
    parser.add_argument("--dense", default="flat,hnsw", help="comma-separated dense kinds")
    parser.add_argument("--dim", type=int, default=1024, help="synthetic embedding dimension")
    parser.add_argument("--requests", type=int, default=2000, help="measured requests per mode")
    parser.add_argument("--warmup", type=int, default=200, help="warm-up requests per mode")
    parser.add_argument("--concurrency", type=int, default=4, help="concurrent client connections")
    parser.add_argument("-n", type=int, default=10, help="results per query")
    parser.add_argument("--ready-timeout", type=float, default=600)
    parser.add_argument("--binary", type=Path, default=ROOT / "rust/target/release/ragrep")
    parser.add_argument("--out", type=Path, default=Path("bench-out"))
    parser.add_argument("--caches", default="on,off",
                        help="server-side result caches: on (repeated queries hit them), off, or both")
    parser.add_argument("--keep", action="store_true", help="keep generated corpora and indexes")
    args = parser.parse_args()

    if not args.binary.exists():
        sys.exit(f"missing {args.binary}; build with cargo build --release first")
    work = Path(tempfile.mkdtemp(prefix="ragrep-bench-"))
    results = []
    try:
        for chunks in (int(c) for c in args.chunks.split(",")):
            for dense in args.dense.split(","):
                print(f"== {chunks} chunks, {dense}", file=sys.stderr, flush=True)
                results.append(bench_case(args.binary, work, chunks, dense, args))
                print(markdown(results[-1:]), file=sys.stderr, flush=True)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"kept {work}", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "machine": {"platform": platform.platform(), "cpus": os.cpu_count()},
        "settings": {k: str(v) for k, v in vars(args).items()},
        "results": results,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "results.md").write_text(markdown(results))
    print(markdown(results))


if __name__ == "__main__":
    main()
