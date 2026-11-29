#!/usr/bin/env python
"""Warm ragrep's server-side query embedding cache before load tests."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.metrics import percentile


def read_queries(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            query_id, text = line.split("\t", 1)
        except ValueError as exc:
            raise SystemExit(
                f"{path}:{line_no}: expected query_id<TAB>query text"
            ) from exc
        if text not in seen:
            rows.append((query_id, text))
            seen.add(text)
    return rows


def warm_one(
    base_url: str,
    index_id: str,
    mode: str,
    query: str,
    n: int,
    timeout: float,
) -> tuple[int, float, dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "mode": mode,
            "n": str(n),
            "index": index_id,
            "context": "0",
            "scores": "false",
        }
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(f"{base_url}/search?{params}", timeout=timeout) as response:
            response.read()
            return response.status, (time.perf_counter() - started) * 1000.0, {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, (time.perf_counter() - started) * 1000.0, {"error": body}
    except Exception as exc:
        return 0, (time.perf_counter() - started) * 1000.0, {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--index-id", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--mode", default="semantic", choices=["semantic", "hybrid"])
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    latencies: list[float] = []
    errors = 0
    for query_id, text in read_queries(args.queries):
        status, elapsed_ms, error = warm_one(
            args.base_url,
            args.index_id,
            args.mode,
            text,
            args.n,
            args.timeout,
        )
        latencies.append(elapsed_ms)
        if status != 200:
            errors += 1
        rows.append(
            {
                "query_id": query_id,
                "status": status,
                "latency_ms": elapsed_ms,
                **error,
            }
        )

    result = {
        "mode": args.mode,
        "queries": len(rows),
        "errors": errors,
        "error_rate": errors / max(1, len(rows)),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_p99_ms": percentile(latencies, 0.99),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
