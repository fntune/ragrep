#!/usr/bin/env python
"""Evaluate ragrep search output against qrels."""

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.bundle import parse_filter, read_manifest_jsonl, read_queries
from lib.metrics import average_precision, dcg, percentile


def value_matches(value: Any, needle: str) -> bool:
    if isinstance(value, bool):
        normalized = needle.strip().lower()
        return normalized in {"true", "1"} if value else normalized in {"false", "0"}
    if isinstance(value, int):
        try:
            return int(needle.strip()) == value
        except ValueError:
            return False
    if isinstance(value, float):
        try:
            parsed = float(needle.strip())
        except ValueError:
            return False
        return abs(parsed - value) <= max(abs(parsed), abs(value), 1.0) * 1e-12
    return str(value).lower() == needle.lower()


def filter_record_ids(vectors_path: Path, raw_filter: str) -> set[str]:
    filt = parse_filter(raw_filter)
    if filt is None:
        return set()
    key, needle = filt
    _, rows = read_manifest_jsonl(vectors_path)
    out: set[str] = set()
    for row in rows:
        metadata = row.get("metadata") or {}
        if key in metadata and value_matches(metadata[key], needle):
            out.add(str(row["record_id"]))
    return out


def filter_qrels(
    qrels: dict[str, dict[str, int]],
    allowed_record_ids: set[str],
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for query_id, rels in qrels.items():
        filtered = {doc_id: rel for doc_id, rel in rels.items() if doc_id in allowed_record_ids}
        if filtered:
            out[query_id] = filtered
    return out


def queries_with_qrels(
    queries: list[tuple[str, str]],
    qrels: dict[str, dict[str, int]],
) -> list[tuple[str, str]]:
    return [(query_id, text) for query_id, text in queries if query_id in qrels]


def unique_record_ids(results: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for hit in results:
        record_id = str(hit.get("record_id", ""))
        if record_id and record_id not in seen:
            out.append(record_id)
            seen.add(record_id)
    return out


def query_search(
    base_url: str,
    index_id: str,
    mode: str,
    text: str,
    n: int,
    raw_filter: str | None,
) -> tuple[int, dict[str, Any], float]:
    params = urllib.parse.urlencode(
        {
            "q": text,
            "mode": mode,
            "n": str(n),
            "index": index_id,
            "context": "0",
            "scores": "true",
        }
    )
    if raw_filter:
        params = f"{params}&{urllib.parse.urlencode({'filter': raw_filter})}"
    url = f"{base_url}/search?{params}"
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            body = response.read()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return response.status, json.loads(body), elapsed_ms
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            body = json.loads(exc.read())
        except Exception:
            body = {"error": str(exc)}
        return exc.code, body, elapsed_ms


def query_batch(
    base_url: str,
    index_id: str,
    text: str,
    n: int,
    batch_legs: int,
) -> tuple[int, dict[str, Any], float]:
    legs = [{"id": f"leg_{idx}", "index": index_id} for idx in range(1, batch_legs + 1)]
    body = json.dumps(
        {
            "q": text,
            "defaults": {
                "mode": "hybrid",
                "n": n,
                "context": 0,
                "scores": True,
                "metadata": False,
                "total_matches": False,
            },
            "legs": legs,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/search/batch",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read())
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return response.status, payload, elapsed_ms
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            payload = json.loads(exc.read())
        except Exception:
            payload = {"error": str(exc)}
        return exc.code, payload, elapsed_ms


def evaluate(
    base_url: str,
    index_id: str,
    queries: list[tuple[str, str]],
    qrels: dict[str, dict[str, int]],
    mode: str,
    n: int,
    raw_filter: str | None,
    batch_legs: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    totals = {
        "success@5": 0.0,
        "success@10": 0.0,
        "precision@5": 0.0,
        "precision@10": 0.0,
        "precision@100": 0.0,
        "recall@5": 0.0,
        "recall@10": 0.0,
        "recall@100": 0.0,
        "mrr@10": 0.0,
        "map@100": 0.0,
        "ndcg@10": 0.0,
    }
    latencies: list[float] = []
    errors = 0

    for qid, text in queries:
        if mode == "batch":
            status, payload, elapsed_ms = query_batch(base_url, index_id, text, n, batch_legs)
        else:
            api_mode = "hybrid" if mode == "filtered" else mode
            status, payload, elapsed_ms = query_search(
                base_url,
                index_id,
                api_mode,
                text,
                n,
                raw_filter if mode == "filtered" else None,
            )
        latencies.append(elapsed_ms)
        rels = qrels.get(qid, {})
        if status != 200:
            errors += 1
            rows.append({"query_id": qid, "status": status, "latency_ms": elapsed_ms, "error": payload})
            continue
        if mode == "batch":
            results = (
                payload.get("sections", {})
                .get("leg_1", {})
                .get("results", [])
            )
        else:
            results = payload.get("results", [])
        hits = unique_record_ids(results)
        relevant = {doc_id for doc_id, rel in rels.items() if rel > 0}
        first_relevant_rank = next((rank for rank, doc_id in enumerate(hits[:10], start=1) if doc_id in relevant), None)
        ideal = sorted(rels.values(), reverse=True)
        idcg10 = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal[:10], start=1))
        row = {
            "query_id": qid,
            "status": status,
            "latency_ms": elapsed_ms,
            "hits": hits[:n],
            "relevant": sorted(relevant),
            "success@5": float(any(doc_id in relevant for doc_id in hits[:5])),
            "success@10": float(any(doc_id in relevant for doc_id in hits[:10])),
            "precision@5": len(set(hits[:5]) & relevant) / 5.0,
            "precision@10": len(set(hits[:10]) & relevant) / 10.0,
            "precision@100": len(set(hits[:100]) & relevant) / 100.0,
            "recall@5": len(set(hits[:5]) & relevant) / len(relevant) if relevant else 0.0,
            "recall@10": len(set(hits[:10]) & relevant) / len(relevant) if relevant else 0.0,
            "recall@100": len(set(hits[:100]) & relevant) / len(relevant) if relevant else 0.0,
            "mrr@10": (1.0 / first_relevant_rank) if first_relevant_rank else 0.0,
            "map@100": average_precision(hits, rels, 100),
            "ndcg@10": (dcg(hits, rels, 10) / idcg10) if idcg10 > 0 else 0.0,
        }
        rows.append(row)
        for key in totals:
            totals[key] += row[key]

    count = max(1, len(queries))
    metrics = {key: value / count for key, value in totals.items()}
    metrics.update(
        {
            "queries": len(queries),
            "errors": errors,
            "error_rate": errors / count,
            "latency_p50_ms": percentile(latencies, 0.50),
            "latency_p95_ms": percentile(latencies, 0.95),
            "latency_p99_ms": percentile(latencies, 0.99),
        }
    )
    return {"mode": mode, "metrics": metrics, "queries": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--index-id", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--filter", default=None)
    parser.add_argument("--vectors", type=Path, default=None)
    parser.add_argument("--batch-legs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    queries = read_queries(args.queries)
    qrels = json.loads(args.qrels.read_text(encoding="utf-8"))
    if args.mode == "filtered":
        if not args.filter:
            raise ValueError("--filter is required for filtered mode")
        if args.vectors is None:
            raise ValueError("--vectors is required for filtered mode")
        allowed_record_ids = filter_record_ids(args.vectors, args.filter)
        qrels = filter_qrels(qrels, allowed_record_ids)
        queries = queries_with_qrels(queries, qrels)
    if args.mode == "batch" and (args.batch_legs <= 0 or args.batch_legs > 10):
        raise ValueError("--batch-legs must be between 1 and 10")
    result = evaluate(
        args.base_url,
        args.index_id,
        queries,
        qrels,
        args.mode,
        args.n,
        args.filter,
        args.batch_legs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
