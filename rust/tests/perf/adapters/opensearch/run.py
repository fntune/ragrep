#!/usr/bin/env python
"""Run an OpenSearch k-NN benchmark from a prepared ragrep bundle."""

import argparse
import base64
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.bundle import (
    iter_vector_rows,
    parse_duration,
    read_manifest,
    read_manifest_jsonl,
)
from lib.metrics import average_precision, dcg, load_summary, percentile


def request(
    method: str,
    base_url: str,
    path: str,
    body: dict[str, Any] | str | None = None,
    username: str | None = None,
    password: str | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        if isinstance(body, str):
            data = body.encode("utf-8")
            headers["Content-Type"] = "application/x-ndjson"
        else:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"ApiKey {api_key}"
    elif username is not None and password is not None:
        token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        if not raw:
            return {}
        return json.loads(raw)


def index_name(raw: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]", "-", raw).lower().strip("-_")
    if not name:
        raise ValueError("index name cannot be empty")
    if name[0] in "-_+":
        name = f"ragrep-{name}"
    return name[:255]


def space_type(metric: str) -> str:
    value = metric.lower()
    if value in {"cosinesimil", "l2", "innerproduct"}:
        return value
    if value == "cosine":
        return "cosinesimil"
    if value in {"ip", "inner_product"}:
        return "innerproduct"
    raise ValueError(f"unsupported OpenSearch metric {metric!r}")


def create_index(
    base_url: str,
    index: str,
    dim: int,
    metric: str,
    username: str | None,
    password: str | None,
    api_key: str | None,
) -> None:
    try:
        request(
            "DELETE",
            base_url,
            f"/{urllib.parse.quote(index)}",
            username=username,
            password=password,
            api_key=api_key,
            timeout=60.0,
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    request(
        "PUT",
        base_url,
        f"/{urllib.parse.quote(index)}",
        {
            "settings": {"index": {"knn": True, "knn.algo_param.ef_search": 100}},
            "mappings": {
                "properties": {
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": dim,
                        "space_type": space_type(metric),
                    },
                    "record_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "index_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "title": {"type": "text"},
                    "text": {"type": "text"},
                    "metadata_json": {"type": "text", "index": False},
                }
            },
        },
        username=username,
        password=password,
        api_key=api_key,
        timeout=60.0,
    )


def document(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": str(row["id"]),
        "doc_id": str(row["doc_id"]),
        "record_id": str(row["record_id"]),
        "index_id": str(row["index_id"]),
        "title": str(row.get("title", "")),
        "text": str(row.get("text", "")),
        "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
        "embedding": row["vector"],
    }


def bulk_index(
    base_url: str,
    index: str,
    vectors_path: Path,
    username: str | None,
    password: str | None,
    api_key: str | None,
    batch_size: int,
) -> int:
    count = 0
    lines: list[str] = []
    for row in iter_vector_rows(vectors_path):
        lines.append(json.dumps({"index": {"_index": index, "_id": str(row["id"])}}))
        lines.append(json.dumps(document(row)))
        if len(lines) >= batch_size * 2:
            send_bulk(base_url, lines, username, password, api_key)
            count += len(lines) // 2
            lines.clear()
    if lines:
        send_bulk(base_url, lines, username, password, api_key)
        count += len(lines) // 2
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    request(
        "POST",
        base_url,
        f"/{urllib.parse.quote(index)}/_refresh",
        username=username,
        password=password,
        api_key=api_key,
        timeout=60.0,
    )
    return count


def send_bulk(
    base_url: str,
    lines: list[str],
    username: str | None,
    password: str | None,
    api_key: str | None,
) -> None:
    payload = request(
        "POST",
        base_url,
        "/_bulk",
        "\n".join(lines) + "\n",
        username=username,
        password=password,
        api_key=api_key,
        timeout=120.0,
    )
    if payload.get("errors"):
        raise RuntimeError(json.dumps(payload.get("items", [])[:3], sort_keys=True))


def query_index(
    base_url: str,
    index: str,
    vector: list[float],
    limit: int,
    username: str | None,
    password: str | None,
    api_key: str | None,
) -> tuple[list[str], float]:
    started = time.perf_counter()
    payload = request(
        "POST",
        base_url,
        f"/{urllib.parse.quote(index)}/_search",
        {
            "size": limit,
            "_source": ["record_id"],
            "query": {"knn": {"embedding": {"vector": vector, "k": limit}}},
        },
        username=username,
        password=password,
        api_key=api_key,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    hits: list[str] = []
    seen: set[str] = set()
    for hit in payload.get("hits", {}).get("hits", []):
        record_id = str(hit.get("_source", {}).get("record_id", ""))
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def evaluate_quality(
    base_url: str,
    index: str,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    username: str | None,
    password: str | None,
    api_key: str | None,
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
    for query in query_rows:
        qid = str(query["id"])
        rels = qrels.get(qid, {})
        try:
            hits, elapsed_ms = query_index(
                base_url, index, query["vector"], limit, username, password, api_key
            )
            status = 200
        except Exception as exc:
            errors += 1
            rows.append({"query_id": qid, "status": 500, "error": str(exc)})
            continue
        latencies.append(elapsed_ms)
        relevant = {doc_id for doc_id, rel in rels.items() if rel > 0}
        first_relevant_rank = next(
            (rank for rank, doc_id in enumerate(hits[:10], start=1) if doc_id in relevant),
            None,
        )
        ideal = sorted(rels.values(), reverse=True)
        idcg10 = sum(
            (2**rel - 1) / math.log2(rank + 1)
            for rank, rel in enumerate(ideal[:10], start=1)
        )
        row = {
            "query_id": qid,
            "status": status,
            "latency_ms": elapsed_ms,
            "hits": hits[:limit],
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

    count = max(1, len(query_rows))
    metrics = {key: value / count for key, value in totals.items()}
    metrics.update(
        {
            "queries": len(query_rows),
            "errors": errors,
            "error_rate": errors / count,
            "latency_p50_ms": percentile(latencies, 0.50),
            "latency_p95_ms": percentile(latencies, 0.95),
            "latency_p99_ms": percentile(latencies, 0.99),
        }
    )
    return {"mode": "vector", "metrics": metrics, "queries": rows}


def run_load(
    base_url: str,
    index: str,
    query_rows: list[dict[str, Any]],
    limit: int,
    username: str | None,
    password: str | None,
    api_key: str | None,
    duration_s: float,
    rps: int,
    workers: int,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        return load_summary([], 0, 0.0)
    latencies: list[float] = []
    failures = 0

    def one() -> tuple[float, bool]:
        query = random.choice(query_rows)
        try:
            _, elapsed_ms = query_index(
                base_url, index, query["vector"], limit, username, password, api_key
            )
            return elapsed_ms, False
        except Exception:
            return 0.0, True

    start = time.perf_counter()
    deadline = start + duration_s
    interval = 1.0 / rps
    futures: list[concurrent.futures.Future[tuple[float, bool]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        next_at = start
        while next_at < deadline:
            now = time.perf_counter()
            if now < next_at:
                time.sleep(next_at - now)
            futures.append(pool.submit(one))
            next_at += interval
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        for future in concurrent.futures.as_completed(futures):
            elapsed_ms, failed = future.result()
            latencies.append(elapsed_ms)
            if failed:
                failures += 1
    elapsed = max(time.perf_counter() - start, duration_s)
    return load_summary(latencies, failures, elapsed)


def write_failure(out_dir: Path, exc: Exception) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "case.json").write_text(
        json.dumps(
            {
                "system": "opensearch",
                "lane": "product",
                "latency_scope": "retrieval_only",
                "query_source": "query_vectors.jsonl",
                "cache_state": "precomputed_query_vectors",
                "status": "failed",
                "error": str(exc),
                "quality_modes": [],
                "load_modes": [],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--url", default=os.environ.get("OPENSEARCH_URL", "http://127.0.0.1:9200"))
    parser.add_argument("--username", default=os.environ.get("OPENSEARCH_USERNAME", ""))
    parser.add_argument("--password", default=os.environ.get("OPENSEARCH_PASSWORD", ""))
    parser.add_argument("--api-key", default=os.environ.get("OPENSEARCH_API_KEY", ""))
    parser.add_argument("--index", default="")
    parser.add_argument("--metric", default="cosinesimil")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    args = parser.parse_args()

    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        index = index_name(args.index or f"ragrep-bench-{int(time.time())}")
        username = args.username or None
        password = args.password or None
        api_key = args.api_key or None
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        info = request(
            "GET",
            args.url,
            "/",
            username=username,
            password=password,
            api_key=api_key,
        )

        started = time.perf_counter()
        create_index(
            args.url, index, int(manifest["dim"]), args.metric, username, password, api_key
        )
        points = bulk_index(
            args.url, index, vectors_path, username, password, api_key, args.batch_size
        )
        ingest_seconds = time.perf_counter() - started

        quality = evaluate_quality(
            args.url, index, query_rows, qrels, args.limit, username, password, api_key
        )
        (args.out_dir / "quality-vector.json").write_text(
            json.dumps(quality, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        load = run_load(
            args.url,
            index,
            query_rows,
            args.limit,
            username,
            password,
            api_key,
            parse_duration(args.load_duration),
            args.load_rps,
            args.load_workers,
        )
        (args.out_dir / "load-vector.json").write_text(
            json.dumps(load, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        meta = {
            "system": "opensearch",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": info.get("version", {}).get("number", "unknown"),
            "index": index,
            "metric": space_type(args.metric),
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": int(manifest["dim"]),
            "provider_model": manifest.get("model"),
            "provider_dim": int(manifest["dim"]),
            "points": points,
            "queries": len(query_rows),
            "ingest_seconds": round(ingest_seconds, 3),
            "quality_modes": ["vector"],
            "load_modes": ["vector"] if args.load_rps > 0 else [],
        }
        (args.out_dir / "case.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(meta, sort_keys=True))
    except Exception as exc:
        write_failure(args.out_dir, exc)
        print(f"opensearch adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
