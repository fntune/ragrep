#!/usr/bin/env python
"""Run a LlamaIndex retrieval benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import json
import math
import random
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.bundle import iter_vector_rows, read_manifest, read_manifest_jsonl
from lib.metrics import average_precision, dcg, load_summary, percentile


def parse_duration(raw: str) -> float:
    raw = raw.strip()
    if raw.endswith("ms"):
        return float(raw[:-2]) / 1000.0
    if raw.endswith("m"):
        return float(raw[:-1]) * 60.0
    if raw.endswith("s"):
        return float(raw[:-1])
    return float(raw)


def node_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": str(row["id"]),
        "doc_id": str(row["doc_id"]),
        "record_id": str(row["record_id"]),
        "index_id": str(row["index_id"]),
        "title": str(row.get("title", "")),
        "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
    }


def build_store(llama: Any, vectors_path: Path, batch_size: int) -> tuple[Any, dict[str, str], int]:
    TextNode = import_module("llama_index.core.schema").TextNode
    SimpleVectorStore = import_module("llama_index.core.vector_stores").SimpleVectorStore

    store = SimpleVectorStore()
    record_by_node: dict[str, str] = {}
    count = 0
    batch = []
    for row in iter_vector_rows(vectors_path):
        node = TextNode(
            id_=str(row["id"]),
            text=str(row.get("text", "")),
            metadata=node_metadata(row),
            embedding=row["vector"],
        )
        batch.append(node)
        record_by_node[node.node_id] = str(row["record_id"])
        if len(batch) >= batch_size:
            store.add(batch)
            count += len(batch)
            batch.clear()
    if batch:
        store.add(batch)
        count += len(batch)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return store, record_by_node, count


def query_store(
    store: Any,
    record_by_node: dict[str, str],
    vector: list[float],
    limit: int,
    mode: str,
) -> tuple[list[str], float]:
    VectorStoreQuery = import_module("llama_index.core.vector_stores").VectorStoreQuery

    started = time.perf_counter()
    query = VectorStoreQuery(
        query_embedding=vector,
        similarity_top_k=limit,
        mode=mode,
    )
    result = store.query(query)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    ids = getattr(result, "ids", None) or []
    if not ids and getattr(result, "nodes", None):
        ids = [node.node_id for node in result.nodes]
    hits: list[str] = []
    seen: set[str] = set()
    for node_id in ids:
        record_id = record_by_node.get(str(node_id), "")
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def evaluate_quality(
    store: Any,
    record_by_node: dict[str, str],
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    mode: str,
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
            hits, elapsed_ms = query_store(store, record_by_node, query["vector"], limit, mode)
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
    store: Any,
    record_by_node: dict[str, str],
    query_rows: list[dict[str, Any]],
    limit: int,
    mode: str,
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
            _, elapsed_ms = query_store(store, record_by_node, query["vector"], limit, mode)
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
                "system": "llamaindex",
                "lane": "framework",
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
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--mode", default="default")
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    args = parser.parse_args()

    try:
        try:
            llama = import_module("llama_index.core")
        except Exception as exc:
            raise RuntimeError(
                "LlamaIndex core package could not be imported; run with a Python environment that has a working 'llama-index-core' install"
            ) from exc

        args.out_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))

        started = time.perf_counter()
        store, record_by_node, points = build_store(llama, vectors_path, args.batch_size)
        ingest_seconds = time.perf_counter() - started

        quality = evaluate_quality(
            store, record_by_node, query_rows, qrels, args.limit, args.mode
        )
        (args.out_dir / "quality-vector.json").write_text(
            json.dumps(quality, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        load = run_load(
            store,
            record_by_node,
            query_rows,
            args.limit,
            args.mode,
            parse_duration(args.load_duration),
            args.load_rps,
            args.load_workers,
        )
        (args.out_dir / "load-vector.json").write_text(
            json.dumps(load, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        meta = {
            "system": "llamaindex",
            "lane": "framework",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": getattr(llama, "__version__", "unknown"),
            "mode": args.mode,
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
        print(f"llamaindex adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
