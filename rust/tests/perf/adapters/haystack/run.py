#!/usr/bin/env python
"""Run a Haystack retrieval benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from importlib import import_module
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

os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")


def document_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": str(row["id"]),
        "doc_id": str(row["doc_id"]),
        "record_id": str(row["record_id"]),
        "index_id": str(row["index_id"]),
        "title": str(row.get("title", "")),
        "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
    }


def build_retriever(
    haystack: Any,
    vectors_path: Path,
    batch_size: int,
    similarity: str,
    limit: int,
) -> tuple[Any, int]:
    Document = import_module("haystack").Document
    InMemoryEmbeddingRetriever = import_module("haystack.components.retrievers.in_memory").InMemoryEmbeddingRetriever
    InMemoryDocumentStore = import_module("haystack.document_stores.in_memory").InMemoryDocumentStore

    store = InMemoryDocumentStore(embedding_similarity_function=similarity)
    count = 0
    batch = []
    for row in iter_vector_rows(vectors_path):
        batch.append(
            Document(
                id=str(row["id"]),
                content=str(row.get("text", "")),
                meta=document_metadata(row),
                embedding=row["vector"],
            )
        )
        if len(batch) >= batch_size:
            count += store.write_documents(batch)
            batch.clear()
    if batch:
        count += store.write_documents(batch)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return InMemoryEmbeddingRetriever(document_store=store, top_k=limit), count


def query_retriever(
    retriever: Any,
    vector: list[float],
    limit: int,
) -> tuple[list[str], float]:
    started = time.perf_counter()
    result = retriever.run(query_embedding=vector, top_k=limit)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    hits: list[str] = []
    seen: set[str] = set()
    for document in result.get("documents", []):
        record_id = str(document.meta.get("record_id", ""))
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def evaluate_quality(
    retriever: Any,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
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
            hits, elapsed_ms = query_retriever(retriever, query["vector"], limit)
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
    retriever: Any,
    query_rows: list[dict[str, Any]],
    limit: int,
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
            _, elapsed_ms = query_retriever(retriever, query["vector"], limit)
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
                "system": "haystack",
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
    parser.add_argument("--similarity", default="cosine")
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    args = parser.parse_args()

    try:
        try:
            haystack = import_module("haystack")
        except Exception as exc:
            raise RuntimeError(
                "Haystack package could not be imported; run with a Python environment that has a working 'haystack-ai' install"
            ) from exc

        args.out_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))

        started = time.perf_counter()
        retriever, points = build_retriever(
            haystack, vectors_path, args.batch_size, args.similarity, args.limit
        )
        ingest_seconds = time.perf_counter() - started

        quality = evaluate_quality(retriever, query_rows, qrels, args.limit)
        (args.out_dir / "quality-vector.json").write_text(
            json.dumps(quality, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        load = run_load(
            retriever,
            query_rows,
            args.limit,
            parse_duration(args.load_duration),
            args.load_rps,
            args.load_workers,
        )
        (args.out_dir / "load-vector.json").write_text(
            json.dumps(load, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        meta = {
            "system": "haystack",
            "lane": "framework",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": getattr(haystack, "__version__", "unknown"),
            "similarity": args.similarity,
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
        print(f"haystack adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
