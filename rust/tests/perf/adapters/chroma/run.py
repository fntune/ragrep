#!/usr/bin/env python
"""Run a Chroma vector benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import json
import math
import random
import shutil
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.bundle import (
    iter_vector_rows,
    metadata_scalar,
    parse_duration,
    read_manifest,
    read_manifest_jsonl,
)
from lib.metrics import (
    average_precision,
    dcg,
    load_summary,
    percentile,
    unique_record_ids,
)


def parse_modes(raw: str) -> list[str]:
    allowed = {"vector", "vector_filtered", "vector_batch", "vector_filtered_batch"}
    modes = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unsupported Chroma modes: {', '.join(unknown)}")
    out: list[str] = []
    seen: set[str] = set()
    for mode in modes:
        if mode not in seen:
            out.append(mode)
            seen.add(mode)
    return out


def parse_filter(raw: str | None) -> dict[str, Any] | None:
    if raw is None or not raw.strip():
        return None
    key, sep, value = raw.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"invalid filter {raw!r}; expected key=value")
    return {key.strip(): value.strip()}


def chroma_metadata(row: dict[str, Any]) -> dict[str, Any]:
    out = {
        "chunk_id": str(row["id"]),
        "doc_id": str(row["doc_id"]),
        "record_id": str(row["record_id"]),
        "index_id": str(row["index_id"]),
        "title": str(row.get("title", "")),
        "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
    }
    for key, value in (row.get("metadata") or {}).items():
        scalar = metadata_scalar(value)
        if scalar is not None:
            out[str(key)] = scalar
    return out


def create_collection(chromadb: Any, db_dir: Path, collection_name: str, space: str) -> Any:
    if db_dir.exists():
        shutil.rmtree(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": space},
        embedding_function=None,
    )


def upsert_vectors(collection: Any, vectors_path: Path, batch_size: int) -> int:
    count = 0
    ids: list[str] = []
    embeddings: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for row in iter_vector_rows(vectors_path):
        ids.append(str(row["id"]))
        embeddings.append(row["vector"])
        documents.append(str(row.get("text", "")))
        metadatas.append(chroma_metadata(row))
        if len(ids) >= batch_size:
            collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
            count += len(ids)
            ids, embeddings, documents, metadatas = [], [], [], []
    if ids:
        collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        count += len(ids)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return count


def query_collection(
    collection: Any,
    vector: list[float],
    limit: int,
    collection_size: int,
    where: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    n_results = max(1, min(limit, collection_size))
    started = time.perf_counter()
    kwargs: dict[str, Any] = {
        "query_embeddings": [vector],
        "n_results": n_results,
        "include": ["metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where
    result = collection.query(**kwargs)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    ids = (result.get("ids") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    rows = []
    for idx, metadata in enumerate(metadatas):
        row = dict(metadata or {})
        row["id"] = ids[idx] if idx < len(ids) else row.get("chunk_id", "")
        row["_distance"] = distances[idx] if idx < len(distances) else None
        rows.append(row)
    return rows, elapsed_ms


def query_batch_collection(
    collection: Any,
    vectors: list[list[float]],
    limit: int,
    collection_size: int,
    where: dict[str, Any] | None = None,
) -> tuple[list[list[dict[str, Any]]], float]:
    n_results = max(1, min(limit, collection_size))
    started = time.perf_counter()
    kwargs: dict[str, Any] = {
        "query_embeddings": vectors,
        "n_results": n_results,
        "include": ["metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where
    result = collection.query(**kwargs)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    all_ids = result.get("ids") or []
    all_metadatas = result.get("metadatas") or []
    all_distances = result.get("distances") or []
    out: list[list[dict[str, Any]]] = []
    for row_idx, metadatas in enumerate(all_metadatas):
        ids = all_ids[row_idx] if row_idx < len(all_ids) else []
        distances = all_distances[row_idx] if row_idx < len(all_distances) else []
        rows: list[dict[str, Any]] = []
        for idx, metadata in enumerate(metadatas):
            row = dict(metadata or {})
            row["id"] = ids[idx] if idx < len(ids) else row.get("chunk_id", "")
            row["_distance"] = distances[idx] if idx < len(distances) else None
            rows.append(row)
        out.append(rows)
    return out, elapsed_ms


def evaluate_quality(
    collection: Any,
    collection_size: int,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    mode: str = "vector",
    where: dict[str, Any] | None = None,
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
            result_rows, elapsed_ms = query_collection(
                collection, query["vector"], limit, collection_size, where
            )
            status = 200
        except Exception as exc:
            errors += 1
            rows.append({"query_id": qid, "status": 500, "error": str(exc)})
            continue
        latencies.append(elapsed_ms)
        hits = unique_record_ids(result_rows)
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
    return {"mode": mode, "metrics": metrics, "queries": rows}


def run_load(
    collection: Any,
    collection_size: int,
    query_rows: list[dict[str, Any]],
    limit: int,
    duration_s: float,
    rps: int,
    workers: int,
    where: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        return load_summary([], 0, 0.0)
    latencies: list[float] = []
    failures = 0

    def one() -> tuple[float, bool]:
        query = random.choice(query_rows)
        try:
            _, elapsed_ms = query_collection(collection, query["vector"], limit, collection_size, where)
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


def run_batch_load(
    collection: Any,
    collection_size: int,
    query_rows: list[dict[str, Any]],
    limit: int,
    duration_s: float,
    rps: int,
    workers: int,
    query_batch_size: int,
    where: dict[str, Any] | None,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        summary = load_summary([], 0, 0.0)
        summary["batch_size"] = query_batch_size
        summary["query_count"] = 0
        return summary
    latencies: list[float] = []
    failures = 0

    def one() -> tuple[float, bool]:
        vectors = [random.choice(query_rows)["vector"] for _ in range(query_batch_size)]
        try:
            _, elapsed_ms = query_batch_collection(collection, vectors, limit, collection_size, where)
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
    summary = load_summary(latencies, failures, elapsed)
    summary["batch_size"] = query_batch_size
    summary["query_count"] = len(latencies) * query_batch_size
    return summary


def directory_size_mib(path: Path) -> float:
    return round(
        sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024),
        2,
    )


def write_failure(out_dir: Path, exc: Exception) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "case.json").write_text(
        json.dumps(
            {
                "system": "chroma",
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
    parser.add_argument("--db-dir", type=Path, default=None)
    parser.add_argument("--collection", default="ragrep_bench")
    parser.add_argument("--space", choices=["cosine", "l2", "ip"], default="cosine")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    parser.add_argument(
        "--modes",
        default="vector",
        help="Comma/space separated modes: vector, vector_filtered, vector_batch, vector_filtered_batch",
    )
    parser.add_argument("--filter", help="Metadata equality filter for native filtered modes, as key=value")
    parser.add_argument("--query-batch-size", type=int, default=16)
    args = parser.parse_args()

    try:
        try:
            chromadb = import_module("chromadb")
        except Exception as exc:
            raise RuntimeError(
                "Chroma Python package could not be imported; run with a Python environment that has a working 'chromadb' install"
            ) from exc

        args.out_dir.mkdir(parents=True, exist_ok=True)
        db_dir = args.db_dir or (args.out_dir / "db")
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        requested_modes = parse_modes(args.modes)
        where = parse_filter(args.filter)
        if args.query_batch_size <= 0:
            raise ValueError("--query-batch-size must be positive")

        started = time.perf_counter()
        collection = create_collection(chromadb, db_dir, args.collection, args.space)
        points = upsert_vectors(collection, vectors_path, args.batch_size)
        ingest_seconds = time.perf_counter() - started

        quality_modes: list[str] = []
        load_modes: list[str] = []
        for mode in requested_modes:
            if "filtered" in mode and where is None:
                continue
            mode_where = where if "filtered" in mode else None
            if mode in {"vector", "vector_filtered"}:
                quality = evaluate_quality(
                    collection, points, query_rows, qrels, args.limit, mode, mode_where
                )
                (args.out_dir / f"quality-{mode}.json").write_text(
                    json.dumps(quality, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                quality_modes.append(mode)
            if args.load_rps > 0:
                if mode.endswith("_batch"):
                    load = run_batch_load(
                        collection,
                        points,
                        query_rows,
                        args.limit,
                        parse_duration(args.load_duration),
                        args.load_rps,
                        args.load_workers,
                        args.query_batch_size,
                        mode_where,
                    )
                else:
                    load = run_load(
                        collection,
                        points,
                        query_rows,
                        args.limit,
                        parse_duration(args.load_duration),
                        args.load_rps,
                        args.load_workers,
                        mode_where,
                    )
                (args.out_dir / f"load-{mode}.json").write_text(
                    json.dumps(load, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                load_modes.append(mode)

        meta = {
            "system": "chroma",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": getattr(chromadb, "__version__", "unknown"),
            "db_dir": str(db_dir),
            "collection": args.collection,
            "space": args.space,
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": int(manifest["dim"]),
            "provider_model": manifest.get("model"),
            "provider_dim": int(manifest["dim"]),
            "points": points,
            "queries": len(query_rows),
            "ingest_seconds": round(ingest_seconds, 3),
            "index_size_mib": directory_size_mib(db_dir),
            "native_modes": ["vector", "vector_filtered", "vector_batch", "vector_filtered_batch"],
            "requested_modes": requested_modes,
            "filter": args.filter,
            "batch_size": args.query_batch_size,
            "quality_modes": quality_modes,
            "load_modes": load_modes,
        }
        (args.out_dir / "case.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(meta, sort_keys=True))
    except Exception as exc:
        write_failure(args.out_dir, exc)
        print(f"chroma adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
