#!/usr/bin/env python
"""Run a LanceDB vector benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import json
import math
import random
import re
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
    parse_filter,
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
        raise ValueError(f"unsupported LanceDB modes: {', '.join(unknown)}")
    out: list[str] = []
    seen: set[str] = set()
    for mode in modes:
        if mode not in seen:
            out.append(mode)
            seen.add(mode)
    return out


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_filter(filt: tuple[str, str] | None) -> str | None:
    if filt is None:
        return None
    key, value = filt
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        raise ValueError(f"unsupported LanceDB filter field {key!r}")
    return f"{key} = {sql_literal(value)}"


def vector_record(row: dict[str, Any], metadata_fields: set[str]) -> dict[str, Any]:
    metadata = row.get("metadata") or {}
    out = {
        "id": row["id"],
        "doc_id": row["doc_id"],
        "record_id": row["record_id"],
        "index_id": row["index_id"],
        "title": row.get("title", ""),
        "text": row.get("text", ""),
        "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
        "vector": row["vector"],
    }
    for key in metadata_fields:
        value = metadata.get(key)
        scalar = metadata_scalar(value)
        out[key] = str(scalar) if scalar is not None else ""
    return out


def upsert_vectors(
    lancedb: Any,
    db_dir: Path,
    table_name: str,
    vectors_path: Path,
    batch_size: int,
    metadata_fields: set[str],
) -> tuple[Any, int]:
    if db_dir.exists():
        shutil.rmtree(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(db_dir))
    table = None
    count = 0
    batch: list[dict[str, Any]] = []
    for row in iter_vector_rows(vectors_path):
        batch.append(vector_record(row, metadata_fields))
        if len(batch) >= batch_size:
            table = write_batch(db, table_name, table, batch)
            count += len(batch)
            batch.clear()
    if batch:
        table = write_batch(db, table_name, table, batch)
        count += len(batch)
    if table is None:
        raise ValueError(f"{vectors_path} has no vector rows")
    return table, count


def write_batch(db: Any, table_name: str, table: Any, batch: list[dict[str, Any]]) -> Any:
    if table is None:
        return db.create_table(table_name, data=batch, mode="overwrite")
    table.add(batch)
    return table


def create_vector_index(table: Any, metric: str) -> str:
    table.create_index(metric, vector_column_name="vector", replace=True)
    return f"legacy:{metric}:vector"


def query_table(
    table: Any,
    vector: list[float],
    limit: int,
    metric: str,
    bypass_index: bool,
    where: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    query = table.search(vector, vector_column_name="vector").distance_type(metric).limit(limit)
    if where:
        query = query.where(where)
    if bypass_index:
        query = query.bypass_vector_index()
    try:
        query = query.select(["id", "record_id", "doc_id", "index_id", "title", "_distance"])
    except AttributeError:
        pass
    rows = query.to_list()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return rows, elapsed_ms


def evaluate_quality(
    table: Any,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    metric: str,
    bypass_index: bool,
    mode: str = "vector",
    where: str | None = None,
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
            result_rows, elapsed_ms = query_table(
                table, query["vector"], limit, metric, bypass_index, where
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
    table: Any,
    query_rows: list[dict[str, Any]],
    limit: int,
    metric: str,
    bypass_index: bool,
    duration_s: float,
    rps: int,
    workers: int,
    where: str | None = None,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        return load_summary([], 0, 0.0)
    latencies: list[float] = []
    failures = 0

    def one() -> tuple[float, bool]:
        query = random.choice(query_rows)
        try:
            _, elapsed_ms = query_table(table, query["vector"], limit, metric, bypass_index, where)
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
                "system": "lancedb",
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
    parser.add_argument("--table", default="ragrep_bench")
    parser.add_argument("--metric", choices=["cosine", "dot", "l2"], default="cosine")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--create-index", action="store_true")
    parser.add_argument("--bypass-index", action="store_true")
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
            lancedb = import_module("lancedb")
        except Exception as exc:
            raise RuntimeError(
                "LanceDB Python package could not be imported; run with a Python environment that has a working 'lancedb' install"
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
        filt = parse_filter(args.filter)
        where = sql_filter(filt)
        metadata_fields = {filt[0]} if filt is not None else set()

        started = time.perf_counter()
        table, points = upsert_vectors(
            lancedb, db_dir, args.table, vectors_path, args.batch_size, metadata_fields
        )
        index = None
        if args.create_index:
            index = create_vector_index(table, args.metric)
        ingest_seconds = time.perf_counter() - started

        quality_modes: list[str] = []
        load_modes: list[str] = []
        native_modes = {"vector", "vector_filtered"}
        for mode in requested_modes:
            if mode not in native_modes:
                continue
            if mode == "vector_filtered" and where is None:
                continue
            mode_where = where if mode == "vector_filtered" else None
            quality = evaluate_quality(
                table, query_rows, qrels, args.limit, args.metric, args.bypass_index, mode, mode_where
            )
            (args.out_dir / f"quality-{mode}.json").write_text(
                json.dumps(quality, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            quality_modes.append(mode)
            if args.load_rps > 0:
                load = run_load(
                    table,
                    query_rows,
                    args.limit,
                    args.metric,
                    args.bypass_index,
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
            "system": "lancedb",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": getattr(lancedb, "__version__", "unknown"),
            "db_dir": str(db_dir),
            "table": args.table,
            "metric": args.metric,
            "index": index,
            "bypass_index": args.bypass_index,
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": int(manifest["dim"]),
            "provider_model": manifest.get("model"),
            "provider_dim": int(manifest["dim"]),
            "points": points,
            "queries": len(query_rows),
            "ingest_seconds": round(ingest_seconds, 3),
            "index_size_mib": round(sum(p.stat().st_size for p in db_dir.rglob("*") if p.is_file()) / (1024 * 1024), 2),
            "native_modes": sorted(native_modes),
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
        print(f"lancedb adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
