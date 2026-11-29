#!/usr/bin/env python
"""Run a pgvector benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import importlib.metadata
import json
import math
import os
import random
import re
import sys
import threading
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


def safe_identifier(raw: str) -> str:
    identifier = re.sub(r"[^a-zA-Z0-9_]", "_", raw)
    if not identifier:
        raise ValueError("identifier cannot be empty")
    if identifier[0].isdigit():
        identifier = f"t_{identifier}"
    return identifier[:63]


def vector_value(np: Any, row: dict[str, Any]) -> Any:
    return np.array(row["vector"], dtype=np.float32)


def vector_records(np: Any, vectors_path: Path):
    for row in iter_vector_rows(vectors_path):
        yield (
            str(row["id"]),
            str(row["record_id"]),
            str(row["doc_id"]),
            str(row["index_id"]),
            str(row.get("title", "")),
            str(row.get("text", "")),
            json.dumps(row.get("metadata", {}), sort_keys=True),
            vector_value(np, row),
        )


def distance_operator(metric: str) -> str:
    if metric == "cosine":
        return "<=>"
    if metric == "l2":
        return "<->"
    if metric == "inner_product":
        return "<#>"
    raise ValueError(f"unsupported metric {metric!r}; expected cosine, l2, or inner_product")


def hnsw_ops(metric: str) -> str:
    if metric == "cosine":
        return "vector_cosine_ops"
    if metric == "l2":
        return "vector_l2_ops"
    if metric == "inner_product":
        return "vector_ip_ops"
    raise ValueError(f"unsupported metric {metric!r}; expected cosine, l2, or inner_product")


def connect(psycopg: Any, register_vector: Any, dsn: str) -> Any:
    conn = psycopg.connect(dsn, autocommit=True)
    register_vector(conn)
    return conn


def prepare_table(
    conn: Any,
    sql: Any,
    table: str,
    dim: int,
    create_extension: bool,
) -> None:
    if create_extension:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    table_id = sql.Identifier(table)
    conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table_id))
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE {} (
                id text PRIMARY KEY,
                record_id text NOT NULL,
                doc_id text NOT NULL,
                index_id text NOT NULL,
                title text NOT NULL,
                content text NOT NULL,
                metadata_json text NOT NULL,
                embedding vector({})
            )
            """
        ).format(table_id, sql.Literal(dim))
    )


def load_vectors(
    conn: Any,
    sql: Any,
    np: Any,
    table: str,
    vectors_path: Path,
    batch_size: int,
) -> int:
    table_id = sql.Identifier(table)
    insert = sql.SQL(
        """
        INSERT INTO {} (
            id, record_id, doc_id, index_id, title, content, metadata_json, embedding
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """
    ).format(table_id)
    count = 0
    batch = []
    with conn.cursor() as cur:
        for record in vector_records(np, vectors_path):
            batch.append(record)
            if len(batch) >= batch_size:
                cur.executemany(insert, batch)
                count += len(batch)
                batch.clear()
        if batch:
            cur.executemany(insert, batch)
            count += len(batch)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return count


def create_index(conn: Any, sql: Any, table: str, metric: str, index_kind: str) -> str:
    if index_kind == "none":
        return "none"
    if index_kind != "hnsw":
        raise ValueError(f"unsupported index kind {index_kind!r}; expected none or hnsw")
    index_name = safe_identifier(f"{table}_embedding_hnsw")
    conn.execute(
        sql.SQL("CREATE INDEX {} ON {} USING hnsw (embedding {})").format(
            sql.Identifier(index_name),
            sql.Identifier(table),
            sql.SQL(hnsw_ops(metric)),
        )
    )
    return index_name


def query_table(
    conn: Any,
    sql: Any,
    np: Any,
    table: str,
    vector: list[float],
    limit: int,
    metric: str,
) -> tuple[list[str], float]:
    operator = sql.SQL(distance_operator(metric))
    vector_arg = np.array(vector, dtype=np.float32)
    started = time.perf_counter()
    rows = conn.execute(
        sql.SQL(
            """
            SELECT record_id
            FROM {}
            ORDER BY embedding {} %s
            LIMIT %s
            """
        ).format(sql.Identifier(table), operator),
        (vector_arg, limit),
    ).fetchall()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    hits: list[str] = []
    seen: set[str] = set()
    for row in rows:
        record_id = str(row[0])
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def evaluate_quality(
    conn: Any,
    sql: Any,
    np: Any,
    table: str,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    metric: str,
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
            hits, elapsed_ms = query_table(conn, sql, np, table, query["vector"], limit, metric)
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
    dsn: str,
    table: str,
    query_rows: list[dict[str, Any]],
    limit: int,
    metric: str,
    duration_s: float,
    rps: int,
    workers: int,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        return load_summary([], 0, 0.0)

    np = import_module("numpy")
    psycopg = import_module("psycopg")
    register_vector = import_module("pgvector.psycopg").register_vector
    sql = import_module("psycopg.sql")

    local = threading.local()
    latencies: list[float] = []
    failures = 0

    def worker_conn() -> Any:
        conn = getattr(local, "conn", None)
        if conn is None or conn.closed:
            conn = connect(psycopg, register_vector, dsn)
            local.conn = conn
        return conn

    def one() -> tuple[float, bool]:
        query = random.choice(query_rows)
        try:
            _, elapsed_ms = query_table(
                worker_conn(), sql, np, table, query["vector"], limit, metric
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
                "system": "pgvector",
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
    parser.add_argument("--dsn", default=os.environ.get("PGVECTOR_DSN", ""))
    parser.add_argument("--table", default="")
    parser.add_argument("--metric", default="cosine")
    parser.add_argument("--index-kind", choices=["none", "hnsw"], default="hnsw")
    parser.add_argument("--skip-create-extension", action="store_true")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=16)
    args = parser.parse_args()

    try:
        if not args.dsn:
            raise RuntimeError("PGVECTOR_DSN is required to run the pgvector adapter")

        try:
            np = import_module("numpy")
            psycopg = import_module("psycopg")
            register_vector = import_module("pgvector.psycopg").register_vector
            sql = import_module("psycopg.sql")
        except Exception as exc:
            raise RuntimeError(
                "pgvector adapter imports failed; install 'psycopg[binary]' and 'pgvector' in the selected Python environment"
            ) from exc

        args.out_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        table = safe_identifier(args.table or f"ragrep_bench_{int(time.time())}")

        started = time.perf_counter()
        with connect(psycopg, register_vector, args.dsn) as conn:
            prepare_table(
                conn,
                sql,
                table,
                int(manifest["dim"]),
                create_extension=not args.skip_create_extension,
            )
            points = load_vectors(conn, sql, np, table, vectors_path, args.batch_size)
            index_name = create_index(conn, sql, table, args.metric, args.index_kind)
            quality = evaluate_quality(
                conn, sql, np, table, query_rows, qrels, args.limit, args.metric
            )
        ingest_seconds = time.perf_counter() - started

        (args.out_dir / "quality-vector.json").write_text(
            json.dumps(quality, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        load = run_load(
            args.dsn,
            table,
            query_rows,
            args.limit,
            args.metric,
            parse_duration(args.load_duration),
            args.load_rps,
            args.load_workers,
        )
        (args.out_dir / "load-vector.json").write_text(
            json.dumps(load, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        meta = {
            "system": "pgvector",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": importlib.metadata.version("pgvector"),
            "psycopg_version": psycopg.__version__,
            "table": table,
            "metric": args.metric,
            "index_kind": args.index_kind,
            "index": index_name,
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
        print(f"pgvector adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
