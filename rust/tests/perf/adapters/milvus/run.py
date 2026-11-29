#!/usr/bin/env python
"""Run a Milvus benchmark from a prepared ragrep bundle."""

import argparse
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
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.bundle import (
    iter_vector_rows,
    metadata_scalar,
    package_version,
    parse_duration,
    read_manifest,
    read_manifest_jsonl,
)
from lib.metrics import average_precision, dcg, load_summary, percentile

QueryCollection = Callable[[list[float], int], tuple[list[str], float]]


def request(
    method: str,
    base_url: str,
    path: str,
    body: dict[str, Any] | None = None,
    token: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        payload = json.loads(raw) if raw else {}
    code = payload.get("code", 0)
    if code not in (0, "0", None):
        raise RuntimeError(json.dumps(payload, sort_keys=True))
    return payload


def parse_modes(raw: str) -> list[str]:
    allowed = {"vector", "vector_filtered", "vector_batch", "vector_filtered_batch"}
    modes = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unsupported Milvus modes: {', '.join(unknown)}")
    out: list[str] = []
    seen: set[str] = set()
    for mode in modes:
        if mode not in seen:
            out.append(mode)
            seen.add(mode)
    return out


def parse_filter(raw: str | None) -> tuple[str, str] | None:
    if raw is None or not raw.strip():
        return None
    key, sep, value = raw.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"invalid filter {raw!r}; expected key=value")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
        raise ValueError(f"unsupported Milvus filter field {key!r}")
    return key.strip(), value.strip()


def milvus_expr(filt: tuple[str, str] | None) -> str | None:
    if filt is None:
        return None
    key, value = filt
    return f'{key} == "{value.replace(chr(34), chr(92) + chr(34))}"'


def api_base(raw: str) -> str:
    raw = raw.rstrip("/")
    if raw.endswith("/v2/vectordb"):
        return raw
    return f"{raw}/v2/vectordb"


def collection_name(raw: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]", "_", raw)
    if not name:
        raise ValueError("collection name cannot be empty")
    if name[0].isdigit():
        name = f"ragrep_{name}"
    return name[:255]


def metric_name(raw: str) -> str:
    value = raw.upper()
    if value in {"COSINE", "L2", "IP"}:
        return value
    raise ValueError(f"unsupported Milvus metric {raw!r}; expected cosine, l2, or ip")


def dir_size_mib(path: Path | None) -> float | None:
    if path is None:
        return None
    root = path if path.is_dir() else path.parent
    if not root.exists():
        return None
    total = 0
    for child in root.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return round(total / 1024 / 1024, 2)


def drop_collection(base_url: str, collection: str, token: str | None) -> None:
    try:
        request(
            "POST",
            base_url,
            "/collections/drop",
            {"collectionName": collection},
            token=token,
            timeout=60.0,
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise


def create_collection(
    base_url: str,
    collection: str,
    dim: int,
    metric: str,
    token: str | None,
) -> None:
    drop_collection(base_url, collection, token)
    request(
        "POST",
        base_url,
        "/collections/create",
        {"collectionName": collection, "dimension": dim, "metricType": metric_name(metric)},
        token=token,
        timeout=60.0,
    )


def entity(row_no: int, row: dict[str, Any]) -> dict[str, Any]:
    out = {
        "id": row_no,
        "vector": row["vector"],
        "chunk_id": str(row["id"]),
        "doc_id": str(row["doc_id"]),
        "record_id": str(row["record_id"]),
        "index_id": str(row["index_id"]),
        "title": str(row.get("title", "")),
        "text": str(row.get("text", "")),
        "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
    }
    for key, value in (row.get("metadata") or {}).items():
        scalar = metadata_scalar(value)
        if scalar is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key)):
            out[str(key)] = str(scalar)
    return out


def insert_entities(
    base_url: str,
    collection: str,
    vectors_path: Path,
    token: str | None,
    batch_size: int,
) -> int:
    count = 0
    next_id = 0
    batch: list[dict[str, Any]] = []
    for row in iter_vector_rows(vectors_path):
        batch.append(entity(next_id, row))
        next_id += 1
        if len(batch) >= batch_size:
            request(
                "POST",
                base_url,
                "/entities/insert",
                {"collectionName": collection, "data": batch},
                token=token,
                timeout=120.0,
            )
            count += len(batch)
            batch.clear()
    if batch:
        request(
            "POST",
            base_url,
            "/entities/insert",
            {"collectionName": collection, "data": batch},
            token=token,
            timeout=120.0,
        )
        count += len(batch)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return count


def load_collection(base_url: str, collection: str, token: str | None) -> None:
    request(
        "POST",
        base_url,
        "/collections/load",
        {"collectionName": collection},
        token=token,
        timeout=120.0,
    )


def hit_record_id(row: Any) -> str:
    entity_row: Any = None
    if isinstance(row, dict):
        entity_row = row.get("entity", row)
    elif hasattr(row, "get"):
        entity_row = row.get("entity")
    if isinstance(entity_row, dict):
        record_id = entity_row.get("record_id")
    else:
        fields = getattr(row, "fields", None)
        record_id = fields.get("record_id") if isinstance(fields, dict) else None
    return str(record_id or "")


def create_collection_lite(
    client: Any,
    collection: str,
    dim: int,
    metric: str,
    filter_key: str | None = None,
) -> None:
    pymilvus = import_module("pymilvus")
    DataType = pymilvus.DataType
    MilvusClient = pymilvus.MilvusClient

    if client.has_collection(collection):
        client.drop_collection(collection)
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field(field_name="record_id", datatype=DataType.VARCHAR, max_length=1024)
    schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, max_length=1024)
    schema.add_field(field_name="doc_id", datatype=DataType.VARCHAR, max_length=1024)
    schema.add_field(field_name="index_id", datatype=DataType.VARCHAR, max_length=1024)
    if filter_key:
        schema.add_field(field_name=filter_key, datatype=DataType.VARCHAR, max_length=1024)
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="FLAT",
        metric_type=metric_name(metric),
    )
    client.create_collection(
        collection_name=collection,
        schema=schema,
        index_params=index_params,
    )


def entity_lite(row_no: int, row: dict[str, Any], filter_key: str | None = None) -> dict[str, Any]:
    out = {
        "id": row_no,
        "vector": row["vector"],
        "record_id": str(row["record_id"]),
        "chunk_id": str(row["id"]),
        "doc_id": str(row["doc_id"]),
        "index_id": str(row["index_id"]),
    }
    if filter_key:
        scalar = metadata_scalar((row.get("metadata") or {}).get(filter_key))
        out[filter_key] = str(scalar) if scalar is not None else ""
    return out


def insert_entities_lite(
    client: Any,
    collection: str,
    vectors_path: Path,
    batch_size: int,
    filter_key: str | None = None,
) -> int:
    count = 0
    next_id = 0
    batch: list[dict[str, Any]] = []
    for row in iter_vector_rows(vectors_path):
        batch.append(entity_lite(next_id, row, filter_key))
        next_id += 1
        if len(batch) >= batch_size:
            client.insert(collection_name=collection, data=batch)
            count += len(batch)
            batch.clear()
    if batch:
        client.insert(collection_name=collection, data=batch)
        count += len(batch)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    client.flush(collection_name=collection)
    client.load_collection(collection_name=collection)
    return count


def query_collection(
    base_url: str,
    collection: str,
    vector: list[float],
    limit: int,
    token: str | None,
    expr: str | None = None,
) -> tuple[list[str], float]:
    started = time.perf_counter()
    body: dict[str, Any] = {
        "collectionName": collection,
        "data": [vector],
        "limit": limit,
        "outputFields": ["record_id"],
    }
    if expr:
        body["filter"] = expr
    payload = request(
        "POST",
        base_url,
        "/entities/search",
        body,
        token=token,
        timeout=60.0,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    rows = payload.get("data", [])
    if rows and isinstance(rows[0], list):
        rows = rows[0]
    hits: list[str] = []
    seen: set[str] = set()
    for row in rows:
        record_id = hit_record_id(row)
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def query_collection_lite(
    client: Any,
    collection: str,
    vector: list[float],
    limit: int,
    expr: str | None = None,
) -> tuple[list[str], float]:
    started = time.perf_counter()
    kwargs = {
        "collection_name": collection,
        "data": [vector],
        "anns_field": "vector",
        "limit": limit,
        "output_fields": ["record_id"],
    }
    if expr:
        kwargs["filter"] = expr
    results = client.search(
        **kwargs,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    rows = results[0] if results else []
    hits: list[str] = []
    seen: set[str] = set()
    for row in rows:
        record_id = hit_record_id(row)
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def evaluate_quality(
    query_collection_fn: QueryCollection,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    mode: str = "vector",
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
            hits, elapsed_ms = query_collection_fn(query["vector"], limit)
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
    return {"mode": mode, "metrics": metrics, "queries": rows}


def run_load(
    query_collection_fn: QueryCollection,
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
            _, elapsed_ms = query_collection_fn(query["vector"], limit)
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
                "system": "milvus",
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
    parser.add_argument("--url", default=os.environ.get("MILVUS_URL", "http://127.0.0.1:19530"))
    parser.add_argument("--lite-path", type=Path, default=None)
    parser.add_argument("--token", default=os.environ.get("MILVUS_TOKEN", ""))
    parser.add_argument("--collection", default="")
    parser.add_argument("--metric", default="COSINE")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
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

    client = None
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        base_url = api_base(args.url)
        collection = collection_name(args.collection or f"ragrep_bench_{int(time.time())}")
        token = args.token or None
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        dim = int(manifest["dim"])
        metric = metric_name(args.metric)
        requested_modes = parse_modes(args.modes)
        filt = parse_filter(args.filter)
        expr = milvus_expr(filt)

        execution = "rest-v2"
        started = time.perf_counter()
        if args.lite_path is not None:
            MilvusClient = import_module("pymilvus").MilvusClient

            args.lite_path.parent.mkdir(parents=True, exist_ok=True)
            client = MilvusClient(str(args.lite_path))
            execution = "lite"
            create_collection_lite(client, collection, dim, metric, filt[0] if filt else None)
            points = insert_entities_lite(
                client, collection, vectors_path, args.batch_size, filt[0] if filt else None
            )
            query_collection_fn: QueryCollection = lambda vector, limit: query_collection_lite(
                client, collection, vector, limit, None
            )
            filtered_query_collection_fn: QueryCollection | None = (
                lambda vector, limit: query_collection_lite(client, collection, vector, limit, expr)
                if expr is not None
                else None
            )
        else:
            create_collection(base_url, collection, dim, metric, token)
            points = insert_entities(base_url, collection, vectors_path, token, args.batch_size)
            load_collection(base_url, collection, token)
            query_collection_fn = lambda vector, limit: query_collection(
                base_url, collection, vector, limit, token, None
            )
            filtered_query_collection_fn = (
                lambda vector, limit: query_collection(base_url, collection, vector, limit, token, expr)
                if expr is not None
                else None
            )
        ingest_seconds = time.perf_counter() - started

        quality_modes: list[str] = []
        load_modes: list[str] = []
        queries_by_mode: dict[str, QueryCollection] = {"vector": query_collection_fn}
        if filtered_query_collection_fn is not None:
            queries_by_mode["vector_filtered"] = filtered_query_collection_fn
        native_modes = {"vector", "vector_filtered"}
        for mode in requested_modes:
            if mode not in native_modes or mode not in queries_by_mode:
                continue
            quality = evaluate_quality(queries_by_mode[mode], query_rows, qrels, args.limit, mode)
            (args.out_dir / f"quality-{mode}.json").write_text(
                json.dumps(quality, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            quality_modes.append(mode)
            if args.load_rps > 0:
                load = run_load(
                    queries_by_mode[mode],
                    query_rows,
                    args.limit,
                    parse_duration(args.load_duration),
                    args.load_rps,
                    args.load_workers,
                )
                (args.out_dir / f"load-{mode}.json").write_text(
                    json.dumps(load, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                load_modes.append(mode)

        meta = {
            "system": "milvus",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": "rest-v2" if execution == "rest-v2" else package_version("pymilvus"),
            "execution": execution,
            "milvus_lite_version": package_version("milvus-lite") if execution == "lite" else None,
            "lite_path": str(args.lite_path) if args.lite_path is not None else None,
            "lite_store_size_mib": dir_size_mib(args.lite_path),
            "collection": collection,
            "metric": metric,
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": dim,
            "provider_model": manifest.get("model"),
            "provider_dim": dim,
            "points": points,
            "queries": len(query_rows),
            "ingest_seconds": round(ingest_seconds, 3),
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
        print(f"milvus adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
