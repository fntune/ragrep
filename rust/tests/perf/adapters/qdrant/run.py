#!/usr/bin/env python
"""Run a Qdrant vector-only benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import importlib.metadata
import json
import math
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.bundle import (
    iter_vector_rows,
    parse_duration,
    parse_filter,
    read_manifest_jsonl,
)
from lib.disk import dir_size_mib
from lib.metrics import average_precision, dcg, load_summary, percentile

QueryPoints = Callable[[list[float], int], tuple[list[dict[str, Any]], float]]


def request(
    method: str,
    base_url: str,
    path: str,
    body: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["api-key"] = api_key
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        if not raw:
            return {}
        return json.loads(raw)


def read_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") != "manifest":
                break
            return row
    raise ValueError(f"{path} does not start with a manifest row")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ragrep-bench:{chunk_id}"))


def parse_modes(raw: str) -> list[str]:
    allowed = {"vector", "vector_filtered", "vector_batch", "vector_filtered_batch"}
    modes = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unsupported Qdrant modes: {', '.join(unknown)}")
    out: list[str] = []
    seen: set[str] = set()
    for mode in modes:
        if mode not in seen:
            out.append(mode)
            seen.add(mode)
    return out


def qdrant_filter_body(filt: tuple[str, str] | None) -> dict[str, Any] | None:
    if filt is None:
        return None
    key, value = filt
    return {"must": [{"key": f"metadata.{key}", "match": {"value": value}}]}


def qdrant_filter_local(filt: tuple[str, str] | None) -> Any | None:
    if filt is None:
        return None
    models = import_module("qdrant_client.models")
    FieldCondition = models.FieldCondition
    Filter = models.Filter
    MatchValue = models.MatchValue

    key, value = filt
    return Filter(must=[FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value))])


def create_collection(
    base_url: str,
    collection: str,
    dim: int,
    distance: str,
    api_key: str | None,
) -> None:
    try:
        request("DELETE", base_url, f"/collections/{urllib.parse.quote(collection)}", api_key=api_key)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    request(
        "PUT",
        base_url,
        f"/collections/{urllib.parse.quote(collection)}",
        {"vectors": {"size": dim, "distance": distance}},
        api_key=api_key,
        timeout=60.0,
    )


def point_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": row["id"],
        "doc_id": row["doc_id"],
        "record_id": row["record_id"],
        "index_id": row["index_id"],
        "title": row.get("title", ""),
        "text": row.get("text", ""),
        "metadata": row.get("metadata", {}),
    }


def upsert_points(
    base_url: str,
    collection: str,
    vectors_path: Path,
    api_key: str | None,
    batch_size: int,
) -> int:
    count = 0
    batch: list[dict[str, Any]] = []
    path = f"/collections/{urllib.parse.quote(collection)}/points?wait=true"
    for row in iter_vector_rows(vectors_path):
        payload = point_payload(row)
        batch.append({"id": point_id(row["id"]), "vector": row["vector"], "payload": payload})
        if len(batch) >= batch_size:
            request("PUT", base_url, path, {"points": batch}, api_key=api_key, timeout=120.0)
            count += len(batch)
            batch.clear()
    if batch:
        request("PUT", base_url, path, {"points": batch}, api_key=api_key, timeout=120.0)
        count += len(batch)
    return count


def qdrant_client_version() -> str:
    try:
        return importlib.metadata.version("qdrant-client")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def qdrant_distance(raw: str) -> Any:
    Distance = import_module("qdrant_client.models").Distance

    normalized = raw.strip().lower()
    for distance in Distance:
        if normalized == str(distance.value).lower():
            return distance
    raise ValueError(f"unsupported Qdrant distance for local mode: {raw!r}")


def create_collection_local(client: Any, collection: str, dim: int, distance: str) -> None:
    VectorParams = import_module("qdrant_client.models").VectorParams

    if client.collection_exists(collection_name=collection):
        client.delete_collection(collection_name=collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dim, distance=qdrant_distance(distance)),
    )


def upsert_points_local(client: Any, collection: str, vectors_path: Path, batch_size: int) -> int:
    PointStruct = import_module("qdrant_client.models").PointStruct

    count = 0
    batch: list[Any] = []
    for row in iter_vector_rows(vectors_path):
        batch.append(
            PointStruct(
                id=point_id(row["id"]),
                vector=row["vector"],
                payload=point_payload(row),
            )
        )
        if len(batch) >= batch_size:
            client.upsert(collection_name=collection, points=batch)
            count += len(batch)
            batch.clear()
    if batch:
        client.upsert(collection_name=collection, points=batch)
        count += len(batch)
    return count


def parse_points(payload: dict[str, Any]) -> list[dict[str, Any]]:
    result = payload.get("result", {})
    if isinstance(result, list):
        return result
    points = result.get("points", [])
    if isinstance(points, list):
        return points
    return []


def query_points(
    base_url: str,
    collection: str,
    vector: list[float],
    limit: int,
    exact: bool,
    api_key: str | None,
    filt: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    body = {
        "query": vector,
        "limit": limit,
        "with_payload": True,
        "with_vectors": False,
        "params": {"exact": exact},
    }
    if filt is not None:
        body["filter"] = filt
    started = time.perf_counter()
    payload = request(
        "POST",
        base_url,
        f"/collections/{urllib.parse.quote(collection)}/points/query",
        body,
        api_key=api_key,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return parse_points(payload), elapsed_ms


def query_points_local(
    client: Any,
    collection: str,
    vector: list[float],
    limit: int,
    exact: bool,
    filt: Any | None = None,
) -> tuple[list[dict[str, Any]], float]:
    SearchParams = import_module("qdrant_client.models").SearchParams

    started = time.perf_counter()
    payload = client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        with_payload=True,
        with_vectors=False,
        search_params=SearchParams(exact=exact),
        query_filter=filt,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    points = [
        {
            "id": str(point.id),
            "score": point.score,
            "payload": point.payload or {},
        }
        for point in payload.points
    ]
    return points, elapsed_ms


def unique_record_ids(points: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for point in points:
        payload = point.get("payload") or {}
        record_id = str(payload.get("record_id", ""))
        if record_id and record_id not in seen:
            out.append(record_id)
            seen.add(record_id)
    return out


def evaluate_quality(
    query_points_fn: QueryPoints,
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
            points, elapsed_ms = query_points_fn(query["vector"], limit)
            status = 200
        except Exception as exc:
            points = []
            elapsed_ms = 0.0
            status = 500
            errors += 1
            rows.append({"query_id": qid, "status": status, "error": str(exc)})
            continue
        latencies.append(elapsed_ms)
        hits = unique_record_ids(points)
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
    query_points_fn: QueryPoints,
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
            _, elapsed_ms = query_points_fn(query["vector"], limit)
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


def collection_name(raw: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    return safe[:200] or "ragrep_bench"


def write_failure(out_dir: Path, exc: Exception) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "case.json").write_text(
        json.dumps(
            {
                "system": "qdrant",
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
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--local-path", type=Path, default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--distance", default="Dot")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    parser.add_argument("--exact", action="store_true")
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
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        dim = int(manifest["dim"])
        collection = args.collection or collection_name(f"ragrep_bench_{args.bundle.parent.name}_{dim}")
        requested_modes = parse_modes(args.modes)
        filt = parse_filter(args.filter)

        execution = "http"
        if args.local_path is not None:
            QdrantClient = import_module("qdrant_client").QdrantClient

            args.local_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(args.local_path))
            root = {"qdrant_client_version": qdrant_client_version()}
            execution = "local-client"
            started = time.perf_counter()
            create_collection_local(client, collection, dim, args.distance)
            points = upsert_points_local(client, collection, vectors_path, args.batch_size)
            ingest_seconds = time.perf_counter() - started
            local_filter = qdrant_filter_local(filt)
            query_points_fn: QueryPoints = lambda vector, limit: query_points_local(
                client, collection, vector, limit, args.exact, None
            )
            filtered_query_points_fn: QueryPoints | None = (
                lambda vector, limit: query_points_local(
                    client, collection, vector, limit, args.exact, local_filter
                )
                if local_filter is not None
                else None
            )
        else:
            root = request("GET", args.qdrant_url, "/", api_key=args.api_key)
            started = time.perf_counter()
            create_collection(args.qdrant_url, collection, dim, args.distance, args.api_key)
            points = upsert_points(
                args.qdrant_url, collection, vectors_path, args.api_key, args.batch_size
            )
            ingest_seconds = time.perf_counter() - started
            http_filter = qdrant_filter_body(filt)
            query_points_fn = lambda vector, limit: query_points(
                args.qdrant_url, collection, vector, limit, args.exact, args.api_key, None
            )
            filtered_query_points_fn = (
                lambda vector, limit: query_points(
                    args.qdrant_url, collection, vector, limit, args.exact, args.api_key, http_filter
                )
                if http_filter is not None
                else None
            )

        quality_modes: list[str] = []
        load_modes: list[str] = []
        queries_by_mode: dict[str, QueryPoints] = {"vector": query_points_fn}
        if filtered_query_points_fn is not None:
            queries_by_mode["vector_filtered"] = filtered_query_points_fn
        native_modes = {"vector", "vector_filtered"}
        for mode in requested_modes:
            if mode not in native_modes or mode not in queries_by_mode:
                continue
            quality = evaluate_quality(queries_by_mode[mode], query_rows, qrels, args.limit)
            quality["mode"] = mode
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
            "system": "qdrant",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "execution": execution,
            "url": args.qdrant_url,
            "local_path": str(args.local_path) if args.local_path is not None else None,
            "local_store_size_mib": dir_size_mib(args.local_path),
            "collection": collection,
            "distance": args.distance,
            "exact": args.exact,
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": dim,
            "provider_model": manifest.get("model"),
            "provider_dim": dim,
            "points": points,
            "queries": len(query_rows),
            "ingest_seconds": round(ingest_seconds, 3),
            "qdrant": root,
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
        print(f"qdrant adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
