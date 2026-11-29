#!/usr/bin/env python
"""Run a Weaviate benchmark from a prepared ragrep bundle."""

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
import uuid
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
from lib.disk import dir_size_mib
from lib.metrics import average_precision, dcg, load_summary, percentile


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
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        if not raw:
            return {}
        return json.loads(raw)


def parse_modes(raw: str) -> list[str]:
    allowed = {"vector", "vector_filtered", "vector_batch", "vector_filtered_batch"}
    modes = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unsupported Weaviate modes: {', '.join(unknown)}")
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
        raise ValueError(f"unsupported Weaviate filter field {key!r}")
    return key.strip(), value.strip()


def api_base(raw: str) -> str:
    raw = raw.rstrip("/")
    if raw.endswith("/v1"):
        return raw
    return f"{raw}/v1"


def class_name(raw: str) -> str:
    parts = re.split(r"[^a-zA-Z0-9]+", raw)
    name = "".join(part[:1].upper() + part[1:] for part in parts if part)
    if not name:
        raise ValueError("class name cannot be empty")
    if not name[0].isalpha():
        name = f"Ragrep{name}"
    return name[:63]


def object_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ragrep-bench:{chunk_id}"))


def create_collection(
    base_url: str,
    collection: str,
    distance: str,
    api_key: str | None,
    filter_key: str | None = None,
) -> None:
    try:
        request(
            "DELETE",
            base_url,
            f"/schema/{urllib.parse.quote(collection)}",
            api_key=api_key,
            timeout=60.0,
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    request(
        "POST",
        base_url,
        "/schema",
        {
            "class": collection,
            "vectorizer": "none",
            "vectorIndexType": "hnsw",
            "vectorIndexConfig": {"distance": distance},
            "properties": [
                {"name": "chunk_id", "dataType": ["text"]},
                {"name": "doc_id", "dataType": ["text"]},
                {"name": "record_id", "dataType": ["text"]},
                {"name": "index_id", "dataType": ["text"]},
                {"name": "title", "dataType": ["text"]},
                {"name": "text", "dataType": ["text"]},
                {"name": "metadata_json", "dataType": ["text"]},
                *([{"name": filter_key, "dataType": ["text"]}] if filter_key else []),
            ],
        },
        api_key=api_key,
        timeout=60.0,
    )


def object_record(row: dict[str, Any], collection: str) -> dict[str, Any]:
    properties = {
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
            properties[str(key)] = str(scalar)
    return {
        "class": collection,
        "id": object_id(str(row["id"])),
        "properties": properties,
        "vector": row["vector"],
    }


def import_objects(
    base_url: str,
    collection: str,
    vectors_path: Path,
    api_key: str | None,
    batch_size: int,
) -> int:
    count = 0
    batch: list[dict[str, Any]] = []
    for row in iter_vector_rows(vectors_path):
        batch.append(object_record(row, collection))
        if len(batch) >= batch_size:
            count += send_batch(base_url, api_key, batch)
            batch.clear()
    if batch:
        count += send_batch(base_url, api_key, batch)
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return count


def send_batch(base_url: str, api_key: str | None, objects: list[dict[str, Any]]) -> int:
    payload = request(
        "POST",
        base_url,
        "/batch/objects",
        {"objects": objects},
        api_key=api_key,
        timeout=120.0,
    )
    rows = payload if isinstance(payload, list) else payload.get("objects", [])
    failures = [
        row
        for row in rows
        if isinstance(row, dict)
        and row.get("result", {}).get("errors")
        and row.get("result", {}).get("status") != "SUCCESS"
    ]
    if failures:
        raise RuntimeError(f"Weaviate batch import reported {len(failures)} object errors")
    return len(objects)


def query_objects(
    base_url: str,
    collection: str,
    vector: list[float],
    limit: int,
    api_key: str | None,
    filt: tuple[str, str] | None = None,
) -> tuple[list[str], float]:
    where = ""
    if filt is not None:
        key, value = filt
        where = f'where: {{ path: ["{key}"], operator: Equal, valueText: {json.dumps(value)} }}'
    query = """
    {{
      Get {{
        {collection}(
          nearVector: {{ vector: {vector} }}
          {where}
          limit: {limit}
        ) {{
          record_id
          _additional {{ id distance }}
        }}
      }}
    }}
    """.format(collection=collection, vector=json.dumps(vector), where=where, limit=limit)
    started = time.perf_counter()
    payload = request("POST", base_url, "/graphql", {"query": query}, api_key=api_key)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if payload.get("errors"):
        raise RuntimeError(json.dumps(payload["errors"], sort_keys=True))
    rows = payload.get("data", {}).get("Get", {}).get(collection, [])
    hits: list[str] = []
    seen: set[str] = set()
    for row in rows:
        record_id = str(row.get("record_id", ""))
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def start_embedded(args: argparse.Namespace) -> Any:
    weaviate = import_module("weaviate")

    environment = {
        "DEFAULT_VECTORIZER_MODULE": "none",
        "ENABLE_MODULES": "",
        "LOG_LEVEL": os.environ.get("WEAVIATE_EMBEDDED_LOG_LEVEL", "error"),
        "DISABLE_TELEMETRY": "true",
    }
    args.embedded_path.mkdir(parents=True, exist_ok=True)
    binary_path = str(args.embedded_binary_path) if args.embedded_binary_path else None
    if args.embedded_binary_path:
        args.embedded_binary_path.mkdir(parents=True, exist_ok=True)
    return weaviate.connect_to_embedded(
        hostname=args.embedded_host,
        port=args.embedded_port,
        grpc_port=args.embedded_grpc_port,
        persistence_data_path=str(args.embedded_path),
        binary_path=binary_path,
        version=args.embedded_version,
        environment_variables=environment,
    )


def evaluate_quality(
    base_url: str,
    collection: str,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    api_key: str | None,
    mode: str = "vector",
    filt: tuple[str, str] | None = None,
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
            hits, elapsed_ms = query_objects(
                base_url, collection, query["vector"], limit, api_key, filt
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
    return {"mode": mode, "metrics": metrics, "queries": rows}


def run_load(
    base_url: str,
    collection: str,
    query_rows: list[dict[str, Any]],
    limit: int,
    api_key: str | None,
    duration_s: float,
    rps: int,
    workers: int,
    filt: tuple[str, str] | None = None,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        return load_summary([], 0, 0.0)
    latencies: list[float] = []
    failures = 0

    def one() -> tuple[float, bool]:
        query = random.choice(query_rows)
        try:
            _, elapsed_ms = query_objects(
                base_url, collection, query["vector"], limit, api_key, filt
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
                "system": "weaviate",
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
    parser.add_argument("--url", default=os.environ.get("WEAVIATE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--embedded-path", type=Path, default=None)
    parser.add_argument("--embedded-binary-path", type=Path, default=None)
    parser.add_argument("--embedded-version", default=os.environ.get("WEAVIATE_EMBEDDED_VERSION", "1.30.5"))
    parser.add_argument("--embedded-host", default=os.environ.get("WEAVIATE_EMBEDDED_HOST", "127.0.0.1"))
    parser.add_argument("--embedded-port", type=int, default=int(os.environ.get("WEAVIATE_EMBEDDED_PORT", "18079")))
    parser.add_argument("--embedded-grpc-port", type=int, default=int(os.environ.get("WEAVIATE_EMBEDDED_GRPC_PORT", "18080")))
    parser.add_argument("--api-key", default=os.environ.get("WEAVIATE_API_KEY", ""))
    parser.add_argument("--collection", default="")
    parser.add_argument("--distance", default="cosine")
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
        execution = "http"
        if args.embedded_path is not None:
            client = start_embedded(args)
            base_url = api_base(f"http://{args.embedded_host}:{args.embedded_port}")
            execution = "embedded"
        else:
            base_url = api_base(args.url)
        collection = class_name(args.collection or f"RagrepBench{int(time.time())}")
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        api_key = args.api_key or None
        requested_modes = parse_modes(args.modes)
        filt = parse_filter(args.filter)

        meta_response = request("GET", base_url, "/meta", api_key=api_key)
        started = time.perf_counter()
        create_collection(base_url, collection, args.distance, api_key, filt[0] if filt else None)
        points = import_objects(base_url, collection, vectors_path, api_key, args.batch_size)
        ingest_seconds = time.perf_counter() - started

        quality_modes: list[str] = []
        load_modes: list[str] = []
        native_modes = {"vector", "vector_filtered"}
        for mode in requested_modes:
            if mode not in native_modes:
                continue
            if mode == "vector_filtered" and filt is None:
                continue
            mode_filter = filt if mode == "vector_filtered" else None
            quality = evaluate_quality(
                base_url, collection, query_rows, qrels, args.limit, api_key, mode, mode_filter
            )
            (args.out_dir / f"quality-{mode}.json").write_text(
                json.dumps(quality, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            quality_modes.append(mode)
            if args.load_rps > 0:
                load = run_load(
                    base_url,
                    collection,
                    query_rows,
                    args.limit,
                    api_key,
                    parse_duration(args.load_duration),
                    args.load_rps,
                    args.load_workers,
                    mode_filter,
                )
                (args.out_dir / f"load-{mode}.json").write_text(
                    json.dumps(load, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                load_modes.append(mode)

        meta = {
            "system": "weaviate",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": meta_response.get("version", "unknown"),
            "execution": execution,
            "weaviate_client_version": package_version("weaviate-client")
            if execution == "embedded"
            else None,
            "embedded_path": str(args.embedded_path) if args.embedded_path is not None else None,
            "embedded_store_size_mib": dir_size_mib(args.embedded_path),
            "collection": collection,
            "distance": args.distance,
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": int(manifest["dim"]),
            "provider_model": manifest.get("model"),
            "provider_dim": int(manifest["dim"]),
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
        print(f"weaviate adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
