#!/usr/bin/env python
"""Run a direct ANN-library benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import json
import math
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.bundle import package_version, parse_duration, parse_filter
from lib.metrics import average_precision, dcg, load_summary, percentile

Query = Callable[[list[float], int], tuple[list[str], float]]
BatchQuery = Callable[[list[list[float]], int], tuple[list[list[str]], float]]


@dataclass
class VectorBundle:
    manifest: dict[str, Any]
    vectors: Any
    record_ids: list[str]
    filter_candidates: list[int]


def read_manifest_jsonl(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if line_no == 1 and row.get("kind") == "manifest":
                manifest = row
                continue
            rows.append(row)
    if manifest is None:
        raise ValueError(f"{path} does not start with a manifest row")
    return manifest, rows


def row_matches_filter(row: dict[str, Any], filt: tuple[str, str] | None) -> bool:
    if filt is None:
        return False
    key, needle = filt
    metadata = row.get("metadata") or {}
    return key in metadata and value_matches(metadata[key], needle)


def read_vector_bundle(
    np: Any,
    path: Path,
    filt: tuple[str, str] | None,
    skip_vectors: bool = False,
) -> VectorBundle:
    manifest: dict[str, Any] | None = None
    vectors: Any | None = None
    expected_rows = 0
    dim = 0
    record_ids: list[str] = []
    filter_candidates: list[int] = []

    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if line_no == 1 and row.get("kind") == "manifest":
                manifest = row
                expected_rows = int(row["rows"])
                dim = int(row["dim"])
                if not skip_vectors:
                    vectors = np.empty((expected_rows, dim), dtype="float32")
                continue
            if manifest is None:
                raise ValueError(f"{path} does not start with a manifest row")

            idx = len(record_ids)
            if idx >= expected_rows:
                raise ValueError(f"{path} has more vector rows than manifest rows={expected_rows}")
            if not skip_vectors:
                vector = row.get("vector")
                if not isinstance(vector, list) or len(vector) != dim:
                    raise ValueError(
                        f"{path}:{line_no} vector dim mismatch: expected {dim}, got {len(vector) if isinstance(vector, list) else 'non-list'}"
                    )
                if vectors is not None:
                    vectors[idx] = vector
            record_ids.append(str(row["record_id"]))
            if row_matches_filter(row, filt):
                filter_candidates.append(idx)

    if manifest is None:
        raise ValueError(f"{path} does not start with a manifest row")
    if len(record_ids) != expected_rows:
        raise ValueError(
            f"{path} row count mismatch: manifest rows={expected_rows}, actual rows={len(record_ids)}"
        )
    return VectorBundle(
        manifest=manifest,
        vectors=vectors,
        record_ids=record_ids,
        filter_candidates=filter_candidates,
    )


def _read_first_n_vectors(np: Any, path: Path, n: int) -> Any:
    rows: list[list[float]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if line_no == 1 and row.get("kind") == "manifest":
                continue
            rows.append(row["vector"])
            if len(rows) >= n:
                break
    return np.asarray(rows, dtype="float32")


def _stream_add(np: Any, index: Any, path: Path, chunk_size: int) -> None:
    chunk: list[list[float]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if line_no == 1 and row.get("kind") == "manifest":
                continue
            chunk.append(row["vector"])
            if len(chunk) >= chunk_size:
                index.add(np.asarray(chunk, dtype="float32"))
                chunk.clear()
    if chunk:
        index.add(np.asarray(chunk, dtype="float32"))


def unique(ids: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in ids:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def query_array(np: Any, vector: list[float]) -> Any:
    return np.ascontiguousarray([vector], dtype="float32")


def labels_to_hits(labels: list[int] | Any, record_ids: list[str]) -> list[str]:
    hits: list[str] = []
    for raw in labels:
        idx = int(raw)
        if idx < 0:
            continue
        hits.append(record_ids[idx])
    return unique(hits)


def parse_modes(raw: str) -> list[str]:
    modes = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    allowed = {"vector", "vector_filtered", "vector_batch", "vector_filtered_batch"}
    unknown = sorted(set(modes) - allowed)
    if unknown:
        raise ValueError(f"unsupported ANN modes: {', '.join(unknown)}")
    return unique(modes)


def value_matches(value: Any, needle: str) -> bool:
    if isinstance(value, bool):
        return needle.strip().lower() in {"true", "1"} if value else needle.strip().lower() in {"false", "0"}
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
        return abs(parsed - value) <= max(abs(parsed), abs(value), 1.0) * sys.float_info.epsilon
    return str(value).lower() == needle.lower()


def filter_qrels(
    qrels: dict[str, dict[str, int]],
    record_ids: list[str],
    candidates: list[int],
) -> tuple[dict[str, dict[str, int]], set[str]]:
    allowed = {record_ids[idx] for idx in candidates}
    out: dict[str, dict[str, int]] = {}
    for query_id, rels in qrels.items():
        filtered = {doc_id: rel for doc_id, rel in rels.items() if doc_id in allowed}
        if filtered:
            out[query_id] = filtered
    return out, allowed


def query_rows_with_qrels(
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    return [row for row in query_rows if str(row["id"]) in qrels]


def mode_status(mode: str, status: str, reason: str) -> dict[str, str]:
    return {"mode": mode, "status": status, "reason": reason}


def write_mode_status(out_dir: Path, mode: str, status: str, reason: str) -> None:
    (out_dir / f"{status}-{mode}.json").write_text(
        json.dumps(mode_status(mode, status, reason), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def hnswlib_index(
    np: Any,
    vectors: Any,
    record_ids: list[str],
    dim: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Query | BatchQuery], dict[str, Any]]:
    try:
        hnswlib = import_module("hnswlib")
    except Exception as exc:
        raise RuntimeError("hnswlib package could not be imported") from exc

    labels = np.arange(len(record_ids), dtype=np.int64)
    index = hnswlib.Index(space=args.hnsw_space, dim=dim)
    index.init_index(
        max_elements=len(record_ids),
        ef_construction=args.ef_construction,
        M=args.hnsw_m,
        random_seed=args.seed,
    )
    index.add_items(vectors, labels)
    index.set_ef(args.ef_search)
    index_path = out_dir / "index.hnswlib"
    index.save_index(str(index_path))

    def query(vector: list[float], limit: int) -> tuple[list[str], float]:
        started = time.perf_counter()
        found, _ = index.knn_query(query_array(np, vector), k=min(limit, len(record_ids)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return labels_to_hits(found[0], record_ids), elapsed_ms

    def query_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
        started = time.perf_counter()
        found, _ = index.knn_query(
            np.ascontiguousarray(vectors, dtype="float32"),
            k=min(limit, len(record_ids)),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return [labels_to_hits(row, record_ids) for row in found], elapsed_ms

    queries: dict[str, Query | BatchQuery] = {
        "vector": query,
        "vector_batch": query_batch,
    }
    if args.filter_candidates:
        allowed = set(args.filter_candidates)

        def is_allowed(label: int) -> bool:
            return int(label) in allowed

        def query_filtered(vector: list[float], limit: int) -> tuple[list[str], float]:
            started = time.perf_counter()
            found, _ = index.knn_query(
                query_array(np, vector),
                k=min(limit, len(allowed)),
                filter=is_allowed,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return labels_to_hits(found[0], record_ids), elapsed_ms

        def query_filtered_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
            started = time.perf_counter()
            found, _ = index.knn_query(
                np.ascontiguousarray(vectors, dtype="float32"),
                k=min(limit, len(allowed)),
                filter=is_allowed,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return [labels_to_hits(row, record_ids) for row in found], elapsed_ms

        queries["vector_filtered"] = query_filtered
        queries["vector_filtered_batch"] = query_filtered_batch

    return queries, {
        "index": f"hnswlib:{args.hnsw_space}:m={args.hnsw_m}:ef={args.ef_search}",
        "index_path": str(index_path),
        "index_size_mib": round(index_path.stat().st_size / (1024 * 1024), 2),
        "version": package_version("hnswlib"),
        "native_modes": sorted(queries),
    }


def faiss_index(
    np: Any,
    vectors: Any,
    record_ids: list[str],
    dim: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Query | BatchQuery], dict[str, Any]]:
    try:
        faiss = import_module("faiss")
    except Exception as exc:
        raise RuntimeError("faiss-cpu package could not be imported") from exc

    if getattr(args, "threads", 0) and args.threads > 0:
        faiss.omp_set_num_threads(args.threads)

    streaming = vectors is None
    chunk_size = getattr(args, "build_chunk_size", 0) or 10000

    if args.faiss_kind == "flat":
        index = faiss.IndexFlatIP(dim)
    elif args.faiss_kind in ("sq8", "fp16"):
        # Scalar-quantized flat scans for a fair precision comparison against
        # ragrep: sq8 = int8 (the analogue of ragrep's SQ8 mirror, 4x vs f32);
        # fp16 = half precision (2x vs f32, near-lossless, no rescore needed).
        qtype = (
            faiss.ScalarQuantizer.QT_8bit
            if args.faiss_kind == "sq8"
            else faiss.ScalarQuantizer.QT_fp16
        )
        index = faiss.IndexScalarQuantizer(dim, qtype, faiss.METRIC_INNER_PRODUCT)
        train_vecs = _read_first_n_vectors(np, args.bundle, chunk_size * 4) if streaming else vectors
        index.train(train_vecs)
    else:
        index = faiss.IndexHNSWFlat(dim, args.faiss_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = args.ef_construction
        index.hnsw.efSearch = args.ef_search
    if streaming:
        _stream_add(np, index, args.bundle, chunk_size)
    else:
        index.add(vectors)
    index_path = out_dir / "index.faiss"
    faiss.write_index(index, str(index_path))

    def query(vector: list[float], limit: int) -> tuple[list[str], float]:
        started = time.perf_counter()
        _, found = index.search(query_array(np, vector), min(limit, len(record_ids)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return labels_to_hits(found[0], record_ids), elapsed_ms

    def query_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
        started = time.perf_counter()
        _, found = index.search(np.ascontiguousarray(vectors, dtype="float32"), min(limit, len(record_ids)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return [labels_to_hits(row, record_ids) for row in found], elapsed_ms

    queries: dict[str, Query | BatchQuery] = {
        "vector": query,
        "vector_batch": query_batch,
    }
    if args.filter_candidates:
        allowed = np.asarray(args.filter_candidates, dtype=np.int64)
        selector = faiss.IDSelectorBatch(allowed)

        def search_params() -> Any:
            params = faiss.SearchParametersHNSW() if args.faiss_kind == "hnsw" else faiss.SearchParameters()
            params.sel = selector
            return params

        def query_filtered(vector: list[float], limit: int) -> tuple[list[str], float]:
            started = time.perf_counter()
            _, found = index.search(
                query_array(np, vector),
                min(limit, len(args.filter_candidates)),
                params=search_params(),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return labels_to_hits(found[0], record_ids), elapsed_ms

        def query_filtered_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
            started = time.perf_counter()
            _, found = index.search(
                np.ascontiguousarray(vectors, dtype="float32"),
                min(limit, len(args.filter_candidates)),
                params=search_params(),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return [labels_to_hits(row, record_ids) for row in found], elapsed_ms

        queries["vector_filtered"] = query_filtered
        queries["vector_filtered_batch"] = query_filtered_batch

    return queries, {
        "index": f"faiss:{args.faiss_kind}:inner_product",
        "index_path": str(index_path),
        "index_size_mib": round(index_path.stat().st_size / (1024 * 1024), 2),
        "version": package_version("faiss-cpu"),
        "native_modes": sorted(queries),
    }


def usearch_index(
    np: Any,
    vectors: Any,
    record_ids: list[str],
    dim: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Query | BatchQuery], dict[str, Any]]:
    try:
        Index = import_module("usearch.index").Index
    except Exception as exc:
        raise RuntimeError("usearch package could not be imported") from exc

    index = Index(
        ndim=dim,
        metric=args.usearch_metric,
        dtype="f32",
        connectivity=args.usearch_connectivity,
        expansion_add=args.ef_construction,
        expansion_search=args.ef_search,
    )
    keys = np.arange(len(record_ids), dtype=np.uint64)
    index.add(keys, vectors)
    index_path = out_dir / "index.usearch"
    index.save(str(index_path))

    def query(vector: list[float], limit: int) -> tuple[list[str], float]:
        started = time.perf_counter()
        matches = index.search(np.asarray(vector, dtype="float32"), min(limit, len(record_ids)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return labels_to_hits(matches.keys, record_ids), elapsed_ms

    def query_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
        started = time.perf_counter()
        matches = index.search(np.asarray(vectors, dtype="float32"), min(limit, len(record_ids)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return [labels_to_hits(matches[i].keys, record_ids) for i in range(len(vectors))], elapsed_ms

    queries: dict[str, Query | BatchQuery] = {
        "vector": query,
        "vector_batch": query_batch,
    }
    return queries, {
        "index": f"usearch:{args.usearch_metric}:connectivity={args.usearch_connectivity}:ef={args.ef_search}",
        "index_path": str(index_path),
        "index_size_mib": round(index_path.stat().st_size / (1024 * 1024), 2),
        "version": package_version("usearch"),
        "native_modes": sorted(queries),
    }


def turbovec_index(
    np: Any,
    vectors: Any,
    record_ids: list[str],
    dim: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Query | BatchQuery], dict[str, Any]]:
    try:
        IdMapIndex = import_module("turbovec").IdMapIndex
    except Exception as exc:
        raise RuntimeError("turbovec package could not be imported") from exc

    labels = np.arange(len(record_ids), dtype=np.uint64)
    index = IdMapIndex(dim=dim, bit_width=args.turbovec_bit_width)
    index.add_with_ids(vectors, labels)
    index.prepare()
    index_path = out_dir / "index.tvim"
    index.write(str(index_path))

    def query(vector: list[float], limit: int) -> tuple[list[str], float]:
        started = time.perf_counter()
        _, found = index.search(query_array(np, vector), k=min(limit, len(record_ids)))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return labels_to_hits(found[0], record_ids), elapsed_ms

    def query_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
        started = time.perf_counter()
        _, found = index.search(
            np.ascontiguousarray(vectors, dtype="float32"),
            k=min(limit, len(record_ids)),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return [labels_to_hits(row, record_ids) for row in found], elapsed_ms

    queries: dict[str, Query | BatchQuery] = {
        "vector": query,
        "vector_batch": query_batch,
    }
    if args.filter_candidates:
        allowed = np.asarray(args.filter_candidates, dtype=np.uint64)

        def query_filtered(vector: list[float], limit: int) -> tuple[list[str], float]:
            started = time.perf_counter()
            _, found = index.search(
                query_array(np, vector),
                k=min(limit, len(args.filter_candidates)),
                allowlist=allowed,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return labels_to_hits(found[0], record_ids), elapsed_ms

        def query_filtered_batch(vectors: list[list[float]], limit: int) -> tuple[list[list[str]], float]:
            started = time.perf_counter()
            _, found = index.search(
                np.ascontiguousarray(vectors, dtype="float32"),
                k=min(limit, len(args.filter_candidates)),
                allowlist=allowed,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return [labels_to_hits(row, record_ids) for row in found], elapsed_ms

        queries["vector_filtered"] = query_filtered
        queries["vector_filtered_batch"] = query_filtered_batch

    return queries, {
        "index": f"turbovec:bit_width={args.turbovec_bit_width}",
        "index_path": str(index_path),
        "index_size_mib": round(index_path.stat().st_size / (1024 * 1024), 2),
        "version": package_version("turbovec"),
        "native_modes": sorted(queries),
    }


def build_index(
    np: Any,
    engine: str,
    vectors: Any,
    record_ids: list[str],
    dim: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Query | BatchQuery], dict[str, Any]]:
    if not record_ids:
        raise ValueError("vector bundle has no rows")
    if engine == "hnswlib":
        return hnswlib_index(np, vectors, record_ids, dim, out_dir, args)
    if engine == "faiss":
        return faiss_index(np, vectors, record_ids, dim, out_dir, args)
    if engine == "usearch":
        return usearch_index(np, vectors, record_ids, dim, out_dir, args)
    if engine == "turbovec":
        return turbovec_index(np, vectors, record_ids, dim, out_dir, args)
    raise ValueError(f"unsupported ANN engine {engine!r}")


def evaluate_quality(
    query: Query,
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
    for row in query_rows:
        qid = str(row["id"])
        rels = qrels.get(qid, {})
        try:
            hits, elapsed_ms = query(row["vector"], limit)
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
        metrics = {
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
        rows.append(
            {
                "query_id": qid,
                "status": status,
                "latency_ms": elapsed_ms,
                "hits": hits[:limit],
                "relevant": sorted(relevant),
                **metrics,
            }
        )
        for key, value in metrics.items():
            totals[key] += value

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
    query: Query,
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
        row = random.choice(query_rows)
        try:
            _, elapsed_ms = query(row["vector"], limit)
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
    query: BatchQuery,
    query_rows: list[dict[str, Any]],
    limit: int,
    duration_s: float,
    rps: int,
    workers: int,
    batch_size: int,
) -> dict[str, Any]:
    if duration_s <= 0 or rps <= 0:
        summary = load_summary([], 0, 0.0)
        summary["batch_size"] = batch_size
        summary["query_count"] = 0
        return summary
    latencies: list[float] = []
    failures = 0

    def one() -> tuple[float, bool]:
        batch = [random.choice(query_rows)["vector"] for _ in range(batch_size)]
        try:
            _, elapsed_ms = query(batch, limit)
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
    summary["batch_size"] = batch_size
    summary["query_count"] = len(latencies) * batch_size
    return summary


def write_failure(out_dir: Path, engine: str, exc: Exception) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "case.json").write_text(
        json.dumps(
            {
                "system": engine,
                "lane": "ann_lower_bound",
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
    parser.add_argument("--engine", choices=["hnswlib", "faiss", "usearch", "turbovec"], required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Pin the library's intra-query thread count; 0 leaves the library default (all cores)",
    )
    parser.add_argument(
        "--build-chunk-size",
        type=int,
        default=0,
        help="Stream vectors to the index in chunks of this size instead of loading the full array; "
        "0 uses the old pre-load path (backward-compatible). Enables faiss on large corpora "
        "that OOM with a single bulk add.",
    )
    parser.add_argument(
        "--modes",
        default="vector",
        help="Comma/space separated modes: vector, vector_filtered, vector_batch, vector_filtered_batch",
    )
    parser.add_argument("--filter", help="Metadata equality filter for native filtered modes, as key=value")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hnsw-space", choices=["cosine", "ip", "l2"], default="cosine")
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--faiss-kind", choices=["hnsw", "flat", "sq8", "fp16"], default="hnsw")
    parser.add_argument("--faiss-m", type=int, default=16)
    parser.add_argument("--usearch-metric", choices=["cos", "ip", "l2sq"], default="cos")
    parser.add_argument("--usearch-connectivity", type=int, default=16)
    parser.add_argument("--turbovec-bit-width", type=int, choices=[2, 4], default=4)
    args = parser.parse_args()

    try:
        try:
            np = import_module("numpy")
        except Exception as exc:
            raise RuntimeError("numpy package could not be imported") from exc

        args.out_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        requested_modes = parse_modes(args.modes)
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive")
        filt = parse_filter(args.filter)
        skip_vectors = args.build_chunk_size > 0 and args.engine == "faiss"
        bundle = read_vector_bundle(np, vectors_path, filt, skip_vectors=skip_vectors)
        manifest = bundle.manifest
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        dim = int(manifest["dim"])
        args.filter_candidates = bundle.filter_candidates
        filtered_qrels, _ = filter_qrels(qrels, bundle.record_ids, args.filter_candidates)
        filtered_query_rows = query_rows_with_qrels(query_rows, filtered_qrels)
        unsupported_modes: list[dict[str, str]] = []
        if filt and not args.filter_candidates:
            for mode in requested_modes:
                if "filtered" in mode:
                    unsupported_modes.append(
                        mode_status(mode, "skipped", f"filter {args.filter!r} matched no rows")
                    )
                    write_mode_status(args.out_dir, mode, "skipped", f"filter {args.filter!r} matched no rows")

        started = time.perf_counter()
        queries, index_meta = build_index(
            np,
            args.engine,
            bundle.vectors,
            bundle.record_ids,
            dim,
            args.out_dir,
            args,
        )
        ingest_seconds = time.perf_counter() - started

        quality_modes: list[str] = []
        load_modes: list[str] = []
        native_modes = set(queries)
        for mode in requested_modes:
            if "filtered" in mode and not filt:
                reason = "filtered mode requested without --filter key=value"
                unsupported_modes.append(mode_status(mode, "skipped", reason))
                write_mode_status(args.out_dir, mode, "skipped", reason)
                continue
            if "filtered" in mode and not args.filter_candidates:
                continue
            if mode not in native_modes:
                reason = f"{args.engine} does not expose native {mode} support in this adapter"
                unsupported_modes.append(mode_status(mode, "unsupported", reason))
                write_mode_status(args.out_dir, mode, "unsupported", reason)
                continue

            if mode in {"vector", "vector_filtered"}:
                quality_query_rows = filtered_query_rows if mode == "vector_filtered" else query_rows
                quality_qrels = filtered_qrels if mode == "vector_filtered" else qrels
                if quality_query_rows:
                    quality = evaluate_quality(queries[mode], quality_query_rows, quality_qrels, args.limit, mode)  # type: ignore[arg-type]
                    (args.out_dir / f"quality-{mode}.json").write_text(
                        json.dumps(quality, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    quality_modes.append(mode)

            if args.load_rps > 0:
                if mode.endswith("_batch"):
                    load = run_batch_load(
                        queries[mode],  # type: ignore[arg-type]
                        query_rows,
                        args.limit,
                        parse_duration(args.load_duration),
                        args.load_rps,
                        args.load_workers,
                        args.batch_size,
                    )
                else:
                    load = run_load(
                        queries[mode],  # type: ignore[arg-type]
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
            "system": args.engine,
            "lane": "ann_lower_bound",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "load_workers": args.load_workers,
            "intra_query_threads": args.threads or "library_default",
            "status": "complete",
            "version": index_meta["version"],
            "index": index_meta["index"],
            "index_path": index_meta["index_path"],
            "native_modes": index_meta.get("native_modes", []),
            "requested_modes": requested_modes,
            "unsupported_modes": unsupported_modes,
            "filter": args.filter,
            "filter_candidates": len(args.filter_candidates),
            "filtered_quality_queries": len(filtered_query_rows),
            "batch_size": args.batch_size,
            "provider": manifest.get("provider"),
            "model": manifest.get("model"),
            "dim": dim,
            "provider_model": manifest.get("model"),
            "provider_dim": dim,
            "points": len(bundle.record_ids),
            "queries": len(query_rows),
            "ingest_seconds": round(ingest_seconds, 3),
            "index_size_mib": index_meta["index_size_mib"],
            "quality_modes": quality_modes,
            "load_modes": load_modes,
        }
        (args.out_dir / "case.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(meta, sort_keys=True))
    except Exception as exc:
        write_failure(args.out_dir, args.engine, exc)
        print(f"{args.engine} adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
