#!/usr/bin/env python
"""Run a Vespa nearest-neighbor benchmark from a prepared ragrep bundle."""

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
import urllib.parse
import urllib.request
import uuid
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
    endpoint: str,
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
    url = f"{endpoint.rstrip('/')}{path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        if not raw:
            return {}
        return json.loads(raw)


def doc_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ragrep-bench:{chunk_id}"))


def write_application_package(out_dir: Path, namespace: str, doctype: str, dim: int) -> Path:
    app = out_dir / "application"
    schemas = app / "schemas"
    schemas.mkdir(parents=True, exist_ok=True)
    (app / "services.xml").write_text(
        """<services version="1.0">
  <container id="default" version="1.0">
    <search/>
    <document-api/>
  </container>
  <content id="content" version="1.0">
    <redundancy>1</redundancy>
    <documents>
      <document type="{doctype}" mode="index"/>
    </documents>
    <nodes>
      <node distribution-key="0" hostalias="node1"/>
    </nodes>
  </content>
</services>
""".format(doctype=doctype),
        encoding="utf-8",
    )
    (schemas / f"{doctype}.sd").write_text(
        """schema {doctype} {{
    document {doctype} {{
        field chunk_id type string {{
            indexing: summary | attribute
        }}
        field doc_id type string {{
            indexing: summary | attribute
        }}
        field record_id type string {{
            indexing: summary | attribute
        }}
        field index_id type string {{
            indexing: summary | attribute
        }}
        field title type string {{
            indexing: summary | index
        }}
        field text type string {{
            indexing: summary | index
        }}
        field metadata_json type string {{
            indexing: summary
        }}
        field embedding type tensor<float>(x[{dim}]) {{
            indexing: attribute | summary
            attribute {{
                distance-metric: angular
            }}
        }}
    }}

    rank-profile vector {{
        inputs {{
            query(q_embedding) tensor<float>(x[{dim}])
        }}
        first-phase {{
            expression: closeness(field, embedding)
        }}
    }}
}}
""".format(doctype=doctype, dim=dim),
        encoding="utf-8",
    )
    (app / "hosts.xml").write_text(
        """<hosts>
  <host name="localhost">
    <alias>node1</alias>
  </host>
</hosts>
""",
        encoding="utf-8",
    )
    (app / "README.md").write_text(
        f"""# Vespa benchmark application

Deploy this package before running the Vespa adapter:

```bash
vespa deploy {app}
```

It defines namespace `{namespace}`, document type `{doctype}`, tensor field
`embedding`, and rank profile `vector`.
""",
        encoding="utf-8",
    )
    return app


def feed_documents(
    endpoint: str,
    namespace: str,
    doctype: str,
    vectors_path: Path,
    token: str | None,
) -> int:
    count = 0
    for row in iter_vector_rows(vectors_path):
        path = "/document/v1/{namespace}/{doctype}/docid/{doc_id}".format(
            namespace=urllib.parse.quote(namespace),
            doctype=urllib.parse.quote(doctype),
            doc_id=urllib.parse.quote(doc_id(str(row["id"]))),
        )
        request(
            "PUT",
            endpoint,
            path,
            {
                "fields": {
                    "chunk_id": str(row["id"]),
                    "doc_id": str(row["doc_id"]),
                    "record_id": str(row["record_id"]),
                    "index_id": str(row["index_id"]),
                    "title": str(row.get("title", "")),
                    "text": str(row.get("text", "")),
                    "metadata_json": json.dumps(row.get("metadata", {}), sort_keys=True),
                    "embedding": row["vector"],
                }
            },
            token=token,
            timeout=60.0,
        )
        count += 1
    if count == 0:
        raise ValueError(f"{vectors_path} has no vector rows")
    return count


def query_vespa(
    endpoint: str,
    doctype: str,
    vector: list[float],
    limit: int,
    token: str | None,
) -> tuple[list[str], float]:
    body = {
        "yql": "select * from sources * where ({targetHits:%d}nearestNeighbor(embedding, q_embedding));"
        % limit,
        "input.query(q_embedding)": vector,
        "ranking.profile": "vector",
        "hits": limit,
    }
    started = time.perf_counter()
    payload = request("POST", endpoint, "/search/", body, token=token, timeout=60.0)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if payload.get("root", {}).get("errors"):
        raise RuntimeError(json.dumps(payload["root"]["errors"], sort_keys=True))
    hits: list[str] = []
    seen: set[str] = set()
    for child in payload.get("root", {}).get("children", []):
        fields = child.get("fields", {})
        record_id = str(fields.get("record_id", ""))
        if record_id and record_id not in seen:
            hits.append(record_id)
            seen.add(record_id)
    return hits, elapsed_ms


def evaluate_quality(
    endpoint: str,
    doctype: str,
    query_rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    limit: int,
    token: str | None,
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
            hits, elapsed_ms = query_vespa(endpoint, doctype, query["vector"], limit, token)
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
    endpoint: str,
    doctype: str,
    query_rows: list[dict[str, Any]],
    limit: int,
    token: str | None,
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
            _, elapsed_ms = query_vespa(endpoint, doctype, query["vector"], limit, token)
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
                "system": "vespa",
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
    parser.add_argument("--endpoint", default=os.environ.get("VESPA_ENDPOINT", "http://127.0.0.1:8080"))
    parser.add_argument("--token", default=os.environ.get("VESPA_TOKEN", ""))
    parser.add_argument("--namespace", default=os.environ.get("VESPA_NAMESPACE", "ragrep"))
    parser.add_argument("--doctype", default=os.environ.get("VESPA_DOCTYPE", "bench"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--load-duration", default="0s")
    parser.add_argument("--load-rps", type=int, default=0)
    parser.add_argument("--load-workers", type=int, default=64)
    args = parser.parse_args()

    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        vectors_path = args.bundle / "vectors.jsonl"
        query_vectors_path = args.bundle / "query_vectors.jsonl"
        qrels_path = args.bundle / "qrels.json"
        manifest = read_manifest(vectors_path)
        _, query_rows = read_manifest_jsonl(query_vectors_path)
        qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        token = args.token or None
        app = write_application_package(args.out_dir, args.namespace, args.doctype, int(manifest["dim"]))

        started = time.perf_counter()
        points = feed_documents(args.endpoint, args.namespace, args.doctype, vectors_path, token)
        ingest_seconds = time.perf_counter() - started

        quality = evaluate_quality(
            args.endpoint, args.doctype, query_rows, qrels, args.limit, token
        )
        (args.out_dir / "quality-vector.json").write_text(
            json.dumps(quality, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        load = run_load(
            args.endpoint,
            args.doctype,
            query_rows,
            args.limit,
            token,
            parse_duration(args.load_duration),
            args.load_rps,
            args.load_workers,
        )
        (args.out_dir / "load-vector.json").write_text(
            json.dumps(load, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        meta = {
            "system": "vespa",
            "lane": "product",
            "latency_scope": "retrieval_only",
            "query_source": "query_vectors.jsonl",
            "cache_state": "precomputed_query_vectors",
            "status": "complete",
            "version": "http",
            "endpoint": args.endpoint,
            "namespace": args.namespace,
            "doctype": args.doctype,
            "application": str(app),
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
        print(f"vespa adapter failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
