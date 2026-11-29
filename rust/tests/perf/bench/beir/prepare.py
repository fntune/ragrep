#!/usr/bin/env python
"""Prepare BEIR-format datasets for ragrep benchmarks.

Downloads public BEIR zips, writes ragrep raw records, query/qrel files, and a
local config. Uses only the Python standard library.
"""

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DEFAULT_SPLIT = "test"


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def download_dataset(name: str, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = data_dir / name
    if (dataset_dir / "corpus.jsonl").exists():
        return dataset_dir

    archive = data_dir / f"{name}.zip"
    if not archive.exists():
        url = f"{BASE_URL}/{name}.zip"
        eprint(f"downloading {url}")
        urllib.request.urlretrieve(url, archive)

    eprint(f"extracting {archive}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir)
    if not (dataset_dir / "corpus.jsonl").exists():
        raise SystemExit(f"downloaded archive did not contain {dataset_dir}/corpus.jsonl")
    return dataset_dir


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_queries(path: Path) -> dict[str, str]:
    return {str(row["_id"]): str(row.get("text", "")) for row in read_jsonl(path)}


def qrels_path(dataset_dir: Path, split: str) -> Path:
    path = dataset_dir / "qrels" / f"{split}.tsv"
    if path.exists():
        return path
    available = sorted((dataset_dir / "qrels").glob("*.tsv"))
    if not available:
        raise SystemExit(f"no qrels found under {dataset_dir / 'qrels'}")
    return available[0]


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0] in {"query-id", "query_id"}:
                continue
            if len(row) < 3:
                continue
            qid, doc_id, score = row[0], row[1], row[2]
            try:
                rel = int(float(score))
            except ValueError:
                continue
            if rel > 0:
                out.setdefault(qid, {})[doc_id] = rel
    return out


def selected_query_ids(
    qrels: dict[str, dict[str, int]],
    queries: dict[str, str],
    limit: int,
) -> list[str]:
    ids = sorted(qid for qid in qrels if qid in queries and queries[qid].strip())
    return ids if limit <= 0 else ids[:limit]


def selected_doc_ids(
    corpus_path: Path,
    relevant_doc_ids: set[str],
    limit: int,
) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for row in read_jsonl(corpus_path):
        doc_id = str(row["_id"])
        if doc_id in relevant_doc_ids and doc_id not in seen:
            ids.append(doc_id)
            seen.add(doc_id)

    if limit <= 0:
        for row in read_jsonl(corpus_path):
            doc_id = str(row["_id"])
            if doc_id not in seen:
                ids.append(doc_id)
                seen.add(doc_id)
        return ids

    for row in read_jsonl(corpus_path):
        if len(ids) >= limit and relevant_doc_ids.issubset(seen):
            break
        doc_id = str(row["_id"])
        if doc_id not in seen:
            ids.append(doc_id)
            seen.add(doc_id)
    return ids


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def filter_bucket(dataset: str, doc_id: str) -> int:
    digest = hashlib.blake2b(f"{dataset}:{doc_id}".encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, "big") % 4


def record_rows(corpus_path: Path, selected: set[str], dataset: str) -> Iterable[dict]:
    for row in read_jsonl(corpus_path):
        doc_id = str(row["_id"])
        if doc_id not in selected:
            continue
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        content = f"{title}\n\n{text}".strip() if title else text
        if not content:
            continue
        yield {
            "id": doc_id,
            "title": title or doc_id,
            "content": content,
            "status": 2,
            "portal_id": dataset,
            "folder_id": f"beir-{filter_bucket(dataset, doc_id)}",
            "folder_name": "BEIR",
            "updated_at": "2026-06-01T00:00:00Z",
            "link": f"beir://{dataset}/{doc_id}",
        }


def embedding_config(
    mode: str,
    fastembed_model: str,
    embed_dim: int,
    voyage_model: str,
    voyage_runtime_dim: int,
) -> str:
    if mode == "hash":
        return """provider = "hash"
model_name = "bench-hash"
"""
    if mode == "fastembed":
        return f"""provider = "fastembed"
model_name = "{fastembed_model}"
runtime_dim = {embed_dim}
dim_expansion = "tile"
"""
    if mode == "voyage":
        config = f"""provider = "voyage"
model_name = "{voyage_model}"
"""
        if voyage_runtime_dim > 0:
            config += f"""runtime_dim = {voyage_runtime_dim}
dim_expansion = "tile"
"""
        return config
    raise ValueError(f"unsupported embedding mode: {mode}")


def write_config(
    path: Path,
    raw_dir: Path,
    index_dir: Path,
    index_id: str,
    dense_kind: str,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
    hnsw_exact_candidate_limit: int | None,
    embedding_mode: str,
    fastembed_model: str,
    embed_dim: int,
    voyage_model: str,
    voyage_runtime_dim: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exact_candidate_limit = (
        f"hnsw_exact_candidate_limit = {hnsw_exact_candidate_limit}\n"
        if hnsw_exact_candidate_limit is not None
        else ""
    )
    path.write_text(
        f"""[data]
raw_dir = "{raw_dir}"
index_dir = "{index_dir}"

[ingest]
batch_size = 128
max_chunk_tokens = 1024
chunk_overlap_tokens = 64

[embedding]
{embedding_config(embedding_mode, fastembed_model, embed_dim, voyage_model, voyage_runtime_dim)}

[reranker]
provider = "none"
model_name = "rerank-2.5"

[retrieval]
top_k_dense = 200
top_k_bm25 = 200
top_k_rerank = 200
rrf_k = 60
dense_kind = "{dense_kind}"
hnsw_ef_construction = {hnsw_ef_construction}
hnsw_ef_search = {hnsw_ef_search}
{exact_candidate_limit}

[[index]]
id = "{index_id}"
connector = "freshdesk"
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--doc-limit", type=int, default=1000)
    parser.add_argument("--query-limit", type=int, default=20)
    parser.add_argument("--dense-kind", choices=["flat", "hnsw"], required=True)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=512)
    parser.add_argument("--hnsw-exact-candidate-limit", type=int)
    parser.add_argument(
        "--embedding-mode",
        choices=["hash", "fastembed", "voyage"],
        default="fastembed",
    )
    parser.add_argument(
        "--fastembed-model",
        choices=["all-MiniLM-L6-v2-q", "all-MiniLM-L6-v2"],
        default="all-MiniLM-L6-v2",
    )
    parser.add_argument("--embed-dim", type=int, default=3072)
    parser.add_argument("--voyage-model", default="voyage-4-large")
    parser.add_argument("--voyage-runtime-dim", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    args = parser.parse_args()
    if args.hnsw_ef_construction <= 0:
        raise SystemExit("--hnsw-ef-construction must be a positive integer")
    if args.hnsw_ef_search <= 0:
        raise SystemExit("--hnsw-ef-search must be a positive integer")
    if args.hnsw_exact_candidate_limit is not None and args.hnsw_exact_candidate_limit <= 0:
        raise SystemExit("--hnsw-exact-candidate-limit must be a positive integer when set")

    dataset_dir = download_dataset(args.dataset, args.data_dir)
    selected_qrels_path = qrels_path(dataset_dir, args.split)
    qrels = read_qrels(selected_qrels_path)
    queries = read_queries(dataset_dir / "queries.jsonl")
    qids = selected_query_ids(qrels, queries, args.query_limit)
    if not qids:
        raise SystemExit(f"no selected queries for {args.dataset}")
    filtered_qrels = {qid: qrels[qid] for qid in qids}
    relevant_doc_ids = {doc_id for rels in filtered_qrels.values() for doc_id in rels}
    doc_ids = selected_doc_ids(dataset_dir / "corpus.jsonl", relevant_doc_ids, args.doc_limit)
    selected_docs = set(doc_ids)

    missing_rels = relevant_doc_ids - selected_docs
    if missing_rels:
        raise SystemExit(f"internal error: missing selected relevant docs: {len(missing_rels)}")

    index_id = f"bench-{args.dataset}"
    raw_dir = args.work_dir / "raw"
    index_dir = args.work_dir / "index"
    config = args.work_dir / "config.toml"
    queries_tsv = args.work_dir / "queries.tsv"
    queries_txt = args.work_dir / "queries.txt"
    qrels_json = args.work_dir / "qrels.json"
    documents_jsonl = args.work_dir / "documents.jsonl"

    rows = list(record_rows(dataset_dir / "corpus.jsonl", selected_docs, args.dataset))
    write_jsonl(raw_dir / index_id / "records.jsonl", rows)
    write_jsonl(
        documents_jsonl,
        (
            {
                "id": row["id"],
                "title": row["title"],
                "text": row["content"],
                "metadata": {
                    "dataset": args.dataset,
                    "folder_id": row["folder_id"],
                    "source": row["link"],
                },
            }
            for row in rows
        ),
    )
    with queries_tsv.open("w", encoding="utf-8") as f_tsv, queries_txt.open("w", encoding="utf-8") as f_txt:
        for qid in qids:
            text = queries[qid].replace("\t", " ").replace("\n", " ").strip()
            f_tsv.write(f"{qid}\t{text}\n")
            f_txt.write(text + "\n")
    qrels_json.write_text(json.dumps(filtered_qrels, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_config(
        config,
        raw_dir,
        index_dir,
        index_id,
        args.dense_kind,
        args.hnsw_ef_construction,
        args.hnsw_ef_search,
        args.hnsw_exact_candidate_limit,
        args.embedding_mode,
        args.fastembed_model,
        args.embed_dim,
        args.voyage_model,
        args.voyage_runtime_dim,
    )

    if args.embedding_mode == "hash":
        model_name = "bench-hash"
        runtime_dim = None
        dim_expansion = None
    elif args.embedding_mode == "fastembed":
        model_name = args.fastembed_model
        runtime_dim = args.embed_dim
        dim_expansion = "tile"
    else:
        model_name = args.voyage_model
        runtime_dim = args.voyage_runtime_dim if args.voyage_runtime_dim > 0 else None
        dim_expansion = "tile" if args.voyage_runtime_dim > 0 else None

    meta = {
        "dataset": args.dataset,
        "split": args.split,
        "index_id": index_id,
        "dense_kind": args.dense_kind,
        "hnsw_ef_construction": args.hnsw_ef_construction,
        "hnsw_ef_search": args.hnsw_ef_search,
        "hnsw_exact_candidate_limit": args.hnsw_exact_candidate_limit,
        "embedding_mode": args.embedding_mode,
        "model_name": model_name,
        "runtime_dim": runtime_dim,
        "dim_expansion": dim_expansion,
        "documents": len(rows),
        "queries": len(qids),
        "qrels": sum(len(v) for v in filtered_qrels.values()),
        "sampling_policy": {
            "name": "qrel_closed_plus_filler",
            "query_selection": "sorted qrel queries with non-empty text, limited by query_limit",
            "document_selection": "include every positive qrel document for selected queries, then fill from corpus order until doc_limit",
            "qrel_positive_docs_for_sampled_queries_included": True,
            "requested_doc_limit": args.doc_limit,
            "requested_query_limit": args.query_limit,
            "selected_relevant_docs": len(relevant_doc_ids),
            "selected_filler_docs": len(selected_docs - relevant_doc_ids),
            "qrels_path": str(selected_qrels_path),
        },
        "config": str(config),
        "raw_dir": str(raw_dir),
        "index_dir": str(index_dir),
        "queries_tsv": str(queries_tsv),
        "queries_txt": str(queries_txt),
        "qrels_json": str(qrels_json),
        "documents_jsonl": str(documents_jsonl),
        "source": f"{BASE_URL}/{args.dataset}.zip",
    }
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    args.meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, sort_keys=True))


if __name__ == "__main__":
    main()
