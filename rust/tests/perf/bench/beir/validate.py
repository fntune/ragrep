#!/usr/bin/env python
"""Validate a BEIR-format dataset before running quality benchmarks."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any


class Problems:
    def __init__(self, example_limit: int) -> None:
        self.example_limit = example_limit
        self.counts: dict[str, int] = {}
        self.examples: dict[str, list[str]] = {}

    def add(self, kind: str, detail: str) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1
        examples = self.examples.setdefault(kind, [])
        if len(examples) < self.example_limit:
            examples.append(detail)

    def any(self) -> bool:
        return any(count > 0 for count in self.counts.values())

    def as_json(self) -> dict[str, Any]:
        return {
            kind: {"count": count, "examples": self.examples.get(kind, [])}
            for kind, count in sorted(self.counts.items())
        }


def read_jsonl_ids(
    path: Path,
    id_field: str,
    text_fields: list[str],
    problems: Problems,
    prefix: str,
) -> tuple[set[str], int]:
    ids: set[str] = set()
    rows = 0
    try:
        handle = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        problems.add(f"{prefix}_missing_file", str(path))
        return ids, rows
    with handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.add(f"{prefix}_invalid_json", f"{path}:{line_number}: {exc}")
                continue
            raw_id = row.get(id_field)
            if raw_id is None or str(raw_id).strip() == "":
                problems.add(f"{prefix}_missing_id", f"{path}:{line_number}")
                continue
            row_id = str(raw_id)
            if row_id in ids:
                problems.add(f"{prefix}_duplicate_id", row_id)
            ids.add(row_id)
            if not any(str(row.get(field) or "").strip() for field in text_fields):
                problems.add(f"{prefix}_empty_text", row_id)
    return ids, rows


def read_qrels(
    path: Path,
    query_ids: set[str],
    doc_ids: set[str],
    problems: Problems,
) -> dict[str, Any]:
    stats = {
        "rows": 0,
        "positive_rows": 0,
        "positive_queries": set(),
        "positive_docs": set(),
    }
    seen_pairs: set[tuple[str, str]] = set()
    try:
        handle = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError:
        problems.add("qrels_missing_file", str(path))
        return stats
    with handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if row[0] in {"query-id", "query_id"}:
                continue
            stats["rows"] += 1
            if len(row) < 3:
                problems.add("qrels_short_row", f"{path}:{line_number}")
                continue
            query_id, doc_id, score = row[0], row[1], row[2]
            if not query_id:
                problems.add("qrels_missing_query_id", f"{path}:{line_number}")
            if not doc_id:
                problems.add("qrels_missing_doc_id", f"{path}:{line_number}")
            try:
                rel = int(float(score))
            except ValueError:
                problems.add("qrels_invalid_score", f"{path}:{line_number}: {score}")
                continue
            if rel <= 0:
                continue
            stats["positive_rows"] += 1
            stats["positive_queries"].add(query_id)
            stats["positive_docs"].add(doc_id)
            pair = (query_id, doc_id)
            if pair in seen_pairs:
                problems.add("qrels_duplicate_positive_pair", f"{query_id}/{doc_id}")
            seen_pairs.add(pair)
            if query_id not in query_ids:
                problems.add("qrels_unknown_query", query_id)
            if doc_id not in doc_ids:
                problems.add("qrels_unknown_doc", doc_id)
    if stats["positive_rows"] == 0:
        problems.add("qrels_no_positive_rows", str(path))
    return stats


def validate(args: argparse.Namespace) -> tuple[dict[str, Any], Problems]:
    dataset_dir = args.data_dir / args.dataset
    problems = Problems(args.example_limit)
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    qrels_path = dataset_dir / "qrels" / f"{args.split}.tsv"

    doc_ids, corpus_rows = read_jsonl_ids(
        corpus_path,
        "_id",
        ["title", "text"],
        problems,
        "corpus",
    )
    query_ids, query_rows = read_jsonl_ids(
        queries_path,
        "_id",
        ["text"],
        problems,
        "queries",
    )
    qrel_stats = read_qrels(qrels_path, query_ids, doc_ids, problems)

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "dataset_dir": str(dataset_dir),
        "files": {
            "corpus": str(corpus_path),
            "queries": str(queries_path),
            "qrels": str(qrels_path),
        },
        "corpus_rows": corpus_rows,
        "unique_docs": len(doc_ids),
        "query_rows": query_rows,
        "unique_queries": len(query_ids),
        "qrel_rows": qrel_stats["rows"],
        "positive_qrels": qrel_stats["positive_rows"],
        "positive_queries": len(qrel_stats["positive_queries"]),
        "positive_docs": len(qrel_stats["positive_docs"]),
        "problems": problems.as_json(),
        "ok": not problems.any(),
    }
    return summary, problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--example-limit", type=int, default=10)
    parser.add_argument("--out", type=Path, help="Write validation JSON to this path instead of stdout")
    args = parser.parse_args()
    if args.example_limit < 0:
        raise SystemExit("--example-limit must be non-negative")
    summary, problems = validate(args)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if problems.any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
