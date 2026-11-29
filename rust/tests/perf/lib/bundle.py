"""Helpers for writing adapter bundle sidecar files."""

import argparse
import importlib.metadata
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def parse_duration(raw: str) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m)?", raw.strip())
    if not match:
        raise ValueError(f"invalid duration {raw!r}; expected number plus ms, s, or m")
    value = float(match.group(1))
    unit = match.group(2) or "s"
    if unit == "ms":
        return value / 1000.0
    if unit == "m":
        return value * 60.0
    return value


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def parse_filter(raw: str | None) -> tuple[str, str] | None:
    if raw is None or not raw.strip():
        return None
    key, sep, value = raw.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"invalid filter {raw!r}; expected key=value")
    return key.strip(), value.strip()


def read_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") == "manifest":
                return row
            break
    raise ValueError(f"{path} does not start with a manifest row")


def read_manifest_jsonl(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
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


def iter_vector_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        first = True
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if first and row.get("kind") == "manifest":
                first = False
                continue
            first = False
            yield row


def metadata_scalar(value: Any) -> Any | None:
    if isinstance(value, bool | int | float | str):
        return value
    return None


def read_queries(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        qid, text = line.split("\t", 1)
        rows.append((qid, text))
    return rows


def write_queries_tsv(src: Path, out: Path) -> int:
    queries = [line.strip() for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for idx, query in enumerate(queries):
            handle.write(f"q{idx:06d}\t{query}\n")
    return len(queries)


def write_empty_qrels(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("{}\n", encoding="utf-8")


def write_documents_from_vectors(vectors: Path, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with vectors.open(encoding="utf-8") as source, out.open("w", encoding="utf-8") as dest:
        first = True
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if first and row.get("kind") == "manifest":
                first = False
                continue
            first = False
            dest.write(
                json.dumps(
                    {
                        "id": row.get("record_id") or row.get("doc_id") or row.get("id"),
                        "chunk_id": row.get("id"),
                        "doc_id": row.get("doc_id"),
                        "record_id": row.get("record_id"),
                        "index_id": row.get("index_id"),
                        "title": row.get("title", ""),
                        "text": row.get("text", ""),
                        "metadata": row.get("metadata", {}),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    queries = subparsers.add_parser("queries")
    queries.add_argument("--src", type=Path, required=True)
    queries.add_argument("--out", type=Path, required=True)

    qrels = subparsers.add_parser("empty-qrels")
    qrels.add_argument("--out", type=Path, required=True)

    documents = subparsers.add_parser("documents")
    documents.add_argument("--vectors", type=Path, required=True)
    documents.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "queries":
        print(write_queries_tsv(args.src, args.out))
    elif args.cmd == "empty-qrels":
        write_empty_qrels(args.out)
    elif args.cmd == "documents":
        print(write_documents_from_vectors(args.vectors, args.out))


if __name__ == "__main__":
    main()
