#!/usr/bin/env python
"""Validate and render the benchmark matrix."""

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ids(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row["id"]) for row in rows]


def dataset_by_id(matrix: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    for row in matrix["datasets"]:
        if row["id"] == dataset_id:
            return row
    raise SystemExit(f"unknown dataset id: {dataset_id}")


def validate(matrix: dict[str, Any]) -> None:
    baseline = matrix.get("baseline", {})
    competitors = matrix.get("competitors", [])
    datasets = matrix.get("datasets", [])
    if baseline.get("id") != "ragrep":
        raise SystemExit("matrix baseline id must be 'ragrep'")
    if not competitors:
        raise SystemExit("matrix must define at least one competitor")
    if len(datasets) != 10:
        raise SystemExit(f"matrix must define exactly 10 datasets, got {len(datasets)}")
    all_system_ids = [baseline["id"], *ids(competitors)]
    if len(set(all_system_ids)) != len(all_system_ids):
        raise SystemExit("system ids must be unique")
    for row in [baseline, *competitors]:
        if row.get("lane") not in {"product", "ann_lower_bound", "framework"}:
            raise SystemExit(f"system {row.get('id', '<missing>')} has invalid lane")
    dataset_ids = ids(datasets)
    if len(set(dataset_ids)) != len(dataset_ids):
        raise SystemExit("dataset ids must be unique")
    for row in competitors:
        for key in ("id", "name", "lane", "category", "status", "adapter", "source"):
            if not row.get(key):
                raise SystemExit(f"competitor {row.get('id', '<missing>')} missing {key}")
    for row in datasets:
        for key in ("id", "family", "split", "domain", "priority", "status"):
            if row.get(key) in (None, ""):
                raise SystemExit(f"dataset {row.get('id', '<missing>')} missing {key}")


def csv(values: list[str]) -> str:
    return ",".join(values)


def status_matrix(matrix: dict[str, Any]) -> str:
    systems = [matrix["baseline"], *matrix["competitors"]]
    header = ["Dataset", *[system["id"] for system in systems]]
    lines = [
        "| " + " | ".join(header) + " |",
        "|---" * len(header) + "|",
    ]
    for dataset in matrix["datasets"]:
        row = [f"`{dataset['id']}`"]
        for system in systems:
            if system["id"] == "ragrep":
                row.append(str(dataset["status"]))
            else:
                row.append("planned")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def systems_table(matrix: dict[str, Any]) -> str:
    rows = [matrix["baseline"], *matrix["competitors"]]
    lines = [
        "| System | Lane | Category | Status | Adapter | Source |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['id']}` | {row['lane']} | {row['category']} | {row['status']} | `{row['adapter']}` | {row['source']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=Path(__file__).with_name("matrix.json"))
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--list", choices=["datasets", "competitors", "systems"])
    parser.add_argument("--dataset-split")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--markdown", choices=["systems", "status"])
    args = parser.parse_args()

    matrix = load(args.matrix)
    validate(matrix)

    if args.dataset_split:
        print(dataset_by_id(matrix, args.dataset_split)["split"])
    elif args.list:
        if args.list == "datasets":
            values = ids(matrix["datasets"])
        elif args.list == "competitors":
            values = ids(matrix["competitors"])
        else:
            values = [matrix["baseline"]["id"], *ids(matrix["competitors"])]
        print(csv(values) if args.csv else "\n".join(values))
    elif args.markdown == "systems":
        print(systems_table(matrix), end="")
    elif args.markdown == "status":
        print(status_matrix(matrix), end="")
    elif args.validate:
        print("ok")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
