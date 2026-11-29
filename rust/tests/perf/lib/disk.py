"""Disk usage summaries for load and benchmark harness artifacts."""

import argparse
import json
import os
from pathlib import Path
from typing import Any


def dir_size_mib(path: Path | None) -> float | None:
    if path is None or not path.exists():
        return None
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return round(total / 1024 / 1024, 2)


def path_size(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "bytes": 0,
            "mib": 0.0,
            "files": 0,
        }
    total = 0
    files = 0
    if path.is_file():
        total = path.stat().st_size
        files = 1
    else:
        for root, _dirs, names in os.walk(path):
            for name in names:
                item = Path(root) / name
                try:
                    stat = item.stat()
                except OSError:
                    continue
                total += stat.st_size
                files += 1
    return {
        "path": str(path),
        "exists": True,
        "bytes": total,
        "mib": total / 1024.0 / 1024.0,
        "files": files,
    }


def parse_labeled_path(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"path must be label=path (got {raw!r})")
    label, value = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"path label must not be empty (got {raw!r})")
    return label, Path(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--path", action="append", default=[])
    args = parser.parse_args()

    paths = {label: path_size(path) for label, path in (parse_labeled_path(raw) for raw in args.path)}
    data = {
        "paths": paths,
        "total_bytes": sum(int(item["bytes"]) for item in paths.values()),
        "total_mib": sum(float(item["mib"]) for item in paths.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
