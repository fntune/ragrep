"""Shared adapter feature-mode metadata helpers."""

import argparse
import json
from pathlib import Path
from typing import Any

ALLOWED_MODES = {"vector", "vector_filtered", "vector_batch", "vector_filtered_batch"}


def parse_modes(raw: str) -> list[str]:
    modes = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    unknown = sorted(set(modes) - ALLOWED_MODES)
    if unknown:
        raise ValueError(f"unsupported adapter modes: {', '.join(unknown)}")
    out: list[str] = []
    seen: set[str] = set()
    for mode in modes:
        if mode not in seen:
            out.append(mode)
            seen.add(mode)
    return out


def unsupported(system: str, mode: str) -> dict[str, str]:
    return {
        "mode": mode,
        "status": "unsupported",
        "reason": f"{system} adapter did not emit native {mode} support",
    }


def update_case(path: Path, requested: list[str], raw_filter: str, batch_size: int) -> None:
    if not path.exists():
        return
    meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    meta["requested_modes"] = requested
    meta.setdefault("filter", raw_filter)
    meta.setdefault("batch_size", batch_size)
    if meta.get("status") != "complete":
        path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    emitted = set(meta.get("quality_modes") or []) | set(meta.get("load_modes") or [])
    native = set(meta.get("native_modes") or emitted)
    missing = [mode for mode in requested if mode not in emitted]
    existing = list(meta.get("unsupported_modes") or [])
    existing_keys = {(item.get("mode"), item.get("status"), item.get("reason")) for item in existing}
    system = str(meta.get("system") or path.parent.name)
    for mode in missing:
        item = unsupported(system, mode)
        key = (item["mode"], item["status"], item["reason"])
        if key not in existing_keys:
            existing.append(item)
            existing_keys.add(key)
    meta["native_modes"] = sorted(native)
    meta["unsupported_modes"] = existing
    path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--requested", default="vector")
    parser.add_argument("--filter", default="")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    update_case(args.case, parse_modes(args.requested), args.filter, args.batch_size)


if __name__ == "__main__":
    main()
