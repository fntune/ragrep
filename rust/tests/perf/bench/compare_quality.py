#!/usr/bin/env python
"""Compare retrieval-quality metrics between benchmark runs."""

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.metrics import read_json

QUALITY_METRICS = [
    ("success@5", 4),
    ("recall@5", 4),
    ("recall@10", 4),
    ("mrr@10", 4),
    ("ndcg@10", 4),
    ("latency_p95_ms", 2),
    ("errors", 0),
]


def split_csv(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {part.strip() for part in raw.replace(",", " ").split() if part.strip()}


def case_dirs(run_dir: Path) -> list[Path]:
    cases = sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "case.json").exists())
    if cases:
        return cases
    compacted = run_dir / "reports" / "cases"
    if compacted.is_dir():
        return sorted(p for p in compacted.iterdir() if p.is_dir() and (p / "case.json").exists())
    return []


def metrics(path: Path) -> dict[str, Any]:
    return read_json(path).get("metrics", {})


def row_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["dataset"]),
        str(row["backend"]),
        str(row["system"]),
        str(row["mode"]),
    )


def collect_rows(run_dir: Path, systems: set[str], modes: set[str]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    rows: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for case_dir in case_dirs(run_dir):
        meta = read_json(case_dir / "case.json")
        base = {
            "run": run_dir.name,
            "case": case_dir.name,
            "dataset": meta.get("dataset"),
            "backend": meta.get("dense_kind"),
            "model": meta.get("model_name"),
            "embedding_mode": meta.get("embedding_mode"),
            "documents": meta.get("documents"),
            "queries": meta.get("queries"),
            "qrels": meta.get("qrels"),
            "commit": meta.get("commit"),
        }
        if not systems or "ragrep" in systems:
            for mode in meta.get("eval_modes", []):
                if modes and mode not in modes:
                    continue
                row = {
                    **base,
                    "system": "ragrep",
                    "mode": mode,
                    "metrics": metrics(case_dir / f"quality-{mode}.json"),
                }
                if row["metrics"]:
                    rows[row_key(row)] = row
        for system_dir in sorted((case_dir / "systems").glob("*")):
            system_meta = read_json(system_dir / "case.json")
            if system_meta.get("status") != "complete":
                continue
            system = str(system_meta.get("system", system_dir.name))
            if systems and system not in systems:
                continue
            for mode in system_meta.get("quality_modes", []):
                if modes and mode not in modes:
                    continue
                row = {
                    **base,
                    "system": system,
                    "mode": mode,
                    "metrics": metrics(system_dir / f"quality-{mode}.json"),
                }
                if row["metrics"]:
                    rows[row_key(row)] = row
    return rows


def fmt_value(value: Any, digits: int) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if digits == 0:
        return str(int(number))
    return f"{number:.{digits}f}"


def fmt_delta(before: Any, after: Any, digits: int) -> str:
    try:
        delta = float(after) - float(before)
    except (TypeError, ValueError):
        return "n/a"
    if digits == 0:
        return f"{int(delta):+d}"
    return f"{delta:+.{digits}f}"


def fmt_pair(before: Any, after: Any, digits: int) -> str:
    return f"{fmt_value(before, digits)} -> {fmt_value(after, digits)} ({fmt_delta(before, after, digits)})"


def sample_mismatches(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    for field in ["documents", "queries", "qrels"]:
        if before.get(field) != after.get(field):
            notes.append(f"{field}:{before.get(field)}!={after.get(field)}")
    return notes


def compare_notes(before: dict[str, Any], after: dict[str, Any]) -> str:
    return ", ".join(sample_mismatches(before, after))


def append_run_delta(
    lines: list[str],
    baseline_label: str,
    candidate_label: str,
    baseline_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    candidate_rows: dict[tuple[str, str, str, str], dict[str, Any]],
) -> None:
    common = sorted(set(baseline_rows) & set(candidate_rows))
    lines.extend(
        [
            "## Run Delta",
            "",
            f"- Baseline: `{baseline_label}`",
            f"- Candidate: `{candidate_label}`",
            "- Metric deltas are candidate minus baseline. Higher is better for quality metrics; lower is better for p95 and errors.",
            "",
            "| Dataset | Backend | System | Mode | Baseline model | Candidate model | Success@5 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p95 ms | Errors | Notes |",
            "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    if not common:
        lines.append("| _No matching rows_ |  |  |  |  |  |  |  |  |  |  |  |  |  |")
    for key in common:
        before = baseline_rows[key]
        after = candidate_rows[key]
        before_metrics = before["metrics"]
        after_metrics = after["metrics"]
        values = {
            name: fmt_pair(before_metrics.get(name), after_metrics.get(name), digits)
            for name, digits in QUALITY_METRICS
        }
        lines.append(
            "| {dataset} | {backend} | {system} | {mode} | {before_model} | {after_model} | {success} | {recall5} | {recall10} | {mrr} | {ndcg} | {p95} | {errors} | {notes} |".format(
                dataset=key[0],
                backend=key[1],
                system=key[2],
                mode=key[3],
                before_model=before.get("model"),
                after_model=after.get("model"),
                success=values["success@5"],
                recall5=values["recall@5"],
                recall10=values["recall@10"],
                mrr=values["mrr@10"],
                ndcg=values["ndcg@10"],
                p95=values["latency_p95_ms"],
                errors=values["errors"],
                notes=compare_notes(before, after),
            )
        )
    missing_candidate = sorted(set(baseline_rows) - set(candidate_rows))
    missing_baseline = sorted(set(candidate_rows) - set(baseline_rows))
    if missing_candidate or missing_baseline:
        lines.extend(["", "### Unmatched Rows", ""])
        for key in missing_candidate:
            lines.append(f"- Missing from candidate: `{key[0]}/{key[1]}/{key[2]}/{key[3]}`")
        for key in missing_baseline:
            lines.append(f"- Missing from baseline: `{key[0]}/{key[1]}/{key[2]}/{key[3]}`")
    lines.append("")


def validation_errors(
    baseline_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    candidate_rows: dict[tuple[str, str, str, str], dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    missing_candidate = sorted(set(baseline_rows) - set(candidate_rows))
    missing_baseline = sorted(set(candidate_rows) - set(baseline_rows))
    for key in missing_candidate:
        errors.append(f"missing from candidate: {key[0]}/{key[1]}/{key[2]}/{key[3]}")
    for key in missing_baseline:
        errors.append(f"missing from baseline: {key[0]}/{key[1]}/{key[2]}/{key[3]}")
    for key in sorted(set(baseline_rows) & set(candidate_rows)):
        mismatches = sample_mismatches(baseline_rows[key], candidate_rows[key])
        for mismatch in mismatches:
            errors.append(f"sample mismatch for {key[0]}/{key[1]}/{key[2]}/{key[3]}: {mismatch}")
    return errors


def backend_deltas(rows: dict[tuple[str, str, str, str], dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    by_key: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for row in rows.values():
        key = (str(row["dataset"]), str(row["system"]), str(row["mode"]))
        by_key.setdefault(key, {})[str(row["backend"])] = row
    for variants in by_key.values():
        if "flat" in variants and "hnsw" in variants:
            pairs.append((variants["flat"], variants["hnsw"]))
    return pairs


def append_backend_delta(lines: list[str], label: str, rows: dict[tuple[str, str, str, str], dict[str, Any]]) -> None:
    pairs = backend_deltas(rows)
    lines.extend(
        [
            f"## Flat To HNSW Delta: {label}",
            "",
            "- Metric deltas are HNSW minus Flat for the same dataset, system, mode, and run.",
            "",
            "| Dataset | System | Mode | Model | Success@5 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p95 ms | Errors | Notes |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    if not pairs:
        lines.append("| _No flat/hnsw pairs_ |  |  |  |  |  |  |  |  |  |  |  |")
    for flat, hnsw in pairs:
        flat_metrics = flat["metrics"]
        hnsw_metrics = hnsw["metrics"]
        values = {
            name: fmt_pair(flat_metrics.get(name), hnsw_metrics.get(name), digits)
            for name, digits in QUALITY_METRICS
        }
        lines.append(
            "| {dataset} | {system} | {mode} | {model} | {success} | {recall5} | {recall10} | {mrr} | {ndcg} | {p95} | {errors} | {notes} |".format(
                dataset=flat.get("dataset"),
                system=flat.get("system"),
                mode=flat.get("mode"),
                model=flat.get("model"),
                success=values["success@5"],
                recall5=values["recall@5"],
                recall10=values["recall@10"],
                mrr=values["mrr@10"],
                ndcg=values["ndcg@10"],
                p95=values["latency_p95_ms"],
                errors=values["errors"],
                notes=compare_notes(flat, hnsw),
            )
        )
    lines.append("")


def render(args: argparse.Namespace) -> str:
    systems = split_csv(args.systems)
    modes = split_csv(args.modes)
    baseline_rows = collect_rows(args.baseline, systems, modes)
    candidate_rows = collect_rows(args.candidate, systems, modes)
    baseline_label = args.baseline_label or args.baseline.name
    candidate_label = args.candidate_label or args.candidate.name
    lines = [
        "# Retrieval Quality Comparison",
        "",
        f"- Baseline run: `{args.baseline}`",
        f"- Candidate run: `{args.candidate}`",
        f"- Systems filter: `{args.systems or 'all'}`",
        f"- Modes filter: `{args.modes or 'all'}`",
        "",
    ]
    append_run_delta(lines, baseline_label, candidate_label, baseline_rows, candidate_rows)
    append_backend_delta(lines, baseline_label, baseline_rows)
    append_backend_delta(lines, candidate_label, candidate_rows)
    if args.require_matched_samples:
        errors = validation_errors(baseline_rows, candidate_rows)
        lines.extend(["## Strict Validation", ""])
        if errors:
            lines.append("Failed:")
            lines.extend(f"- {error}" for error in errors)
        else:
            lines.append("Passed: every compared row has matching documents, queries, qrels, and row coverage.")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-label")
    parser.add_argument("--candidate-label")
    parser.add_argument("--systems", help="Comma-separated system filter, such as ragrep,qdrant")
    parser.add_argument("--modes", help="Comma-separated mode filter, such as semantic,hybrid")
    parser.add_argument("--out", type=Path, help="Write Markdown report to this path instead of stdout")
    parser.add_argument(
        "--require-matched-samples",
        action="store_true",
        help="Exit nonzero when rows are missing or compared rows have different document/query/qrel counts.",
    )
    args = parser.parse_args()
    text = render(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.require_matched_samples:
        baseline_rows = collect_rows(args.baseline, split_csv(args.systems), split_csv(args.modes))
        candidate_rows = collect_rows(args.candidate, split_csv(args.systems), split_csv(args.modes))
        if validation_errors(baseline_rows, candidate_rows):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
