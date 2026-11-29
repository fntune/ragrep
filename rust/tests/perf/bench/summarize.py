#!/usr/bin/env python
"""Summarize standard benchmark outputs."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.lanes import LANE_TITLES, lane_for
from lib.metrics import k6_load_row, read_json, stage_rows_from_paths

EMBED_RE = re.compile(r"embed complete: .*?(?:in |elapsed=)([0-9.]+)s")


def embed_duration(case_dir: Path) -> float | None:
    try:
        lines = (case_dir / "ingest.log").read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return None
    out = None
    for line in lines:
        if match := EMBED_RE.search(line):
            out = float(match.group(1))
    return out


def format_seconds(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.1f}s"


def format_embed_time(case_dir: Path, meta: dict[str, Any]) -> str:
    value = embed_duration(case_dir)
    if value is not None:
        return format_seconds(value)
    if meta.get("shared_embed_cache_seeded"):
        return "0.0s (shared cache)"
    return "unknown"


def stage_rows(case_dir: Path) -> list[dict[str, Any]]:
    before_path = case_dir / "metrics_after_cache_warm.prom"
    if not before_path.exists():
        before_path = case_dir / "metrics_before.prom"
    return stage_rows_from_paths(before_path, case_dir / "metrics_after.prom")


def quality_row(case_dir: Path, mode: str) -> dict[str, Any]:
    return read_json(case_dir / f"quality-{mode}.json").get("metrics", {})


def system_dirs(case_dir: Path) -> list[Path]:
    systems = case_dir / "systems"
    if not systems.is_dir():
        return []
    return sorted(p for p in systems.iterdir() if p.is_dir() and (p / "case.json").exists())


def system_quality_row(system_dir: Path, mode: str) -> dict[str, Any]:
    return read_json(system_dir / f"quality-{mode}.json").get("metrics", {})


def ragrep_cache_state(meta: dict[str, Any]) -> str:
    raw = str(meta.get("ragrep_load_cache", "quality"))
    if raw == "warm":
        return "all_benchmark_queries_warmed"
    if raw == "disabled":
        return "disabled"
    return "quality_may_warm"


def ragrep_latency_scope(meta: dict[str, Any]) -> str:
    if meta.get("latency_scope"):
        return str(meta["latency_scope"])
    if meta.get("ragrep_load_cache") == "disabled":
        return "provider_included"
    return "retrieval_only"


def ragrep_query_source(meta: dict[str, Any]) -> str:
    return str(meta.get("query_source") or f"ragrep_cache:{meta.get('ragrep_load_cache', 'quality')}")


def adapter_query_source(meta: dict[str, Any]) -> str:
    return str(meta.get("query_source") or "query_vectors.jsonl")


def adapter_cache_state(meta: dict[str, Any]) -> str:
    return str(meta.get("cache_state") or "precomputed_query_vectors")


def read_jsonl_manifest(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("kind") == "manifest":
                    return row
                break
    except FileNotFoundError:
        pass
    return {}


def case_provider_model(case_dir: Path, meta: dict[str, Any]) -> str:
    if meta.get("provider_model"):
        return str(meta["provider_model"])
    manifest = read_jsonl_manifest(case_dir / "bundle" / "query_vectors.jsonl")
    if manifest.get("model"):
        return str(manifest["model"])
    return str(meta.get("model_name") or "unknown")


def case_provider_dim(case_dir: Path, meta: dict[str, Any]) -> str:
    if meta.get("provider_dim"):
        return str(meta["provider_dim"])
    manifest = read_jsonl_manifest(case_dir / "bundle" / "query_vectors.jsonl")
    if manifest.get("dim"):
        return str(manifest["dim"])
    for system_dir in system_dirs(case_dir):
        system_meta = read_json(system_dir / "case.json")
        if system_meta.get("provider_dim"):
            return str(system_meta["provider_dim"])
        if system_meta.get("dim"):
            return str(system_meta["dim"])
    if meta.get("runtime_dim"):
        return str(meta["runtime_dim"])
    return "native"


def append_quality_line(
    lines: list[str], case: str, lane: str, system: str, mode: str, row: dict[str, Any]
) -> None:
    lines.append(
        "| {case} | {lane} | {system} | {mode} | {queries} | {errors} | {s5:.4f} | {p5:.4f} | {p10:.4f} | {p100:.4f} | {r10:.4f} | {r100:.4f} | {mrr:.4f} | {ndcg:.4f} | {mapv:.4f} | {p95:.2f} | {p99:.2f} |".format(
            case=case,
            lane=lane,
            system=system,
            mode=mode,
            queries=row.get("queries", 0),
            errors=row.get("errors", 0),
            s5=row.get("success@5", 0.0),
            p5=row.get("precision@5", 0.0),
            p10=row.get("precision@10", 0.0),
            p100=row.get("precision@100", 0.0),
            r10=row.get("recall@10", 0.0),
            r100=row.get("recall@100", 0.0),
            mrr=row.get("mrr@10", 0.0),
            ndcg=row.get("ndcg@10", 0.0),
            mapv=row.get("map@100", 0.0),
            p95=row.get("latency_p95_ms", 0.0),
            p99=row.get("latency_p99_ms", 0.0),
        )
    )


def append_load_line(
    lines: list[str],
    case: str,
    system: str,
    latency_scope: str,
    query_source: str,
    provider_model: str,
    provider_dim: str,
    cache_state: str,
    row: dict[str, Any],
    ragrep_semantic_p95: float | None,
) -> None:
    delta = ""
    if ragrep_semantic_p95 is not None:
        delta = f"{row['p95'] - ragrep_semantic_p95:+.2f}"
    lines.append(
        "| {case} | {system} | {mode} | {status} | {latency_scope} | {query_source} | {provider_model} | {provider_dim} | {cache_state} | {rps:.2f} | {p50:.2f} | {p95:.2f} | {delta} | {p99:.2f} | {failed:.4f} |".format(
            case=case,
            system=system,
            latency_scope=latency_scope,
            query_source=query_source,
            provider_model=provider_model,
            provider_dim=provider_dim,
            cache_state=cache_state,
            delta=delta,
            **row,
        )
    )


def ragrep_system_label(meta: dict[str, Any]) -> str:
    dense_kind = meta.get("dense_kind")
    return f"ragrep-{dense_kind}" if dense_kind else "ragrep"


def load_entries(case_dir: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    meta = read_json(case_dir / "case.json")
    if "ragrep" in meta.get("systems", ["ragrep"]):
        system = ragrep_system_label(meta)
        for mode in meta.get("load_modes", []):
            entries.append(
                {
                    "lane": lane_for(system, meta),
                    "system": system,
                    "mode": mode,
                    "latency_scope": ragrep_latency_scope(meta),
                    "query_source": ragrep_query_source(meta),
                    "provider_model": case_provider_model(case_dir, meta),
                    "provider_dim": case_provider_dim(case_dir, meta),
                    "cache_state": str(meta.get("cache_state") or ragrep_cache_state(meta)),
                    "row": k6_load_row(case_dir / f"load-{mode}.json", mode),
                }
            )
    for system_dir in system_dirs(case_dir):
        system_meta = read_json(system_dir / "case.json")
        if system_meta.get("status") != "complete":
            continue
        system = str(system_meta.get("system", system_dir.name))
        for mode in system_meta.get("load_modes", []):
            entries.append(
                {
                    "lane": lane_for(system, system_meta),
                    "system": system,
                    "mode": mode,
                    "latency_scope": str(system_meta.get("latency_scope") or "retrieval_only"),
                    "query_source": adapter_query_source(system_meta),
                    "provider_model": str(system_meta.get("provider_model") or system_meta.get("model") or "unknown"),
                    "provider_dim": str(system_meta.get("provider_dim") or system_meta.get("dim") or "unknown"),
                    "cache_state": adapter_cache_state(system_meta),
                    "row": k6_load_row(system_dir / f"load-{mode}.json", mode),
                }
            )
    return entries


def ragrep_semantic_p95(entries: list[dict[str, Any]]) -> float | None:
    for entry in entries:
        if entry["system"].startswith("ragrep") and entry["mode"] == "semantic":
            return float(entry["row"]["p95"])
    return None


def discover_root(run_dir: Path) -> Path:
    if any(
        p.is_dir() and ((p / "case.json").exists() or (p / "status.txt").exists())
        for p in run_dir.iterdir()
    ):
        return run_dir
    compacted = run_dir / "reports" / "cases"
    return compacted if compacted.is_dir() else run_dir


def render(run_dir: Path) -> str:
    root = discover_root(run_dir)
    cases = sorted(p for p in root.iterdir() if p.is_dir() and (p / "case.json").exists())
    incomplete = sorted(p for p in root.iterdir() if p.is_dir() and (p / "status.txt").exists() and not (p / "case.json").exists())
    lines = ["# Standard Retrieval Benchmark", "", f"- Run directory: `{run_dir}`", ""]
    if not cases:
        lines.append("No completed cases found.")
        return "\n".join(lines) + "\n"

    first = read_json(cases[0] / "case.json")
    lines.extend(
        [
            f"- Commit: `{first.get('commit', 'unknown')}`",
            f"- Branch: `{first.get('branch', 'unknown')}`",
            f"- Command: `{first.get('command', 'unknown')}`",
            "",
            "## Retrieval Quality",
            "",
            "| Case | Lane | System | Mode | Queries | Errors | Success@5 | Precision@5 | Precision@10 | Precision@100 | Recall@10 | Recall@100 | MRR@10 | nDCG@10 | MAP@100 | p95 ms | p99 ms |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case_dir in cases:
        meta = read_json(case_dir / "case.json")
        if "ragrep" in meta.get("systems", ["ragrep"]):
            system = ragrep_system_label(meta)
            for mode in meta.get("eval_modes", []):
                row = quality_row(case_dir, mode)
                if not row:
                    continue
                append_quality_line(lines, case_dir.name, lane_for(system, meta), system, mode, row)
        for system_dir in system_dirs(case_dir):
            system_meta = read_json(system_dir / "case.json")
            if system_meta.get("status") != "complete":
                continue
            for mode in system_meta.get("quality_modes", []):
                row = system_quality_row(system_dir, mode)
                if row:
                    system = str(system_meta.get("system", system_dir.name))
                    append_quality_line(
                        lines,
                        case_dir.name,
                        lane_for(system, system_meta),
                        system,
                        mode,
                        row,
                    )

    lines.extend(
        [
            "",
            "## Load By Lane",
            "",
        ]
    )
    entries_by_case = {case_dir.name: load_entries(case_dir) for case_dir in cases}
    baselines = {case: ragrep_semantic_p95(entries) for case, entries in entries_by_case.items()}
    for lane_id, title in LANE_TITLES:
        lines.extend(
            [
                f"### {title}",
                "",
                "| Case | System | Mode | Load Status | Latency Scope | Query Source | Provider Model | Provider Dim | Cache State | RPS | p50 ms | p95 ms | Delta vs ragrep semantic p95 ms | p99 ms | Error rate |",
                "|---|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        wrote_lane = False
        for case, entries in entries_by_case.items():
            for entry in entries:
                if entry["lane"] != lane_id:
                    continue
                append_load_line(
                    lines,
                    case,
                    entry["system"],
                    entry["latency_scope"],
                    entry["query_source"],
                    entry["provider_model"],
                    entry["provider_dim"],
                    entry["cache_state"],
                    entry["row"],
                    baselines[case],
                )
                wrote_lane = True
        if not wrote_lane:
            lines.append("| _No completed rows_ |  |  |  |  |  |  |  |  |  |  |  |  |  |  |")
        lines.append("")

    stage_entries = [(case_dir.name, row) for case_dir in cases for row in stage_rows(case_dir)]
    if stage_entries:
        lines.extend(
            [
                "## Ragrep Stage Timing",
                "",
                "| Case | Scenario | Mode | Stage | Samples | p50 ms | p95 ms | p99 ms |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for case, row in stage_entries:
            lines.append(
                "| {case} | all | {mode} | {stage} | {samples:.0f} | {p50:.2f} | {p95:.2f} | {p99:.2f} |".format(
                    case=case,
                    **row,
                )
            )
        lines.append("")

    lines.extend(["", "## Cases", ""])
    for case_dir in cases:
        meta = read_json(case_dir / "case.json")
        ready = read_json(case_dir / "ready.json")
        sampling = meta.get("sampling_policy") or {}
        lines.extend(
            [
                f"### {case_dir.name}",
                "",
                f"- Dataset: `{meta.get('dataset')}`",
                f"- Split: `{meta.get('split')}`",
                f"- Dense kind: `{meta.get('dense_kind')}`",
                f"- HNSW ef construction: `{meta.get('hnsw_ef_construction') or 'default'}`",
                f"- HNSW ef search: `{meta.get('hnsw_ef_search') or 'default'}`",
                f"- HNSW exact candidate limit: `{meta.get('hnsw_exact_candidate_limit') or 'unset'}`",
                f"- Documents: `{meta.get('documents')}`",
                f"- Chunks: `{meta.get('chunks')}`",
                f"- Queries: `{meta.get('queries')}`",
                f"- Qrels: `{meta.get('qrels')}`",
                f"- Sampling policy: `{sampling.get('name', 'unknown')}`",
                f"- Qrel-positive docs included: `{sampling.get('qrel_positive_docs_for_sampled_queries_included', 'unknown')}`",
                f"- Selected relevant docs: `{sampling.get('selected_relevant_docs', 'unknown')}`",
                f"- Selected filler docs: `{sampling.get('selected_filler_docs', 'unknown')}`",
                f"- Ingest time: `{meta.get('ingest_seconds')}s`",
                f"- Embed time: `{format_embed_time(case_dir, meta)}`",
                f"- Index size: `{meta.get('index_size_mib', 'unknown')} MiB`",
                f"- Embedding mode: `{meta.get('embedding_mode')}`",
                f"- Model: `{meta.get('model_name')}`",
                f"- Runtime dim: `{meta.get('runtime_dim') or 'native'}`",
                f"- Dim expansion: `{meta.get('dim_expansion') or 'none'}`",
                f"- Lane: `{meta.get('lane', 'product')}`",
                f"- Latency scope: `{ragrep_latency_scope(meta)}`",
                f"- Query source: `{ragrep_query_source(meta)}`",
                f"- Provider model: `{case_provider_model(case_dir, meta)}`",
                f"- Provider dim: `{case_provider_dim(case_dir, meta)}`",
                f"- Cache state: `{meta.get('cache_state') or ragrep_cache_state(meta)}`",
                f"- Shared embed cache key: `{meta.get('shared_embed_cache_key', 'unknown')}`",
                f"- Shared embed cache seeded: `{meta.get('shared_embed_cache_seeded', 'unknown')}`",
                f"- Shared embed cache files: `{meta.get('shared_embed_cache_files_before', 'unknown')} -> {meta.get('shared_embed_cache_files_after', 'unknown')}`",
                f"- Shared embed cache dir: `{meta.get('shared_embed_cache_dir', 'unknown')}`",
                f"- Ragrep load cache: `{meta.get('ragrep_load_cache', 'quality')}`",
                f"- Benchmark filter: `{meta.get('filter', 'none')}`",
                f"- Batch legs: `{meta.get('batch_legs', 'none')}`",
                f"- Systems: `{', '.join(meta.get('systems', ['ragrep']))}`",
                f"- Provider/model: `{ready.get('provider', 'unknown')}/{ready.get('model', 'unknown')}`",
                f"- Generation: `{ready.get('generation', 'unknown')}`",
                f"- Config: `{meta.get('config')}`",
                "",
            ]
        )
        for system_dir in system_dirs(case_dir):
            system_meta = read_json(system_dir / "case.json")
            status = system_meta.get("status", "unknown")
            detail = system_meta.get("collection") or system_meta.get("error", "")
            execution = system_meta.get("execution")
            if execution:
                detail = f"{detail} ({execution})".strip()
            lines.append(f"- Adapter `{system_dir.name}`: `{status}` {detail}".rstrip())
            unsupported = system_meta.get("unsupported_modes") or []
            if unsupported:
                rendered = ", ".join(
                    f"{item.get('mode')}={item.get('status')}:{item.get('reason')}"
                    for item in unsupported
                )
                lines.append(f"  - Unsupported/skipped modes: `{rendered}`")
        if system_dirs(case_dir):
            lines.append("")
    if incomplete:
        lines.extend(["## Incomplete Cases", ""])
        for case_dir in incomplete:
            status = (case_dir / "status.txt").read_text(encoding="utf-8").strip()
            prepared = read_json(case_dir / "prepared.json")
            lines.extend(
                [
                    f"- `{case_dir.name}` stopped during `{status}`"
                    + (
                        f" after preparing `{prepared.get('documents')}` documents and `{prepared.get('queries')}` queries."
                        if prepared
                        else "."
                    )
                ]
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    (args.run_dir / "summary.md").write_text(render(args.run_dir), encoding="utf-8")


if __name__ == "__main__":
    main()
