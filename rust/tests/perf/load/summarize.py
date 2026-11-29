#!/usr/bin/env python
"""Summarize k6 load outputs into a markdown report and a machine-readable scoreboard."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.lanes import lane_for
from lib.metrics import (
    k6_load_row,
    metric_value,
    read_json,
    reject_sources,
    rejects,
    stage_rows_from_paths,
)

INGEST_RE = re.compile(r"Ingestion complete: .* in ([0-9.]+)s")
EMBED_RE = re.compile(r"embed complete: .*?(?:in |elapsed=)([0-9.]+)s")
HNSW_BUILD_RE = re.compile(r"hnsw build complete: .* elapsed=([0-9.]+)s")


def scenario_row(case_dir: Path, scenario: str) -> dict[str, Any]:
    data = read_json(case_dir / f"{scenario}.json")
    metrics = data.get("metrics", {})
    duration = metrics.get("http_req_duration", {})
    status = (case_dir / f"{scenario}.status").read_text(encoding="utf-8").strip() if (case_dir / f"{scenario}.status").exists() else "missing"
    return {
        "scenario": scenario,
        "status": status,
        "rps": metric_value(metrics, "http_reqs", "rate"),
        "p50": float(duration.get("p(50)", duration.get("med", 0.0)) or 0.0),
        "p95": float(duration.get("p(95)", 0.0) or 0.0),
        "p99": float(duration.get("p(99)", 0.0) or 0.0),
        "failed": metric_value(metrics, "http_req_failed", "value"),
        "dropped": metric_value(metrics, "dropped_iterations", "count"),
    }


def reject_delta(case_dir: Path, scenario: str | None = None) -> dict[str, float]:
    if scenario:
        before_path = case_dir / f"metrics_before_{scenario}.prom"
        after_path = case_dir / f"metrics_after_{scenario}.prom"
        if not before_path.exists() or not after_path.exists():
            before_path = case_dir / "metrics_before.prom"
            after_path = case_dir / "metrics_after.prom"
    else:
        before_path = case_dir / "metrics_before.prom"
        after_path = case_dir / "metrics_after.prom"
    before = rejects(before_path)
    after = rejects(after_path)
    keys = sorted(set(before) | set(after))
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in keys}


def reject_source_delta(case_dir: Path, scenario: str | None = None) -> dict[tuple[str, str], float]:
    if scenario:
        before_path = case_dir / f"metrics_before_{scenario}.prom"
        after_path = case_dir / f"metrics_after_{scenario}.prom"
        if not before_path.exists() or not after_path.exists():
            before_path = case_dir / "metrics_before.prom"
            after_path = case_dir / "metrics_after.prom"
    else:
        before_path = case_dir / "metrics_before.prom"
        after_path = case_dir / "metrics_after.prom"
    before = reject_sources(before_path)
    after = reject_sources(after_path)
    keys = sorted(set(before) | set(after))
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in keys}


def stage_rows(case_dir: Path, scenario: str | None = None) -> list[dict[str, Any]]:
    if scenario:
        before_path = case_dir / f"metrics_before_{scenario}.prom"
        after_path = case_dir / f"metrics_after_{scenario}.prom"
        if not before_path.exists() or not after_path.exists():
            return []
    else:
        before_path = case_dir / "metrics_before.prom"
        after_path = case_dir / "metrics_after.prom"
    return stage_rows_from_paths(before_path, after_path)


def ingest_durations(case_dir: Path) -> dict[str, float | None]:
    log = case_dir / "ingest.log"
    if not log.exists():
        return {"ingest_seconds": None, "embed_seconds": None, "hnsw_build_seconds": None}
    ingest_seconds = None
    embed_seconds = None
    hnsw_build_seconds = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if match := INGEST_RE.search(line):
            ingest_seconds = float(match.group(1))
        if match := EMBED_RE.search(line):
            embed_seconds = float(match.group(1))
        if match := HNSW_BUILD_RE.search(line):
            hnsw_build_seconds = float(match.group(1))
    return {
        "ingest_seconds": ingest_seconds,
        "embed_seconds": embed_seconds,
        "hnsw_build_seconds": hnsw_build_seconds,
    }


def memory_summary(case_dir: Path, label: str) -> dict[str, Any]:
    return read_json(case_dir / f"memory_{label}.json")


def adapter_memory_summary(system_dir: Path) -> dict[str, Any]:
    return read_json(system_dir / "memory_summary.json")


def disk_summary(case_dir: Path) -> dict[str, Any]:
    return read_json(case_dir / "disk.json")


def disk_mib(case_dir: Path, label: str) -> float:
    data = disk_summary(case_dir)
    paths = data.get("paths", {}) if isinstance(data, dict) else {}
    item = paths.get(label, {}) if isinstance(paths, dict) else {}
    return float(item.get("mib") or 0.0)


def ready_seconds(case_dir: Path) -> float | None:
    data = read_json(case_dir / "ready_timing.json")
    value = data.get("time_to_ready_seconds")
    return float(value) if value is not None else None


def fmt_ms(value: float) -> str:
    return f"{value:.2f}"


def fmt_rate(value: float) -> str:
    return f"{value:.2f}"


def fmt_seconds(value: float | None) -> str:
    return f"{value:.1f}s" if value is not None else "n/a"


def fmt_mib(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "n/a"


def memory_value(summary: dict[str, Any], key: str) -> float | None:
    if not summary:
        return None
    if summary.get("status") == "unavailable":
        return None
    value = summary.get(key)
    return float(value) if value is not None else None


def signal_text(row: dict[str, Any], reject_counts: dict[str, float]) -> str:
    signals: list[str] = []
    if row["status"] != "ok":
        signals.append(f"k6_{row['status']}")
    if row["failed"]:
        signals.append("http_failed")
    if row["dropped"]:
        signals.append("dropped_iterations")
    if any(value for value in reject_counts.values()):
        signals.append("ragrep_rejects")
    return ", ".join(signals) if signals else "ok"


def discover_cases(run_dir: Path) -> list[Path]:
    cases = sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "case.json").exists())
    if cases:
        return cases
    compacted = run_dir / "reports" / "cases"
    if compacted.is_dir():
        return sorted(p for p in compacted.iterdir() if p.is_dir() and (p / "case.json").exists())
    return []


def system_dirs(case_dir: Path) -> list[Path]:
    systems_dir = case_dir / "systems"
    if not systems_dir.exists():
        return []
    return sorted(p for p in systems_dir.iterdir() if p.is_dir() and (p / "case.json").exists())


def unsupported_text(meta: dict[str, Any]) -> str:
    items = meta.get("unsupported_modes") or []
    if not items:
        return ""
    modes = [str(item.get("mode", "")) for item in items if item.get("mode")]
    return ", ".join(modes)


def render(run_dir: Path) -> str:
    cases = discover_cases(run_dir)
    lines: list[str] = [
        "# Ragrep Load Run",
        "",
        f"- Run directory: `{run_dir}`",
    ]
    if not cases:
        lines.extend(["", "No completed cases found."])
        return "\n".join(lines) + "\n"

    first = read_json(cases[0] / "case.json")
    lines.extend(
        [
            f"- Commit: `{first.get('commit', 'unknown')}`",
            f"- Branch: `{first.get('branch', 'unknown')}`",
            f"- Machine: `{first.get('machine', 'unknown')}`",
            f"- Command: `{first.get('command', 'unknown')}`",
            "",
            "## Case Outcomes",
            "",
            "| Case | Status | Failure stage | Failure reason | Chunks | Dense | Embedding | Runtime dim |",
            "|---|---|---|---|---:|---|---|---:|",
        ]
    )
    for case_dir in cases:
        meta = read_json(case_dir / "case.json")
        lines.append(
            "| {case} | {status} | {stage} | {reason} | {chunks} | {dense} | {embedding} | {dim} |".format(
                case=case_dir.name,
                status=meta.get("status", "complete"),
                stage=meta.get("failure_stage") or "none",
                reason=meta.get("failure_reason") or "none",
                chunks=meta.get("chunks", 0),
                dense=meta.get("dense_kind", "unknown"),
                embedding=meta.get("embedding_mode", "unknown"),
                dim=meta.get("runtime_dim") or 0,
            )
        )
    lines.extend(
        [
            "",
            "## Operational Timing And Footprint",
            "",
            "| Case | Ingest s | Embed s | HNSW build s | Time to ready s | Index MiB | Bundle MiB | Case MiB | Ingest peak RSS MiB | Server peak RSS MiB | Idle RSS MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case_dir in cases:
        durations = ingest_durations(case_dir)
        ingest_memory = memory_summary(case_dir, "ingest")
        server_memory = memory_summary(case_dir, "server")
        idle_memory = memory_summary(case_dir, "idle")
        ready = ready_seconds(case_dir)
        lines.append(
            "| {case} | {ingest} | {embed} | {hnsw} | {ready} | {index_mib} | {bundle_mib} | {case_mib} | {ingest_rss} | {server_rss} | {idle_rss} |".format(
                case=case_dir.name,
                ingest=fmt_seconds(durations.get("ingest_seconds")),
                embed=fmt_seconds(durations.get("embed_seconds")),
                hnsw=fmt_seconds(durations.get("hnsw_build_seconds")),
                ready=fmt_seconds(ready),
                index_mib=fmt_mib(disk_mib(case_dir, "index")),
                bundle_mib=fmt_mib(disk_mib(case_dir, "bundle")),
                case_mib=fmt_mib(disk_mib(case_dir, "case")),
                ingest_rss=fmt_mib(memory_value(ingest_memory, "peak_rss_mib")),
                server_rss=fmt_mib(memory_value(server_memory, "peak_rss_mib")),
                idle_rss=fmt_mib(memory_value(idle_memory, "final_rss_mib")),
            )
        )
    completed_cases = [
        case_dir
        for case_dir in cases
        if read_json(case_dir / "case.json").get("status", "complete") == "complete"
    ]
    if completed_cases:
        lines.extend(
            [
                "",
                "| Case | Scenario | Status | Signals | Chunks | Dense | Auth | Rerank | RPS | p50 ms | p95 ms | p99 ms | Error rate | Dropped | Rejects | Reject sources | Peak RSS MiB | p95 RSS MiB | RSS delta MiB |",
                "|---|---|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|",
            ]
        )
    else:
        lines.extend(["", "No completed ragrep scenario results."])
    for case_dir in completed_cases:
        meta = read_json(case_dir / "case.json")
        for scenario in meta.get("scenarios", []):
            deltas = reject_delta(case_dir, scenario)
            reject_text = ", ".join(f"{k}={v:.0f}" for k, v in deltas.items() if v) or "0"
            source_deltas = reject_source_delta(case_dir, scenario)
            reject_source_text = (
                ", ".join(
                    f"{source}/{reason}={count:.0f}"
                    for (source, reason), count in source_deltas.items()
                    if count
                )
                or "0"
            )
            row = scenario_row(case_dir, scenario)
            memory = memory_summary(case_dir, scenario)
            lines.append(
                "| {case} | {scenario} | {status} | {signals} | {chunks} | {dense} | {auth} | {rerank} | {rps} | {p50} | {p95} | {p99} | {failed:.4f} | {dropped:.0f} | {rejects} | {reject_sources} | {peak_rss} | {p95_rss} | {rss_delta} |".format(
                    case=case_dir.name,
                    scenario=row["scenario"],
                    status=row["status"],
                    signals=signal_text(row, deltas),
                    chunks=meta.get("chunks", 0),
                    dense=meta.get("dense_kind", "unknown"),
                    auth=meta.get("auth_mode", "unknown"),
                    rerank=meta.get("rerank_mode", "none"),
                    rps=fmt_rate(row["rps"]),
                    p50=fmt_ms(row["p50"]),
                    p95=fmt_ms(row["p95"]),
                    p99=fmt_ms(row["p99"]),
                    failed=row["failed"],
                    dropped=row["dropped"],
                    rejects=reject_text,
                    reject_sources=reject_source_text,
                    peak_rss=fmt_mib(memory_value(memory, "peak_rss_mib")),
                    p95_rss=fmt_mib(memory_value(memory, "p95_rss_mib")),
                    rss_delta=fmt_mib(memory_value(memory, "rss_delta_mib")),
                )
            )

    stage_entries = []
    for case_dir in completed_cases:
        meta = read_json(case_dir / "case.json")
        scenario_entries = [
            (case_dir.name, scenario, row)
            for scenario in meta.get("scenarios", [])
            for row in stage_rows(case_dir, scenario)
        ]
        if scenario_entries:
            stage_entries.extend(scenario_entries)
        else:
            stage_entries.extend((case_dir.name, "all", row) for row in stage_rows(case_dir))
    if stage_entries:
        lines.extend(
            [
                "",
                "## Ragrep Stage Timing",
                "",
                "| Case | Scenario | Mode | Stage | Samples | p50 ms | p95 ms | p99 ms |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for case, scenario, row in stage_entries:
            lines.append(
                "| {case} | {scenario} | {mode} | {stage} | {samples:.0f} | {p50:.2f} | {p95:.2f} | {p99:.2f} |".format(
                    case=case,
                    scenario=scenario,
                    **row,
                )
            )

    adapter_entries: list[tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for case_dir in completed_cases:
        ragrep_base = scenario_row(case_dir, "semantic")
        for system_dir in system_dirs(case_dir):
            meta = read_json(system_dir / "case.json")
            meta["_system_dir"] = str(system_dir)
            system = str(meta.get("system") or system_dir.name)
            for mode in meta.get("load_modes") or []:
                adapter_entries.append((case_dir.name, system, meta, k6_load_row(system_dir / f"load-{mode}.json", mode), ragrep_base))
    if adapter_entries:
        lines.extend(
            [
                "",
                "## Competitor Load",
                "",
                "| Case | Lane | System | Mode | Points | Status | RPS | p50 ms | p95 ms | p99 ms | Error rate | Peak RSS MiB | p95 RSS MiB | RSS delta MiB | +/- Ragrep semantic p95 | Unsupported requested modes |",
                "|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for case, system, meta, row, ragrep_base in adapter_entries:
            baseline = float(ragrep_base.get("p95") or 0.0)
            delta = row["p95"] - baseline if baseline else 0.0
            system_dir = Path(meta.get("_system_dir", ""))
            memory = adapter_memory_summary(system_dir) if system_dir else {}
            lines.append(
                "| {case} | {lane} | {system} | {mode} | {points} | {status} | {rps} | {p50} | {p95} | {p99} | {failed:.4f} | {peak_rss} | {p95_rss} | {rss_delta} | {delta:+.2f} | {unsupported} |".format(
                    case=case,
                    lane=lane_for(system, meta),
                    system=system,
                    mode=row["mode"],
                    points=meta.get("points", 0),
                    status=meta.get("status", "unknown"),
                    rps=fmt_rate(row["rps"]),
                    p50=fmt_ms(row["p50"]),
                    p95=fmt_ms(row["p95"]),
                    p99=fmt_ms(row["p99"]),
                    failed=row["failed"],
                    peak_rss=fmt_mib(memory_value(memory, "peak_rss_mib")),
                    p95_rss=fmt_mib(memory_value(memory, "p95_rss_mib")),
                    rss_delta=fmt_mib(memory_value(memory, "rss_delta_mib")),
                    delta=delta,
                    unsupported=unsupported_text(meta) or "none",
                )
            )

    signal_entries: list[str] = []
    for case_dir in completed_cases:
        meta = read_json(case_dir / "case.json")
        for scenario in meta.get("scenarios", []):
            row = scenario_row(case_dir, scenario)
            deltas = reject_delta(case_dir, scenario)
            signals = signal_text(row, deltas)
            if signals != "ok":
                signal_entries.append(
                    "| {case} | ragrep | {scenario} | {signals} | status={status}, errors={failed:.4f}, dropped={dropped:.0f}, rejects={rejects} |".format(
                        case=case_dir.name,
                        scenario=scenario,
                        signals=signals,
                        status=row["status"],
                        failed=row["failed"],
                        dropped=row["dropped"],
                        rejects=", ".join(f"{k}={v:.0f}" for k, v in deltas.items() if v) or "0",
                    )
                )
        for system_dir in system_dirs(case_dir):
            meta = read_json(system_dir / "case.json")
            status = meta.get("status", "unknown")
            if status != "complete":
                signal_entries.append(
                    "| {case} | {system} | adapter | adapter_{status} | {error} |".format(
                        case=case_dir.name,
                        system=meta.get("system") or system_dir.name,
                        status=status,
                        error=meta.get("error") or "none",
                    )
                )
    if signal_entries:
        lines.extend(
            [
                "",
                "## Failure And Overload Signals",
                "",
                "| Case | System | Mode | Signal | Details |",
                "|---|---|---|---|---|",
                *signal_entries,
            ]
        )

    lines.extend(
        [
            "",
            "## Case Details",
            "",
        ]
    )
    for case_dir in cases:
        meta = read_json(case_dir / "case.json")
        ready = read_json(case_dir / "ready.json")
        durations = ingest_durations(case_dir)
        ingest_memory = memory_summary(case_dir, "ingest")
        server_memory = memory_summary(case_dir, "server")
        idle_memory = memory_summary(case_dir, "idle")
        lines.extend(
            [
                f"### {case_dir.name}",
                "",
                f"- Config: `{meta.get('config', 'unknown')}`",
                f"- Status: `{meta.get('status', 'complete')}`",
                f"- Failure stage: `{meta.get('failure_stage') or 'none'}`",
                f"- Failure reason: `{meta.get('failure_reason') or 'none'}`",
                f"- Duration: `{meta.get('duration', 'unknown')}`",
                f"- Rerank: `{meta.get('rerank_mode', 'none')}`",
                f"- Embedding mode: `{meta.get('embedding_mode', 'unknown')}`",
                f"- Runtime dim: `{meta.get('runtime_dim') or 'native'}`",
                f"- Dim expansion: `{meta.get('dim_expansion') or 'none'}`",
                f"- HNSW ef_construction: `{meta.get('hnsw_ef_construction') or 'default/external'}`",
                f"- HNSW ef_search: `{meta.get('hnsw_ef_search') or 'default/external'}`",
                f"- HNSW exact candidate limit: `{meta.get('hnsw_exact_candidate_limit') or 'unlimited/external'}`",
                f"- Ingest duration: `{fmt_seconds(durations.get('ingest_seconds'))}`",
                f"- Embed duration: `{fmt_seconds(durations.get('embed_seconds'))}`",
                f"- HNSW build duration: `{fmt_seconds(durations.get('hnsw_build_seconds'))}`",
                f"- Time to ready: `{fmt_seconds(ready_seconds(case_dir))}`",
                f"- Index disk: `{fmt_mib(disk_mib(case_dir, 'index'))} MiB`",
                f"- Bundle disk: `{fmt_mib(disk_mib(case_dir, 'bundle'))} MiB`",
                f"- Case disk: `{fmt_mib(disk_mib(case_dir, 'case'))} MiB`",
                f"- Ingest peak RSS: `{fmt_mib(memory_value(ingest_memory, 'peak_rss_mib'))} MiB`",
                f"- Server peak RSS: `{fmt_mib(memory_value(server_memory, 'peak_rss_mib'))} MiB`",
                f"- Idle final RSS: `{fmt_mib(memory_value(idle_memory, 'final_rss_mib'))} MiB`",
                f"- Memory interval: `{meta.get('memory_interval_ms', 'n/a')} ms`",
                f"- Batch legs: `{meta.get('batch_legs', 'n/a')}`",
                f"- Work dir: `{meta.get('work_dir') or 'temp'}`",
                f"- Reused generated index: `{meta.get('reuse_generated', False)}`",
                f"- Systems: `{', '.join(meta.get('systems') or ['ragrep'])}`",
                f"- Bundle exported: `{meta.get('bundle_exported', False)}`",
                f"- Adapter modes: `{', '.join(meta.get('adapter_modes') or []) or 'none'}`",
                f"- Adapter RPS: `{meta.get('adapter_rps') or 'n/a'}`",
                f"- Adapter batch size: `{meta.get('adapter_batch_size') or 'n/a'}`",
                f"- Adapter filter: `{meta.get('adapter_filter') or 'none'}`",
                f"- Adapter timeout seconds: `{meta.get('adapter_timeout_seconds') or 'disabled'}`",
                f"- Generation: `{ready.get('generation', meta.get('generation', 'unknown'))}`",
                f"- Provider/model: `{ready.get('provider', 'unknown')}/{ready.get('model', 'unknown')}`",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def stage_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": row["mode"],
        "stage": row["stage"],
        "samples": row["samples"],
        "p50_ms": row["p50"],
        "p95_ms": row["p95"],
        "p99_ms": row["p99"],
    }


def scenario_entry(case_dir: Path, scenario: str) -> dict[str, Any]:
    row = scenario_row(case_dir, scenario)
    deltas = reject_delta(case_dir, scenario)
    source_deltas = reject_source_delta(case_dir, scenario)
    return {
        "scenario": scenario,
        "status": row["status"],
        "signals": signal_text(row, deltas),
        "rps": row["rps"],
        "p50_ms": row["p50"],
        "p95_ms": row["p95"],
        "p99_ms": row["p99"],
        "error_rate": row["failed"],
        "dropped_iterations": row["dropped"],
        "rejects": {key: value for key, value in deltas.items() if value},
        "reject_sources": {
            f"{source}/{reason}": count
            for (source, reason), count in source_deltas.items()
            if count
        },
        "stages": [stage_entry(row) for row in stage_rows(case_dir, scenario)],
        "memory": memory_summary(case_dir, scenario) or None,
    }


def adapter_entry(system_dir: Path, ragrep_semantic_p95: float) -> dict[str, Any]:
    meta = read_json(system_dir / "case.json")
    system = str(meta.get("system") or system_dir.name)
    modes = []
    for mode in meta.get("load_modes") or []:
        row = k6_load_row(system_dir / f"load-{mode}.json", mode)
        modes.append(
            {
                "mode": row["mode"],
                "rps": row["rps"],
                "p50_ms": row["p50"],
                "p95_ms": row["p95"],
                "p99_ms": row["p99"],
                "error_rate": row["failed"],
                "p95_delta_vs_ragrep_semantic_ms": (
                    row["p95"] - ragrep_semantic_p95 if ragrep_semantic_p95 else None
                ),
            }
        )
    return {
        "system": system,
        "lane": lane_for(system, meta),
        "status": meta.get("status", "unknown"),
        "points": meta.get("points", 0),
        "error": meta.get("error"),
        "unsupported_modes": [
            str(item.get("mode", ""))
            for item in (meta.get("unsupported_modes") or [])
            if item.get("mode")
        ],
        "modes": modes,
        "memory": adapter_memory_summary(system_dir) or None,
    }


def case_entry(case_dir: Path) -> dict[str, Any]:
    meta = read_json(case_dir / "case.json")
    durations = ingest_durations(case_dir)
    complete = meta.get("status", "complete") == "complete"
    ragrep_semantic_p95 = float(scenario_row(case_dir, "semantic").get("p95") or 0.0)
    scenarios = (
        [scenario_entry(case_dir, scenario) for scenario in meta.get("scenarios", [])]
        if complete
        else []
    )
    # Mirrors render(): whole-case stage rows stand in when no scenario has
    # per-scenario metrics snapshots (e.g. external-config runs).
    case_stages = (
        [stage_entry(row) for row in stage_rows(case_dir)]
        if complete and not any(entry["stages"] for entry in scenarios)
        else []
    )
    return {
        "case": case_dir.name,
        "status": meta.get("status", "complete"),
        "failure_stage": meta.get("failure_stage"),
        "failure_reason": meta.get("failure_reason"),
        "profile": meta.get("profile"),
        "chunks": meta.get("chunks", 0),
        "dense_kind": meta.get("dense_kind"),
        "embedding_mode": meta.get("embedding_mode"),
        "runtime_dim": meta.get("runtime_dim"),
        "dim_expansion": meta.get("dim_expansion"),
        "auth_mode": meta.get("auth_mode"),
        "rerank_mode": meta.get("rerank_mode"),
        "duration": meta.get("duration"),
        "batch_legs": meta.get("batch_legs"),
        "hnsw_ef_construction": meta.get("hnsw_ef_construction"),
        "hnsw_ef_search": meta.get("hnsw_ef_search"),
        "hnsw_exact_candidate_limit": meta.get("hnsw_exact_candidate_limit"),
        "systems": meta.get("systems") or ["ragrep"],
        "bundle_exported": meta.get("bundle_exported", False),
        "ingest_seconds": durations.get("ingest_seconds"),
        "embed_seconds": durations.get("embed_seconds"),
        "hnsw_build_seconds": durations.get("hnsw_build_seconds"),
        "time_to_ready_seconds": ready_seconds(case_dir),
        "index_mib": disk_mib(case_dir, "index"),
        "bundle_mib": disk_mib(case_dir, "bundle"),
        "case_mib": disk_mib(case_dir, "case"),
        "memory_ingest": memory_summary(case_dir, "ingest") or None,
        "memory_server": memory_summary(case_dir, "server") or None,
        "memory_idle": memory_summary(case_dir, "idle") or None,
        "scenarios": scenarios,
        "stages": case_stages,
        "adapters": (
            [adapter_entry(system_dir, ragrep_semantic_p95) for system_dir in system_dirs(case_dir)]
            if complete
            else []
        ),
    }


def build_scoreboard(run_dir: Path) -> dict[str, Any]:
    cases = discover_cases(run_dir)
    first = read_json(cases[0] / "case.json") if cases else {}
    return {
        "run_dir": str(run_dir),
        "commit": first.get("commit"),
        "branch": first.get("branch"),
        "machine": first.get("machine"),
        "command": first.get("command"),
        "cases": [case_entry(case_dir) for case_dir in cases],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = render(args.run_dir)
    (args.run_dir / "summary.md").write_text(summary, encoding="utf-8")
    scoreboard = build_scoreboard(args.run_dir)
    (args.run_dir / "scoreboard.json").write_text(
        json.dumps(scoreboard, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
