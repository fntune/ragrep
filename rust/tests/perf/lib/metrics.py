"""Shared metrics parsing for ragrep benchmark/load harnesses."""

import json
import math
import re
from pathlib import Path
from typing import Any

STAGE_BUCKET_RE = re.compile(
    r'^ragrep_search_stage_duration_seconds_bucket\{([^}]*)\}\s+([0-9.eE+-]+)'
)
REJECT_RE = re.compile(r'^ragrep_request_rejected_total\{reason="([^"]+)"\}\s+([0-9.]+)')
REJECT_SOURCE_RE = re.compile(
    r'^ragrep_request_rejected_source_total\{([^}]*)\}\s+([0-9.]+)'
)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[int(pos)]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def dcg(hits: list[str], rels: dict[str, int], k: int) -> float:
    score = 0.0
    for rank, doc_id in enumerate(hits[:k], start=1):
        rel = rels.get(doc_id, 0)
        if rel > 0:
            score += (2**rel - 1) / math.log2(rank + 1)
    return score


def average_precision(hits: list[str], rels: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, rel in rels.items() if rel > 0}
    if not relevant:
        return 0.0
    found = 0
    total = 0.0
    for rank, doc_id in enumerate(hits[:k], start=1):
        if doc_id in relevant:
            found += 1
            total += found / rank
    return total / len(relevant)


def load_summary(latencies: list[float], failures: int, elapsed: float) -> dict[str, Any]:
    total = len(latencies)
    failed = failures / total if total else 0.0
    return {
        "metrics": {
            "http_reqs": {"count": total, "rate": total / elapsed if elapsed > 0 else 0.0},
            "http_req_failed": {"value": failed},
            "http_req_duration": {
                "min": min(latencies) if latencies else 0.0,
                "avg": sum(latencies) / total if total else 0.0,
                "med": percentile(latencies, 0.50),
                "p(50)": percentile(latencies, 0.50),
                "p(90)": percentile(latencies, 0.90),
                "p(95)": percentile(latencies, 0.95),
                "p(99)": percentile(latencies, 0.99),
                "max": max(latencies) if latencies else 0.0,
            },
        }
    }


def unique_record_ids(rows: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        record_id = str(row.get("record_id", ""))
        if record_id and record_id not in seen:
            out.append(record_id)
            seen.add(record_id)
    return out


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def metric_value(metrics: dict[str, Any], name: str, key: str, default: float = 0.0) -> float:
    value = metrics.get(name, {})
    raw = value.get(key, default) if isinstance(value, dict) else default
    return float(raw or 0.0)


def parse_labels(raw: str) -> dict[str, str]:
    return {match.group(1): match.group(2) for match in re.finditer(r'([^=,{]+)="([^"]*)"', raw)}


def parse_le(raw: str) -> float:
    return math.inf if raw == "+Inf" else float(raw)


def parse_stage_buckets(path: Path) -> dict[tuple[str, str], dict[float, float]]:
    buckets: dict[tuple[str, str], dict[float, float]] = {}
    if not path.exists():
        return buckets
    for line in path.read_text(encoding="utf-8").splitlines():
        match = STAGE_BUCKET_RE.match(line)
        if not match:
            continue
        labels = parse_labels(match.group(1))
        mode = labels.get("mode")
        stage = labels.get("stage")
        le = labels.get("le")
        if not mode or not stage or not le:
            continue
        buckets.setdefault((mode, stage), {})[parse_le(le)] = float(match.group(2))
    return buckets


def histogram_quantile(buckets: dict[float, float], q: float) -> float:
    total = buckets.get(math.inf, max(buckets.values(), default=0.0))
    if total <= 0.0:
        return 0.0
    target = q * total
    prev_le = 0.0
    prev_count = 0.0
    for le, cum in sorted(buckets.items(), key=lambda item: item[0]):
        if cum >= target:
            if math.isinf(le):
                return prev_le
            span = cum - prev_count
            if span <= 0.0:
                return le
            return prev_le + (le - prev_le) * ((target - prev_count) / span)
        if math.isfinite(le):
            prev_le = le
        prev_count = cum
    return prev_le


def stage_rows_from_paths(before_path: Path, after_path: Path) -> list[dict[str, Any]]:
    before = parse_stage_buckets(before_path)
    after = parse_stage_buckets(after_path)
    rows: list[dict[str, Any]] = []
    for key in sorted(after):
        delta = {
            le: max(0.0, count - before.get(key, {}).get(le, 0.0))
            for le, count in after[key].items()
        }
        samples = delta.get(math.inf, max(delta.values(), default=0.0))
        if samples <= 0.0:
            continue
        rows.append(
            {
                "mode": key[0],
                "stage": key[1],
                "samples": samples,
                "p50": histogram_quantile(delta, 0.50) * 1000.0,
                "p95": histogram_quantile(delta, 0.95) * 1000.0,
                "p99": histogram_quantile(delta, 0.99) * 1000.0,
            }
        )
    return rows


def k6_load_row(path: Path, mode: str) -> dict[str, Any]:
    """Parse one k6 --summary-export file into a latency/error row."""
    if not path.exists():
        return {
            "mode": mode,
            "status": "missing",
            "rps": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "failed": 1.0,
        }
    data = read_json(path)
    metrics = data.get("metrics", {})
    duration = metrics.get("http_req_duration", {})
    failed = metric_value(metrics, "http_req_failed", "value", 1.0 if not metrics else 0.0)
    if not metrics:
        status = "invalid"
    elif failed >= 1.0:
        status = "failed"
    elif failed > 0.0:
        status = "complete_with_errors"
    else:
        status = "complete"
    return {
        "mode": mode,
        "status": status,
        "rps": metric_value(metrics, "http_reqs", "rate"),
        "p50": float(duration.get("p(50)", duration.get("med", 0.0)) or 0.0),
        "p95": float(duration.get("p(95)", 0.0) or 0.0),
        "p99": float(duration.get("p(99)", 0.0) or 0.0),
        "failed": failed,
    }


def rejects(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        match = REJECT_RE.match(line)
        if match:
            out[match.group(1)] = float(match.group(2))
    return out


def reject_sources(path: Path) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        match = REJECT_SOURCE_RE.match(line)
        if not match:
            continue
        labels = parse_labels(match.group(1))
        source = labels.get("source")
        reason = labels.get("reason")
        if source and reason:
            out[(source, reason)] = float(match.group(2))
    return out
