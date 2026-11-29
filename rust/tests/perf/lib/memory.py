"""Process-tree RSS sampling for benchmark and load harnesses."""

import argparse
import csv
import json
import math
import signal
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def _ps_rows() -> dict[int, dict[str, float | int]]:
    out = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,rss=,vsz=,pcpu="],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    rows: dict[int, dict[str, float | int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            pid = int(parts[0])
            rows[pid] = {
                "pid": pid,
                "ppid": int(parts[1]),
                "rss_kib": float(parts[2]),
                "vsz_kib": float(parts[3]),
                "cpu_percent": float(parts[4]),
            }
        except ValueError:
            continue
    return rows


def process_tree_pids(root_pid: int, rows: dict[int, dict[str, float | int]]) -> list[int]:
    if root_pid not in rows:
        return []
    children: dict[int, list[int]] = defaultdict(list)
    for pid, row in rows.items():
        children[int(row["ppid"])].append(pid)
    out: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        if pid in rows:
            out.append(pid)
            stack.extend(children.get(pid, []))
    return out


def sample(root_pid: int) -> dict[str, Any]:
    rows = _ps_rows()
    pids = process_tree_pids(root_pid, rows)
    return {
        "timestamp_unix": time.time(),
        "pid": root_pid,
        "pids": pids,
        "processes": len(pids),
        "root_alive": root_pid in rows,
        "rss_kib": sum(float(rows[pid]["rss_kib"]) for pid in pids),
        "vsz_kib": sum(float(rows[pid]["vsz_kib"]) for pid in pids),
        "cpu_percent": sum(float(rows[pid]["cpu_percent"]) for pid in pids),
    }


def summarize(samples: list[dict[str, Any]], label: str, status: str, error: str | None = None) -> dict[str, Any]:
    rss = [float(row.get("rss_kib") or 0.0) / 1024.0 for row in samples]
    vsz = [float(row.get("vsz_kib") or 0.0) / 1024.0 for row in samples]
    first = rss[0] if rss else 0.0
    final = rss[-1] if rss else 0.0
    out: dict[str, Any] = {
        "label": label,
        "status": status if samples or status != "complete" else "empty",
        "samples": len(samples),
        "peak_rss_mib": max(rss, default=0.0),
        "p95_rss_mib": _quantile(rss, 0.95),
        "final_rss_mib": final,
        "rss_delta_mib": final - first if rss else 0.0,
        "peak_vsz_mib": max(vsz, default=0.0),
        "p95_vsz_mib": _quantile(vsz, 0.95),
    }
    if error:
        out["error"] = error
    return out


class ProcessMemorySampler:
    def __init__(
        self,
        *,
        pid: int,
        csv_path: Path,
        summary_path: Path,
        interval_ms: int,
        label: str,
    ) -> None:
        self.pid = pid
        self.csv_path = csv_path
        self.summary_path = summary_path
        self.interval_seconds = max(interval_ms, 1) / 1000.0
        self.label = label
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    def start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name=f"memory-{self.label}", daemon=True)
        self._thread.start()

    def stop(self, status: str = "complete") -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval_seconds + 2.0)
        self.write_summary(status)

    def _run(self) -> None:
        started = time.monotonic()
        try:
            with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "elapsed_seconds",
                        "timestamp_unix",
                        "pid",
                        "processes",
                        "pids",
                        "rss_kib",
                        "vsz_kib",
                        "cpu_percent",
                        "root_alive",
                    ],
                )
                writer.writeheader()
                while not self._stop.is_set():
                    row = sample(self.pid)
                    row["elapsed_seconds"] = time.monotonic() - started
                    self.samples.append(row)
                    writer.writerow(
                        {
                            "elapsed_seconds": f"{row['elapsed_seconds']:.6f}",
                            "timestamp_unix": f"{row['timestamp_unix']:.6f}",
                            "pid": row["pid"],
                            "processes": row["processes"],
                            "pids": " ".join(str(pid) for pid in row["pids"]),
                            "rss_kib": f"{row['rss_kib']:.0f}",
                            "vsz_kib": f"{row['vsz_kib']:.0f}",
                            "cpu_percent": f"{row['cpu_percent']:.2f}",
                            "root_alive": row["root_alive"],
                        }
                    )
                    handle.flush()
                    if not row["root_alive"]:
                        break
                    self._stop.wait(self.interval_seconds)
        except Exception as exc:  # pragma: no cover - environment dependent
            self._error = str(exc)

    def write_summary(self, status: str) -> None:
        summary = summarize(self.samples, self.label, "unavailable" if self._error else status, self._error)
        self.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def watch(args: argparse.Namespace) -> int:
    sampler = ProcessMemorySampler(
        pid=args.pid,
        csv_path=args.csv,
        summary_path=args.summary,
        interval_ms=args.interval_ms,
        label=args.label,
    )
    stopped = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sampler.start()
    try:
        while not stopped:
            if sampler._thread and not sampler._thread.is_alive():
                break
            time.sleep(0.1)
    finally:
        sampler.stop("complete")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    watch_parser = subparsers.add_parser("watch")
    watch_parser.add_argument("--pid", type=int, required=True)
    watch_parser.add_argument("--csv", type=Path, required=True)
    watch_parser.add_argument("--summary", type=Path, required=True)
    watch_parser.add_argument("--interval-ms", type=int, default=1000)
    watch_parser.add_argument("--label", default="process")
    args = parser.parse_args()
    if args.cmd == "watch":
        return watch(args)
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
