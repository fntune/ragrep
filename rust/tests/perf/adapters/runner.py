#!/usr/bin/env python
"""Run one benchmark adapter with logging and an optional wall-clock timeout."""

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.memory import ProcessMemorySampler


def parse_command(raw: list[str]) -> list[str]:
    if raw and raw[0] == "--":
        raw = raw[1:]
    if not raw:
        raise ValueError("adapter command is required after --")
    return raw


def write_failure(
    out_dir: Path,
    system: str,
    lane: str,
    error: str,
    requested: str,
    raw_filter: str,
    batch_size: int,
) -> None:
    case_path = out_dir / "case.json"
    if case_path.exists():
        return
    requested_modes = [part.strip() for part in requested.replace(",", " ").split() if part.strip()]
    case_path.write_text(
        json.dumps(
            {
                "system": system,
                "lane": lane,
                "latency_scope": "retrieval_only",
                "query_source": "query_vectors.jsonl",
                "cache_state": "precomputed_query_vectors",
                "status": "failed",
                "error": error,
                "requested_modes": requested_modes,
                "filter": raw_filter,
                "batch_size": batch_size,
                "quality_modes": [],
                "load_modes": [],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def terminate(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--timeout-seconds", type=float, default=0)
    parser.add_argument("--requested", default="")
    parser.add_argument("--filter", default="")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--memory-interval-ms", type=int, default=1000)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = parse_command(args.command)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    timeout = args.timeout_seconds if args.timeout_seconds > 0 else None

    with args.log.open("wb") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        sampler = None
        if args.memory_interval_ms > 0:
            sampler = ProcessMemorySampler(
                pid=process.pid,
                csv_path=args.out_dir / "memory.csv",
                summary_path=args.out_dir / "memory_summary.json",
                interval_ms=args.memory_interval_ms,
                label=args.system,
            )
            sampler.start()
        sampler_stopped = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate(process)
            if sampler:
                sampler.stop("timeout")
                sampler_stopped = True
            error = f"adapter timed out after {args.timeout_seconds:g}s"
            log.write((error + "\n").encode("utf-8"))
            write_failure(
                args.out_dir,
                args.system,
                args.lane,
                error,
                args.requested,
                args.filter,
                args.batch_size,
            )
            return 124
        finally:
            if sampler and not sampler_stopped and process.returncode is not None:
                sampler.stop("complete" if process.returncode == 0 else "failed")

    if process.returncode != 0:
        write_failure(
            args.out_dir,
            args.system,
            args.lane,
            f"adapter exited {process.returncode}",
            args.requested,
            args.filter,
            args.batch_size,
        )
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
