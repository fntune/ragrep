"""Measure the signed Mac app or the Linux server on the full SciFact test split."""

import argparse
import ctypes
import json
import logging
import math
import os
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse


def local_api(address: str, token: str) -> Callable:
    """Restrict benchmark requests to a local HTTP endpoint with no redirects."""
    target = urlparse(address)
    if (
        target.scheme != "http"
        or target.hostname not in {"127.0.0.1", "localhost", "::1"}
        or target.username
        or target.password
        or target.path
        or target.query
        or target.fragment
    ):
        raise ValueError("Benchmark connections must use a loopback HTTP origin")
    if not token:
        raise ValueError("An access token is required")
    client = urllib.request.OpenerDirector()
    client.add_handler(urllib.request.HTTPHandler())
    client.add_handler(urllib.request.HTTPDefaultErrorHandler())
    client.add_handler(urllib.request.HTTPErrorProcessor())

    def api(method: str, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(
            address + path,
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with client.open(req, timeout=180) as response:
            return json.load(response)

    return api


def mac_usage(pids: list[int]) -> dict:
    # RUSAGE_INFO_V2 has a 16-byte UUID followed by 18 uint64_t counters.
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    timebase = (ctypes.c_uint32 * 2)()
    ctypes.CDLL(None).mach_timebase_info(ctypes.byref(timebase))
    cpu_ticks = rss = footprint = 0
    for pid in pids:
        info = (ctypes.c_uint64 * 20)()
        if lib.proc_pid_rusage(pid, 2, ctypes.byref(info)):
            raise OSError(ctypes.get_errno(), f"Cannot measure PID {pid}")
        cpu_ticks += info[2] + info[3]
        rss += info[8]
        footprint += info[9]
    return {
        "cpu_ms": cpu_ticks * timebase[0] / timebase[1] / 1e6,
        "processes": len(pids),
        "rss_mib": rss / 2**20,
        "footprint_mib": footprint / 2**20,
    }


def app_pids(app: Path) -> list[int]:
    output = subprocess.check_output(["ps", "-axo", "pid=,ppid=,comm="], text=True)
    processes = [line.split(maxsplit=2) for line in output.splitlines()]
    root = Path(os.environ["RAGREP_DATA_DIR"])
    host = int(subprocess.check_output(["lsof", "-t", root / "macos-host.lock"], text=True))
    ui = int(os.environ["APP_PID"])
    pids = {
        int(pid)
        for pid, _, path in processes
        if int(pid) in {host, ui} and path.startswith(f"{app.resolve()}/Contents/")
    }
    if len(pids) != 2:
        raise RuntimeError("The host and UI must belong to the selected app bundle")
    while True:
        children = {int(pid) for pid, parent, _ in processes if int(parent) in pids}
        if children <= pids:
            break
        pids.update(children)
    if len(pids) < 3:
        raise RuntimeError("Expected a dedicated app bundle with UI, host and service")
    return sorted(pids)


def publish(directory: Path, api: Callable, app: Path) -> dict:
    with (directory / "raw/bench-scifact/records.jsonl").open() as fp:
        records = [{k: row[k] for k in ("id", "title", "content")} for row in map(json.loads, fp)]
    if len(records) != 5183:
        raise ValueError("Use the complete SciFact corpus")

    def sample() -> dict:
        try:
            return mac_usage(app_pids(app))
        except ProcessLookupError:
            # The service replaces temporary workers as it starts the local profile.
            return mac_usage(app_pids(app))

    if api("GET", "/v1/sources")["sources"]:
        raise ValueError("Publish only into an empty temporary app profile")
    idle = sample()
    time.sleep(5)
    before = mac_usage(app_pids(app))
    start = time.monotonic()
    api("PUT", "/v1/sources/scifact", {"name": "SciFact", "pluginId": "records"})
    samples = []
    for offset in range(0, len(records), 400):
        api(
            "POST",
            "/v1/records",
            {
                "sourceId": "scifact",
                "idempotencyKey": f"batch-{offset}",
                "upsert": records[offset : offset + 400],
            },
        )
        samples.append(sample())
    while api("GET", "/v1/readiness/scifact")["pending"]:
        if time.monotonic() - start > 1800:
            raise TimeoutError("The publication did not complete in 30 minutes")
        samples.append(sample())
        time.sleep(0.5)
    elapsed = time.monotonic() - start
    loaded = mac_usage(app_pids(app))
    return {
        "idle": idle,
        "idle_cpu_pct_one_core": (before["cpu_ms"] - idle["cpu_ms"]) / 50,
        "index_s": elapsed,
        "records_s": len(records) / elapsed,
        "loaded": loaded,
        "index_peak_footprint_mib": max(s["footprint_mib"] for s in samples + [loaded]),
    }


def linux_usage() -> dict:
    # Read the Ragrep process itself. Exclude the demo client and Docker exec overhead.
    raw = subprocess.check_output(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "server",
            "sh",
            "-ec",
            'getconf CLK_TCK; cat /proc/1/stat; grep -E "^Vm(RSS|HWM):" /proc/1/status',
        ],
        text=True,
    )
    hz, stat, *rows = raw.splitlines()
    fields = stat.split()
    if fields[1] != "(ragrep)":
        raise ValueError("The server must run as PID 1")
    memory = {key: int(value) / 1024 for key, value, unit in map(str.split, rows) if unit == "kB"}
    endpoint = mac_usage([int(os.environ["EMBED_PID"])])
    return {
        "cpu_ms": (int(fields[13]) + int(fields[14])) * 1000 / int(hz),
        "rss_mib": memory["VmRSS:"],
        "peak_rss_mib": memory["VmHWM:"],
        "model_cpu_ms": endpoint["cpu_ms"],
        "model_rss_mib": endpoint["rss_mib"],
    }


def scores(ids: list[str], relevant: dict[str, int]) -> tuple[float, float]:
    # A second chunk of a document does not count as another relevant result.
    unique = list(dict.fromkeys(ids[:10]))
    dcg = sum(relevant.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(unique))
    ideal = sum(
        rel / math.log2(i + 2) for i, rel in enumerate(sorted(relevant.values(), reverse=True)[:10])
    )
    return dcg / ideal, len(set(unique).intersection(relevant)) / len(relevant)


def benchmark(directory: Path, api: Callable, target: str) -> list[dict]:
    with (directory / "queries.tsv").open() as fp:
        queries = [line.rstrip("\n").split("\t", 1) for line in fp]
    with (directory / "qrels.json").open() as fp:
        labels = json.load(fp)
    if len(queries) != 300 or {qid for qid, _ in queries} != labels.keys():
        raise ValueError("Run the complete SciFact test split")
    mac = target == "mac"
    if mac:
        sources = api("GET", "/v1/sources")["sources"]
        if len(sources) != 1 or sources[0]["id"] != "scifact" or sources[0]["records"] != 5183:
            raise ValueError("The test profile must contain only the 5,183 SciFact records")
        pids = app_pids(Path(os.environ["APP"]))
        if len(pids) < 4:
            raise RuntimeError("Start the local worker before the test")
    reports = []
    for run in range(6):
        timings = []
        rankings = []
        errors = rejected = degraded = 0
        before = mac_usage(pids) if mac else linux_usage()
        started = time.perf_counter()
        for qid, query in queries:
            start = time.perf_counter_ns()
            try:
                if mac:
                    result = api(
                        "POST", "/v1/search", {"query": query, "mode": "hybrid", "pageSize": 10}
                    )
                else:
                    result = api("POST", "/search", {"q": query, "mode": "hybrid", "n": 10})
            except urllib.error.HTTPError as error:
                logging.warning("Query %s returned HTTP %s", qid, error.code)
                if error.code in (429, 503):
                    rejected += 1
                else:
                    errors += 1
                continue
            except (TimeoutError, urllib.error.URLError) as error:
                logging.warning("Query %s failed with %s", qid, error)
                errors += 1
                continue
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if result.get("warnings") or result.get("degraded"):
                degraded += 1
                continue
            hits = result["results"]
            ids = [hit["record"]["externalId"] if mac else hit["record_id"] for hit in hits]
            rankings.append(scores(ids, labels[qid]))
            timings.append(elapsed)
        duration = time.perf_counter() - started
        after = mac_usage(pids) if mac else linux_usage()
        timings.sort()
        n = len(timings)
        if not n:
            raise RuntimeError(
                f"No successes. Errors {errors}, rejected {rejected}, degraded {degraded}"
            )
        report = {
            "pass": run + 1,
            "success": n,
            "errors": errors,
            "rejected": rejected,
            "degraded": degraded,
            "qps": n / duration,
            "p50_ms": statistics.median(timings),
            "p95_ms": timings[math.ceil(n * 0.95) - 1],
            "p99_ms": timings[math.ceil(n * 0.99) - 1],
            "ndcg10": statistics.mean(r[0] for r in rankings),
            "recall10": statistics.mean(r[1] for r in rankings),
            "cpu_ms_per_request": (after["cpu_ms"] - before["cpu_ms"]) / n,
            "rss_mib": after["rss_mib"],
        }
        if mac:
            report["footprint_mib"] = after["footprint_mib"]
        else:
            report["peak_rss_mib"] = after["peak_rss_mib"]
            report["model_rss_mib"] = after["model_rss_mib"]
            report["model_cpu_ms_per_request"] = (
                after["model_cpu_ms"] - before["model_cpu_ms"]
            ) / n
        reports.append(report)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["publish", "mac", "server"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.operation == "server":
        address = "http://127.0.0.1:" + os.environ["RAGREP_PORT"]
        token = os.environ["RAGREP_AUTH_TOKEN"]
    else:
        app = Path(os.environ["APP"])
        with (Path(os.environ["RAGREP_DATA_DIR"]) / "macos-connection.json").open() as fp:
            connection = json.load(fp)
        address, token = connection["address"], connection["token"]

    api = local_api(address, token)

    if args.operation == "publish":
        report = publish(args.input, api, app)
    else:
        report = benchmark(args.input, api, args.operation)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.operation != "publish" and any(row["success"] != 300 for row in report):
        raise SystemExit(f"Incomplete run. Check error counts in {args.output}")
    logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
