#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"

port="${PORT:-18096}"
config="${DEMO_CONFIG:-config.demo.toml}"
bin="${RAGREP_BIN:-./rust/target/release/ragrep}"
base="http://127.0.0.1:${port}"
server_pid=""
log_file="$(mktemp -t ragrep-demo-smoke.XXXXXX.log)"

cleanup() {
  if [ -n "$server_pid" ] && kill -0 "$server_pid" >/dev/null 2>&1; then
    kill "$server_pid" >/dev/null 2>&1 || true
    wait "$server_pid" >/dev/null 2>&1 || true
  fi
  rm -f "$log_file"
}
trap cleanup EXIT

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "missing required command: $1" >&2
    exit 1
  fi
}

json_check() {
  local kind="$1"
  local input
  input="$(mktemp -t ragrep-demo-smoke-json.XXXXXX)"
  cat >"$input"
  python - "$kind" "$input" <<'PY'
import json
import sys

kind = sys.argv[1]
with open(sys.argv[2], encoding="utf-8") as fh:
    data = json.load(fh)

if kind == "ready":
    chunks = int(data.get("chunks") or 0)
    if data.get("status") != "loaded" or chunks <= 0:
        raise SystemExit(f"ready/loaded is not loaded with chunks > 0: {data}")
    print(f"ready/loaded ok: chunks={chunks} generation={data.get('generation')}")
elif kind == "search":
    results = data.get("results")
    if not isinstance(results, list) or not results:
        raise SystemExit(f"search returned no results: {data}")
    print(f"search ok: results={len(results)} generation={data.get('generation_id')}")
elif kind == "batch":
    sections = data.get("sections")
    if not isinstance(sections, dict) or "articles" not in sections or "videos" not in sections:
        raise SystemExit(f"batch response missing expected sections: {data}")
    print(f"batch ok: sections={','.join(sorted(sections))}")
else:
    raise SystemExit(f"unknown check kind: {kind}")
PY
  rm -f "$input"
}

need cargo
need curl
need python

if curl -fsS "$base/live" >/dev/null 2>&1; then
  echo "port ${port} already has a live ragrep server; set PORT to an unused port" >&2
  exit 1
fi

if [ ! -x "$bin" ]; then
  echo "building release binary..."
  cargo build --manifest-path rust/Cargo.toml --release --bin ragrep
fi

echo "ingesting demo corpus with ${config}..."
"$bin" ingest --config "$config" --force

echo "starting demo server on ${base}..."
"$bin" serve --config "$config" --host 127.0.0.1 --port "$port" >"$log_file" 2>&1 &
server_pid="$!"

ready_body=""
for _ in $(seq 1 40); do
  if ! kill -0 "$server_pid" >/dev/null 2>&1; then
    echo "server exited before readiness; log follows:" >&2
    sed -n '1,120p' "$log_file" >&2
    exit 1
  fi
  if ready_body="$(curl -fsS "$base/ready/loaded" 2>/dev/null)"; then
    break
  fi
  sleep 0.25
done

if [ -z "$ready_body" ]; then
  echo "server did not reach /ready/loaded; log follows:" >&2
  sed -n '1,120p' "$log_file" >&2
  exit 1
fi
printf '%s' "$ready_body" | json_check ready

search_body="$(curl -fsS "${base}/search?q=refund%20policy&mode=hybrid&index=help-articles&n=2&scores=true")"
printf '%s' "$search_body" | json_check search

batch_body="$(
  curl -fsS -X POST "${base}/search/batch" \
    -H 'content-type: application/json' \
    -d '{
      "q": "refund policy",
      "defaults": { "mode": "hybrid", "n": 2, "scores": true },
      "legs": [
        { "id": "articles", "index": "help-articles" },
        { "id": "videos", "index": "help-videos" }
      ]
    }'
)"
printf '%s' "$batch_body" | json_check batch

metrics_body="$(curl -fsS "$base/metrics")"
printf '%s' "$metrics_body" | grep -Eq 'ragrep_search_stage_duration_seconds' || {
  echo "metrics missing ragrep_search_stage_duration_seconds" >&2
  exit 1
}
printf '%s' "$metrics_body" | grep -Eq 'ragrep_publish_pending' || {
  echo "metrics missing ragrep_publish_pending" >&2
  exit 1
}
echo "metrics ok: search stage and publisher gauges present"

dashboard_body="$(curl -fsS "$base/")"
printf '%s' "$dashboard_body" | grep -Fq '<div id="root"></div>' || {
  echo "dashboard root did not contain app mount" >&2
  exit 1
}
echo "dashboard ok: root document served"

echo "demo smoke passed on ${base}"
