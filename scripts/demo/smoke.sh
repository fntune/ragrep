#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"

port="${PORT:-18096}"
base="http://127.0.0.1:${port}"
python_bin="${PYTHON:-python3}"
work="$(mktemp -d "${TMPDIR:-/tmp}/ragrep-demo.XXXXXX")"
server_pid=""

cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT

if curl -fsS "$base/live" >/dev/null 2>&1; then
  echo "Port ${port} already serves ragrep. Set PORT to an unused port." >&2
  exit 1
fi

if [[ -n "${RAGREP_BIN:-}" ]]; then
  bin="$RAGREP_BIN"
else
  cargo build --manifest-path rust/Cargo.toml --locked --release --bin ragrep
  bin="${CARGO_TARGET_DIR:-rust/target}/${CARGO_BUILD_TARGET:+$CARGO_BUILD_TARGET/}release/ragrep"
fi
[[ "$bin" = /* ]] || bin="$repo/$bin"

# Exercise the stock config with a populated index from the previous layout.
# All paths, including the ones removed by make clean, are below the temp dir.
(
  mkdir -p "$work/upgrade/data/raw/help-articles"
  cd "$work/upgrade"
  export RAGREP_NO_DOTENV=1
  unset RAGREP_INDEX_DIR
  cat > legacy.toml <<'TOML'
[data]
raw_dir = "data/raw"
index_dir = "data/index"
[embedding]
provider = "hash"
model_name = "legacy-test"
[reranker]
provider = "none"
[[index]]
id = "help-articles"
connector = "freshdesk"
TOML
  echo '{"id":"1","title":"Existing article","content":"Legacy record","status":2}' >data/raw/help-articles/records.jsonl
  "$bin" ingest --config legacy.toml
  cp data/index/CURRENT legacy-current
  "$bin" ingest --config "$repo/config.toml"
  cmp legacy-current data/index/CURRENT
  mkdir -p data/raw/handbook
  cp "$repo/examples/quickstart/handbook.jsonl" data/raw/handbook/records.jsonl
  "$bin" ingest --config "$repo/config.toml"
  test -s data/handbook-index/CURRENT
  cmp legacy-current data/index/CURRENT
  make -f "$repo/Makefile" clean
  test ! -e data/handbook-index
  cmp legacy-current data/index/CURRENT
)
echo "The stock handbook config and make clean preserved the previous index."

# Keep the smoke test index separate even when a developer has an override.
export RAGREP_INDEX_DIR="$work/index"
if [[ -n "${DEMO_CONFIG:-}" ]]; then
  config="$DEMO_CONFIG"
else
  config="$repo/examples/quickstart/config.toml"
  cd "$work"
  mkdir -p data/quickstart/raw/handbook
  cp "$repo/examples/quickstart/handbook.jsonl" data/quickstart/raw/handbook/records.jsonl
fi

echo "Ingesting handbook records with ${config}..."
"$bin" ingest --config "$config" --force
# Use a temporary credential for this loopback server. Empty variables also
# prevent dotenv from loading the operator's tenant keys from a saved .env.
demo_token="$("$python_bin" -c 'import secrets; import sys; sys.stdout.write(secrets.token_urlsafe(32))')"
printf 'Authorization: Bearer %s\n' "$demo_token" >"$work/auth-header"
RAGREP_API_KEYS_FILE="" RAGREP_AUTH_MODE=bearer RAGREP_AUTH_TOKEN="$demo_token" \
  "$bin" serve --config "$config" --host 127.0.0.1 --port "$port" >"$work/server.log" 2>&1 &
server_pid="$!"

for _ in {1..40}; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    cat "$work/server.log" >&2
    exit 1
  fi
  if curl -fsS "$base/ready/loaded" -o "$work/ready.json" 2>/dev/null; then
    break
  fi
  sleep 0.25
done
if [[ ! -s "$work/ready.json" ]]; then
  echo "Server did not load the index." >&2
  cat "$work/server.log" >&2
  exit 1
fi

curl -fsS -H "@$work/auth-header" "$base/search?q=RL-1007&mode=hybrid&index=handbook&n=2" -o "$work/search.json"
curl -fsS -X POST -H "@$work/auth-header" "$base/search/batch" -H 'content-type: application/json' -d '{
  "q": "RL-1007", "defaults": {"n": 2},
  "legs": [
    {"id": "hybrid", "mode": "hybrid", "index": "handbook"},
    {"id": "exact", "mode": "grep", "index": "handbook"}
  ]
}' -o "$work/batch.json"

"$python_bin" - "$work" <<'PY'
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
ready = json.loads((work / "ready.json").read_text(encoding="utf-8"))
search = json.loads((work / "search.json").read_text(encoding="utf-8"))
batch = json.loads((work / "batch.json").read_text(encoding="utf-8"))
if ready["status"] != "loaded" or ready["chunks"] <= 0:
    sys.exit(f"Unexpected readiness response: {ready}")
for page in [search, batch["sections"]["hybrid"], batch["sections"]["exact"]]:
    if any(hit["index_id"] != "handbook" for hit in page["results"]):
        sys.exit(f"Unexpected index in results: {page}")
    if not any(hit["title"] == "API rate limits" for hit in page["results"]):
        sys.exit(f"Missing handbook result for RL-1007: {page}")
sys.stdout.write(f"Search and both batch legs found the handbook page ({ready['chunks']} chunks).\n")
PY

curl -fsS "$base/metrics" -o "$work/metrics"
grep -Fq 'ragrep_search_stage_duration_seconds' "$work/metrics"
grep -Fq 'ragrep_publish_pending' "$work/metrics"
curl -fsS "$base/" -o "$work/dashboard.html"
if grep -Fq '<div id="root"></div>' "$work/dashboard.html"; then
  asset="$(sed -nE 's|.*<script[^>]*src="(/assets/[^"]+\.js)"[^>]*>.*|\1|p' "$work/dashboard.html")"
  if [[ -z "$asset" ]]; then
    echo "Dashboard has no bundled script." >&2
    exit 1
  fi
  mime="$(curl -fsS "$base$asset" -o "$work/dashboard.js" -w '%{content_type}')"
  if [[ ! -s "$work/dashboard.js" || "$mime" != *javascript* ]]; then
    echo "Dashboard script is empty or has unexpected content type: $mime" >&2
    exit 1
  fi
  echo "Dashboard and JavaScript bundle served."
elif [[ "${DEMO_REQUIRE_DASHBOARD:-0}" != 1 ]] && grep -Fq 'make build-ui' "$work/dashboard.html"; then
  echo "API-only binary served the dashboard build instructions."
else
  echo "Unexpected dashboard response." >&2
  exit 1
fi

echo "Demo passed on ${base}."
