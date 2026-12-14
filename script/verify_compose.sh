#!/usr/bin/env bash
# Test the pinned release with a disposable project and a random loopback port.
set -euo pipefail
cd "$(dirname "$0")/.."
files=(-f compose.yaml)
case "${1:-}" in
    --source) files+=(-f compose.build.yaml) ;;
    "") ;;
    *) echo "Usage: $0 [--source]" >&2; exit 2 ;;
esac
work=$(mktemp -d)
project="ragrep-test-$(openssl rand -hex 8)"
export RAGREP_PORT=0 RAGREP_OPENAI_API_KEY="" RAGREP_CONFIG_FILE="$PWD/config.toml"
export RAGREP_RECORDS_FILE="$work/records.jsonl"
RAGREP_AUTH_TOKEN=$(openssl rand -hex 32)
export RAGREP_AUTH_TOKEN
compose() { docker compose "${files[@]}" --env-file /dev/null -p "$project" "$@"; }
cleanup() {
    compose down -v --timeout 2
    find "$work" -type f -delete
    rmdir "$work"
}
trap cleanup EXIT
cp examples/quickstart/handbook.jsonl "$RAGREP_RECORDS_FILE"
chmod 644 "$RAGREP_RECORDS_FILE"
auth=(-H "Authorization: Bearer $RAGREP_AUTH_TOKEN")

expect_http() {
    local expected=$1 route=$2 status
    shift 2
    status=$(curl -sS --max-time 10 -o "$work/body" -w '%{http_code}' "$@" "$base$route")
    if [[ "$status" != "$expected" ]]; then
        echo "$route: expected $expected, got $status" >&2
        cat "$work/body" >&2
        exit 1
    fi
}
connect_server() {
    base="http://$(compose port server 8080)"
    [[ "$base" == http://127.0.0.1:* ]]
    curl -fsS --retry 8 --retry-delay 1 --retry-all-errors "$base/live" >/dev/null
}
check_original() {
    expect_http 200 /ready/loaded
    jq -e --arg id "$first" '.generation == $id and .chunks == 8' "$work/body" >/dev/null
    expect_http 200 '/search?q=RL-1007&mode=grep' "${auth[@]}"
    jq -e '.results[0].record_id == "rate-limits"' "$work/body" >/dev/null
}

if RAGREP_AUTH_TOKEN="" compose config -q 2>"$work/no-token"; then
    echo "Compose accepted an empty access token" >&2
    exit 1
fi
grep -q RAGREP_AUTH_TOKEN "$work/no-token"
if [[ "${1:-}" == --source ]]; then
    compose build server
fi
compose up -d server
connect_server
compose exec -T server ragrep --version | grep -Fx 'ragrep 0.1.2'
compose exec -T server uname -m
expect_http 200 /ready
expect_http 503 /ready/loaded
expect_http 401 '/search?q=test'
expect_http 401 /knowledge/reload -X POST -H 'Authorization: Bearer invalid'
compose run --rm -T publisher
expect_http 200 /knowledge/reload -X POST "${auth[@]}"
first=$(jq -er .runtime.generation "$work/body")
check_original
expect_http 405 /knowledge/records/handbook/rate-limits -X DELETE "${auth[@]}"
expect_http 405 /knowledge/sources/test -X DELETE "${auth[@]}"
compose run --rm -T publisher tar -C /app/data -cf - index >"$work/index.tar"

# A running bind mount can retain the old file contents. Publish a new snapshot.
cp -p "$RAGREP_RECORDS_FILE" "$work/updated.jsonl"
export RAGREP_RECORDS_FILE="$work/updated.jsonl"
echo '{"id":"probe","content":"Additional record for reload verification."}' >>"$RAGREP_RECORDS_FILE"
compose run --rm -T publisher
check_original
expect_http 200 /knowledge/reload -X POST "${auth[@]}"
jq -e --arg id "$first" '.runtime.generation != $id and .runtime.chunks == 9' "$work/body" >/dev/null
expect_http 200 '/search?q=Additional&mode=grep' "${auth[@]}"
jq -e '.results[0].record_id == "probe"' "$work/body" >/dev/null
expect_http 200 "/admin/generations/$first/activate" -X POST "${auth[@]}"
check_original
# A failed reload must preserve the last good generation in memory.
compose run --rm -T publisher sh -ec 'echo missing-generation > /app/data/index/CURRENT'
expect_http 500 /knowledge/reload -X POST "${auth[@]}"
check_original
expect_http 200 "/admin/generations/$first/activate" -X POST "${auth[@]}"

# Hold the volume lock until the restart. A competing publisher must exit 75.
compose exec -T -d server flock /app/data/publisher.lock sh -ec 'touch /app/data/locked && sleep 60'
compose exec -T server timeout 10 sh -ec 'until test -f /app/data/locked; do sleep 0.1; done'
code=0
compose run --rm -T publisher true || code=$?
[[ "$code" == 75 ]]
compose restart server
connect_server
check_original

# Recover into a fresh volume after discarding only this test project's data.
compose down -v
export RAGREP_RECORDS_FILE="$work/records.jsonl"
compose run --rm -T publisher tar -C /app/data -xf - <"$work/index.tar"
compose up -d --wait --wait-timeout 60 server
connect_server
check_original
echo "Compose checks passed for $project"
