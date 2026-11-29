#!/usr/bin/env bash
# Release-only load harness for `ragrep serve` (invoked by `make load`).
#
# Profiles:
#   smoke  - quick harness validation on a support-shaped synthetic corpus.
#   broad  - local measurement matrix across corpus sizes and dense backends.
#   scale  - large synthetic dense HNSW matrix for capacity measurements.
#   custom - operator-selected corpus sizes/backends/scenarios.
#
# This is a local calibration harness, not production capacity proof.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
perf_dir="$(cd "$here/.." && pwd)"
rust_dir="$(cd "$perf_dir/../.." && pwd)"
lib_dir="$perf_dir/lib"
source "$lib_dir/shell.sh"
source "$perf_dir/adapters/invoke.sh"
profile="${LOAD_PROFILE:-smoke}"
out_root="${LOAD_OUT_DIR:-$here/out}"
load_work_dir="${LOAD_WORK_DIR:-}"
reuse_generated="${LOAD_REUSE_GENERATED:-0}"
load_export_bundle="${LOAD_EXPORT_BUNDLE:-auto}"
port="${PORT:-8080}"
base="http://127.0.0.1:${port}"
duration="${DURATION:-30s}"
ready_timeout_seconds="${LOAD_READY_TIMEOUT_SECONDS:-20}"
python_bin="${PYTHON:-python}"
k6_bin="${K6:-k6}"
embedding_mode="${LOAD_EMBEDDING_MODE:-}"
embed_dim="${LOAD_EMBED_DIM:-3072}"
batch_legs="${LOAD_BATCH_LEGS:-2}"
systems="${LOAD_SYSTEMS:-ragrep}"
adapter_modes="${LOAD_ADAPTER_MODES:-vector,vector_filtered,vector_batch,vector_filtered_batch}"
adapter_batch_size="${LOAD_ADAPTER_BATCH_SIZE:-16}"
adapter_filter="${LOAD_ADAPTER_FILTER:-portal_id=800}"
adapter_timeout_seconds="${LOAD_ADAPTER_TIMEOUT_SECONDS:-0}"
memory_interval_ms="${LOAD_MEMORY_INTERVAL_MS:-1000}"
idle_memory_seconds="${LOAD_IDLE_MEMORY_SECONDS:-2}"
keep_raw="${LOAD_KEEP_RAW:-0}"
keep_failed_raw="${LOAD_KEEP_FAILED_RAW:-0}"
hnsw_ef_construction="${LOAD_HNSW_EF_CONSTRUCTION:-200}"
hnsw_ef_search="${LOAD_HNSW_EF_SEARCH:-512}"
hnsw_exact_candidate_limit="${LOAD_HNSW_EXACT_CANDIDATE_LIMIT:-}"
load_query_file="${LOAD_QUERY_FILE:-}"
load_queries="${LOAD_QUERIES:-}"
load_grep_query_file="${LOAD_GREP_QUERY_FILE:-$here/queries_grep_literal.txt}"
load_grep_queries="${LOAD_GREP_QUERIES:-}"

case "$profile" in
  smoke|broad|scale|custom) ;;
  *)
    echo "LOAD_PROFILE must be smoke, broad, scale, or custom (got: $profile)" >&2
    exit 2
    ;;
esac
case "$load_export_bundle" in
  auto|0|1) ;;
  *)
    echo "LOAD_EXPORT_BUNDLE must be auto, 0, or 1 (got: $load_export_bundle)" >&2
    exit 2
    ;;
esac

require_python
require_positive_int LOAD_EMBED_DIM "$embed_dim"
require_positive_int LOAD_READY_TIMEOUT_SECONDS "$ready_timeout_seconds"
require_int_range LOAD_BATCH_LEGS "$batch_legs" 1 10
require_positive_int LOAD_ADAPTER_BATCH_SIZE "$adapter_batch_size"
require_nonneg_number LOAD_ADAPTER_TIMEOUT_SECONDS "$adapter_timeout_seconds"
require_nonneg_int LOAD_MEMORY_INTERVAL_MS "$memory_interval_ms"
require_nonneg_number LOAD_IDLE_MEMORY_SECONDS "$idle_memory_seconds"
require_flag01 LOAD_KEEP_RAW "$keep_raw"
require_flag01 LOAD_KEEP_FAILED_RAW "$keep_failed_raw"
require_positive_int LOAD_HNSW_EF_CONSTRUCTION "$hnsw_ef_construction"
require_positive_int LOAD_HNSW_EF_SEARCH "$hnsw_ef_search"
if [ -n "$hnsw_exact_candidate_limit" ]; then
  require_positive_int LOAD_HNSW_EXACT_CANDIDATE_LIMIT "$hnsw_exact_candidate_limit"
fi

has_adapter_system() {
  for system in $(split_csv "$systems"); do
    if [ "$system" != "ragrep" ]; then
      return 0
    fi
  done
  return 1
}

should_export_bundle() {
  case "$load_export_bundle" in
    1) return 0 ;;
    0) return 1 ;;
    auto) has_adapter_system ;;
  esac
}

for system in $(split_csv "$systems"); do
  case "$system" in
    ragrep|qdrant|weaviate|milvus|chroma|lancedb|hnswlib|faiss|usearch|turbovec) ;;
    *)
      echo "LOAD_SYSTEMS supports ragrep, qdrant, weaviate, milvus, chroma, lancedb, hnswlib, faiss, usearch, and turbovec (got: $system)" >&2
      exit 2
      ;;
  esac
done
if [ "$load_export_bundle" = "0" ] && has_adapter_system; then
  echo "LOAD_EXPORT_BUNDLE=0 is only valid when LOAD_SYSTEMS contains ragrep only" >&2
  exit 2
fi

if has_system ragrep; then
  find_k6
fi

case "$profile" in
  smoke)
    corpus_sizes="${LOAD_CORPUS_SIZES:-120}"
    dense_kinds="${LOAD_DENSE_KINDS:-flat}"
    scenarios="${LOAD_SCENARIOS:-semantic,hybrid,grep,filtered,batch}"
    default_rps_semantic=1
    default_rps_hybrid=1
    default_rps_grep=1
    default_rps_filtered=1
    default_rps_batch=1
    ;;
  broad)
    corpus_sizes="${LOAD_CORPUS_SIZES:-1000,10000,50000}"
    dense_kinds="${LOAD_DENSE_KINDS:-flat,hnsw}"
    scenarios="${LOAD_SCENARIOS:-semantic,hybrid,grep,filtered,batch}"
    default_rps_semantic=200
    default_rps_hybrid=50
    default_rps_grep=50
    default_rps_filtered=25
    default_rps_batch=25
    ;;
  scale)
    corpus_sizes="${LOAD_CORPUS_SIZES:-100000,300000,1000000}"
    dense_kinds="${LOAD_DENSE_KINDS:-hnsw}"
    scenarios="${LOAD_SCENARIOS:-semantic,hybrid,filtered,batch}"
    default_rps_semantic=50
    default_rps_hybrid=50
    default_rps_grep=50
    default_rps_filtered=25
    default_rps_batch=25
    ;;
  custom)
    corpus_sizes="${LOAD_CORPUS_SIZES:-1000}"
    dense_kinds="${LOAD_DENSE_KINDS:-flat}"
    scenarios="${LOAD_SCENARIOS:-semantic,hybrid,grep,filtered,batch}"
    default_rps_semantic=200
    default_rps_hybrid=50
    default_rps_grep=50
    default_rps_filtered=25
    default_rps_batch=25
    ;;
esac

if [ -z "$embedding_mode" ]; then
  if [ "$profile" = "scale" ]; then
    embedding_mode="synthetic_dense"
  else
    embedding_mode="hash"
  fi
fi

case "$embedding_mode" in
  hash|fastembed|synthetic_dense) ;;
  *)
    echo "LOAD_EMBEDDING_MODE must be hash, fastembed, or synthetic_dense (got: $embedding_mode)" >&2
    exit 2
    ;;
esac

adapter_rps="${LOAD_ADAPTER_RPS:-${RPS_SEMANTIC:-$default_rps_semantic}}"
case "$adapter_rps" in
  ''|*[!0-9]*)
    echo "LOAD_ADAPTER_RPS must be a non-negative integer (got: $adapter_rps)" >&2
    exit 2
    ;;
esac

if [ -n "${RAGREP_CONFIG:-}" ]; then
  corpus_sizes="external"
  dense_kinds="external"
fi

run_id="$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="$out_root/$run_id"
mkdir -p "$run_dir"

build_ragrep "$rust_dir" "$embedding_mode"

if [ -n "$load_work_dir" ]; then
  work="$load_work_dir"
  mkdir -p "$work"
else
  work="$(mktemp -d)"
fi
serve_pid=""
cleanup() {
  if [ -n "$serve_pid" ]; then
    kill "$serve_pid" 2>/dev/null || true
    wait "$serve_pid" 2>/dev/null || true
  fi
  if [ -z "$load_work_dir" ]; then
    rm -rf "$work"
  fi
}
trap cleanup EXIT

auth_mode="open"
serve_env=(-u RAGREP_API_KEYS_FILE -u RAGREP_PROFILE)
if [ -n "${RAGREP_AUTH_TOKEN:-}" ]; then
  auth_mode="bearer"
  export RAGREP_AUTH_MODE=bearer
else
  serve_env+=(-u RAGREP_AUTH_MODE -u RAGREP_AUTH_TOKEN)
fi

scenario_script() {
  case "$1" in
    semantic) echo "$here/scenarios/semantic.js" ;;
    hybrid) echo "$here/scenarios/hybrid.js" ;;
    grep) echo "$here/scenarios/grep.js" ;;
    filtered) echo "$here/scenarios/filtered.js" ;;
    batch) echo "$here/scenarios/batch.js" ;;
    *)
      echo "unknown scenario: $1" >&2
      return 2
      ;;
  esac
}

scenario_rps() {
  case "$1" in
    semantic) echo "${RPS_SEMANTIC:-$default_rps_semantic}" ;;
    hybrid) echo "${RPS_HYBRID:-$default_rps_hybrid}" ;;
    grep) echo "${RPS_GREP:-$default_rps_grep}" ;;
    filtered) echo "${RPS_FILTERED:-$default_rps_filtered}" ;;
    batch) echo "${RPS_BATCH:-$default_rps_batch}" ;;
    *) return 2 ;;
  esac
}

now_seconds() {
  "$python_bin" -c 'import time; print(f"{time.time():.6f}")'
}

write_ready_timing() {
  local case_dir="$1"
  local started="$2"
  local ready_at="$3"
  "$python_bin" - "$case_dir/ready_timing.json" "$started" "$ready_at" <<'PY'
import json
import sys

out, started, ready_at = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with open(out, "w", encoding="utf-8") as handle:
    json.dump(
        {
            "serve_start_unix": started,
            "ready_unix": ready_at,
            "time_to_ready_seconds": max(0.0, ready_at - started),
        },
        handle,
        indent=2,
        sort_keys=True,
    )
    handle.write("\n")
PY
}

start_memory_watch() {
  local case_dir="$1"
  local label="$2"
  local pid="$3"
  if [ "$memory_interval_ms" -le 0 ]; then
    echo ""
    return 0
  fi
  "$python_bin" "$lib_dir/memory.py" watch \
    --pid "$pid" \
    --label "$label" \
    --interval-ms "$memory_interval_ms" \
    --csv "$case_dir/memory_${label}.csv" \
    --summary "$case_dir/memory_${label}.json" \
    >/dev/null 2>&1 &
  echo "$!"
}

stop_memory_watch() {
  local pid="${1:-}"
  if [ -z "$pid" ]; then
    return 0
  fi
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

write_disk_summary() {
  local case_dir="$1"
  local data_dir="${2:-}"
  local bundle_dir="${3:-}"
  local -a disk_args
  disk_args=(--out "$case_dir/disk.json" --path "case=$case_dir")
  if [ -n "$data_dir" ]; then
    disk_args+=(--path "work=$data_dir" --path "index=$data_dir/index")
  fi
  if [ -n "$bundle_dir" ]; then
    disk_args+=(--path "bundle=$bundle_dir")
  fi
  "$python_bin" "$lib_dir/disk.py" "${disk_args[@]}" || true
}

compact_case_reports() {
  local case_dir="$1"
  local reports_dir="$run_dir/reports/cases/$(basename "$case_dir")"
  mkdir -p "$reports_dir"
  for file in \
    case.json \
    corpus.json \
    ready.json \
    ready_timing.json \
    disk.json \
    ingest.log \
    memory_ingest.json \
    memory_server.json \
    memory_idle.json \
    metrics_after.prom \
    metrics_before.prom
  do
    copy_if_exists "$case_dir/$file" "$reports_dir/$file"
  done
  for scenario in $(split_csv "$scenarios"); do
    copy_if_exists "$case_dir/${scenario}.json" "$reports_dir/${scenario}.json"
    copy_if_exists "$case_dir/${scenario}.status" "$reports_dir/${scenario}.status"
    copy_if_exists "$case_dir/memory_${scenario}.json" "$reports_dir/memory_${scenario}.json"
    copy_if_exists "$case_dir/metrics_before_${scenario}.prom" "$reports_dir/metrics_before_${scenario}.prom"
    copy_if_exists "$case_dir/metrics_after_${scenario}.prom" "$reports_dir/metrics_after_${scenario}.prom"
  done
  if [ -d "$case_dir/systems" ]; then
    find "$case_dir/systems" -type f \( \
      -name 'case.json' -o \
      -name 'load-*.json' -o \
      -name 'memory_summary.json' \
    \) | while IFS= read -r src; do
      local rel="${src#"$case_dir/"}"
      copy_if_exists "$src" "$reports_dir/$rel"
    done
  fi
}

cleanup_run_artifacts() {
  local removed=0
  local retained=0
  local case_dir status
  for case_dir in "$run_dir"/corpus-*; do
    [ -d "$case_dir" ] || continue
    compact_case_reports "$case_dir"
    if [ "$keep_raw" = "1" ]; then
      retained=$((retained + 1))
      continue
    fi
    status="$("$python_bin" - "$case_dir" <<'PY'
import json
import sys
from pathlib import Path

case_dir = Path(sys.argv[1])


def meta_status(path):
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status", "complete")
    except Exception:
        return "unknown"


# A case counts as failed for retention if its pre-load stages failed, any k6
# scenario recorded a non-ok status, or any competitor adapter did not complete.
meta_path = case_dir / "case.json"
status = meta_status(meta_path) if meta_path.exists() else "unknown"
if status == "complete":
    for status_file in case_dir.glob("*.status"):
        try:
            ok = status_file.read_text(encoding="utf-8").strip() == "ok"
        except Exception:
            ok = False
        if not ok:
            status = "failed"
            break
if status == "complete":
    for adapter_meta in case_dir.glob("systems/*/case.json"):
        if meta_status(adapter_meta) != "complete":
            status = "failed"
            break
print(status)
PY
)"
    if [ "$status" != "complete" ] && [ "$keep_failed_raw" = "1" ]; then
      retained=$((retained + 1))
      continue
    fi
    rm -rf "$case_dir"
    removed=$((removed + 1))
  done

  echo "compacted load artifacts: removed_raw_cases=$removed retained_raw_cases=$retained reports=$run_dir/reports"
}

run_case() {
  local corpus_size="$1"
  local dense_kind="$2"
  local case_name="corpus-${corpus_size}-dense-${dense_kind}"
  local case_dir="$run_dir/$case_name"
  local config="${RAGREP_CONFIG:-}"
  local generated_meta=""
  local rerank_mode="external"
  local case_embedding_mode="$embedding_mode"
  local case_runtime_dim=""
  local case_dim_expansion=""
  local case_hnsw_ef_construction=""
  local case_hnsw_ef_search=""
  local case_hnsw_exact_candidate_limit=""
  local chunks=0
  local generation=""
  local bundle_exported=0
  local case_scenarios=""
  local data_dir=""
  local bundle_dir="$case_dir/bundle"
  local queries_tsv="$bundle_dir/queries.tsv"
  mkdir -p "$case_dir"

  if has_system ragrep; then
    case_scenarios="$scenarios"
  fi

  write_case_metadata() {
    local status="$1"
    local failure_stage="${2:-}"
    local failure_reason="${3:-}"
    "$python_bin" "$here/write_case_meta.py" \
      --out "$case_dir/case.json" \
      --profile "$profile" \
      --corpus-size "$corpus_size" \
      --dense-kind "$dense_kind" \
      --config "$config" \
      --chunks "$chunks" \
      --generation "$generation" \
      --auth-mode "$auth_mode" \
      --rerank-mode "$rerank_mode" \
      --embedding-mode "$case_embedding_mode" \
      --runtime-dim "$case_runtime_dim" \
      --dim-expansion "$case_dim_expansion" \
      --duration "$duration" \
      --scenarios "$case_scenarios" \
      --batch-legs "$batch_legs" \
      --systems "$systems" \
      --adapter-modes "$adapter_modes" \
      --adapter-rps "$adapter_rps" \
      --adapter-batch-size "$adapter_batch_size" \
      --adapter-filter "$adapter_filter" \
      --adapter-timeout-seconds "$adapter_timeout_seconds" \
      --memory-interval-ms "$memory_interval_ms" \
      --idle-memory-seconds "$idle_memory_seconds" \
      --bundle-exported "$bundle_exported" \
      --work-dir "$load_work_dir" \
      --reuse-generated "$reuse_generated" \
      --hnsw-ef-construction "$case_hnsw_ef_construction" \
      --hnsw-ef-search "$case_hnsw_ef_search" \
      --hnsw-exact-candidate-limit "$case_hnsw_exact_candidate_limit" \
      --status "$status" \
      --failure-stage "$failure_stage" \
      --failure-reason "$failure_reason" \
      --command "make load"
  }

  record_case_failure() {
    local failure_stage="$1"
    local failure_reason="$2"
    if [ -n "$serve_pid" ]; then
      kill "$serve_pid" 2>/dev/null || true
      wait "$serve_pid" 2>/dev/null || true
      serve_pid=""
    fi
    write_disk_summary "$case_dir" "$data_dir" "$bundle_dir"
    write_case_metadata "failed" "$failure_stage" "$failure_reason"
    "$python_bin" "$here/summarize.py" --run-dir "$run_dir" || true
    if [ "$profile" = "smoke" ]; then
      return 1
    fi
    return 0
  }

  if [ -z "$config" ]; then
    case_hnsw_ef_construction="$hnsw_ef_construction"
    case_hnsw_ef_search="$hnsw_ef_search"
    case_hnsw_exact_candidate_limit="$hnsw_exact_candidate_limit"
    if [ "$embedding_mode" = "fastembed" ]; then
      case_runtime_dim="$embed_dim"
      case_dim_expansion="tile"
    elif [ "$embedding_mode" = "synthetic_dense" ]; then
      case_runtime_dim="$embed_dim"
    fi
    local candidate_limit_key="${hnsw_exact_candidate_limit:-unlimited}"
    data_dir="$work/${case_name}-${embedding_mode}-${embed_dim}-ef${hnsw_ef_construction}-${hnsw_ef_search}-limit${candidate_limit_key}"
    config="$data_dir/config.toml"
    local generated_work_meta="$data_dir/corpus.json"
    generated_meta="$case_dir/corpus.json"
    rerank_mode="none"
    if [ "$reuse_generated" = "1" ] && [ -f "$config" ] && [ -f "$data_dir/index/CURRENT" ]; then
      echo "reusing generated corpus/index: $data_dir"
      if [ -f "$generated_work_meta" ]; then
        cp "$generated_work_meta" "$generated_meta"
      fi
    else
      echo "generating support-shaped corpus: chunks=$corpus_size dense=$dense_kind embedding=$embedding_mode"
      set +e
      "$python_bin" "$here/generate_corpus.py" \
        --chunks "$corpus_size" \
        --dense-kind "$dense_kind" \
        --embedding-mode "$embedding_mode" \
        --embed-dim "$embed_dim" \
        --hnsw-ef-construction "$hnsw_ef_construction" \
        --hnsw-ef-search "$hnsw_ef_search" \
        ${hnsw_exact_candidate_limit:+--hnsw-exact-candidate-limit $hnsw_exact_candidate_limit} \
        --raw-dir "$data_dir/raw" \
        --index-dir "$data_dir/index" \
        --config "$config" \
        --meta "$generated_work_meta"
      local generate_status=$?
      set -e
      if [ "$generate_status" -ne 0 ]; then
        record_case_failure "generate" "generate_corpus exited $generate_status"
        return $?
      fi
      cp "$generated_work_meta" "$generated_meta"
      echo "ingesting $case_name..."
      set +e
      "$bin" ingest --config "$config" > >(tee "$case_dir/ingest.log") 2>&1 &
      local ingest_pid=$!
      local ingest_memory_pid
      ingest_memory_pid="$(start_memory_watch "$case_dir" "ingest" "$ingest_pid")"
      wait "$ingest_pid"
      local ingest_status=$?
      stop_memory_watch "$ingest_memory_pid"
      set -e
      if [ "$ingest_status" -ne 0 ]; then
        record_case_failure "ingest" "ragrep ingest exited $ingest_status"
        return $?
      fi
    fi
  else
    case_embedding_mode="external"
    echo "using external RAGREP_CONFIG=$config"
  fi

  echo "starting ragrep serve on port ${port} for $case_name (auth=$auth_mode)..."
  local serve_start_unix server_memory_pid
  serve_start_unix="$(now_seconds)"
  env "${serve_env[@]}" "$bin" serve --host 127.0.0.1 --port "${port}" --config "$config" \
    >"$case_dir/server.log" 2>&1 &
  serve_pid=$!
  server_memory_pid="$(start_memory_watch "$case_dir" "server" "$serve_pid")"

  if ! wait_ready "$ready_timeout_seconds"; then
    kill "$serve_pid" 2>/dev/null || true
    wait "$serve_pid" 2>/dev/null || true
    serve_pid=""
    stop_memory_watch "$server_memory_pid"
    record_case_failure "serve_ready" "server did not become ready within ${ready_timeout_seconds}s"
    return $?
  fi
  local ready_unix
  ready_unix="$(now_seconds)"
  write_ready_timing "$case_dir" "$serve_start_unix" "$ready_unix"
  local ready_body
  ready_body="$(curl -fsS "$base/ready")"
  printf '%s\n' "$ready_body" >"$case_dir/ready.json"
  chunks="$(ready_chunks "$ready_body")"
  generation="$(ready_generation "$ready_body")"
  if [ -z "$chunks" ] || [ "$chunks" -eq 0 ] || [ -z "$generation" ]; then
    echo "index is not loaded (chunks=${chunks:-0}, generation=${generation:-none}); refusing to load-test." >&2
    record_case_failure "runtime_ready" "index not loaded: chunks=${chunks:-0} generation=${generation:-none}"
    return $?
  fi
  echo "index ready: ${chunks} chunks, generation=${generation}"
  if "$python_bin" -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) > 0 else 1)' "$idle_memory_seconds"; then
    local idle_memory_pid
    idle_memory_pid="$(start_memory_watch "$case_dir" "idle" "$serve_pid")"
    sleep "$idle_memory_seconds"
    stop_memory_watch "$idle_memory_pid"
  fi

  curl -fsS "$base/metrics" >"$case_dir/metrics_before.prom" || true

  if should_export_bundle; then
    bundle_exported=1
    mkdir -p "$bundle_dir"
    "$python_bin" "$lib_dir/bundle.py" queries --src "$here/queries.txt" --out "$queries_tsv" >"$case_dir/write-queries.log"
    "$python_bin" "$lib_dir/bundle.py" empty-qrels --out "$bundle_dir/qrels.json"
    "$bin" bench export-vectors --config "$config" --out "$bundle_dir/vectors.jsonl" >"$case_dir/export-vectors.log" 2>&1
    "$python_bin" "$lib_dir/bundle.py" documents --vectors "$bundle_dir/vectors.jsonl" --out "$bundle_dir/documents.jsonl" >"$case_dir/write-documents.log"
    "$bin" bench embed-queries --config "$config" --queries "$queries_tsv" --out "$bundle_dir/query_vectors.jsonl" >"$case_dir/embed-queries.log" 2>&1
  else
    echo "skipping adapter bundle export: LOAD_SYSTEMS=$systems LOAD_EXPORT_BUNDLE=$load_export_bundle"
  fi

  write_case_metadata "complete"
  if [ "$bundle_exported" = "1" ]; then
    cp "$case_dir/case.json" "$bundle_dir/case.json"
  fi

  local failures=0
  if has_system ragrep; then
    for scenario in $(split_csv "$scenarios"); do
      local script rps json status
      script="$(scenario_script "$scenario")"
      rps="$(scenario_rps "$scenario")"
      json="$case_dir/${scenario}.json"
      status="$case_dir/${scenario}.status"
      echo "running k6 scenario=$scenario rps=$rps duration=$duration"
      curl -fsS "$base/metrics" >"$case_dir/metrics_before_${scenario}.prom" || true
      local scenario_memory_pid scenario_memory_status
      scenario_memory_pid="$(start_memory_watch "$case_dir" "$scenario" "$serve_pid")"
      if "$k6_bin" run \
        -e BASE_URL="$base" \
        -e DURATION="$duration" \
        -e RPS="$rps" \
        -e LOAD_BATCH_LEGS="$batch_legs" \
        -e LOAD_QUERY_FILE="$load_query_file" \
        -e LOAD_QUERIES="$load_queries" \
        -e LOAD_GREP_QUERY_FILE="$load_grep_query_file" \
        -e LOAD_GREP_QUERIES="$load_grep_queries" \
        -e LOAD_GREP_FILTER="${LOAD_GREP_FILTER:-}" \
        -e LOAD_GREP_TOTAL_MATCHES="${LOAD_GREP_TOTAL_MATCHES:-}" \
        -e LOAD_P99_MS="${LOAD_P99_MS:-}" \
        -e RAGREP_AUTH_TOKEN="${RAGREP_AUTH_TOKEN:-}" \
        --summary-trend-stats "min,avg,med,p(50),p(90),p(95),p(99),max" \
        --summary-export "$json" \
        "$script"; then
        echo "ok" >"$status"
        scenario_memory_status="complete"
      else
        echo "failed" >"$status"
        scenario_memory_status="failed"
        failures=$((failures + 1))
        echo "scenario failed: $scenario (recorded; continuing)" >&2
      fi
      stop_memory_watch "$scenario_memory_pid"
      curl -fsS "$base/metrics" >"$case_dir/metrics_after_${scenario}.prom" || true
    done
  fi

  curl -fsS "$base/metrics" >"$case_dir/metrics_after.prom" || true
  kill "$serve_pid" 2>/dev/null || true
  wait "$serve_pid" 2>/dev/null || true
  stop_memory_watch "$server_memory_pid"
  serve_pid=""

  if [ "$bundle_exported" = "1" ] && has_adapter_system; then
    run_competitor_adapters "$case_dir" "$case_name" \
      "load_${run_id}_${case_name//-/_}" "$bundle_dir" "case=$case_name"
  fi

  write_disk_summary "$case_dir" "$data_dir" "$bundle_dir"
  "$python_bin" "$here/summarize.py" --run-dir "$run_dir"

  if [ "$profile" = "smoke" ] && [ "$failures" -ne 0 ]; then
    return 1
  fi
}

echo "load profile: $profile"
echo "run output: $run_dir"
echo "corpus sizes: $corpus_sizes"
echo "dense kinds: $dense_kinds"
echo "scenarios: $scenarios"
echo "systems: $systems"
echo "embedding mode: $embedding_mode"
echo "work dir: ${load_work_dir:-<temp>}"
echo "reuse generated index: $reuse_generated"
echo "export adapter bundle: $load_export_bundle"
echo "ready timeout seconds: $ready_timeout_seconds"
echo "batch legs: $batch_legs"
echo "adapter modes: $adapter_modes"
echo "adapter rps: $adapter_rps"
echo "adapter batch size: $adapter_batch_size"
echo "adapter filter: $adapter_filter"
echo "adapter timeout seconds: $adapter_timeout_seconds"
echo "memory interval ms: $memory_interval_ms"
echo "idle memory seconds: $idle_memory_seconds"
echo "keep raw artifacts: $keep_raw"
echo "keep failed raw artifacts: $keep_failed_raw"
echo "hnsw ef_construction: $hnsw_ef_construction"
echo "hnsw ef_search: $hnsw_ef_search"
echo "hnsw exact candidate limit: ${hnsw_exact_candidate_limit:-unlimited}"

for corpus_size in $(split_csv "$corpus_sizes"); do
  for dense_kind in $(split_csv "$dense_kinds"); do
    run_case "$corpus_size" "$dense_kind"
  done
done

"$python_bin" "$here/summarize.py" --run-dir "$run_dir"
cleanup_run_artifacts
echo "done - reports in $run_dir/"
