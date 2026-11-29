#!/usr/bin/env bash
# Standard-dataset retrieval quality + load benchmark for ragrep.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
perf_dir="$(cd "$here/.." && pwd)"
rust_dir="$(cd "$perf_dir/../.." && pwd)"
source "$perf_dir/lib/shell.sh"
source "$perf_dir/adapters/invoke.sh"
profile="${BENCH_PROFILE:-smoke}"
out_root="${BENCH_OUT_DIR:-$here/out}"
data_root="${BENCH_DATA_DIR:-$here/data}"
matrix_file="${BENCH_MATRIX:-$here/matrix.json}"
shared_embed_cache_root="${BENCH_SHARED_EMBED_CACHE_DIR:-$out_root/.embed-cache}"
python_bin="${PYTHON:-python}"
k6_bin="${K6:-k6}"
port="${PORT:-18180}"
base="http://127.0.0.1:${port}"
datasets="${BENCH_DATASETS:-scifact,nfcorpus,fiqa}"
dense_kinds="${BENCH_DENSE_KINDS:-hnsw}"
hnsw_ef_construction="${BENCH_HNSW_EF_CONSTRUCTION:-200}"
hnsw_ef_search="${BENCH_HNSW_EF_SEARCH:-512}"
hnsw_exact_candidate_limit="${BENCH_HNSW_EXACT_CANDIDATE_LIMIT:-}"
embedding_mode="${BENCH_EMBEDDING_MODE:-fastembed}"
fastembed_model="${BENCH_FASTEMBED_MODEL:-all-MiniLM-L6-v2}"
embed_dim="${BENCH_EMBED_DIM:-3072}"
voyage_model="${BENCH_VOYAGE_MODEL:-voyage-4-large}"
voyage_runtime_dim="${BENCH_VOYAGE_RUNTIME_DIM:-0}"
eval_modes="${BENCH_EVAL_MODES-semantic,hybrid,grep}"
load_modes="${BENCH_LOAD_MODES-semantic,hybrid}"
systems="${BENCH_SYSTEMS:-ragrep}"
split_override="${BENCH_SPLIT:-}"
ragrep_load_cache="${BENCH_RAGREP_LOAD_CACHE:-warm}"
bench_filter="${BENCH_FILTER:-folder_id=beir-0}"
bench_batch_legs="${BENCH_BATCH_LEGS:-2}"
adapter_modes="${BENCH_ADAPTER_MODES:-vector}"
keep_raw="${BENCH_KEEP_RAW:-0}"
keep_failed_raw="${BENCH_KEEP_FAILED_RAW:-0}"

case "$profile" in
  smoke)
    doc_limit="${BENCH_DOC_LIMIT:-1000}"
    query_limit="${BENCH_QUERY_LIMIT:-20}"
    duration="${BENCH_DURATION:-1s}"
    rps="${BENCH_RPS:-1}"
    ;;
  standard)
    doc_limit="${BENCH_DOC_LIMIT:-10000}"
    query_limit="${BENCH_QUERY_LIMIT:-100}"
    duration="${BENCH_DURATION:-30s}"
    rps="${BENCH_RPS:-25}"
    ;;
  full)
    doc_limit="${BENCH_DOC_LIMIT:-0}"
    query_limit="${BENCH_QUERY_LIMIT:-0}"
    duration="${BENCH_DURATION:-60s}"
    rps="${BENCH_RPS:-50}"
    ;;
  *)
    echo "BENCH_PROFILE must be smoke, standard, or full (got: $profile)" >&2
    exit 2
    ;;
esac

case "$embedding_mode" in
  hash|fastembed|voyage) ;;
  *)
    echo "BENCH_EMBEDDING_MODE must be hash, fastembed, or voyage (got: $embedding_mode)" >&2
    exit 2
    ;;
esac

case "$ragrep_load_cache" in
  warm|quality|disabled) ;;
  *)
    echo "BENCH_RAGREP_LOAD_CACHE must be warm, quality, or disabled (got: $ragrep_load_cache)" >&2
    exit 2
    ;;
esac

# Shared adapter invocation contract (perf/adapters/invoke.sh).
adapter_rps="$rps"
adapter_filter="$bench_filter"
adapter_batch_size="$bench_batch_legs"
adapter_timeout_seconds="${BENCH_ADAPTER_TIMEOUT_SECONDS:-0}"
memory_interval_ms="${BENCH_MEMORY_INTERVAL_MS:-1000}"

require_python
require_nonneg_number BENCH_ADAPTER_TIMEOUT_SECONDS "$adapter_timeout_seconds"
require_nonneg_int BENCH_MEMORY_INTERVAL_MS "$memory_interval_ms"
require_flag01 BENCH_KEEP_RAW "$keep_raw"
require_flag01 BENCH_KEEP_FAILED_RAW "$keep_failed_raw"
if [ "$datasets" = "matrix" ]; then
  datasets="$("$python_bin" "$here/matrix.py" --matrix "$matrix_file" --list datasets --csv)"
fi
systems_words=" ${systems//,/ } "
need_k6=0
if [ -n "$(printf '%s' "$load_modes" | tr -d ' ,')" ]; then
  case "$systems_words" in
    *" ragrep "*) need_k6=1 ;;
  esac
fi
if [ "$need_k6" -eq 1 ]; then
  find_k6
fi

abs_path() {
  "$python_bin" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1"
}

dataset_split() {
  local dataset="$1"
  local value
  if [ -n "$split_override" ]; then
    printf '%s\n' "$split_override"
    return
  fi
  if value="$("$python_bin" "$here/matrix.py" --matrix "$matrix_file" --dataset-split "$dataset" 2>/dev/null)"; then
    printf '%s\n' "$value"
  else
    printf '%s\n' "test"
  fi
}

git_value() {
  git "$@" 2>/dev/null || true
}

count_regular_files() {
  local dir="$1"
  if [ ! -d "$dir" ]; then
    printf '0\n'
    return
  fi
  find "$dir" -maxdepth 1 -type f -print 2>/dev/null | wc -l | tr -d '[:space:]'
}

shared_embed_cache_key() {
  local prepared="$1"
  "$python_bin" - "$prepared" <<'PY'
import json
import pathlib
import re
import sys

prepared = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
parts = [
    prepared.get("embedding_mode") or "unknown",
    prepared.get("model_name") or "unknown",
    str(prepared.get("runtime_dim") or "native"),
    prepared.get("dim_expansion") or "none",
]
slug = re.sub(r"[^A-Za-z0-9_.=-]+", "_", "--".join(parts)).strip("_")
print(slug or "default")
PY
}

seed_shared_embed_cache() {
  local shared_dir="$1"
  local index_dir="$2"
  local log_path="$3"
  local files
  files="$(count_regular_files "$shared_dir")"
  if [ "$files" -gt 0 ]; then
    mkdir -p "$index_dir/embed_cache"
    find "$shared_dir" -maxdepth 1 -type f -exec cp -p {} "$index_dir/embed_cache/" \;
    printf 'seeded shared embed cache: dir=%s files=%s\n' "$shared_dir" "$files" | tee "$log_path"
    return 0
  fi
  printf 'seeded shared embed cache: dir=%s files=0\n' "$shared_dir" | tee "$log_path"
  return 1
}

save_shared_embed_cache() {
  local index_dir="$1"
  local shared_dir="$2"
  local log_path="$3"
  local source_dir="$index_dir/embed_cache"
  local files
  if [ -d "$source_dir" ]; then
    mkdir -p "$shared_dir"
    find "$source_dir" -maxdepth 1 -type f -exec cp -p {} "$shared_dir/" \;
  fi
  files="$(count_regular_files "$shared_dir")"
  printf 'saved shared embed cache: dir=%s files=%s\n' "$shared_dir" "$files" | tee -a "$log_path"
}

run_id="$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="$out_root/$run_id"
work="$(mktemp -d)"
serve_pid=""
mkdir -p "$run_dir" "$shared_embed_cache_root"
shared_embed_cache_root="$(cd "$shared_embed_cache_root" && pwd)"

cleanup() {
  if [ -n "$serve_pid" ]; then
    kill "$serve_pid" 2>/dev/null || true
    wait "$serve_pid" 2>/dev/null || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT

build_ragrep "$rust_dir" "$embedding_mode"

echo "benchmark profile: $profile"
echo "run output: $run_dir"
echo "datasets: $datasets"
echo "dense kinds: $dense_kinds"
echo "hnsw ef construction: $hnsw_ef_construction"
echo "hnsw ef search: $hnsw_ef_search"
echo "hnsw exact candidate limit: ${hnsw_exact_candidate_limit:-<unset>}"
echo "systems: $systems"
echo "split override: ${split_override:-<matrix/default>}"
echo "embedding mode: $embedding_mode"
echo "fastembed model: $fastembed_model"
echo "voyage model: $voyage_model"
echo "voyage runtime dim: ${voyage_runtime_dim:-0}"
echo "shared embed cache: $shared_embed_cache_root"
echo "ragrep load cache: $ragrep_load_cache"
echo "benchmark filter: $bench_filter"
echo "benchmark batch legs: $bench_batch_legs"
echo "adapter modes: $adapter_modes"
echo "keep raw artifacts: $keep_raw"
echo "keep failed raw artifacts: $keep_failed_raw"

for system in $(split_csv "$systems"); do
  case "$system" in
    ragrep|qdrant|weaviate|milvus|hnswlib|faiss|usearch|turbovec|vespa|opensearch|lancedb|chroma|pgvector|haystack|llamaindex) ;;
    *)
      echo "BENCH_SYSTEMS currently supports ragrep, qdrant, weaviate, milvus, hnswlib, faiss, usearch, turbovec, vespa, opensearch, lancedb, chroma, pgvector, haystack, and llamaindex (got: $system)" >&2
      exit 2
      ;;
  esac
done

compact_case_reports() {
  local case_dir="$1"
  local reports_dir="$run_dir/reports/cases/$(basename "$case_dir")"
  mkdir -p "$reports_dir"
  local file
  for file in \
    case.json \
    prepared.json \
    ready.json \
    status.txt \
    ingest.log \
    cache-warm.json \
    metrics_before.prom \
    metrics_after_cache_warm.prom \
    metrics_after.prom
  do
    copy_if_exists "$case_dir/$file" "$reports_dir/$file"
  done
  for file in "$case_dir"/quality-*.json "$case_dir"/load-*.json; do
    [ -f "$file" ] || continue
    copy_if_exists "$file" "$reports_dir/$(basename "$file")"
  done
  if [ -d "$case_dir/systems" ]; then
    find "$case_dir/systems" -type f \( \
      -name 'case.json' -o \
      -name 'quality-*.json' -o \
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
  for case_dir in "$run_dir"/*/; do
    case_dir="${case_dir%/}"
    [ -d "$case_dir" ] || continue
    if [ ! -f "$case_dir/case.json" ] && [ ! -f "$case_dir/status.txt" ]; then
      continue
    fi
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


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def text(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


# A case counts as failed for retention if it did not reach "complete", a
# declared quality eval produced no metrics, a declared k6 load mode produced
# no or fully-failed results, or a competitor adapter did not complete.
meta = read(case_dir / "case.json")
status = "complete" if meta else "unknown"
if status == "complete" and (case_dir / "status.txt").exists():
    if text(case_dir / "status.txt") != "complete":
        status = "failed"
if status == "complete" and "ragrep" in (meta.get("systems") or ["ragrep"]):
    for mode in meta.get("eval_modes") or []:
        quality = read(case_dir / f"quality-{mode}.json")
        if not quality or not quality.get("metrics"):
            status = "failed"
            break
    if status == "complete":
        for mode in meta.get("load_modes") or []:
            load = read(case_dir / f"load-{mode}.json")
            metrics = (load or {}).get("metrics") or {}
            failed_raw = metrics.get("http_req_failed") or {}
            failed = float(failed_raw.get("value") or 0.0) if isinstance(failed_raw, dict) else 0.0
            if not metrics or failed >= 1.0:
                status = "failed"
                break
if status == "complete":
    for adapter_meta_path in case_dir.glob("systems/*/case.json"):
        adapter_meta = read(adapter_meta_path)
        if not adapter_meta or adapter_meta.get("status", "complete") != "complete":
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

  echo "compacted benchmark artifacts: removed_raw_cases=$removed retained_raw_cases=$retained reports=$run_dir/reports"
}

run_case() {
  local dataset="$1"
  local dense_kind="$2"
  local case_name="${dataset}-dense-${dense_kind}"
  local case_dir="$run_dir/$case_name"
  local case_work="$case_dir/bundle"
  local prepared="$case_dir/prepared.json"
  local case_split
  case_split="$(dataset_split "$dataset")"
  mkdir -p "$case_dir" "$case_work"

  echo "preparing dataset=$dataset split=$case_split dense=$dense_kind"
  local -a prepare_args
  prepare_args=(
    "$python_bin" "$here/beir/prepare.py"
    --dataset "$dataset"
    --split "$case_split"
    --doc-limit "$doc_limit"
    --query-limit "$query_limit"
    --dense-kind "$dense_kind"
    --hnsw-ef-construction "$hnsw_ef_construction"
    --hnsw-ef-search "$hnsw_ef_search"
    --embedding-mode "$embedding_mode"
    --fastembed-model "$fastembed_model"
    --embed-dim "$embed_dim"
    --voyage-model "$voyage_model"
    --voyage-runtime-dim "$voyage_runtime_dim"
    --data-dir "$data_root"
    --work-dir "$case_work"
    --meta "$prepared"
  )
  if [ -n "$hnsw_exact_candidate_limit" ]; then
    prepare_args+=(--hnsw-exact-candidate-limit "$hnsw_exact_candidate_limit")
  fi
  "${prepare_args[@]}" >"$case_dir/prepare.log"

  local config index_id queries_tsv queries_txt qrels_json index_dir documents queries qrels
  config="$(json_field "$prepared" config)"
  index_id="$(json_field "$prepared" index_id)"
  queries_tsv="$(json_field "$prepared" queries_tsv)"
  queries_txt="$(abs_path "$(json_field "$prepared" queries_txt)")"
  qrels_json="$(json_field "$prepared" qrels_json)"
  index_dir="$(json_field "$prepared" index_dir)"
  documents="$(json_field "$prepared" documents)"
  queries="$(json_field "$prepared" queries)"
  qrels="$(json_field "$prepared" qrels)"
  local shared_cache_key shared_cache_dir shared_cache_files_before shared_cache_files_after shared_cache_seeded
  shared_cache_key="$(shared_embed_cache_key "$prepared")"
  shared_cache_dir="$shared_embed_cache_root/$shared_cache_key"
  shared_cache_files_before="$(count_regular_files "$shared_cache_dir")"
  shared_cache_seeded=0
  if seed_shared_embed_cache "$shared_cache_dir" "$index_dir" "$case_dir/embed-cache.log"; then
    shared_cache_seeded=1
  fi

  echo "ingesting $case_name (${documents} docs, ${queries} queries, ${qrels} qrels)..."
  echo "ingesting" >"$case_dir/status.txt"
  local ingest_started ingest_finished ingest_seconds
  ingest_started="$(date +%s)"
  "$bin" ingest --config "$config" 2>&1 | tee "$case_dir/ingest.log"
  ingest_finished="$(date +%s)"
  ingest_seconds=$((ingest_finished - ingest_started))
  save_shared_embed_cache "$index_dir" "$shared_cache_dir" "$case_dir/embed-cache.log"
  shared_cache_files_after="$(count_regular_files "$shared_cache_dir")"

  echo "starting ragrep serve on port $port for $case_name"
  echo "serving" >"$case_dir/status.txt"
  local -a serve_env
  serve_env=(env -u RAGREP_AUTH_MODE -u RAGREP_AUTH_TOKEN -u RAGREP_API_KEYS_FILE -u RAGREP_PROFILE)
  if [ "$ragrep_load_cache" = "disabled" ]; then
    serve_env+=(RAGREP_QUERY_CACHE_SIZE=0)
  fi
  "${serve_env[@]}" "$bin" serve --host 127.0.0.1 --port "$port" --config "$config" \
    >"$case_dir/server.log" 2>&1 &
  serve_pid=$!
  wait_ready

  local ready_body chunks generation
  ready_body="$(curl -fsS "$base/ready")"
  printf '%s\n' "$ready_body" >"$case_dir/ready.json"
  chunks="$(ready_chunks "$ready_body")"
  generation="$(ready_generation "$ready_body")"
  if [ -z "$chunks" ] || [ "$chunks" -eq 0 ] || [ -z "$generation" ]; then
    echo "index is not loaded (chunks=${chunks:-0}, generation=${generation:-none})" >&2
    return 1
  fi

  local index_kib
  index_kib="$(du -sk "$index_dir" 2>/dev/null | cut -f1)"
  index_kib="${index_kib:-0}"

  "$python_bin" - "$case_dir/case.json" "$prepared" "$eval_modes" "$load_modes" "$duration" "$rps" "$ingest_seconds" "$chunks" "$index_kib" "$(git_value branch --show-current)" "$(git_value rev-parse --short HEAD)" "$systems" "$ragrep_load_cache" "$bench_filter" "$bench_batch_legs" "$shared_cache_key" "$shared_cache_dir" "$shared_cache_seeded" "$shared_cache_files_before" "$shared_cache_files_after" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
prepared = json.loads(pathlib.Path(sys.argv[2]).read_text())
ragrep_load_cache = sys.argv[13]
if ragrep_load_cache == "warm":
    cache_state = "all_benchmark_queries_warmed"
elif ragrep_load_cache == "disabled":
    cache_state = "disabled"
else:
    cache_state = "quality_may_warm"
data = {
    "branch": sys.argv[10],
    "chunks": int(sys.argv[8]),
    "command": "make bench",
    "commit": sys.argv[11],
    "config": prepared["config"],
    "dataset": prepared["dataset"],
    "split": prepared["split"],
    "index_id": prepared["index_id"],
    "dense_kind": prepared["dense_kind"],
    "hnsw_ef_construction": prepared.get("hnsw_ef_construction"),
    "hnsw_ef_search": prepared.get("hnsw_ef_search"),
    "hnsw_exact_candidate_limit": prepared.get("hnsw_exact_candidate_limit"),
    "documents": prepared["documents"],
    "queries": prepared["queries"],
    "qrels": prepared["qrels"],
    "sampling_policy": prepared.get("sampling_policy"),
    "embedding_mode": prepared["embedding_mode"],
    "model_name": prepared["model_name"],
    "runtime_dim": prepared.get("runtime_dim"),
    "dim_expansion": prepared.get("dim_expansion"),
    "lane": "product",
    "latency_scope": "provider_included" if ragrep_load_cache == "disabled" else "retrieval_only",
    "query_source": f"ragrep_cache:{ragrep_load_cache}",
    "provider_model": prepared["model_name"],
    "provider_dim": prepared.get("runtime_dim"),
    "cache_state": cache_state,
    "shared_embed_cache_key": sys.argv[16],
    "shared_embed_cache_dir": sys.argv[17],
    "shared_embed_cache_seeded": sys.argv[18] == "1",
    "shared_embed_cache_files_before": int(sys.argv[19]),
    "shared_embed_cache_files_after": int(sys.argv[20]),
    "eval_modes": [m for m in sys.argv[3].replace(",", " ").split() if m],
    "load_modes": [m for m in sys.argv[4].replace(",", " ").split() if m],
    "duration": sys.argv[5],
    "rps": int(sys.argv[6]),
    "ingest_seconds": int(sys.argv[7]),
    "index_size_mib": round(int(sys.argv[9]) / 1024, 2),
    "source": prepared["source"],
    "systems": [s for s in sys.argv[12].replace(",", " ").split() if s],
    "ragrep_load_cache": ragrep_load_cache,
    "filter": sys.argv[14],
    "batch_legs": int(sys.argv[15]),
}
path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
PY

  "$bin" bench export-vectors --config "$config" --out "$case_dir/bundle/vectors.jsonl" \
    >"$case_dir/export-vectors.log" 2>&1
  "$bin" bench embed-queries --config "$config" --queries "$queries_tsv" --out "$case_dir/bundle/query_vectors.jsonl" \
    >"$case_dir/embed-queries.log" 2>&1
  "$python_bin" - "$case_dir/case.json" "$case_dir/bundle/query_vectors.jsonl" <<'PY'
import json, pathlib, sys

case_path = pathlib.Path(sys.argv[1])
queries_path = pathlib.Path(sys.argv[2])
case = json.loads(case_path.read_text())
manifest = {}
with queries_path.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "manifest":
            manifest = row
        break
if manifest:
    case["provider"] = manifest.get("provider")
    case["provider_model"] = manifest.get("model") or case.get("provider_model")
    case["provider_dim"] = manifest.get("dim") or case.get("provider_dim")
case_path.write_text(json.dumps(case, indent=2, sort_keys=True) + "\n")
PY
  cp "$case_dir/case.json" "$case_dir/bundle/case.json"

  if has_system ragrep; then
    curl -fsS "$base/metrics" >"$case_dir/metrics_before.prom" || true

    echo "quality" >"$case_dir/status.txt"
    for mode in $(split_csv "$eval_modes"); do
      echo "evaluating quality: dataset=$dataset system=ragrep mode=$mode"
      local -a eval_args
      eval_args=(
        "$python_bin" "$here/evaluate.py"
        --base-url "$base" \
        --index-id "$index_id" \
        --queries "$queries_tsv" \
        --qrels "$qrels_json" \
        --mode "$mode" \
        --n 100 \
        --out "$case_dir/quality-${mode}.json"
      )
      if [ "$mode" = "filtered" ]; then
        eval_args+=(--filter "$bench_filter" --vectors "$case_dir/bundle/vectors.jsonl")
      fi
      if [ "$mode" = "batch" ]; then
        eval_args+=(--batch-legs "$bench_batch_legs")
      fi
      "${eval_args[@]}" >"$case_dir/quality-${mode}.log" 2>&1 || true
    done

    if [ "$ragrep_load_cache" = "warm" ]; then
      local warm_needed=0
      for mode in $(split_csv "$load_modes"); do
        case "$mode" in
          semantic|hybrid|filtered|batch) warm_needed=1 ;;
        esac
      done
      if [ "$warm_needed" -eq 1 ]; then
        echo "warming ragrep query cache: dataset=$dataset mode=semantic queries=$queries"
        "$python_bin" "$here/warm_cache.py" \
          --base-url "$base" \
          --index-id "$index_id" \
          --queries "$queries_tsv" \
          --mode semantic \
          --n 1 \
          --out "$case_dir/cache-warm.json" >"$case_dir/cache-warm.log" 2>&1
        curl -fsS "$base/metrics" >"$case_dir/metrics_after_cache_warm.prom" || true
      fi
    fi

    echo "load" >"$case_dir/status.txt"
    for mode in $(split_csv "$load_modes"); do
      echo "running load: dataset=$dataset system=ragrep mode=$mode rps=$rps duration=$duration"
      local script
      script="$here/search.js"
      if [ "$mode" = "batch" ]; then
        script="$here/search_batch.js"
      fi
      "$k6_bin" run \
        -e BASE_URL="$base" \
        -e MODE="$mode" \
        -e INDEX="$index_id" \
        -e FILTER="$bench_filter" \
        -e BATCH_LEGS="$bench_batch_legs" \
        -e QUERY_FILE="$queries_txt" \
        -e RPS="$rps" \
        -e DURATION="$duration" \
        --summary-trend-stats "min,avg,med,p(50),p(90),p(95),p(99),max" \
        --summary-export "$case_dir/load-${mode}.json" \
        "$script" >"$case_dir/load-${mode}.log" 2>&1 || true
    done

    curl -fsS "$base/metrics" >"$case_dir/metrics_after.prom" || true
  fi
  kill "$serve_pid" 2>/dev/null || true
  wait "$serve_pid" 2>/dev/null || true
  serve_pid=""

  adapter_status_file="$case_dir/status.txt"
  run_competitor_adapters "$case_dir" "$case_name" \
    "${run_id}_${dataset}_${dense_kind}" "$case_dir/bundle" "dataset=$dataset"

  "$python_bin" "$here/summarize.py" --run-dir "$run_dir"
  echo "complete" >"$case_dir/status.txt"
}

for dataset in $(split_csv "$datasets"); do
  for dense_kind in $(split_csv "$dense_kinds"); do
    run_case "$dataset" "$dense_kind"
  done
done

"$python_bin" "$here/summarize.py" --run-dir "$run_dir"
cleanup_run_artifacts
echo "done - benchmark reports in $run_dir/"
