#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
python_bin="${PYTHON:-python}"
source "$here/../lib/shell.sh"
data_root="${BENCH_DATA_DIR:-$here/data}"
# Keep the default directory name for existing local benchmarks.
datasets="${BENCH_DATASETS:-support-replay}"
split="${BENCH_SPLIT:-test}"
models="${QUALITY_MODELS:-voyage-4,voyage-4-large}"
out_root="${QUALITY_OUT_DIR:-$here/out/quality-gate-$(date -u +%Y%m%dT%H%M%SZ)}"
systems="${QUALITY_SYSTEMS:-ragrep}"
modes="${QUALITY_MODES:-semantic,hybrid}"
prepare_datasets="${QUALITY_PREPARE_DATASETS:-0}"

case "$data_root" in
  /*) ;;
  *) data_root="$repo/$data_root" ;;
esac
case "$out_root" in
  /*) ;;
  *) out_root="$repo/$out_root" ;;
esac

safe_name() {
  printf '%s' "$1" | tr -c 'A-Za-z0-9_.-' '_'
}

require_python

model_count="$(split_csv "$models" | wc -w | tr -d ' ')"
if [ "$model_count" -ne 2 ]; then
  echo "QUALITY_MODELS must contain exactly two comma-separated models (got: $models)" >&2
  exit 2
fi

if [ "$datasets" = "matrix" ]; then
  datasets="$("$python_bin" "$here/matrix.py" --list datasets --csv)"
fi

prepare_work=""
cleanup() {
  if [ -n "$prepare_work" ]; then
    rm -rf "$prepare_work"
  fi
}
trap cleanup EXIT

mkdir -p "$out_root"
echo "quality gate output: $out_root"
if [ "$prepare_datasets" = "1" ]; then
  prepare_work="$(mktemp -d)"
  echo "prefetching benchmark datasets: $datasets"
  for dataset in $(split_csv "$datasets"); do
    "$python_bin" "$here/beir/prepare.py" \
      --dataset "$dataset" \
      --split "$split" \
      --doc-limit 1 \
      --query-limit 1 \
      --dense-kind flat \
      --embedding-mode hash \
      --data-dir "$data_root" \
      --work-dir "$prepare_work/$dataset" \
      --meta "$prepare_work/$dataset.json" >/dev/null
  done
fi
echo "validating BEIR datasets: $datasets"
for dataset in $(split_csv "$datasets"); do
  "$python_bin" "$here/beir/validate.py" \
    --data-dir "$data_root" \
    --dataset "$dataset" \
    --split "$split" \
    --out "$out_root/validate-${dataset}.json"
done

runs=()
labels=()
base_port="${PORT:-18510}"
offset=0
for model in $(split_csv "$models"); do
  model_out="$out_root/$(safe_name "$model")"
  mkdir -p "$model_out"
  echo "running quality gate model=$model out=$model_out"
  before="$(mktemp)"
  find "$model_out" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null | sort >"$before"
  (
    cd "$repo"
    PYTHON="$python_bin" \
    PORT="$((base_port + offset))" \
    BENCH_OUT_DIR="$model_out" \
    BENCH_DATA_DIR="$data_root" \
    BENCH_DATASETS="$datasets" \
    BENCH_SPLIT="$split" \
    BENCH_PROFILE="${BENCH_PROFILE:-standard}" \
    BENCH_SYSTEMS="${BENCH_SYSTEMS:-ragrep}" \
    BENCH_DENSE_KINDS="${BENCH_DENSE_KINDS:-flat,hnsw}" \
    BENCH_EMBEDDING_MODE="${BENCH_EMBEDDING_MODE:-voyage}" \
    BENCH_VOYAGE_MODEL="$model" \
    BENCH_DOC_LIMIT="${BENCH_DOC_LIMIT:-0}" \
    BENCH_QUERY_LIMIT="${BENCH_QUERY_LIMIT:-0}" \
    BENCH_EVAL_MODES="$modes" \
    BENCH_LOAD_MODES="${BENCH_LOAD_MODES:-}" \
    BENCH_DURATION="${BENCH_DURATION:-0s}" \
    BENCH_RPS="${BENCH_RPS:-0}" \
    make bench
  )
  after="$(mktemp)"
  find "$model_out" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null | sort >"$after"
  run_dir="$(
    comm -13 "$before" "$after" | while IFS= read -r candidate; do
      if [ -f "$candidate/summary.md" ]; then
        printf '%s\n' "$candidate"
      fi
    done | tail -n 1
  )"
  rm -f "$before" "$after"
  if [ -z "$run_dir" ]; then
    echo "could not identify benchmark run directory for model $model" >&2
    exit 1
  fi
  runs+=("$run_dir")
  labels+=("$model")
  offset=$((offset + 1))
done

"$python_bin" "$here/compare_quality.py" \
  --baseline "${runs[0]}" \
  --candidate "${runs[1]}" \
  --baseline-label "${labels[0]}" \
  --candidate-label "${labels[1]}" \
  --systems "$systems" \
  --modes "$modes" \
  --require-matched-samples \
  --out "$out_root/quality-gate.md"

echo "quality gate report: $out_root/quality-gate.md"
