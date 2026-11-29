# Shared competitor-adapter invocation for the load and bench harnesses.
#
# Source after lib/shell.sh. Callers define:
#   python_bin               - python interpreter
#   systems                  - CSV of selected systems (has_system)
#   run_id                   - run timestamp (collection/store namespacing)
#   duration                 - adapter load duration (k6-style, e.g. 30s)
#   adapter_rps              - adapter load RPS
#   adapter_modes            - CSV of vector[,vector_filtered,vector_batch,vector_filtered_batch]
#   adapter_filter           - equality filter for *_filtered modes (key=value)
#   adapter_batch_size       - query batch size for *_batch modes
#   adapter_timeout_seconds  - wall-clock timeout per adapter (0 disables)
#   memory_interval_ms       - adapter process-tree RSS sample interval (0 disables)
#   adapter_status_file      - optional: progress marker file updated per adapter
#
# Per-system stores/endpoints come from the same env knobs both harnesses
# already document: QDRANT_*, WEAVIATE_*, MILVUS_*, CHROMA_SPACE, LANCEDB_*,
# ANN_*/HNSWLIB_*/FAISS_*/USEARCH_*/TURBOVEC_*, VESPA_*, OPENSEARCH_*,
# PGVECTOR_*, HAYSTACK_*, LLAMAINDEX_*.

adapters_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

adapter_status() {
  if [ -n "${adapter_status_file:-}" ]; then
    echo "adapter-$1" >"$adapter_status_file"
  fi
}

record_adapter_modes() {
  local adapter_dir="$1"
  "$python_bin" "$adapters_dir/modes.py" \
    --case "$adapter_dir/case.json" \
    --requested "$adapter_modes" \
    --filter "$adapter_filter" \
    --batch-size "$adapter_batch_size" || true
}

run_adapter_command() {
  local adapter_dir="$1"
  local system="$2"
  local lane="$3"
  shift 3
  "$python_bin" "$adapters_dir/runner.py" \
    --out-dir "$adapter_dir" \
    --system "$system" \
    --lane "$lane" \
    --timeout-seconds "$adapter_timeout_seconds" \
    --requested "$adapter_modes" \
    --filter "$adapter_filter" \
    --batch-size "$adapter_batch_size" \
    --memory-interval-ms "$memory_interval_ms" \
    --log "$adapter_dir/run.log" \
    -- "$@" || true
}

# Run every selected competitor adapter for one case.
# $1 = case dir, $2 = case name (local store paths), $3 = collection slug,
# $4 = bundle dir, $5 = context label for log lines (e.g. "case=..." or "dataset=...").
run_competitor_adapters() {
  local case_dir="$1"
  local case_name="$2"
  local collection_slug="$3"
  local bundle_dir="$4"
  local context="$5"

  if has_system qdrant; then
    local qdrant_dir qdrant_url qdrant_local_root qdrant_local_path
    local -a qdrant_args
    qdrant_dir="$case_dir/systems/qdrant"
    qdrant_url="${QDRANT_URL:-http://127.0.0.1:6333}"
    qdrant_local_root="${QDRANT_LOCAL_PATH:-}"
    mkdir -p "$qdrant_dir"
    adapter_status qdrant
    qdrant_args=(
      "$python_bin" "$adapters_dir/qdrant/run.py"
      --bundle "$bundle_dir"
      --out-dir "$qdrant_dir"
      --qdrant-url "$qdrant_url"
      --api-key "${QDRANT_API_KEY:-}"
      --collection "ragrep_${collection_slug}"
      --limit 100
      --load-duration "$duration"
      --load-rps "$adapter_rps"
      --modes "$adapter_modes"
      --filter "$adapter_filter"
      --query-batch-size "$adapter_batch_size"
    )
    if [ -n "$qdrant_local_root" ]; then
      qdrant_local_path="$qdrant_local_root/$run_id/$case_name"
      qdrant_args+=(--local-path "$qdrant_local_path")
      echo "running adapter: $context system=qdrant execution=local-client path=$qdrant_local_path"
    else
      echo "running adapter: $context system=qdrant execution=http url=$qdrant_url"
    fi
    run_adapter_command "$qdrant_dir" qdrant product "${qdrant_args[@]}"
    record_adapter_modes "$qdrant_dir"
  fi

  if has_system weaviate; then
    local weaviate_dir weaviate_embedded_root weaviate_embedded_path
    local -a weaviate_args
    weaviate_dir="$case_dir/systems/weaviate"
    weaviate_embedded_root="${WEAVIATE_EMBEDDED_PATH:-}"
    mkdir -p "$weaviate_dir"
    adapter_status weaviate
    weaviate_args=(
      "$python_bin" "$adapters_dir/weaviate/run.py"
      --bundle "$bundle_dir"
      --out-dir "$weaviate_dir"
      --url "${WEAVIATE_URL:-http://127.0.0.1:8080}"
      --api-key "${WEAVIATE_API_KEY:-}"
      --collection "Ragrep_${collection_slug}"
      --distance "${WEAVIATE_DISTANCE:-cosine}"
      --limit 100
      --load-duration "$duration"
      --load-rps "$adapter_rps"
      --modes "$adapter_modes"
      --filter "$adapter_filter"
      --query-batch-size "$adapter_batch_size"
    )
    if [ -n "$weaviate_embedded_root" ]; then
      weaviate_embedded_path="$weaviate_embedded_root/$run_id/$case_name"
      weaviate_args+=(
        --embedded-path "$weaviate_embedded_path"
        --embedded-binary-path "${WEAVIATE_EMBEDDED_BINARY_PATH:-$weaviate_embedded_root/bin}"
        --embedded-version "${WEAVIATE_EMBEDDED_VERSION:-1.30.5}"
        --embedded-host "${WEAVIATE_EMBEDDED_HOST:-127.0.0.1}"
        --embedded-port "${WEAVIATE_EMBEDDED_PORT:-18079}"
        --embedded-grpc-port "${WEAVIATE_EMBEDDED_GRPC_PORT:-18080}"
      )
      echo "running adapter: $context system=weaviate execution=embedded path=$weaviate_embedded_path"
    else
      echo "running adapter: $context system=weaviate execution=http url=${WEAVIATE_URL:-http://127.0.0.1:8080}"
    fi
    run_adapter_command "$weaviate_dir" weaviate product "${weaviate_args[@]}"
    record_adapter_modes "$weaviate_dir"
  fi

  if has_system milvus; then
    local milvus_dir milvus_lite_root milvus_lite_path
    local -a milvus_args
    milvus_dir="$case_dir/systems/milvus"
    milvus_lite_root="${MILVUS_LITE_PATH:-}"
    mkdir -p "$milvus_dir"
    adapter_status milvus
    milvus_args=(
      "$python_bin" "$adapters_dir/milvus/run.py"
      --bundle "$bundle_dir"
      --out-dir "$milvus_dir"
      --url "${MILVUS_URL:-http://127.0.0.1:19530}"
      --token "${MILVUS_TOKEN:-}"
      --collection "ragrep_${collection_slug}"
      --metric "${MILVUS_METRIC:-COSINE}"
      --limit 100
      --load-duration "$duration"
      --load-rps "$adapter_rps"
      --modes "$adapter_modes"
      --filter "$adapter_filter"
      --query-batch-size "$adapter_batch_size"
    )
    if [ -n "$milvus_lite_root" ]; then
      milvus_lite_path="$milvus_lite_root/$run_id/$case_name.db"
      milvus_args+=(--lite-path "$milvus_lite_path")
      echo "running adapter: $context system=milvus execution=lite path=$milvus_lite_path"
    else
      echo "running adapter: $context system=milvus execution=rest-v2 url=${MILVUS_URL:-http://127.0.0.1:19530}"
    fi
    run_adapter_command "$milvus_dir" milvus product "${milvus_args[@]}"
    record_adapter_modes "$milvus_dir"
  fi

  if has_system chroma; then
    local chroma_dir
    chroma_dir="$case_dir/systems/chroma"
    mkdir -p "$chroma_dir"
    adapter_status chroma
    echo "running adapter: $context system=chroma"
    run_adapter_command "$chroma_dir" chroma product \
      "$python_bin" "$adapters_dir/chroma/run.py" \
      --bundle "$bundle_dir" \
      --out-dir "$chroma_dir" \
      --collection "ragrep_${collection_slug}" \
      --space "${CHROMA_SPACE:-cosine}" \
      --limit 100 \
      --load-duration "$duration" \
      --load-rps "$adapter_rps" \
      --modes "$adapter_modes" \
      --filter "$adapter_filter" \
      --query-batch-size "$adapter_batch_size"
    record_adapter_modes "$chroma_dir"
  fi

  if has_system lancedb; then
    local lancedb_dir
    local -a lancedb_args
    lancedb_dir="$case_dir/systems/lancedb"
    mkdir -p "$lancedb_dir"
    adapter_status lancedb
    echo "running adapter: $context system=lancedb"
    lancedb_args=(
      "$python_bin" "$adapters_dir/lancedb/run.py"
      --bundle "$bundle_dir"
      --out-dir "$lancedb_dir"
      --table "ragrep_${collection_slug}"
      --limit 100
      --load-duration "$duration"
      --load-rps "$adapter_rps"
      --modes "$adapter_modes"
      --filter "$adapter_filter"
      --query-batch-size "$adapter_batch_size"
    )
    if [ "${LANCEDB_CREATE_INDEX:-0}" = "1" ]; then
      lancedb_args+=(--create-index)
    fi
    if [ "${LANCEDB_BYPASS_INDEX:-0}" = "1" ]; then
      lancedb_args+=(--bypass-index)
    fi
    run_adapter_command "$lancedb_dir" lancedb product "${lancedb_args[@]}"
    record_adapter_modes "$lancedb_dir"
  fi

  local ann_system
  for ann_system in hnswlib faiss usearch turbovec; do
    if has_system "$ann_system"; then
      local ann_dir ann_modes
      ann_dir="$case_dir/systems/$ann_system"
      ann_modes="${ANN_MODES:-$adapter_modes}"
      mkdir -p "$ann_dir"
      adapter_status "$ann_system"
      echo "running adapter: $context system=$ann_system modes=$ann_modes"
      run_adapter_command "$ann_dir" "$ann_system" ann_lower_bound \
        "$python_bin" "$adapters_dir/ann/run.py" \
        --engine "$ann_system" \
        --bundle "$bundle_dir" \
        --out-dir "$ann_dir" \
        --limit 100 \
        --load-duration "$duration" \
        --load-rps "$adapter_rps" \
        --load-workers "${ANN_LOAD_WORKERS:-64}" \
        --threads "${ANN_THREADS:-0}" \
        --build-chunk-size "${ANN_BUILD_CHUNK_SIZE:-0}" \
        --modes "$ann_modes" \
        --filter "${ANN_FILTER:-$adapter_filter}" \
        --batch-size "${ANN_BATCH_SIZE:-$adapter_batch_size}" \
        --hnsw-space "${HNSWLIB_SPACE:-cosine}" \
        --hnsw-m "${HNSWLIB_M:-16}" \
        --ef-construction "${ANN_EF_CONSTRUCTION:-200}" \
        --ef-search "${ANN_EF_SEARCH:-100}" \
        --faiss-kind "${FAISS_INDEX_KIND:-hnsw}" \
        --faiss-m "${FAISS_M:-16}" \
        --usearch-metric "${USEARCH_METRIC:-cos}" \
        --usearch-connectivity "${USEARCH_CONNECTIVITY:-16}" \
        --turbovec-bit-width "${TURBOVEC_BIT_WIDTH:-4}"
    fi
  done

  if has_system vespa; then
    local vespa_dir
    vespa_dir="$case_dir/systems/vespa"
    mkdir -p "$vespa_dir"
    adapter_status vespa
    echo "running adapter: $context system=vespa"
    run_adapter_command "$vespa_dir" vespa product \
      "$python_bin" "$adapters_dir/vespa/run.py" \
      --bundle "$bundle_dir" \
      --out-dir "$vespa_dir" \
      --endpoint "${VESPA_ENDPOINT:-http://127.0.0.1:8080}" \
      --token "${VESPA_TOKEN:-}" \
      --namespace "${VESPA_NAMESPACE:-ragrep}" \
      --doctype "${VESPA_DOCTYPE:-bench}" \
      --limit 100 \
      --load-duration "$duration" \
      --load-rps "$adapter_rps"
    record_adapter_modes "$vespa_dir"
  fi

  if has_system opensearch; then
    local opensearch_dir
    opensearch_dir="$case_dir/systems/opensearch"
    mkdir -p "$opensearch_dir"
    adapter_status opensearch
    echo "running adapter: $context system=opensearch"
    run_adapter_command "$opensearch_dir" opensearch product \
      "$python_bin" "$adapters_dir/opensearch/run.py" \
      --bundle "$bundle_dir" \
      --out-dir "$opensearch_dir" \
      --url "${OPENSEARCH_URL:-http://127.0.0.1:9200}" \
      --username "${OPENSEARCH_USERNAME:-}" \
      --password "${OPENSEARCH_PASSWORD:-}" \
      --api-key "${OPENSEARCH_API_KEY:-}" \
      --index "ragrep-${collection_slug//_/-}" \
      --metric "${OPENSEARCH_METRIC:-cosinesimil}" \
      --limit 100 \
      --load-duration "$duration" \
      --load-rps "$adapter_rps"
    record_adapter_modes "$opensearch_dir"
  fi

  if has_system pgvector; then
    local pgvector_dir
    local -a pgvector_args
    pgvector_dir="$case_dir/systems/pgvector"
    mkdir -p "$pgvector_dir"
    adapter_status pgvector
    echo "running adapter: $context system=pgvector"
    pgvector_args=(
      "$python_bin" "$adapters_dir/pgvector/run.py"
      --bundle "$bundle_dir"
      --out-dir "$pgvector_dir"
      --dsn "${PGVECTOR_DSN:-}"
      --table "ragrep_${collection_slug}"
      --metric "${PGVECTOR_METRIC:-cosine}"
      --index-kind "${PGVECTOR_INDEX_KIND:-hnsw}"
      --limit 100
      --load-duration "$duration"
      --load-rps "$adapter_rps"
    )
    if [ "${PGVECTOR_CREATE_EXTENSION:-1}" = "0" ]; then
      pgvector_args+=(--skip-create-extension)
    fi
    run_adapter_command "$pgvector_dir" pgvector product "${pgvector_args[@]}"
    record_adapter_modes "$pgvector_dir"
  fi

  if has_system haystack; then
    local haystack_dir
    haystack_dir="$case_dir/systems/haystack"
    mkdir -p "$haystack_dir"
    adapter_status haystack
    echo "running adapter: $context system=haystack"
    run_adapter_command "$haystack_dir" haystack framework \
      "$python_bin" "$adapters_dir/haystack/run.py" \
      --bundle "$bundle_dir" \
      --out-dir "$haystack_dir" \
      --similarity "${HAYSTACK_SIMILARITY:-cosine}" \
      --limit 100 \
      --load-duration "$duration" \
      --load-rps "$adapter_rps"
    record_adapter_modes "$haystack_dir"
  fi

  if has_system llamaindex; then
    local llamaindex_dir
    llamaindex_dir="$case_dir/systems/llamaindex"
    mkdir -p "$llamaindex_dir"
    adapter_status llamaindex
    echo "running adapter: $context system=llamaindex"
    run_adapter_command "$llamaindex_dir" llamaindex framework \
      "$python_bin" "$adapters_dir/llamaindex/run.py" \
      --bundle "$bundle_dir" \
      --out-dir "$llamaindex_dir" \
      --mode "${LLAMAINDEX_MODE:-default}" \
      --limit 100 \
      --load-duration "$duration" \
      --load-rps "$adapter_rps"
    record_adapter_modes "$llamaindex_dir"
  fi
}
