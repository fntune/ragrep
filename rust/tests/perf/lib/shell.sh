# Shared bash helpers for the load and bench harness orchestrators.
#
# Callers source this after defining the globals the helpers read:
#   python_bin  - python interpreter (require_python, ready_* and json_field use it)
#   k6_bin      - k6 binary or candidate name (find_k6 resolves and overwrites it)
#   base        - server base URL (wait_ready polls $base/ready)
#   systems     - CSV of selected systems (has_system)

split_csv() {
  local raw="$1"
  raw="${raw//,/ }"
  printf '%s\n' $raw
}

has_system() {
  local wanted="$1"
  for system in $(split_csv "$systems"); do
    if [ "$system" = "$wanted" ]; then
      return 0
    fi
  done
  return 1
}

require_python() {
  if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "python not found - set PYTHON=/path/to/python or install python on PATH" >&2
    exit 1
  fi
}

# Resolve $k6_bin, falling back to common Homebrew locations; exit if absent.
find_k6() {
  if ! command -v "$k6_bin" >/dev/null 2>&1 && [ ! -x "$k6_bin" ]; then
    for candidate in /opt/homebrew/bin/k6 /usr/local/bin/k6 /opt/homebrew/Cellar/k6/*/bin/k6 /usr/local/Cellar/k6/*/bin/k6; do
      if [ -x "$candidate" ]; then
        k6_bin="$candidate"
        break
      fi
    done
  fi
  if ! command -v "$k6_bin" >/dev/null 2>&1 && [ ! -x "$k6_bin" ]; then
    echo "k6 not found - set K6=/path/to/k6 or install it first (macOS: brew install k6)" >&2
    exit 1
  fi
}

# Build the release binary (with local-embeddings when the embedder needs it)
# and set $bin. $1 = rust dir, $2 = embedding mode.
build_ragrep() {
  local rust_dir="$1"
  local embedding_mode="$2"
  echo "building ragrep (release)..."
  local -a cargo_args
  cargo_args=(build --manifest-path "$rust_dir/Cargo.toml" --release --bin ragrep)
  if [ "$embedding_mode" = "fastembed" ]; then
    cargo_args+=(--features local-embeddings)
  fi
  cargo "${cargo_args[@]}"
  bin="$rust_dir/target/release/ragrep"
}

copy_if_exists() {
  local src="$1"
  local dest="$2"
  if [ -f "$src" ]; then
    mkdir -p "$(dirname "$dest")"
    cp "$src" "$dest"
  fi
}

# Poll $base/ready until it answers. $1 = timeout seconds (default 30).
wait_ready() {
  local timeout="${1:-30}"
  for _ in $(seq 1 $((timeout * 5))); do
    if curl -fsS "$base/ready" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.2
  done
  echo "server did not become ready" >&2
  return 1
}

ready_chunks() {
  printf '%s' "$1" | "$python_bin" -c 'import json,sys; print(json.load(sys.stdin).get("chunks", 0))'
}

ready_generation() {
  printf '%s' "$1" | "$python_bin" -c 'import json,sys; print(json.load(sys.stdin).get("generation") or "")'
}

# Print one top-level key from a JSON file. $1 = file, $2 = key.
json_field() {
  "$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}

# Env validation. $1 = variable name (for the error message), $2 = value.

require_positive_int() {
  case "$2" in
    ''|*[!0-9]*)
      echo "$1 must be a positive integer (got: $2)" >&2
      exit 2
      ;;
  esac
  if [ "$2" -le 0 ]; then
    echo "$1 must be a positive integer (got: $2)" >&2
    exit 2
  fi
}

require_nonneg_int() {
  case "$2" in
    ''|*[!0-9]*)
      echo "$1 must be a non-negative integer (got: $2)" >&2
      exit 2
      ;;
  esac
}

require_nonneg_number() {
  case "$2" in
    ''|*[!0-9.]*)
      echo "$1 must be a non-negative number (got: $2)" >&2
      exit 2
      ;;
  esac
  if ! "$python_bin" -c 'import sys; v=float(sys.argv[1]); raise SystemExit(0 if v >= 0 else 1)' "$2"; then
    echo "$1 must be a non-negative number (got: $2)" >&2
    exit 2
  fi
}

require_flag01() {
  case "$2" in
    0|1) ;;
    *)
      echo "$1 must be 0 or 1 (got: $2)" >&2
      exit 2
      ;;
  esac
}

# $1 = name, $2 = value, $3 = min, $4 = max.
require_int_range() {
  case "$2" in
    ''|*[!0-9]*)
      echo "$1 must be an integer from $3 to $4 (got: $2)" >&2
      exit 2
      ;;
  esac
  if [ "$2" -lt "$3" ] || [ "$2" -gt "$4" ]; then
    echo "$1 must be an integer from $3 to $4 (got: $2)" >&2
    exit 2
  fi
}
