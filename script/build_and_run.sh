#!/usr/bin/env bash
set -euo pipefail

RAGREP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAGREP_ROOT"
RAGREP_MODE="${1:-run}"
RAGREP_BUILD="${RAGREP_BUILD_DIR:-$RAGREP_ROOT/macos/build}"
RAGREP_PRODUCTS="$RAGREP_BUILD/Build/Products/Debug"
RAGREP_APP="$RAGREP_PRODUCTS/Ragrep.app"
RAGREP_INSTALLED_APP="/Applications/Ragrep.app"
RAGREP_DESKTOP="$RAGREP_ROOT/macos/gpui/Cargo.toml"
RAGREP_DESKTOP_TARGET="${CARGO_TARGET_DIR:-$RAGREP_ROOT/macos/gpui/target}"
RAGREP_DESKTOP_TARGET="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$RAGREP_DESKTOP_TARGET")"

case "$RAGREP_MODE" in
  run|--build|--debug|--logs|--telemetry|--verify|--test) ;;
  *) echo 'usage: build_and_run.sh [--build|--debug|--logs|--telemetry|--verify|--test]' >&2; exit 2 ;;
esac

if [[ "$RAGREP_MODE" == --test ]]; then
  cargo test --locked --manifest-path "$RAGREP_DESKTOP" --target-dir "$RAGREP_DESKTOP_TARGET"
  exit
fi

RAGREP_DESKTOP_PROFILE="${RAGREP_DESKTOP_PROFILE:-}"
if [[ -z "$RAGREP_DESKTOP_PROFILE" ]]; then
  RAGREP_DESKTOP_PROFILE=release
  if [[ "$RAGREP_MODE" == --debug ]]; then RAGREP_DESKTOP_PROFILE=dev; fi
fi
case "$RAGREP_DESKTOP_PROFILE" in
  dev) RAGREP_DESKTOP_BIN=debug ;;
  release|profiling) RAGREP_DESKTOP_BIN="$RAGREP_DESKTOP_PROFILE" ;;
  *) echo 'RAGREP_DESKTOP_PROFILE must be dev, release, or profiling.' >&2; exit 2 ;;
esac
cargo build --locked --profile "$RAGREP_DESKTOP_PROFILE" --manifest-path "$RAGREP_DESKTOP" --target-dir "$RAGREP_DESKTOP_TARGET"
if [[ "${RAGREP_SKIP_RUST_BUILD:-0}" != 1 ]]; then
  cargo build --locked --manifest-path "$RAGREP_ROOT/rust/Cargo.toml" --target-dir "$RAGREP_ROOT/rust/target" \
    --release --features local-embeddings --bin ragrep
fi

mkdir -p "$RAGREP_PRODUCTS"
RAGREP_STAGE="$(mktemp -d "$RAGREP_PRODUCTS/.ragrep.XXXXXX")"
trap 'rm -rf "$RAGREP_STAGE"' EXIT
RAGREP_CONTENTS="$RAGREP_STAGE/Ragrep.app/Contents"
RAGREP_HOST="$RAGREP_CONTENTS/Library/LoginItems/RagrepHost.app"
RAGREP_HOST_RESOURCES="$RAGREP_HOST/Contents/Resources"
mkdir -p "$RAGREP_CONTENTS/Resources" "$RAGREP_CONTENTS/MacOS" "$RAGREP_HOST/Contents/MacOS" "$RAGREP_HOST_RESOURCES"
install -m 755 "$RAGREP_DESKTOP_TARGET/$RAGREP_DESKTOP_BIN/Ragrep" "$RAGREP_CONTENTS/MacOS/Ragrep"
install -m 755 "$RAGREP_DESKTOP_TARGET/$RAGREP_DESKTOP_BIN/ragrep-host" "$RAGREP_HOST/Contents/MacOS/RagrepHost"
install -m 644 "$RAGREP_ROOT/macos/Config/App.plist" "$RAGREP_CONTENTS/Info.plist"
install -m 644 "$RAGREP_ROOT/macos/Config/Host.plist" "$RAGREP_HOST/Contents/Info.plist"
sips -s format icns "$RAGREP_ROOT/integrations/raycast/assets/icon.png" --out "$RAGREP_CONTENTS/Resources/Ragrep.icns" >/dev/null
install -m 644 "$RAGREP_ROOT/LICENSE" "$RAGREP_CONTENTS/Resources/LICENSE"
install -m 644 "$RAGREP_ROOT/macos/gpui/vendor/gpui/LICENSE-APACHE" "$RAGREP_CONTENTS/Resources/GPUI-LICENSE"
install -m 644 "$RAGREP_ROOT/macos/gpui/vendor/gpui/UPSTREAM.md" "$RAGREP_CONTENTS/Resources/GPUI-UPSTREAM.md"
RAGREP_ARCH="$(uname -m)"

RAGREP_SHORTCUTS="$RAGREP_ROOT/macos/Shortcuts"
xcodegen generate --spec "$RAGREP_SHORTCUTS/project.yml" --project "$RAGREP_SHORTCUTS"
xcodebuild -project "$RAGREP_SHORTCUTS/RagrepShortcuts.xcodeproj" -scheme RagrepShortcuts \
  -configuration Release -derivedDataPath "$RAGREP_BUILD/shortcuts" ARCHS="$RAGREP_ARCH" CODE_SIGNING_ALLOWED=NO build
mkdir -p "$RAGREP_CONTENTS/Extensions"
ditto "$RAGREP_BUILD/shortcuts/Build/Products/Release/RagrepShortcuts.appex" \
  "$RAGREP_CONTENTS/Extensions/RagrepShortcuts.appex"
codesign --force --sign - --entitlements "$RAGREP_SHORTCUTS/Shortcuts.entitlements" \
  "$RAGREP_CONTENTS/Extensions/RagrepShortcuts.appex"

rsync -a "$RAGREP_ROOT/plugins/" "$RAGREP_HOST_RESOURCES/plugins/"
RAGREP_NODE="${RAGREP_NODE_EXECUTABLE:-$(command -v node)}"
python3 "$RAGREP_ROOT/script/package_macos_runtime.py" --destination "$RAGREP_HOST_RESOURCES" \
  --ragrep "$RAGREP_ROOT/rust/target/release/ragrep" --node "$RAGREP_NODE"

for executable in "$RAGREP_CONTENTS/MacOS/Ragrep" "$RAGREP_HOST/Contents/MacOS/RagrepHost" \
  "$RAGREP_HOST_RESOURCES/bin/ragrep" "$RAGREP_HOST_RESOURCES/bin/node" \
  "$RAGREP_CONTENTS/Extensions/RagrepShortcuts.appex/Contents/MacOS/RagrepShortcuts"; do
  lipo -verify_arch "$RAGREP_ARCH" "$executable"
done

codesign --force --sign - "$RAGREP_HOST"
codesign --force --sign - "$RAGREP_STAGE/Ragrep.app"
codesign --verify --deep --strict "$RAGREP_STAGE/Ragrep.app"

ragrep_publish_bundle() {
  # Staging and destination are on the same volume, so replacement can be atomic.
  python3 - "$1" "$2" <<'PY'
import ctypes
import os
import sys

staged, destination = map(os.fsencode, sys.argv[1:])
rename = ctypes.CDLL(None, use_errno=True).renamex_np
rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
rename.restype = ctypes.c_int
RENAME_SWAP = 0x00000002
RENAME_EXCL = 0x00000004
flags = RENAME_SWAP if os.path.lexists(destination) else RENAME_EXCL
if rename(staged, destination, flags) != 0:
    sys.exit(f"Could not publish {os.fsdecode(destination)}: {os.strerror(ctypes.get_errno())}")
PY
}

if [[ "$RAGREP_MODE" == --build ]]; then
  ragrep_publish_bundle "$RAGREP_STAGE/Ragrep.app" "$RAGREP_APP"
  echo "$RAGREP_APP"
  exit
fi

RAGREP_INSTALL_STAGE="$(mktemp -d /Applications/.ragrep.XXXXXX)"
trap 'rm -rf "$RAGREP_STAGE" "$RAGREP_INSTALL_STAGE"' EXIT
ditto "$RAGREP_STAGE/Ragrep.app" "$RAGREP_INSTALL_STAGE/Ragrep.app"
codesign --verify --deep --strict "$RAGREP_INSTALL_STAGE/Ragrep.app"

ragrep_wait_exit() {
  local attempts="$1" message="$2"
  shift 2
  for ((attempt = 0; attempt < attempts; attempt++)); do
    if ! pgrep "$@" >/dev/null; then return; fi
    sleep 0.1
  done
  echo "$message" >&2
  exit 1
}

pkill -x Ragrep || true
pkill -x RagrepHost || true
ragrep_wait_exit 50 "Ragrep is still shutting down. Try the command again once it quits." -x 'Ragrep|RagrepHost'
# A worker outlives a killed service until its current publish ends. A worker of
# the new version must not load an index beside one of the previous version.
ragrep_wait_exit 600 "A Ragrep index worker is still publishing. Try the command again once it exits." \
  -f '/Ragrep\.app/Contents/Library/LoginItems/RagrepHost\.app/Contents/Resources/bin/ragrep serve'

ragrep_publish_bundle "$RAGREP_STAGE/Ragrep.app" "$RAGREP_APP"
ragrep_publish_bundle "$RAGREP_INSTALL_STAGE/Ragrep.app" "$RAGREP_INSTALLED_APP"
printf 'Installed %s\n' "$RAGREP_INSTALLED_APP" >&2

ragrep_launch_app() {
  local -a ragrep_environment=()
  if [[ -n "${RAGREP_DATA_DIR:-}" ]]; then
    ragrep_environment+=(--env "RAGREP_DATA_DIR=$RAGREP_DATA_DIR")
  fi
  if [[ -n "${RAGREP_UI_TIMING_FILE:-}" ]]; then
    ragrep_environment+=(--env "RAGREP_UI_TIMING_FILE=$RAGREP_UI_TIMING_FILE")
  fi
  open -n ${ragrep_environment[@]+"${ragrep_environment[@]}"} "$RAGREP_INSTALLED_APP"
}

case "$RAGREP_MODE" in
  --debug) lldb -- "$RAGREP_INSTALLED_APP/Contents/MacOS/Ragrep" ;;
  --logs|--telemetry)
    ragrep_launch_app
    /usr/bin/log stream --info --style compact --predicate 'process == "Ragrep" OR process == "RagrepHost"'
    ;;
  --verify)
    ragrep_launch_app
    python3 "$RAGREP_ROOT/script/verify_macos.py"
    RAGREP_RUNNING="$(ps -axww -o comm=)"
    grep -Fxq "$RAGREP_INSTALLED_APP/Contents/MacOS/Ragrep" <<< "$RAGREP_RUNNING"
    grep -Fxq "$RAGREP_INSTALLED_APP/Contents/Library/LoginItems/RagrepHost.app/Contents/MacOS/RagrepHost" <<< "$RAGREP_RUNNING"
    ;;
  run) ragrep_launch_app ;;
esac
