#!/usr/bin/env bash
# Build a Developer ID distribution without installing or launching the app.
set -euo pipefail
case "$#:${1:-}" in
  0:|1:--sign-only|2:--notarize) ;;
  *) echo "usage: distribute_macos.sh [--sign-only | --notarize path/to/Ragrep.app]" >&2; exit 2 ;;
esac
mode="${1:-distribute}"
: "${RAGREP_SIGNING_IDENTITY:?Set the full Developer ID Application identity.}"
if [[ "$mode" != --sign-only ]]; then
  : "${RAGREP_NOTARY_PROFILE:?Set the notarytool keychain profile.}"
fi
if [[ "$(uname -m)" != arm64 ]]; then
  echo "Build the release on Apple Silicon without Rosetta." >&2
  exit 1
fi
case "$RAGREP_SIGNING_IDENTITY" in
  "Developer ID Application: "*) ;;
  *) echo "Expected a Developer ID Application identity." >&2; exit 2 ;;
esac
if ! security find-identity -v -p codesigning | grep -F "\"$RAGREP_SIGNING_IDENTITY\"" >/dev/null; then
  echo "The signing identity is unavailable in Keychain." >&2
  exit 1
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="$root/macos/build"
mkdir -p "$output"
stage="$(mktemp -d "$output/.distribution.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/image"
app="$stage/image/Ragrep.app"
host="$app/Contents/Library/LoginItems/RagrepHost.app"
runtime="$host/Contents/Resources"
extension="$app/Contents/Extensions/RagrepShortcuts.appex"
shopt -s nullglob

sign() {
  codesign --force --options runtime --timestamp --sign "$RAGREP_SIGNING_IDENTITY" "$@"
}

if [[ "$mode" == --notarize ]]; then
  ditto "${2:?Supply a signed Ragrep.app.}" "$app"
else
  if [[ ! -s "$root/ui/dist/index.html" ]]; then
    echo "Build the web console in ui/dist before packaging the release." >&2
    exit 1
  fi
  RAGREP_BUILD_DIR="$stage/products" RAGREP_DESKTOP_PROFILE=release RAGREP_SKIP_RUST_BUILD=0 \
    RAGREP_REQUIRE_RUNTIME_NOTICES=1 "$root/script/build_and_run.sh" --build
  mv "$stage/products/Build/Products/Debug/Ragrep.app" "$app"
  for library in "$runtime"/lib/*.dylib; do sign "$library"; done
  sign --identifier cc.ragrep.node --entitlements "$root/macos/Config/Node.entitlements" "$runtime/bin/node"
  sign --identifier cc.ragrep.service "$runtime/bin/ragrep"
  sign --entitlements "$root/macos/Shortcuts/Shortcuts.entitlements" "$extension"
  sign "$host"
  sign "$app"
fi

version="$(plutil -extract CFBundleShortVersionString raw "$root/macos/Config/App.plist")"
build="$(plutil -extract CFBundleVersion raw "$root/macos/Config/App.plist")"
check_bundle() {
  local plist="$1/Contents/Info.plist"
  if [[ "$(plutil -extract CFBundleIdentifier raw "$plist")" != "$2" ||
        "$(plutil -extract CFBundleShortVersionString raw "$plist")" != "$version" ||
        "$(plutil -extract CFBundleVersion raw "$plist")" != "$build" ||
        "$(plutil -extract LSMinimumSystemVersion raw "$plist")" != 26.0 ]]; then
    echo "Expected $2 $version ($build) for macOS 26.0 in $plist" >&2
    exit 1
  fi
}
check_bundle "$app" cc.ragrep.app
check_bundle "$host" cc.ragrep.host
check_bundle "$extension" cc.ragrep.app.shortcuts
codesign --verify --deep --strict "$app"
for binary in "$app/Contents/MacOS/Ragrep" "$host/Contents/MacOS/RagrepHost" \
    "$extension/Contents/MacOS/RagrepShortcuts" "$runtime"/bin/{node,ragrep} "$runtime"/lib/*.dylib; do
  codesign --verify --strict "$binary"
  signature="$(codesign -dv --verbose=2 "$binary" 2>&1)"
  if ! grep -Fxq "Authority=$RAGREP_SIGNING_IDENTITY" <<< "$signature" ||
      [[ "$signature" != *"(runtime)"* ]]; then
    echo "Expected Developer ID and hardened runtime for $binary" >&2
    exit 1
  fi
  minimum="$(xcrun vtool -arch arm64 -show-build "$binary" | awk '$1 == "minos" {print $2}')"
  IFS=. read -r major minor patch <<< "${minimum:?Missing arm64 minimum OS version for $binary}"
  if (( major > 26 || (major == 26 && (minor > 0 || patch > 0)) )); then
    echo "$binary requires macOS $minimum. Choose a runtime that supports macOS 26.0." >&2
    exit 1
  fi
done
"$runtime/bin/node" -e 'if (parseInt(process.versions.node) < 22 || !Array.from({ length: 20000 }, (_, i) => i).includes(19999)) process.exit(1)'
"$runtime/bin/ragrep" --version | grep -Fx "ragrep $version"

if [[ "$mode" == --sign-only ]]; then
  candidate="$(mktemp -d "$output/signed.XXXXXX")/Ragrep.app"
  mv "$app" "$candidate"
  printf '%s\n' "$candidate"
  exit
fi

# Staple the ticket to the app before building the disk image for offline users.
ditto -c -k --keepParent "$app" "$stage/Ragrep.zip"
notarize() {
  local result="$stage/notary.json"
  xcrun notarytool submit "$1" --keychain-profile "$RAGREP_NOTARY_PROFILE" \
    --wait --output-format json > "$result"
  cat "$result" >&2
  [[ "$(plutil -extract status raw "$result")" == Accepted ]]
}
notarize "$stage/Ragrep.zip"
xcrun stapler staple "$app"
xcrun stapler validate "$app"
spctl --assess --type execute "$app"

image="Ragrep-arm64.dmg"
ln -s /Applications "$stage/image/Applications"
hdiutil create -quiet -srcfolder "$stage/image" -volname Ragrep -format UDZO "$stage/$image"
codesign --force --timestamp --sign "$RAGREP_SIGNING_IDENTITY" "$stage/$image"
notarize "$stage/$image"
xcrun stapler staple "$stage/$image"
xcrun stapler validate "$stage/$image"
spctl --assess --type open --context context:primary-signature "$stage/$image"
mv -f "$stage/$image" "$output/$image"
(cd "$output" && shasum -a 256 "$image" > "$image.sha256")
printf '%s\n' "$output/$image"
