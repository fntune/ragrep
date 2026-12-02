#!/usr/bin/env bash
# Build a Developer ID distribution without installing or launching the app.
set -euo pipefail
: "${RAGREP_SIGNING_IDENTITY:?Set the full Developer ID Application identity.}"
: "${RAGREP_NOTARY_PROFILE:?Set the notarytool keychain profile.}"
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
RAGREP_BUILD_DIR="$stage/products" RAGREP_DESKTOP_PROFILE=release RAGREP_SKIP_RUST_BUILD=0 \
  RAGREP_REQUIRE_RUNTIME_NOTICES=1 "$root/script/build_and_run.sh" --build
mkdir "$stage/image"
app="$stage/image/Ragrep.app"
mv "$stage/products/Build/Products/Debug/Ragrep.app" "$app"
host="$app/Contents/Library/LoginItems/RagrepHost.app"
runtime="$host/Contents/Resources"
extension="$app/Contents/Extensions/RagrepShortcuts.appex"

sign() {
  codesign --force --options runtime --timestamp --sign "$RAGREP_SIGNING_IDENTITY" "$@"
}
shopt -s nullglob
for library in "$runtime"/lib/*.dylib; do sign "$library"; done
sign --entitlements "$root/macos/Config/Node.entitlements" "$runtime/bin/node"
sign "$runtime/bin/ragrep"
sign --entitlements "$root/macos/Shortcuts/Shortcuts.entitlements" "$extension"
sign "$host"
sign "$app"
codesign --verify --deep --strict "$app"
"$runtime/bin/node" -e 'if (!Array.from({ length: 20000 }, (_, i) => i).includes(19999)) process.exit(1)'
"$runtime/bin/ragrep" --version

# Staple the ticket to the app before building the disk image for offline users.
ditto -c -k --keepParent "$app" "$stage/Ragrep.zip"
notarize() {
  local result="$stage/notary.json"
  xcrun notarytool submit "$1" --keychain-profile "$RAGREP_NOTARY_PROFILE" \
    --wait --output-format json > "$result"
  if [[ "$(plutil -extract status raw "$result")" != Accepted ]]; then
    cat "$result" >&2
    return 1
  fi
}
notarize "$stage/Ragrep.zip"
xcrun stapler staple "$app"
xcrun stapler validate "$app"
spctl --assess --type execute "$app"

image="Ragrep-$(uname -m).dmg"
hdiutil create -quiet -srcfolder "$stage/image" -volname Ragrep -format UDZO "$stage/$image"
codesign --force --timestamp --sign "$RAGREP_SIGNING_IDENTITY" "$stage/$image"
notarize "$stage/$image"
xcrun stapler staple "$stage/$image"
xcrun stapler validate "$stage/$image"
mv -f "$stage/$image" "$output/$image"
printf '%s\n' "$output/$image"
