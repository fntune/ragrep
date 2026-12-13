#!/bin/sh
# Install the Ragrep CLI and bundled plugins for the current user.
# Inspect this file before running it. No sudo, shell profile changes or model downloads.
# Verify the release asset IDs and digests at
# https://api.github.com/repos/fntune/ragrep/releases/tags/v0.1.2

set -eu
umask 077

fail() {
    printf 'ragrep: %s\n' "$1" >&2
    exit 1
}

install_ragrep() {
    version=0.1.2
    case "$(uname -s)/$(uname -m)" in
        Darwin/arm64)
            asset=828520163
            digest=4fca8741d33be2a73157972ea528a1fcda6c304000263cf7978448798760b699
            ;;
        Linux/aarch64|Linux/arm64)
            asset=828520166
            digest=6637253c17d04c17d1ca883fc9cd48c3b3d61f6242b677d78752df28ac5d73c4
            ;;
        Linux/x86_64)
            asset=828520164
            digest=c898d59e667d248503c0144724bb2dea8b74d3b4151cef74f34fae8e82e12626
            ;;
        *) fail 'Use Apple Silicon macOS or GNU/Linux on ARM64 or x86_64. Other platforms require a source build.' ;;
    esac

    case "${HOME:?Set HOME to your home directory}" in
        /*) ;;
        *) fail 'HOME must be an absolute path.' ;;
    esac
    bin="$HOME/.local/bin"
    share="$HOME/.local/share/ragrep-cli"
    if [ -e "$bin/ragrep" ] || [ -L "$bin/ragrep" ]; then
        fail "$bin/ragrep already exists. Check the current installation before you replace it."
    fi

    mkdir -p "$bin" "$share"
    dir=$(mktemp -d "$share/$version.XXXXXXXX")
    trap 'rm -rf "$dir"' EXIT
    trap 'exit 1' INT TERM HUP
    archive="$dir/ragrep.tar.gz"
    curl -q --proto '=https' --proto-redir '=https' -fsSL --connect-timeout 15 --max-time 180 \
        -H 'Accept: application/octet-stream' -o "$archive" \
        "https://api.github.com/repos/fntune/ragrep/releases/assets/$asset"

    if command -v sha256sum >/dev/null 2>&1; then
        sum=$(sha256sum < "$archive")
    else
        sum=$(shasum -a 256 < "$archive")
    fi
    [ "${sum%% *}" = "$digest" ] || fail 'SHA-256 mismatch. Discarded the download.'
    tar -xzf "$archive" -C "$dir" ragrep LICENSE plugins
    rm "$archive"
    [ "$("$dir/ragrep" --version)" = "ragrep $version" ] || fail 'The binary failed its version check.'
    ln -s "$dir/ragrep" "$bin/ragrep"
    trap - EXIT INT TERM HUP

    printf 'Installed Ragrep %s in %s\n' "$version" "$dir"
    printf 'Verify with "%s/ragrep" --version\n' "$bin"
    case ":$PATH:" in
        *":$bin:"*) ;;
        *) printf '%s\n' "To use this directory in the current shell, run export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
    esac
}

install_ragrep
