# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/fntune/ragrep/security/advisories/new)
rather than in a public issue. Include the version or commit, what an attacker
can do, and steps to reproduce.

You should get an acknowledgement within a few days. Fixes ship in a new release,
and the advisory is published once a fixed version is available.

## Scope

In scope: the `ragrep` binary, its HTTP server (`ragrep serve`), authentication
(`RAGREP_AUTH_TOKEN`, `RAGREP_API_KEYS_FILE`), the source-plugin protocol, and
the release artifacts.

Out of scope: vulnerabilities in embedding or rerank providers themselves, and
deployments that expose `ragrep serve` to untrusted networks without
authentication. A local `ragrep serve` is unauthenticated by default; set an
auth mode before exposing it (see [Operations](docs/OPERATIONS.md#authentication)).

## Supported versions

Security fixes go into the latest release.
