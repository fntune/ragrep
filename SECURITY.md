# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/fntune/ragrep/security/advisories/new)
or email <hello@fntune.com> with “Ragrep security” in the subject. Include the
affected version or commit, the impact, and enough detail to locate the defect.
Keep credentials and personal records out of the report.

You should get an acknowledgement within a few days. Fixes ship in a new release,
and the advisory is published once a fixed version is available.

## Scope

This policy covers the following components:

- The Rust CLI and engine, the `ragrep serve` HTTP API, bearer and tenant-key authentication, and release artifacts.
- The personal knowledge service (`ragrep service`), its `/v1` API, the MCP server, the credential broker and source plugins.
- The Ragrep macOS app and its background host, including Keychain access and Spotlight integration.
- The TypeScript and Python SDKs and the Raycast extension.

Out of scope: vulnerabilities in embedding or rerank providers themselves, and
deployments that expose `ragrep serve` to untrusted networks without
authentication. A local `ragrep serve` is unauthenticated by default; set an
auth mode before exposing it (see [Operations](docs/OPERATIONS.md#authentication)).

## Supported versions

Security fixes go into the latest release.
