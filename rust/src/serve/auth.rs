//! Authentication policies for `ragrep serve`.
//!
//! Three modes:
//!
//! - **Open** — unauthenticated. Default for local dev.
//! - **Bearer** — single static token, set via `RAGREP_AUTH_TOKEN`. Existing
//!   behavior; suitable for a single-tenant deployment.
//! - **TenantKeyed** — per-tenant API keys with an `index_id` scope
//!   allow-list. Keys are stored hashed (sha256:hex); the raw key is never
//!   compared. Loaded from a TOML file at `RAGREP_API_KEYS_FILE`. On a match
//!   the resolved `TenantScope` is inserted into request extensions so
//!   handlers can authorize searches against the caller's scope.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, Request, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

/// Per-tenant authorization scope: which `index_id`s the caller may
/// search/read, and whether the key carries operator privileges (admin API).
#[derive(Debug, Clone)]
pub struct TenantScope {
    pub name: String,
    /// Allowed `index_id`s.
    pub allow: Vec<String>,
    /// Operator keys may call the `/admin/*` management API. Ordinary tenant
    /// keys cannot: they can only search indexes in their own allow-list.
    pub operator: bool,
}

impl TenantScope {
    /// True when `index_id` is in the allow-list. `index_id = None` means "no
    /// explicit scope"; in that case the caller must be allowed *something*
    /// (per-chunk filtering using `allow` happens downstream in `Filters`).
    pub fn permits(&self, index_id: Option<&str>) -> bool {
        ragrep_engine::search::permits(&self.allow, index_id)
    }
}

/// Authorize a single-index operation against the caller's scope. `None` scope
/// means auth is open or single-tenant bearer (no per-index restriction), so it
/// always passes. The error is prefixed `forbidden:` so handler error mappers
/// translate it to `403`, matching `/search`.
pub fn authorize_index(scope: Option<&TenantScope>, index_id: &str) -> Result<()> {
    if let Some(scope) = scope {
        if !scope.permits(Some(index_id)) {
            bail!(
                "forbidden: tenant {} not permitted for index={index_id}",
                scope.name
            );
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub enum Policy {
    Open,
    Bearer {
        token: String,
    },
    TenantKeyed {
        /// Key: sha256 of the raw API key (hex, lowercase, no `sha256:` prefix).
        /// Value: scope.
        keys: Arc<HashMap<String, TenantScope>>,
    },
}

impl Policy {
    pub fn from_env() -> Result<Self> {
        if let Some(path) = env_non_empty("RAGREP_API_KEYS_FILE") {
            let keys = load_keys_file(Path::new(&path))
                .with_context(|| format!("loading API keys from {path}"))?;
            return Ok(Self::TenantKeyed {
                keys: Arc::new(keys),
            });
        }

        if let Some(token) = env_non_empty("RAGREP_AUTH_TOKEN") {
            return Ok(Self::Bearer { token });
        }

        match env_non_empty("RAGREP_AUTH_MODE").as_deref() {
            None | Some("off" | "none" | "open") => Ok(Self::Open),
            Some("bearer" | "token") => {
                bail!(
                    "RAGREP_AUTH_MODE={mode} requires RAGREP_AUTH_TOKEN",
                    mode = env_non_empty("RAGREP_AUTH_MODE").unwrap_or_default()
                )
            }
            Some("tenant-keyed") => bail!(
                "RAGREP_AUTH_MODE=tenant-keyed requires RAGREP_API_KEYS_FILE pointing at a TOML keys file"
            ),
            Some(mode) => bail!(
                "unsupported RAGREP_AUTH_MODE={mode}; expected off, bearer, token, or tenant-keyed"
            ),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Open => "open".into(),
            Self::Bearer { .. } => "bearer".into(),
            Self::TenantKeyed { keys } => format!("tenant-keyed:{} keys", keys.len()),
        }
    }
}

pub fn apply<S>(router: Router<S>, policy: Policy) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    match policy {
        Policy::Open => router,
        Policy::Bearer { .. } | Policy::TenantKeyed { .. } => {
            router.layer(middleware::from_fn_with_state(policy, require_auth))
        }
    }
}

async fn require_auth(
    State(policy): State<Policy>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    match policy {
        Policy::Open => next.run(req).await,
        Policy::Bearer { token } => {
            if bearer_matches(req.headers(), &token) {
                next.run(req).await
            } else {
                unauthorized()
            }
        }
        Policy::TenantKeyed { keys } => {
            let Some(raw) = bearer_from_headers(req.headers()) else {
                return unauthorized();
            };
            let key_hash = hash_api_key(raw);
            let Some(scope) = keys.get(&key_hash) else {
                return unauthorized();
            };
            req.extensions_mut().insert(scope.clone());
            next.run(req).await
        }
    }
}

fn bearer_matches(headers: &HeaderMap, expected: &str) -> bool {
    // Compare sha256 digests, not the raw secrets: hashing fixes both operands
    // to 32 bytes and `constant_time_eq` folds every byte, so neither the
    // length nor the content of the token leaks through comparison timing.
    bearer_from_headers(headers)
        .is_some_and(|actual| constant_time_eq(&sha256(actual), &sha256(expected)))
}

/// SHA-256 of `value` as raw bytes (the digest `hash_api_key` hex-encodes).
fn sha256(value: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(value.as_bytes());
    hasher.finalize().into()
}

/// Branchless byte-wise equality: ORs every XORed byte so the running time
/// depends only on the (fixed) length, not on where the first mismatch is.
fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn bearer_from_headers(headers: &HeaderMap) -> Option<&str> {
    bearer_token(headers, header::AUTHORIZATION.as_str())
}

fn bearer_token<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let raw = headers.get(name)?.to_str().ok()?.trim();
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .map(str::trim)
        .filter(|token| !token.is_empty())
}

/// Axum middleware that rejects tenant-scoped requests on operator-only routes
/// (the `/admin/*` management API). Requests in Open or Bearer mode carry no
/// `TenantScope` extension and pass through. A tenant-keyed request with
/// `operator = true` also passes; an ordinary tenant key returns 403.
pub async fn require_operator(req: Request<Body>, next: Next) -> Response {
    if let Some(scope) = req.extensions().get::<TenantScope>() {
        if !scope.operator {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "forbidden: operator access required" })),
            )
                .into_response();
        }
    }
    next.run(req).await
}

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "error": "unauthorized" })),
    )
        .into_response()
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// SHA-256(raw_key), lowercase hex. The keys file stores these hashes; raw
/// keys are never compared to file contents.
pub fn hash_api_key(raw: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let out = hasher.finalize();
    let mut s = String::with_capacity(out.len() * 2);
    for byte in out {
        s.push_str(&format!("{byte:02x}"));
    }
    s
}

#[derive(Debug, Deserialize)]
struct KeysFile {
    #[serde(default)]
    keys: HashMap<String, RawScope>,
}

#[derive(Debug, Deserialize)]
struct RawScope {
    name: String,
    #[serde(default)]
    allow: Vec<RawAllow>,
    #[serde(default)]
    operator: bool,
}

#[derive(Debug, Deserialize)]
struct RawAllow {
    index: String,
}

fn load_keys_file(path: &Path) -> Result<HashMap<String, TenantScope>> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let parsed: KeysFile =
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    let mut out = HashMap::with_capacity(parsed.keys.len());
    for (key_hash, scope) in parsed.keys {
        if !is_hex_sha256(&key_hash) {
            bail!(
                "invalid key hash {key_hash}: expected 64 lowercase hex chars (sha256 of raw key)"
            );
        }
        let allow: Vec<String> = scope.allow.into_iter().map(|a| a.index).collect();
        out.insert(
            key_hash,
            TenantScope {
                name: scope.name,
                allow,
                operator: scope.operator,
            },
        );
    }
    Ok(out)
}

fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64
        && s.chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_authorization_bearer() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            "Bearer secret".parse().expect("valid header"),
        );

        assert!(bearer_matches(&headers, "secret"));
        assert!(!bearer_matches(&headers, "other"));
    }

    #[test]
    fn rejects_missing_bearer_prefix() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            "secret".parse().expect("valid header"),
        );

        assert!(!bearer_matches(&headers, "secret"));
    }

    #[test]
    fn hash_api_key_is_stable_lowercase_hex() {
        let h = hash_api_key("abc");
        assert_eq!(
            h,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(is_hex_sha256(&h));
    }

    #[test]
    fn authorize_index_rejects_index_outside_scope() {
        let scope = TenantScope {
            name: "example-client".into(),
            allow: vec!["help-articles".into()],
            operator: false,
        };
        assert!(authorize_index(Some(&scope), "help-articles").is_ok());
        let err = authorize_index(Some(&scope), "help-offers").unwrap_err();
        assert!(format!("{err}").starts_with("forbidden:"));
        assert!(authorize_index(None, "help-offers").is_ok());
    }

    #[test]
    fn scope_permits_exact_match() {
        let s = TenantScope {
            name: "x".into(),
            allow: vec!["help-articles".into()],
            operator: false,
        };
        assert!(s.permits(Some("help-articles")));
        assert!(!s.permits(Some("help-offers")));
        assert!(!s.permits(Some("help-videos")));
    }

    #[test]
    fn scope_permits_unscoped_query_when_any_allow_entry() {
        let s = TenantScope {
            name: "x".into(),
            allow: vec!["help-articles".into()],
            operator: false,
        };
        // No explicit index → caller can issue an unscoped query; chunk-level
        // filtering will restrict results to their allow set.
        assert!(s.permits(None));
    }

    #[test]
    fn scope_rejects_unscoped_query_with_empty_allow() {
        let s = TenantScope {
            name: "x".into(),
            allow: vec![],
            operator: false,
        };
        assert!(!s.permits(None));
    }

    #[test]
    fn load_keys_file_parses_toml() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys.toml");
        std::fs::write(
            &path,
            r#"
            [keys.ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad]
            name = "example-client"
            allow = [
              { index = "help-articles" },
              { index = "help-videos" },
            ]
            "#,
        )
        .unwrap();

        let keys = load_keys_file(&path).unwrap();
        assert_eq!(keys.len(), 1);
        let scope = keys
            .values()
            .next()
            .expect("at least one scope after parsing");
        assert_eq!(scope.name, "example-client");
        assert_eq!(scope.allow, vec!["help-articles", "help-videos"]);
    }

    #[test]
    fn load_keys_file_rejects_uppercase_or_short_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys.toml");
        std::fs::write(
            &path,
            r#"
            [keys.NOTAREALHASH]
            name = "x"
            allow = []
            "#,
        )
        .unwrap();
        let err = load_keys_file(&path).unwrap_err();
        assert!(format!("{err:#}").contains("invalid key hash"));
    }
}
