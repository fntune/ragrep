//! Embed-domain circuit breaker: the query embedder's resilience instance.
//!
//! The query path's one hard dependency is the embedding provider. When it is
//! down or slow, a semantic/hybrid query otherwise pays the full client timeout
//! before falling back to BM25 — and because the embed call runs on a blocking
//! thread, a sustained outage exhausts the blocking pool. The generic breaker
//! lives in [`crate::http::breaker`]; this facade only supplies the
//! `RAGREP_EMBED_BREAKER_*` env names. The breaker is owned by `Engine` and
//! checked in `Engine::embed_query`.

pub use crate::http::breaker::{BreakerState, CircuitBreaker};

const ENV_ENABLED: &str = "RAGREP_EMBED_BREAKER_ENABLED";
const ENV_FAILURES: &str = "RAGREP_EMBED_BREAKER_FAILURES";
const ENV_COOLDOWN_MS: &str = "RAGREP_EMBED_BREAKER_COOLDOWN_MS";

/// Build the query-embed breaker from `RAGREP_EMBED_BREAKER_*`
/// (enabled=true, failures=5, cooldown=15s by default).
pub fn from_env() -> CircuitBreaker {
    CircuitBreaker::from_env(ENV_ENABLED, ENV_FAILURES, ENV_COOLDOWN_MS)
}
