//! Rerank-domain circuit breaker: the reranker's resilience instance.
//!
//! Rerank is hybrid search's optional, degradable second pass. Without a
//! breaker a reranker outage makes every hybrid query pay the full retry budget
//! (per-attempt timeout × attempts + backoff) on a blocking thread before
//! falling back to RRF order — long after the request itself timed out. The
//! generic breaker lives in [`crate::http::breaker`]; this facade only supplies
//! the `RAGREP_RERANK_BREAKER_*` env names. The breaker is owned by `Engine`
//! and threaded into [`super::rerank`] via `HybridOpts`.

pub use crate::http::breaker::{BreakerState, CircuitBreaker};

const ENV_ENABLED: &str = "RAGREP_RERANK_BREAKER_ENABLED";
const ENV_FAILURES: &str = "RAGREP_RERANK_BREAKER_FAILURES";
const ENV_COOLDOWN_MS: &str = "RAGREP_RERANK_BREAKER_COOLDOWN_MS";

/// Build the rerank breaker from `RAGREP_RERANK_BREAKER_*`
/// (enabled=true, failures=5, cooldown=15s by default).
pub fn from_env() -> CircuitBreaker {
    CircuitBreaker::from_env(ENV_ENABLED, ENV_FAILURES, ENV_COOLDOWN_MS)
}
