//! Rerank providers and the cross-provider degradation contract.
//!
//! `rerank()` returns a `RerankOutcome` rather than a bare `Vec<Item>` so the
//! hybrid search path can distinguish three cases:
//!
//! - **rerank succeeded** → items present, `degraded = false`
//! - **rerank disabled** (`provider = "none"`) → items empty, `degraded = false`
//! - **rerank failed/skipped** → items empty, `degraded = true`
//!
//! In both empty cases the hybrid path falls back to RRF ordering. The
//! `degraded` flag is propagated to the response envelope so callers can
//! observe when a search ran without the reranker.
//!
//! A circuit breaker (owned by `Engine`, supplied via `HybridOpts`) guards the
//! provider call: when it is open the call is *skipped* and the search degrades
//! to RRF immediately, so a reranker outage cannot pin blocking threads on the
//! retry budget after the request itself has already timed out.

pub mod breaker;
pub mod local;
pub mod voyage;

use crate::http::breaker::CircuitBreaker;

#[derive(Debug, Clone)]
pub struct Item {
    pub index: usize,
    pub score: f32,
}

#[derive(Debug, Clone, Default)]
pub struct RerankOutcome {
    pub items: Vec<Item>,
    /// True when the configured provider failed after retries, or the breaker
    /// skipped the call; the caller should fall back to pre-rerank ordering and
    /// report degradation. False when the provider succeeded or rerank is
    /// disabled.
    pub degraded: bool,
}

/// Provider-agnostic rerank: route by provider string.
///
/// `breaker` (when present) gates the provider call: an open breaker skips the
/// call and returns `degraded = true`; otherwise the call's outcome is reported
/// to the breaker so repeated failures trip it. Unknown providers are a
/// configuration error (`Err`). Runtime failures from a known provider are
/// softened to `Ok(degraded = true)` so an upstream wobble never 500s `/search`.
pub fn rerank(
    provider: &str,
    model: &str,
    query: &str,
    docs: &[&str],
    top_k: usize,
    breaker: Option<&CircuitBreaker>,
) -> anyhow::Result<RerankOutcome> {
    match provider {
        "none" => Ok(RerankOutcome::default()),
        "fastembed" => match local::rerank(model, query, docs, top_k) {
            Ok(items) => Ok(RerankOutcome {
                items,
                degraded: false,
            }),
            Err(_) => Ok(RerankOutcome {
                items: Vec::new(),
                degraded: true,
            }),
        },
        "voyage" => {
            // Breaker open → skip the provider call entirely and degrade to RRF.
            if breaker.is_some_and(|b| !b.allow()) {
                tracing::warn!(
                    target: "ragrep::rerank",
                    "rerank degraded: breaker open, skipping voyage call"
                );
                return Ok(RerankOutcome {
                    items: Vec::new(),
                    degraded: true,
                });
            }
            match voyage::rerank(model, query, docs, top_k) {
                Ok(items) => {
                    if let Some(b) = breaker {
                        b.on_success();
                    }
                    Ok(RerankOutcome {
                        items,
                        degraded: false,
                    })
                }
                Err(e) => {
                    if let Some(b) = breaker {
                        b.on_failure();
                    }
                    tracing::warn!(
                        target: "ragrep::rerank",
                        "rerank degraded: voyage failed after retries: {e:#}"
                    );
                    Ok(RerankOutcome {
                        items: Vec::new(),
                        degraded: true,
                    })
                }
            }
        }
        other => anyhow::bail!("rerank provider '{other}' not yet supported in the Rust port"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_provider_short_circuits_without_socket() {
        // No env vars required; no network. Pure path.
        let outcome = rerank("none", "anything", "q", &["doc1", "doc2"], 5, None).unwrap();
        assert!(outcome.items.is_empty());
        assert!(!outcome.degraded);
    }

    #[test]
    fn unknown_provider_is_configuration_error() {
        let err = rerank("cohere", "rerank-x", "q", &["d"], 1, None).unwrap_err();
        assert!(format!("{err}").contains("rerank provider 'cohere' not yet supported"));
    }

    #[test]
    fn open_breaker_skips_voyage_call_and_degrades() {
        // Trip the breaker (threshold 1), then a voyage rerank must degrade
        // WITHOUT touching the network — no VOYAGE_API_KEY, no socket.
        let cb = CircuitBreaker::for_test(1, 60_000);
        cb.on_failure();
        let outcome = rerank("voyage", "rerank-2.5", "q", &["doc"], 1, Some(&cb)).unwrap();
        assert!(outcome.degraded, "open breaker must degrade");
        assert!(outcome.items.is_empty());
    }
}
