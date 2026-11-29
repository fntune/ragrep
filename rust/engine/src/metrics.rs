//! Metric events the engine emits through the `metrics` facade. The host
//! process installs the recorder; without one these calls are no-ops.

use std::time::{Duration, Instant};

const SEARCH_STAGE_MODES: &[&str] = &["grep", "semantic", "hybrid", "batch"];
const SEARCH_STAGES: &[&str] = &[
    "runtime",
    "cursor",
    "filters",
    "candidates",
    "embed",
    "retrieval",
    "dense",
    "bm25",
    "rrf",
    "rerank",
    "paginate",
    "format",
];

pub fn timed_stage<T>(mode: &str, stage: &'static str, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let value = f();
    observe_search_stage(mode, stage, started);
    value
}

pub fn observe_search_stage(mode: &str, stage: &str, started: Instant) {
    observe_search_stage_duration(mode, stage, started.elapsed());
}

pub fn observe_search_stage_duration(mode: &str, stage: &str, elapsed: Duration) {
    let Some(mode) = search_stage_mode(mode) else {
        return;
    };
    let Some(stage) = search_stage(stage) else {
        return;
    };
    ::metrics::histogram!(
        "ragrep_search_stage_duration_seconds",
        "mode" => mode,
        "stage" => stage,
    )
    .record(elapsed.as_secs_f64());
}

fn search_stage_mode(mode: &str) -> Option<&'static str> {
    SEARCH_STAGE_MODES
        .iter()
        .copied()
        .find(|known| *known == mode)
}

fn search_stage(stage: &str) -> Option<&'static str> {
    SEARCH_STAGES.iter().copied().find(|known| *known == stage)
}

pub fn record_search_degraded(reason: &'static str, mode: &str) {
    ::metrics::counter!("ragrep_search_degraded_total", "reason" => reason, "mode" => mode.to_string())
        .increment(1);
}

pub fn record_embed_query(outcome: &'static str) {
    ::metrics::counter!("ragrep_embed_query_total", "outcome" => outcome).increment(1);
}

/// Observe one query-embedding call latency: the provider round-trip on a cache
/// miss (`Source::Computed`). Cache hits and coalesced waiters make no call and
/// are not recorded, so this histogram reflects real embedder RTT — the
/// dashboard Providers panel reads its p50/p95 from here.
pub fn observe_embed_query_duration(started: Instant) {
    ::metrics::histogram!("ragrep_embed_query_duration_seconds")
        .record(started.elapsed().as_secs_f64());
}

/// One successful runtime reload (any trigger: HTTP reload, SIGHUP, record
/// write, or generation activate).
pub fn record_runtime_reload() {
    ::metrics::counter!("ragrep_runtime_reload_total").increment(1);
}

/// Encode the query-embed circuit-breaker state for alerting:
/// 0 = closed (healthy), 1 = half-open (probing), 2 = open (failing fast to BM25).
pub fn set_embed_breaker_state(state: crate::embed::breaker::BreakerState) {
    use crate::embed::breaker::BreakerState;
    let v = match state {
        BreakerState::Closed => 0.0,
        BreakerState::HalfOpen => 1.0,
        BreakerState::Open => 2.0,
    };
    ::metrics::gauge!("ragrep_embed_breaker_state").set(v);
}

/// Encode the rerank circuit-breaker state for alerting:
/// 0 = closed (healthy), 1 = half-open (probing), 2 = open (failing fast to RRF order).
pub fn set_rerank_breaker_state(state: crate::http::breaker::BreakerState) {
    use crate::http::breaker::BreakerState;
    let v = match state {
        BreakerState::Closed => 0.0,
        BreakerState::HalfOpen => 1.0,
        BreakerState::Open => 2.0,
    };
    ::metrics::gauge!("ragrep_rerank_breaker_state").set(v);
}

/// One query embed that failed specifically on a client timeout (distinct from
/// other embed errors), so a slow provider shows up before the breaker trips.
pub fn record_embed_query_timeout() {
    ::metrics::counter!("ragrep_embed_query_timeout_total").increment(1);
}

/// Track query embeds in flight to the provider — the direct blocking-pool
/// pressure signal. Paired inc/dec around the embed call.
pub fn inc_embed_inflight() {
    ::metrics::gauge!("ragrep_embed_inflight").increment(1.0);
}

pub fn dec_embed_inflight() {
    ::metrics::gauge!("ragrep_embed_inflight").decrement(1.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_stage_labels_are_bounded() {
        assert_eq!(search_stage_mode("grep"), Some("grep"));
        assert_eq!(search_stage_mode("semantic"), Some("semantic"));
        assert_eq!(search_stage_mode("hybrid"), Some("hybrid"));
        assert_eq!(search_stage_mode("batch"), Some("batch"));
        assert_eq!(search_stage_mode("../../../tmp"), None);

        assert_eq!(search_stage("runtime"), Some("runtime"));
        assert_eq!(search_stage("retrieval"), Some("retrieval"));
        assert_eq!(search_stage("dense"), Some("dense"));
        assert_eq!(search_stage("bm25"), Some("bm25"));
        assert_eq!(search_stage("rrf"), Some("rrf"));
        assert_eq!(search_stage("rerank"), Some("rerank"));
        assert_eq!(search_stage("query-text"), None);
    }
}
