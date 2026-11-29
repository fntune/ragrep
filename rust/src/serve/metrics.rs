//! Prometheus-format metrics for `ragrep serve`.
//!
//! Initialises a process-wide `PrometheusHandle` at startup and serves its
//! rendered output at `/metrics`. Histograms get a generous bucket layout so
//! both fast (cached query) and slow (cold rerank) latencies are captured.
//! Search-stage histograms use a denser sub-millisecond prefix because the
//! internal boundaries are often faster than one end-to-end request bucket.
//!
//! Surfaces emitted by handlers:
//! - `ragrep_search_total{mode}` — request count per mode (`batch` for
//!   `POST /search/batch`).
//! - `ragrep_search_errors_total{kind}` — errors classified by category.
//! - `ragrep_search_duration_seconds{mode}` — end-to-end latency histogram
//!   (`batch` for `POST /search/batch`).
//! - `ragrep_search_stage_duration_seconds{mode,stage}` — fixed internal
//!   search-stage latency histogram for capacity diagnosis. `mode` is one of
//!   `grep`, `semantic`, `hybrid`, or `batch`; `stage` is a fixed allow-list
//!   covering route-level stages plus hybrid retrieval substages.
//! - `ragrep_search_degraded_total{reason,mode}` — searches served degraded
//!   (`reason=rerank_unavailable` RRF fallback, or `embed_unavailable` BM25-only);
//!   `mode` is the originally requested search mode.
//! - `ragrep_embed_query_total{outcome}` — query-embedding cache outcome:
//!   `hit` (warm), `miss` (ran the embedder), `coalesced` (shared a concurrent
//!   in-flight embed, no call), `breaker_open` (skipped the call — circuit open,
//!   degraded to BM25), `error`. `miss` counts real embedder calls.
//! - `ragrep_embed_query_duration_seconds` — query-embedding call latency on a
//!   cache miss (real provider RTT); cache hits/coalesced waiters make no call.
//! - `ragrep_embed_query_timeout_total` — query embeds that failed on a client
//!   timeout (a slow provider, visible before the breaker trips).
//! - `ragrep_embed_breaker_state` — query-embed circuit breaker: 0 closed,
//!   1 half-open, 2 open.
//! - `ragrep_embed_inflight` — query embeds currently in flight to the provider
//!   (blocking-pool pressure).
//! - `ragrep_request_rejected_total{reason}` — protected requests rejected by
//!   router resilience or handler admission: `reason=overload` (concurrency/work
//!   limit) or `timeout` (per-request deadline).
//! - `ragrep_request_rejected_source_total{source,reason}` — the same reject
//!   events split by bounded source (`handler` work admission or `router`
//!   resilience), for overload diagnosis without changing the public total.
//! - `ragrep_search_work_capacity` / `ragrep_search_work_available` — sampled
//!   handler work-admission capacity and currently available permits.
//! - `ragrep_search_work_rejected_total{route}` and
//!   `ragrep_search_work_rejected_permits_total{route,kind}` — handler
//!   admission rejects split by bounded route (`search` or `batch`) plus summed
//!   requested/available/capacity permits at those rejects.
//! - `ragrep_query_cache_size` — query-embedding cache entry count (sampled at
//!   scrape).
//! - `ragrep_runtime_reload_total` — successful runtime generation reloads
//!   (HTTP reload, SIGHUP, record write, or activate).
//! - `ragrep_publish_enqueued_total{index}` — deferred publish requests queued
//!   by record writes.
//! - `ragrep_publish_attempt_total{index,outcome}` — publish attempts after the
//!   background publisher drains the dirty set; `outcome` is `success` only when
//!   scoped ingest, runtime reload, and watermark advancement all completed.
//! - `ragrep_publish_duration_seconds{index,outcome}` — wall time for one
//!   publish attempt, including reload on the success path.
//! - `ragrep_publish_pending{index}` — 1 while an index has a pending publish
//!   watermark in memory, else 0 (sampled at scrape).
//! - `ragrep_index_chunks` — gauge sampled at scrape time.

use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::State,
    http::{header, StatusCode},
    response::IntoResponse,
};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
use ragrep_engine::metrics as engine_metrics;

const DURATION_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.010, 0.025, 0.050, 0.100, 0.250, 0.500, 1.0, 2.5, 5.0, 10.0,
];

const SEARCH_STAGE_DURATION_BUCKETS: &[f64] = &[
    0.000_010, 0.000_025, 0.000_050, 0.000_100, 0.000_250, 0.000_500, 0.001, 0.0025, 0.005, 0.010,
    0.025, 0.050, 0.100, 0.250, 0.500, 1.0, 2.5, 5.0, 10.0,
];

/// Initialise the global metrics recorder. The first caller wins; subsequent
/// callers receive a handle to the previously-installed recorder so test
/// processes still observe metrics.
pub fn install() -> anyhow::Result<PrometheusHandle> {
    let builder = PrometheusBuilder::new()
        .set_buckets_for_metric(Matcher::Suffix("_seconds".into()), DURATION_BUCKETS)
        .map_err(|e| anyhow::anyhow!("metrics bucket configuration: {e}"))?
        .set_buckets_for_metric(
            Matcher::Full("ragrep_search_stage_duration_seconds".into()),
            SEARCH_STAGE_DURATION_BUCKETS,
        )
        .map_err(|e| anyhow::anyhow!("metrics bucket configuration: {e}"))?;
    let handle = builder
        .install_recorder()
        .map_err(|e| anyhow::anyhow!("installing metrics recorder: {e}"))?;
    Ok(handle)
}

#[derive(Clone)]
pub struct MetricsState {
    pub handle: Arc<PrometheusHandle>,
}

pub async fn render(State(state): State<Arc<crate::serve::AppState>>) -> impl IntoResponse {
    let Some(handle) = state.metrics.as_ref() else {
        return (
            StatusCode::NOT_FOUND,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            "metrics not enabled".to_string(),
        );
    };
    sample_gauges(&state);
    let body = handle.handle.render();
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

/// Sample state-backed gauges immediately before rendering a metrics view. Raw
/// `/metrics` and `/admin/metrics` both call this so dashboard polling does not
/// lag behind Prometheus scrapes.
pub fn sample_gauges(state: &crate::serve::AppState) {
    set_query_cache_size(state.engine.query_cache().len());
    if let Ok(summary) = state.engine.summary() {
        set_index_chunks(summary.chunks);
    }
    engine_metrics::set_embed_breaker_state(state.engine.embed_breaker_state());
    engine_metrics::set_rerank_breaker_state(state.engine.rerank_breaker_state());
    set_search_work_capacity(state.search_work_capacity());
    set_search_work_available(state.search_work_available());
    for (index, pending) in state.publish_pending_by_index() {
        set_publish_pending(&index, pending);
    }
}

/// Record one search request: increments the per-mode counter and observes
/// the elapsed duration. Errors should also call `record_error` separately.
pub fn observe_search(mode: &str, started: Instant) {
    let elapsed = started.elapsed().as_secs_f64();
    metrics::counter!("ragrep_search_total", "mode" => mode.to_string()).increment(1);
    metrics::histogram!("ragrep_search_duration_seconds", "mode" => mode.to_string())
        .record(elapsed);
}

pub fn record_error(kind: &'static str) {
    metrics::counter!("ragrep_search_errors_total", "kind" => kind).increment(1);
}

pub fn set_index_chunks(count: usize) {
    metrics::gauge!("ragrep_index_chunks").set(count as f64);
}

/// Query-embedding cache entry count, sampled at scrape time in [`render`].
pub fn set_query_cache_size(entries: usize) {
    metrics::gauge!("ragrep_query_cache_size").set(entries as f64);
}

pub fn record_publish_enqueued(index: &str) {
    metrics::counter!("ragrep_publish_enqueued_total", "index" => index.to_string()).increment(1);
}

/// One publish attempt for a configured index. `outcome` is intentionally a
/// small closed set (`success` or `failure`) chosen by the caller at the publish
/// policy boundary, not derived from arbitrary error strings.
pub fn observe_publish_attempt(index: &str, outcome: &'static str, started: Instant) {
    let index = index.to_string();
    metrics::counter!(
        "ragrep_publish_attempt_total",
        "index" => index.clone(),
        "outcome" => outcome
    )
    .increment(1);
    metrics::histogram!(
        "ragrep_publish_duration_seconds",
        "index" => index,
        "outcome" => outcome
    )
    .record(started.elapsed().as_secs_f64());
}

/// Pending deferred publish gauge, sampled from `AppState::dirty` at scrape time.
/// Values are 1/0 rather than sequence numbers so summing the series gives the
/// number of indexes awaiting publish.
pub fn set_publish_pending(index: &str, pending: bool) {
    metrics::gauge!("ragrep_publish_pending", "index" => index.to_string()).set(if pending {
        1.0
    } else {
        0.0
    });
}

/// A protected request rejected by router resilience or handler admission:
/// `reason="overload"` (load-shed at the concurrency/work limit) or
/// `reason="timeout"` (exceeded the per-request deadline).
pub fn record_request_rejected(reason: &'static str) {
    metrics::counter!("ragrep_request_rejected_total", "reason" => reason).increment(1);
}

/// Source-specific reject counter. `source` is a fixed serving boundary, not
/// request input: `handler` for work-weighted search admission and `router` for
/// tower timeout/load-shed resilience.
pub fn record_request_rejected_source(source: &'static str, reason: &'static str) {
    metrics::counter!(
        "ragrep_request_rejected_source_total",
        "source" => source,
        "reason" => reason,
    )
    .increment(1);
}

pub fn set_search_work_capacity(permits: usize) {
    metrics::gauge!("ragrep_search_work_capacity").set(permits as f64);
}

pub fn set_search_work_available(permits: usize) {
    metrics::gauge!("ragrep_search_work_available").set(permits as f64);
}

pub fn record_search_work_rejected(
    route: &'static str,
    requested: u32,
    available: usize,
    capacity: usize,
) {
    metrics::counter!("ragrep_search_work_rejected_total", "route" => route).increment(1);
    metrics::counter!(
        "ragrep_search_work_rejected_permits_total",
        "route" => route,
        "kind" => "requested",
    )
    .increment(requested as u64);
    metrics::counter!(
        "ragrep_search_work_rejected_permits_total",
        "route" => route,
        "kind" => "available",
    )
    .increment(available as u64);
    metrics::counter!(
        "ragrep_search_work_rejected_permits_total",
        "route" => route,
        "kind" => "capacity",
    )
    .increment(capacity as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_stage_buckets_capture_sub_millisecond_work() {
        assert!(SEARCH_STAGE_DURATION_BUCKETS[0] < DURATION_BUCKETS[0]);
        assert!(SEARCH_STAGE_DURATION_BUCKETS.contains(&0.000_100));
        assert!(SEARCH_STAGE_DURATION_BUCKETS.contains(&0.000_500));
        assert!(SEARCH_STAGE_DURATION_BUCKETS.contains(&DURATION_BUCKETS[0]));
    }
}
