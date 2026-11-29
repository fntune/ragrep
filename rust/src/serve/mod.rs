//! HTTP search service.

pub mod admin;
pub mod auth;
pub mod knowledge;
pub mod metrics;
pub mod published;
pub mod rerank;
pub mod search;
pub mod sources;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use axum::{
    error_handling::HandleErrorLayer,
    extract::{DefaultBodyLimit, State},
    http::{header, HeaderMap, HeaderName, StatusCode, Uri},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
    BoxError, Json, Router,
};
use rust_embed::RustEmbed;
use serde_json::json;
use tower::ServiceBuilder;
use tower_http::{
    catch_panic::CatchPanicLayer,
    limit::RequestBodyLimitLayer,
    request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer},
    trace::TraceLayer,
};

use crate::config::Config;
use crate::embed::{self, Embedder};
use ragrep_engine::{runtime, Engine};

pub struct AppState {
    pub engine: Engine,
    pub sources: Arc<crate::source::Host>,
    /// Work-weighted search permits held inside blocking search tasks. Plain
    /// single-leg search spends one permit; filtered/date-constrained searches
    /// and multi-leg batches spend more, so expensive shapes shed before they
    /// can occupy the process until the router timeout.
    search_work: Arc<tokio::sync::Semaphore>,
    search_work_capacity: usize,
    /// Prometheus handle for `/metrics`. `None` when metrics weren't installed
    /// (e.g. unit tests). Initialised in `cli::serve::run`.
    pub metrics: Option<metrics::MetricsState>,
    /// Process start, for the admin-overview uptime.
    started: Instant,
    /// Bounded newest-first ring of recent search events backing the dashboard
    /// live query stream. Capped at `RECENT_QUERY_CAP`.
    recent: Mutex<VecDeque<admin::QueryEvent>>,
    /// Per-index pending-publish watermark: the highest write sequence whose raw
    /// records await a background publish. Drained by the publisher task.
    dirty: Mutex<HashMap<String, u64>>,
    /// Per-index published watermark: the highest write sequence reflected in a
    /// completed publish+reload. Readiness for a write of seq S is
    /// `published[index] >= S` (see `/knowledge/readiness`).
    published: Mutex<HashMap<String, u64>>,
    publish_errors: Mutex<HashMap<String, &'static str>>,
    publish_progress: Mutex<HashMap<String, crate::ingest::pipeline::Progress>>,
    /// Monotonic source of per-write publish sequence numbers.
    publish_seq: AtomicU64,
    /// Wakes the background publisher when an index is marked dirty.
    publish_notify: Arc<tokio::sync::Notify>,
}

struct PublishAttempt {
    index_id: String,
    seq: u64,
    started: Instant,
    token: Option<String>,
}

impl AppState {
    pub fn load(cfg: Config) -> Result<Self> {
        let embedder = embed::make_configured(&cfg.embedding)?;
        Self::with_embedder(cfg, embedder)
    }

    /// Build a state around a caller-supplied embedder, loading the active
    /// generation from `cfg.index_dir`. Useful for integration tests and
    /// embedded callers that bypass the config-driven embedder factory.
    pub fn with_embedder(cfg: Config, embedder: Box<dyn Embedder>) -> Result<Self> {
        let engine = Engine::open(cfg, Some(embedder))?;
        let search_work_capacity = max_inflight_from_env();
        let raw_dir = engine.config().raw_dir();
        let sources = Arc::new(crate::source::Host::load(&raw_dir)?);
        let dirty: HashMap<String, u64> = engine
            .registry()
            .ids()
            .filter_map(
                |id| match crate::ingest::records::publication_token(&raw_dir, id) {
                    Ok(Some(_)) => Some(Ok((id.to_string(), 1))),
                    Ok(None) => None,
                    Err(error) => Some(Err(error)),
                },
            )
            .collect::<Result<_>>()?;
        Ok(Self {
            engine,
            sources,
            search_work: Arc::new(tokio::sync::Semaphore::new(search_work_capacity)),
            search_work_capacity,
            metrics: None,
            started: Instant::now(),
            recent: Mutex::new(VecDeque::with_capacity(RECENT_QUERY_CAP)),
            dirty: Mutex::new(dirty),
            published: Mutex::new(HashMap::new()),
            publish_errors: Mutex::new(HashMap::new()),
            publish_progress: Mutex::new(HashMap::new()),
            publish_seq: AtomicU64::new(1),
            publish_notify: Arc::new(tokio::sync::Notify::new()),
        })
    }

    pub fn try_acquire_search_work(
        &self,
        permits: u32,
    ) -> std::result::Result<tokio::sync::OwnedSemaphorePermit, tokio::sync::TryAcquireError> {
        Arc::clone(&self.search_work).try_acquire_many_owned(permits)
    }

    pub fn search_work_available(&self) -> usize {
        self.search_work.available_permits()
    }

    pub fn search_work_capacity(&self) -> usize {
        self.search_work_capacity
    }

    /// Assign a write a publish sequence and mark its index dirty, waking the
    /// background publisher. The returned seq is the readiness token the caller
    /// polls `/knowledge/readiness/{index_id}?seq=` against.
    pub fn enqueue_publish(&self, index_id: &str) -> u64 {
        let seq = self.publish_seq.fetch_add(1, Ordering::SeqCst) + 1;
        if let Ok(mut dirty) = self.dirty.lock() {
            let e = dirty.entry(index_id.to_string()).or_insert(0);
            *e = (*e).max(seq);
        }
        if self.engine.registry().contains(index_id) {
            metrics::record_publish_enqueued(index_id);
        }
        self.publish_notify.notify_one();
        seq
    }

    /// Highest write sequence published (and reloaded) for `index_id`; 0 when
    /// nothing has been published for it yet.
    pub fn published_seq(&self, index_id: &str) -> u64 {
        self.published
            .lock()
            .ok()
            .and_then(|p| p.get(index_id).copied())
            .unwrap_or(0)
    }

    /// Per-index pending publish state for gauge sampling. Includes every
    /// configured index with a stable 0/1 value, so a scrape after a successful
    /// publish clears previously-pending series instead of leaving stale gauges.
    pub fn publish_pending_by_index(&self) -> Vec<(String, bool)> {
        let dirty = self.dirty.lock().ok();
        let mut out: BTreeMap<String, bool> = self
            .engine
            .registry()
            .ids()
            .map(|index| {
                let pending = dirty.as_ref().is_some_and(|d| d.contains_key(index));
                (index.to_string(), pending)
            })
            .collect();
        if let Some(dirty) = dirty.as_ref() {
            for index in dirty.keys() {
                if self.engine.registry().contains(index) {
                    out.insert(index.clone(), true);
                }
            }
        }
        out.into_iter().collect()
    }

    fn restore_dirty(&self, index_id: &str, seq: u64) -> Result<()> {
        let mut dirty = self
            .dirty
            .lock()
            .map_err(|_| anyhow!("dirty lock poisoned"))?;
        let cur = dirty.entry(index_id.to_string()).or_insert(0);
        *cur = (*cur).max(seq);
        Ok(())
    }

    pub fn publication_error(&self, index_id: &str) -> Option<&'static str> {
        self.publish_errors.lock().ok()?.get(index_id).copied()
    }

    pub fn publication_progress(
        &self,
        index_id: &str,
    ) -> Option<crate::ingest::pipeline::Progress> {
        self.publish_progress.lock().ok()?.get(index_id).cloned()
    }

    fn publication_failed(&self, index_id: &str) {
        if let Ok(mut errors) = self.publish_errors.lock() {
            errors.insert(index_id.into(), "Index publication failed; retrying");
        }
    }

    /// Drain the dirty set and publish each index once via the SAME pipeline as
    /// CLI ingest (no fork), then reload. The drained batch reads raw records at
    /// publish time, so it includes every write up to the drain. Per-index
    /// failures stay dirty for a later retry; successful indexes advance the
    /// published watermark. Synchronous (runs the blocking pipeline) — call from
    /// a blocking context.
    pub fn publish_dirty_once(&self) -> Result<()> {
        self.publish_dirty_with_pause(false)
    }

    fn publish_dirty_with_pause(&self, defer_when_paused: bool) -> Result<()> {
        if defer_when_paused && self.sources.paused() {
            return Ok(());
        }
        let raw_dir = self.engine.config().raw_dir();
        // Record persistence precedes the in-memory enqueue; recover that gap
        // after a crash or a failed enqueue without waiting for another write.
        for index_id in self.engine.registry().ids() {
            if crate::ingest::records::publication_token(&raw_dir, index_id)?.is_some() {
                let mut dirty = self
                    .dirty
                    .lock()
                    .map_err(|_| anyhow!("dirty lock poisoned"))?;
                if !dirty.contains_key(index_id) {
                    let seq = self.publish_seq.fetch_add(1, Ordering::SeqCst) + 1;
                    dirty.insert(index_id.to_string(), seq);
                }
            }
        }
        let batch: HashMap<String, u64> = match self.dirty.lock() {
            Ok(mut d) => std::mem::take(&mut *d),
            Err(_) => return Err(anyhow!("dirty lock poisoned")),
        };
        if batch.is_empty() {
            return Ok(());
        }
        let mut published_ok: Vec<PublishAttempt> = Vec::new();
        for (index_id, seq) in batch {
            if defer_when_paused && self.sources.paused() {
                self.restore_dirty(&index_id, seq)?;
                continue;
            }
            let started = Instant::now();
            let token = crate::ingest::records::publication_token_for_attempt(&raw_dir, &index_id);
            if defer_when_paused && self.sources.paused() {
                self.restore_dirty(&index_id, seq)?;
                continue;
            }
            if let Ok(mut errors) = self.publish_errors.lock() {
                errors.remove(&index_id);
            }
            let attempt = token.and_then(|token| {
                self.engine.ingest(
                    &index_id,
                    &crate::ingest::records::Jsonl(&raw_dir),
                    &|progress| {
                        if let Ok(mut entries) = self.publish_progress.lock() {
                            entries.insert(index_id.clone(), progress);
                        }
                    },
                )?;
                Ok(token)
            });
            match attempt {
                Ok(token) => published_ok.push(PublishAttempt {
                    index_id,
                    seq,
                    started,
                    token,
                }),
                Err(e) => {
                    self.publication_failed(&index_id);
                    if self.engine.registry().contains(&index_id) {
                        metrics::observe_publish_attempt(&index_id, "failure", started);
                    }
                    tracing::warn!(
                        target: "ragrep::publish",
                        "deferred publish failed for index {index_id}: {e:#}; will retry"
                    );
                    self.restore_dirty(&index_id, seq)?;
                }
            }
        }
        if !published_ok.is_empty() {
            if let Err(e) = self.engine.reload() {
                for attempt in &published_ok {
                    self.publication_failed(&attempt.index_id);
                    if self.engine.registry().contains(&attempt.index_id) {
                        metrics::observe_publish_attempt(
                            &attempt.index_id,
                            "failure",
                            attempt.started,
                        );
                    }
                    self.restore_dirty(&attempt.index_id, attempt.seq)?;
                }
                return Err(e);
            }
            let mut published = match self.published.lock() {
                Ok(published) => published,
                Err(_) => {
                    for attempt in &published_ok {
                        if self.engine.registry().contains(&attempt.index_id) {
                            metrics::observe_publish_attempt(
                                &attempt.index_id,
                                "failure",
                                attempt.started,
                            );
                        }
                        self.restore_dirty(&attempt.index_id, attempt.seq)?;
                    }
                    return Err(anyhow!("published lock poisoned"));
                }
            };
            for attempt in published_ok {
                crate::ingest::records::complete_publication(
                    &raw_dir,
                    &attempt.index_id,
                    attempt.token.as_deref(),
                )?;
                if let Ok(mut progress) = self.publish_progress.lock() {
                    progress.remove(&attempt.index_id);
                }
                if let Ok(mut errors) = self.publish_errors.lock() {
                    errors.remove(&attempt.index_id);
                }
                let cur = published.entry(attempt.index_id.clone()).or_insert(0);
                *cur = (*cur).max(attempt.seq);
                if self.engine.registry().contains(&attempt.index_id) {
                    metrics::observe_publish_attempt(&attempt.index_id, "success", attempt.started);
                }
            }
        }
        Ok(())
    }

    /// Background publisher loop: wakes on a dirty signal (fast path) or every
    /// 5s (retry backstop for a previously-failed publish), then drains and
    /// publishes on the blocking pool while knowledge work is unpaused. Spawn
    /// once at startup (`cli::serve`); runs as a daemon, with a final drain on
    /// graceful shutdown.
    pub async fn run_publisher(self: Arc<Self>) {
        tokio::spawn(crate::source::Host::run(Arc::clone(&self)));
        let notify = Arc::clone(&self.publish_notify);
        let mut retry = tokio::time::interval(Duration::from_secs(5));
        retry.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = notify.notified() => {}
                _ = retry.tick() => {}
            }
            let state = Arc::clone(&self);
            match tokio::task::spawn_blocking(move || state.publish_dirty_with_pause(true)).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    tracing::warn!(target: "ragrep::publish", "publish cycle failed: {e:#}")
                }
                Err(e) => {
                    tracing::warn!(target: "ragrep::publish", "publish task join error: {e}")
                }
            }
        }
    }

    /// Record a search event into the recent-query ring (newest-first, capped at
    /// `RECENT_QUERY_CAP`). Called once per `search::execute`, so `/search` and
    /// each `/search/batch` leg are both captured.
    pub fn record_query(&self, event: admin::QueryEvent) {
        if let Ok(mut ring) = self.recent.lock() {
            ring.push_front(event);
            ring.truncate(RECENT_QUERY_CAP);
        }
    }

    /// Snapshot the most recent search events, newest first, up to `limit`.
    pub fn recent_queries(&self, limit: usize) -> Vec<admin::QueryEvent> {
        self.recent
            .lock()
            .map(|ring| ring.iter().take(limit).cloned().collect())
            .unwrap_or_default()
    }

    /// Whole seconds since process start, for the admin overview uptime.
    pub fn uptime_secs(&self) -> u64 {
        self.started.elapsed().as_secs()
    }
}

/// Managed worker protocol, including the ordering of deletion publication.
pub const WORKER_PROTOCOL: u64 = 3;

pub(crate) const WORKER_LOCK_ENV: &str = "RAGREP_WORKER_LOCK";

pub(crate) fn open_worker_lock(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// Body size cap for JSON / record-write endpoints. Override with
/// `RAGREP_MAX_BODY_BYTES`.
const DEFAULT_MAX_BODY_BYTES: usize = 1 << 20; // 1 MiB
const REQUEST_ID_HEADER: &str = "x-request-id";
/// Cap on the recent-query ring buffer backing the dashboard live stream.
const RECENT_QUERY_CAP: usize = 200;
/// Max concurrent requests on the protected router before load-shedding a 503.
/// Search work currently runs in `spawn_blocking`, and a router timeout does
/// not cancel that blocking task. Keep the default conservative so overload
/// sheds before abandoned search work can saturate the process. Override with
/// `RAGREP_MAX_INFLIGHT`.
const DEFAULT_MAX_INFLIGHT: usize = 256;
/// Per-request deadline on the protected router; must exceed the query-embed
/// timeout so a legitimately slow embed still returns. `RAGREP_REQUEST_TIMEOUT_MS`.
const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 8000;

fn max_inflight_from_env() -> usize {
    std::env::var("RAGREP_MAX_INFLIGHT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(DEFAULT_MAX_INFLIGHT)
}

/// The retrieval-console SPA, built from `../ui` and embedded at compile time.
/// `build.rs` syncs the Vite output into this crate-local `webdist/` (kept inside
/// the crate so `cross`'s container mount sees it; a sibling `../ui/dist` is not
/// mounted). Served unauthenticated (the shell holds no secret); its data calls
/// carry the bearer token like any other client.
#[derive(RustEmbed)]
#[folder = "webdist"]
struct Assets;

/// Serve an embedded asset by path, falling back to `index.html` for unknown
/// routes so the client-side console renders on `/` or a hard refresh. The
/// explicit API routes outrank this fallback, so `/search`, `/admin/*`, etc. are
/// never shadowed.
async fn static_handler(uri: Uri) -> Response {
    let raw = uri.path().trim_start_matches('/');
    let path = if raw.is_empty() { "index.html" } else { raw };
    if let Some(asset) = Assets::get(path) {
        let mime = mime_guess::from_path(path).first_or_octet_stream();
        return (
            [(header::CONTENT_TYPE, mime.as_ref())],
            asset.data.into_owned(),
        )
            .into_response();
    }
    match Assets::get("index.html") {
        Some(asset) => (
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            asset.data.into_owned(),
        )
            .into_response(),
        None => (StatusCode::NOT_FOUND, "dashboard not built").into_response(),
    }
}

fn request_id(headers: &HeaderMap) -> &str {
    headers
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .unwrap_or("-")
}

pub fn router(state: Arc<AppState>, auth_policy: auth::Policy) -> Router {
    let body_limit = std::env::var("RAGREP_MAX_BODY_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_BODY_BYTES);
    let max_inflight = max_inflight_from_env();
    let request_timeout = Duration::from_millis(
        std::env::var("RAGREP_REQUEST_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_REQUEST_TIMEOUT_MS),
    );
    let request_id_header = HeaderName::from_static(REQUEST_ID_HEADER);

    // Admin routes: operator-only in tenant-keyed mode. Ordinary tenant keys
    // (TenantScope::operator == false) are rejected with 403 so they cannot
    // read cross-tenant query history or server config. Open and Bearer callers
    // carry no TenantScope and pass through.
    let admin_routes = Router::new()
        .route("/admin/overview", get(admin::overview))
        .route("/admin/indexes", get(admin::indexes))
        .route("/admin/generations", get(admin::generations))
        .route(
            "/admin/generations/:id/activate",
            post(admin::activate_generation),
        )
        .route("/admin/config", get(admin::config))
        .route("/admin/metrics", get(admin::metrics))
        .route("/admin/queries/recent", get(admin::recent_queries))
        .layer(middleware::from_fn(auth::require_operator));

    let source_routes = Router::new()
        .route("/knowledge/sources", get(sources::list))
        .route("/knowledge/sources/pause", post(sources::pause))
        .route(
            "/knowledge/sources/:id",
            get(sources::get)
                .put(sources::configure)
                .delete(sources::remove),
        )
        .route(
            "/knowledge/sources/:id/configuration",
            axum::routing::put(sources::replace),
        )
        .route("/knowledge/sources/:id/sync", post(sources::sync))
        .route("/knowledge/sources/:id/status", get(sources::get))
        .route("/knowledge/sources/:id/suspend", post(sources::suspend))
        .route("/knowledge/sources/:id/export", get(sources::export))
        .layer(middleware::from_fn(auth::require_operator));

    let protected = auth::apply(
        Router::new()
            .route(
                "/knowledge/records/:index_id",
                get(knowledge::list_records).post(knowledge::batch_records),
            )
            .route(
                "/knowledge/records/:index_id/:id",
                get(knowledge::get_record)
                    .put(knowledge::put_record)
                    .delete(knowledge::delete_record),
            )
            .route(
                "/knowledge/reload",
                get(knowledge::reload).post(knowledge::reload),
            )
            .route("/knowledge/readiness/:index_id", get(knowledge::readiness))
            .route(
                "/knowledge/published-records/:index_id",
                get(published::list),
            )
            .route("/search", get(search::handle).post(search::handle_json))
            .route("/search/batch", post(search::batch))
            .route("/rerank", post(rerank::handle))
            .merge(admin_routes)
            .merge(source_routes),
        auth_policy,
    );

    // Protected routes carry resilience the probes must not: a per-request
    // timeout and a concurrency limit that load-sheds (503) instead of queueing
    // a backlog, so a stampede of distinct-query embeds can't exhaust the
    // blocking pool. `HandleError` maps the layer errors back to responses,
    // keeping the router infallible. Probes/metrics (merged below) are exempt.
    let protected = protected.layer(
        ServiceBuilder::new()
            .layer(HandleErrorLayer::new(handle_protected_overload))
            .timeout(request_timeout)
            .load_shed()
            .concurrency_limit(max_inflight),
    );

    // Operational surface: liveness/readiness/metrics stay UNAUTHENTICATED so
    // Kubernetes probes and Prometheus scrapes work under bearer/tenant-keyed
    // auth (the whole-router wrap would 401 them otherwise).
    let public = Router::new()
        .route("/health", get(health))
        .route("/live", get(live))
        .route("/ready", get(ready))
        .route("/ready/loaded", get(ready_loaded))
        .route("/metrics", get(metrics::render));

    protected
        .merge(public)
        .fallback(static_handler)
        .with_state(state)
        // The configured limit replaces axum's fixed 2 MB extractor default.
        .layer(DefaultBodyLimit::disable())
        .layer(RequestBodyLimitLayer::new(body_limit))
        .layer(CatchPanicLayer::custom(handle_panic))
        .layer(
            TraceLayer::new_for_http()
                .make_span_with(|request: &axum::http::Request<_>| {
                    tracing::info_span!(
                        "http_request",
                        method = %request.method(),
                        path = %request.uri().path(),
                        request_id = %request_id(request.headers()),
                        status = tracing::field::Empty,
                        latency_ms = tracing::field::Empty,
                    )
                })
                .on_request(|request: &axum::http::Request<_>, span: &tracing::Span| {
                    tracing::info!(
                        parent: span,
                        method = %request.method(),
                        path = %request.uri().path(),
                        request_id = %request_id(request.headers()),
                        "request started"
                    );
                })
                .on_response(
                    |response: &axum::http::Response<_>,
                     latency: Duration,
                     span: &tracing::Span| {
                        let status = response.status().as_u16();
                        let latency_ms = latency.as_millis() as u64;
                        span.record("status", status);
                        span.record("latency_ms", latency_ms);
                        tracing::info!(
                            parent: span,
                            status,
                            latency_ms,
                            "request finished"
                        );
                    },
                )
                .on_failure(()),
        )
        .layer(PropagateRequestIdLayer::new(request_id_header.clone()))
        .layer(SetRequestIdLayer::new(request_id_header, MakeRequestUuid))
}

/// Map the protected-router resilience-layer errors to responses: load-shed
/// overload and the per-request timeout both surface as 503 with the standard
/// `{"error": …}` envelope so callers retry with backoff. Anything else is a 500.
async fn handle_protected_overload(err: BoxError) -> Response {
    if err.is::<tower::timeout::error::Elapsed>() {
        metrics::record_request_rejected("timeout");
        metrics::record_request_rejected_source("router", "timeout");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "request timed out" })),
        )
            .into_response();
    }
    if err.is::<tower::load_shed::error::Overloaded>() {
        metrics::record_request_rejected("overload");
        metrics::record_request_rejected_source("router", "overload");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "server overloaded; retry shortly" })),
        )
            .into_response();
    }
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": format!("{err}") })),
    )
        .into_response()
}

/// Convert a handler panic into a 500 (instead of a dropped connection), keeping
/// the `{"error": …}` envelope. The panic has already unwound past the
/// resilience layers; tracing + request-id wrap this layer, so it's logged and
/// id-tagged.
fn handle_panic(err: Box<dyn std::any::Any + Send + 'static>) -> Response {
    let detail = err
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| err.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_string());
    tracing::error!(target: "ragrep::serve", "handler panicked: {detail}");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": "internal error" })),
    )
        .into_response()
}

/// `/health` retained for backward compatibility; equivalent to `/ready`.
async fn health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    ready(State(state)).await
}

/// `/live` — process is up. Cheap; never blocks on dependencies.
async fn live() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok" }))
}

/// `/ready` — process is up AND a runtime index is loaded. Returns 200 even
/// when no generation is published (e.g. fresh install) so smoke tests don't
/// flap; clients should consult `chunks > 0` and `generation` for richer
/// readiness. It also surfaces `embed_circuit` (the query-embed breaker state):
/// the pod stays 200 even when the embedder is unreachable, because search still
/// serves via BM25 — pulling a working-degraded replica from rotation loses more
/// than it saves. Alert on the `ragrep_embed_breaker_state` metric instead.
async fn ready(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let runtime = state.engine.summary().ok();
    Json(ready_payload(&state, "ok", runtime))
}

/// `/ready/loaded` — strict traffic-readiness for deployments that must route
/// only to replicas with a published generation. Unlike `/ready`, this returns
/// 503 for a fresh/empty volume. It intentionally does not fail open embed
/// breakers because search can still serve BM25 fallback.
async fn ready_loaded(State(state): State<Arc<AppState>>) -> (StatusCode, Json<serde_json::Value>) {
    let runtime = state.engine.summary().ok();
    let loaded = runtime
        .as_ref()
        .is_some_and(|summary| summary.chunks > 0 && summary.generation.is_some());
    let status = if loaded { "loaded" } else { "empty" };
    let code = if loaded {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (code, Json(ready_payload(&state, status, runtime)))
}

fn ready_payload(
    state: &AppState,
    status: &'static str,
    runtime: Option<runtime::Summary>,
) -> serde_json::Value {
    let embed_circuit = match state.engine.embed_breaker_state() {
        embed::breaker::BreakerState::Closed => "closed",
        embed::breaker::BreakerState::HalfOpen => "half_open",
        embed::breaker::BreakerState::Open => "open",
    };
    json!({
        "status": status,
        "chunks": runtime.as_ref().map(|summary| summary.chunks).unwrap_or_default(),
        "generation": runtime.and_then(|summary| summary.generation),
        "provider": state.engine.embedder().map(|e| e.provider()),
        "model": state.engine.embedder().map(|e| e.model()),
        "embed_circuit": embed_circuit,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::Write;

    use super::*;
    use crate::config::IndexConfig;
    use crate::index::bm25::Bm25;
    use crate::index::manifest::EmbedderManifest;
    use crate::index::store;
    use crate::ingest::{plugin, records};
    use crate::models::Chunk;
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::ServiceExt;

    fn test_indexes() -> Vec<IndexConfig> {
        vec![
            IndexConfig {
                id: "help-articles".into(),
                connector: "freshdesk".into(),
                metadata_indexes: Vec::new(),
            },
            IndexConfig {
                id: "help-offers".into(),
                connector: "freshdesk".into(),
                metadata_indexes: Vec::new(),
            },
            IndexConfig {
                id: "help-videos".into(),
                connector: "youtube".into(),
                metadata_indexes: Vec::new(),
            },
        ]
    }

    /// Config rooted in a test temp dir: raw records under `raw/`, generations
    /// under `index/`.
    fn test_config(root: &std::path::Path) -> Config {
        let mut cfg = Config::default();
        cfg.data.raw_dir = root.join("raw").display().to_string();
        cfg.data.index_dir = root.join("index").display().to_string();
        cfg.indexes = test_indexes();
        cfg
    }

    /// Baseline `AppState` for tests around a prepared engine. Collapses the
    /// otherwise-identical field block so adding an `AppState` field touches one
    /// place instead of every test.
    fn test_state(engine: Engine) -> AppState {
        AppState {
            sources: Arc::new(crate::source::Host::load(&engine.config().raw_dir()).unwrap()),
            engine,
            search_work: std::sync::Arc::new(tokio::sync::Semaphore::new(DEFAULT_MAX_INFLIGHT)),
            search_work_capacity: DEFAULT_MAX_INFLIGHT,
            metrics: None,
            started: std::time::Instant::now(),
            recent: std::sync::Mutex::new(std::collections::VecDeque::new()),
            dirty: std::sync::Mutex::new(std::collections::HashMap::new()),
            published: std::sync::Mutex::new(std::collections::HashMap::new()),
            publish_errors: std::sync::Mutex::new(std::collections::HashMap::new()),
            publish_progress: Mutex::new(HashMap::new()),
            publish_seq: std::sync::atomic::AtomicU64::new(0),
            publish_notify: std::sync::Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Empty-runtime `AppState` over a fresh temp dir. The dir comes first so it
    /// drops after the state, whose query cache flushes into it on drop.
    fn test_base() -> (tempfile::TempDir, AppState) {
        let dir = tempfile::tempdir().unwrap();
        let engine = Engine::open(test_config(dir.path()), Some(Box::new(DummyEmbedder))).unwrap();
        (dir, test_state(engine))
    }

    struct DummyEmbedder;

    impl Embedder for DummyEmbedder {
        fn provider(&self) -> &str {
            "dummy"
        }

        fn model(&self) -> &str {
            "dummy"
        }

        fn dim(&self) -> usize {
            2
        }

        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }

        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
    }

    struct LogWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl Write for LogWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    static TRACE_CAPTURE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    static TRACE_OUTPUT: std::sync::OnceLock<std::sync::Arc<std::sync::Mutex<Vec<u8>>>> =
        std::sync::OnceLock::new();

    fn trace_output() -> std::sync::Arc<std::sync::Mutex<Vec<u8>>> {
        TRACE_OUTPUT
            .get_or_init(|| {
                let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                let writer = std::sync::Arc::clone(&output);
                let subscriber = tracing_subscriber::fmt()
                    .with_ansi(false)
                    .with_target(false)
                    .with_max_level(tracing::Level::INFO)
                    .with_writer(move || LogWriter(std::sync::Arc::clone(&writer)))
                    .finish();
                tracing::subscriber::set_global_default(subscriber)
                    .expect("installing tracing test subscriber");
                output
            })
            .clone()
    }

    struct CountingEmbedder {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Embedder for CountingEmbedder {
        fn provider(&self) -> &str {
            "dummy"
        }
        fn model(&self) -> &str {
            "dummy"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(vec![1.0, 0.0])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
    }

    /// Counts query embed calls and fails each, as an unavailable provider.
    struct DownEmbedder {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Embedder for DownEmbedder {
        fn provider(&self) -> &str {
            "dummy"
        }
        fn model(&self) -> &str {
            "dummy"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            anyhow::bail!("provider unavailable")
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
    }

    fn hash_publish_config(root: &tempfile::TempDir) -> Config {
        let mut cfg = Config::default();
        cfg.data.raw_dir = root.path().join("raw").display().to_string();
        cfg.data.index_dir = root.path().join("index").display().to_string();
        cfg.embedding.provider = "hash".into();
        cfg.embedding.model_name = "test-hash".into();
        cfg.reranker.provider = "none".into();
        cfg.indexes = vec![IndexConfig {
            id: "help-articles".into(),
            connector: "freshdesk".into(),
            metadata_indexes: Vec::new(),
        }];
        cfg
    }

    fn seed_article(cfg: &Config, id: &str, content: &str) {
        let target = plugin::Target::new(&plugin::freshdesk::PLUGIN, "help-articles").unwrap();
        records::upsert(
            &cfg.raw_dir(),
            &target,
            id,
            serde_json::json!({"title":"Profile","content":content,"status":2}),
        )
        .unwrap();
    }

    #[test]
    fn enqueue_publish_sets_pending_snapshot_for_configured_index() {
        let (_dir, state) = test_base();

        let seq = state.enqueue_publish("help-articles");
        let pending = state.publish_pending_by_index();

        assert_eq!(seq, 1);
        assert_eq!(state.published_seq("help-articles"), 0);
        assert_eq!(
            pending
                .iter()
                .find(|(index, _)| index == "help-articles")
                .map(|(_, pending)| *pending),
            Some(true)
        );
    }

    #[test]
    fn publish_dirty_once_advances_watermark_and_clears_pending() {
        let root = tempfile::tempdir().unwrap();
        let cfg = hash_publish_config(&root);
        seed_article(&cfg, "123", "identity verification flow");
        let state = AppState::load(cfg).unwrap();

        let seq = state.enqueue_publish("help-articles");
        state.publish_dirty_once().unwrap();

        assert_eq!(state.published_seq("help-articles"), seq);
        assert_eq!(state.engine.summary().unwrap().chunks, 1);
        assert_eq!(
            state
                .publish_pending_by_index()
                .iter()
                .find(|(index, _)| index == "help-articles")
                .map(|(_, pending)| *pending),
            Some(false)
        );
    }

    #[tokio::test]
    async fn local_publisher_waits_for_the_deletion_raw_write() {
        let root = tempfile::tempdir().unwrap();
        let cfg = hash_publish_config(&root);
        seed_article(&cfg, "123", "Deleted document");
        let raw_dir = cfg.raw_dir();
        let current = cfg.index_dir().join("CURRENT");
        let state = Arc::new(AppState::load(cfg).unwrap());
        state.sources.set_paused(false);
        state.publish_dirty_with_pause(true).unwrap();
        assert_eq!(state.engine.summary().unwrap().chunks, 1);
        let original = std::fs::read(&current).unwrap();

        let writer = std::fs::File::open(raw_dir.join(".records.lock")).unwrap();
        fs2::FileExt::lock_exclusive(&writer).unwrap();
        let index_raw = raw_dir.join("help-articles");
        // Stop the raw writer after it commits the marker and before the file rename.
        std::fs::write(index_raw.join(".publish-pending"), "deletion-token").unwrap();
        let replacement = tempfile::NamedTempFile::new_in(&index_raw).unwrap();

        let local_worker = state.clone();
        let publication =
            tokio::task::spawn_blocking(move || local_worker.publish_dirty_with_pause(true));
        let early_publish = tokio::time::timeout(Duration::from_secs(2), async {
            while std::fs::read(&current).unwrap() == original {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        replacement
            .persist(index_raw.join("records.jsonl"))
            .unwrap();
        drop(writer);
        publication.await.unwrap().unwrap();

        assert!(records::publication_token(&raw_dir, "help-articles")
            .unwrap()
            .is_none());
        assert_eq!(
            state.engine.summary().unwrap().chunks,
            0,
            "the publisher cleared the marker but still serves the deleted record"
        );
        assert!(
            early_publish.is_err(),
            "published before the raw deletion finished"
        );
    }

    #[test]
    fn stale_background_publisher_cannot_restore_previous_tiling() {
        use crate::ingest::pipeline::{self, Input};

        let root = tempfile::tempdir().unwrap();
        let cfg = hash_publish_config(&root);
        let state = AppState::load(cfg.clone()).unwrap();
        seed_article(&cfg, "a", "first article");
        state.publish_dirty_once().unwrap();

        let mut tiled = cfg.clone();
        tiled.embedding.runtime_dim = Some(1024);
        tiled.embedding.dim_expansion = Some("tile".into());
        let embedder = crate::embed::make_configured(&tiled.embedding).unwrap();
        let raw = cfg.raw_dir();
        pipeline::run(
            Input {
                cfg: &tiled,
                registry: state.engine.registry(),
                embedder: Some(embedder.as_ref()),
                source: &records::Jsonl(&raw),
                index: None,
                force: true,
                mark: None,
            },
            &|_| {},
        )
        .unwrap();
        let current = cfg.index_dir().join("CURRENT");
        let generation = std::fs::read_to_string(&current).unwrap();
        seed_article(&cfg, "b", "second article");
        let sequence = state.enqueue_publish("help-articles");

        state.publish_dirty_once().unwrap();
        assert_eq!(std::fs::read_to_string(&current).unwrap(), generation);
        assert!(state.published_seq("help-articles") < sequence);
        assert!(state.publication_error("help-articles").is_some());
        assert!(records::publication_token(&raw, "help-articles")
            .unwrap()
            .is_some());
    }

    #[test]
    fn publish_dirty_once_retries_ingest_failures() {
        let root = tempfile::tempdir().unwrap();
        let cfg = hash_publish_config(&root);
        let raw = cfg.raw_dir().join("help-articles");
        std::fs::create_dir_all(&raw).unwrap();
        std::fs::write(
            raw.join("records.jsonl"),
            "{\"id\":\"bad\",\"title\":\"missing content\"}\n",
        )
        .unwrap();
        let state = AppState::load(cfg).unwrap();

        let seq = state.enqueue_publish("help-articles");
        state.publish_dirty_once().unwrap();

        assert_eq!(state.published_seq("help-articles"), 0);
        assert_eq!(
            state.dirty.lock().unwrap().get("help-articles").copied(),
            Some(seq)
        );
        assert_eq!(
            state.publication_error("help-articles"),
            Some("Index publication failed; retrying")
        );
        std::fs::write(
            raw.join("records.jsonl"),
            "{\"id\":\"fixed\",\"title\":\"Recovered\",\"content\":\"Healthy content\"}\n",
        )
        .unwrap();
        state.publish_dirty_once().unwrap();
        assert_eq!(state.publication_error("help-articles"), None);
        assert_eq!(state.published_seq("help-articles"), seq);
    }

    #[test]
    fn paused_background_publication_preserves_pending_records_until_idle_after_restart() {
        let root = tempfile::tempdir().unwrap();
        let cfg = hash_publish_config(&root);
        seed_article(&cfg, "123", "Publication waits until the call finishes");
        let state = AppState::load(cfg.clone()).unwrap();
        state.sources.set_paused(true);
        let seq = state.enqueue_publish("help-articles");
        state.publish_dirty_with_pause(true).unwrap();
        assert_eq!(state.engine.summary().unwrap().chunks, 0);
        assert_eq!(state.published_seq("help-articles"), 0);
        assert_eq!(state.dirty.lock().unwrap().get("help-articles"), Some(&seq));
        assert!(
            crate::ingest::records::publication_token(&cfg.raw_dir(), "help-articles")
                .unwrap()
                .is_some()
        );
        drop(state);

        let recovered = AppState::load(cfg).unwrap();
        recovered.sources.set_paused(true);
        recovered.publish_dirty_with_pause(true).unwrap();
        assert_eq!(recovered.engine.summary().unwrap().chunks, 0);
        recovered.sources.set_paused(false);
        recovered.publish_dirty_with_pause(true).unwrap();
        assert_eq!(recovered.engine.summary().unwrap().chunks, 1);
        assert!(crate::ingest::records::publication_token(
            &recovered.engine.config().raw_dir(),
            "help-articles"
        )
        .unwrap()
        .is_none());
    }

    /// Embedder whose model name changes once it has embedded documents, so a
    /// generation it writes no longer matches it at reload.
    struct DriftingEmbedder {
        embedded: std::sync::atomic::AtomicBool,
    }

    impl Embedder for DriftingEmbedder {
        fn provider(&self) -> &str {
            "dummy"
        }

        fn model(&self) -> &str {
            if self.embedded.load(std::sync::atomic::Ordering::SeqCst) {
                "drifted"
            } else {
                "dummy"
            }
        }

        fn dim(&self) -> usize {
            2
        }

        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }

        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            self.embedded
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
    }

    #[test]
    fn reload_failure_keeps_successful_ingest_retryable() {
        let root = tempfile::tempdir().unwrap();
        let cfg = hash_publish_config(&root);
        seed_article(&cfg, "123", "identity verification flow");
        // The scoped ingest succeeds, but the embedder identity changes after
        // embedding, so reload rejects the generation it just wrote.
        let embedder = DriftingEmbedder {
            embedded: std::sync::atomic::AtomicBool::new(false),
        };
        let state = test_state(Engine::open(cfg, Some(Box::new(embedder))).unwrap());

        let seq = state.enqueue_publish("help-articles");
        let err = state.publish_dirty_once().unwrap_err();

        assert!(format!("{err:#}").contains("manifest"));
        assert_eq!(state.published_seq("help-articles"), 0);
        assert_eq!(
            state.dirty.lock().unwrap().get("help-articles").copied(),
            Some(seq)
        );
    }

    #[test]
    fn router_builds_knowledge_record_routes() {
        let chunks = vec![Chunk {
            id: "help-articles:123:0".into(),
            doc_id: "help-articles:123".into(),
            content: "Profile content".into(),
            title: "Profile".into(),
            index_id: "help-articles".into(),
            record_id: "123".into(),
            metadata: BTreeMap::new(),
            asset: None,
        }];
        let (_dir, state) = http_state_with_chunks(chunks);

        let _ = router(state, auth::Policy::Open);
    }

    #[tokio::test]
    async fn live_endpoint_returns_ok_without_runtime() {
        let (_dir, state) = test_base();
        let state = Arc::new(state);
        let app = router(state, auth::Policy::Open);

        let response = app
            .oneshot(Request::builder().uri("/live").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn ready_reports_chunks_and_generation() {
        let (_dir, state) = http_state_with_chunks(vec![chunk("freshdesk:a:0", "alpha")]);
        let app = router(state, auth::Policy::Open);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(response.into_body(), 65_536)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(payload["status"], "ok");
        assert_eq!(payload["chunks"], 1);
        assert!(payload["generation"].as_str().is_some());
        assert_eq!(payload["provider"], "dummy");
        assert_eq!(payload["model"], "dummy");
        assert_eq!(payload["embed_circuit"], "closed");
    }

    #[tokio::test]
    async fn loaded_readiness_requires_published_chunks() {
        let (_empty_dir, empty_state) = test_base();
        let empty_state = Arc::new(empty_state);
        let empty_app = router(empty_state, auth::Policy::Open);
        let empty_response = empty_app
            .oneshot(
                Request::builder()
                    .uri("/ready/loaded")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(empty_response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let empty_body = axum::body::to_bytes(empty_response.into_body(), 65_536)
            .await
            .unwrap();
        let empty_payload: serde_json::Value = serde_json::from_slice(&empty_body).unwrap();
        assert_eq!(empty_payload["status"], "empty");
        assert_eq!(empty_payload["chunks"], 0);
        assert!(empty_payload["generation"].is_null());

        let (_dir, loaded_state) = http_state_with_chunks(vec![chunk("freshdesk:a:0", "alpha")]);
        let loaded_app = router(loaded_state, auth::Policy::Open);
        let loaded_response = loaded_app
            .oneshot(
                Request::builder()
                    .uri("/ready/loaded")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(loaded_response.status(), StatusCode::OK);
        let loaded_body = axum::body::to_bytes(loaded_response.into_body(), 65_536)
            .await
            .unwrap();
        let loaded_payload: serde_json::Value = serde_json::from_slice(&loaded_body).unwrap();
        assert_eq!(loaded_payload["status"], "loaded");
        assert_eq!(loaded_payload["chunks"], 1);
        assert!(loaded_payload["generation"].as_str().is_some());
    }

    #[tokio::test]
    async fn request_id_round_trips_when_supplied_by_caller() {
        let (_dir, state) = test_base();
        let state = Arc::new(state);
        let app = router(state, auth::Policy::Open);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/live")
                    .header("x-request-id", "test-rid-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let header = response
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        assert_eq!(header.as_deref(), Some("test-rid-123"));
    }

    #[tokio::test]
    async fn metrics_endpoint_returns_prometheus_text_format() {
        let handle = match metrics::install() {
            Ok(h) => h,
            Err(_) => {
                // Recorder already installed by an earlier test. Skip — we
                // can't get a handle to it without internal access, and the
                // route itself is exercised in the install case.
                return;
            }
        };
        let (_dir, base) = test_base();
        let state = Arc::new(AppState {
            metrics: Some(metrics::MetricsState {
                handle: Arc::new(handle),
            }),
            ..base
        });
        let app = router(state, auth::Policy::Open);

        let _ = app
            .clone()
            .oneshot(Request::builder().uri("/live").body(Body::empty()).unwrap())
            .await
            .unwrap();

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let body = std::str::from_utf8(&body_bytes).unwrap();
        assert!(
            body.is_empty() || body.contains('#') || body.contains('_'),
            "unexpected metrics body: {body:?}"
        );
    }

    #[tokio::test]
    async fn request_id_minted_when_not_supplied() {
        let (_dir, state) = test_base();
        let state = Arc::new(state);
        let app = router(state, auth::Policy::Open);

        let response = app
            .oneshot(Request::builder().uri("/live").body(Body::empty()).unwrap())
            .await
            .unwrap();

        let header = response
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok());
        assert!(
            header.is_some_and(|h| !h.is_empty()),
            "expected minted x-request-id header; got {header:?}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn request_tracing_logs_request_ids_and_response_fields() {
        let _trace_capture = TRACE_CAPTURE_LOCK.lock().await;
        let output = trace_output();
        output.lock().unwrap().clear();
        tracing::callsite::rebuild_interest_cache();
        let (_dir, state) = test_base();
        let state = Arc::new(state);
        let app = router(state, auth::Policy::Open);

        let supplied = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/live")
                    .header("x-request-id", "test-rid-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(supplied.status(), StatusCode::OK);
        let minted = app
            .oneshot(
                Request::builder()
                    .uri("/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let minted_id = minted
            .headers()
            .get("x-request-id")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .to_string();
        tokio::task::yield_now().await;

        let logs = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert!(logs.contains("test-rid-123"), "logs: {logs}");
        assert!(logs.contains(&minted_id), "logs: {logs}");
        assert!(logs.contains("method=GET"), "logs: {logs}");
        assert!(logs.contains("path=/live"), "logs: {logs}");
        assert!(logs.contains("status=200"), "logs: {logs}");
        assert!(logs.contains("latency_ms"), "logs: {logs}");
    }

    #[tokio::test]
    async fn record_route_rejects_unknown_index() {
        let (_dir, state) = test_base();
        let state = Arc::new(state);
        let app = router(state, auth::Policy::Open);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/knowledge/records/not-a-real-index")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn bearer_auth_exempts_probes_and_metrics_but_guards_search() {
        let (_dir, base) = test_base();
        let config = base.engine.config().clone();
        let make_state = || {
            Arc::new(test_state(
                Engine::open(config.clone(), Some(Box::new(DummyEmbedder))).unwrap(),
            ))
        };
        let policy = || auth::Policy::Bearer {
            token: "secret".into(),
        };

        for path in ["/live", "/ready", "/health"] {
            let resp = router(make_state(), policy())
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "{path} should be auth-exempt"
            );
        }
        let loaded_resp = router(make_state(), policy())
            .oneshot(
                Request::builder()
                    .uri("/ready/loaded")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(loaded_resp.status(), StatusCode::UNAUTHORIZED);

        // /metrics is auth-exempt too (Prometheus scrapes carry no bearer). With
        // no recorder installed in this test it answers 404, not 200 — the point
        // is only that auth never turns it into a 401.
        let metrics_resp = router(make_state(), policy())
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(
            metrics_resp.status(),
            StatusCode::UNAUTHORIZED,
            "/metrics must not require a bearer"
        );

        let unauthed = router(make_state(), policy())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/search/batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"q":"hi","legs":[{"id":"primary","mode":"grep"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauthed.status(), StatusCode::UNAUTHORIZED);

        let authed = router(make_state(), policy())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/search/batch")
                    .header("authorization", "Bearer secret")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"q":"hi","legs":[{"id":"primary","mode":"grep"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(authed.status(), StatusCode::UNAUTHORIZED);

        let config = router(make_state(), policy())
            .oneshot(
                Request::builder()
                    .uri("/admin/config")
                    .header("authorization", "Bearer secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(config.status(), StatusCode::OK);
        let body = axum::body::to_bytes(config.into_body(), 1 << 16)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let routes = body["routes"]["protected"].as_array().unwrap();
        assert!(routes.iter().any(|route| route == "/search/batch"));
        assert!(!routes.iter().any(|route| route == "/knowledge/search"));
    }

    #[tokio::test]
    async fn tenant_key_blocked_from_admin_operator_key_passes() {
        use std::collections::HashMap;
        use std::sync::Arc as StdArc;

        let tenant_hash = auth::hash_api_key("tenant-key");
        let operator_hash = auth::hash_api_key("operator-key");
        let mut keys = HashMap::new();
        keys.insert(
            tenant_hash,
            auth::TenantScope {
                name: "example-client".into(),
                allow: vec!["help-articles".into()],
                operator: false,
            },
        );
        keys.insert(
            operator_hash,
            auth::TenantScope {
                name: "operator".into(),
                allow: vec![],
                operator: true,
            },
        );
        let policy = auth::Policy::TenantKeyed {
            keys: StdArc::new(keys),
        };
        let (_dir, state) = test_base();
        let app = router(Arc::new(state), policy);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/admin/overview")
                    .header("authorization", "Bearer tenant-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/admin/overview")
                    .header("authorization", "Bearer operator-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/search?q=hello&mode=grep")
                    .header("authorization", "Bearer tenant-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(resp.status(), StatusCode::FORBIDDEN);
        assert_ne!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn tenant_search_outside_scope_names_the_tenant() {
        let mut keys = std::collections::HashMap::new();
        keys.insert(
            auth::hash_api_key("tenant-key"),
            auth::TenantScope {
                name: "example-client".into(),
                allow: vec!["help-articles".into()],
                operator: false,
            },
        );
        let policy = auth::Policy::TenantKeyed {
            keys: Arc::new(keys),
        };
        let (_dir, state) = test_base();
        let response = router(Arc::new(state), policy)
            .oneshot(
                Request::builder()
                    .uri("/search?q=hello&mode=grep&index=help-videos")
                    .header("authorization", "Bearer tenant-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body["error"],
            "forbidden: tenant example-client not permitted for index=\"help-videos\""
        );
    }

    fn chunk(id: &str, content: &str) -> Chunk {
        chunk_in(id, content, "help-articles")
    }

    fn chunk_in(id: &str, content: &str, index_id: &str) -> Chunk {
        Chunk {
            id: id.into(),
            doc_id: id
                .rsplit_once(':')
                .map(|(doc_id, _)| doc_id)
                .unwrap_or(id)
                .into(),
            content: content.into(),
            title: id.into(),
            index_id: index_id.into(),
            record_id: id
                .rsplit_once(':')
                .map(|(doc_id, _)| doc_id)
                .unwrap_or(id)
                .rsplit_once(':')
                .map(|(_, record_id)| record_id)
                .unwrap_or(id)
                .into(),
            metadata: BTreeMap::new(),
            asset: None,
        }
    }

    fn write_index(dir: &std::path::Path, chunks: &[Chunk]) {
        let bm25 = Bm25::build(chunks.iter().map(|chunk| chunk.content.as_str()));
        let embeddings = chunks.iter().map(|_| vec![1.0, 0.0]).collect::<Vec<_>>();
        store::save_generation(
            dir,
            chunks,
            &bm25,
            &embeddings,
            &EmbedderManifest::new("dummy", "dummy", 2),
            store::IndexKind::Flat,
        )
        .unwrap();
    }

    fn http_state_with_chunks(chunks: Vec<Chunk>) -> (tempfile::TempDir, Arc<AppState>) {
        http_state_with_chunks_and_work_permits(chunks, DEFAULT_MAX_INFLIGHT)
    }

    fn http_state_with_chunks_and_work_permits(
        chunks: Vec<Chunk>,
        permits: usize,
    ) -> (tempfile::TempDir, Arc<AppState>) {
        let dir = tempfile::tempdir().unwrap();
        write_index(&dir.path().join("index"), &chunks);
        let engine = Engine::open(test_config(dir.path()), Some(Box::new(DummyEmbedder))).unwrap();
        let state = AppState {
            search_work: Arc::new(tokio::sync::Semaphore::new(permits)),
            search_work_capacity: permits,
            ..test_state(engine)
        };
        (dir, Arc::new(state))
    }

    async fn http_get(app: Router, uri: &str) -> (StatusCode, serde_json::Value) {
        let response = app
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
        (status, json)
    }

    async fn http_post_json(
        app: Router,
        uri: &str,
        body: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
        (status, json)
    }

    #[tokio::test]
    async fn semantic_search_paginates_via_cursor() {
        let chunks: Vec<Chunk> = (0..5)
            .map(|i| chunk(&format!("freshdesk:default:doc:{i:02}"), "content"))
            .collect();
        let (_dir, state) = http_state_with_chunks(chunks);
        let app = router(state.clone(), auth::Policy::Open);

        let (status, page1) = http_get(
            app.clone(),
            "/search?q=x&mode=semantic&n=2&scores=false&total_matches=true",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page1["mode"], "semantic");
        assert_eq!(page1["results"].as_array().unwrap().len(), 2);
        assert_eq!(page1["total_matches"], 5);
        assert_eq!(page1["has_more"], true);
        let cursor = page1["next_cursor"].as_str().expect("next_cursor present");

        let uri = format!("/search?q=x&mode=semantic&n=2&scores=false&cursor={cursor}");
        let (status, page2) = http_get(app, &uri).await;
        assert_eq!(status, StatusCode::OK);
        let p1_ids: Vec<&str> = page1["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect();
        let p2_ids: Vec<&str> = page2["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect();
        assert_eq!(p2_ids.len(), 2);
        for id in &p2_ids {
            assert!(!p1_ids.contains(id), "page2 reused page1 id {id}");
        }
    }

    #[tokio::test]
    async fn search_rejects_a_relative_date_outside_the_date_range() {
        let (_dir, state) = http_state_with_chunks(vec![chunk("freshdesk:default:a:0", "content")]);
        let app = router(state, auth::Policy::Open);

        for after in ["99999999d", "9223372036854775807y"] {
            let uri = format!("/search?q=content&mode=grep&after={after}");
            let (status, body) = http_get(app.clone(), &uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{after}: {body}");
            assert!(
                body["error"].as_str().unwrap().contains("invalid date"),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn search_rejects_cursor_with_offset() {
        let (_dir, state) = http_state_with_chunks(vec![chunk("freshdesk:default:a:0", "content")]);
        let app = router(state, auth::Policy::Open);

        let cursor = crate::query::cursor::Cursor {
            generation_id: "irrelevant".into(),
            digest: String::new(),
            scope: String::new(),
            last_score: 1.0,
            last_order_key: 0,
            lexical: false,
        }
        .encode();
        let uri = format!("/search?q=x&mode=semantic&n=1&offset=1&cursor={cursor}");
        let (status, body) = http_get(app, &uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("cursor and offset are mutually exclusive"));
    }

    #[tokio::test]
    async fn positional_cursor_rejected_when_query_changes() {
        let chunks: Vec<Chunk> = (0..5)
            .map(|i| chunk(&format!("help-articles:{i}:0"), "upload files now"))
            .collect();
        let (_dir, state) = http_state_with_chunks(chunks);
        let app = router(state, auth::Policy::Open);

        // Page 1 for q=upload mints a positional cursor (grep, not snapshot).
        let (status, page1) = http_get(app.clone(), "/search?q=upload&mode=grep&n=2").await;
        assert_eq!(status, StatusCode::OK);
        let cursor = page1["next_cursor"]
            .as_str()
            .expect("page 1 mints a cursor");

        let uri = format!("/search?q=invoice&mode=grep&n=2&cursor={cursor}");
        let (status, body) = http_get(app, &uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("does not match this request"));
    }

    #[tokio::test]
    async fn image_segments_reach_hits_and_published_records() {
        let asset = crate::models::Asset {
            id: "shot-1".into(),
            mime: "image/png".into(),
            hash: "ab".repeat(32),
        };
        let image = Chunk {
            asset: Some(asset.clone()),
            ..chunk("help-articles:r1:1", "")
        };
        let (_dir, state) = http_state_with_chunks(vec![
            chunk("help-articles:r1:0", "screenshot caption"),
            image,
        ]);
        let app = router(state, auth::Policy::Open);

        let (status, body) = http_get(app.clone(), "/search?q=receipt&mode=semantic&n=5").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let hits = body["results"].as_array().unwrap();
        assert_eq!(hits.len(), 2, "{body}");
        let shot = hits
            .iter()
            .find(|hit| hit["id"] == "help-articles:r1:1")
            .unwrap();
        assert_eq!(shot["modality"], "image");
        assert_eq!(shot["asset"]["id"], "shot-1");
        assert_eq!(shot["asset"]["mime"], "image/png");
        let text = hits
            .iter()
            .find(|hit| hit["id"] == "help-articles:r1:0")
            .unwrap();
        assert_eq!(text["modality"], "text");
        assert!(text.get("asset").is_none());

        let (status, body) = http_get(app, "/knowledge/published-records/help-articles").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let record = &body["records"][0];
        assert_eq!(record["searchable_text"], "screenshot caption");
        assert_eq!(record["assets"], serde_json::json!([asset]));
    }

    #[tokio::test]
    async fn admin_overview_reports_chunks_indexes_and_embedder() {
        let (_dir, state) = http_state_with_chunks(vec![
            chunk("help-articles:1:0", "alpha"),
            chunk("help-articles:2:0", "beta"),
        ]);
        let app = router(state, auth::Policy::Open);
        let (status, body) = http_get(app, "/admin/overview").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["chunks"], 2);
        assert_eq!(body["status"], "healthy");
        assert_eq!(body["embedder"]["provider"], "dummy");
        assert_eq!(body["embedder"]["dim"], 2);
        // `indexes` counts `config.toml` `[[index]]` entries; the default test
        // config declares none (the registry is built separately in the harness).
        assert!(body["indexes"].is_u64());
        assert!(body["version"].as_str().is_some());
    }

    #[tokio::test]
    async fn admin_generations_lists_the_active_generation() {
        let (_dir, state) = http_state_with_chunks(vec![chunk("help-articles:1:0", "alpha")]);
        let app = router(state, auth::Policy::Open);
        let (status, body) = http_get(app, "/admin/generations").await;
        assert_eq!(status, StatusCode::OK);
        let gens = body["generations"].as_array().expect("generations array");
        assert_eq!(gens.len(), 1);
        assert_eq!(gens[0]["active"], true);
        assert_eq!(gens[0]["embeddings"]["dim"], 2);
        assert_eq!(gens[0]["chunks"]["count"], 1);
    }

    #[tokio::test]
    async fn search_records_into_the_recent_query_ring() {
        let (_dir, state) =
            http_state_with_chunks(vec![chunk("help-articles:1:0", "upload files")]);
        let app = router(state, auth::Policy::Open);
        let (status, _) = http_get(app.clone(), "/search?q=upload&mode=grep&n=3").await;
        assert_eq!(status, StatusCode::OK);
        let (status, body) = http_get(app, "/admin/queries/recent?limit=10").await;
        assert_eq!(status, StatusCode::OK);
        let events = body.as_array().expect("recent events array");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["query"], "upload");
        assert_eq!(events[0]["mode"], "grep");
    }

    #[test]
    fn recent_query_ring_keeps_newest_first_and_caps() {
        let (_dir, state) = http_state_with_chunks(vec![chunk("help-articles:1:0", "x")]);
        for i in 0..(RECENT_QUERY_CAP + 25) {
            state.record_query(admin::QueryEvent::now(&format!("q{i}"), "grep", None, 0, 1));
        }
        let recent = state.recent_queries(RECENT_QUERY_CAP + 100);
        assert_eq!(recent.len(), RECENT_QUERY_CAP);
        assert_eq!(recent[0].query, format!("q{}", RECENT_QUERY_CAP + 24));
    }

    #[tokio::test]
    async fn search_returns_410_when_cursor_generation_is_stale() {
        let (_dir, state) = http_state_with_chunks(vec![chunk("freshdesk:default:a:0", "content")]);
        let app = router(state, auth::Policy::Open);

        let cursor = crate::query::cursor::Cursor {
            generation_id: "never-existed".into(),
            digest: String::new(),
            scope: String::new(),
            last_score: 0.0,
            last_order_key: 0,
            lexical: false,
        }
        .encode();
        let uri = format!("/search?q=x&mode=semantic&n=1&cursor={cursor}");
        let (status, body) = http_get(app, &uri).await;
        assert_eq!(status, StatusCode::GONE);
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("cursor generation never-existed stale"));
    }

    #[tokio::test]
    async fn search_returns_410_when_cursor_generation_was_cleared() {
        let chunks: Vec<Chunk> = (0..3)
            .map(|i| chunk(&format!("freshdesk:default:doc:{i}"), "alpha content"))
            .collect();
        let (dir, state) = http_state_with_chunks(chunks);
        let app = router(Arc::clone(&state), auth::Policy::Open);

        let (status, page1) = http_get(app.clone(), "/search?q=alpha&mode=grep&n=2").await;
        assert_eq!(status, StatusCode::OK);
        let cursor = page1["next_cursor"]
            .as_str()
            .expect("page 1 mints a cursor");

        store::clear_index(&dir.path().join("index")).unwrap();
        state.engine.reload().unwrap();

        let uri = format!("/search?q=alpha&mode=grep&n=2&cursor={cursor}");
        let (status, body) = http_get(app, &uri).await;
        assert_eq!(status, StatusCode::GONE);
        assert!(body["error"].as_str().unwrap().contains("current none"));
    }

    fn batch_state() -> (tempfile::TempDir, Arc<AppState>) {
        http_state_with_chunks(vec![
            chunk_in("help-articles:1:0", "profile article body", "help-articles"),
            chunk_in("help-articles:2:0", "profile article more", "help-articles"),
            chunk_in("help-videos:v1:0", "profile video body", "help-videos"),
        ])
    }

    #[tokio::test]
    async fn batch_single_leg_matches_search_results() {
        let (_dir, state) = http_state_with_chunks(vec![
            chunk_in("help-articles:1:0", "alpha one", "help-articles"),
            chunk_in("help-articles:2:0", "alpha two", "help-articles"),
            chunk_in("help-videos:v1:0", "alpha video", "help-videos"),
        ]);
        let app = router(state, auth::Policy::Open);

        let (search_status, search_body) = http_get(
            app.clone(),
            "/search?q=alpha&mode=grep&n=2&index=help-articles&scores=false",
        )
        .await;
        assert_eq!(search_status, StatusCode::OK);

        let (batch_status, batch_body) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "alpha",
                "defaults": { "mode": "grep", "n": 2, "scores": false },
                "legs": [{ "id": "articles", "index": "help-articles" }]
            }),
        )
        .await;
        assert_eq!(batch_status, StatusCode::OK);
        assert_eq!(
            batch_body["sections"]["articles"]["results"],
            search_body["results"]
        );
        assert_eq!(
            batch_body["sections"]["articles"]["has_more"],
            search_body["has_more"]
        );
    }

    #[tokio::test]
    async fn batch_search_runs_multiple_indexes() {
        let (_dir, state) = batch_state();
        let app = router(state, auth::Policy::Open);

        let (status, body) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "profile",
                "defaults": {
                    "mode": "semantic",
                    "n": 1,
                    "context": 0,
                    "full": true,
                    "scores": false,
                    "metadata": true
                },
                "legs": [
                    { "id": "articles", "index": "help-articles" },
                    { "id": "videos", "index": "help-videos" }
                ]
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["sections"]["articles"]["results"][0]["index_id"],
            "help-articles"
        );
        assert_eq!(
            body["sections"]["videos"]["results"][0]["index_id"],
            "help-videos"
        );
        assert!(body.get("degraded").is_none());
    }

    #[tokio::test]
    async fn batch_admission_is_weighted_by_leg_count() {
        let (_dir, state) = http_state_with_chunks_and_work_permits(
            vec![
                chunk_in("help-articles:1:0", "alpha article", "help-articles"),
                chunk_in("help-videos:v1:0", "alpha video", "help-videos"),
            ],
            1,
        );
        let app = router(state, auth::Policy::Open);

        let (single_status, _single_body) = http_post_json(
            app.clone(),
            "/search/batch",
            json!({
                "q": "alpha",
                "defaults": { "mode": "grep", "n": 1, "total_matches": false },
                "legs": [{ "id": "articles", "index": "help-articles" }]
            }),
        )
        .await;
        assert_eq!(single_status, StatusCode::OK);

        let (batch_status, body) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "alpha",
                "defaults": { "mode": "grep", "n": 1, "total_matches": false },
                "legs": [
                    { "id": "articles", "index": "help-articles" },
                    { "id": "videos", "index": "help-videos" }
                ]
            }),
        )
        .await;
        assert_eq!(batch_status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"], "server overloaded; retry shortly");
    }

    #[tokio::test]
    async fn search_admission_charges_filtered_requests_more_than_plain_search() {
        let (_dir, state) = http_state_with_chunks_and_work_permits(
            vec![chunk_in(
                "help-articles:1:0",
                "alpha article",
                "help-articles",
            )],
            3,
        );
        let app = router(state, auth::Policy::Open);

        let (plain_status, _plain_body) =
            http_get(app.clone(), "/search?q=alpha&mode=grep&n=1").await;
        assert_eq!(plain_status, StatusCode::OK);

        let (filtered_status, body) =
            http_get(app, "/search?q=alpha&mode=grep&n=1&filter=portal_id%3D800").await;
        assert_eq!(filtered_status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"], "server overloaded; retry shortly");
    }

    #[tokio::test]
    async fn batch_admission_charges_filtered_legs_and_fanout() {
        let (_dir, state) = http_state_with_chunks_and_work_permits(
            vec![
                chunk_in("help-articles:1:0", "alpha article", "help-articles"),
                chunk_in("help-videos:v1:0", "alpha video", "help-videos"),
            ],
            5,
        );
        let app = router(state, auth::Policy::Open);

        let (single_status, _single_body) = http_post_json(
            app.clone(),
            "/search/batch",
            json!({
                "q": "alpha",
                "defaults": { "mode": "grep", "n": 1 },
                "legs": [{ "id": "articles", "filter": "portal_id=800" }]
            }),
        )
        .await;
        assert_eq!(single_status, StatusCode::OK);

        let (batch_status, body) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "alpha",
                "defaults": { "mode": "grep", "n": 1 },
                "legs": [
                    { "id": "articles", "filter": "portal_id=800" },
                    { "id": "videos" }
                ]
            }),
        )
        .await;
        assert_eq!(batch_status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"], "server overloaded; retry shortly");
    }

    #[tokio::test]
    async fn batch_search_paginates_each_leg_independently() {
        let chunks: Vec<Chunk> = (0..4)
            .flat_map(|i| {
                [
                    chunk_in(
                        &format!("help-articles:{i}:0"),
                        "alpha article",
                        "help-articles",
                    ),
                    chunk_in(&format!("help-videos:{i}:0"), "alpha video", "help-videos"),
                ]
            })
            .collect();
        let (_dir, state) = http_state_with_chunks(chunks);
        let app = router(state, auth::Policy::Open);

        let body = json!({
            "q": "alpha",
            "defaults": { "mode": "grep", "n": 2, "scores": false },
            "legs": [
                { "id": "articles", "index": "help-articles" },
                { "id": "videos", "index": "help-videos" }
            ]
        });
        let (status, page1) = http_post_json(app.clone(), "/search/batch", body).await;
        assert_eq!(status, StatusCode::OK);
        let article_cursor = page1["sections"]["articles"]["next_cursor"]
            .as_str()
            .expect("article cursor")
            .to_string();
        let video_cursor = page1["sections"]["videos"]["next_cursor"]
            .as_str()
            .expect("video cursor")
            .to_string();

        let page1_articles: Vec<String> = page1["sections"]["articles"]["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|hit| hit["id"].as_str().unwrap().to_string())
            .collect();
        let page1_videos: Vec<String> = page1["sections"]["videos"]["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|hit| hit["id"].as_str().unwrap().to_string())
            .collect();

        let (status, page2) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "alpha",
                "defaults": { "mode": "grep", "n": 2, "scores": false },
                "legs": [
                    { "id": "articles", "index": "help-articles", "cursor": article_cursor },
                    { "id": "videos", "index": "help-videos", "cursor": video_cursor }
                ]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        for hit in page2["sections"]["articles"]["results"].as_array().unwrap() {
            assert!(!page1_articles.contains(&hit["id"].as_str().unwrap().to_string()));
        }
        for hit in page2["sections"]["videos"]["results"].as_array().unwrap() {
            assert!(!page1_videos.contains(&hit["id"].as_str().unwrap().to_string()));
        }
    }

    #[tokio::test]
    async fn batch_cursor_errors_name_the_failing_leg() {
        let (_dir, state) = batch_state();
        let app = router(state, auth::Policy::Open);

        let (status, page1) = http_get(
            app.clone(),
            "/search?q=profile&mode=grep&n=1&index=help-articles",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let cursor = page1["next_cursor"].as_str().expect("cursor").to_string();

        let (status, body) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "profile",
                "defaults": { "mode": "grep", "n": 1 },
                "legs": [
                    { "id": "videos", "index": "help-videos", "cursor": cursor }
                ]
            }),
        )
        .await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err = body["error"].as_str().unwrap();
        assert!(err.contains("leg_id=videos"), "error: {err}");
        assert!(err.contains("cursor does not match"), "error: {err}");
    }

    #[tokio::test]
    async fn batch_semantic_legs_share_one_query_embedding() {
        let chunks = vec![
            chunk_in("help-articles:1:0", "profile article body", "help-articles"),
            chunk_in("help-videos:v1:0", "profile video body", "help-videos"),
        ];
        let dir = tempfile::tempdir().unwrap();
        write_index(&dir.path().join("index"), &chunks);
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = Engine::open(
            test_config(dir.path()),
            Some(Box::new(CountingEmbedder {
                calls: Arc::clone(&calls),
            })),
        )
        .unwrap();
        let state = Arc::new(test_state(engine));
        let app = router(state, auth::Policy::Open);

        let (status, body) = http_post_json(
            app,
            "/search/batch",
            json!({
                "q": "profile",
                "defaults": { "mode": "semantic", "n": 1, "scores": false },
                "legs": [
                    { "id": "articles", "index": "help-articles" },
                    { "id": "videos", "index": "help-videos" }
                ]
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert!(body["sections"]["articles"]["results"].is_array());
        assert!(body["sections"]["videos"]["results"].is_array());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn batch_of_keyword_fallback_continuations_does_not_embed() {
        let (dir, _) = batch_state();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = Engine::open(
            test_config(dir.path()),
            Some(Box::new(DownEmbedder {
                calls: Arc::clone(&calls),
            })),
        )
        .unwrap();
        let app = router(Arc::new(test_state(engine)), auth::Policy::Open);
        let body = |articles: Option<&str>, videos: Option<&str>| {
            json!({
                "q": "profile",
                "defaults": { "mode": "semantic", "n": 1, "scores": false },
                "legs": [
                    { "id": "articles", "index": "help-articles", "cursor": articles },
                    { "id": "all", "cursor": videos }
                ]
            })
        };

        let (status, page1) = http_post_json(app.clone(), "/search/batch", body(None, None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page1["degraded"]["articles"], "embed_unavailable");
        let first = calls.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(first, 1);
        let articles = page1["sections"]["articles"]["next_cursor"]
            .as_str()
            .unwrap();
        let all = page1["sections"]["all"]["next_cursor"].as_str().unwrap();

        let (status, page2) =
            http_post_json(app, "/search/batch", body(Some(articles), Some(all))).await;

        assert_eq!(status, StatusCode::OK, "{page2}");
        assert_eq!(
            page2["sections"]["articles"]["results"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), first);
    }
}
