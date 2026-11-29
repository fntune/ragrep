//! Read-only operator/introspection API backing the dashboard ("retrieval
//! console"). Mounted under the bearer-protected router alongside `/search`:
//! these endpoints expose config, generation storage, per-index counts, a
//! metrics summary, and a recent-query feed, plus one cheap mutation
//! (`activate` a retained generation). They reuse the same computation as the
//! `stats`/`inspect` CLI and the index store, so there is one source of truth.
//!
//! The dashboard is served same-origin by this binary, so it reads its own
//! bind address from `window.location` and needs no `bind` field here.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Result};
use axum::{
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::auth::Policy;
use super::AppState;
use crate::index::manifest::{self, Manifest};

/// One search recorded for the dashboard live query stream. Built once per
/// `search::execute`, so `/search` and each `/search/batch` leg are both
/// captured. `query` is raw user text held only in memory and readable only via
/// the bearer-protected `/admin/queries/recent`.
#[derive(Debug, Clone, Serialize)]
pub struct QueryEvent {
    /// Unix epoch millis when the search completed.
    pub ts_ms: u64,
    pub query: String,
    pub mode: String,
    pub index: Option<String>,
    pub hits: usize,
    pub latency_ms: u64,
}

impl QueryEvent {
    pub fn now(query: &str, mode: &str, index: Option<&str>, hits: usize, latency_ms: u64) -> Self {
        Self {
            ts_ms: now_ms(),
            query: query.to_string(),
            mode: mode.to_string(),
            index: index.map(str::to_string),
            hits,
            latency_ms,
        }
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

type AdminResult = Result<Json<Value>, (StatusCode, Json<Value>)>;

/// Run a (possibly disk-touching) read on the blocking pool and JSON-wrap the
/// result, so admin reads never block the async runtime.
async fn blocking<F>(state: Arc<AppState>, f: F) -> AdminResult
where
    F: FnOnce(&AppState) -> Result<Value> + Send + 'static,
{
    match tokio::task::spawn_blocking(move || f(&state)).await {
        Ok(Ok(value)) => Ok(Json(value)),
        Ok(Err(e)) => Err(map_err(e)),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("join: {e}") })),
        )),
    }
}

fn map_err(e: anyhow::Error) -> (StatusCode, Json<Value>) {
    let msg = e.to_string();
    let code = if msg.contains("unknown generation") {
        StatusCode::NOT_FOUND
    } else if msg.starts_with("invalid") {
        StatusCode::BAD_REQUEST
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    (code, Json(json!({ "error": msg })))
}

pub async fn overview(State(state): State<Arc<AppState>>) -> AdminResult {
    blocking(state, overview_json).await
}

pub async fn indexes(State(state): State<Arc<AppState>>) -> AdminResult {
    blocking(state, indexes_json).await
}

pub async fn generations(State(state): State<Arc<AppState>>) -> AdminResult {
    blocking(state, generations_json).await
}

pub async fn config(State(state): State<Arc<AppState>>) -> AdminResult {
    blocking(state, config_json).await
}

pub async fn metrics(State(state): State<Arc<AppState>>) -> AdminResult {
    blocking(state, metrics_json).await
}

pub async fn activate_generation(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> AdminResult {
    blocking(state, move |s| activate_json(s, &id)).await
}

#[derive(Debug, Deserialize)]
pub struct RecentParams {
    pub limit: Option<usize>,
}

/// In-memory; no blocking pool needed.
pub async fn recent_queries(
    State(state): State<Arc<AppState>>,
    Query(params): Query<RecentParams>,
) -> Json<Value> {
    let limit = params.limit.unwrap_or(50).clamp(1, 200);
    let events = state.recent_queries(limit);
    Json(serde_json::to_value(events).unwrap_or_else(|_| json!([])))
}

fn overview_json(state: &AppState) -> Result<Value> {
    let summary = state.engine.summary()?;
    Ok(json!({
        "status": if summary.chunks > 0 { "healthy" } else { "empty" },
        "generation_id": summary.generation,
        "embedder": embedder_json(state),
        "chunks": summary.chunks,
        "records": total_records(state),
        "indexes": state.engine.config().indexes.len(),
        "uptime_sec": state.uptime_secs(),
        "version": env!("CARGO_PKG_VERSION"),
        "auth_mode": auth_mode(),
    }))
}

fn indexes_json(state: &AppState) -> Result<Value> {
    let runtime = state.engine.runtime()?;
    let mut chunk_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for chunk in runtime.chunks.iter() {
        *chunk_counts.entry(chunk.index_id).or_insert(0) += 1;
    }
    let last_publish_ms = runtime.manifest.as_ref().map(|m| m.created_ms);
    let raw_dir = state.engine.config().raw_dir();
    let out: Vec<Value> = state
        .engine
        .config()
        .indexes
        .iter()
        .map(|ix| {
            json!({
                "id": ix.id,
                "connector": ix.connector,
                "chunks": chunk_counts.get(ix.id.as_str()).copied().unwrap_or(0),
                "records": count_records(&raw_dir, &ix.id),
                "last_publish_ms": last_publish_ms,
            })
        })
        .collect();
    Ok(json!(out))
}

fn generations_json(state: &AppState) -> Result<Value> {
    let index_dir = state.engine.config().index_dir();
    let current = manifest::read_current(&index_dir).unwrap_or(None);
    let mut ids = manifest::list_generation_ids(&index_dir)?;
    ids.reverse(); // newest first (ids sort ascending by mint time)
    let generations: Vec<Value> = ids
        .iter()
        .filter_map(|id| {
            let manifest = Manifest::read(&manifest::generation_dir(&index_dir, id)).ok()?;
            Some(json!({
                "id": manifest.generation_id,
                "created_ms": manifest.created_ms,
                "active": current.as_deref() == Some(id.as_str()),
                "index_kind": manifest.index_kind,
                "chunks": {
                    "bytes": manifest.chunks.bytes,
                    "sha256": manifest.chunks.sha256,
                    "count": manifest.chunks.count,
                },
                "embeddings": manifest.embeddings.as_ref().map(|embeddings| json!({
                    "bytes": embeddings.bytes,
                    "sha256": embeddings.sha256,
                    "rows": embeddings.rows,
                    "dim": embeddings.dim,
                })),
                "bm25": {
                    "bytes": manifest.bm25.bytes,
                    "sha256": manifest.bm25.sha256,
                    "n_docs": manifest.bm25.n_docs,
                },
            }))
        })
        .collect();
    Ok(json!({
        "generations": generations,
        "caches": caches_json(&index_dir),
    }))
}

fn config_json(state: &AppState) -> Result<Value> {
    let cfg_value = serde_json::to_value(state.engine.config())?;
    let index_dir = state.engine.config().data.index_dir.clone();
    let env_index_dir = crate::config::index_dir_env_override();
    let index_source = json!([
        {
            "order": 1,
            "src": "RAGREP_INDEX_DIR",
            "value": env_index_dir.clone().unwrap_or_else(|| "(unset)".into()),
            "active": env_index_dir.is_some(),
            "note": "env override; must hold CURRENT + g/<gen>/manifest.json",
        },
        {
            "order": 2,
            "src": "config.data.index_dir",
            "value": index_dir,
            "active": env_index_dir.is_none(),
            "note": "effective config value after env overrides",
        },
    ]);
    Ok(json!({
        "config": cfg_value,
        "index_source": index_source,
        "providers": {
            "voyage": std::env::var_os("VOYAGE_API_KEY").is_some(),
            "openai": std::env::var_os("OPENAI_API_KEY").is_some(),
            "gemini": std::env::var_os("GEMINI_API_KEY").is_some(),
        },
        "auth_mode": auth_mode(),
        "routes": {
            "protected": [
                "/search",
                "/search/batch",
                "/knowledge/records/:index_id",
                "/knowledge/records/:index_id/:id",
                "/knowledge/reload",
                "/admin/*",
            ],
            "public": ["/live", "/ready", "/ready/loaded", "/health", "/metrics"],
        },
    }))
}

fn activate_json(state: &AppState, id: &str) -> Result<Value> {
    // Validate the untrusted path segment before it is used to build any
    // filesystem path; the store then verifies-then-commits under the lock.
    if !manifest::is_valid_generation_id(id) {
        bail!("invalid generation id: {id}");
    }
    let summary = serde_json::to_value(state.engine.activate(id)?)?;
    Ok(json!({ "status": "ok", "activated": id, "runtime": summary }))
}

fn metrics_json(state: &AppState) -> Result<Value> {
    super::metrics::sample_gauges(state);
    let text = state
        .metrics
        .as_ref()
        .map(|m| m.handle.render())
        .unwrap_or_default();
    let samples = parse_prometheus(&text);
    Ok(metrics_value(&samples))
}

fn metrics_value(samples: &[Sample]) -> Value {
    let search = counter_by_label(samples, "ragrep_search_total", "mode");
    let hybrid = *search.get("hybrid").unwrap_or(&0);
    let semantic = *search.get("semantic").unwrap_or(&0);
    let grep = *search.get("grep").unwrap_or(&0);

    let embed = counter_by_label(samples, "ragrep_embed_query_total", "outcome");
    let errors: Vec<Value> = counter_by_label(samples, "ragrep_search_errors_total", "kind")
        .into_iter()
        .map(|(kind, count)| json!({ "kind": kind, "count": count }))
        .collect();
    let degraded: Vec<Value> = counter_by_label(samples, "ragrep_search_degraded_total", "reason")
        .into_iter()
        .map(|(reason, count)| json!({ "reason": reason, "count": count }))
        .collect();
    let request_rejected = counter_by_label(samples, "ragrep_request_rejected_total", "reason");
    let rejected_timeout = request_rejected.get("timeout").copied().unwrap_or(0);
    let rejected_overload = request_rejected.get("overload").copied().unwrap_or(0);
    let rejected_by_source = request_rejected_by_source(samples);
    let search_work_rejected =
        counter_by_label(samples, "ragrep_search_work_rejected_total", "route");
    let search_work_rejected_permits = search_work_rejected_permits(samples);
    let publish_enqueued = counter_by_label(samples, "ragrep_publish_enqueued_total", "index");
    let publish_pending = gauge_by_label(samples, "ragrep_publish_pending", "index");
    let publish_attempts = counter_by_label(samples, "ragrep_publish_attempt_total", "outcome");
    let publish_success = publish_attempts.get("success").copied().unwrap_or(0);
    let publish_failure = publish_attempts.get("failure").copied().unwrap_or(0);
    let pending: Vec<Value> = publish_pending
        .iter()
        .filter(|(_, pending)| **pending > 0)
        .map(|(index, _)| json!({ "index": index }))
        .collect();
    let enqueued: Vec<Value> = publish_enqueued
        .iter()
        .map(|(index, count)| json!({ "index": index, "count": count }))
        .collect();

    json!({
        "search_total": {
            "hybrid": hybrid,
            "semantic": semantic,
            "grep": grep,
            "total": hybrid + semantic + grep,
        },
        "latency_buckets": latency_buckets(samples, "ragrep_search_duration_seconds"),
        "latency_by_mode": {
            "grep": quantiles(samples, "ragrep_search_duration_seconds", "grep"),
            "semantic": quantiles(samples, "ragrep_search_duration_seconds", "semantic"),
            "hybrid": quantiles(samples, "ragrep_search_duration_seconds", "hybrid"),
        },
        "errors": errors,
        "degraded": degraded,
        "embed_query": {
            "hit": embed.get("hit").copied().unwrap_or(0),
            "miss": embed.get("miss").copied().unwrap_or(0),
            "coalesced": embed.get("coalesced").copied().unwrap_or(0),
            "breaker_open": embed.get("breaker_open").copied().unwrap_or(0),
            "error": embed.get("error").copied().unwrap_or(0),
        },
        "embed_latency": embed_latency(samples),
        "index_chunks": gauge(samples, "ragrep_index_chunks"),
        "publisher": {
            "pending_total": pending.len(),
            "pending": pending,
            "enqueued_total": publish_enqueued.values().sum::<u64>(),
            "enqueued": enqueued,
            "attempts": {
                "success": publish_success,
                "failure": publish_failure,
                "total": publish_success + publish_failure,
            },
            "latency": publish_latency(samples),
        },
        "resilience": {
            "request_rejected": {
                "timeout": rejected_timeout,
                "overload": rejected_overload,
                "total": rejected_timeout + rejected_overload,
                "by_source": rejected_by_source,
            },
            "embed_breaker_state": gauge(samples, "ragrep_embed_breaker_state"),
            "rerank_breaker_state": gauge(samples, "ragrep_rerank_breaker_state"),
            "embed_inflight": gauge(samples, "ragrep_embed_inflight"),
            "embed_timeouts": counter(samples, "ragrep_embed_query_timeout_total"),
            "query_cache_size": gauge(samples, "ragrep_query_cache_size"),
            "runtime_reloads": counter(samples, "ragrep_runtime_reload_total"),
            "search_work": {
                "capacity": gauge(samples, "ragrep_search_work_capacity"),
                "available": gauge(samples, "ragrep_search_work_available"),
                "rejected": search_work_rejected
                    .iter()
                    .map(|(route, count)| json!({ "route": route, "count": count }))
                    .collect::<Vec<_>>(),
                "rejected_permits": search_work_rejected_permits,
            },
        },
    })
}

fn embedder_json(state: &AppState) -> Value {
    match state.engine.embedder() {
        Some(embedder) => json!({
            "provider": embedder.provider(),
            "model": embedder.model(),
            "dim": embedder.dim(),
        }),
        None => Value::Null,
    }
}

fn auth_mode() -> String {
    match Policy::from_env() {
        Ok(Policy::Open) => "open",
        Ok(Policy::Bearer { .. }) => "bearer",
        Ok(Policy::TenantKeyed { .. }) => "tenant-keyed",
        Err(_) => "open",
    }
    .to_string()
}

fn total_records(state: &AppState) -> usize {
    let raw_dir = state.engine.config().raw_dir();
    state
        .engine
        .config()
        .indexes
        .iter()
        .map(|ix| count_records(&raw_dir, &ix.id))
        .sum()
}

/// Count non-empty JSONL lines in `data/raw/{index_id}/records.jsonl`.
fn count_records(raw_dir: &Path, index_id: &str) -> usize {
    let path = raw_dir.join(index_id).join("records.jsonl");
    match fs::read_to_string(&path) {
        Ok(body) => body.lines().filter(|l| !l.trim().is_empty()).count(),
        Err(_) => 0,
    }
}

fn caches_json(index_dir: &Path) -> Vec<Value> {
    let mut out = Vec::new();
    for kind in ["embed_cache", "query_cache"] {
        let dir = index_dir.join(kind);
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<_> = read_dir
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .collect();
        files.sort_by_key(|e| e.file_name());
        for entry in files {
            let path = entry.path();
            let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            out.push(json!({
                "kind": kind,
                "file": entry.file_name().to_string_lossy(),
                "entries": cache_entries(&path),
                "bytes": bytes,
            }));
        }
    }
    out
}

/// Read the entry count from a RAG1 cache file header (`n_entries` at offset
/// 12). `None` if the file is too short or the magic doesn't match.
fn cache_entries(path: &Path) -> Option<u64> {
    const MAGIC: u32 = 0x5241_4331;
    let mut header = [0u8; 20];
    File::open(path).ok()?.read_exact(&mut header).ok()?;
    if u32::from_le_bytes(header[0..4].try_into().ok()?) != MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(header[12..20].try_into().ok()?))
}

struct Sample {
    name: String,
    labels: Vec<(String, String)>,
    value: f64,
}

impl Sample {
    fn label(&self, key: &str) -> Option<&str> {
        self.labels
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Parse the subset of Prometheus text-exposition we emit: `name{labels} value`
/// or `name value`, ignoring `#` comment lines. Our label values are simple
/// (no embedded commas or escapes), so a split parse is sufficient.
fn parse_prometheus(text: &str) -> Vec<Sample> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                return None;
            }
            let (head, value) = line.rsplit_once(' ')?;
            let value: f64 = value.parse().ok()?;
            let (name, labels) = match head.split_once('{') {
                Some((name, rest)) => {
                    let rest = rest.strip_suffix('}').unwrap_or(rest);
                    (name.to_string(), parse_labels(rest))
                }
                None => (head.to_string(), Vec::new()),
            };
            Some(Sample {
                name,
                labels,
                value,
            })
        })
        .collect()
}

fn parse_labels(raw: &str) -> Vec<(String, String)> {
    raw.split(',')
        .filter_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            Some((k.trim().to_string(), v.trim().trim_matches('"').to_string()))
        })
        .collect()
}

fn counter_by_label(samples: &[Sample], name: &str, label: &str) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for sample in samples {
        if sample.name == name {
            if let Some(value) = sample.label(label) {
                *out.entry(value.to_string()).or_insert(0) += sample.value.max(0.0) as u64;
            }
        }
    }
    out
}

fn request_rejected_by_source(samples: &[Sample]) -> Vec<Value> {
    let mut counts: BTreeMap<(String, String), u64> = BTreeMap::new();
    for sample in samples {
        if sample.name != "ragrep_request_rejected_source_total" {
            continue;
        }
        let Some(source) = sample.label("source") else {
            continue;
        };
        let Some(reason) = sample.label("reason") else {
            continue;
        };
        *counts
            .entry((source.to_string(), reason.to_string()))
            .or_insert(0) += sample.value.max(0.0) as u64;
    }
    counts
        .into_iter()
        .map(|((source, reason), count)| {
            json!({
                "source": source,
                "reason": reason,
                "count": count,
            })
        })
        .collect()
}

fn search_work_rejected_permits(samples: &[Sample]) -> Vec<Value> {
    let mut counts: BTreeMap<(String, String), u64> = BTreeMap::new();
    for sample in samples {
        if sample.name != "ragrep_search_work_rejected_permits_total" {
            continue;
        }
        let Some(route) = sample.label("route") else {
            continue;
        };
        let Some(kind) = sample.label("kind") else {
            continue;
        };
        *counts
            .entry((route.to_string(), kind.to_string()))
            .or_insert(0) += sample.value.max(0.0) as u64;
    }
    counts
        .into_iter()
        .map(|((route, kind), total)| {
            json!({
                "route": route,
                "kind": kind,
                "total": total,
            })
        })
        .collect()
}

fn gauge_by_label(samples: &[Sample], name: &str, label: &str) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for sample in samples {
        if sample.name == name {
            if let Some(value) = sample.label(label) {
                out.insert(value.to_string(), sample.value.max(0.0) as u64);
            }
        }
    }
    out
}

fn counter(samples: &[Sample], name: &str) -> u64 {
    samples
        .iter()
        .filter(|s| s.name == name)
        .map(|s| s.value.max(0.0) as u64)
        .sum()
}

fn gauge(samples: &[Sample], name: &str) -> u64 {
    samples
        .iter()
        .find(|s| s.name == name)
        .map(|s| s.value.max(0.0) as u64)
        .unwrap_or(0)
}

fn parse_le(raw: &str) -> f64 {
    if raw == "+Inf" {
        f64::INFINITY
    } else {
        raw.parse().unwrap_or(f64::INFINITY)
    }
}

/// One histogram series' cumulative `(le, count)` buckets plus its total count,
/// filtered to `mode`.
fn mode_buckets(samples: &[Sample], metric: &str, mode: &str) -> (Vec<(f64, f64)>, f64) {
    let bucket = format!("{metric}_bucket");
    let count = format!("{metric}_count");
    let mut buckets = Vec::new();
    let mut total = 0.0;
    for sample in samples {
        if sample.label("mode") != Some(mode) {
            continue;
        }
        if sample.name == bucket {
            if let Some(le) = sample.label("le") {
                buckets.push((parse_le(le), sample.value));
            }
        } else if sample.name == count {
            total = sample.value;
        }
    }
    (buckets, total)
}

/// Single-series (no mode label) cumulative buckets + total, for embed latency.
fn single_buckets(samples: &[Sample], metric: &str) -> (Vec<(f64, f64)>, f64) {
    let bucket = format!("{metric}_bucket");
    let count = format!("{metric}_count");
    let mut buckets = Vec::new();
    let mut total = 0.0;
    for sample in samples {
        if sample.name == bucket {
            if let Some(le) = sample.label("le") {
                buckets.push((parse_le(le), sample.value));
            }
        } else if sample.name == count {
            total = sample.value;
        }
    }
    (buckets, total)
}

fn aggregate_buckets(samples: &[Sample], metric: &str) -> (Vec<(f64, f64)>, f64) {
    let bucket = format!("{metric}_bucket");
    let count = format!("{metric}_count");
    let mut cumulative: HashMap<String, f64> = HashMap::new();
    let mut total = 0.0;
    for sample in samples {
        if sample.name == bucket {
            if let Some(le) = sample.label("le") {
                *cumulative.entry(le.to_string()).or_insert(0.0) += sample.value;
            }
        } else if sample.name == count {
            total += sample.value;
        }
    }
    let buckets = cumulative
        .into_iter()
        .map(|(le, count)| (parse_le(&le), count))
        .collect();
    (buckets, total)
}

/// Prometheus-style bucket interpolation. `buckets` is cumulative `(le, count)`;
/// returns the estimated value in seconds at quantile `q`.
fn quantile(buckets: &[(f64, f64)], total: f64, q: f64) -> f64 {
    if total <= 0.0 {
        return 0.0;
    }
    let mut sorted = buckets.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let target = q * total;
    let mut prev_le = 0.0;
    let mut prev_count = 0.0;
    for (le, cum) in sorted {
        if cum >= target {
            if le.is_infinite() {
                return prev_le;
            }
            let span = cum - prev_count;
            if span <= 0.0 {
                return le;
            }
            return prev_le + (le - prev_le) * ((target - prev_count) / span);
        }
        if le.is_finite() {
            prev_le = le;
        }
        prev_count = cum;
    }
    prev_le
}

fn ms(seconds: f64) -> u64 {
    (seconds * 1000.0).round() as u64
}

fn quantiles(samples: &[Sample], metric: &str, mode: &str) -> Value {
    let (buckets, total) = mode_buckets(samples, metric, mode);
    json!({
        "p50": ms(quantile(&buckets, total, 0.50)),
        "p95": ms(quantile(&buckets, total, 0.95)),
        "p99": ms(quantile(&buckets, total, 0.99)),
    })
}

fn embed_latency(samples: &[Sample]) -> Value {
    let (buckets, total) = single_buckets(samples, "ragrep_embed_query_duration_seconds");
    json!({
        "p50": ms(quantile(&buckets, total, 0.50)),
        "p95": ms(quantile(&buckets, total, 0.95)),
    })
}

fn publish_latency(samples: &[Sample]) -> Value {
    let (buckets, total) = aggregate_buckets(samples, "ragrep_publish_duration_seconds");
    json!({
        "p50": ms(quantile(&buckets, total, 0.50)),
        "p95": ms(quantile(&buckets, total, 0.95)),
    })
}

/// Per-bucket (non-cumulative) counts summed across modes, finite buckets only,
/// for the latency-distribution panel.
fn latency_buckets(samples: &[Sample], metric: &str) -> Vec<Value> {
    let bucket = format!("{metric}_bucket");
    let mut cumulative: HashMap<String, f64> = HashMap::new();
    for sample in samples {
        if sample.name == bucket {
            if let Some(le) = sample.label("le") {
                *cumulative.entry(le.to_string()).or_insert(0.0) += sample.value;
            }
        }
    }
    let mut series: Vec<(f64, f64)> = cumulative
        .into_iter()
        .map(|(le, count)| (parse_le(&le), count))
        .collect();
    series.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut prev = 0.0;
    let mut out = Vec::new();
    for (le, cum) in series {
        if le.is_infinite() {
            continue;
        }
        out.push(json!({
            "le": le,
            "label": le_label(le),
            "count": (cum - prev).max(0.0) as u64,
        }));
        prev = cum;
    }
    out
}

/// Human bucket label: `1ms`, `25ms`, `1s`, `2.5s`, `10s`.
fn le_label(le: f64) -> String {
    if le < 1.0 {
        format!("{}ms", (le * 1000.0).round() as u64)
    } else if le.fract() == 0.0 {
        format!("{}s", le as u64)
    } else {
        format!("{le}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_counter_and_gauge_lines() {
        let text = "\
# HELP ragrep_search_total ...
# TYPE ragrep_search_total counter
ragrep_search_total{mode=\"hybrid\"} 42
ragrep_search_total{mode=\"grep\"} 7
ragrep_index_chunks 541
";
        let samples = parse_prometheus(text);
        let by_mode = counter_by_label(&samples, "ragrep_search_total", "mode");
        assert_eq!(by_mode.get("hybrid"), Some(&42));
        assert_eq!(by_mode.get("grep"), Some(&7));
        assert_eq!(gauge(&samples, "ragrep_index_chunks"), 541);
    }

    #[test]
    fn counter_by_label_sums_matching_labels_with_extra_dimensions() {
        let text = "\
ragrep_search_degraded_total{reason=\"embed_unavailable\",mode=\"semantic\"} 2
ragrep_search_degraded_total{reason=\"embed_unavailable\",mode=\"hybrid\"} 3
";
        let samples = parse_prometheus(text);
        let by_reason = counter_by_label(&samples, "ragrep_search_degraded_total", "reason");

        assert_eq!(by_reason.get("embed_unavailable"), Some(&5));
    }

    #[test]
    fn metrics_value_includes_publisher_and_resilience() {
        let text = "\
ragrep_embed_query_total{outcome=\"hit\"} 7
ragrep_embed_query_total{outcome=\"miss\"} 3
ragrep_embed_query_total{outcome=\"breaker_open\"} 2
ragrep_request_rejected_total{reason=\"timeout\"} 4
ragrep_request_rejected_total{reason=\"overload\"} 1
ragrep_request_rejected_source_total{source=\"router\",reason=\"timeout\"} 4
ragrep_request_rejected_source_total{source=\"handler\",reason=\"overload\"} 1
ragrep_search_work_capacity 256
ragrep_search_work_available 238
ragrep_search_work_rejected_total{route=\"batch\"} 2
ragrep_search_work_rejected_permits_total{route=\"batch\",kind=\"requested\"} 36
ragrep_search_work_rejected_permits_total{route=\"batch\",kind=\"available\"} 20
ragrep_search_work_rejected_permits_total{route=\"batch\",kind=\"capacity\"} 512
ragrep_embed_breaker_state 2
ragrep_rerank_breaker_state 1
ragrep_embed_inflight 5
ragrep_embed_query_timeout_total 6
ragrep_query_cache_size 9
ragrep_runtime_reload_total 8
ragrep_publish_enqueued_total{index=\"help-articles\"} 3
ragrep_publish_pending{index=\"help-articles\"} 1
ragrep_publish_pending{index=\"help-videos\"} 0
ragrep_publish_attempt_total{index=\"help-articles\",outcome=\"success\"} 2
ragrep_publish_attempt_total{index=\"help-articles\",outcome=\"failure\"} 1
ragrep_publish_duration_seconds_bucket{index=\"help-articles\",outcome=\"success\",le=\"0.100\"} 1
ragrep_publish_duration_seconds_bucket{index=\"help-articles\",outcome=\"success\",le=\"1.000\"} 2
ragrep_publish_duration_seconds_bucket{index=\"help-articles\",outcome=\"success\",le=\"+Inf\"} 2
ragrep_publish_duration_seconds_count{index=\"help-articles\",outcome=\"success\"} 2
";
        let value = metrics_value(&parse_prometheus(text));

        assert_eq!(value["embed_query"]["breaker_open"], json!(2));
        assert_eq!(value["publisher"]["pending_total"], json!(1));
        assert_eq!(value["publisher"]["pending"][0]["index"], "help-articles");
        assert_eq!(value["publisher"]["enqueued_total"], json!(3));
        assert_eq!(value["publisher"]["attempts"]["success"], json!(2));
        assert_eq!(value["publisher"]["attempts"]["failure"], json!(1));
        assert_eq!(value["publisher"]["latency"]["p50"], json!(100));
        assert_eq!(value["resilience"]["request_rejected"]["total"], json!(5));
        assert_eq!(
            value["resilience"]["request_rejected"]["by_source"],
            json!([
                { "count": 1, "reason": "overload", "source": "handler" },
                { "count": 4, "reason": "timeout", "source": "router" }
            ])
        );
        assert_eq!(value["resilience"]["embed_breaker_state"], json!(2));
        assert_eq!(value["resilience"]["rerank_breaker_state"], json!(1));
        assert_eq!(value["resilience"]["embed_inflight"], json!(5));
        assert_eq!(value["resilience"]["embed_timeouts"], json!(6));
        assert_eq!(value["resilience"]["query_cache_size"], json!(9));
        assert_eq!(value["resilience"]["runtime_reloads"], json!(8));
        assert_eq!(value["resilience"]["search_work"]["capacity"], json!(256));
        assert_eq!(value["resilience"]["search_work"]["available"], json!(238));
        assert_eq!(
            value["resilience"]["search_work"]["rejected"],
            json!([{ "count": 2, "route": "batch" }])
        );
        assert_eq!(
            value["resilience"]["search_work"]["rejected_permits"],
            json!([
                { "kind": "available", "route": "batch", "total": 20 },
                { "kind": "capacity", "route": "batch", "total": 512 },
                { "kind": "requested", "route": "batch", "total": 36 }
            ])
        );
    }

    #[test]
    fn quantile_interpolates_within_bucket() {
        // 100 observations: 50 ≤ 10ms, 100 ≤ 100ms. p50 sits at the 10ms edge.
        let buckets = vec![(0.010, 50.0), (0.100, 100.0), (f64::INFINITY, 100.0)];
        assert_eq!(ms(quantile(&buckets, 100.0, 0.50)), 10);
        // p95 is 90% of the way from 10ms to 100ms within the second bucket.
        let p95 = quantile(&buckets, 100.0, 0.95);
        assert!((p95 - 0.091).abs() < 1e-6, "p95={p95}");
    }

    #[test]
    fn quantile_zero_total_is_zero() {
        assert_eq!(quantile(&[(0.01, 0.0)], 0.0, 0.5), 0.0);
    }

    #[test]
    fn le_labels_render_ms_and_seconds() {
        assert_eq!(le_label(0.001), "1ms");
        assert_eq!(le_label(0.025), "25ms");
        assert_eq!(le_label(1.0), "1s");
        assert_eq!(le_label(2.5), "2.5s");
        assert_eq!(le_label(10.0), "10s");
    }

    #[test]
    fn latency_buckets_decumulate_across_modes() {
        let text = "\
ragrep_search_duration_seconds_bucket{mode=\"grep\",le=\"0.001\"} 1
ragrep_search_duration_seconds_bucket{mode=\"grep\",le=\"0.005\"} 3
ragrep_search_duration_seconds_bucket{mode=\"grep\",le=\"+Inf\"} 3
ragrep_search_duration_seconds_bucket{mode=\"hybrid\",le=\"0.001\"} 0
ragrep_search_duration_seconds_bucket{mode=\"hybrid\",le=\"0.005\"} 2
ragrep_search_duration_seconds_bucket{mode=\"hybrid\",le=\"+Inf\"} 4
";
        let samples = parse_prometheus(text);
        let buckets = latency_buckets(&samples, "ragrep_search_duration_seconds");
        // le=0.001: 1+0 = 1 ; le=0.005: (3+2)-(1+0) = 4 ; +Inf dropped.
        assert_eq!(buckets.len(), 2);
        assert_eq!(buckets[0]["count"], json!(1));
        assert_eq!(buckets[0]["label"], json!("1ms"));
        assert_eq!(buckets[1]["count"], json!(4));
    }
}
