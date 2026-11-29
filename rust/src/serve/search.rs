//! Search HTTP handlers.

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{bail, Result};
use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::AppState;
use crate::models::{Asset, MetaValue, Modality};
use crate::query;
use ragrep_engine::metrics::timed_stage;
use ragrep_engine::search::{self, Context, Output, Query};

/// Hard ceiling on batch fan-out. Leg ids are caller-supplied response keys, so
/// this also bounds the amount of request-shaped JSON the handler emits.
const MAX_BATCH_LEGS: usize = 10;

/// Search work permits are intentionally coarse. One permit is a normal
/// single-leg request; filtered/date-constrained requests pay extra because
/// they build and consume candidate sets; batch pays an additional fan-out
/// charge so multi-leg callers shed before occupying many blocking workers.
const SEARCH_WORK_BASE: u32 = 1;
const SEARCH_WORK_RESTRICTED_EXTRA: u32 = 3;
const SEARCH_WORK_TOTAL_MATCHES_EXTRA: u32 = 1;

impl BatchLeg {
    fn search_query(&self, request: &BatchRequest) -> Query {
        let defaults = &request.defaults;
        Query {
            q: request.q.clone(),
            mode: self
                .mode
                .clone()
                .or_else(|| defaults.mode.clone())
                .unwrap_or_else(|| search::DEFAULT_MODE.into()),
            n: self.n.or(defaults.n).unwrap_or(search::DEFAULT_N),
            offset: self.offset.unwrap_or(0),
            cursor: self.cursor.clone(),
            index: self.index.clone(),
            filter: self.filter.clone(),
            after: self.after.clone(),
            before: self.before.clone(),
            filters: self.filters.clone(),
            context: self
                .context
                .or(defaults.context)
                .unwrap_or(search::DEFAULT_CONTEXT),
            full: self.full.or(defaults.full).unwrap_or(false),
            scores: self.scores.or(defaults.scores).unwrap_or(true),
            metadata: self.metadata.or(defaults.metadata).unwrap_or(false),
            total_matches: self.total_matches.or(defaults.total_matches),
            source_ids: self.source_ids.clone(),
            rerank: self.rerank.or(defaults.rerank).unwrap_or(true),
        }
    }
}

fn validate_batch(request: &BatchRequest) -> Result<()> {
    if request.q.is_empty() {
        bail!("invalid query: q is required");
    }
    if request.q.len() > search::MAX_QUERY_LEN {
        bail!(
            "invalid query: q length {} exceeds max {}",
            request.q.len(),
            search::MAX_QUERY_LEN
        );
    }
    if request.legs.is_empty() {
        bail!("invalid query: legs must not be empty");
    }
    if request.legs.len() > MAX_BATCH_LEGS {
        bail!(
            "invalid query: legs length {} exceeds max {MAX_BATCH_LEGS}",
            request.legs.len()
        );
    }

    let mut ids = HashSet::new();
    for leg in &request.legs {
        validate_leg_id(&leg.id)?;
        if !ids.insert(leg.id.as_str()) {
            bail!("invalid query: duplicate leg id: {}", leg.id);
        }
    }
    Ok(())
}

fn validate_leg_id(id: &str) -> Result<()> {
    if id.is_empty() {
        bail!("invalid query: leg id is required");
    }
    if id.len() > 64 {
        bail!("invalid query: leg id {id:?} exceeds max 64 bytes");
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        bail!("invalid query: leg id {id:?} must match [A-Za-z0-9_-]+");
    }
    Ok(())
}

pub(crate) fn search_work_permits(q: &Query) -> u32 {
    let mut permits = SEARCH_WORK_BASE;
    if search::has_candidate_restrictions(q) {
        permits = permits.saturating_add(SEARCH_WORK_RESTRICTED_EXTRA);
    }
    if search::include_total_matches(q) {
        permits = permits.saturating_add(SEARCH_WORK_TOTAL_MATCHES_EXTRA);
    }
    permits
}

fn batch_work_permits(request: &BatchRequest) -> u32 {
    let leg_permits = request.legs.iter().fold(0u32, |sum, leg| {
        sum.saturating_add(search_work_permits(&leg.search_query(request)))
    });
    let fanout_extra = request.legs.len().saturating_sub(1) as u32;
    leg_permits
        .saturating_add(fanout_extra)
        .max(SEARCH_WORK_BASE)
}

pub async fn handle(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    axum::extract::Query(q): axum::extract::Query<Query>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    handle_query(state, scope, q).await
}

pub async fn handle_json(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    Json(q): Json<Query>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    handle_query(state, scope, q).await
}

async fn handle_query(
    state: Arc<AppState>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    q: Query,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let started = std::time::Instant::now();
    // Allow-list the metric label: `q.mode` is user-supplied and would create
    // unbounded Prometheus cardinality if passed through verbatim.
    let mode_label = metric_mode_label(&q.mode);
    let state2 = Arc::clone(&state);
    let q2 = q.clone();
    let scope = scope.map(|axum::Extension(s)| s);
    let work_permits = search_work_permits(&q);
    let work = match state.try_acquire_search_work(work_permits) {
        Ok(work) => work,
        Err(_) => return Err(overload(&state, "search", work_permits)),
    };
    let result = tokio::task::spawn_blocking(move || {
        let _work = work;
        do_search(&state2, q2, scope.as_ref())
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    super::metrics::observe_search(mode_label, started);
    match result {
        Ok(payload) => Ok(Json(payload)),
        Err(e) => {
            let msg = format!("{e}");
            super::metrics::record_error(error_kind(&msg));
            Err(client_or_internal(e))
        }
    }
}

#[derive(Deserialize, Clone, Default)]
pub struct BatchDefaults {
    pub rerank: Option<bool>,
    pub mode: Option<String>,
    pub n: Option<usize>,
    pub context: Option<usize>,
    pub full: Option<bool>,
    pub scores: Option<bool>,
    pub metadata: Option<bool>,
    pub total_matches: Option<bool>,
}

#[derive(Deserialize, Clone)]
pub struct BatchLeg {
    pub source_ids: Option<Vec<String>>,
    pub rerank: Option<bool>,
    pub id: String,
    pub index: Option<String>,
    pub mode: Option<String>,
    pub n: Option<usize>,
    #[serde(default)]
    pub offset: Option<usize>,
    pub cursor: Option<String>,
    pub filter: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    #[serde(default)]
    pub filters: Vec<query::filters::Clause>,
    pub context: Option<usize>,
    pub full: Option<bool>,
    pub scores: Option<bool>,
    pub metadata: Option<bool>,
    pub total_matches: Option<bool>,
}

#[derive(Deserialize, Clone)]
pub struct BatchRequest {
    pub q: String,
    #[serde(default)]
    pub defaults: BatchDefaults,
    pub legs: Vec<BatchLeg>,
}

pub async fn batch(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    Json(request): Json<BatchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let started = std::time::Instant::now();
    if let Err(e) = validate_batch(&request) {
        let msg = format!("{e}");
        super::metrics::observe_search("batch", started);
        super::metrics::record_error(error_kind(&msg));
        return Err(client_or_internal(e));
    }
    let work_permits = batch_work_permits(&request);
    let work = match state.try_acquire_search_work(work_permits) {
        Ok(work) => work,
        Err(_) => return Err(overload(&state, "batch", work_permits)),
    };
    let state2 = Arc::clone(&state);
    let scope = scope.map(|axum::Extension(s)| s);
    let result = tokio::task::spawn_blocking(move || {
        let _work = work;
        do_batch(&state2, request, scope.as_ref())
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    super::metrics::observe_search("batch", started);
    match result {
        Ok(payload) => Ok(Json(payload)),
        Err(e) => {
            let msg = format!("{e}");
            super::metrics::record_error(error_kind(&msg));
            Err(client_or_internal(e))
        }
    }
}

fn do_search(
    state: &AppState,
    q: Query,
    scope: Option<&super::auth::TenantScope>,
) -> Result<serde_json::Value> {
    let output = execute(state, &q, scope)?;
    Ok(timed_stage(&q.mode, "format", || {
        search_payload(&output, &q)
    }))
}

fn do_batch(
    state: &AppState,
    request: BatchRequest,
    scope: Option<&super::auth::TenantScope>,
) -> Result<serde_json::Value> {
    use rayon::prelude::*;

    validate_batch(&request)?;
    let runtime = timed_stage("batch", "runtime", || state.engine.runtime())?;
    // Share the query vector and any common BM25 scores across concurrent legs.
    // Grep and frozen or degraded pages can continue without a provider call.
    let allow = scope.map(|s| s.allow.as_slice());
    let needs_embed = request
        .legs
        .iter()
        .any(|l| search::needs_embedding(&runtime, &l.search_query(&request), allow));
    let embedding = if needs_embed {
        state
            .engine
            .embed_query(&request.q)
            .map_err(|e| format!("{e:#}"))
    } else {
        Err(String::new())
    };
    let bm25_scores =
        batch_shares_bm25_scores(&request).then(|| runtime.bm25.scores_shared(&request.q));

    let legs: Vec<(String, Result<(Output, Query)>)> = request
        .legs
        .par_iter()
        .map(|leg| {
            let mut ctx = Context::new(Arc::clone(&runtime));
            ctx.seed_embedding(embedding.clone());
            if let Some(scores) = &bm25_scores {
                ctx.seed_bm25_scores(&request.q, Arc::clone(scores));
            }
            let q = leg.search_query(&request);
            let output = execute_with_context(state, &mut ctx, &q, scope);
            (leg.id.clone(), output.map(|o| (o, q)))
        })
        .collect();

    let mut sections = serde_json::Map::new();
    let mut degraded = serde_json::Map::new();
    for (id, result) in legs {
        let (output, q) = result.map_err(|e| tag_leg_error(&id, e))?;
        if let Some(reason) = output.degraded {
            degraded.insert(id.clone(), json!(reason));
        }
        sections.insert(
            id,
            timed_stage(&q.mode, "format", || section_payload(&output, &q)),
        );
    }

    Ok(timed_stage("batch", "format", || {
        let mut payload = serde_json::Map::new();
        payload.insert("query".into(), json!(request.q));
        payload.insert("sections".into(), serde_json::Value::Object(sections));
        if !degraded.is_empty() {
            payload.insert("degraded".into(), serde_json::Value::Object(degraded));
        }
        serde_json::Value::Object(payload)
    }))
}

fn batch_shares_bm25_scores(request: &BatchRequest) -> bool {
    request
        .legs
        .iter()
        .filter(|leg| leg.search_query(request).mode == "hybrid")
        .take(2)
        .count()
        > 1
}

fn search_payload(output: &Output, q: &Query) -> serde_json::Value {
    let results = format_hits(&output.hits, q);
    let mut payload = serde_json::Map::new();
    payload.insert("query".into(), json!(output.query));
    payload.insert("mode".into(), json!(output.mode));
    if let Some(total) = output.total_matches {
        payload.insert("total_matches".into(), json!(total));
    }
    payload.insert("results".into(), json!(results));
    payload.insert("has_more".into(), json!(output.has_more));
    if let Some(gen_id) = output.generation_id.as_ref() {
        payload.insert("generation_id".into(), json!(gen_id));
    }
    if let Some(token) = output.next_cursor.as_ref() {
        payload.insert("next_cursor".into(), json!(token));
    }
    if let Some(label) = output.degraded {
        payload.insert("degraded".into(), json!(label));
    }
    serde_json::Value::Object(payload)
}

fn section_payload(output: &Output, q: &Query) -> serde_json::Value {
    let results = format_hits(&output.hits, q);
    let mut payload = serde_json::Map::new();
    payload.insert("index".into(), json!(q.index.as_deref()));
    payload.insert("mode".into(), json!(output.mode));
    if let Some(total) = output.total_matches {
        payload.insert("total_matches".into(), json!(total));
    }
    payload.insert("results".into(), json!(results));
    payload.insert("has_more".into(), json!(output.has_more));
    if let Some(gen_id) = output.generation_id.as_ref() {
        payload.insert("generation_id".into(), json!(gen_id));
    }
    if let Some(token) = output.next_cursor.as_ref() {
        payload.insert("next_cursor".into(), json!(token));
    }
    serde_json::Value::Object(payload)
}

/// Run a search and record it in the recent-query ring. `/search` and each
/// `/search/batch` leg funnel through here, so the dashboard live stream sees
/// every retrieval. Errors aren't recorded (they're counted in
/// `ragrep_search_errors_total`); the latency captured is embed + retrieval, the
/// dominant cost.
pub fn execute(
    state: &AppState,
    q: &Query,
    scope: Option<&super::auth::TenantScope>,
) -> Result<Output> {
    let runtime = timed_stage(&q.mode, "runtime", || state.engine.runtime())?;
    let mut ctx = Context::new(runtime);
    execute_with_context(state, &mut ctx, q, scope)
}

fn execute_with_context(
    state: &AppState,
    ctx: &mut Context,
    q: &Query,
    scope: Option<&super::auth::TenantScope>,
) -> Result<Output> {
    let started = std::time::Instant::now();
    let output = search::execute(&state.engine, ctx, q, scope.map(|s| s.allow.as_slice()))
        .map_err(|e| tenant_forbidden(e, scope))?;
    state.record_query(super::admin::QueryEvent::now(
        &q.q,
        &output.mode,
        q.index.as_deref(),
        output.hits.len(),
        started.elapsed().as_millis() as u64,
    ));
    Ok(output)
}

/// Name the tenant in an engine allow-list rejection, as the record handlers do.
fn tenant_forbidden(e: anyhow::Error, scope: Option<&super::auth::TenantScope>) -> anyhow::Error {
    match (scope, e.downcast_ref::<search::Forbidden>()) {
        (Some(scope), Some(forbidden)) => anyhow::anyhow!(
            "forbidden: tenant {} not permitted for index={:?}",
            scope.name,
            forbidden.index,
        ),
        _ => e,
    }
}

/// Collapse a user-supplied `mode` to one of the known search modes for use as
/// a Prometheus label. Anything off the allow-list becomes `"invalid"` so a
/// caller can't blow up metric cardinality with arbitrary `?mode=` strings.
fn metric_mode_label(mode: &str) -> &'static str {
    match mode {
        "grep" => "grep",
        "semantic" => "semantic",
        "hybrid" => "hybrid",
        "lexical" => "lexical",
        _ => "invalid",
    }
}

#[derive(Serialize)]
struct OutHit<'a> {
    rank: usize,
    id: &'a str,
    index_id: &'a str,
    record_id: &'a str,
    title: String,
    modality: Modality,
    #[serde(skip_serializing_if = "Option::is_none")]
    asset: Option<&'a Asset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rerank: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rrf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bm25: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<&'a std::collections::BTreeMap<String, MetaValue>>,
}

fn format_hits(hits: &[query::Hit], q: &Query) -> Vec<serde_json::Value> {
    hits.iter()
        .map(|h| {
            let r = &h.result;
            let title = truncate_title(&r.title);
            let (snippet_v, content_v) = if q.full {
                (None, Some(r.content.as_str()))
            } else if q.context > 0 {
                (Some(snippet(&r.content, q.context, &q.q)), None)
            } else {
                (None, None)
            };
            let out = OutHit {
                rank: h.rank,
                id: r.chunk_id.as_str(),
                index_id: r.index_id.as_str(),
                record_id: r.record_id.as_str(),
                title,
                modality: r.modality,
                asset: r.asset.as_ref(),
                snippet: snippet_v,
                content: content_v,
                score: semantic_score(r.dense_score, q),
                rerank: hybrid_score(r.rerank_score, q),
                rrf: hybrid_score(r.rrf_score, q),
                dense: hybrid_score(r.dense_score, q),
                bm25: if q.scores && q.mode == "lexical" {
                    Some(round_score(r.bm25_score))
                } else {
                    hybrid_score(r.bm25_score, q)
                },
                metadata: if q.metadata { Some(&r.metadata) } else { None },
            };
            serde_json::to_value(&out).unwrap_or_else(|_| json!({}))
        })
        .collect()
}

fn truncate_title(title: &str) -> String {
    // Fast path: byte length is an upper bound on char count.
    if title.len() <= 80 {
        return title.to_string();
    }
    match title.char_indices().nth(80) {
        None => title.to_string(),
        Some((i, _)) => {
            let cut = title.char_indices().nth(77).map(|(j, _)| j).unwrap_or(i);
            let mut s = title[..cut].to_string();
            s.push_str("...");
            s
        }
    }
}

fn semantic_score(v: f32, q: &Query) -> Option<f64> {
    if q.scores && q.mode == "semantic" {
        Some(round_score(v))
    } else {
        None
    }
}

fn hybrid_score(v: f32, q: &Query) -> Option<f64> {
    if q.scores && q.mode == "hybrid" {
        Some(round_score(v))
    } else {
        None
    }
}

fn round_score(v: f32) -> f64 {
    ((v as f64) * 1000.0).round() / 1000.0
}

fn snippet(content: &str, length: usize, term: &str) -> String {
    let flat: String = content
        .chars()
        .map(|c| if c == '\n' { ' ' } else { c })
        .collect();
    let trimmed = flat.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if length == 0 || length >= chars.len() {
        return trimmed.to_string();
    }
    if let Some(prefix_chars) = match_char_index(trimmed, term) {
        let half_back = length / 4;
        let start = prefix_chars.saturating_sub(half_back);
        let end = (start + length).min(chars.len());
        let mut s: String = chars[start..end].iter().collect();
        if start > 0 {
            s.insert_str(0, "...");
        }
        if end < chars.len() {
            s.push_str("...");
        }
        return s;
    }
    let mut s: String = chars[..length.min(chars.len())].iter().collect();
    if chars.len() > length {
        s.push_str("...");
    }
    s
}

/// Char-space index of the first case-insensitive occurrence of `term` in
/// `haystack`, or `None`. Works entirely in char positions: never indexes the
/// original by a byte offset derived from its lowercased copy, since
/// `to_lowercase` can change byte length (e.g. `İ`/`ẞ`/`K`) and a byte offset
/// from the lowercased string can fall mid-char in the original and panic.
fn match_char_index(haystack: &str, term: &str) -> Option<usize> {
    let needle: Vec<char> = term.to_lowercase().chars().collect();
    if needle.is_empty() {
        return Some(0);
    }
    let chars: Vec<char> = haystack.chars().collect();
    // Compare lowercase expansions without allocating a suffix at each position.
    // Return a character offset because case conversion can change byte length.
    'starts: for start in 0..chars.len() {
        let mut ni = 0usize;
        for &c in &chars[start..] {
            for lc in c.to_lowercase() {
                if needle[ni] != lc {
                    continue 'starts;
                }
                ni += 1;
                if ni == needle.len() {
                    return Some(start);
                }
            }
        }
    }
    None
}

fn internal(msg: String) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": msg })),
    )
}

fn overload(
    state: &AppState,
    route: &'static str,
    requested_permits: u32,
) -> (StatusCode, Json<serde_json::Value>) {
    let available_permits = state.search_work_available();
    let capacity = state.search_work_capacity();
    super::metrics::record_request_rejected("overload");
    super::metrics::record_request_rejected_source("handler", "overload");
    super::metrics::record_search_work_rejected(
        route,
        requested_permits,
        available_permits,
        capacity,
    );
    tracing::warn!(
        target: "ragrep::search",
        route,
        requested_permits,
        available_permits,
        capacity,
        "search work admission rejected"
    );
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "error": "server overloaded; retry shortly" })),
    )
}

fn tag_leg_error(leg_id: &str, e: anyhow::Error) -> anyhow::Error {
    let msg = format!("{e}");
    if msg.starts_with("forbidden:") {
        anyhow::anyhow!("forbidden: leg_id={leg_id}: {msg}")
    } else if msg.starts_with("gone:") {
        anyhow::anyhow!("gone: leg_id={leg_id}: {msg}")
    } else if is_bad_request(&msg) {
        anyhow::anyhow!("invalid query: leg_id={leg_id}: {msg}")
    } else {
        anyhow::anyhow!("leg_id={leg_id}: {msg}")
    }
}

fn error_kind(msg: &str) -> &'static str {
    if msg.starts_with("forbidden:") {
        "forbidden"
    } else if msg.starts_with("gone:") {
        "gone"
    } else if is_bad_request(msg) {
        "bad_request"
    } else {
        "internal"
    }
}

fn is_bad_request(msg: &str) -> bool {
    msg.starts_with("invalid mode")
        || msg.starts_with("invalid query")
        || msg.starts_with("invalid n")
        || msg.contains("invalid filter")
        || msg.contains("invalid date")
        || msg.starts_with("unknown index")
        || msg.starts_with("invalid index id")
}

fn client_or_internal(e: anyhow::Error) -> (StatusCode, Json<serde_json::Value>) {
    let msg = format!("{e}");
    if msg.starts_with("forbidden:") {
        (StatusCode::FORBIDDEN, Json(json!({ "error": msg })))
    } else if msg.starts_with("gone:") {
        (StatusCode::GONE, Json(json!({ "error": msg })))
    } else if is_bad_request(&msg) {
        (StatusCode::BAD_REQUEST, Json(json!({ "error": msg })))
    } else {
        internal(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(mode: &str) -> Query {
        Query {
            source_ids: None,
            rerank: true,
            q: "auth".to_string(),
            mode: mode.to_string(),
            n: 5,
            offset: 0,
            cursor: None,
            index: None,
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 300,
            full: false,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        }
    }

    fn batch_request(ids: &[&str]) -> BatchRequest {
        BatchRequest {
            q: "auth".to_string(),
            defaults: BatchDefaults::default(),
            legs: ids
                .iter()
                .map(|id| BatchLeg {
                    source_ids: None,
                    rerank: None,
                    id: (*id).to_string(),
                    index: None,
                    mode: None,
                    n: None,
                    offset: None,
                    cursor: None,
                    filter: None,
                    after: None,
                    before: None,
                    filters: Vec::new(),
                    context: None,
                    full: None,
                    scores: None,
                    metadata: None,
                    total_matches: None,
                })
                .collect(),
        }
    }

    #[test]
    fn batch_validation_accepts_safe_unique_leg_ids() {
        validate_batch(&batch_request(&["articles", "videos_2", "offers-3"])).unwrap();
    }

    #[test]
    fn batch_bm25_score_reuse_is_only_for_multi_hybrid_batches() {
        let grep = batch_request(&["articles", "videos"]);
        assert!(!batch_shares_bm25_scores(&grep));

        let mut semantic = batch_request(&["articles", "videos"]);
        semantic.defaults.mode = Some("semantic".into());
        assert!(!batch_shares_bm25_scores(&semantic));

        let mut single_hybrid = batch_request(&["articles"]);
        single_hybrid.defaults.mode = Some("hybrid".into());
        assert!(!batch_shares_bm25_scores(&single_hybrid));

        let mut hybrid = batch_request(&["articles", "videos"]);
        hybrid.defaults.mode = Some("hybrid".into());
        assert!(batch_shares_bm25_scores(&hybrid));
    }

    #[test]
    fn batch_validation_rejects_empty_duplicate_unsafe_and_too_many_legs() {
        let err = validate_batch(&batch_request(&[])).unwrap_err();
        assert!(format!("{err}").contains("legs must not be empty"));

        let err = validate_batch(&batch_request(&["same", "same"])).unwrap_err();
        assert!(format!("{err}").contains("duplicate leg id"));

        let err = validate_batch(&batch_request(&["not safe"])).unwrap_err();
        assert!(format!("{err}").contains("[A-Za-z0-9_-]+"));

        let ids = (0..=MAX_BATCH_LEGS)
            .map(|i| format!("leg{i}"))
            .collect::<Vec<_>>();
        let refs = ids.iter().map(String::as_str).collect::<Vec<_>>();
        let err = validate_batch(&batch_request(&refs)).unwrap_err();
        assert!(format!("{err}").contains("exceeds max"));
    }

    #[test]
    fn snippet_handles_length_changing_lowercase_before_term() {
        let turkish = "İstanbul upload guide for users";
        let snip = snippet(turkish, 12, "upload");
        assert!(snip.contains("upload"), "turkish snippet: {snip:?}");

        let sharp_s = "STRAẞE upload instructions here";
        let snip = snippet(sharp_s, 12, "upload");
        assert!(snip.contains("upload"), "sharp-s snippet: {snip:?}");

        let mixed = "İçeริก UPLOAD now";
        let snip = snippet(mixed, 10, "upload");
        assert!(
            snip.to_lowercase().contains("upload"),
            "mixed-case snippet: {snip:?}"
        );
    }

    #[test]
    fn match_char_index_finds_first_case_insensitive_occurrence() {
        assert_eq!(match_char_index("hello WORLD", "world"), Some(6));
        assert_eq!(match_char_index("UPLOAD files", "upload"), Some(0));
        assert_eq!(match_char_index("nothing relevant here", "upload"), None);
        assert_eq!(match_char_index("anything", ""), Some(0));
        assert_eq!(match_char_index("café upload", "upload"), Some(5));
    }

    #[test]
    fn metric_mode_label_allow_lists_known_modes() {
        assert_eq!(metric_mode_label("grep"), "grep");
        assert_eq!(metric_mode_label("semantic"), "semantic");
        assert_eq!(metric_mode_label("hybrid"), "hybrid");
        assert_eq!(metric_mode_label("../../etc/passwd"), "invalid");
        assert_eq!(metric_mode_label(""), "invalid");
    }

    #[test]
    fn semantic_scores_use_public_field_name() {
        let q = query("semantic");
        assert_eq!(semantic_score(0.12345, &q), Some(0.123));
        assert_eq!(hybrid_score(0.12345, &q), None);
    }

    #[test]
    fn hybrid_scores_include_zero_values() {
        let q = query("hybrid");
        assert_eq!(hybrid_score(0.0, &q), Some(0.0));
        assert_eq!(semantic_score(0.25, &q), None);
    }
}
