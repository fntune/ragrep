//! Knowledge record lifecycle contract.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::AppState;
use crate::ingest::{plugin, records};

#[derive(Deserialize, Clone, Default)]
pub struct RecordListQuery {
    pub playlist_id: Option<String>,
    /// Skip the first N records after applying filters.
    #[serde(default)]
    pub offset: Option<usize>,
    /// Return at most N records. Clamped to [1, 1000].
    #[serde(default)]
    pub limit: Option<usize>,
    /// Return only `{ index_id, count }` without the records array.
    #[serde(default)]
    pub count_only: bool,
}

/// Hard ceiling on `?limit=N` for record listing.
const MAX_LIST_LIMIT: usize = 1000;
const DEFAULT_LIST_LIMIT: usize = 100;

#[derive(Deserialize)]
pub struct RecordBatchRequest {
    #[serde(default)]
    pub upsert: Vec<Value>,
    #[serde(default)]
    pub delete: Vec<String>,
}

#[derive(Serialize)]
pub struct RecordListResponse {
    pub index_id: String,
    /// Total record count after filters but before pagination.
    pub count: usize,
    /// `None` when `?count_only=true`; otherwise the paginated slice.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub records: Option<Vec<Value>>,
    /// Pagination cursor: zero-based offset into the post-filter list.
    pub offset: usize,
    /// Page size actually returned (may be smaller than `limit` near tail).
    pub limit: usize,
    /// True if there are records beyond the returned page.
    pub has_more: bool,
    /// Lines in the on-disk file skipped as unparseable/unkeyable. >0 means a
    /// record present on disk is absent from `count`/`records` (and from search).
    pub skipped: usize,
}

#[derive(Serialize)]
pub struct RecordResponse {
    pub index_id: String,
    pub id: String,
    pub record: Value,
}

#[derive(Serialize)]
pub struct RecordWriteResponse {
    pub index_id: String,
    pub changed: bool,
    pub upserted: usize,
    pub deleted: usize,
    pub unchanged: usize,
    pub total_records: usize,
    /// Lines skipped as unparseable/unkeyable when reading the existing file.
    pub skipped: usize,
    /// Always `false`. Records persist before the response. Poll
    /// `readiness_url` to check when the index includes the write.
    pub refreshed: bool,
    pub runtime: ragrep_engine::runtime::Summary,
    /// Always omitted because index publication runs in the background.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ingest: Option<crate::models::IngestStats>,
    /// True when this write queued a background publish (raw records changed);
    /// false for a no-op write whose index is already current.
    pub pending: bool,
    /// Readiness token: the publish sequence to await. `None` when no publish
    /// was queued. Poll `/knowledge/readiness/{index_id}?seq={publish_sequence}`
    /// until it returns 200.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publish_sequence: Option<u64>,
    /// Convenience URL for the readiness poll; `None` when no publish was queued.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub readiness_url: Option<String>,
}

#[derive(Serialize)]
pub struct ReadinessResponse {
    pub index_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<crate::ingest::pipeline::Progress>,
    pub paused: bool,
    /// Whether raw writes still await publication, including writes recovered
    /// after a process restart. Independent of the process-local sequence.
    pub pending: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<&'static str>,
    /// `"ready"` once the published watermark has reached the polled sequence,
    /// else `"pending"`.
    pub status: &'static str,
    /// The index's current published watermark (highest write sequence reflected
    /// in a completed publish+reload).
    pub sequence: u64,
    pub runtime: ragrep_engine::runtime::Summary,
}

#[derive(Deserialize)]
pub struct ReadinessQuery {
    pub seq: u64,
}

#[derive(Serialize)]
pub struct ReloadResponse {
    pub status: &'static str,
    pub runtime: ragrep_engine::runtime::Summary,
}

pub async fn reload(
    State(state): State<Arc<AppState>>,
) -> Result<Json<ReloadResponse>, (StatusCode, Json<serde_json::Value>)> {
    let state2 = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        let runtime = state2.engine.reload()?;
        Ok(ReloadResponse {
            status: "ok",
            runtime,
        })
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    result.map(Json).map_err(client_or_internal)
}

/// Readiness poll for a deferred write: `GET /knowledge/readiness/{index_id}?seq=N`.
/// Returns 200 `"ready"` once the index's published watermark has reached `N`
/// (the publish that includes the caller's write has landed), else 202
/// `"pending"`. The separate `pending` field reports any outstanding writes,
/// including durable writes whose original sequence belongs to a prior process.
pub async fn readiness(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    AxumPath(index_id): AxumPath<String>,
    Query(q): Query<ReadinessQuery>,
) -> Result<(StatusCode, Json<ReadinessResponse>), (StatusCode, Json<serde_json::Value>)> {
    let scope = scope.map(|axum::Extension(s)| s);
    // Same checks as the record handlers: 403 out-of-scope, 400 unknown index,
    // before exposing watermark state.
    super::auth::authorize_index(scope.as_ref(), &index_id).map_err(client_or_internal)?;
    state
        .engine
        .registry()
        .target(&index_id)
        .map_err(client_or_internal)?;
    let published = state.published_seq(&index_id);
    let runtime = state.engine.summary().map_err(client_or_internal)?;
    let pending_state = Arc::clone(&state);
    let pending_index = index_id.clone();
    let durable_pending = tokio::task::spawn_blocking(move || {
        crate::ingest::records::publication_token(
            &pending_state.engine.config().raw_dir(),
            &pending_index,
        )
        .map(|token| token.is_some())
    })
    .await
    .map_err(|error| internal(format!("join: {error}")))?
    .map_err(client_or_internal)?;
    let pending = durable_pending
        || state
            .publish_pending_by_index()
            .iter()
            .any(|(index, pending)| index == &index_id && *pending);
    let (code, status) = if published >= q.seq {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::ACCEPTED, "pending")
    };
    Ok((
        code,
        Json(ReadinessResponse {
            error: state.publication_error(&index_id),
            progress: state.publication_progress(&index_id),
            paused: state.sources.paused(),
            index_id,
            pending,
            status,
            sequence: published,
            runtime,
        }),
    ))
}

pub async fn list_records(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    AxumPath(index_id): AxumPath<String>,
    Query(q): Query<RecordListQuery>,
) -> Result<Json<RecordListResponse>, (StatusCode, Json<serde_json::Value>)> {
    let raw_dir = state.engine.config().raw_dir();
    let scope = scope.map(|axum::Extension(s)| s);
    let state2 = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        super::auth::authorize_index(scope.as_ref(), &index_id)?;
        let target = state2.engine.registry().target(&index_id)?;
        let filter = plugin::ListFilter {
            playlist_id: q.playlist_id,
        };
        let (records, skipped) = records::list(&raw_dir, &target, &filter)?;
        let total = records.len();
        let offset = q.offset.unwrap_or(0);
        let limit = q
            .limit
            .unwrap_or(DEFAULT_LIST_LIMIT)
            .clamp(1, MAX_LIST_LIMIT);

        if q.count_only {
            return Ok(RecordListResponse {
                index_id: target.index_id().into(),
                count: total,
                records: None,
                offset,
                limit,
                has_more: false,
                skipped,
            });
        }

        let start = offset.min(total);
        let end = start.saturating_add(limit).min(total);
        let page: Vec<Value> = records.into_iter().skip(start).take(end - start).collect();
        let has_more = end < total;
        Ok(RecordListResponse {
            index_id: target.index_id().into(),
            count: total,
            records: Some(page),
            offset: start,
            limit,
            has_more,
            skipped,
        })
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    result.map(Json).map_err(client_or_internal)
}

pub async fn get_record(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    AxumPath((index_id, id)): AxumPath<(String, String)>,
) -> Result<Json<RecordResponse>, (StatusCode, Json<serde_json::Value>)> {
    let raw_dir = state.engine.config().raw_dir();
    let scope = scope.map(|axum::Extension(s)| s);
    let state2 = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        super::auth::authorize_index(scope.as_ref(), &index_id)?;
        let target = state2.engine.registry().target(&index_id)?;
        let Some(record) = records::fetch(&raw_dir, &target, &id)? else {
            return Err(not_found_error(&target, &id));
        };
        Ok(RecordResponse {
            index_id: target.index_id().into(),
            id,
            record,
        })
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    result.map(Json).map_err(record_error)
}

pub async fn put_record(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    AxumPath((index_id, id)): AxumPath<(String, String)>,
    Json(record): Json<Value>,
) -> Result<Json<RecordWriteResponse>, (StatusCode, Json<serde_json::Value>)> {
    if let Some(resp) = prod_profile_blocks_writes() {
        return Err(resp);
    }
    let scope = scope.map(|axum::Extension(s)| s);
    let state2 = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        super::auth::authorize_index(scope.as_ref(), &index_id)?;
        let target = state2.engine.registry().target(&index_id)?;
        let write = records::upsert(&state2.engine.config().raw_dir(), &target, &id, record)?;
        write_response(&state2, target, write)
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    result.map(Json).map_err(client_or_internal)
}

pub async fn delete_record(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    AxumPath((index_id, id)): AxumPath<(String, String)>,
) -> Result<Json<RecordWriteResponse>, (StatusCode, Json<serde_json::Value>)> {
    if let Some(resp) = prod_profile_blocks_writes() {
        return Err(resp);
    }
    let scope = scope.map(|axum::Extension(s)| s);
    let state2 = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        super::auth::authorize_index(scope.as_ref(), &index_id)?;
        let target = state2.engine.registry().target(&index_id)?;
        let write = records::delete(&state2.engine.config().raw_dir(), &target, &id)?;
        write_response(&state2, target, write)
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    result.map(Json).map_err(client_or_internal)
}

pub async fn batch_records(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    AxumPath(index_id): AxumPath<String>,
    Json(request): Json<RecordBatchRequest>,
) -> Result<Json<RecordWriteResponse>, (StatusCode, Json<serde_json::Value>)> {
    if let Some(resp) = prod_profile_blocks_writes() {
        return Err(resp);
    }
    let scope = scope.map(|axum::Extension(s)| s);
    let state2 = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || {
        super::auth::authorize_index(scope.as_ref(), &index_id)?;
        let target = state2.engine.registry().target(&index_id)?;
        let write = records::apply(
            &state2.engine.config().raw_dir(),
            &target,
            request.upsert,
            request.delete,
        )?;
        write_response(&state2, target, write)
    })
    .await
    .map_err(|e| internal(format!("join: {e}")))?;
    result.map(Json).map_err(client_or_internal)
}

/// Returns a 405 response when `RAGREP_PROFILE=prod`, marking a read-only node
/// whose generations are built out-of-band by `ragrep ingest` on the index
/// volume (picked up via reload) rather than mutated through HTTP record writes.
fn prod_profile_blocks_writes() -> Option<(StatusCode, Json<serde_json::Value>)> {
    let is_prod = std::env::var("RAGREP_PROFILE")
        .ok()
        .map(|v| v.trim().eq_ignore_ascii_case("prod"))
        .unwrap_or(false);
    if !is_prod {
        return None;
    }
    Some((
        StatusCode::METHOD_NOT_ALLOWED,
        Json(json!({
            "error": "write endpoints disabled in RAGREP_PROFILE=prod; build generations with `ragrep ingest` on the index volume and reload (SIGHUP or POST /knowledge/reload)",
        })),
    ))
}

fn write_response(
    state: &AppState,
    target: plugin::Target,
    write: records::WriteResult,
) -> Result<RecordWriteResponse> {
    let index_id = target.index_id().to_string();
    // Publish in the background so the request does not hold the publish lock.
    let (pending, publish_sequence, readiness_url) = if should_publish(&write) {
        let seq = state.enqueue_publish(&index_id);
        (
            true,
            Some(seq),
            Some(format!("/knowledge/readiness/{index_id}?seq={seq}")),
        )
    } else {
        (false, None, None)
    };
    Ok(RecordWriteResponse {
        index_id,
        changed: write.changed,
        upserted: write.upserted,
        deleted: write.deleted,
        unchanged: write.unchanged,
        total_records: write.total_records,
        skipped: write.skipped,
        refreshed: false,
        runtime: state.engine.summary()?,
        ingest: None,
        pending,
        publish_sequence,
        readiness_url,
    })
}

fn should_publish(write: &records::WriteResult) -> bool {
    write.upserted + write.deleted + write.unchanged > 0
}

fn internal(msg: String) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": msg })),
    )
}

fn not_found_error(target: &plugin::Target, id: &str) -> anyhow::Error {
    anyhow::anyhow!("not found: {} record {}", target.key(), id)
}

fn record_error(e: anyhow::Error) -> (StatusCode, Json<serde_json::Value>) {
    let msg = format!("{e}");
    if msg.starts_with("not found:") {
        (StatusCode::NOT_FOUND, Json(json!({ "error": msg })))
    } else {
        client_or_internal(e)
    }
}

fn client_or_internal(e: anyhow::Error) -> (StatusCode, Json<serde_json::Value>) {
    let msg = format!("{e}");
    if msg.starts_with("forbidden:") {
        (StatusCode::FORBIDDEN, Json(json!({ "error": msg })))
    } else if msg.starts_with("invalid mode")
        || msg.starts_with("invalid query")
        || msg.starts_with("invalid n")
        || msg.contains("invalid filter")
        || msg.contains("invalid date")
        || msg.starts_with("unknown index")
        || msg.starts_with("invalid index id")
        || msg.starts_with("invalid record")
        || msg.starts_with("invalid freshdesk")
        || msg.starts_with("invalid youtube")
    {
        (StatusCode::BAD_REQUEST, Json(json!({ "error": msg })))
    } else {
        internal(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_scope_records_request_maps_to_403() {
        // A key scoped to `help-articles` hitting `help-offers` records:
        // `authorize_index` bails `forbidden:`, which the record handlers'
        // error mappers must surface as 403 (mirroring /search).
        let scope = super::super::auth::TenantScope {
            name: "example-client".into(),
            allow: vec!["help-articles".into()],
            operator: false,
        };
        let err = super::super::auth::authorize_index(Some(&scope), "help-offers").unwrap_err();

        let (status, _) = client_or_internal(anyhow::anyhow!("{err}"));
        assert_eq!(status, StatusCode::FORBIDDEN);
        // get_record routes through `record_error`; it must also reach 403.
        let err = super::super::auth::authorize_index(Some(&scope), "help-offers").unwrap_err();
        let (status, _) = record_error(anyhow::anyhow!("{err}"));
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[test]
    fn write_retry_still_publishes_when_raw_record_is_unchanged() {
        let write = records::WriteResult {
            changed: false,
            upserted: 0,
            deleted: 0,
            unchanged: 1,
            total_records: 1,
            skipped: 0,
        };

        assert!(should_publish(&write));
    }
}
