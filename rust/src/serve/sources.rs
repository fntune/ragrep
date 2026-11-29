use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::AppState;
use crate::source::{Configure, ConfigurePatch};

type Error = (StatusCode, Json<Value>);

fn failure(error: anyhow::Error) -> Error {
    let message = error.to_string();
    let status = if message.starts_with("gone:") {
        StatusCode::GONE
    } else if message == "source not found" {
        StatusCode::NOT_FOUND
    } else {
        StatusCode::BAD_REQUEST
    };
    (status, Json(json!({"error":message})))
}

fn writable() -> Result<(), Error> {
    if std::env::var("RAGREP_PROFILE")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("prod"))
    {
        return Err((
            StatusCode::METHOD_NOT_ALLOWED,
            Json(json!({"error":"source writes disabled in RAGREP_PROFILE=prod"})),
        ));
    }
    Ok(())
}

pub async fn list(State(state): State<Arc<AppState>>) -> Result<Json<Value>, Error> {
    let sources = state
        .sources
        .list()
        .map_err(failure)?
        .into_iter()
        .map(|source| status_with_progress(&state, source))
        .collect::<Vec<_>>();
    Ok(Json(
        json!({"sources":sources,"paused":state.sources.paused()}),
    ))
}

pub async fn get(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, Error> {
    let source = status_with_progress(&state, state.sources.get(&id).map_err(failure)?);
    Ok(Json(json!({"source":source})))
}

fn status_with_progress(
    state: &AppState,
    mut source: crate::source::SourceStatus,
) -> crate::source::SourceStatus {
    source.progress = match source.state.as_str() {
        "fetching" | "stored" => source.progress,
        "indexing" => state.publication_progress(&source.index_id),
        _ => None,
    };
    source
}

pub async fn configure(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(settings): Json<ConfigurePatch>,
) -> Result<Json<Value>, Error> {
    writable()?;
    let result =
        tokio::task::spawn_blocking(move || state.sources.configure_patch(&state, &id, settings))
            .await
            .map_err(|error| failure(error.into()))?
            .map_err(failure)?;
    Ok(Json(json!({"source":result})))
}

/// Replaces the whole configuration; an absent or null field clears its value.
pub async fn replace(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(settings): Json<Configure>,
) -> Result<Json<Value>, Error> {
    writable()?;
    let result =
        tokio::task::spawn_blocking(move || state.sources.configure(&state, &id, settings))
            .await
            .map_err(|error| failure(error.into()))?
            .map_err(failure)?;
    Ok(Json(json!({"source":result})))
}

pub async fn sync(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<(StatusCode, Json<Value>), Error> {
    writable()?;
    let source = state.sources.request_sync(&id).map_err(failure)?;
    Ok((StatusCode::ACCEPTED, Json(json!({"source":source}))))
}

pub async fn remove(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<(StatusCode, Json<Value>), Error> {
    writable()?;
    let source = tokio::task::spawn_blocking(move || state.sources.remove(&state, &id))
        .await
        .map_err(|error| failure(error.into()))?
        .map_err(failure)?;
    Ok((StatusCode::ACCEPTED, Json(json!({"source":source}))))
}

#[derive(Deserialize)]
pub struct Pause {
    paused: bool,
}

pub async fn pause(
    State(state): State<Arc<AppState>>,
    Json(request): Json<Pause>,
) -> Result<Json<Value>, Error> {
    writable()?;
    state.sources.set_paused(request.paused);
    if !request.paused {
        state.publish_notify.notify_one();
    }
    Ok(Json(json!({"paused":state.sources.paused()})))
}

#[derive(Default, Deserialize)]
pub struct SnapshotRequest {
    snapshot_id: Option<String>,
    cursor: Option<String>,
    limit: Option<usize>,
}

pub async fn suspend(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    body: Option<Json<SnapshotRequest>>,
) -> Result<Json<Value>, Error> {
    writable()?;
    let limit = body
        .map(|body| body.0)
        .unwrap_or_default()
        .limit
        .unwrap_or(100);
    crate::source::Host::suspend(state, id, limit)
        .await
        .map(Json)
        .map_err(failure)
}

pub async fn export(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(request): Query<SnapshotRequest>,
) -> Result<Json<Value>, Error> {
    let snapshot_id = request
        .snapshot_id
        .ok_or_else(|| failure(anyhow::anyhow!("snapshot_id is required")))?;
    state
        .sources
        .export_snapshot(
            &id,
            &snapshot_id,
            request.cursor.as_deref(),
            request.limit.unwrap_or(100),
        )
        .map(Json)
        .map_err(failure)
}
