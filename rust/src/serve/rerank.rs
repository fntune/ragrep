//! Local-only final reranking. No provider credentials or cloud fallback.

use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

use axum::{extract::State, http::StatusCode, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use super::AppState;

#[derive(Deserialize)]
pub struct Document {
    id: String,
    text: String,
}

#[derive(Deserialize)]
pub struct Request {
    query: String,
    documents: Vec<Document>,
    top_k: Option<usize>,
}

type Error = (StatusCode, Json<Value>);

pub async fn handle(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<Request>,
) -> Result<Json<Value>, Error> {
    let invalid = || {
        (
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error":"invalid rerank request: require a query, 1-64 unique documents, and a valid top_k"}),
            ),
        )
    };
    let top_k = request.top_k.unwrap_or(request.documents.len());
    let mut ids = HashSet::new();
    if request.query.trim().is_empty()
        || request.query.len() > 4096
        || request.documents.is_empty()
        || request.documents.len() > 64
        || top_k == 0
        || top_k > request.documents.len()
        || request.documents.iter().any(|doc| {
            doc.id.is_empty()
                || doc.id.len() > 2048
                || doc.text.len() > 65_536
                || !ids.insert(&doc.id)
        })
    {
        return Err(invalid());
    }
    static SLOTS: OnceLock<Arc<Semaphore>> = OnceLock::new();
    let slot = SLOTS
        .get_or_init(|| Arc::new(Semaphore::new(2)))
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error":"local reranker busy","code":"busy"})),
            )
        })?;
    let result = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let texts: Vec<&str> = request
            .documents
            .iter()
            .map(|doc| doc.text.as_str())
            .collect();
        let ranked = crate::query::rerank::local::rerank(
            crate::query::rerank::local::MODEL,
            &request.query,
            &texts,
            top_k,
        )?;
        Ok::<_, anyhow::Error>(
            ranked
                .into_iter()
                .map(|item| json!({"id":request.documents[item.index].id,"score":item.score}))
                .collect::<Vec<_>>(),
        )
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error":"local reranker worker failed"})),
        )
    })?;
    match result {
        Ok(results) => Ok(Json(
            json!({"results":results,"model":crate::query::rerank::local::MODEL}),
        )),
        Err(_) => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(
                json!({"error":"local reranker unavailable; install the local-embeddings build and model","code":"setup_required","degraded":"rerank_unavailable"}),
            ),
        )),
    }
}
