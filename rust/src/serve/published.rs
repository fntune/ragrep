//! A published, record-level projection for consumers such as Spotlight.
//!
//! Raw records can be ahead of the serving generation. This endpoint only
//! projects the immutable runtime captured at the start of the request.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::AppState;
use crate::index::chunks;
use crate::models::{Asset, MetaValue};

type Error = (StatusCode, Json<Value>);

#[derive(Default, Deserialize)]
pub struct Request {
    pub source_id: Option<String>,
    pub limit: Option<usize>,
    pub cursor: Option<String>,
}

#[derive(Serialize)]
pub struct Record {
    pub id: String,
    pub title: String,
    pub searchable_text: String,
    pub metadata: BTreeMap<String, MetaValue>,
    /// The images of the record's image segments, in segment order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<Asset>,
    pub content_hash: String,
}

#[derive(Serialize, Deserialize)]
struct Cursor {
    generation_id: Option<String>,
    index_id: String,
    source_id: Option<String>,
    after: String,
}

fn error(code: StatusCode, message: &str) -> Error {
    (code, Json(json!({"error":message})))
}

pub async fn list(
    State(state): State<Arc<AppState>>,
    scope: Option<axum::Extension<super::auth::TenantScope>>,
    Path(index_id): Path<String>,
    Query(request): Query<Request>,
) -> Result<Json<Value>, Error> {
    super::auth::authorize_index(scope.as_ref().map(|s| &s.0), &index_id)
        .map_err(|_| error(StatusCode::FORBIDDEN, "index not permitted"))?;
    state
        .engine
        .registry()
        .target(&index_id)
        .map_err(|_| error(StatusCode::BAD_REQUEST, "unknown index"))?;
    if request
        .source_id
        .as_deref()
        .is_some_and(|id| crate::ingest::plugin::validate_index_id(id).is_err())
    {
        return Err(error(StatusCode::BAD_REQUEST, "invalid source_id"));
    }
    let runtime = state
        .engine
        .runtime()
        .map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "runtime unavailable"))?;
    let generation_id = runtime
        .manifest
        .as_ref()
        .map(|manifest| manifest.generation_id.clone());
    let cursor = request
        .cursor
        .as_deref()
        .map(|encoded| {
            if encoded.len() > 8192 {
                return Err(error(StatusCode::BAD_REQUEST, "invalid cursor"));
            }
            let bytes = URL_SAFE_NO_PAD
                .decode(encoded)
                .map_err(|_| error(StatusCode::BAD_REQUEST, "invalid cursor"))?;
            serde_json::from_slice::<Cursor>(&bytes)
                .map_err(|_| error(StatusCode::BAD_REQUEST, "invalid cursor"))
        })
        .transpose()?;
    if let Some(cursor) = &cursor {
        if cursor.index_id != index_id || cursor.source_id != request.source_id {
            return Err(error(StatusCode::BAD_REQUEST, "cursor scope mismatch"));
        }
        if cursor.generation_id != generation_id {
            return Err(error(
                StatusCode::GONE,
                "published generation changed; restart snapshot",
            ));
        }
    }
    let limit = request.limit.unwrap_or(100).clamp(1, 1000);
    let after = cursor.as_ref().map(|cursor| cursor.after.as_str());
    let mut grouped = BTreeMap::<&str, Vec<chunks::Ref<'_>>>::new();
    for chunk in runtime.chunks.iter() {
        if chunk.index_id != index_id || after.is_some_and(|id| chunk.record_id <= id) {
            continue;
        }
        if let Some(source) = &request.source_id {
            if !matches!(chunk.metadata.get("source_id"), Some(chunks::Value::Str(id)) if id == source)
            {
                continue;
            }
        }
        grouped.entry(chunk.record_id).or_default().push(chunk);
    }
    let has_more = grouped.len() > limit;
    let mut records = Vec::new();
    for (id, mut chunks) in grouped.into_iter().take(limit) {
        chunks.sort_by_key(|chunk| match chunk.metadata.get("chunk_idx") {
            Some(chunks::Value::Int(i)) => i,
            _ => 0,
        });
        let title = chunks[0].title.to_string();
        let mut metadata = chunks[0].metadata.to_map();
        metadata.remove("chunk_idx");
        let searchable_text = chunks
            .iter()
            .filter(|chunk| chunk.asset.is_none())
            .map(|chunk| chunk.content)
            .collect::<Vec<_>>()
            .join("\n\n");
        let assets: Vec<Asset> = chunks
            .iter()
            .filter_map(|chunk| chunk.asset.map(Asset::from))
            .collect();
        let mut digest = Sha256::new();
        digest.update(title.as_bytes());
        digest.update([0]);
        digest.update(searchable_text.as_bytes());
        digest.update(serde_json::to_vec(&metadata).unwrap_or_default());
        if !assets.is_empty() {
            digest.update(serde_json::to_vec(&assets).unwrap_or_default());
        }
        records.push(Record {
            id: id.into(),
            title,
            searchable_text,
            metadata,
            assets,
            content_hash: format!("{:x}", digest.finalize()),
        });
    }
    let next_cursor = if has_more {
        records.last().map(|last| {
            URL_SAFE_NO_PAD.encode(
                serde_json::to_vec(&Cursor {
                    generation_id: generation_id.clone(),
                    index_id: index_id.clone(),
                    source_id: request.source_id,
                    after: last.id.clone(),
                })
                .expect("cursor serialization"),
            )
        })
    } else {
        None
    };
    Ok(Json(
        json!({"generation_id":generation_id,"index_id":index_id,"records":records,"next_cursor":next_cursor}),
    ))
}
