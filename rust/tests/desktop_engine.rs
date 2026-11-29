//! Contracts used by the portable knowledge service, through the real engine.

use std::path::Path;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use ragrep::{
    config::{Config, IndexConfig},
    embed::{self, Embedder},
    ingest::{plugin, records},
    serve::{self, auth, AppState},
};
use serde_json::{json, Value};
use tower::ServiceExt;

struct Counted {
    inner: embed::hash::Embedder,
    calls: Arc<AtomicUsize>,
}

impl Embedder for Counted {
    fn provider(&self) -> &str {
        self.inner.provider()
    }
    fn model(&self) -> &str {
        self.inner.model()
    }
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn embed_query(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.embed_query(text)
    }
    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        self.inner.embed_documents(texts, batch_size, checkpoint)
    }
}

fn fixture(root: &Path) -> (Arc<AppState>, Arc<AtomicUsize>) {
    let mut config = Config::default();
    config.data.raw_dir = root.join("raw").display().to_string();
    config.data.index_dir = root.join("index").display().to_string();
    config.embedding.provider = "hash".into();
    config.embedding.model_name = "desktop-tests".into();
    config.reranker.provider = "invalid-unless-bypassed".into();
    config.indexes = vec![IndexConfig {
        id: "personal".into(),
        connector: "document".into(),
        metadata_indexes: vec!["source_id".into(), "topic".into()],
    }];
    let calls = Arc::new(AtomicUsize::new(0));
    let state = AppState::with_embedder(
        config,
        Box::new(Counted {
            inner: embed::hash::Embedder::new("desktop-tests"),
            calls: calls.clone(),
        }),
    )
    .unwrap();
    let target = state.engine.registry().target("personal").unwrap();
    records::apply(&state.engine.config().raw_dir(), &target, vec![
        json!({"id":"alpha:1","title":"A very long title ".repeat(10),"content":"needle needle needle","metadata":{"source_id":"alpha","topic":"shared"}}),
        json!({"id":"alpha:2","title":"Other","content":"needle needle","metadata":{"source_id":"alpha","topic":"shared"}}),
        json!({"id":"beta:1","title":"Selected","content":"needle in a selected source","metadata":{"source_id":"beta","topic":"shared"}}),
    ], vec![]).unwrap();
    state.enqueue_publish("personal");
    state.publish_dirty_once().unwrap();
    (Arc::new(state), calls)
}

async fn request(
    state: &Arc<AppState>,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(path);
    let body = if let Some(value) = body {
        request = request.header("content-type", "application/json");
        Body::from(value.to_string())
    } else {
        Body::empty()
    };
    let response = serve::router(state.clone(), auth::Policy::Open)
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1_000_000).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn source_union_is_applied_before_top_k_and_lexical_never_embeds() {
    let root = tempfile::tempdir().unwrap();
    let (state, calls) = fixture(root.path());
    let (status, result) = request(&state, "POST", "/search", Some(json!({"q":"needle","mode":"lexical","n":1,"source_ids":["beta"],"filter":"topic=shared","metadata":true,"total_matches":true}))).await;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(result["results"][0]["record_id"], "beta:1");
    assert_eq!(result["total_matches"], 1);
    assert!(result["results"][0].get("bm25").is_some());
    assert!(result.get("degraded").is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let (_, union) = request(
        &state,
        "POST",
        "/search",
        Some(json!({"q":"needle","mode":"lexical","n":10,"source_ids":["alpha","beta"]})),
    )
    .await;
    assert_eq!(union["results"].as_array().unwrap().len(), 3);
    let (_, empty) = request(
        &state,
        "POST",
        "/search",
        Some(json!({"q":"needle","mode":"hybrid","source_ids":[],"total_matches":true})),
    )
    .await;
    assert_eq!(empty["results"], json!([]));
    assert_eq!(empty["total_matches"], 0);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn source_scope_and_rerank_override_bind_pagination() {
    let root = tempfile::tempdir().unwrap();
    let (state, _) = fixture(root.path());
    let (_, first) = request(
        &state,
        "POST",
        "/search",
        Some(json!({"q":"needle","mode":"lexical","n":1,"source_ids":["alpha","beta"]})),
    )
    .await;
    let cursor = first["next_cursor"].as_str().unwrap();
    let (status, _) = request(
        &state,
        "POST",
        "/search",
        Some(json!({"q":"needle","mode":"lexical","n":1,"source_ids":["beta"],"cursor":cursor})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, result) = request(
        &state,
        "POST",
        "/search",
        Some(json!({"q":"needle","mode":"hybrid","rerank":false,"source_ids":["beta"]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{result}");
    assert_eq!(result["results"][0]["record_id"], "beta:1");
}

#[tokio::test]
async fn published_projection_excludes_pending_raw_and_rejects_stale_generation() {
    let root = tempfile::tempdir().unwrap();
    let (state, _) = fixture(root.path());
    let (status, first) = request(
        &state,
        "GET",
        "/knowledge/published-records/personal?source_id=alpha&limit=1",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert!(first["records"][0]["title"].as_str().unwrap().len() > 80);
    assert!(first["records"][0]["metadata"].get("chunk_idx").is_none());
    assert_eq!(
        first["records"][0]["content_hash"].as_str().unwrap().len(),
        64
    );
    let cursor = first["next_cursor"].as_str().unwrap();
    let target = state.engine.registry().target("personal").unwrap();
    records::upsert(
        &state.engine.config().raw_dir(),
        &target,
        "alpha:3",
        json!({"content":"Pending needle","metadata":{"source_id":"alpha"}}),
    )
    .unwrap();
    let (_, pending) = request(
        &state,
        "GET",
        "/knowledge/published-records/personal?source_id=alpha&limit=100",
        None,
    )
    .await;
    assert_eq!(pending["records"].as_array().unwrap().len(), 2);
    let path =
        format!("/knowledge/published-records/personal?source_id=alpha&limit=1&cursor={cursor}");
    assert_eq!(request(&state, "GET", &path, None).await.0, StatusCode::OK);
    state.enqueue_publish("personal");
    state.publish_dirty_once().unwrap();
    assert_eq!(
        request(&state, "GET", &path, None).await.0,
        StatusCode::GONE
    );
}

#[tokio::test]
async fn suspended_raw_snapshot_is_immutable_and_preserves_archives() {
    let root = tempfile::tempdir().unwrap();
    let (state, _) = fixture(root.path());
    let plugin_dir = root.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    std::fs::write(plugin_dir.join("main"), "fixture").unwrap();
    std::fs::write(plugin_dir.join("plugin.json"), json!({"id":"fixture","version":"1","protocolVersion":1,"kind":"ragrep-source","runtime":"native","entrypoint":"main","capabilities":["sync"]}).to_string()).unwrap();
    state
        .sources
        .configure(
            &state,
            "alpha",
            ragrep::source::Configure {
                plugin_path: plugin_dir,
                index_id: "personal".into(),
                enabled: false,
                config: json!({}),
                sync_interval_ms: 60_000,
                credential_ref: None,
            },
        )
        .unwrap();
    let snapshot = ragrep::source::Host::suspend(state.clone(), "alpha".into(), 1)
        .await
        .unwrap();
    assert_eq!(snapshot["count"], 2);
    assert!(!state.sources.get("alpha").unwrap().enabled);
    let target = state.engine.registry().target("personal").unwrap();
    records::apply(
        &state.engine.config().raw_dir(),
        &target,
        vec![],
        vec!["alpha:2".into()],
    )
    .unwrap();
    let next = state
        .sources
        .export_snapshot(
            "alpha",
            snapshot["snapshot_id"].as_str().unwrap(),
            snapshot["next_cursor"].as_str(),
            100,
        )
        .unwrap();
    assert_eq!(next["records"][0]["id"], "alpha:2");
    assert_eq!(
        records::list(
            &state.engine.config().raw_dir(),
            &target,
            &plugin::ListFilter::default()
        )
        .unwrap()
        .0
        .len(),
        2
    );
    assert!(state
        .sources
        .export_snapshot("beta", snapshot["snapshot_id"].as_str().unwrap(), None, 100)
        .is_err());
}

#[tokio::test]
async fn rerank_validates_before_loading_a_model() {
    let root = tempfile::tempdir().unwrap();
    let (state, _) = fixture(root.path());
    let (status, _) = request(&state, "POST", "/rerank", Some(json!({"query":"needle","documents":[{"id":"same","text":"a"},{"id":"same","text":"b"}]}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}
