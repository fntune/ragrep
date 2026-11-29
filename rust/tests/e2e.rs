//! End-to-end pipeline tests.
//!
//! Two flavors, both exercised through the public API as an integration binary:
//! - search / cursor / reload tests publish a generation directly via
//!   `store::save_generation` (fast, no embedder) and then drive the HTTP
//!   router — they verify the serve-side contract in isolation.
//! - ingest tests drive the REAL pipeline end to end: `records::upsert` →
//!   `pipeline::run` (normalize → chunk → embed → store) → `AppState::load` →
//!   HTTP search, using the keyless `hash` embedder so they run offline. These
//!   guard the public `ragrep ingest` path that `save_generation` shortcuts past.
//!
//! Out of scope here: subprocess-driven CLI/server tests (see `tests/cli.rs`)
//! and load benchmarks (see `tests/perf/load/README.md`).

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use ragrep::config::{Config, IndexConfig};
use ragrep::embed::Embedder;
use ragrep::index::manifest::EmbedderManifest;
use ragrep::index::{bm25::Bm25, store};
use ragrep::ingest::plugin::{self, IndexRegistry, Target};
use ragrep::ingest::{pipeline, records};
use ragrep::models::{Chunk, MetaValue};
use ragrep::serve::{self, auth, AppState};
use serde_json::json;
use tower::ServiceExt;

struct StaticEmbedder;

impl Embedder for StaticEmbedder {
    fn provider(&self) -> &str {
        "static"
    }
    fn model(&self) -> &str {
        "static-2"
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
        _batch: usize,
        _ckpt: Option<&std::path::Path>,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
    }
}

fn chunk(id: &str, index_id: &str, content: &str) -> Chunk {
    Chunk {
        id: id.into(),
        doc_id: id.into(),
        content: content.into(),
        title: id.into(),
        index_id: index_id.into(),
        record_id: id.into(),
        metadata: BTreeMap::new(),
        asset: None,
    }
}

fn publish_corpus(dir: &std::path::Path, chunks: &[Chunk], kind: store::IndexKind) {
    let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
    let embs: Vec<Vec<f32>> = chunks.iter().map(|_| vec![1.0_f32, 0.0]).collect();
    store::save_generation(
        dir,
        chunks,
        &bm25,
        &embs,
        &EmbedderManifest::new("static", "static-2", 2),
        kind,
    )
    .unwrap();
}

fn app_with_corpus(chunks: &[Chunk], kind: store::IndexKind) -> (Arc<AppState>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    publish_corpus(dir.path(), chunks, kind);
    let mut cfg = Config::default();
    cfg.data.index_dir = dir.path().display().to_string();
    let state = AppState::with_embedder(cfg, Box::new(StaticEmbedder)).unwrap();
    (Arc::new(state), dir)
}

async fn http_get(app: axum::Router, uri: &str) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, json)
}

#[tokio::test]
async fn flat_corpus_end_to_end_search_and_reload() {
    let corpus: Vec<Chunk> = (0..6)
        .map(|i| {
            chunk(
                &format!("freshdesk:default:doc:{i:02}"),
                "freshdesk",
                "alpha",
            )
        })
        .collect();
    let (state, dir) = app_with_corpus(&corpus, store::IndexKind::Flat);
    let app = serve::router(state.clone(), auth::Policy::Open);

    let (status, ready) = http_get(app.clone(), "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ready["chunks"], 6);
    let initial_gen = ready["generation"]
        .as_str()
        .expect("generation id present")
        .to_string();

    let (status, search) =
        http_get(app.clone(), "/search?q=alpha&mode=grep&n=3&scores=false").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(search["mode"], "grep");
    assert!(search["results"].as_array().unwrap().len() <= 3);
    assert_eq!(search["total_matches"], 6);

    let (status, search_no_total) = http_get(
        app.clone(),
        "/search?q=alpha&mode=grep&n=3&scores=false&total_matches=false",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(search_no_total.get("total_matches").is_none());
    assert_eq!(search_no_total["has_more"], true);

    std::thread::sleep(std::time::Duration::from_millis(2));
    let next: Vec<Chunk> = (0..2)
        .map(|i| chunk(&format!("youtube:default:vid:{i}"), "youtube", "beta"))
        .collect();
    publish_corpus(dir.path(), &next, store::IndexKind::Flat);
    let _ = state.engine.reload().unwrap();

    let (_, ready2) = http_get(app, "/ready").await;
    assert_eq!(ready2["chunks"], 2);
    assert_ne!(ready2["generation"].as_str().unwrap(), initial_gen);
}

#[tokio::test]
async fn hnsw_corpus_returns_top_hits() {
    // HNSW with 4 chunks. All embeddings identical → all share rank-1 score,
    // and the trait contract preserves the stable secondary ordering.
    let corpus: Vec<Chunk> = (0..4)
        .map(|i| chunk(&format!("freshdesk:default:doc:{i}"), "freshdesk", "alpha"))
        .collect();
    let (state, _dir) = app_with_corpus(&corpus, store::IndexKind::Hnsw);
    let app = serve::router(state, auth::Policy::Open);

    let (status, body) = http_get(
        app,
        "/search?q=any&mode=semantic&n=3&scores=false&total_matches=true",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let results = body["results"].as_array().unwrap();
    assert!(!results.is_empty());
    assert_eq!(body["total_matches"], 4);
}

#[tokio::test]
async fn search_pagination_cursor_round_trip() {
    let corpus: Vec<Chunk> = (0..5)
        .map(|i| {
            chunk(
                &format!("freshdesk:default:doc:{i:02}"),
                "freshdesk",
                "alpha",
            )
        })
        .collect();
    let (state, _dir) = app_with_corpus(&corpus, store::IndexKind::Flat);
    let app = serve::router(state, auth::Policy::Open);

    let (_, page1) = http_get(app.clone(), "/search?q=any&mode=semantic&n=2&scores=false").await;
    assert_eq!(page1["has_more"], true);
    let cursor = page1["next_cursor"].as_str().expect("cursor on page 1");

    let (_, page2) = http_get(
        app,
        &format!("/search?q=any&mode=semantic&n=2&scores=false&cursor={cursor}"),
    )
    .await;
    let ids1: Vec<&str> = page1["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    let ids2: Vec<&str> = page2["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    for id in &ids2 {
        assert!(!ids1.contains(id), "page 2 reused page 1 id {id}");
    }
}

#[tokio::test]
async fn grep_caps_page_at_max_n_and_does_not_advertise_unreachable_pages() {
    let corpus: Vec<Chunk> = (0..210)
        .map(|i| {
            chunk(
                &format!("freshdesk:default:doc:{i:03}"),
                "freshdesk",
                "alpha",
            )
        })
        .collect();
    let (state, _dir) = app_with_corpus(&corpus, store::IndexKind::Flat);
    let app = serve::router(state, auth::Policy::Open);

    let (status, body) = http_get(app, "/search?q=alpha&mode=grep&n=200&scores=false").await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["results"].as_array().unwrap().len(), 200);
    assert_eq!(body["total_matches"], 210);
    assert_eq!(body["has_more"], false);
    assert!(body["next_cursor"].is_null());
}

#[tokio::test]
async fn cursor_pages_equal_score_hits_by_retrieval_order() {
    let corpus = vec![
        chunk("z", "freshdesk", "alpha"),
        chunk("a", "freshdesk", "alpha"),
        chunk("m", "freshdesk", "alpha"),
    ];
    let (state, _dir) = app_with_corpus(&corpus, store::IndexKind::Flat);
    let app = serve::router(state, auth::Policy::Open);

    let (_, page1) = http_get(app.clone(), "/search?q=any&mode=semantic&n=1&scores=false").await;
    let cursor1 = page1["next_cursor"].as_str().expect("cursor on page 1");
    let (_, page2) = http_get(
        app.clone(),
        &format!("/search?q=any&mode=semantic&n=1&scores=false&cursor={cursor1}"),
    )
    .await;
    let cursor2 = page2["next_cursor"].as_str().expect("cursor on page 2");
    let (_, page3) = http_get(
        app,
        &format!("/search?q=any&mode=semantic&n=1&scores=false&cursor={cursor2}"),
    )
    .await;

    let ids = [&page1, &page2, &page3]
        .into_iter()
        .map(|page| page["results"][0]["id"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(ids, vec!["z", "a", "m"]);
    assert_eq!(page3["has_more"], false);
    assert!(page3.get("next_cursor").is_none());
}

/// Config with two freshdesk-connector indexes rooted at `tmp`, using the
/// keyless `hash` embedder so `pipeline::run` embeds with no network or key.
fn ingest_config(tmp: &std::path::Path) -> Config {
    let mut cfg = Config::default();
    cfg.data.raw_dir = tmp.join("raw").display().to_string();
    cfg.data.index_dir = tmp.join("index").display().to_string();
    cfg.embedding.provider = "hash".into();
    cfg.embedding.model_name = "smoke".into();
    cfg.indexes = vec![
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
    ];
    cfg
}

/// Run the real `ragrep ingest` pipeline over the raw records with the
/// configured embedder.
fn ingest(
    cfg: &Config,
    registry: &IndexRegistry,
    force: bool,
    index: Option<&str>,
) -> Result<ragrep::models::IngestStats> {
    let embedder = ragrep::embed::make_configured(&cfg.embedding)?;
    let raw_dir = cfg.raw_dir();
    pipeline::run(
        pipeline::Input {
            cfg,
            registry,
            embedder: Some(embedder.as_ref()),
            source: &records::Jsonl(&raw_dir),
            index,
            force,
            mark: None,
        },
        &|_| {},
    )
    .map(|output| output.stats)
}

/// Seed one freshdesk article into `index_id`'s raw store via the public write API.
fn seed(cfg: &Config, index_id: &str, id: &str, title: &str, content: &str) {
    let target = Target::new(&plugin::freshdesk::PLUGIN, index_id).unwrap();
    records::upsert(
        &cfg.raw_dir(),
        &target,
        id,
        json!({"title": title, "content": content, "status": 2}),
    )
    .unwrap();
}

fn result_ids(body: &serde_json::Value) -> Vec<String> {
    body["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test]
async fn real_ingest_pipeline_publishes_searchable_chunks() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ingest_config(tmp.path());
    let registry = IndexRegistry::from_config(&cfg.indexes).unwrap();
    seed(
        &cfg,
        "help-articles",
        "1",
        "Profile verification",
        "Complete profile verification by confirming your email address.",
    );
    seed(
        &cfg,
        "help-articles",
        "2",
        "Upload limits",
        "Maximum upload size and per-day limit details.",
    );

    let stats = ingest(&cfg, &registry, false, None).unwrap();
    assert_eq!(stats.documents, 2, "both seeded articles normalized");
    assert!(stats.chunks >= 2, "at least one chunk per article");

    let state = Arc::new(AppState::load(cfg).unwrap());
    let app = serve::router(state, auth::Policy::Open);

    let (status, body) = http_get(app.clone(), "/search?q=upload&mode=grep&n=5&scores=false").await;
    assert_eq!(status, StatusCode::OK);
    let ids = result_ids(&body);
    assert!(
        ids.iter().any(|id| id.contains("help-articles")),
        "grep found an ingested article: {ids:?}"
    );

    let (status, body) = http_get(
        app,
        "/search?q=maximum%20upload%20size&mode=semantic&n=3&scores=false",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !result_ids(&body).is_empty(),
        "semantic search returns hits via the hash embedder"
    );
}

#[tokio::test]
async fn scoped_reingest_preserves_other_indexes_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ingest_config(tmp.path());
    let registry = IndexRegistry::from_config(&cfg.indexes).unwrap();
    seed(
        &cfg,
        "help-articles",
        "1",
        "Profile",
        "identity verification flow",
    );
    seed(
        &cfg,
        "help-offers",
        "100",
        "Welcome offer",
        "welcome bonus promotion details",
    );

    ingest(&cfg, &registry, false, None).unwrap();
    seed(
        &cfg,
        "help-articles",
        "2",
        "2FA",
        "enable two factor authentication",
    );
    ingest(&cfg, &registry, false, Some("help-articles")).unwrap();

    let state = Arc::new(AppState::load(cfg).unwrap());
    let app = serve::router(state, auth::Policy::Open);

    let (status, body) = http_get(
        app.clone(),
        "/search?q=bonus%20promotion&mode=grep&n=5&scores=false",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        result_ids(&body)
            .iter()
            .any(|id| id.contains("help-offers")),
        "offers survived a scoped re-ingest of a different index: {:?}",
        result_ids(&body)
    );

    let (_, body) = http_get(app, "/search?q=two%20factor&mode=grep&n=5&scores=false").await;
    assert!(
        result_ids(&body)
            .iter()
            .any(|id| id.contains("help-articles")),
        "re-ingested article is present: {:?}",
        result_ids(&body)
    );
}

#[tokio::test]
async fn reingest_is_idempotent_across_cache_and_force() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ingest_config(tmp.path());
    let registry = IndexRegistry::from_config(&cfg.indexes).unwrap();
    seed(
        &cfg,
        "help-articles",
        "1",
        "Profile",
        "identity verification flow",
    );

    let first = ingest(&cfg, &registry, false, None).unwrap();
    let cached = ingest(&cfg, &registry, false, None).unwrap();
    let forced = ingest(&cfg, &registry, true, None).unwrap();
    assert_eq!(first.chunks, cached.chunks);
    assert_eq!(first.chunks, forced.chunks);

    let state = Arc::new(AppState::load(cfg).unwrap());
    let app = serve::router(state, auth::Policy::Open);
    let (status, body) = http_get(app, "/search?q=identity&mode=grep&n=5&scores=false").await;
    assert_eq!(status, StatusCode::OK);
    assert!(result_ids(&body)
        .iter()
        .any(|id| id.contains("help-articles")));
}

async fn http_post(
    app: axum::Router,
    uri: &str,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, json)
}

/// Await a deferred publish: if the write queued one, poll its readiness URL
/// until 200 (the background publisher landed the generation that includes it).
/// No-op for a write that queued nothing.
async fn await_publish(app: axum::Router, write_body: &serde_json::Value) {
    let Some(url) = write_body.get("readiness_url").and_then(|v| v.as_str()) else {
        return;
    };
    for _ in 0..250 {
        let (status, _) = http_get(app.clone(), url).await;
        if status == StatusCode::OK {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("readiness never reached 200 for {url}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn knowledge_record_write_path_is_searchable_then_deletable_over_http() {
    let tmp = tempfile::tempdir().unwrap();
    let state = Arc::new(AppState::load(ingest_config(tmp.path())).unwrap());
    let app = serve::router(Arc::clone(&state), auth::Policy::Open);
    tokio::spawn(Arc::clone(&state).run_publisher());

    let (status, body) = http_post(
        app.clone(),
        "/knowledge/records/help-articles",
        json!({"upsert":[{"id":"1","title":"Profile","content":"identity verification flow","status":2}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["changed"], true);
    assert_eq!(body["upserted"], 1);
    assert_eq!(body["total_records"], 1);
    assert_eq!(body["pending"], true);
    assert_eq!(body["refreshed"], false);

    await_publish(app.clone(), &body).await;
    let (_, found) = http_get(app.clone(), "/search?q=identity&mode=grep&n=5&scores=false").await;
    assert!(
        result_ids(&found)
            .iter()
            .any(|id| id.contains("help-articles")),
        "upserted record is searchable after publish: {:?}",
        result_ids(&found)
    );

    let (status, del) = http_post(
        app.clone(),
        "/knowledge/records/help-articles",
        json!({"delete":["1"]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del["deleted"], 1);
    assert_eq!(del["total_records"], 0);

    await_publish(app.clone(), &del).await;
    let (_, gone) = http_get(app, "/search?q=identity&mode=grep&n=5&scores=false").await;
    assert!(
        result_ids(&gone).is_empty(),
        "deleted record is gone after publish: {:?}",
        result_ids(&gone)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn record_writes_isolate_across_indexes_over_http() {
    let tmp = tempfile::tempdir().unwrap();
    let state = Arc::new(AppState::load(ingest_config(tmp.path())).unwrap());
    let app = serve::router(Arc::clone(&state), auth::Policy::Open);
    tokio::spawn(Arc::clone(&state).run_publisher());

    let (_, a) = http_post(
        app.clone(),
        "/knowledge/records/help-articles",
        json!({"upsert":[{"id":"1","title":"Profile","content":"identity verification","status":2}]}),
    )
    .await;
    let (_, o) = http_post(
        app.clone(),
        "/knowledge/records/help-offers",
        json!({"upsert":[{"id":"100","title":"Offer","content":"welcome bonus promotion","status":2}]}),
    )
    .await;
    await_publish(app.clone(), &a).await;
    await_publish(app.clone(), &o).await;

    let (_, arts) = http_get(app.clone(), "/search?q=identity&mode=grep&n=5&scores=false").await;
    assert!(
        result_ids(&arts)
            .iter()
            .any(|id| id.contains("help-articles")),
        "articles survived the later offers write: {:?}",
        result_ids(&arts)
    );
    let (_, offers) = http_get(app, "/search?q=bonus&mode=grep&n=5&scores=false").await;
    assert!(
        result_ids(&offers)
            .iter()
            .any(|id| id.contains("help-offers")),
        "offers present: {:?}",
        result_ids(&offers)
    );
}

#[tokio::test]
async fn search_filter_and_date_window_apply_over_http() {
    fn meta(pairs: Vec<(&str, MetaValue)>) -> BTreeMap<String, MetaValue> {
        pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }
    fn mchunk(id: &str, metadata: BTreeMap<String, MetaValue>) -> Chunk {
        Chunk {
            id: id.into(),
            doc_id: id.into(),
            content: "alpha".into(),
            title: id.into(),
            index_id: "help-articles".into(),
            record_id: id.into(),
            metadata,
            asset: None,
        }
    }

    let corpus = vec![
        mchunk(
            "hit",
            meta(vec![
                ("portal_id", MetaValue::Str("800".into())),
                ("status", MetaValue::Int(2)),
                ("date", MetaValue::Str("2025-06-01".into())),
            ]),
        ),
        mchunk(
            "longer-portal",
            meta(vec![
                ("portal_id", MetaValue::Str("8000".into())),
                ("status", MetaValue::Int(20)),
                ("date", MetaValue::Str("2024-06-01".into())),
            ]),
        ),
        mchunk(
            "connector-keys",
            meta(vec![
                ("status", MetaValue::Int(2)),
                ("updated_at", MetaValue::Str("2026-03-03T00:00:00Z".into())),
            ]),
        ),
    ];
    let (state, _dir) = app_with_corpus(&corpus, store::IndexKind::Flat);
    let app = serve::router(state, auth::Policy::Open);

    let (_, body) = http_get(
        app.clone(),
        "/search?q=alpha&mode=grep&filter=portal_id=800&n=10&scores=false",
    )
    .await;
    assert_eq!(
        result_ids(&body),
        vec!["hit".to_string()],
        "exact portal_id match only"
    );

    let (_, body) = http_get(
        app.clone(),
        "/search?q=alpha&mode=grep&filter=status=2&n=10&scores=false",
    )
    .await;
    let mut ids = result_ids(&body);
    ids.sort();
    assert_eq!(
        ids,
        vec!["connector-keys".to_string(), "hit".to_string()],
        "status=2 excludes status=20"
    );

    let (_, body) = http_get(
        app.clone(),
        "/search?q=alpha&mode=grep&after=2025-01-01&before=2025-12-31&n=10&scores=false",
    )
    .await;
    assert_eq!(
        result_ids(&body),
        vec!["hit".to_string()],
        "date-key window"
    );

    let (_, body) = http_get(
        app,
        "/search?q=alpha&mode=grep&after=2026-01-01&before=2026-12-31&n=10&scores=false",
    )
    .await;
    assert_eq!(
        result_ids(&body),
        vec!["connector-keys".to_string()],
        "updated_at connector-key window"
    );
}
