use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use ragrep::config::{Config, IndexConfig};
use ragrep::ingest::{plugin, records};
use ragrep::serve::{self, auth, AppState};
use ragrep::source::{Configure, Host};
use serde_json::{json, Value};
use tower::ServiceExt;

fn config(root: &Path) -> Config {
    let mut cfg = Config::default();
    cfg.data.raw_dir = root.join("raw").display().to_string();
    cfg.data.index_dir = root.join("index").display().to_string();
    cfg.embedding.provider = "hash".into();
    cfg.embedding.model_name = "test-hash".into();
    cfg.reranker.provider = "none".into();
    cfg.indexes = vec![IndexConfig {
        id: "documents".into(),
        connector: "document".into(),
        metadata_indexes: vec!["source_id".into()],
    }];
    cfg
}

#[cfg(unix)]
fn fixture(root: &Path, pages: &[Value]) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = root.join("plugin");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("plugin.json"), serde_json::to_vec(&json!({"id":"fixture","version":"1.0.0","protocolVersion":1,"kind":"ragrep-source","runtime":"native","entrypoint":"run.sh","configSchema":{"type":"object"},"capabilities":["sync"]})).unwrap()).unwrap();
    let mut script = String::from("#!/bin/sh\ni=0\np=0\nwhile IFS= read -r line; do\ni=$((i+1))\ncase \"$line\" in\n*'\"method\":\"initialize\"'*) result='{\"protocolVersion\":1,\"capabilities\":[\"sync\"]}' ;;\n*'\"method\":\"sync\"'*) p=$((p+1)); case $p in\n");
    for (i, page) in pages.iter().enumerate() {
        let json = page.to_string().replace('\'', "'\\''");
        script.push_str(&format!("{}) result='{}' ;;\n", i + 1, json));
    }
    script.push_str("*) result='{\"records\":[],\"deletedIds\":[],\"checkpoint\":null,\"complete\":true}' ;;\nesac ;;\n*) result='{}' ;;\nesac\nprintf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":%s}\\n' \"$i\" \"$result\"\ncase \"$line\" in *'\"method\":\"shutdown\"'*) exit 0 ;; esac\ndone\n");
    fs::write(dir.join("run.sh"), script).unwrap();
    fs::set_permissions(dir.join("run.sh"), fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn settings(path: std::path::PathBuf) -> Configure {
    Configure {
        credential_ref: None,
        plugin_path: path,
        index_id: "documents".into(),
        enabled: true,
        config: json!({"apiKey":"fixture-secret"}),
        sync_interval_ms: 60_000,
    }
}

async fn wait_for(state: &AppState, id: &str, expected: &str) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let status = state.sources.get(id).unwrap();
            if status.state == expected {
                break;
            }
            assert_ne!(
                status.state,
                "failed",
                "{}",
                status.error.unwrap_or_default()
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn plugin_pages_publish_citations_and_reconcile_only_owned_records() {
    let dir = tempfile::tempdir().unwrap();
    let pages = [
        json!({"records":[{"id":"one","title":"First","content":"First talk","metadata":{"url":"https://example.test/one"}}],"deletedIds":[],"checkpoint":{"page":1},"complete":false,"progress":{"completed":1,"total":2}}),
        json!({"records":[{"id":"two","title":"Second","content":"Second talk","metadata":{}}],"deletedIds":[],"checkpoint":{"page":2},"complete":true,"progress":{"completed":2,"total":2},"discoveredIds":["one","two"]}),
    ];
    let path = fixture(dir.path(), &pages);
    let state = Arc::new(AppState::load(config(dir.path())).unwrap());
    let target = state.engine.registry().target("documents").unwrap();
    records::apply(
        &state.engine.config().raw_dir(),
        &target,
        vec![
            json!({"id":"talks:old","content":"Removed talk","metadata":{"source_id":"talks"}}),
            json!({"id":"local:keep","content":"Local upload","metadata":{"source_id":"local"}}),
        ],
        vec![],
    )
    .unwrap();
    state
        .sources
        .configure(&state, "talks", settings(path))
        .unwrap();
    let runner = tokio::spawn(Arc::clone(&state).run_publisher());
    wait_for(&state, "talks", "ready").await;
    let (all, _) = records::list(
        &state.engine.config().raw_dir(),
        &target,
        &plugin::ListFilter::default(),
    )
    .unwrap();
    assert_eq!(all.len(), 3);
    assert!(
        records::fetch(&state.engine.config().raw_dir(), &target, "talks:old")
            .unwrap()
            .is_none()
    );
    let record = records::fetch(&state.engine.config().raw_dir(), &target, "talks:one")
        .unwrap()
        .unwrap();
    assert_eq!(record["metadata"]["source_id"], "talks");
    assert_eq!(record["metadata"]["url"], "https://example.test/one");
    let statuses = serde_json::to_string(&state.sources.list().unwrap()).unwrap();
    assert!(!statuses.contains("fixture-secret"));
    assert_eq!(state.sources.get("talks").unwrap().records, 2);
    let progress = state.sources.get("talks").unwrap().progress.unwrap();
    assert_eq!(progress.completed, Some(2));
    assert_eq!(progress.total, Some(2));
    // The durable checkpoint retains the last scan count, but completed HTTP
    // status must not present that count as an active fetch operation.
    let response = serve::router(Arc::clone(&state), auth::Policy::Open)
        .oneshot(
            Request::builder()
                .uri("/knowledge/sources/talks")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["source"]["state"], "ready");
    assert!(response["source"]["progress"].is_null());
    state.sources.set_paused(true);
    assert!(state.sources.get("talks").unwrap().paused);
    assert_eq!(
        Host::load(&state.engine.config().raw_dir())
            .unwrap()
            .get("talks")
            .unwrap()
            .progress
            .unwrap()
            .completed,
        Some(2)
    );

    assert!(
        records::publication_token(&state.engine.config().raw_dir(), "documents")
            .unwrap()
            .is_none()
    );
    runner.abort();
}

#[test]
fn accepted_record_write_recovers_publication_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path());
    let state = AppState::load(cfg.clone()).unwrap();
    let target = state.engine.registry().target("documents").unwrap();
    records::upsert(
        &state.engine.config().raw_dir(),
        &target,
        "local:1",
        json!({"content":"Durable meeting fact","metadata":{"source_id":"local"}}),
    )
    .unwrap();
    drop(state);
    let recovered = AppState::load(cfg).unwrap();
    assert!(recovered
        .publish_pending_by_index()
        .iter()
        .any(|(_, pending)| *pending));
    recovered.publish_dirty_once().unwrap();
    assert!(recovered.engine.summary().unwrap().chunks > 0);
    assert!(
        records::publication_token(&recovered.engine.config().raw_dir(), "documents")
            .unwrap()
            .is_none()
    );
}

#[test]
fn publication_completion_does_not_erase_newer_pending_write() {
    let dir = tempfile::tempdir().unwrap();
    let state = AppState::load(config(dir.path())).unwrap();
    let target = state.engine.registry().target("documents").unwrap();
    records::upsert(
        &state.engine.config().raw_dir(),
        &target,
        "one",
        json!({"content":"First"}),
    )
    .unwrap();
    let old = records::publication_token_for_attempt(&state.engine.config().raw_dir(), "documents")
        .unwrap();
    records::upsert(
        &state.engine.config().raw_dir(),
        &target,
        "two",
        json!({"content":"Second"}),
    )
    .unwrap();
    records::complete_publication(
        &state.engine.config().raw_dir(),
        "documents",
        old.as_deref(),
    )
    .unwrap();
    assert!(
        records::publication_token(&state.engine.config().raw_dir(), "documents")
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn readiness_reports_durable_pending_writes_without_a_process_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path());
    let initial = AppState::load(cfg.clone()).unwrap();
    let target = initial.engine.registry().target("documents").unwrap();
    records::upsert(
        &initial.engine.config().raw_dir(),
        &target,
        "local:1",
        json!({"content":"Written before enqueue and process restart"}),
    )
    .unwrap();
    drop(initial);
    let recovered = Arc::new(AppState::load(cfg).unwrap());
    let app = serve::router(Arc::clone(&recovered), auth::Policy::Open);
    for expected_pending in [true, false] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/knowledge/readiness/documents?seq=0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let readiness: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(readiness["status"], "ready");
        assert_eq!(readiness["pending"], expected_pending);
        if expected_pending {
            let state = Arc::clone(&recovered);
            tokio::task::spawn_blocking(move || state.publish_dirty_once())
                .await
                .unwrap()
                .unwrap();
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn failed_publication_reports_sanitized_error_and_recovers_without_resync() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(
        dir.path(),
        &[
            json!({"records":[{"id":"one","content":"Ready to publish"}],"checkpoint":null,"complete":true}),
        ],
    );
    let state = Arc::new(AppState::load(config(dir.path())).unwrap());
    state
        .sources
        .configure(&state, "talks", settings(path))
        .unwrap();
    let runner = tokio::spawn(Host::run(Arc::clone(&state)));
    wait_for(&state, "talks", "indexing").await;
    let raw_path = state
        .engine
        .config()
        .raw_dir()
        .join("documents/records.jsonl");
    let valid = fs::read(&raw_path).unwrap();
    fs::write(
        &raw_path,
        "{\"id\":\"bad-private-value\",\"content\":\"\"}\n",
    )
    .unwrap();
    let publish =
        |state: Arc<AppState>| tokio::task::spawn_blocking(move || state.publish_dirty_once());
    publish(Arc::clone(&state)).await.unwrap().unwrap();
    wait_for(&state, "talks", "failed").await;
    assert_eq!(
        state.sources.get("talks").unwrap().error.as_deref(),
        Some("Index publication failed; retrying")
    );
    let response = serve::router(Arc::clone(&state), auth::Policy::Open)
        .oneshot(
            Request::builder()
                .uri("/knowledge/readiness/documents?seq=0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    let readiness: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(readiness["pending"], true);
    assert_eq!(readiness["error"], "Index publication failed; retrying");
    assert!(!String::from_utf8_lossy(&body).contains("bad-private-value"));
    fs::write(raw_path, valid).unwrap();
    publish(Arc::clone(&state)).await.unwrap().unwrap();
    // A pending publication retries directly; acquisition need not run again.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if state.sources.get("talks").unwrap().state == "ready" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    assert!(state.sources.get("talks").unwrap().error.is_none());
    assert!(state.publication_error("documents").is_none());
    runner.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn source_routes_require_bearer_and_do_not_return_configuration_secrets() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path(), &[]);
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(path.join("plugin.json")).unwrap()).unwrap();
    manifest["configSchema"] = json!({"type":"object","properties":{"pageSize":{"type":"integer"},"apiKey":{"type":"string","writeOnly":true}}});
    fs::write(path.join("plugin.json"), manifest.to_string()).unwrap();
    let state = Arc::new(AppState::load(config(dir.path())).unwrap());
    let app = serve::router(
        state,
        auth::Policy::Bearer {
            token: "test-token".into(),
        },
    );
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/knowledge/sources")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri("/knowledge/sources/talks")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&settings(path)).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    assert!(!String::from_utf8_lossy(&body).contains("fixture-secret"));
    for patch in [json!({"enabled":false}), json!({"config":{"pageSize":7}})] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("PUT")
                    .uri("/knowledge/sources/talks")
                    .header("authorization", "Bearer test-token")
                    .header("content-type", "application/json")
                    .body(Body::from(patch.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        assert!(!String::from_utf8_lossy(&body).contains("fixture-secret"));
        let status: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(status["source"]["enabled"], false);
    }
    let persisted: Value =
        serde_json::from_slice(&fs::read(dir.path().join("sources/state.json")).unwrap()).unwrap();
    assert_eq!(
        persisted["talks"]["settings"]["config"]["apiKey"],
        "fixture-secret"
    );
    assert_eq!(
        persisted["talks"]["status"]["configuration"]["config"]["pageSize"],
        7
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/knowledge/sources/pause")
                .header("authorization", "Bearer test-token")
                .header("content-type", "application/json")
                .body(Body::from("{\"paused\":true}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[cfg(unix)]
#[tokio::test]
async fn configuration_replacement_clears_omitted_and_null_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path(), &[]);
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(path.join("plugin.json")).unwrap()).unwrap();
    manifest["configSchema"] = json!({"type":"object","properties":{"pageSize":{"type":"integer"},"label":{"type":"string"}}});
    fs::write(path.join("plugin.json"), manifest.to_string()).unwrap();
    let state = Arc::new(AppState::load(config(dir.path())).unwrap());
    let app = serve::router(
        state,
        auth::Policy::Bearer {
            token: "test-token".into(),
        },
    );
    let put = |uri: &str, body: Value| {
        Request::builder()
            .method("PUT")
            .uri(uri)
            .header("authorization", "Bearer test-token")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let initial = json!({"pluginPath":path,"indexId":"documents","enabled":false,"config":{"pageSize":7,"label":"old"},"credentialRef":"old-key","syncIntervalMs":60_000});
    let response = app
        .clone()
        .oneshot(put("/knowledge/sources/talks/configuration", initial))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let replacement = json!({"pluginPath":path,"indexId":"documents","enabled":false,"config":{"pageSize":8},"credentialRef":null,"syncIntervalMs":60_000});
    let response = app
        .clone()
        .oneshot(put("/knowledge/sources/talks/configuration", replacement))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let persisted: Value =
        serde_json::from_slice(&fs::read(dir.path().join("sources/state.json")).unwrap()).unwrap();
    assert_eq!(
        persisted["talks"]["settings"]["config"],
        json!({"pageSize":8})
    );
    assert!(persisted["talks"]["settings"]
        .get("credentialRef")
        .is_none());
}

#[cfg(unix)]
#[test]
fn disabled_and_unsupported_sources_do_not_start() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path(), &[]);
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(path.join("plugin.json")).unwrap()).unwrap();
    manifest["capabilities"] = json!([]);
    fs::write(path.join("plugin.json"), manifest.to_string()).unwrap();
    let state = AppState::load(config(dir.path())).unwrap();
    let status = state
        .sources
        .configure(&state, "stub", settings(path))
        .unwrap();
    assert_eq!(status.state, "unsupported");
    assert!(state.sources.request_sync("stub").is_err());
}

#[test]
fn config_schema_rejects_missing_required_fields() {
    assert!(ragrep::source::process::validate_config(
        &json!({"type":"object","required":["url"]}),
        &json!({})
    )
    .is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn interrupted_scan_resumes_staged_pages_and_preserves_existing_records_until_complete() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path());
    let path = fixture(
        dir.path(),
        &[
            json!({"records":[{"id":"one","content":"First page"}],"checkpoint":{"page":1},"complete":false}),
            json!({"invalid":"this page fails validation"}),
        ],
    );
    let state = Arc::new(AppState::load(cfg.clone()).unwrap());
    let target = state.engine.registry().target("documents").unwrap();
    records::upsert(
        &state.engine.config().raw_dir(),
        &target,
        "talks:old",
        json!({"content":"Old indexed record","metadata":{"source_id":"talks"}}),
    )
    .unwrap();
    state
        .sources
        .configure(&state, "talks", settings(path))
        .unwrap();
    let runner = tokio::spawn(Arc::clone(&state).run_publisher());
    wait_for(&state, "talks", "failed").await;
    state.sources.set_paused(true);
    runner.abort();
    assert!(
        records::fetch(&state.engine.config().raw_dir(), &target, "talks:old")
            .unwrap()
            .is_some()
    );
    assert!(
        records::fetch(&state.engine.config().raw_dir(), &target, "talks:one")
            .unwrap()
            .is_none()
    );
    let persisted: Value =
        serde_json::from_slice(&fs::read(dir.path().join("sources/state.json")).unwrap()).unwrap();
    assert_eq!(persisted["talks"]["checkpoint"]["page"], 1);
    assert!(persisted["talks"]["staged"]["talks:one"].is_object());
    fixture(
        dir.path(),
        &[
            json!({"records":[{"id":"two","content":"Resumed page"}],"checkpoint":{"page":2},"complete":true,"discoveredIds":["one","two"]}),
        ],
    );
    let recovered = Arc::new(AppState::load(cfg).unwrap());
    recovered.sources.request_sync("talks").unwrap();
    let runner = tokio::spawn(Arc::clone(&recovered).run_publisher());
    wait_for(&recovered, "talks", "ready").await;
    assert_eq!(recovered.sources.get("talks").unwrap().records, 2);
    assert!(
        records::fetch(&recovered.engine.config().raw_dir(), &target, "talks:one")
            .unwrap()
            .is_some()
    );
    assert!(
        records::fetch(&recovered.engine.config().raw_dir(), &target, "talks:two")
            .unwrap()
            .is_some()
    );
    assert!(
        records::fetch(&recovered.engine.config().raw_dir(), &target, "talks:old")
            .unwrap()
            .is_none()
    );
    recovered.sources.remove(&recovered, "talks").unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while recovered.sources.get("talks").is_ok() {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    assert!(
        records::fetch(&recovered.engine.config().raw_dir(), &target, "talks:one")
            .unwrap()
            .is_none()
    );
    runner.abort();
}

#[cfg(unix)]
#[test]
fn installed_manifest_cannot_escape_its_package_and_state_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path(), &[]);
    let state = AppState::load(config(dir.path())).unwrap();
    state
        .sources
        .configure(&state, "talks", settings(path.clone()))
        .unwrap();
    let recovered = Host::load(&state.engine.config().raw_dir()).unwrap();
    assert_eq!(recovered.get("talks").unwrap().plugin_id, "fixture");
    assert_eq!(
        fs::metadata(dir.path().join("sources/state.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(path.join("plugin.json")).unwrap()).unwrap();
    manifest["entrypoint"] = json!("/bin/sh");
    fs::write(path.join("plugin.json"), manifest.to_string()).unwrap();
    assert!(ragrep::source::process::load_manifest(&path).is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn pausing_stops_an_inflight_plugin_before_it_can_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path(), &[]);
    let script_path = path.join("run.sh");
    let script = fs::read_to_string(&script_path).unwrap().replace(
        "*'\"method\":\"sync\"'*) p=$((p+1)); case $p in",
        "*'\"method\":\"sync\"'*) read -r cancellation; printf '%s' \"$cancellation\" > cancelled.json; exit 0; p=$((p+1)); case $p in",
    );
    fs::write(&script_path, script).unwrap();
    let state = Arc::new(AppState::load(config(dir.path())).unwrap());
    state
        .sources
        .configure(&state, "talks", settings(path.clone()))
        .unwrap();
    let runner = tokio::spawn(Arc::clone(&state).run_publisher());
    wait_for(&state, "talks", "fetching").await;
    state.sources.set_paused(true);
    wait_for(&state, "talks", "idle").await;
    assert_eq!(state.sources.get("talks").unwrap().records, 0);
    assert!(state.engine.summary().unwrap().chunks == 0);
    // If cancellation beat initialize, process teardown is sufficient; otherwise
    // the pending sync receives the protocol cancellation notification.
    if let Ok(notification) = fs::read_to_string(path.join("cancelled.json")) {
        assert_eq!(
            serde_json::from_str::<Value>(&notification).unwrap()["method"],
            "cancel"
        );
    }
    runner.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn source_process_does_not_inherit_embedding_or_parent_secrets() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path(), &[]);
    let script_path = path.join("run.sh");
    let script = fs::read_to_string(&script_path).unwrap().replace(
        "*'\"method\":\"sync\"'*) p=$((p+1)); case $p in",
        "*'\"method\":\"sync\"'*) result=\"{\\\"observed\\\":\\\"${RAGREP_TEST_PARENT_SECRET:-absent}\\\"}\"; printf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":%s}\\n' \"$i\" \"$result\"; continue; p=$((p+1)); case $p in",
    );
    fs::write(script_path, script).unwrap();
    std::env::set_var("RAGREP_TEST_PARENT_SECRET", "must-not-reach-source");
    let (manifest, entrypoint) = ragrep::source::process::load_manifest(&path).unwrap();
    let mut child = ragrep::source::process::Process::start(&manifest, &entrypoint, &json!({}))
        .await
        .unwrap();
    let result = child.call("sync", json!({})).await.unwrap();
    child.shutdown().await;
    std::env::remove_var("RAGREP_TEST_PARENT_SECRET");
    assert_eq!(result["observed"], "absent");
}

#[test]
fn publication_reports_stages_and_counts_and_clears_completed_progress() {
    let dir = tempfile::tempdir().unwrap();
    let state = AppState::load(config(dir.path())).unwrap();
    let target = state.engine.registry().target("documents").unwrap();
    records::upsert(
        &state.engine.config().raw_dir(),
        &target,
        "one",
        json!({"content":"A searchable decision"}),
    )
    .unwrap();
    let stages = std::cell::RefCell::new(Vec::new());
    state
        .engine
        .ingest(
            "documents",
            &records::Jsonl(&state.engine.config().raw_dir()),
            &|progress| stages.borrow_mut().push(progress),
        )
        .unwrap();
    assert_eq!(
        stages
            .borrow()
            .iter()
            .map(|p| p.stage.as_str())
            .collect::<Vec<_>>(),
        vec![
            "preparing",
            "normalizing",
            "chunking",
            "embedding",
            "embedding",
            "publishing"
        ]
    );
    let stages = stages.borrow();
    assert_eq!(stages[4].completed, stages[4].total);
    state.publish_dirty_once().unwrap();
    assert!(state.publication_progress("documents").is_none());
}
