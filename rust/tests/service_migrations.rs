//! Crash recovery and policy placement through the managed worker processes.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{routing::post, Json, Router};
use ragrep::{
    config::IndexConfig,
    ingest::{plugin::IndexRegistry, records},
    service::{
        http, Document, EmbeddingSettings, KnowledgeRuntime, RecordBatch, Settings,
        SourceConfiguration, SourcePolicy,
    },
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn source(id: &str, profile: &str) -> SourceConfiguration {
    SourceConfiguration {
        id: id.into(),
        name: id.into(),
        plugin_id: "records".into(),
        profile: profile.into(),
        enabled: true,
        config: json!({}),
        credential_ref: None,
        sync_interval_ms: 60_000,
        policy: SourcePolicy {
            cloud_context: true,
            spotlight: false,
        },
    }
}

fn record(source: &str, id: &str, content: &str) -> Value {
    json!({"id":format!("{source}:{id}"),"title":id,"content":content,"metadata":{"source_id":source,"source_kind":"records"}})
}

fn registry() -> IndexRegistry {
    IndexRegistry::from_config(&[IndexConfig {
        id: "personal".into(),
        connector: "document".into(),
        metadata_indexes: vec!["source_id".into()],
    }])
    .unwrap()
}

fn write_raw(root: &Path, profile: &str, values: Vec<Value>) {
    let registry = registry();
    records::apply(
        &root.join("profiles").join(profile).join("raw"),
        &registry.target("personal").unwrap(),
        values,
        vec![],
    )
    .unwrap();
}

fn raw(root: &Path, profile: &str) -> Vec<Value> {
    let registry = registry();
    let (values, skipped) = records::list(
        &root.join("profiles").join(profile).join("raw"),
        &registry.target("personal").unwrap(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(skipped, 0);
    values
}

fn catalog(root: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(root.join("catalog.json")).unwrap()).unwrap()
}

struct Fixture {
    dir: tempfile::TempDir,
    runtime: Arc<KnowledgeRuntime>,
    requests: Arc<Mutex<Vec<String>>>,
    service: tokio::task::JoinHandle<()>,
    provider: tokio::task::JoinHandle<()>,
}

impl Fixture {
    async fn new(seed: impl FnOnce(&Path, &mut Value)) -> Self {
        let plugins = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("plugins");
        Self::with_plugins(seed, |_| plugins).await
    }

    async fn with_plugins(
        seed: impl FnOnce(&Path, &mut Value),
        plugins: impl FnOnce(&Path) -> PathBuf,
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let requests = Arc::new(Mutex::new(vec![]));
        let observed = requests.clone();
        let mock = Router::new().route(
            "/v1/embeddings",
            post(move |Json(body): Json<Value>| {
                let observed = observed.clone();
                async move {
                    let texts = body["input"].as_array().unwrap();
                    observed.lock().unwrap().extend(
                        texts.iter().map(|text| text.as_str().unwrap().to_string()),
                    );
                    Json(json!({"data":texts.iter().enumerate().map(|(i,_)|json!({"index":i,"embedding":[1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]})).collect::<Vec<_>>() }))
                }
            }),
        );
        let provider_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", provider_listener.local_addr().unwrap());
        let provider = tokio::spawn(async move {
            axum::serve(provider_listener, mock).await.unwrap();
        });
        let settings = Settings {
            local_embedding: EmbeddingSettings {
                provider: "hash".into(),
                model_name: "migration-fixture-local".into(),
                base_url: None,
                dim: None,
                credential_ref: None,
            },
            cloud_embedding: Some(EmbeddingSettings {
                provider: "openai".into(),
                model_name: "migration-fixture-cloud".into(),
                base_url: Some(base),
                dim: Some(8),
                credential_ref: None,
            }),
            ..Default::default()
        };
        let mut data = json!({"settings":settings});
        seed(dir.path(), &mut data);
        std::fs::write(dir.path().join("catalog.json"), data.to_string()).unwrap();
        let plugins = plugins(dir.path());
        let runtime = KnowledgeRuntime::open(
            dir.path().to_path_buf(),
            PathBuf::from(env!("CARGO_BIN_EXE_ragrep")),
            plugins,
            Some("migration-test-service-token".into()),
        )
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        runtime
            .set_address(format!("http://{}", listener.local_addr().unwrap()))
            .await
            .unwrap();
        let app = http::router(runtime.clone());
        let service = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            dir,
            runtime,
            requests,
            service,
            provider,
        }
    }

    async fn close(self) {
        self.runtime.shutdown().await;
        self.service.abort();
        self.provider.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn migration_to_cloud_keeps_saved_local_ceilings_out_of_provider_requests() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        data["overrides"] = json!({"5:notesprivate":{"localEmbedding":true,"cloudContext":false,"spotlight":false,"lineage":[]}});
        write_raw(root, "local", vec![record("notes","public","PUBLIC_MIGRATION_DOCUMENT"),record("notes","private","PRIVATE_CEILING_DOCUMENT")]);
    }).await;
    fixture
        .runtime
        .configure_source(source("notes", "cloud"))
        .await
        .unwrap();
    let local = raw(fixture.dir.path(), "local");
    let cloud = raw(fixture.dir.path(), "cloud");
    assert_eq!(
        local
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["notes:private"]
    );
    assert_eq!(
        cloud
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["notes:public"]
    );
    let requests = fixture.requests.lock().unwrap().clone();
    assert!(requests
        .iter()
        .any(|text| text.contains("PUBLIC_MIGRATION_DOCUMENT")));
    assert!(requests
        .iter()
        .all(|text| !text.contains("PRIVATE_CEILING_DOCUMENT")));
    assert_eq!(catalog(fixture.dir.path())["cloud_fenced"], false);
    assert!(catalog(fixture.dir.path())["migrations"]
        .as_object()
        .unwrap()
        .is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cutover_restart_does_not_replay_old_snapshot_or_require_deleted_source_owner() {
    let fixture = Fixture::new(|root, data| {
        let mut desired = source("archive", "cloud");
        desired.plugin_id = "claude-code".into();
        let transcripts = root.join("empty-transcripts");
        std::fs::create_dir(&transcripts).unwrap();
        desired.config = json!({"paths":[transcripts]});
        data["sources"] = json!({"archive":desired});
        data["cloud_fenced"] = json!(true);
        let snapshot = root.join("archive-snapshot.json");
        std::fs::write(&snapshot, json!([record("archive","retained","OLD_SNAPSHOT_CONTENT")]).to_string()).unwrap();
        data["migrations"] = json!({"archive":{"source_id":"archive","from":"local","to":"cloud","stage":"cutover","snapshot_file":snapshot,"desired":desired}});
        // Ownership deletion already committed before the simulated crash, and
        // a destination sync has preserved a newer revision of an archived item.
        write_raw(root, "cloud", vec![record("archive","retained","NEW_DESTINATION_CONTENT")]);
    }).await;
    let desired: SourceConfiguration =
        serde_json::from_value(catalog(fixture.dir.path())["sources"]["archive"].clone()).unwrap();
    fixture.runtime.configure_source(desired).await.unwrap();
    let cloud = raw(fixture.dir.path(), "cloud");
    assert_eq!(cloud.len(), 1);
    assert_eq!(cloud[0]["content"], "NEW_DESTINATION_CONTENT");
    assert!(catalog(fixture.dir.path())["migrations"]
        .as_object()
        .unwrap()
        .is_empty());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("OLD_SNAPSHOT_CONTENT")));
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn migration_to_local_relocates_derived_notes_before_reopening_cloud() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"origin":source("origin","cloud"),"notes":source("notes","cloud")});
        data["overrides"] = json!({"5:notesderived":{"localEmbedding":false,"cloudContext":true,"spotlight":false,"lineage":[{"sourceId":"origin","externalId":"one"}]}});
        write_raw(root,"cloud",vec![record("origin","one","RESTRICTED_ORIGIN_DOCUMENT"),record("notes","derived","RESTRICTED_DERIVED_DOCUMENT")]);
    }).await;
    fixture
        .runtime
        .configure_source(source("origin", "local"))
        .await
        .unwrap();
    let local = raw(fixture.dir.path(), "local");
    assert_eq!(local.len(), 2);
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("RESTRICTED_")));
    assert_eq!(catalog(fixture.dir.path())["cloud_fenced"], false);
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn migration_to_local_relocates_derived_notes_of_a_paused_source() {
    let fixture = Fixture::new(|root, data| {
        let mut notes = source("notes", "cloud");
        notes.enabled = false;
        data["sources"] = json!({"origin":source("origin","cloud"),"notes":notes});
        data["overrides"] = json!({"5:notesderived":{"localEmbedding":false,"cloudContext":true,"spotlight":false,"lineage":[{"sourceId":"origin","externalId":"one"}]}});
        write_raw(root,"cloud",vec![record("origin","one","RESTRICTED_ORIGIN_DOCUMENT"),record("notes","derived","RESTRICTED_PAUSED_DOCUMENT")]);
    }).await;
    fixture
        .runtime
        .configure_source(source("origin", "local"))
        .await
        .unwrap();
    assert_eq!(raw(fixture.dir.path(), "local").len(), 2);
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("RESTRICTED_")));
    assert_eq!(catalog(fixture.dir.path())["cloud_fenced"], false);
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restart_recovers_policy_fence_after_ancestor_removal_without_migration_job() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","cloud")});
        data["cloud_fenced"] = json!(true);
        data["overrides"] = json!({"5:notesderived":{"localEmbedding":false,"cloudContext":true,"spotlight":false,"lineage":[{"sourceId":"removed","externalId":"one"}]}});
        write_raw(root,"cloud",vec![record("notes","derived","REMOVED_ANCESTOR_DOCUMENT")]);
    }).await;
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if catalog(fixture.dir.path())["cloud_fenced"] == false {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(raw(fixture.dir.path(), "local").len(), 1);
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("REMOVED_ANCESTOR_DOCUMENT")));
    maintenance.abort();
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn snapshotted_restart_publishes_archived_sessions_missing_from_upstream() {
    let fixture = Fixture::new(|root, data| {
        let transcripts = root.join("empty-transcripts");
        std::fs::create_dir(&transcripts).unwrap();
        let mut previous = source("archive", "cloud");
        previous.plugin_id = "claude-code".into();
        previous.config = json!({"paths":[transcripts]});
        let mut desired = previous.clone();
        desired.profile = "local".into();
        data["sources"] = json!({"archive":previous});
        data["cloud_fenced"] = json!(true);
        let archived = record("archive", "retained", "ARCHIVED_SESSION_NO_LONGER_UPSTREAM");
        let snapshot = root.join("archive-snapshot.json");
        std::fs::write(&snapshot, json!([archived.clone()]).to_string()).unwrap();
        data["migrations"] = json!({"archive":{"source_id":"archive","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":snapshot,"desired":desired}});
        write_raw(root, "cloud", vec![archived]);
    }).await;
    let desired: SourceConfiguration = serde_json::from_value(
        catalog(fixture.dir.path())["migrations"]["archive"]["desired"].clone(),
    )
    .unwrap();
    fixture.runtime.configure_source(desired).await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if fixture
                .runtime
                .source_status("archive")
                .await
                .unwrap()
                .state
                == "ready"
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    let local = raw(fixture.dir.path(), "local");
    assert_eq!(local.len(), 1);
    assert_eq!(local[0]["content"], "ARCHIVED_SESSION_NO_LONGER_UPSTREAM");
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert_eq!(
        fixture.runtime.readiness("archive").await.unwrap()["pending"],
        false
    );
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("ARCHIVED_SESSION_NO_LONGER_UPSTREAM")));
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn journaled_source_removal_preserves_derived_notes_under_local_policy() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"origin":source("origin","cloud"),"notes":source("notes","cloud")});
        data["overrides"] = json!({"5:notesderived":{"localEmbedding":false,"cloudContext":true,"spotlight":false,"lineage":[{"sourceId":"origin","externalId":"one"}]}});
        write_raw(root,"cloud",vec![record("origin","one","REMOVED_SOURCE_DOCUMENT"),record("notes","derived","RETAINED_LOCAL_DERIVED_DOCUMENT")]);
    }).await;
    fixture.runtime.remove_source("origin").await.unwrap();
    let local = raw(fixture.dir.path(), "local");
    assert_eq!(local.len(), 1);
    assert_eq!(local[0]["id"], "notes:derived");
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    let state = catalog(fixture.dir.path());
    assert!(state["sources"].get("origin").is_none());
    assert!(state["migrations"].as_object().unwrap().is_empty());
    assert_eq!(state["cloud_fenced"], false);
    assert!(fixture.requests.lock().unwrap().is_empty());
    fixture.close().await;
}

// Catalog fixtures use the values written by older versions.
const RETIRED_PLUGIN_ID: &str = "uptodo";
const RETIRED_SETTINGS_KEY: &str = "uptodoStoreIdentity";
const RETIRED_HASHES_KEY: &str = "uptodo_hashes";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn startup_removes_retired_sources_and_ignores_their_catalog_fields() {
    let fixture = Fixture::new(|root, data| {
        let mut retired = source("retired", "local");
        retired.plugin_id = RETIRED_PLUGIN_ID.into();
        data["sources"] = json!({"retired":retired,"notes":source("notes","local")});
        data["settings"][RETIRED_SETTINGS_KEY] = json!("store");
        data["settings"]["screenshotFolder"] = json!(root.join("screenshots"));
        data["saves"] = json!({"save":{"record":{"sourceId":"retired","externalId":"note"},"done":true}});
        data[RETIRED_HASHES_KEY] = json!({"retired:note":"hash"});
        data["screenshot_hashes"] = json!({"screenshot:store:hash":"hash"});
        write_raw(
            root,
            "local",
            vec![
                json!({"id":"retired:note","title":"note","content":"RETIRED_SOURCE_DOCUMENT","metadata":{"source_id":"retired","source_kind":RETIRED_PLUGIN_ID}}),
                record("notes", "kept", "KEPT_DOCUMENT"),
            ],
        );
    })
    .await;
    let mut retired = source("other", "local");
    retired.plugin_id = "screenshots".into();
    assert_eq!(
        fixture
            .runtime
            .configure_source(retired)
            .await
            .unwrap_err()
            .code,
        "invalidRequest"
    );
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let state = catalog(fixture.dir.path());
            if state["sources"].get("retired").is_none()
                && state["migrations"].as_object().unwrap().is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    let local = raw(fixture.dir.path(), "local");
    assert_eq!(local.len(), 1);
    assert_eq!(local[0]["id"], "notes:kept");
    let state = catalog(fixture.dir.path());
    assert!(state["sources"].get("notes").is_some());
    for field in ["saves", RETIRED_HASHES_KEY, "screenshot_hashes"] {
        assert!(state.get(field).is_none(), "{field}");
    }
    assert!(state["settings"].get(RETIRED_SETTINGS_KEY).is_none());
    maintenance.abort();
    fixture.close().await;
}

fn batch(key: &str, upsert: &[&str], delete: &[&str]) -> RecordBatch {
    RecordBatch {
        source_id: "notes".into(),
        upsert: upsert
            .iter()
            .map(|id| Document {
                id: (*id).into(),
                title: (*id).into(),
                content: format!("CONTENT_{id}"),
                metadata: Default::default(),
            })
            .collect(),
        delete: delete.iter().map(|id| (*id).to_string()).collect(),
        idempotency_key: key.into(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn write_retry_after_a_lost_receipt_cannot_restore_a_later_delete() {
    let first = batch("first", &["note"], &[]);
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        // The worker committed the first write, then the service stopped
        // before it stored the receipt.
        write_raw(root, "local", vec![record("notes", "note", "CONTENT_note")]);
        let file = root.join("writes").join("first.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, serde_json::to_vec(&first).unwrap()).unwrap();
        let fingerprint = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&first).unwrap())
        );
        data["mutations"] = json!({"first":{"fingerprint":fingerprint,"result":null,"pending":{"source_id":"notes","file":file}}});
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("second", &[], &["note"]))
        .await
        .unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    let receipt = fixture.runtime.apply_records(first.clone()).await.unwrap();
    assert_eq!(receipt.source_id, "notes");
    assert!(raw(fixture.dir.path(), "local").is_empty());
    let state = catalog(fixture.dir.path());
    assert!(state["mutations"]["first"]["result"].is_object());
    assert!(state["mutations"]["first"]["pending"].is_null());
    assert!(!fixture
        .dir
        .path()
        .join("writes")
        .join("first.json")
        .exists());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn enabled_state_change_keeps_a_permission_revoked_elsewhere() {
    let fixture = Fixture::new(|_, data| {
        data["sources"] = json!({"notes":source("notes","local")});
    })
    .await;
    let mut revoked = source("notes", "local");
    revoked.policy.cloud_context = false;
    fixture.runtime.configure_source(revoked).await.unwrap();
    let paused = fixture
        .runtime
        .set_source_enabled("notes", false)
        .await
        .unwrap();
    assert!(!paused.configuration.enabled);
    assert!(!paused.configuration.policy.cloud_context);
    let enabled = fixture
        .runtime
        .set_source_enabled("notes", true)
        .await
        .unwrap();
    assert!(enabled.configuration.enabled);
    assert!(!enabled.configuration.policy.cloud_context);
    assert_eq!(
        fixture
            .runtime
            .set_source_enabled("missing", true)
            .await
            .unwrap_err()
            .code,
        "notFound"
    );
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn migration_writes_records_larger_than_one_engine_request() {
    let large = |id: &str| record("notes", id, &format!("{id} {}", "word ".repeat(120_000)));
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        write_raw(root, "local", vec![large("a"), large("b")]);
    })
    .await;
    fixture
        .runtime
        .configure_source(source("notes", "cloud"))
        .await
        .unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    assert_eq!(raw(fixture.dir.path(), "cloud").len(), 2);
    assert!(catalog(fixture.dir.path())["migrations"]
        .as_object()
        .unwrap()
        .is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requesting_the_previous_profile_cancels_a_move_before_cutover() {
    let fixture = Fixture::new(|root, data| {
        let previous = source("notes", "local");
        data["sources"] = json!({"notes":previous});
        data["cloud_fenced"] = json!(true);
        let copied = record("notes", "a", "PARTIALLY_MOVED_DOCUMENT");
        let snapshot = root.join("notes-snapshot.json");
        std::fs::write(&snapshot, json!([copied.clone()]).to_string()).unwrap();
        data["migrations"] = json!({"notes":{"source_id":"notes","from":"local","to":"cloud","stage":"snapshotted","snapshot_file":snapshot,"desired":source("notes","cloud")}});
        write_raw(root, "local", vec![copied.clone()]);
        write_raw(root, "cloud", vec![copied]);
    })
    .await;
    let status = fixture
        .runtime
        .configure_source(source("notes", "local"))
        .await
        .unwrap();
    assert_eq!(status.configuration.profile, "local");
    assert_eq!(raw(fixture.dir.path(), "local").len(), 1);
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    let state = catalog(fixture.dir.path());
    assert!(state["migrations"].as_object().unwrap().is_empty());
    assert_eq!(state["cloud_fenced"], false);
    assert!(!fixture.dir.path().join("notes-snapshot.json").exists());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("PARTIALLY_MOVED_DOCUMENT")));
    fixture.close().await;
}

#[cfg(not(feature = "local-embeddings"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn move_to_a_profile_that_cannot_start_is_not_journaled() {
    let fixture = Fixture::new(|_, data| {
        data["settings"]["localEmbedding"] =
            json!({"provider":"fastembed","modelName":"BAAI/bge-small-en-v1.5"});
        data["sources"] = json!({"notes":source("notes","cloud")});
    })
    .await;
    let error = fixture
        .runtime
        .configure_source(source("notes", "local"))
        .await
        .unwrap_err();
    assert_eq!(error.code, "setupRequired");
    let state = catalog(fixture.dir.path());
    assert!(state["migrations"]
        .as_object()
        .is_none_or(|migrations| migrations.is_empty()));
    assert_eq!(state["sources"]["notes"]["profile"], "cloud");
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_move_resumes_the_destination_worker() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","cloud"),"other":source("other","local")});
        data["cloud_fenced"] = json!(true);
        let copied = record("notes", "a", "MOVED_BACK_DOCUMENT");
        let snapshot = root.join("notes-snapshot.json");
        std::fs::write(&snapshot, json!([copied.clone()]).to_string()).unwrap();
        data["migrations"] = json!({"notes":{"source_id":"notes","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":snapshot,"desired":source("notes","local")}});
        write_raw(root, "cloud", vec![copied.clone()]);
        write_raw(root, "local", vec![copied]);
    })
    .await;
    fixture
        .runtime
        .configure_source(source("notes", "cloud"))
        .await
        .unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    let mut write = batch("local-write", &["kept"], &[]);
    write.source_id = "other".into();
    fixture.runtime.apply_records(write).await.unwrap();
    tokio::time::timeout(Duration::from_secs(20), async {
        while fixture.runtime.readiness("other").await.unwrap()["pending"] != false {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the local worker must publish after the move is cancelled");
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn missing_plugin_fails_only_its_source_and_can_be_removed() {
    let fixture = Fixture::new(|_, data| {
        let mut broken = source("broken", "local");
        broken.plugin_id = "uninstalled-plugin".into();
        data["sources"] = json!({"broken":broken,"notes":source("notes","local")});
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("healthy", &["note"], &[]))
        .await
        .unwrap();
    assert_eq!(raw(fixture.dir.path(), "local").len(), 1);
    let status = fixture.runtime.source_status("broken").await.unwrap();
    assert!(status.error.unwrap().contains("not installed"));
    fixture.runtime.remove_source("broken").await.unwrap();
    let state = catalog(fixture.dir.path());
    assert!(state["sources"].get("broken").is_none());
    assert!(state["migrations"].as_object().unwrap().is_empty());
    fixture.close().await;
}

const HOST_PROBE: &str = "RAGREP_SPOTLIGHT_HOST_PROBE";

/// A platform host; with `fail_first` it fails the first removal of each
/// source, and with `batches` it reports batched Spotlight inventories.
#[cfg(unix)]
fn mock_host(socket: PathBuf, fail_first: bool, batches: bool) -> Arc<Mutex<Vec<Value>>> {
    use std::io::{BufRead, BufReader, Write};
    let calls = Arc::new(Mutex::new(Vec::<Value>::new()));
    let observed = calls.clone();
    let listener = std::os::unix::net::UnixListener::bind(socket).unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line).unwrap();
            let request: Value = serde_json::from_str(&line).unwrap();
            let mut calls = observed.lock().unwrap();
            let failed_before = calls.iter().any(|call| call == &request);
            calls.push(request.clone());
            let response = match request["action"].as_str() {
                Some("spotlight.remove") if fail_first && !failed_before => {
                    json!({"error":{"code":"setupRequired","message":"Spotlight is busy"}})
                }
                Some("spotlight.remove" | "spotlight.replace") => json!({"result":{}}),
                Some("capabilities") => {
                    let mut names = vec!["spotlight.replace", "spotlight.remove"];
                    if batches {
                        names.push("spotlight.batches");
                    }
                    json!({"result":{"version":1,"capabilities":names}})
                }
                _ => json!({"error":{"code":"setupRequired","message":"unsupported"}}),
            };
            stream
                .write_all(format!("{response}\n").as_bytes())
                .unwrap();
        }
    });
    calls
}

/// The platform host is process environment, so a host test body runs in a
/// child test process instead of changing the environment of parallel tests.
/// Returns the socket in the child; in the parent it runs the child and
/// returns `None`.
fn host_socket(test: &str) -> Option<PathBuf> {
    if let Some(socket) = std::env::var_os(HOST_PROBE) {
        return Some(socket.into());
    }
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("host.sock");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test])
        .env(HOST_PROBE, &socket)
        .env("RAGREP_PLATFORM_SOCKET", &socket)
        .env("RAGREP_PLATFORM_TOKEN", "host-token")
        .status()
        .unwrap();
    assert!(status.success());
    None
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn spotlight_removal_retries_and_inventory_uses_external_ids_in_batches() {
    let Some(socket) =
        host_socket("spotlight_removal_retries_and_inventory_uses_external_ids_in_batches")
    else {
        return;
    };
    let calls = mock_host(socket, true, true);
    let fixture = Fixture::new(|_, data| {
        let mut visible = source("notes", "local");
        visible.policy.spotlight = true;
        data["sources"] = json!({"gone":source("gone","local"),"notes":visible});
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("visible", &["a"], &[]))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(20), async {
        while fixture.runtime.readiness("notes").await.unwrap()["pending"] != false {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    fixture.runtime.remove_source("gone").await.unwrap();
    assert_eq!(
        catalog(fixture.dir.path())["spotlight_removals"],
        json!(["gone"])
    );
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let replaced = calls.lock().unwrap().iter().any(|call| {
                call["action"] == "spotlight.replace" && call["params"]["sourceId"] == "notes"
            });
            if replaced
                && catalog(fixture.dir.path())["spotlight_removals"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    maintenance.abort();
    let replace = calls
        .lock()
        .unwrap()
        .iter()
        .find(|call| call["action"] == "spotlight.replace")
        .cloned()
        .unwrap();
    assert_eq!(replace["params"]["records"][0]["id"], "a");
    assert_eq!(
        replace["params"]["records"][0]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        ["id", "searchableText", "title"]
    );
    assert_eq!(replace["params"]["index"], 0);
    assert_eq!(replace["params"]["linkVersion"], 2);
    assert_eq!(replace["params"]["last"], true);
    assert!(replace["params"]["generation"].is_string());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn retired_sources_are_removed_independently_and_cancel_a_pending_move() {
    let fixture = Fixture::new(|root, data| {
        let mut moving = source("retired", "local");
        moving.plugin_id = RETIRED_PLUGIN_ID.into();
        let mut desired = moving.clone();
        desired.profile = "cloud".into();
        let mut shots = source("shots", "local");
        shots.plugin_id = "screenshots".into();
        data["sources"] = json!({"shots":shots,"retired":moving,"notes":source("notes","local")});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({"retired":{"source_id":"retired","from":"local","to":"cloud","stage":"prepared","snapshot_file":null,"desired":desired}});
        write_raw(
            root,
            "local",
            vec![
                json!({"id":"retired:note","title":"note","content":"RETIRED_MOVING_DOCUMENT","metadata":{"source_id":"retired","source_kind":RETIRED_PLUGIN_ID}}),
                json!({"id":"shots:image","title":"image","content":"RETIRED_SCREENSHOT_DOCUMENT","metadata":{"source_id":"shots","source_kind":"screenshots"}}),
                record("notes", "kept", "KEPT_DOCUMENT"),
            ],
        );
    })
    .await;
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(25), async {
        loop {
            let state = catalog(fixture.dir.path());
            if state["sources"].get("retired").is_none()
                && state["sources"].get("shots").is_none()
                && state["migrations"].as_object().unwrap().is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("both retired sources must be removed in the first maintenance pass");
    maintenance.abort();
    let local = raw(fixture.dir.path(), "local");
    assert_eq!(local.len(), 1);
    assert_eq!(local[0]["id"], "notes:kept");
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("RETIRED_")));
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_record_the_engine_rejects_fails_the_whole_batch_before_any_page() {
    let fixture = Fixture::new(|_, data| {
        data["sources"] = json!({"notes":source("notes","local")});
    })
    .await;
    let ids = (0..501).map(|i| i.to_string()).collect::<Vec<_>>();
    let mut write = batch(
        "large",
        &ids.iter().map(String::as_str).collect::<Vec<_>>(),
        &[],
    );
    write.upsert[500]
        .metadata
        .insert("people".into(), json!(["unsupported"]));
    let error = fixture.runtime.apply_records(write).await.unwrap_err();
    assert_eq!(error.code, "invalidRequest");
    assert!(raw(fixture.dir.path(), "local").is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_partly_written_batch_is_finished_before_a_newer_write() {
    let cloud_records = || {
        records::records_path(
            &PathBuf::from("profiles").join("cloud").join("raw"),
            &registry().target("personal").unwrap(),
        )
    };
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","cloud")});
        data["cloud_fenced"] = json!(true);
        data["overrides"] = json!({"5:notesprivate":{"localEmbedding":true,"cloudContext":false,"spotlight":false,"lineage":[]}});
        // An unreadable cloud inventory fails the cloud page after the local
        // page has committed.
        let path = root.join(cloud_records());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "not json\n").unwrap();
    })
    .await;
    let first = batch("first", &["private", "public"], &[]);
    fixture
        .runtime
        .apply_records(first.clone())
        .await
        .unwrap_err();
    assert_eq!(raw(fixture.dir.path(), "local").len(), 1);
    assert!(catalog(fixture.dir.path())["mutations"]["first"]["pending"].is_object());
    std::fs::write(fixture.dir.path().join(cloud_records()), "").unwrap();
    fixture
        .runtime
        .apply_records(batch("second", &[], &["private"]))
        .await
        .unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    assert_eq!(raw(fixture.dir.path(), "cloud").len(), 1);
    fixture.runtime.apply_records(first).await.unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    let state = catalog(fixture.dir.path());
    assert!(state["mutations"]["first"]["result"].is_object());
    assert!(state["mutations"]["first"]["pending"].is_null());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn enabled_state_change_during_a_move_keeps_the_move() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","cloud")});
        data["cloud_fenced"] = json!(true);
        let mut desired = source("notes", "local");
        desired.policy.cloud_context = false;
        data["migrations"] = json!({"notes":{"source_id":"notes","from":"cloud","to":"local","stage":"prepared","snapshot_file":null,"desired":desired}});
        write_raw(root, "cloud", vec![record("notes", "a", "RESTRICTED_MOVING_DOCUMENT")]);
    })
    .await;
    let status = fixture
        .runtime
        .set_source_enabled("notes", false)
        .await
        .unwrap();
    assert_eq!(status.configuration.profile, "local");
    assert!(!status.configuration.enabled);
    assert!(!status.configuration.policy.cloud_context);
    assert_eq!(raw(fixture.dir.path(), "local").len(), 1);
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(fixture
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|text| !text.contains("RESTRICTED_")));
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn incomplete_plugin_package_fails_only_its_source() {
    let fixture = Fixture::with_plugins(
        |root, data| {
            let package = root.join("plugins").join("incomplete");
            std::fs::create_dir_all(&package).unwrap();
            std::fs::write(
                package.join("plugin.json"),
                json!({"id":"incomplete","version":"1.0.0","protocolVersion":1,"kind":"ragrep-source","runtime":"node","entrypoint":"main.mjs","configSchema":{"type":"object"},"capabilities":["sync"]}).to_string(),
            )
            .unwrap();
            let mut broken = source("broken", "local");
            broken.plugin_id = "incomplete".into();
            data["sources"] = json!({"broken":broken,"notes":source("notes","local")});
        },
        |root| root.join("plugins"),
    )
    .await;
    fixture
        .runtime
        .apply_records(batch("healthy", &["note"], &[]))
        .await
        .unwrap();
    assert_eq!(raw(fixture.dir.path(), "local").len(), 1);
    assert!(fixture
        .runtime
        .source_status("broken")
        .await
        .unwrap()
        .error
        .is_some());
    fixture.runtime.remove_source("broken").await.unwrap();
    assert!(catalog(fixture.dir.path())["sources"]
        .get("broken")
        .is_none());
    fixture.close().await;
}

fn stuck_move(id: &str) -> Value {
    json!({"source_id":id,"from":"cloud","to":"local","stage":"unrecognized","snapshot_file":null,"desired":source(id,"local")})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stuck_move_does_not_block_independent_removals() {
    let fixture = Fixture::new(|root, data| {
        let mut retired = source("retired", "local");
        retired.plugin_id = RETIRED_PLUGIN_ID.into();
        data["sources"] = json!({"a":source("a","cloud"),"retired":retired});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({"a":stuck_move("a")});
        write_raw(
            root,
            "local",
            vec![json!({"id":"retired:note","title":"note","content":"RETIRED","metadata":{"source_id":"retired","source_kind":RETIRED_PLUGIN_ID}})],
        );
    })
    .await;
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(25), async {
        while catalog(fixture.dir.path())["sources"]
            .get("retired")
            .is_some()
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("the retired source must be removed while the other move is stuck");
    maintenance.abort();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    let state = catalog(fixture.dir.path());
    assert!(state["migrations"].get("a").is_some());
    assert_eq!(state["cloud_fenced"], true);
    fixture.close().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn spotlight_removal_retry_does_not_wait_for_a_stuck_move() {
    let Some(socket) = host_socket("spotlight_removal_retry_does_not_wait_for_a_stuck_move") else {
        return;
    };
    let calls = mock_host(socket, false, true);
    let fixture = Fixture::new(|_, data| {
        data["sources"] = json!({"a":source("a","cloud")});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({"a":stuck_move("a")});
        data["spotlight_removals"] = json!(["gone"]);
    })
    .await;
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(25), async {
        while !catalog(fixture.dir.path())["spotlight_removals"]
            .as_array()
            .unwrap()
            .is_empty()
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("the Spotlight removal must not wait for the stuck move");
    maintenance.abort();
    assert!(calls
        .lock()
        .unwrap()
        .iter()
        .any(|call| call["action"] == "spotlight.remove" && call["params"]["sourceId"] == "gone"));
    fixture.close().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn spotlight_sends_one_complete_inventory_to_a_host_without_batches() {
    let Some(socket) =
        host_socket("spotlight_sends_one_complete_inventory_to_a_host_without_batches")
    else {
        return;
    };
    let calls = mock_host(socket, false, false);
    let names = (0..1001).map(|i| format!("r{i}")).collect::<Vec<_>>();
    let ids = names.iter().map(String::as_str).collect::<Vec<_>>();
    let fixture = Fixture::new(|_, data| {
        let mut visible = source("notes", "local");
        visible.policy.spotlight = true;
        data["sources"] = json!({"notes":visible});
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("visible", &ids[..1000], &[]))
        .await
        .unwrap();
    fixture
        .runtime
        .apply_records(batch("visible-last", &ids[1000..], &[]))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(20), async {
        while fixture.runtime.readiness("notes").await.unwrap()["pending"] != false {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    let maintenance = fixture.runtime.start_maintenance();
    let replace = tokio::time::timeout(Duration::from_secs(25), async {
        loop {
            if let Some(call) = calls
                .lock()
                .unwrap()
                .iter()
                .find(|call| call["action"] == "spotlight.replace")
                .cloned()
            {
                return call;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    maintenance.abort();
    assert!(replace["params"].get("generation").is_none());
    assert_eq!(replace["params"]["records"].as_array().unwrap().len(), 1001);
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn record_lookup_opens_the_exact_record_after_the_permission_check() {
    let fixture = Fixture::new(|_, data| {
        data["sources"] = json!({"notes":source("notes","local")});
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("both", &["a", "notes:a"], &[]))
        .await
        .unwrap();
    for id in ["a", "notes:a"] {
        let page = fixture.runtime.record("notes", id).await.unwrap();
        assert_eq!(page.results.len(), 1);
        assert_eq!(page.results[0].record.external_id, id);
        let evidence = fixture
            .runtime
            .evidence(&page.results[0].citation_id)
            .await
            .unwrap();
        assert_eq!(evidence.excerpt, format!("CONTENT_{id}"));
    }
    assert_eq!(
        fixture
            .runtime
            .record("notes", "missing")
            .await
            .unwrap_err()
            .code,
        "notFound"
    );
    fixture
        .runtime
        .set_source_enabled("notes", false)
        .await
        .unwrap();
    assert_eq!(
        fixture.runtime.record("notes", "a").await.unwrap_err().code,
        "policyChanged"
    );
    fixture.close().await;
}

fn ids(values: &[Value]) -> Vec<&str> {
    values.iter().map(|r| r["id"].as_str().unwrap()).collect()
}

/// The move copied the record to local storage, then local publication failed,
/// so the move stays at the stage before the ownership switch.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_a_move_after_a_placement_check_keeps_one_copy_of_each_record() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","cloud"),"other":source("other","local")});
        data["cloud_fenced"] = json!(true);
        let copied = record("notes", "a", "ONLY_COPY_DOCUMENT");
        let snapshot = root.join("notes-snapshot.json");
        std::fs::write(&snapshot, json!([copied.clone()]).to_string()).unwrap();
        data["migrations"] = json!({"notes":{"source_id":"notes","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":snapshot,"desired":source("notes","local")}});
        write_raw(root, "cloud", vec![copied.clone()]);
        write_raw(root, "local", vec![copied]);
    })
    .await;
    let _ = fixture
        .runtime
        .configure_source(source("other", "local"))
        .await;
    assert_eq!(ids(&raw(fixture.dir.path(), "cloud")), ["notes:a"]);
    fixture
        .runtime
        .configure_source(source("notes", "cloud"))
        .await
        .unwrap();
    assert_eq!(ids(&raw(fixture.dir.path(), "cloud")), ["notes:a"]);
    assert!(raw(fixture.dir.path(), "local").is_empty());
    fixture.close().await;
}

/// The originals are already gone, as an older placement check left them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_a_move_restores_missing_originals_from_the_snapshot() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","cloud")});
        data["cloud_fenced"] = json!(true);
        let copied = record("notes", "a", "RESTORED_DOCUMENT");
        let snapshot = root.join("notes-snapshot.json");
        std::fs::write(&snapshot, json!([copied.clone()]).to_string()).unwrap();
        data["migrations"] = json!({"notes":{"source_id":"notes","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":snapshot,"desired":source("notes","local")}});
        write_raw(root, "local", vec![copied]);
    })
    .await;
    fixture
        .runtime
        .configure_source(source("notes", "cloud"))
        .await
        .unwrap();
    let cloud = raw(fixture.dir.path(), "cloud");
    assert_eq!(ids(&cloud), ["notes:a"]);
    assert_eq!(cloud[0]["content"], "RESTORED_DOCUMENT");
    assert!(raw(fixture.dir.path(), "local").is_empty());
    fixture.close().await;
}

/// Before the upgrade the app could clear a connection and leave its key in
/// the Keychain, so the startup migration finds no use of that reference.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_key_detached_before_the_upgrade_cannot_bind_to_a_new_endpoint() {
    let fixture = Fixture::new(|_, _| {}).await;
    let mut settings = fixture.runtime.settings();
    settings.provider_model = Some(ragrep::service::ModelConnection {
        provider: ragrep::service::ModelProvider::Openai,
        base_url: "https://new.example/v1".into(),
        model: "model".into(),
        credential_ref: Some("models:provider".into()),
    });
    let error = fixture
        .runtime
        .update_settings(settings.clone(), None)
        .await
        .unwrap_err();
    assert_eq!(error.code, "setupRequired");
    assert!(catalog(fixture.dir.path())["credential_origins"]
        .as_object()
        .is_none_or(|bound| bound.is_empty()));
    let reference = format!(
        "models:provider:{:x}:0123456789abcdef0123456789abcdef",
        Sha256::digest(b"https://new.example")
    );
    settings.provider_model.as_mut().unwrap().credential_ref = Some(reference.clone());
    fixture
        .runtime
        .update_settings(settings, None)
        .await
        .unwrap();
    assert_eq!(
        catalog(fixture.dir.path())["credential_origins"][&reference],
        "https://new.example"
    );
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn startup_leaves_an_unverified_legacy_key_unbound() {
    let verified = format!(
        "models:local:{:x}:0123456789abcdef0123456789abcdef",
        Sha256::digest(b"http://127.0.0.1:11434")
    );
    let fixture = Fixture::new(|_, data| {
        data["settings"]["localModel"]["credentialRef"] = json!(verified);
        data["settings"]["providerModel"] = json!({
            "baseUrl":"https://new.example/v1", "model":"fixture",
            "credentialRef":"models:provider"
        });
    })
    .await;
    let state = catalog(fixture.dir.path());
    assert!(state["credential_origins"].get("models:provider").is_none());
    assert_eq!(
        state["credential_origins"][&verified],
        "http://127.0.0.1:11434"
    );
    let mut settings = fixture.runtime.settings();
    assert_eq!(
        fixture
            .runtime
            .update_settings(settings.clone(), None)
            .await
            .unwrap_err()
            .code,
        "setupRequired"
    );
    let replacement = format!(
        "models:provider:{:x}:0123456789abcdef0123456789abcdef",
        Sha256::digest(b"https://new.example")
    );
    settings.provider_model.as_mut().unwrap().credential_ref = Some(replacement.clone());
    fixture
        .runtime
        .update_settings(settings, None)
        .await
        .unwrap();
    assert_eq!(
        catalog(fixture.dir.path())["credential_origins"][&replacement],
        "https://new.example"
    );
    fixture.close().await;
}

async fn partly_written() -> (Fixture, PathBuf) {
    let cloud = records::records_path(
        &PathBuf::from("profiles").join("cloud").join("raw"),
        &registry().target("personal").unwrap(),
    );
    let corrupt = cloud.clone();
    let fixture = Fixture::new(move |root, data| {
        data["sources"] = json!({"notes":source("notes","cloud")});
        data["cloud_fenced"] = json!(true);
        data["overrides"] = json!({"5:notesprivate":{"localEmbedding":true,"cloudContext":false,"spotlight":false,"lineage":[]}});
        // An unreadable cloud inventory fails the cloud page after the local
        // page has committed.
        let path = root.join(&corrupt);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "not json\n").unwrap();
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("first", &["private", "public"], &[]))
        .await
        .unwrap_err();
    assert!(catalog(fixture.dir.path())["mutations"]["first"]["pending"].is_object());
    let path = fixture.dir.path().join(cloud);
    (fixture, path)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pause_finishes_an_unfinished_write_and_deletion_then_proceeds() {
    let (fixture, cloud) = partly_written().await;
    std::fs::write(cloud, "").unwrap();
    fixture
        .runtime
        .set_source_enabled("notes", false)
        .await
        .unwrap();
    assert_eq!(ids(&raw(fixture.dir.path(), "cloud")), ["notes:public"]);
    fixture
        .runtime
        .apply_records(batch("second", &[], &["private", "public"]))
        .await
        .unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    fixture.close().await;
}

/// The journal of a partly written batch outlived a pause, as a pause made
/// before this service settled writes left it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deletion_after_a_pause_abandons_an_unfinished_write_it_no_longer_permits() {
    let first = batch("first", &["private", "public"], &[]);
    let fixture = Fixture::new(|root, data| {
        let mut paused = source("notes", "local");
        paused.enabled = false;
        data["sources"] = json!({"notes":paused});
        let file = root.join("first.json");
        let payload = serde_json::to_vec(&first).unwrap();
        let fingerprint = format!("{:x}", Sha256::digest(&payload));
        std::fs::write(&file, payload).unwrap();
        data["mutations"] = json!({"first":{"fingerprint":fingerprint,"result":null,"pending":{"source_id":"notes","file":file}}});
        write_raw(root, "local", vec![record("notes", "private", "CONTENT_private")]);
    })
    .await;
    fixture
        .runtime
        .apply_records(batch("second", &[], &["private"]))
        .await
        .unwrap();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    let state = catalog(fixture.dir.path());
    assert!(state["mutations"]["first"]["pending"].is_null());
    assert!(!fixture.dir.path().join("first.json").exists());
    assert_eq!(state["sources"]["notes"]["enabled"], false);
    fixture
        .runtime
        .set_source_enabled("notes", true)
        .await
        .unwrap();
    let replay = fixture.runtime.apply_records(first).await;
    assert!(
        raw(fixture.dir.path(), "local").is_empty(),
        "retry restored deleted records"
    );
    let error = replay.unwrap_err();
    assert_eq!(error.code, "conflict");
    assert!(error.message.contains("new idempotency key"));
    fixture
        .runtime
        .apply_records(batch("new", &["private"], &[]))
        .await
        .unwrap();
    assert_eq!(ids(&raw(fixture.dir.path(), "local")), ["notes:private"]);
    fixture.close().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pause_during_a_stuck_move_removes_the_source_from_spotlight() {
    let Some(socket) = host_socket("a_pause_during_a_stuck_move_removes_the_source_from_spotlight")
    else {
        return;
    };
    let calls = mock_host(socket, true, true);
    let fixture = Fixture::new(|root, data| {
        let mut visible = source("a", "cloud");
        visible.policy.spotlight = true;
        let desired = source("a", "local");
        let mut still_visible = visible.clone();
        still_visible.id = "b".into();
        let mut still_desired = still_visible.clone();
        still_desired.profile = "local".into();
        let mut moving = visible.clone();
        moving.id = "c".into();
        data["sources"] = json!({"a":visible,"b":still_visible,"c":moving});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({
            "a":{"source_id":"a","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":null,"desired":desired},
            "b":{"source_id":"b","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":null,"desired":still_desired}
        });
        let path = records::records_path(
            &root.join("profiles/cloud/raw"),
            &registry().target("personal").unwrap(),
        );
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "not json\n").unwrap();
    })
    .await;
    fixture
        .runtime
        .configure_source(source("c", "local"))
        .await
        .unwrap_err();
    assert_eq!(
        catalog(fixture.dir.path())["spotlight_removals"],
        json!(["c"])
    );
    fixture
        .runtime
        .set_source_enabled("a", false)
        .await
        .unwrap();
    fixture
        .runtime
        .set_source_enabled("b", false)
        .await
        .unwrap();
    assert_eq!(
        catalog(fixture.dir.path())["spotlight_removals"],
        json!(["a", "b", "c"])
    );
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(25), async {
        while catalog(fixture.dir.path())["spotlight_removals"] != json!([]) {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("maintenance must delete the paused source from Spotlight");
    maintenance.abort();
    for (id, stage) in [
        ("a", "snapshotted"),
        ("b", "snapshotted"),
        ("c", "prepared"),
    ] {
        let removals = calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| call["action"] == "spotlight.remove" && call["params"]["sourceId"] == id)
            .count();
        assert_eq!(removals, 2, "{id}");
        assert_eq!(
            catalog(fixture.dir.path())["migrations"][id]["stage"],
            stage
        );
    }
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn removing_a_source_returns_its_own_result_while_another_move_is_stuck() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"a":source("a","cloud"),"b":source("b","local")});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({"a":stuck_move("a")});
        write_raw(root, "local", vec![record("b", "x", "REMOVED_DOCUMENT")]);
    })
    .await;
    fixture.runtime.remove_source("b").await.unwrap();
    let state = catalog(fixture.dir.path());
    assert!(state["sources"].get("b").is_none());
    assert!(state["migrations"].get("a").is_some());
    assert!(raw(fixture.dir.path(), "local").is_empty());
    fixture.close().await;
}

#[cfg(not(feature = "local-embeddings"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn removing_a_cloud_source_does_not_start_an_unused_local_worker() {
    let fixture = Fixture::new(|root, data| {
        // This build cannot start a local worker with this embedder.
        data["settings"]["localEmbedding"] =
            json!({"provider":"fastembed","modelName":"all-MiniLM-L6-v2"});
        data["sources"] = json!({"b":source("b","cloud")});
        write_raw(root, "cloud", vec![record("b", "x", "CLOUD_DOCUMENT")]);
    })
    .await;
    fixture.runtime.remove_source("b").await.unwrap();
    assert!(catalog(fixture.dir.path())["sources"].get("b").is_none());
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn removing_a_source_succeeds_if_shared_placement_cannot_finish() {
    let fixture = Fixture::new(|root, data| {
        std::fs::create_dir_all(root.join("profiles/local")).unwrap();
        std::fs::write(root.join("profiles/local/config.toml"), "[invalid\n").unwrap();
        data["sources"] = json!({"a":source("a","cloud"),"b":source("b","cloud")});
        data["overrides"] = json!({"1:aprivate":{"localEmbedding":true,"cloudContext":false,"spotlight":false,"lineage":[]}});
        write_raw(root, "cloud", vec![record("a", "private", "RESTRICTED_DOCUMENT"), record("b", "x", "REMOVED_DOCUMENT")]);
    })
    .await;
    let removal = fixture.runtime.remove_source("b").await;
    let state = catalog(fixture.dir.path());
    assert!(state["sources"].get("b").is_none());
    assert!(state["migrations"].get("b").is_none());
    assert_eq!(state["cloud_fenced"], true);
    assert_eq!(ids(&raw(fixture.dir.path(), "cloud")), ["a:private"]);
    assert_eq!(removal.unwrap()["removed"], "b");
    std::fs::remove_file(fixture.dir.path().join("profiles/local/config.toml")).unwrap();
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(15), async {
        while catalog(fixture.dir.path())["cloud_fenced"] != false {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("maintenance must finish placement and reopen the fence");
    maintenance.abort();
    assert_eq!(ids(&raw(fixture.dir.path(), "local")), ["a:private"]);
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(fixture.requests.lock().unwrap().is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn removed_source_id_is_reserved_until_the_deletion_publishes() {
    let fixture = Fixture::new(|root, data| {
        let mut removed = source("b", "cloud");
        removed.policy.spotlight = true;
        data["sources"] = json!({"a":source("a","cloud"),"b":removed});
        data["overrides"] = json!({"1:aprivate":{"localEmbedding":true,"cloudContext":false,"spotlight":false,"lineage":[]}});
        write_raw(root, "cloud", vec![record("b", "old", "REMOVED_DOCUMENT")]);
    })
    .await;
    let runtime = &fixture.runtime;
    let wait_until_ready = |id| async move {
        while runtime.readiness(id).await.unwrap()["pending"] != false {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(15), wait_until_ready("b"))
        .await
        .unwrap();
    let search = || async {
        fixture
            .runtime
            .search(
                serde_json::from_value(json!({"query":"REMOVED_DOCUMENT","mode":"grep"})).unwrap(),
            )
            .await
            .unwrap()
    };
    let inventory = fixture.runtime.published("b", None).await.unwrap();
    assert_eq!(inventory["records"][0]["id"], "b:old");

    let root = fixture.dir.path();
    let local_config = root.join("profiles/local/config.toml");
    std::fs::create_dir_all(local_config.parent().unwrap()).unwrap();
    std::fs::write(&local_config, "[invalid\n").unwrap();
    write_raw(
        root,
        "cloud",
        vec![record("a", "private", "RESTRICTED_DOCUMENT")],
    );
    fixture.runtime.remove_source("b").await.unwrap();
    assert_eq!(catalog(root)["cloud_fenced"], true);
    assert!(
        records::publication_token(&root.join("profiles/cloud/raw"), "personal")
            .unwrap()
            .is_some()
    );

    let error = fixture
        .runtime
        .configure_source(source("b", "cloud"))
        .await
        .unwrap_err();
    assert!(
        catalog(root)["sources"].get("b").is_none(),
        "The old source ID was accepted while its deletion was pending"
    );
    assert_eq!(error.code, "sourceDeletionPending");
    assert!(error.message.contains("after the deletion publishes"));

    std::fs::remove_file(local_config).unwrap();
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(15), async {
        while catalog(root)["cloud_fenced"] != false {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        wait_until_ready("a").await;
    })
    .await
    .unwrap();
    fixture
        .runtime
        .configure_source(source("b", "cloud"))
        .await
        .unwrap();
    assert!(search().await.results.is_empty());
    maintenance.abort();
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn maintenance_publishes_the_last_source_deletion_after_restart() {
    let fixture = Fixture::new(|root, data| {
        let raw_dir = root.join("profiles/local/raw");
        let target = registry().target("personal").unwrap();
        write_raw(
            root,
            "local",
            vec![record("last", "old", "DELETED_DOCUMENT")],
        );
        records::delete(&raw_dir, &target, "last:old").unwrap();
        data["source_deletions"] = json!({"last":["local"]});
        data["cloud_fenced"] = json!(true);
    })
    .await;
    let root = fixture.dir.path();
    let runtime = &fixture.runtime;
    let error = runtime
        .configure_source(source("last", "local"))
        .await
        .unwrap_err();
    assert_eq!(error.code, "sourceDeletionPending");
    assert!(!root.join("profiles/local/config.toml").exists());

    let maintenance = runtime.start_maintenance();
    let published = tokio::time::timeout(Duration::from_secs(10), async {
        let raw_dir = root.join("profiles/local/raw");
        while records::publication_token(&raw_dir, "personal")
            .unwrap()
            .is_some()
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await;
    assert_eq!(catalog(root)["cloud_fenced"], false);
    maintenance.abort();
    published.expect("startup maintenance must publish without any source to start the worker");
    runtime
        .configure_source(source("last", "local"))
        .await
        .unwrap();
    assert!(fixture.requests.lock().unwrap().is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cloud_embeddings_cannot_be_disabled_until_the_last_deletion_publishes() {
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    let fixture = Fixture::new(|root, data| {
        write_raw(
            root,
            "cloud",
            vec![record("last", "old", "DELETED_DOCUMENT")],
        );
        records::delete(
            &root.join("profiles/cloud/raw"),
            &registry().target("personal").unwrap(),
            "last:old",
        )
        .unwrap();
        data["source_deletions"] = json!({"last":["cloud"]});
    })
    .await;
    let runtime = &fixture.runtime;
    let original = runtime.settings_document();
    let mut disabled = serde_json::to_value(&original).unwrap();
    disabled["cloudEmbedding"] = Value::Null;
    disabled["expectedRevision"] = json!(original.revision);
    let disabled = disabled.to_string();
    let router = http::router(runtime.clone());
    let save = || {
        router.clone().oneshot(
            Request::put("/v1/settings")
                .header("authorization", "Bearer migration-test-service-token")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(disabled.clone()))
                .unwrap(),
        )
    };

    let rejected = save().await.unwrap();
    assert_eq!(rejected.status(), StatusCode::CONFLICT);
    let body = axum::body::to_bytes(rejected.into_body(), 4096)
        .await
        .unwrap();
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["code"], "cloudDeletionPending");
    assert_eq!(runtime.settings_document().revision, original.revision);
    assert_eq!(
        runtime.settings().cloud_embedding,
        original.settings.cloud_embedding
    );

    let maintenance = runtime.start_maintenance();
    let raw_dir = fixture.dir.path().join("profiles/cloud/raw");
    tokio::time::timeout(Duration::from_secs(10), async {
        while records::publication_token(&raw_dir, "personal")
            .unwrap()
            .is_some()
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("maintenance must publish the deletion");
    maintenance.abort();

    assert_eq!(save().await.unwrap().status(), StatusCode::OK);
    assert_eq!(runtime.settings_document().revision, original.revision + 1);
    assert!(runtime.settings().cloud_embedding.is_none());
    assert!(fixture.requests.lock().unwrap().is_empty());
    fixture.close().await;
}

/// The cancellation of the retired source's move fails, because its cloud
/// inventory cannot be read, so its removal is not journaled.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn maintenance_does_not_resume_the_move_of_a_retired_source() {
    let fixture = Fixture::new(|root, data| {
        let mut retired = source("retired", "cloud");
        retired.plugin_id = RETIRED_PLUGIN_ID.into();
        let mut desired = retired.clone();
        desired.profile = "local".into();
        let copied = json!({"id":"retired:note","title":"note","content":"RETIRED_DOCUMENT","metadata":{"source_id":"retired","source_kind":RETIRED_PLUGIN_ID}});
        let snapshot = root.join("retired-snapshot.json");
        std::fs::write(&snapshot, json!([copied]).to_string()).unwrap();
        data["sources"] = json!({"retired":retired});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({"retired":{"source_id":"retired","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":snapshot,"desired":desired}});
        let path = root.join(records::records_path(
            &PathBuf::from("profiles").join("cloud").join("raw"),
            &registry().target("personal").unwrap(),
        ));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "not json\n").unwrap();
    })
    .await;
    let maintenance = fixture.runtime.start_maintenance();
    let resumed = tokio::time::timeout(Duration::from_secs(5), async {
        while catalog(fixture.dir.path())["sources"]["retired"]["profile"] != "local"
            && raw(fixture.dir.path(), "local").is_empty()
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await;
    maintenance.abort();
    assert!(resumed.is_err(), "the retired source's move resumed");
    assert_eq!(
        catalog(fixture.dir.path())["migrations"]["retired"]["stage"],
        "snapshotted"
    );
    fixture.close().await;
}

async fn retired_move_cleanup(stage: &str) {
    let fixture = Fixture::new(|root, data| {
        let mut retired = source("retired", "local");
        retired.plugin_id = RETIRED_PLUGIN_ID.into();
        let mut copied = record("retired", "note", "RETIRED_DOCUMENT");
        copied["metadata"]["source_kind"] = json!(RETIRED_PLUGIN_ID);
        let snapshot = root.join("retired-snapshot.json");
        std::fs::write(&snapshot, json!([copied.clone()]).to_string()).unwrap();
        data["sources"] = json!({"retired":retired});
        data["cloud_fenced"] = json!(true);
        data["migrations"] = json!({"retired":{"source_id":"retired","from":"cloud","to":"local","stage":stage,"snapshot_file":snapshot,"desired":retired}});
        if stage == "cutover" {
            write_raw(root, "cloud", vec![copied.clone()]);
        }
        write_raw(root, "local", vec![copied]);
    })
    .await;
    let maintenance = fixture.runtime.start_maintenance();
    tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            let state = catalog(fixture.dir.path());
            if state["sources"].get("retired").is_none() && state["cloud_fenced"] == false {
                assert!(state["migrations"].get("retired").is_none());
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("retirement must finish and reopen the cloud fence");
    maintenance.abort();
    assert!(raw(fixture.dir.path(), "local").is_empty());
    assert!(raw(fixture.dir.path(), "cloud").is_empty());
    assert!(!fixture.dir.path().join("retired-snapshot.json").exists());
    assert!(fixture.requests.lock().unwrap().is_empty());
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn retirement_removes_both_copies_after_cutover() {
    retired_move_cleanup("cutover").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn retirement_finishes_a_cleaned_move() {
    retired_move_cleanup("cleaned").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn record_lookup_checks_the_trimmed_id_the_engine_stores() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        data["forgotten"] = json!({"notes":["a"]});
        write_raw(
            root,
            "local",
            vec![record("notes", "a", "FORGOTTEN_DOCUMENT")],
        );
    })
    .await;
    for id in ["a", "a ", "a\t"] {
        assert_eq!(
            fixture.runtime.record("notes", id).await.unwrap_err().code,
            "policyChanged",
            "{id:?}"
        );
    }
    assert_eq!(
        fixture
            .runtime
            .record("notes", "  ")
            .await
            .unwrap_err()
            .code,
        "notFound"
    );
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn record_lookup_checks_the_new_policy_only_if_it_finds_a_record() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        write_raw(root, "local", vec![record("notes", "a", "PAUSED_DOCUMENT")]);
    })
    .await;
    let lock = std::fs::File::options()
        .read(true)
        .write(true)
        .open(fixture.dir.path().join("profiles/local/raw/.records.lock"))
        .unwrap();
    lock.lock().unwrap();
    {
        let found = fixture.runtime.record("notes", "a");
        let missing = fixture.runtime.record("notes", "missing");
        tokio::pin!(found, missing);
        // Both requests reach the blocked raw lookup after their permission check.
        assert!(futures_util::poll!(found.as_mut()).is_pending());
        assert!(futures_util::poll!(missing.as_mut()).is_pending());
        fixture
            .runtime
            .set_source_enabled("notes", false)
            .await
            .unwrap();
        lock.unlock().unwrap();
        assert_eq!(found.as_mut().await.unwrap_err().code, "policyChanged");
        assert_eq!(missing.as_mut().await.unwrap_err().code, "notFound");
    }
    fixture.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn record_lookup_over_http_takes_a_base64url_external_id() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        write_raw(root, "local", vec![record("notes", "..", "DOT_DOCUMENT")]);
    })
    .await;
    let router = http::router(fixture.runtime.clone());
    let call = |path: &str| {
        axum::http::Request::get(path)
            .header("authorization", "Bearer migration-test-service-token")
            .body(axum::body::Body::empty())
            .unwrap()
    };
    use tower::ServiceExt;
    let response = router
        .clone()
        .oneshot(call("/v1/records/notes/Li4"))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    let page: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(page["results"][0]["record"]["externalId"], "..");
    let response = router.oneshot(call("/v1/records/notes/a.b")).await.unwrap();
    assert_eq!(response.status(), 400);
    fixture.close().await;
}

/// The binary passes the startup probe, then reports another protocol in its
/// readiness line when it starts as a worker.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_worker_whose_readiness_reports_another_protocol_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let engine = dir.path().join("engine");
    std::fs::write(
        &engine,
        format!(
            "#!/bin/sh\nfor arg in \"$@\"; do [ \"$arg\" = --ready-json ] && {{ echo '{{\"address\":\"http://127.0.0.1:9\",\"workerProtocol\":1}}'; exec sleep 30; }}; done\nexec \"{}\" \"$@\"\n",
            env!("CARGO_BIN_EXE_ragrep")
        ),
    )
    .unwrap();
    std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o700)).unwrap();
    ragrep::service::check_worker_protocol(&engine)
        .await
        .unwrap();
    let data = dir.path().join("data");
    std::fs::create_dir(&data).unwrap();
    std::fs::write(
        data.join("catalog.json"),
        json!({"settings":{"localEmbedding":{"provider":"hash","modelName":"protocol-fixture"}},"sources":{"notes":source("notes","local")}}).to_string(),
    )
    .unwrap();
    let plugins = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("plugins");
    let runtime =
        KnowledgeRuntime::open(data, engine, plugins, Some("protocol-token".into())).unwrap();
    runtime
        .set_address("http://127.0.0.1:9".into())
        .await
        .unwrap();
    let error = runtime
        .apply_records(batch("protocol", &["a"], &[]))
        .await
        .unwrap_err();
    assert_eq!(error.code, "setupRequired");
    assert!(
        error.message.contains("uses worker protocol 1"),
        "{}",
        error.message
    );
    runtime.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn validation_checks_the_record_the_worker_receives_and_old_ids_stay_deletable() {
    let fixture = Fixture::new(|root, data| {
        data["sources"] = json!({"notes":source("notes","local")});
        // Stored before validation, from the whitespace-only external ID "  ".
        write_raw(root, "local", vec![record("notes", "", "OLD_DOCUMENT")]);
    })
    .await;
    tokio::time::timeout(Duration::from_secs(20), async {
        while fixture.runtime.readiness("notes").await.unwrap()["pending"] != false {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    let page = fixture
        .runtime
        .search(serde_json::from_value(json!({"query":"OLD_DOCUMENT","mode":"grep"})).unwrap())
        .await
        .unwrap();
    assert_eq!(page.results.len(), 1);
    let external_id = &page.results[0].record.external_id;
    assert_eq!(external_id, "");
    let mut write = batch("owned", &["a"], &[external_id]);
    write.upsert[0]
        .metadata
        .insert("source_id".into(), json!(["caller"]));
    write.upsert[0]
        .metadata
        .insert("source_kind".into(), json!({"caller": true}));
    fixture.runtime.apply_records(write).await.unwrap();
    let local = raw(fixture.dir.path(), "local");
    assert_eq!(ids(&local), ["notes:a"]);
    assert_eq!(local[0]["metadata"]["source_id"], "notes");
    assert_eq!(local[0]["metadata"]["source_kind"], "records");
    fixture.close().await;
}

/// A client resends a settings save whose response it lost; the revision tells
/// its own committed write apart from a newer one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn settings_carry_a_revision_and_refuse_a_stale_expected_revision() {
    let fixture = Fixture::new(|_, _| {}).await;
    let router = http::router(fixture.runtime.clone());
    let call = |method: &str, body: Value| {
        let router = router.clone();
        let request = axum::http::Request::builder()
            .method(method)
            .uri("/v1/settings")
            .header("authorization", "Bearer migration-test-service-token")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        async move {
            use tower::ServiceExt;
            let response = router.oneshot(request).await.unwrap();
            let status = response.status().as_u16();
            let body = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, serde_json::from_slice::<Value>(&body).unwrap())
        }
    };
    let (status, mut read) = call("GET", Value::Null).await;
    assert_eq!((status, read["revision"].clone()), (200, json!(0)));
    read["learning"] = json!(false);
    let (status, saved) = call("PUT", read.clone()).await;
    assert_eq!(status, 200, "{saved}");
    assert_eq!(
        (saved["revision"].clone(), saved["learning"].clone()),
        (json!(1), json!(false))
    );

    read["learning"] = json!(true);
    read["expectedRevision"] = json!(0);
    let (status, refused) = call("PUT", read.clone()).await;
    assert_eq!(
        (status, refused["error"]["code"].clone()),
        (409, json!("conflict"))
    );
    let (_, current) = call("GET", Value::Null).await;
    assert_eq!(
        (current["revision"].clone(), current["learning"].clone()),
        (json!(1), json!(false))
    );

    read["expectedRevision"] = json!(1);
    let (status, saved) = call("PUT", read).await;
    assert_eq!(
        (status, saved["revision"].clone(), saved["learning"].clone()),
        (200, json!(2), json!(true))
    );
    assert_eq!(catalog(fixture.dir.path())["settings_revision"], 2);
    fixture.close().await;
}
