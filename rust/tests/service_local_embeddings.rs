//! Local HTTP credentials stay in the service while managed workers use a capability.

use std::{
    collections::BTreeSet,
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    extract::{OriginalUri, Path},
    http::HeaderMap,
    routing::post,
    Json, Router,
};
use ragrep::service::{EmbeddingSettings, Settings, SourceConfiguration, SourcePolicy};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_http_credentials_reach_loopback_during_fenced_migration() {
    for provider in ["openai", "voyage", "gemini"] {
        exercise_local_http(provider).await;
    }
}

async fn exercise_local_http(provider: &str) {
    let observed = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let captured = observed.clone();
    let mock = Router::new().route(
        "/v1/*suffix",
        post(move |Path(suffix): Path<String>, OriginalUri(uri): OriginalUri, headers: HeaderMap, Json(body): Json<Value>| {
            let captured = captured.clone();
            async move {
                assert!(uri.query().is_none(), "provider credentials must remain in headers");
                let authorization = headers
                    .get("authorization")
                    .or_else(|| headers.get("x-goog-api-key"))
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                captured.lock().unwrap().push((authorization, body.clone()));
                let vector = json!([1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]);
                if suffix.ends_with(":batchEmbedContents") {
                    Json(json!({"embeddings":body["requests"].as_array().unwrap().iter().map(|_|json!({"values":vector})).collect::<Vec<_>>()}))
                } else if suffix.ends_with(":embedContent") {
                    Json(json!({"embedding":{"values":vector}}))
                } else {
                    let inputs = body["input"].as_array().unwrap();
                    Json(json!({"data":inputs.iter().enumerate().map(|(index,_)|json!({"index":index,"embedding":vector})).collect::<Vec<_>>() }))
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let provider_task = tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });
    let root = tempfile::tempdir().unwrap();
    let settings = Settings {
        local_embedding: EmbeddingSettings {
            provider: provider.into(),
            model_name: "local-http-fixture".into(),
            base_url: Some(base.clone()),
            dim: Some(8),
            credential_ref: Some("env:RAGREP_LOCAL_HTTP_TEST_CREDENTIAL".into()),
        },
        cloud_embedding: Some(EmbeddingSettings {
            provider: "openai".into(),
            model_name: "offline-old-profile".into(),
            base_url: Some(base),
            dim: Some(8),
            credential_ref: None,
        }),
        ..Default::default()
    };
    let old_source = SourceConfiguration {
        id: "docs".into(),
        name: "Docs".into(),
        plugin_id: "records".into(),
        profile: "cloud".into(),
        enabled: true,
        config: json!({}),
        credential_ref: None,
        sync_interval_ms: 60_000,
        policy: SourcePolicy::default(),
    };
    let mut desired = old_source.clone();
    desired.profile = "local".into();
    let snapshot = root.path().join("migration-snapshot.json");
    std::fs::write(&snapshot, json!([{"id":"docs:one","title":"Local evidence","content":"private loopback retrieval evidence","metadata":{"source_id":"docs"}}]).to_string()).unwrap();
    std::fs::write(root.path().join("catalog.json"), json!({
        "settings":settings,
        "sources":{"docs":old_source},
        "cloud_fenced":true,
        "migrations":{"docs":{"source_id":"docs","from":"cloud","to":"local","stage":"snapshotted","snapshot_file":snapshot,"desired":desired}}
    }).to_string()).unwrap();

    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_ragrep"))
        .args([
            "service",
            "--port",
            "0",
            "--ready-json",
            "--exit-on-stdin-eof",
            "--data-dir",
        ])
        .arg(root.path())
        .env_clear()
        .env("RAGREP_SERVICE_TOKEN", "local-http-test-service")
        .env(
            "RAGREP_LOCAL_HTTP_TEST_CREDENTIAL",
            "local-http-fixture-secret",
        )
        .env(
            "RAGREP_LOCAL_HTTP_ROTATED_CREDENTIAL",
            "local-http-rotated-secret",
        )
        .env("RAGREP_NO_DOTENV", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    tokio::time::timeout(Duration::from_secs(10), reader.read_line(&mut line))
        .await
        .unwrap()
        .unwrap();
    let ready: Value = serde_json::from_str(&line).unwrap();
    let address = ready["address"].as_str().unwrap();
    let http = reqwest::Client::new();
    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let state: Value =
                serde_json::from_slice(&std::fs::read(root.path().join("catalog.json")).unwrap())
                    .unwrap();
            if state["sources"]["docs"]["profile"] == "local"
                && state["cloud_fenced"] == false
                && state["migrations"].as_object().unwrap().is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("local HTTP publication must proceed while cloud dispatch is fenced");
    let response = http.post(format!("{address}/v1/search"))
        .bearer_auth("local-http-test-service")
        .json(&json!({"query":"private loopback retrieval evidence","mode":"semantic","sourceIds":["docs"]}))
        .send().await.unwrap();
    assert!(response.status().is_success());
    let page: Value = response.json().await.unwrap();
    assert_eq!(page["results"].as_array().unwrap().len(), 1, "{page}");
    let requests = observed.lock().unwrap().clone();
    assert!(
        requests.len() >= 2,
        "document and query embeddings must both use the gateway"
    );
    let mut roles = BTreeSet::new();
    for (authorization, body) in requests {
        if provider == "gemini" {
            assert_eq!(authorization, "local-http-fixture-secret");
            if let Some(requests) = body["requests"].as_array() {
                assert!(requests
                    .iter()
                    .all(|request| request["model"] == "models/local-http-fixture"));
                for request in requests {
                    roles.insert(request["taskType"].as_str().unwrap().to_owned());
                    assert!(request.get("outputDimensionality").is_none());
                    assert!(request.get("output_dimensionality").is_none());
                }
            } else {
                assert_eq!(body["model"], "models/local-http-fixture");
                roles.insert(body["taskType"].as_str().unwrap().to_owned());
                assert!(body.get("outputDimensionality").is_none());
                assert!(body.get("output_dimensionality").is_none());
            }
        } else {
            assert_eq!(authorization, "Bearer local-http-fixture-secret");
            assert_eq!(body["model"], "local-http-fixture");
            assert!(body.get("dimensions").is_none());
            assert!(body.get("output_dimension").is_none());
            if provider == "voyage" {
                roles.insert(body["input_type"].as_str().unwrap().to_owned());
            }
        }
    }
    if provider == "gemini" {
        assert_eq!(
            roles,
            BTreeSet::from(["RETRIEVAL_DOCUMENT".into(), "RETRIEVAL_QUERY".into()])
        );
    } else if provider == "voyage" {
        assert_eq!(roles, BTreeSet::from(["document".into(), "query".into()]));
    }
    let mut settings: Value = http
        .get(format!("{address}/v1/settings"))
        .bearer_auth("local-http-test-service")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    settings["localEmbedding"]["credentialRef"] = json!("env:RAGREP_LOCAL_HTTP_ROTATED_CREDENTIAL");
    let rotated = http
        .put(format!("{address}/v1/settings"))
        .bearer_auth("local-http-test-service")
        .json(&settings)
        .send()
        .await
        .unwrap();
    let rotated_status = rotated.status();
    let rotated_body: Value = rotated.json().await.unwrap();
    assert!(rotated_status.is_success(), "credential rotation must not invalidate populated profile identity: {rotated_status} {rotated_body}");
    let response = http.post(format!("{address}/v1/search"))
        .bearer_auth("local-http-test-service")
        .json(&json!({"query":"rotated loopback retrieval evidence","mode":"semantic","sourceIds":["docs"]}))
        .send().await.unwrap();
    assert!(response.status().is_success());
    let page: Value = response.json().await.unwrap();
    assert_eq!(page["results"].as_array().unwrap().len(), 1, "{page}");
    let expected_authorization = if provider == "gemini" {
        "local-http-rotated-secret"
    } else {
        "Bearer local-http-rotated-secret"
    };
    assert_eq!(
        observed.lock().unwrap().last().unwrap().0,
        expected_authorization
    );
    settings["localEmbedding"]["modelName"] = json!("different-model-identity");
    let changed = http
        .put(format!("{address}/v1/settings"))
        .bearer_auth("local-http-test-service")
        .json(&settings)
        .send()
        .await
        .unwrap();
    assert_eq!(
        changed.status().as_u16(),
        409,
        "changing vector identity must remain blocked for a populated profile"
    );
    let config = std::fs::read_to_string(root.path().join("profiles/local/config.toml")).unwrap();
    assert!(config.contains(&format!("{address}/internal/embedding/local")));
    assert!(!config.contains("local-http-fixture-secret"));
    input.shutdown().await.unwrap();
    drop(input);
    tokio::time::timeout(Duration::from_secs(15), child.wait())
        .await
        .unwrap()
        .unwrap();
    provider_task.abort();
}
