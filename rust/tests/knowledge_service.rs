//! Exercise the public service process with real managed engine workers.
use serde_json::{json, Value};
use std::process::Stdio;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin},
};

const MODEL_TEST_CREDENTIAL: &str = "ragrep-model-private-fixture-token";

struct Service {
    child: Child,
    input: Option<ChildStdin>,
    url: String,
    http: reqwest::Client,
}
impl Service {
    async fn start(root: &std::path::Path) -> Self {
        Self::start_with_options(root, None, None).await
    }

    async fn start_with_options(
        root: &std::path::Path,
        log: Option<&std::path::Path>,
        platform_socket: Option<&std::path::Path>,
    ) -> Self {
        let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_ragrep"));
        command.stderr(match log {
            Some(path) => Stdio::from(std::fs::File::create(path).unwrap()),
            None => Stdio::null(),
        });
        if log.is_some() {
            command
                .env("RUST_LOG", "trace")
                .env("RAGREP_MODEL_TEST_CREDENTIAL", MODEL_TEST_CREDENTIAL);
        }
        if let Some(socket) = platform_socket {
            command
                .env("RAGREP_PLATFORM_SOCKET", socket)
                .env("RAGREP_PLATFORM_TOKEN", "platform-fixture");
        }
        Self::start_with_command(root, command).await
    }

    async fn start_with_command(
        root: &std::path::Path,
        mut command: tokio::process::Command,
    ) -> Self {
        command
            .args([
                "service",
                "--port",
                "0",
                "--ready-json",
                "--exit-on-stdin-eof",
                "--data-dir",
            ])
            .arg(root)
            .env("RAGREP_SERVICE_TOKEN", "service-fixture")
            .env("RAGREP_NO_DOTENV", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true);
        let mut child = command.spawn().unwrap();
        let input = child.stdin.take();
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            reader.read_line(&mut line),
        )
        .await
        .unwrap()
        .unwrap();
        let ready: Value = serde_json::from_str(&line).unwrap();
        Self {
            child,
            input,
            url: ready["address"].as_str().unwrap().into(),
            http: reqwest::Client::new(),
        }
    }
    async fn call(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        let response = self
            .http
            .request(method.parse().unwrap(), format!("{}{}", self.url, path))
            .bearer_auth("service-fixture")
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        let value = response.json().await.unwrap();
        (status, value)
    }
    async fn ready(&self) {
        for _ in 0..100 {
            let (_, v) = self.call("GET", "/v1/readiness/docs", Value::Null).await;
            if v["pending"] == false {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        panic!("publication did not settle");
    }
    async fn stop(mut self) {
        if let Some(mut input) = self.input.take() {
            input.shutdown().await.unwrap();
            drop(input);
        }
        tokio::time::timeout(std::time::Duration::from_secs(15), self.child.wait())
            .await
            .unwrap()
            .unwrap();
    }
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
#[tokio::test]
async fn managed_chrome_source_uses_profile_paths_without_widening_other_plugin_environments() {
    use std::{fs, path::Path, time::Duration};

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let plugin_root = root.join("plugins");
    let home = root.join("home");
    let paths = std::collections::BTreeMap::from([
        ("CHROME_USER_DATA_DIR", root.join("Chrome user data")),
        ("CHROME_CONFIG_HOME", root.join("Chrome config")),
        ("XDG_CONFIG_HOME", root.join("XDG config")),
        ("LOCALAPPDATA", root.join("Local app data")),
    ]);
    let default_profile = if cfg!(target_os = "linux") {
        root.join("Chrome user data/Default")
    } else if cfg!(target_os = "windows") {
        root.join("Local app data/Google/Chrome/User Data/Default")
    } else {
        home.join("Library/Application Support/Google/Chrome/Default")
    };
    let explicit_profile = root.join("Explicit profile");
    for (profile, title) in [
        (&default_profile, "defaultbookmark"),
        (&explicit_profile, "explicitbookmark"),
    ] {
        fs::create_dir_all(profile).unwrap();
        fs::write(
            profile.join("Bookmarks"),
            json!({"roots":{"bar":{"children":[{
                "type":"url","id":"1","name":title,"url":"https://fixture.invalid/"
            }]}}})
            .to_string(),
        )
        .unwrap();
    }

    // Check the process environment before running the bundled adapter.
    let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../plugins");
    let sdk = reqwest::Url::from_file_path(bundled.join("sdk/index.mjs")).unwrap();
    let adapter = reqwest::Url::from_file_path(bundled.join("chrome-bookmarks/main.mjs")).unwrap();
    let manifest: Value =
        serde_json::from_slice(&fs::read(bundled.join("chrome-bookmarks/plugin.json")).unwrap())
            .unwrap();
    let expected_paths = serde_json::to_string(&paths).unwrap();
    for id in ["chrome-bookmarks", "unrelated-fixture"] {
        let package = plugin_root.join(id);
        fs::create_dir_all(&package).unwrap();
        let mut manifest = manifest.clone();
        manifest["id"] = json!(id);
        fs::write(package.join("plugin.json"), manifest.to_string()).unwrap();
        let entrypoint = format!(
            r#"import assert from "node:assert/strict";
import {{ main }} from "{sdk}";
import {{ ChromeBookmarksSource }} from "{adapter}";
for (const [key, value] of Object.entries({expected_paths})) {{
  assert.equal(process.env[key], {is_chrome} ? value : undefined, key);
}}
for (const key of ["RAGREP_SERVICE_TOKEN", "RAGREP_AUTH_TOKEN", "OPENAI_API_KEY",
  "RAGREP_CREDENTIAL_BROKER_TOKEN", "RAGREP_TEST_UNRELATED_ENV"]) {{
  assert.equal(process.env[key], undefined, key);
}}
main(import.meta.url, new ChromeBookmarksSource());
"#,
            is_chrome = id == "chrome-bookmarks"
        );
        fs::write(package.join("main.mjs"), entrypoint).unwrap();
    }

    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_ragrep"));
    command
        .env("HOME", home)
        .env("RAGREP_PLUGINS_DIR", plugin_root)
        .env("OPENAI_API_KEY", "embedding-credential-fixture")
        .env("RAGREP_TEST_UNRELATED_ENV", "unrelated-fixture")
        .env_remove("RAGREP_NODE_PATH")
        .envs(paths)
        .stderr(Stdio::null());
    let service = Service::start_with_command(&root.join("service"), command).await;
    let (status, mut settings) = service.call("GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, 200);
    settings["localEmbedding"] = json!({"provider":"hash","modelName":"test"});
    let (status, body) = service.call("PUT", "/v1/settings", settings).await;
    assert_eq!(status, 200, "{body}");
    for (id, plugin, title, profile) in [
        ("default", "chrome-bookmarks", "defaultbookmark", None),
        (
            "explicit",
            "chrome-bookmarks",
            "explicitbookmark",
            Some(&explicit_profile),
        ),
        (
            "unrelated",
            "unrelated-fixture",
            "explicitbookmark",
            Some(&explicit_profile),
        ),
    ] {
        let mut config = json!({"fetchPages":false});
        if let Some(profile) = profile {
            config["profiles"] = json!([profile.join("Bookmarks")]);
        }
        let route = format!("/v1/sources/{id}");
        let (status, body) = service
            .call(
                "PUT",
                &route,
                json!({"name":id,"pluginId":plugin,"config":config}),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let (status, source) = service.call("GET", &route, Value::Null).await;
                assert_eq!(status, 200, "{source}");
                assert_ne!(source["state"], "failed", "{source}");
                if source["state"] == "ready" {
                    assert_eq!(source["records"], 1, "{source}");
                    return;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("bookmark from source {id} did not publish"));
        let (status, page) = service
            .call(
                "POST",
                "/v1/search",
                json!({"query":title,"mode":"lexical","sourceIds":[id]}),
            )
            .await;
        assert_eq!(status, 200, "{page}");
        assert_eq!(page["results"][0]["title"], title, "{page}");
    }
    service.stop().await;
}

#[tokio::test]
async fn service_records_snapshots_policy_restart_and_cli_share_contract() {
    let temp = tempfile::tempdir().unwrap();
    let service = Service::start(temp.path()).await;
    let unauth = service
        .http
        .get(format!("{}/v1/settings", service.url))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);
    let (status, mut settings) = service.call("GET", "/v1/settings", Value::Null).await;
    assert_eq!(status, 200);
    settings["localEmbedding"] = json!({"provider":"hash","modelName":"test"});
    assert_eq!(service.call("PUT", "/v1/settings", settings).await.0, 200);
    let mut source = json!({"name":"Docs","pluginId":"records","profile":"local","enabled":true,"config":{},"policy":{"cloudContext":false,"spotlight":false}});
    let (status, value) = service
        .call("PUT", "/v1/sources/docs", source.clone())
        .await;
    assert_eq!(status, 200, "{value}");
    let batch = json!({"sourceId":"docs","upsert":[{"id":"one","title":"Alpha","content":"shared retrieval alpha evidence"},{"id":"two","title":"Beta","content":"shared retrieval beta evidence"}],"idempotencyKey":"insert-1"});
    let (status, receipt) = service.call("POST", "/v1/records", batch.clone()).await;
    assert_eq!(status, 200, "{receipt}");
    assert_eq!(service.call("POST", "/v1/records", batch).await.1, receipt);
    assert_eq!(
        service
            .call(
                "POST",
                "/v1/records",
                json!({"sourceId":"docs","upsert":[],"idempotencyKey":"insert-1"})
            )
            .await
            .0,
        409
    );
    service.ready().await;
    let query = json!({"query":"shared","mode":"lexical","pageSize":1});
    let (status, page) = service.call("POST", "/v1/search", query.clone()).await;
    assert_eq!(status, 200, "{page}");
    assert_eq!(page["results"].as_array().unwrap().len(), 1, "{page}");
    let citation = page["results"][0]["citationId"].as_str().unwrap();
    let (_, evidence) = service
        .call("GET", &format!("/v1/evidence/{citation}"), Value::Null)
        .await;
    let cursor = page["nextCursor"].as_str().unwrap();
    let (_, next) = service
        .call("GET", &format!("/v1/pages?cursor={cursor}"), Value::Null)
        .await;
    assert_ne!(page["results"][0]["id"], next["results"][0]["id"]);
    let second_citation = next["results"][0]["citationId"].as_str().unwrap();
    for verdict in ["relevant", "helpful"] {
        assert_eq!(
            service
                .call(
                    "POST",
                    "/v1/feedback",
                    json!({"citationId":second_citation,"query":"shared","verdict":verdict})
                )
                .await
                .0,
            200
        );
    }
    let (_, learned) = service.call("POST", "/v1/search", query.clone()).await;
    assert_eq!(
        learned["results"][0]["record"], next["results"][0]["record"],
        "Answer feedback must not erase the relevance judgment"
    );
    assert_eq!(
        service.call("DELETE", "/v1/feedback", Value::Null).await.0,
        200
    );
    let (_, empty) = service
        .call(
            "POST",
            "/v1/search",
            json!({"query":"shared","mode":"lexical","sourceIds":[]}),
        )
        .await;
    assert!(empty["results"].as_array().unwrap().is_empty());
    assert!(empty["latencyMs"].as_f64().unwrap() > 0.0);
    let cli = tokio::process::Command::new(env!("CARGO_BIN_EXE_ragrep"))
        .args(["search", "shared", "--mode", "lexical", "--json"])
        .env("RAGREP_SERVICE_URL", &service.url)
        .env("RAGREP_SERVICE_TOKEN", "service-fixture")
        .output()
        .await
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let cli: Value = serde_json::from_slice(&cli.stdout).unwrap();
    assert_eq!(cli["results"].as_array().unwrap().len(), 2);
    service.call("POST","/v1/records",json!({"sourceId":"docs","upsert":[{"id":"one","title":"Changed","content":"new content"}],"idempotencyKey":"insert-2"})).await;
    service.ready().await;
    assert_eq!(
        service
            .call("GET", &format!("/v1/evidence/{citation}"), Value::Null)
            .await
            .1,
        evidence,
        "Evidence must retain the retrieved revision"
    );
    source["enabled"] = json!(false);
    assert_eq!(service.call("PUT", "/v1/sources/docs", source).await.0, 200);
    assert_eq!(
        service
            .call("GET", &format!("/v1/evidence/{citation}"), Value::Null)
            .await
            .0,
        410
    );
    service.stop().await;
    let restarted = Service::start(temp.path()).await;
    assert_eq!(
        restarted
            .call("GET", "/v1/sources/docs", Value::Null)
            .await
            .1["enabled"],
        false
    );
    restarted.stop().await;
}

#[tokio::test]
async fn source_summaries_and_cached_native_counts_preserve_source_contracts() {
    let temp = tempfile::tempdir().unwrap();
    let service = Service::start(temp.path()).await;
    for (id, enabled) in [("summary", true), ("archive", false)] {
        let (status, value) = service
            .call(
                "PUT",
                &format!("/v1/sources/{id}"),
                json!({"name":id,"pluginId":"records","enabled":enabled,"config":{"internal":"fixture"}}),
            )
            .await;
        assert_eq!(status, 200, "{value}");
        assert_eq!(value["records"], 0);
    }

    let (status, summary) = service
        .call("GET", "/v1/source-summaries", Value::Null)
        .await;
    assert_eq!(status, 200);
    assert!(summary["catalogRevision"].as_u64().unwrap() >= 2);
    assert_eq!(
        summary["sources"],
        json!([
            {"id":"archive","name":"archive","enabled":false,"policy":{"cloudContext":false,"spotlight":false}},
            {"id":"summary","name":"summary","enabled":true,"policy":{"cloudContext":false,"spotlight":false}}
        ])
    );

    // Model the two raw profiles during a placement change. A record can
    // appear in both until the old profile's copy is removed.
    let replace_raw = |profile: &str, records: &[(&str, &str)]| {
        let dir = temp.path().join(format!("profiles/{profile}/raw/personal"));
        std::fs::create_dir_all(&dir).unwrap();
        let body = records
            .iter()
            .map(|(id, source)| {
                json!({"id":id,"content":"fixture","metadata":{"source_id":source}}).to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        let next = dir.join("records.next");
        std::fs::write(&next, body).unwrap();
        std::fs::rename(next, dir.join("records.jsonl")).unwrap();
    };
    replace_raw("local", &[("shared", "summary"), ("stored", "archive")]);
    replace_raw("cloud", &[("shared", "summary"), ("remote", "summary")]);
    let (status, sources) = service.call("GET", "/v1/sources", Value::Null).await;
    assert_eq!(status, 200, "{sources}");
    assert_eq!(sources["sources"][0]["state"], "paused");
    assert_eq!(sources["sources"][0]["records"], 1);
    assert_eq!(sources["sources"][1]["records"], 2);

    let (status, detail) = service
        .call("GET", "/v1/sources/summary", Value::Null)
        .await;
    assert_eq!(status, 200);
    assert_eq!(detail["id"], "summary");
    assert_eq!(detail["records"], 2);

    // Replacing either file invalidates its counts, including deletions.
    replace_raw("local", &[("new", "summary"), ("stored", "archive")]);
    replace_raw("cloud", &[]);
    let (_, detail) = service
        .call("GET", "/v1/sources/summary", Value::Null)
        .await;
    assert_eq!(detail["records"], 1);
    service.stop().await;
}

#[tokio::test]
async fn search_latencies_include_expansion_and_freeze_earliest_fanout_completion() {
    use axum::{routing::post, Json, Router};
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::{Duration, Instant},
    };
    let queries = Arc::new(AtomicUsize::new(0));
    let observed = queries.clone();
    let expanded = Arc::new(tokio::sync::Notify::new());
    let mock = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(80)).await;
                Json(json!({
                    "id":"latency-expansion","object":"chat.completion","created":1,
                    "model":"fixture","choices":[{"index":0,"message":{
                        "role":"assistant","content":"{\"queries\":[\"latency-expanded\"]}"
                    },"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}
                }))
            }),
        )
        .route(
            "/v1/embeddings",
            post(move |Json(body): Json<Value>| {
                let observed = observed.clone();
                let expanded = expanded.clone();
                async move {
                    let inputs = body["input"].as_array().unwrap();
                    match inputs.first().and_then(Value::as_str) {
                        Some("latency-probe") => {
                            observed.fetch_add(1, Ordering::Relaxed);
                            // The original leg finishes after the expanded leg,
                            // even though its fusion weight is higher.
                            tokio::time::timeout(Duration::from_secs(5), expanded.notified())
                                .await
                                .unwrap();
                            tokio::time::sleep(Duration::from_millis(200)).await;
                        }
                        Some("latency-expanded") => {
                            observed.fetch_add(1, Ordering::Relaxed);
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            expanded.notify_one();
                        }
                        _ => {}
                    }
                    Json(
                        json!({"data":inputs.iter().enumerate().map(|(index,_)|json!({
                        "index":index,"embedding":[1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
                    })).collect::<Vec<_>>()}),
                    )
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let provider = tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });
    let temp = tempfile::tempdir().unwrap();
    let service = Service::start(temp.path()).await;
    let (_, mut settings) = service.call("GET", "/v1/settings", Value::Null).await;
    settings["localEmbedding"] =
        json!({"provider":"openai","modelName":"fixture","baseUrl":base,"dim":8});
    settings["providerModel"] = json!({"baseUrl":base,"model":"fixture"});
    settings["liveSearch"] =
        json!({"enabled":true,"target":"provider","debounceMs":700,"minChars":3});
    assert_eq!(service.call("PUT", "/v1/settings", settings).await.0, 200);
    assert_eq!(
        service
            .call(
                "PUT",
                "/v1/sources/docs",
                json!({"name":"Docs","pluginId":"records"})
            )
            .await
            .0,
        200
    );
    assert_eq!(
        service
            .call(
                "POST",
                "/v1/records",
                json!({
                    "sourceId":"docs","idempotencyKey":"latency-seed","upsert":[
                        {"id":"one","content":"first latency evidence"},
                        {"id":"two","content":"second latency evidence"}
                    ]
                })
            )
            .await
            .0,
        200
    );
    service.ready().await;
    let started = Instant::now();
    let (status, page) = service
        .call(
            "POST",
            "/v1/search",
            json!({
                "query":"latency-probe","mode":"semantic","experience":"liveEnhanced","pageSize":1
            }),
        )
        .await;
    let request_ms = started.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(status, 200, "{page}");
    assert_eq!(
        page["queries"],
        json!(["latency-probe", "latency-expanded"])
    );
    assert_eq!(page["results"].as_array().unwrap().len(), 1, "{page}");
    let total = page["latencyMs"].as_f64().unwrap();
    let item = page["results"][0]["latencyMs"].as_f64().unwrap();
    assert!(item >= 100.0, "Item timing must include expansion: {page}");
    assert!(
        total >= item + 125.0,
        "Deduplicated items must retain the earlier expanded leg timing: {page}"
    );
    assert!(total <= request_ms, "{page}; request={request_ms}");
    assert_eq!(queries.load(Ordering::Relaxed), 2);
    let cursor = page["nextCursor"].as_str().unwrap();
    let (_, next) = service
        .call("GET", &format!("/v1/pages?cursor={cursor}"), Value::Null)
        .await;
    assert_eq!(next["latencyMs"], page["latencyMs"]);
    assert_eq!(
        next["results"][0]["latencyMs"],
        page["results"][0]["latencyMs"]
    );
    assert_ne!(next["results"][0]["record"], page["results"][0]["record"]);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        service
            .call("GET", &format!("/v1/pages?cursor={cursor}"), Value::Null)
            .await
            .1,
        next
    );
    assert_eq!(
        queries.load(Ordering::Relaxed),
        2,
        "Paging must not rerun retrieval"
    );
    service.stop().await;
    provider.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn enhanced_search_retrieves_all_three_source_scoped_query_legs() {
    use axum::{routing::post, Json, Router};
    use std::{
        sync::{Arc, Mutex},
        time::Duration,
    };

    const QUERIES: [&str; 3] = ["admission-original", "admission-first", "admission-second"];
    let observed = Arc::new(Mutex::new(Vec::new()));
    let arrivals = observed.clone();
    let overlap = Arc::new(tokio::sync::Barrier::new(2));
    let mock = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id":"admission-expansion","object":"chat.completion","created":1,
                    "model":"fixture","choices":[{"index":0,"message":{
                        "role":"assistant","content":json!({"queries":&QUERIES[1..]}).to_string()
                    },"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}
                }))
            }),
        )
        .route(
            "/v1/embeddings",
            post(move |Json(body): Json<Value>| {
                let arrivals = arrivals.clone();
                let overlap = overlap.clone();
                async move {
                    let inputs = body["input"].as_array().unwrap();
                    if let Some(query) = inputs
                        .first()
                        .and_then(Value::as_str)
                        .filter(|query| QUERIES.contains(query))
                    {
                        let position = {
                            let mut arrivals = arrivals.lock().unwrap();
                            arrivals.push(query.to_owned());
                            arrivals.len()
                        };
                        if position <= 2 {
                            // Hold both admitted searches while the remaining leg queues.
                            tokio::time::timeout(Duration::from_secs(4), overlap.wait())
                                .await
                                .unwrap();
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                    }
                    Json(
                        json!({"data":inputs.iter().enumerate().map(|(index,_)|json!({
                        "index":index,"embedding":[1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
                    })).collect::<Vec<_>>()}),
                    )
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let provider = tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

    let temp = tempfile::tempdir_in("/tmp").unwrap();
    let socket = temp.path().join("platform.sock");
    let platform = tokio::net::UnixListener::bind(&socket).unwrap();
    let local_url = base.clone();
    let host = tokio::spawn(async move {
        let status = json!({"result":{"running":true,"localOnly":true,"baseUrl":local_url}});
        let model_reply = format!("{status}\n");
        loop {
            let (stream, _) = platform.accept().await.unwrap();
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            let request: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(request["token"], "platform-fixture");
            let reply = match request["action"].as_str() {
                Some("localModel.start") => model_reply.as_str(),
                Some("spotlight.remove") => "{\"result\":{\"removed\":true}}\n",
                action => panic!("unexpected platform operation {action:?}"),
            };
            stream.get_mut().write_all(reply.as_bytes()).await.unwrap();
        }
    });
    let service = Service::start_with_options(temp.path(), None, Some(&socket)).await;
    let (_, mut settings) = service.call("GET", "/v1/settings", Value::Null).await;
    settings["localEmbedding"] =
        json!({"provider":"openai","modelName":"fixture","baseUrl":base,"dim":8});
    assert_eq!(service.call("PUT", "/v1/settings", settings).await.0, 200);
    assert_eq!(
        service
            .call(
                "PUT",
                "/v1/sources/docs",
                json!({"name":"Docs","pluginId":"records"}),
            )
            .await
            .0,
        200
    );
    assert_eq!(
        service
            .call(
                "POST",
                "/v1/records",
                json!({"sourceId":"docs","idempotencyKey":"admission-seed","upsert":[
                    {"id":"one","content":"source-scoped search evidence"}
                ]}),
            )
            .await
            .0,
        200
    );
    service.ready().await;
    let (status, page) = service
        .call(
            "POST",
            "/v1/search",
            json!({"query":QUERIES[0],"mode":"semantic","experience":"enhanced","sourceIds":["docs"]}),
        )
        .await;
    assert_eq!(status, 200, "{page}");
    assert_eq!(page["queries"], json!(QUERIES));
    assert_eq!(page["results"].as_array().unwrap().len(), 1, "{page}");
    assert!(
        page["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .all(|warning| warning["code"] != "engineUnavailable"),
        "{page}"
    );
    let mut arrivals = observed.lock().unwrap().clone();
    arrivals.sort();
    let mut expected = QUERIES;
    expected.sort();
    assert_eq!(
        arrivals, expected,
        "each expanded query must reach the worker"
    );
    service.stop().await;
    host.abort();
    provider.abort();
}

#[tokio::test]
async fn ask_streams_grounded_evidence_and_cancels() {
    use axum::{response::IntoResponse, routing::post, Json, Router};
    use futures_util::StreamExt;
    let model = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = model.local_addr().unwrap();
    let provider = tokio::spawn(async move {
        let router = Router::new().route(
            "/chat/completions",
            post(|headers: axum::http::HeaderMap, Json(request): Json<Value>| async move {
                assert!(
                    headers.get("authorization").and_then(|value| value.to_str().ok())
                        .is_some_and(|value| value == format!("Bearer {MODEL_TEST_CREDENTIAL}")),
                    "Provider fixture did not receive the configured credential"
                );
                assert_eq!(request["stream"], true);
                assert!(request["messages"].as_array().unwrap().iter().any(|message| {
                    let content = &message["content"];
                    content.as_str().is_some_and(|text| text.contains("canonical service evidence"))
                        || content.as_array().is_some_and(|parts| parts.iter().any(|part| {
                            part["text"].as_str().is_some_and(|text| text.contains("canonical service evidence"))
                        }))
                }));
                let chunks = tokio_stream::wrappers::IntervalStream::new(
                    tokio::time::interval(std::time::Duration::from_millis(150)),
                )
                .take(4)
                .enumerate()
                .map(|(index, _)| {
                    let value = if index < 3 {
                        let delta = match index {
                            0 => json!({"content":"Grounded "}),
                            1 => json!({"content":"answer [1]."}),
                            _ => json!({}),
                        };
                        format!(
                            "data: {}\n\n",
                            json!({
                                "id":"chatcmpl-grounded","object":"chat.completion.chunk",
                                "created":1,"model":"fixture",
                                "choices":[{"index":0,"delta":delta,"finish_reason":if index < 2 { Value::Null } else { json!("stop") }}]
                            })
                        )
                    } else {
                        "data: [DONE]\n\n".into()
                    };
                    Ok::<_, std::convert::Infallible>(value)
                });
                (
                    [("content-type", "text/event-stream")],
                    axum::body::Body::from_stream(chunks),
                )
                    .into_response()
            }),
        );
        axum::serve(model, router).await.unwrap();
    });
    let temp = tempfile::tempdir().unwrap();
    let log_path = temp.path().join("trace.log");
    let service = Service::start_with_options(temp.path(), Some(&log_path), None).await;
    let (_, mut settings) = service.call("GET", "/v1/settings", Value::Null).await;
    settings["localEmbedding"] = json!({"provider":"hash","modelName":"test"});
    settings["providerModel"] = json!({"baseUrl":format!("http://{address}"),"model":"fixture","credentialRef":"env:RAGREP_MODEL_TEST_CREDENTIAL"});
    // Older clients can still send retired settings keys.
    const RETIRED_SETTINGS_KEY: &str = "uptodoStoreIdentity";
    settings["screenshotFolder"] = json!("/screenshots");
    settings[RETIRED_SETTINGS_KEY] = json!("store");
    let (status, saved) = service.call("PUT", "/v1/settings", settings).await;
    assert_eq!(status, 200);
    assert!(saved.get(RETIRED_SETTINGS_KEY).is_none(), "{saved}");
    assert_eq!(
        service
            .call(
                "PUT",
                "/v1/sources/docs",
                json!({"name":"Docs","pluginId":"records","policy":{"cloudContext":true}})
            )
            .await
            .0,
        200
    );
    assert_eq!(service.call("POST","/v1/records",json!({"sourceId":"docs","upsert":[{"id":"one","content":"canonical service evidence"}],"idempotencyKey":"seed"})).await.0,200);
    service.ready().await;
    let request = json!({"question":"canonical service evidence","target":"provider"});
    let response = service
        .http
        .post(format!("{}/v1/ask", service.url))
        .bearer_auth("service-fixture")
        .json(&request)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let text = response.text().await.unwrap();
    let events = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        events.last().unwrap()["data"]["status"],
        "complete",
        "{text}"
    );
    assert_eq!(
        events.iter().filter(|e| e["type"] == "answerDelta").count(),
        2,
        "{text}"
    );
    assert!(events
        .iter()
        .any(|e| e["type"] == "citation" && e["data"]["excerpt"] == "canonical service evidence"));
    let page = &events.iter().find(|e| e["type"] == "results").unwrap()["data"];
    let total = page["latencyMs"].as_f64().unwrap();
    assert!(total > 0.0);
    for hit in page["results"].as_array().unwrap() {
        let latency = hit["latencyMs"].as_f64().unwrap();
        assert!(latency > 0.0 && latency <= total, "{page}");
    }
    assert!(events.iter().all(|e| e["type"] != "proposal"), "{text}");
    let response = service
        .http
        .post(format!("{}/v1/ask", service.url))
        .bearer_auth("service-fixture")
        .json(&request)
        .send()
        .await
        .unwrap();
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    let mut cancelled = false;
    while let Some(chunk) = stream.next().await {
        bytes.extend_from_slice(&chunk.unwrap());
        let text = String::from_utf8_lossy(&bytes);
        if !cancelled && text.contains("answerDelta") {
            let event = text
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .find_map(|l| serde_json::from_str::<Value>(l).ok())
                .unwrap();
            let id = event["operationId"].as_str().unwrap();
            assert_eq!(
                service
                    .call("POST", &format!("/v1/operations/{id}/cancel"), json!({}))
                    .await
                    .0,
                200
            );
            cancelled = true;
        }
    }
    let text = String::from_utf8(bytes).unwrap();
    assert!(cancelled);
    assert!(text.contains("cancelled"), "{text}");
    service.stop().await;
    provider.abort();
    let logs = std::fs::read_to_string(log_path).unwrap();
    assert!(
        logs.contains("starting new connection"),
        "TRACE capture must retain ordinary connection diagnostics"
    );
    assert!(
        logs.contains("embed started:"),
        "Service capture must retain engine diagnostics"
    );
    for marker in [
        "canonical service evidence",
        "Grounded ",
        "answer [1].",
        MODEL_TEST_CREDENTIAL,
    ] {
        assert!(
            !logs.contains(marker),
            "Private model content appeared in process diagnostics"
        );
    }
}

#[tokio::test]
async fn empty_profile_model_change_retires_incompatible_index_before_reuse() {
    let temp = tempfile::tempdir().unwrap();
    let service = Service::start(temp.path()).await;
    let (_, mut settings) = service.call("GET", "/v1/settings", Value::Null).await;
    settings["localEmbedding"] = json!({"provider":"hash","modelName":"first-model"});
    assert_eq!(
        service
            .call("PUT", "/v1/settings", settings.clone())
            .await
            .0,
        200
    );
    let source = json!({"name":"Docs","pluginId":"records"});
    assert_eq!(
        service
            .call("PUT", "/v1/sources/docs", source.clone())
            .await
            .0,
        200
    );
    assert_eq!(service.call("POST", "/v1/records", json!({"sourceId":"docs","idempotencyKey":"first","upsert":[{"id":"old","content":"obsolete index content"}]})).await.0, 200);
    service.ready().await;
    assert_eq!(
        service
            .call("DELETE", "/v1/sources/docs", Value::Null)
            .await
            .0,
        200
    );
    settings["localEmbedding"]["modelName"] = json!("second-model");
    assert_eq!(service.call("PUT", "/v1/settings", settings).await.0, 200);
    assert_eq!(service.call("PUT", "/v1/sources/docs", source).await.0, 200);
    assert_eq!(service.call("POST", "/v1/records", json!({"sourceId":"docs","idempotencyKey":"second","upsert":[{"id":"new","content":"replacement model content"}]})).await.0, 200);
    service.ready().await;
    let (_, obsolete) = service
        .call(
            "POST",
            "/v1/search",
            json!({"query":"obsolete","mode":"lexical"}),
        )
        .await;
    assert!(obsolete["results"].as_array().unwrap().is_empty());
    let (_, replacement) = service
        .call(
            "POST",
            "/v1/search",
            json!({"query":"replacement","mode":"lexical"}),
        )
        .await;
    assert_eq!(replacement["results"][0]["record"]["externalId"], "new");
    assert_eq!(
        std::fs::read_dir(temp.path().join("profiles/local/retired"))
            .unwrap()
            .count(),
        1
    );
    service.stop().await;
}
