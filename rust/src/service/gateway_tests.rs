//! Model-adapter regressions against real loopback HTTP and platform sockets.
//! These fixtures exercise the dispatch boundary rather than mocking Rig.
use super::*;
use axum::{
    body::{Body, Bytes},
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
    Json, Router,
};
use std::{collections::VecDeque, convert::Infallible, sync::Mutex, time::Duration};
use tokio::sync::{mpsc, Notify};

const DEADLINE: Duration = Duration::from_secs(2);

#[derive(Clone, Debug)]
struct Request {
    path: String,
    authorization: Option<String>,
    api_key: Option<String>,
    anthropic_version: Option<String>,
    body: Value,
}

enum Reply {
    Json(Value),
    Stream {
        chunks: Vec<(Duration, Vec<u8>)>,
        hold_open: bool,
    },
    WaitHeaders,
    Error(StatusCode),
    Redirect(String),
}

impl Reply {
    fn stream(frames: impl IntoIterator<Item = String>) -> Self {
        Self::Stream {
            chunks: frames
                .into_iter()
                .map(|frame| (Duration::ZERO, frame.into_bytes()))
                .collect(),
            hold_open: false,
        }
    }

    async fn response(self) -> Response {
        match self {
            Self::Json(value) => Json(value).into_response(),
            Self::WaitHeaders => std::future::pending().await,
            Self::Error(status) => (
                status,
                Json(json!({"error":{"message":"fixture provider failure","type":"server_error"}})),
            )
                .into_response(),
            Self::Redirect(location) => {
                (StatusCode::TEMPORARY_REDIRECT, [("location", location)]).into_response()
            }
            Self::Stream { chunks, hold_open } => {
                let stream = futures_util::stream::unfold(
                    (chunks.into_iter(), hold_open),
                    |(mut chunks, hold_open)| async move {
                        match chunks.next() {
                            Some((delay, chunk)) => {
                                if !delay.is_zero() {
                                    tokio::time::sleep(delay).await;
                                }
                                Some((Ok::<_, Infallible>(Bytes::from(chunk)), (chunks, hold_open)))
                            }
                            None if hold_open => std::future::pending().await,
                            None => None,
                        }
                    },
                );
                (
                    [("content-type", "text/event-stream")],
                    Body::from_stream(stream),
                )
                    .into_response()
            }
        }
    }
}

struct ModelServer {
    base_url: String,
    requests: Arc<Mutex<Vec<Request>>>,
    arrived: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

impl ModelServer {
    async fn start(replies: Vec<Reply>) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let arrived = Arc::new(Notify::new());
        let replies = Arc::new(Mutex::new(VecDeque::from(replies)));
        let seen = requests.clone();
        let signal = arrived.clone();
        let router = Router::new().fallback(
            move |uri: Uri, headers: HeaderMap, Json(body): Json<Value>| {
                let seen = seen.clone();
                let signal = signal.clone();
                let replies = replies.clone();
                async move {
                    seen.lock().unwrap().push(Request {
                        path: uri.path().into(),
                        authorization: headers
                            .get("authorization")
                            .map(|value| value.to_str().unwrap().to_owned()),
                        api_key: headers
                            .get("x-api-key")
                            .map(|value| value.to_str().unwrap().to_owned()),
                        anthropic_version: headers
                            .get("anthropic-version")
                            .map(|value| value.to_str().unwrap().to_owned()),
                        body,
                    });
                    signal.notify_one();
                    let reply = replies
                        .lock()
                        .unwrap()
                        .pop_front()
                        .unwrap_or(Reply::Error(StatusCode::INTERNAL_SERVER_ERROR));
                    reply.response().await
                }
            },
        );
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            base_url: format!("http://{address}/custom/v1"),
            requests,
            arrived,
            task,
        }
    }

    fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }

    async fn wait_requests(&self, count: usize) {
        tokio::time::timeout(DEADLINE, async {
            loop {
                let notification = self.arrived.notified();
                if self.requests.lock().unwrap().len() >= count {
                    return;
                }
                notification.await;
            }
        })
        .await
        .expect("model request did not arrive");
    }
}

impl Drop for ModelServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Fixture {
    _directory: tempfile::TempDir,
    catalog: Arc<Catalog>,
    gateway: Arc<ModelGateway>,
}

impl Fixture {
    fn use_model(&self, provider: ModelProvider, model: &str) {
        self.catalog
            .transact(|data| {
                let connection = data.settings.provider_model.as_mut().unwrap();
                connection.provider = provider;
                connection.model = model.into();
                Ok(())
            })
            .unwrap();
    }

    fn provider(server: &ModelServer) -> Self {
        Self::with_platform(server, Platform::default(), None)
    }

    fn with_platform(
        server: &ModelServer,
        platform: Platform,
        credential_ref: Option<&str>,
    ) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let catalog = Arc::new(Catalog::open(directory.path().join("catalog.json")).unwrap());
        catalog
            .transact(|data| {
                data.settings.provider_model = Some(ModelConnection {
                    provider: ModelProvider::Openai,
                    base_url: server.base_url.clone(),
                    model: "fixture-model".into(),
                    credential_ref: credential_ref.map(str::to_owned),
                });
                // As the startup migration binds settings saved before bindings.
                data.credential_origins.extend(key_uses(&data.settings));
                Ok(())
            })
            .unwrap();
        let gateway = Arc::new(ModelGateway::new(catalog.clone(), platform).unwrap());
        Self {
            _directory: directory,
            catalog,
            gateway,
        }
    }
}

fn policy(cloud_context: bool) -> RecordPolicy {
    RecordPolicy {
        local_embedding: true,
        cloud_context,
        spotlight: false,
        lineage: vec![],
    }
}

fn messages() -> Value {
    json!([
        {"role":"system","content":"Answer from the supplied evidence."},
        {"role":"user","content":"Earlier question"},
        {"role":"assistant","content":"Earlier answer"},
        {"role":"user","content":"Current question 📝"}
    ])
}

fn message_text(message: &Value) -> String {
    match &message["content"] {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                assert_eq!(part["type"], "text");
                part["text"].as_str().unwrap()
            })
            .collect::<Vec<_>>()
            .concat(),
        other => panic!("unexpected message content: {other}"),
    }
}

fn completion(text: &str) -> Value {
    json!({
        "id":"chatcmpl-fixture","object":"chat.completion","created":1,
        "model":"fixture-model",
        "choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}
    })
}

fn anthropic_completion(text: &str) -> Value {
    json!({
        "id":"msg_fixture","type":"message","role":"assistant","model":"claude-haiku-5-5",
        "content":[{"type":"thinking","thinking":"private reasoning","signature":"fixture"},{"type":"text","text":text}],
        "stop_reason":"end_turn","stop_sequence":null,
        "usage":{"input_tokens":8,"output_tokens":4}
    })
}

fn anthropic_event(event: Value) -> String {
    format!(
        "event: {}\ndata: {event}\n\n",
        event["type"].as_str().unwrap()
    )
}

fn anthropic_start(text: &str) -> Vec<String> {
    vec![
        anthropic_event(json!({"type":"message_start","message":{
            "id":"msg_fixture","type":"message","role":"assistant","model":"claude-haiku-5-5",
            "content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":8,"output_tokens":0}
        }})),
        anthropic_event(
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
        ),
        anthropic_event(
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"private reasoning"}}),
        ),
        anthropic_event(
            json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"fixture"}}),
        ),
        anthropic_event(json!({"type":"content_block_stop","index":0})),
        anthropic_event(
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
        ),
        anthropic_event(
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":text}}),
        ),
    ]
}

fn anthropic_finish() -> Vec<String> {
    vec![
        anthropic_event(json!({"type":"content_block_stop","index":1})),
        anthropic_event(
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}}),
        ),
        anthropic_event(json!({"type":"message_stop"})),
    ]
}

fn delta(text: &str) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "id":"chatcmpl-fixture","object":"chat.completion.chunk","created":1,
            "model":"fixture-model",
            "choices":[{"index":0,"delta":{"content":text},"finish_reason":null}]
        })
    )
}

fn finish() -> String {
    format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({
            "id":"chatcmpl-fixture","object":"chat.completion.chunk","created":1,
            "model":"fixture-model",
            "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]
        })
    )
}

fn start_generation(
    gateway: Arc<ModelGateway>,
    cancel: Arc<AtomicBool>,
    output: mpsc::Sender<String>,
) -> tokio::task::JoinHandle<Result<String>> {
    tokio::spawn(async move {
        gateway
            .generate("provider", &policy(true), messages(), 0, &cancel, output)
            .await
    })
}

async fn settled(task: tokio::task::JoinHandle<Result<String>>) -> Result<String> {
    tokio::time::timeout(DEADLINE, task)
        .await
        .expect("dispatch did not release promptly")
        .unwrap()
}

async fn assert_permit_released(gateway: &ModelGateway) {
    let permit = tokio::time::timeout(DEADLINE, gateway.model_permit.clone().acquire_owned())
        .await
        .expect("model permit remained held")
        .unwrap();
    drop(permit);
    assert_eq!(gateway.model_permit.available_permits(), 1);
}

#[cfg(unix)]
struct PlatformServer {
    _directory: tempfile::TempDir,
    platform: Platform,
    local_running: Arc<AtomicBool>,
    requests: Arc<Mutex<Vec<Value>>>,
    task: tokio::task::JoinHandle<()>,
}

#[cfg(unix)]
impl PlatformServer {
    async fn start(local_url: String) -> Self {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        let path = directory.path().join("platform.sock");
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        let local_running = Arc::new(AtomicBool::new(true));
        let alive = local_running.clone();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        let task = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).await.unwrap();
                let request: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(request["token"], "platform-test");
                seen.lock().unwrap().push(request.clone());
                let result = match request["action"].as_str().unwrap() {
                    "credential.read" => {
                        assert_eq!(request["params"]["reference"], "provider-fixture");
                        json!({"credentials":{"apiKey":"provider-secret-fixture"}})
                    }
                    "localModel.start" => json!({
                        "running":alive.load(Ordering::Acquire),
                        "localOnly":true,"baseUrl":local_url
                    }),
                    action => panic!("unexpected platform operation {action}"),
                };
                let mut bytes = serde_json::to_vec(&json!({"result":result})).unwrap();
                bytes.push(b'\n');
                reader.get_mut().write_all(&bytes).await.unwrap();
            }
        });
        Self {
            _directory: directory,
            platform: Platform::test_socket(path),
            local_running,
            requests,
            task,
        }
    }
}

#[cfg(unix)]
impl Drop for PlatformServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[cfg(unix)]
#[tokio::test]
async fn dispatch_refuses_a_key_at_an_origin_it_is_not_bound_to() {
    let server = ModelServer::start(vec![Reply::Json(completion("unused"))]).await;
    let platform = PlatformServer::start(server.base_url.clone()).await;
    let fixture =
        Fixture::with_platform(&server, platform.platform.clone(), Some("provider-fixture"));
    fixture
        .catalog
        .transact(|data| {
            data.credential_origins.insert(
                "provider-fixture".into(),
                "https://elsewhere.example".into(),
            );
            Ok(())
        })
        .unwrap();
    let error = fixture
        .gateway
        .chat(
            "provider",
            &policy(true),
            messages(),
            false,
            0,
            &AtomicBool::new(false),
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, "policyChanged");
    assert!(server.requests().is_empty());
    assert!(platform.requests.lock().unwrap().is_empty());
}

#[cfg(unix)]
#[tokio::test]
async fn adapter_preserves_custom_base_credentials_and_structured_expansion() {
    let answer = r#"{"queries":["retrieval","hybrid search"]}"#;
    let server = ModelServer::start(vec![Reply::Json(completion(answer))]).await;
    let platform = PlatformServer::start(server.base_url.clone()).await;
    let fixture =
        Fixture::with_platform(&server, platform.platform.clone(), Some("provider-fixture"));
    let result = fixture
        .gateway
        .chat(
            "provider",
            &policy(true),
            messages(),
            true,
            0,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    assert_eq!(result, answer);
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.path, "/custom/v1/chat/completions");
    assert_eq!(
        request.authorization.as_deref(),
        Some("Bearer provider-secret-fixture")
    );
    assert_eq!(request.body["model"], "fixture-model");
    let expected = messages();
    let actual = request.body["messages"].as_array().unwrap();
    assert_eq!(actual.len(), expected.as_array().unwrap().len());
    for (actual, expected) in actual.iter().zip(expected.as_array().unwrap()) {
        assert_eq!(actual["role"], expected["role"]);
        assert_eq!(message_text(actual), message_text(expected));
    }
    assert_eq!(request.body["temperature"], 0.2);
    assert_eq!(request.body["max_tokens"], 2048);
    assert_eq!(
        request.body["response_format"],
        json!({"type":"json_object"})
    );
    assert_ne!(request.body["stream"], true);
    assert!(request
        .body
        .get("tools")
        .is_none_or(|value| value.as_array().is_some_and(Vec::is_empty)));
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn adapter_streams_multiple_unicode_deltas_across_split_wire_bytes() {
    let wire = [delta("こんにちは "), delta("📝\n"), delta("done"), finish()].concat();
    let server = ModelServer::start(vec![Reply::Stream {
        chunks: wire
            .as_bytes()
            .chunks(7)
            .map(|bytes| (Duration::from_millis(1), bytes.to_vec()))
            .collect(),
        hold_open: false,
    }])
    .await;
    let fixture = Fixture::provider(&server);
    let (output, mut received) = mpsc::channel(8);
    let result = settled(start_generation(
        fixture.gateway.clone(),
        Arc::new(AtomicBool::new(false)),
        output,
    ))
    .await
    .unwrap();
    let mut deltas = Vec::new();
    while let Some(delta) = received.recv().await {
        deltas.push(delta);
    }
    assert_eq!(deltas, ["こんにちは ", "📝\n", "done"]);
    assert_eq!(result, deltas.concat());
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].body["stream"], true);
    assert_permit_released(&fixture.gateway).await;
}

#[cfg(unix)]
#[tokio::test]
async fn anthropic_adapter_preserves_auth_history_and_structured_planning() {
    let answer = r#"{"queries":["retrieval","hybrid search"]}"#;
    let server = ModelServer::start(vec![Reply::Json(anthropic_completion(answer))]).await;
    let platform = PlatformServer::start(server.base_url.clone()).await;
    let fixture =
        Fixture::with_platform(&server, platform.platform.clone(), Some("provider-fixture"));
    fixture.use_model(ModelProvider::Anthropic, "claude-haiku-5-5");
    let result = fixture
        .gateway
        .chat(
            "provider",
            &policy(true),
            messages(),
            true,
            0,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    assert_eq!(result, answer);
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.path, "/custom/v1/messages");
    assert_eq!(request.authorization, None);
    assert_eq!(request.api_key.as_deref(), Some("provider-secret-fixture"));
    assert_eq!(request.anthropic_version.as_deref(), Some("2023-06-01"));
    assert_eq!(request.body["model"], "claude-haiku-5-5");
    assert_eq!(request.body["system"][0]["text"], messages()[0]["content"]);
    let expected = messages();
    let actual = request.body["messages"].as_array().unwrap();
    assert_eq!(actual.len(), 3);
    for (actual, expected) in actual
        .iter()
        .zip(expected.as_array().unwrap().iter().skip(1))
    {
        assert_eq!(actual["role"], expected["role"]);
        assert_eq!(message_text(actual), message_text(expected));
    }
    assert!(request.body.get("temperature").is_none());
    assert!(request.body.get("response_format").is_none());
    assert_eq!(request.body["thinking"], json!({"type":"disabled"}));
    assert_eq!(
        request.body["output_config"]["format"]["type"],
        "json_schema"
    );
    assert_eq!(
        request.body["output_config"]["format"]["schema"]["properties"]["queries"]["items"]["type"],
        "string"
    );
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn openrouter_haiku_omits_sampling_and_disables_reasoning() {
    let server = ModelServer::start(vec![Reply::Json(completion("answer"))]).await;
    let fixture = Fixture::provider(&server);
    fixture.use_model(ModelProvider::Openai, "anthropic/claude-haiku-5.5");
    assert_eq!(
        fixture
            .gateway
            .chat(
                "provider",
                &policy(true),
                messages(),
                true,
                0,
                &AtomicBool::new(false)
            )
            .await
            .unwrap(),
        "answer"
    );
    let requests = server.requests();
    assert_eq!(requests[0].path, "/custom/v1/chat/completions");
    assert!(requests[0].body.get("temperature").is_none());
    assert_eq!(requests[0].body["reasoning"], json!({"enabled":false}));
    assert_eq!(
        requests[0].body["response_format"],
        json!({"type":"json_object"})
    );
}

#[tokio::test]
async fn anthropic_adapter_streams_only_answer_text_and_rejects_incomplete_streams() {
    let wire = anthropic_start("こんにちは 📝")
        .into_iter()
        .chain(anthropic_finish())
        .collect::<String>();
    let server = ModelServer::start(vec![
        Reply::Stream {
            chunks: wire
                .as_bytes()
                .chunks(7)
                .map(|part| (Duration::ZERO, part.to_vec()))
                .collect(),
            hold_open: false,
        },
        Reply::stream(anthropic_start("unfinished")),
    ])
    .await;
    let fixture = Fixture::provider(&server);
    fixture.use_model(ModelProvider::Anthropic, "claude-haiku-5-5");
    let (output, mut received) = mpsc::channel(8);
    let task = start_generation(
        fixture.gateway.clone(),
        Arc::new(AtomicBool::new(false)),
        output,
    );
    assert_eq!(settled(task).await.unwrap(), "こんにちは 📝");
    let mut text = String::new();
    while let Some(part) = received.recv().await {
        text.push_str(&part);
    }
    assert_eq!(text, "こんにちは 📝");
    assert_eq!(server.requests()[0].body["stream"], true);
    let (output, _received) = mpsc::channel(8);
    let task = start_generation(
        fixture.gateway.clone(),
        Arc::new(AtomicBool::new(false)),
        output,
    );
    assert_eq!(settled(task).await.unwrap_err().code, "serviceUnavailable");
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn anthropic_stream_stops_promptly_on_cancel_or_policy_change() {
    for revoke in [false, true] {
        let server = ModelServer::start(vec![Reply::Stream {
            chunks: anthropic_start("first")
                .into_iter()
                .map(|frame| (Duration::ZERO, frame.into_bytes()))
                .collect(),
            hold_open: true,
        }])
        .await;
        let fixture = Fixture::provider(&server);
        fixture.use_model(ModelProvider::Anthropic, "claude-haiku-5-5");
        let cancel = Arc::new(AtomicBool::new(false));
        let (output, mut received) = mpsc::channel(4);
        let task = start_generation(fixture.gateway.clone(), cancel.clone(), output);
        assert_eq!(
            tokio::time::timeout(DEADLINE, received.recv())
                .await
                .unwrap()
                .as_deref(),
            Some("first")
        );
        if revoke {
            fixture
                .catalog
                .transact(|data| {
                    data.revision += 1;
                    Ok(())
                })
                .unwrap();
        } else {
            cancel.store(true, Ordering::Release);
        }
        assert_eq!(
            settled(task).await.unwrap_err().code,
            if revoke { "policyChanged" } else { "cancelled" }
        );
        assert_eq!(received.recv().await, None);
        assert_permit_released(&fixture.gateway).await;
    }
}

#[test]
fn model_protocol_defaults_preserve_old_settings_and_local_routing() {
    let legacy =
        json!({"baseUrl":"http://127.0.0.1:11434/v1","model":"gemma3:4b","credentialRef":null});
    let model: ModelConnection = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(model.provider, ModelProvider::Openai);
    assert_eq!(serde_json::to_value(model).unwrap(), legacy);
    let mut settings = Settings {
        provider_model: Some(ModelConnection {
            provider: ModelProvider::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            model: "claude-haiku-5-5".into(),
            credential_ref: Some("models:anthropic".into()),
        }),
        ..Default::default()
    };
    assert!(validate_settings(&settings).is_ok());
    assert_eq!(
        serde_json::to_value(&settings).unwrap()["providerModel"]["provider"],
        "anthropic"
    );
    settings.local_model.provider = ModelProvider::Anthropic;
    assert!(validate_settings(&settings).is_err());
}

fn named(prefix: &str, origin: &str) -> String {
    format!(
        "{prefix}:{:x}:{}",
        sha2::Sha256::digest(origin.as_bytes()),
        "0123456789abcdef0123456789abcdef"
    )
}

#[test]
fn an_unbound_key_binds_only_to_the_origin_its_name_carries() {
    let settings = |base_url: &str, reference: &str| Settings {
        provider_model: Some(ModelConnection {
            provider: ModelProvider::Openai,
            base_url: base_url.into(),
            model: "model".into(),
            credential_ref: Some(reference.into()),
        }),
        ..Default::default()
    };
    let bound = bind_key_origins(
        &BTreeMap::new(),
        &settings(
            "https://new.example/v1",
            &named("models:provider", "https://new.example"),
        ),
    )
    .unwrap();
    assert_eq!(bound.values().collect::<Vec<_>>(), ["https://new.example"]);
    // A key detached before the upgrade has no binding. Reusing it at a new
    // endpoint, by its old name or by a name for another origin, is refused.
    for reference in [
        "models:provider".to_string(),
        named("models:provider", "https://old.example"),
        format!("{}x", named("models:provider", "https://new.example")),
    ] {
        assert_eq!(
            bind_key_origins(
                &BTreeMap::new(),
                &settings("https://new.example/v1", &reference)
            )
            .unwrap_err()
            .code,
            "setupRequired",
            "{reference}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn dispatch_refuses_a_key_with_no_recorded_origin() {
    let server = ModelServer::start(vec![Reply::Json(completion("unused"))]).await;
    let platform = PlatformServer::start(server.base_url.clone()).await;
    let fixture =
        Fixture::with_platform(&server, platform.platform.clone(), Some("provider-fixture"));
    fixture
        .catalog
        .transact(|data| {
            data.credential_origins.clear();
            Ok(())
        })
        .unwrap();
    let error = fixture
        .gateway
        .chat(
            "provider",
            &policy(true),
            messages(),
            false,
            0,
            &AtomicBool::new(false),
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, "setupRequired");
    assert!(server.requests().is_empty());
    assert!(platform.requests.lock().unwrap().is_empty());
}

#[test]
fn a_saved_key_stays_bound_to_its_first_origin() {
    let provider = |base_url: &str, reference: &str| ModelConnection {
        provider: ModelProvider::Openai,
        base_url: base_url.into(),
        model: "model".into(),
        credential_ref: Some(reference.into()),
    };
    let embedding = |base_url: Option<&str>, reference: &str| EmbeddingSettings {
        provider: "openai".into(),
        model_name: "embedding".into(),
        base_url: base_url.map(Into::into),
        dim: Some(8),
        credential_ref: Some(reference.into()),
    };
    let first = Settings {
        provider_model: Some(provider("https://old.example/v1", "models:provider")),
        cloud_embedding: Some(embedding(None, "embeddings:cloud")),
        ..Default::default()
    };
    let bound = key_uses(&first).into_iter().collect::<BTreeMap<_, _>>();
    assert_eq!(bound["models:provider"], "https://old.example");
    assert_eq!(bound["embeddings:cloud"], "default:openai");

    let mut same_origin = first.clone();
    same_origin.provider_model = Some(provider("https://old.example/v2", "models:provider"));
    assert!(bind_key_origins(&bound, &same_origin).is_ok());

    let moved = Settings {
        provider_model: Some(provider("https://new.example/v1", "models:provider")),
        ..first.clone()
    };
    let detached = Settings {
        provider_model: None,
        ..first.clone()
    };
    let detached_bound = bind_key_origins(&bound, &detached).unwrap();
    let swapped = Settings {
        provider_model: Some(provider("https://old.example/v1", "embeddings:cloud")),
        ..first.clone()
    };
    let proxied = Settings {
        cloud_embedding: Some(embedding(
            Some("https://proxy.example/v1"),
            "embeddings:cloud",
        )),
        ..first.clone()
    };
    for (bindings, next) in [
        (&bound, &moved),
        (&detached_bound, &moved),
        (&bound, &swapped),
        (&bound, &proxied),
    ] {
        assert_eq!(
            bind_key_origins(bindings, next).unwrap_err().code,
            "invalidRequest"
        );
    }
    let renewed = Settings {
        provider_model: Some(provider(
            "https://new.example/v1",
            &named("models:provider", "https://new.example"),
        )),
        ..first
    };
    assert!(bind_key_origins(&bound, &renewed).is_ok());
}

#[tokio::test]
async fn adapter_rejects_stream_errors_truncation_empty_output_and_oversize_answers() {
    let cases = [
        (
            "provider error",
            vec![
                "data: {\"error\":{\"message\":\"provider failed\",\"type\":\"server_error\"}}\n\n"
                    .into(),
            ],
        ),
        ("invalid JSON", vec!["data: {not-json}\n\n".into()]),
        ("truncated stream", vec![delta("unfinished")]),
        ("empty answer", vec![finish()]),
        (
            "oversize answer",
            vec![
                delta(&"📝".repeat(16 * 1024)),
                delta(&"y".repeat(64 * 1024)),
                delta("z"),
                finish(),
            ],
        ),
    ];
    let server = ModelServer::start(
        cases
            .iter()
            .map(|(_, frames)| Reply::stream(frames.clone()))
            .collect(),
    )
    .await;
    let fixture = Fixture::provider(&server);
    for (name, _) in cases {
        let (output, _received) = mpsc::channel(8);
        let result = settled(start_generation(
            fixture.gateway.clone(),
            Arc::new(AtomicBool::new(false)),
            output,
        ))
        .await;
        assert_eq!(result.unwrap_err().code, "serviceUnavailable", "{name}");
        assert_permit_released(&fixture.gateway).await;
    }
    assert_eq!(server.requests().len(), 5);
}

#[tokio::test]
async fn adapter_bounds_chat_bodies_and_stream_frames_and_rejects_invalid_utf8() {
    let mut frame: Value = serde_json::from_str(
        delta("otherwise valid")
            .trim()
            .strip_prefix("data: ")
            .unwrap(),
    )
    .unwrap();
    frame["padding"] = json!("x".repeat(1024 * 1024));
    let mut invalid = delta("BAD_UTF8").into_bytes();
    let offset = invalid
        .windows(8)
        .position(|bytes| bytes == b"BAD_UTF8")
        .unwrap();
    invalid[offset] = 0xff;
    let mut body = completion("otherwise valid");
    body["padding"] = json!("x".repeat(4 * 1024 * 1024));
    let server = ModelServer::start(vec![
        Reply::stream([format!("data: {frame}\n\n"), finish()]),
        Reply::Stream {
            chunks: vec![
                (Duration::ZERO, invalid),
                (Duration::ZERO, finish().into_bytes()),
            ],
            hold_open: false,
        },
        Reply::Json(body),
    ])
    .await;
    let fixture = Fixture::provider(&server);
    for _ in 0..2 {
        let (output, _received) = mpsc::channel(4);
        let result = settled(start_generation(
            fixture.gateway.clone(),
            Arc::new(AtomicBool::new(false)),
            output,
        ))
        .await;
        assert_eq!(result.unwrap_err().code, "serviceUnavailable");
        assert_permit_released(&fixture.gateway).await;
    }
    let result = tokio::time::timeout(
        DEADLINE,
        fixture.gateway.chat(
            "provider",
            &policy(true),
            messages(),
            false,
            0,
            &AtomicBool::new(false),
        ),
    )
    .await
    .unwrap();
    assert_eq!(result.unwrap_err().code, "serviceUnavailable");
    assert_eq!(server.requests().len(), 3);
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn adapter_enforces_policy_and_revision_before_network_dispatch() {
    for provider in [ModelProvider::Openai, ModelProvider::Anthropic] {
        let server = ModelServer::start(vec![]).await;
        let fixture = Fixture::provider(&server);
        fixture.use_model(provider, "fixture-model");
        let cancel = AtomicBool::new(false);
        let blocked = fixture
            .gateway
            .chat("provider", &policy(false), messages(), false, 0, &cancel)
            .await
            .unwrap_err();
        assert_eq!(blocked.code, "policyChanged");
        fixture
            .catalog
            .transact(|data| {
                data.revision = 1;
                Ok(())
            })
            .unwrap();
        let stale = fixture
            .gateway
            .chat("provider", &policy(true), messages(), false, 0, &cancel)
            .await
            .unwrap_err();
        assert_eq!(stale.code, "policyChanged");
        fixture
            .catalog
            .transact(|data| {
                data.cloud_fenced = true;
                Ok(())
            })
            .unwrap();
        let fenced = fixture
            .gateway
            .chat("provider", &policy(true), messages(), false, 1, &cancel)
            .await
            .unwrap_err();
        assert_eq!(fenced.code, "policyChanged");
        assert!(server.requests().is_empty());
        assert_permit_released(&fixture.gateway).await;
    }
}

#[tokio::test]
async fn adapter_revokes_a_stalled_stream_when_catalog_revision_changes() {
    let server = ModelServer::start(vec![Reply::Stream {
        chunks: vec![(Duration::ZERO, delta("first").into_bytes())],
        hold_open: true,
    }])
    .await;
    let fixture = Fixture::provider(&server);
    let (output, mut received) = mpsc::channel(4);
    let task = start_generation(
        fixture.gateway.clone(),
        Arc::new(AtomicBool::new(false)),
        output,
    );
    assert_eq!(
        tokio::time::timeout(DEADLINE, received.recv())
            .await
            .unwrap()
            .as_deref(),
        Some("first")
    );
    fixture
        .catalog
        .transact(|data| {
            data.revision += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(settled(task).await.unwrap_err().code, "policyChanged");
    assert_eq!(received.recv().await, None);
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn adapter_cancels_while_waiting_for_headers_and_releases_admission() {
    let server =
        ModelServer::start(vec![Reply::WaitHeaders, Reply::Json(completion("next"))]).await;
    let fixture = Fixture::provider(&server);
    let cancel = Arc::new(AtomicBool::new(false));
    let (output, _received) = mpsc::channel(4);
    let task = start_generation(fixture.gateway.clone(), cancel.clone(), output);
    server.wait_requests(1).await;
    cancel.store(true, Ordering::Release);
    assert_eq!(settled(task).await.unwrap_err().code, "cancelled");
    assert_permit_released(&fixture.gateway).await;
    let answer = tokio::time::timeout(
        DEADLINE,
        fixture.gateway.chat(
            "provider",
            &policy(true),
            messages(),
            false,
            0,
            &AtomicBool::new(false),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(answer, "next");
    assert_eq!(server.requests().len(), 2);
}

#[tokio::test]
async fn adapter_cancels_between_stream_chunks_without_waiting_for_more_bytes() {
    let server = ModelServer::start(vec![Reply::Stream {
        chunks: vec![(Duration::ZERO, delta("first").into_bytes())],
        hold_open: true,
    }])
    .await;
    let fixture = Fixture::provider(&server);
    let cancel = Arc::new(AtomicBool::new(false));
    let (output, mut received) = mpsc::channel(4);
    let task = start_generation(fixture.gateway.clone(), cancel.clone(), output);
    assert_eq!(
        tokio::time::timeout(DEADLINE, received.recv())
            .await
            .unwrap()
            .as_deref(),
        Some("first")
    );
    cancel.store(true, Ordering::Release);
    assert_eq!(settled(task).await.unwrap_err().code, "cancelled");
    assert_eq!(received.recv().await, None);
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn adapter_cancels_queued_work_before_the_model_permit_becomes_available() {
    let server = ModelServer::start(vec![]).await;
    let fixture = Fixture::provider(&server);
    let held = fixture
        .gateway
        .model_permit
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let (output, _received) = mpsc::channel(1);
    let task = start_generation(fixture.gateway.clone(), cancel.clone(), output);
    tokio::time::sleep(Duration::from_millis(40)).await;
    cancel.store(true, Ordering::Release);
    assert_eq!(settled(task).await.unwrap_err().code, "cancelled");
    assert!(server.requests().is_empty());
    assert_eq!(fixture.gateway.model_permit.available_permits(), 0);
    drop(held);
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn adapter_cancels_when_the_answer_receiver_stops_draining() {
    let server = ModelServer::start(vec![Reply::stream([
        delta("first"),
        delta("second"),
        delta("third"),
        finish(),
    ])])
    .await;
    let fixture = Fixture::provider(&server);
    let cancel = Arc::new(AtomicBool::new(false));
    let (output, received) = mpsc::channel(1);
    let task = start_generation(fixture.gateway.clone(), cancel.clone(), output);
    tokio::time::timeout(DEADLINE, async {
        while received.is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;
    cancel.store(true, Ordering::Release);
    assert_eq!(settled(task).await.unwrap_err().code, "cancelled");
    assert_eq!(received.len(), 1);
    assert_permit_released(&fixture.gateway).await;
}

#[cfg(unix)]
#[tokio::test]
async fn adapter_uses_keyless_managed_local_runtime_without_cloud_fallback() {
    let local = ModelServer::start(vec![Reply::Json(completion("local answer"))]).await;
    let cloud = ModelServer::start(vec![]).await;
    let platform = PlatformServer::start(local.base_url.clone()).await;
    let fixture =
        Fixture::with_platform(&cloud, platform.platform.clone(), Some("provider-fixture"));
    fixture
        .catalog
        .transact(|data| {
            data.settings.local_model = ModelConnection {
                base_url: local.base_url.clone(),
                model: "fixture-local".into(),
                provider: ModelProvider::Openai,
                credential_ref: None,
            };
            Ok(())
        })
        .unwrap();
    let answer = fixture
        .gateway
        .chat(
            "local",
            &policy(false),
            messages(),
            false,
            0,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    assert_eq!(answer, "local answer");
    let requests = local.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].authorization, None);
    assert_eq!(requests[0].body["model"], "fixture-local");
    assert!(cloud.requests().is_empty());
    assert!(platform
        .requests
        .lock()
        .unwrap()
        .iter()
        .all(|request| request["action"] == "localModel.start"));

    platform.local_running.store(false, Ordering::Release);
    let error = fixture
        .gateway
        .chat(
            "local",
            &policy(false),
            messages(),
            false,
            0,
            &AtomicBool::new(false),
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, "setupRequired");
    assert_eq!(local.requests().len(), 1);
    assert!(cloud.requests().is_empty());
    assert_permit_released(&fixture.gateway).await;
}

#[tokio::test]
async fn adapter_does_not_follow_redirects_or_accept_provider_http_errors() {
    let destination = ModelServer::start(vec![]).await;
    let server = ModelServer::start(vec![
        Reply::Redirect(format!("{}/chat/completions", destination.base_url)),
        Reply::Error(StatusCode::TOO_MANY_REQUESTS),
    ])
    .await;
    let fixture = Fixture::provider(&server);
    for _ in 0..2 {
        let result = tokio::time::timeout(
            DEADLINE,
            fixture.gateway.chat(
                "provider",
                &policy(true),
                messages(),
                false,
                0,
                &AtomicBool::new(false),
            ),
        )
        .await
        .unwrap();
        assert_eq!(result.unwrap_err().code, "serviceUnavailable");
        assert_permit_released(&fixture.gateway).await;
    }
    assert_eq!(server.requests().len(), 2);
    assert!(destination.requests().is_empty());
}
