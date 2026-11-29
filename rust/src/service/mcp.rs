//! MCP and CLI transport adapters for the same authenticated `/v1` service.
//! This module owns no retrieval, policy, learning, or persistence behavior.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
use tokio::sync::watch;

#[derive(Debug, thiserror::Error)]
#[error("{code}: {message}")]
pub struct ClientError {
    pub code: String,
    pub message: String,
    pub status: u16,
    pub retry_after_ms: Option<u64>,
}

impl ClientError {
    fn new(code: &str, message: impl Into<String>, status: u16) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            status,
            retry_after_ms: None,
        }
    }

    fn value(&self) -> Value {
        json!({"error":{"code":self.code,"message":self.message,"retryAfterMs":self.retry_after_ms}})
    }
}

#[derive(Clone)]
pub struct ServiceClient {
    address: String,
    token: String,
    http: reqwest::Client,
    active: Arc<Mutex<HashMap<String, watch::Sender<bool>>>>,
}

impl ServiceClient {
    pub fn origin(&self) -> String {
        reqwest::Url::parse(&self.address)
            .expect("validated service address")
            .origin()
            .ascii_serialization()
    }

    /// Share the connection pool and credentials, but isolate JSON-RPC IDs for
    /// independent MCP clients using the HTTP transport.
    pub fn fork_session(&self) -> Self {
        Self {
            active: Arc::default(),
            ..self.clone()
        }
    }

    pub fn cancel_all(&self) {
        if let Ok(active) = self.active.lock() {
            for cancel in active.values() {
                let _ = cancel.send(true);
            }
        }
    }

    pub fn new(address: &str, token: &str) -> Result<Self, ClientError> {
        let url = reqwest::Url::parse(address)
            .map_err(|_| ClientError::new("invalidRequest", "invalid service address", 400))?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || token.is_empty()
        {
            return Err(ClientError::new(
                "invalidRequest",
                "service address and bearer token are required",
                400,
            ));
        }
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(300))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| ClientError::new("serviceUnavailable", "HTTP client unavailable", 503))?;
        Ok(Self {
            address: address.trim_end_matches('/').into(),
            token: token.into(),
            http,
            active: Arc::default(),
        })
    }

    async fn response(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<reqwest::Response, ClientError> {
        let mut request = self
            .http
            .request(method, format!("{}{path}", self.address))
            .bearer_auth(&self.token);
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = request.send().await.map_err(|_| {
            ClientError::new("serviceUnavailable", "knowledge service unavailable", 503)
        })?;
        let status = response.status();
        if !status.is_success() {
            let value = response.json::<Value>().await.unwrap_or(Value::Null);
            return Err(ClientError {
                code: value["error"]["code"]
                    .as_str()
                    .unwrap_or("serviceUnavailable")
                    .into(),
                message: value["error"]["message"]
                    .as_str()
                    .unwrap_or("knowledge service request failed")
                    .into(),
                status: status.as_u16(),
                retry_after_ms: value["error"]["retryAfterMs"].as_u64(),
            });
        }
        Ok(response)
    }

    pub async fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value, ClientError> {
        if !path.starts_with("/v1/") || path.contains('#') {
            return Err(ClientError::new(
                "invalidRequest",
                "invalid knowledge API path",
                400,
            ));
        }
        let method = reqwest::Method::from_bytes(method.as_bytes())
            .map_err(|_| ClientError::new("invalidRequest", "invalid method", 400))?;
        let response = self.response(method, path, body).await?;
        if response.status() == reqwest::StatusCode::NO_CONTENT {
            return Ok(Value::Null);
        }
        response.json().await.map_err(|_| {
            ClientError::new("invalidResponse", "invalid knowledge service response", 502)
        })
    }

    pub async fn cancel(&self, operation_id: &str) -> Result<Value, ClientError> {
        self.request(
            "POST",
            &format!("/v1/operations/{}/cancel", encode(operation_id)),
            Some(&json!({})),
        )
        .await
    }

    /// Consume Ask SSE. The callback receives each event before the next read.
    /// A closed cancellation sender is ignored; `true` cancels the operation.
    pub async fn ask<F>(
        &self,
        body: &Value,
        mut cancelled: watch::Receiver<bool>,
        mut on_event: F,
    ) -> Result<Value, ClientError>
    where
        F: FnMut(&Value) -> Result<(), ClientError> + Send,
    {
        let mut response = self
            .response(reqwest::Method::POST, "/v1/ask", Some(body))
            .await?;
        if !response
            .headers()
            .get("content-type")
            .and_then(|h| h.to_str().ok())
            .is_some_and(|v| v.contains("text/event-stream"))
        {
            return Err(ClientError::new(
                "invalidResponse",
                "expected an Ask event stream",
                502,
            ));
        }
        let mut bytes = Vec::new();
        let mut operation_id: Option<String> = None;
        let mut events = Vec::new();
        let mut total_bytes = 0usize;
        let mut watch_open = true;
        let outcome = async {
            loop {
                if *cancelled.borrow() {
                    return Err(ClientError::new("cancelled", "operation cancelled", 499));
                }
                let chunk = tokio::select! {
                    changed = cancelled.changed(), if watch_open => {
                        if changed.is_err() { watch_open = false; }
                        continue;
                    },
                    chunk = response.chunk() => chunk.map_err(|_| ClientError::new("streamInterrupted", "Ask stream interrupted", 502))?,
                };
                let Some(chunk) = chunk else { return Err(ClientError::new("streamInterrupted", "Ask stream ended before completion", 502)); };
                total_bytes += chunk.len();
                bytes.extend_from_slice(&chunk);
                if bytes.len() > 2_000_000 || total_bytes > 16_000_000 {
                    return Err(ClientError::new("invalidResponse", "Ask stream exceeds size limit", 502));
                }
                loop {
                    if *cancelled.borrow() { return Err(ClientError::new("cancelled", "operation cancelled", 499)); }
                    let boundary = bytes.windows(2).position(|w| w == b"\n\n").map(|i| (i, 2)).into_iter()
                        .chain(bytes.windows(4).position(|w| w == b"\r\n\r\n").map(|i| (i, 4))).min_by_key(|(i,_)|*i);
                    let Some((end, separator)) = boundary else { break; };
                    let frame = String::from_utf8(bytes.drain(..end + separator).take(end).collect())
                        .map_err(|_| ClientError::new("invalidResponse", "Ask event is not UTF-8", 502))?;
                    let data = frame.lines().filter_map(|line| line.strip_prefix("data:").map(|s| s.strip_prefix(' ').unwrap_or(s))).collect::<Vec<_>>().join("\n");
                    if data.is_empty() { continue; }
                    let event: Value = serde_json::from_str(&data).map_err(|_| ClientError::new("invalidResponse", "malformed Ask event", 502))?;
                    let Some(id) = event["operationId"].as_str() else { return Err(ClientError::new("invalidResponse", "missing operation ID", 502)); };
                    operation_id = Some(id.into());
                    let completed = event["type"] == "completed";
                    on_event(&event)?;
                    events.push(event);
                    if completed { return Ok(json!({"operationId":operation_id,"events":events})); }
                }
            }
        }.await;
        if outcome.is_err() {
            if let Some(id) = operation_id {
                let _ = self.cancel(&id).await;
            }
        }
        outcome
    }
}

pub fn encode(value: &str) -> String {
    // A URL path segment and a query value need the same conservative encoding.
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

fn tools() -> Value {
    let scope = json!({"type":["array","null"],"items":{"type":"string"},"description":"Omitted means enabled sources; empty means no sources."});
    json!([
        {"name":"search","description":"Search the user's selected knowledge sources. Return frozen results and citation IDs.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"sourceIds":scope,"experience":{"enum":["standard","enhanced","liveEnhanced"]},"mode":{"enum":["hybrid","semantic","grep","lexical"]},"pageSize":{"type":"integer","minimum":1,"maximum":100},"after":{"type":"string"},"before":{"type":"string"}},"required":["query"]},"annotations":{"readOnlyHint":true,"openWorldHint":false}},
        {"name":"ask","description":"Answer a question from selected knowledge sources with evidence citations. Returns the service event sequence.","inputSchema":{"type":"object","properties":{"question":{"type":"string"},"sourceIds":scope,"after":{"type":"string"},"before":{"type":"string"},"conversationId":{"type":"string"},"target":{"enum":["auto","local","provider"]}},"required":["question"]},"annotations":{"readOnlyHint":true,"openWorldHint":false}},
        {"name":"get_evidence","description":"Read the exact retrieved passage behind a citation ID.","inputSchema":{"type":"object","properties":{"id":{"type":"string"}},"required":["id"]},"annotations":{"readOnlyHint":true,"openWorldHint":false}},
        {"name":"source_status","description":"List source status, or inspect a source by ID.","inputSchema":{"type":"object","properties":{"sourceId":{"type":"string"}}},"annotations":{"readOnlyHint":true,"openWorldHint":false}},
        {"name":"feedback","description":"Record explicit user feedback for a citation. Only call when the user requests this feedback.","inputSchema":{"type":"object","properties":{"citationId":{"type":"string"},"query":{"type":"string"},"verdict":{"enum":["relevant","irrelevant","helpful","unhelpful"]}},"required":["citationId","query","verdict"]},"annotations":{"readOnlyHint":false,"destructiveHint":false,"openWorldHint":false}}
    ])
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

/// Reusable JSON-RPC dispatcher for stdio and an authenticated HTTP `/mcp`.
/// Notifications yield `None`, which HTTP adapters should return as 202.
pub async fn dispatch(client: &ServiceClient, request: Value) -> Option<Value> {
    let id = request.get("id").cloned();
    let method = request["method"].as_str();
    if request["jsonrpc"] != "2.0" || method.is_none() {
        return Some(rpc_error(
            id.unwrap_or(Value::Null),
            -32600,
            "Invalid Request",
        ));
    }
    if id
        .as_ref()
        .is_some_and(|id| !id.is_string() && !id.is_number() && !id.is_null())
    {
        return Some(rpc_error(Value::Null, -32600, "Invalid request ID"));
    }
    let method = method.unwrap();
    if method == "notifications/cancelled" {
        let key = request["params"]["requestId"].to_string();
        if let Ok(active) = client.active.lock() {
            if let Some(cancel) = active.get(&key) {
                let _ = cancel.send(true);
            }
        }
        return None;
    }
    let id = id?;
    let result = match method {
        "initialize" => {
            let requested = request["params"]["protocolVersion"].as_str().unwrap_or("");
            let version = match requested {
                "2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25" => requested,
                _ => "2025-11-25",
            };
            json!({"protocolVersion":version,"capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"ragrep","version":env!("CARGO_PKG_VERSION")},"instructions":"Use source scope supplied by the user. Feedback requires explicit user intent."})
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools":tools()}),
        "tools/call" => {
            let Some(name) = request["params"]["name"].as_str() else {
                return Some(rpc_error(id, -32602, "Missing tool name"));
            };
            let arguments = request["params"]
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return Some(rpc_error(id, -32602, "Tool arguments must be an object"));
            }
            if !["search", "ask", "get_evidence", "source_status", "feedback"].contains(&name) {
                return Some(rpc_error(id, -32602, "Unknown tool"));
            }
            let result = match name {
                "search" => client.request("POST", "/v1/search", Some(&arguments)).await,
                "ask" => {
                    let key = id.to_string();
                    let (cancel, cancelled) = watch::channel(false);
                    let registered = client
                        .active
                        .lock()
                        .map(|mut active| {
                            if active.contains_key(&key) {
                                false
                            } else {
                                active.insert(key.clone(), cancel);
                                true
                            }
                        })
                        .unwrap_or(false);
                    if registered {
                        let result = client.ask(&arguments, cancelled, |_| Ok(())).await;
                        if let Ok(mut active) = client.active.lock() {
                            active.remove(&key);
                        }
                        result
                    } else {
                        Err(ClientError::new(
                            "conflict",
                            "An Ask request with this ID is already active",
                            409,
                        ))
                    }
                }
                "get_evidence" => match arguments["id"].as_str() {
                    Some(value) => {
                        client
                            .request("GET", &format!("/v1/evidence/{}", encode(value)), None)
                            .await
                    }
                    None => Err(ClientError::new("invalidRequest", "id is required", 400)),
                },
                "source_status" => match arguments["sourceId"].as_str() {
                    Some(value) => {
                        client
                            .request("GET", &format!("/v1/sources/{}", encode(value)), None)
                            .await
                    }
                    None if arguments.get("sourceId").is_some() => Err(ClientError::new(
                        "invalidRequest",
                        "sourceId must be a string",
                        400,
                    )),
                    None => client.request("GET", "/v1/sources", None).await,
                },
                "feedback" => {
                    client
                        .request("POST", "/v1/feedback", Some(&arguments))
                        .await
                }
                _ => unreachable!(),
            };
            let (value, is_error) = match result {
                Ok(value) => (value, false),
                Err(error) => (error.value(), true),
            };
            json!({"content":[{"type":"text","text":value.to_string()}],"structuredContent":value,"isError":is_error})
        }
        _ => return Some(rpc_error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}

/// Newline-delimited MCP stdio. Only protocol messages are written to stdout.
pub async fn stdio(client: ServiceClient) -> anyhow::Result<()> {
    let mut stdin = tokio::io::BufReader::new(tokio::io::stdin()).lines();
    let stdout = Arc::new(tokio::sync::Mutex::new(tokio::io::stdout()));
    let slots = Arc::new(tokio::sync::Semaphore::new(32));
    let mut tasks = tokio::task::JoinSet::new();
    while let Some(line) = stdin.next_line().await? {
        if line.len() > 2_000_000 {
            anyhow::bail!("MCP request exceeds size limit");
        }
        let request = serde_json::from_str::<Value>(&line);
        // Always process cancellation even when all work slots are occupied.
        if request
            .as_ref()
            .is_ok_and(|r| r["method"] == "notifications/cancelled")
        {
            dispatch(&client, request.unwrap()).await;
            continue;
        }
        let permit = match slots.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                let id = request
                    .as_ref()
                    .ok()
                    .and_then(|r| r.get("id"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let response = rpc_error(id, -32000, "Too many active MCP requests");
                let mut output = stdout.lock().await;
                output.write_all(format!("{response}\n").as_bytes()).await?;
                output.flush().await?;
                continue;
            }
        };
        let client = client.clone();
        let stdout = stdout.clone();
        tasks.spawn(async move {
            let _permit = permit;
            let response = match request {
                Ok(request) => dispatch(&client, request).await,
                Err(_) => Some(rpc_error(Value::Null, -32700, "Parse error")),
            };
            if let Some(response) = response {
                let mut output = stdout.lock().await;
                output.write_all(format!("{response}\n").as_bytes()).await?;
                output.flush().await?;
            }
            Ok::<_, std::io::Error>(())
        });
        while let Some(result) = tasks.try_join_next() {
            result??;
        }
    }
    client.cancel_all();
    while let Some(result) = tasks.join_next().await {
        result??;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{http::HeaderMap, routing::post, Json, Router};

    #[tokio::test]
    async fn ask_cancellation_reaches_the_service_and_completion_preserves_events() {
        use axum::{body::Body, http::Response};
        use std::sync::atomic::{AtomicBool, Ordering};
        let was_cancelled = Arc::new(AtomicBool::new(false));
        let observed = was_cancelled.clone();
        let app=Router::new()
            .route("/v1/ask",post(||async{
                let body="data: {\"operationId\":\"op\",\"sequence\":0,\"type\":\"started\",\"data\":{}}\r\n\r\ndata: {\"operationId\":\"op\",\"sequence\":1,\"type\":\"answerDelta\",\"data\":{\"text\":\"café 🐈\"}}\n\ndata: {\"operationId\":\"op\",\"sequence\":2,\"type\":\"completed\",\"data\":{\"status\":\"complete\"}}\n\n";
                Response::builder().header("content-type","text/event-stream").body(Body::from(body)).unwrap()
            }))
            .route("/v1/operations/op/cancel",post(move||{let observed=observed.clone();async move{observed.store(true,Ordering::SeqCst);Json(json!({"cancelled":true}))}}));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = ServiceClient::new(
            &format!("http://{}", listener.local_addr().unwrap()),
            "fixture",
        )
        .unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let (_cancel, cancelled) = watch::channel(false);
        let response = client
            .ask(&json!({"question":"q"}), cancelled, |_| Ok(()))
            .await
            .unwrap();
        assert_eq!(response["events"][0]["type"], "started");
        assert_eq!(response["events"][1]["data"]["text"], "café 🐈");
        assert!(!was_cancelled.load(Ordering::SeqCst));
        let (_cancel, cancelled) = watch::channel(false);
        let error = client
            .ask(&json!({"question":"q"}), cancelled, |_| {
                Err(ClientError::new("cancelled", "consumer stopped", 499))
            })
            .await
            .unwrap_err();
        assert_eq!(error.code, "cancelled");
        assert!(was_cancelled.load(Ordering::SeqCst));
        server.abort();
    }

    #[tokio::test]
    async fn mcp_calls_authenticated_service_and_preserves_scope() {
        let app = Router::new().route(
            "/v1/search",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                assert_eq!(headers["authorization"], "Bearer fixture-token");
                assert_eq!(body["sourceIds"], json!([]));
                Json(json!({"results":[],"sessionId":"session"}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = ServiceClient::new(
            &format!("http://{}", listener.local_addr().unwrap()),
            "fixture-token",
        )
        .unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let response = dispatch(&client, json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search","arguments":{"query":"q","sourceIds":[]}}})).await.unwrap();
        assert_eq!(response["result"]["isError"], false);
        assert_eq!(
            response["result"]["structuredContent"]["sessionId"],
            "session"
        );
        server.abort();
    }

    #[tokio::test]
    async fn mcp_negotiates_and_lists_only_scoped_tools() {
        let client = ServiceClient::new("http://127.0.0.1:1", "fixture").unwrap();
        let response = dispatch(&client, json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}})).await.unwrap();
        assert_eq!(response["result"]["protocolVersion"], "2025-11-25");
        let response = dispatch(
            &client,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        )
        .await
        .unwrap();
        assert_eq!(response["result"]["tools"].as_array().unwrap().len(), 5);
        assert!(dispatch(
            &client,
            json!({"jsonrpc":"2.0","method":"notifications/initialized"})
        )
        .await
        .is_none());
    }

    #[tokio::test]
    async fn cancellation_ids_are_isolated_between_http_sessions() {
        let base = ServiceClient::new("http://127.0.0.1:1", "fixture").unwrap();
        let first = base.fork_session();
        let second = base.fork_session();
        let (send_first, receive_first) = watch::channel(false);
        let (send_second, receive_second) = watch::channel(false);
        first.active.lock().unwrap().insert("1".into(), send_first);
        second
            .active
            .lock()
            .unwrap()
            .insert("1".into(), send_second);
        dispatch(
            &first,
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}),
        )
        .await;
        assert!(*receive_first.borrow());
        assert!(!*receive_second.borrow());
        second.cancel_all();
        assert!(*receive_second.borrow());
    }
}
