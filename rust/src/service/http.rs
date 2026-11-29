//! Versioned application HTTP adapter. All behavior delegates to KnowledgeRuntime.
use super::{
    error::{Result, ServiceError},
    types::*,
    KnowledgeRuntime,
};
use axum::{
    extract::{DefaultBodyLimit, FromRequest, Path, Query, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post, put},
    Json, Router,
};
use base64::Engine as _;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, convert::Infallible, sync::Arc};
use tokio_stream::wrappers::ReceiverStream;

/// Give every v1 JSON extraction failure the same public error envelope as
/// runtime validation. Avoid returning raw serde diagnostics containing input.
pub struct Input<T>(pub T);

#[axum::async_trait]
impl<S, T> FromRequest<S> for Input<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned + Send,
{
    type Rejection = ServiceError;
    async fn from_request(
        request: Request,
        state: &S,
    ) -> std::result::Result<Self, Self::Rejection> {
        Json::<T>::from_request(request, state)
            .await
            .map(|Json(value)| Self(value))
            .map_err(|_| {
                ServiceError::invalid(
                    "Expected an application/json body matching the v1 request contract",
                )
            })
    }
}

pub fn router(runtime: Arc<KnowledgeRuntime>) -> Router {
    router_with_mcp(runtime, None)
}

/// The caller supplies one shared client for this optional transport, so Ask
/// cancellation notifications can find requests started on other connections.
pub fn router_with_mcp(
    runtime: Arc<KnowledgeRuntime>,
    mcp: Option<super::mcp::ServiceClient>,
) -> Router {
    let mut application = Router::new()
        .route("/v1/search", post(search))
        .route("/v1/ask", post(ask))
        .route("/v1/pages", get(page))
        .route("/v1/evidence/:id", get(evidence))
        .route("/v1/operations/:id/cancel", post(cancel))
        .route("/v1/source-summaries", get(source_summaries))
        .route("/v1/sources", get(sources))
        .route(
            "/v1/sources/:id",
            get(source).put(configure_source).delete(remove_source),
        )
        .route("/v1/sources/:id/enabled", put(set_source_enabled))
        .route("/v1/sources/:id/sync", post(sync_source))
        .route("/v1/records", post(records))
        .route("/v1/records/:source_id/:external_id", get(record))
        .route("/v1/readiness/:id", get(readiness))
        .route("/v1/published/:id", get(published))
        .route("/v1/feedback", post(feedback).delete(reset_feedback))
        .route("/v1/settings", get(settings).put(update_settings))
        .route("/v1/capabilities", get(capabilities));
    if let Some(client) = mcp {
        application = application.merge(
            Router::new()
                .route("/mcp", post(mcp_request).delete(mcp_delete))
                .layer(axum::Extension(McpHttp {
                    origin: client.origin(),
                    client,
                    slots: Arc::new(tokio::sync::Semaphore::new(16)),
                    sessions: Arc::default(),
                })),
        );
    }
    let application = application.layer(middleware::from_fn_with_state(
        runtime.clone(),
        authenticate,
    ));
    Router::new()
        .merge(application)
        .route(
            "/live",
            get(|| async { Json(json!({"status":"ok","protocolVersion":1})) }),
        )
        .route("/internal/credentials", post(credentials))
        .route("/internal/embedding/:profile/*suffix", post(embedding))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(runtime)
}

#[derive(Clone)]
struct McpHttp {
    origin: String,
    client: super::mcp::ServiceClient,
    slots: Arc<tokio::sync::Semaphore>,
    sessions: Arc<std::sync::Mutex<HashMap<String, McpSession>>>,
}

struct McpSession {
    client: super::mcp::ServiceClient,
    touched: std::time::Instant,
}

fn validate_mcp_headers(headers: &HeaderMap, expected_origin: &str) -> Option<Response> {
    // Browser origins must agree with the addressed service. CLI/MCP clients
    // normally omit Origin. The service bearer is required in either case.
    if let Some(origin) = headers.get("origin") {
        let valid = origin
            .to_str()
            .ok()
            .and_then(|s| reqwest::Url::parse(s).ok())
            .is_some_and(|url| {
                matches!(url.scheme(), "http" | "https")
                    && url.origin().ascii_serialization() == expected_origin
                    && headers
                        .get("host")
                        .and_then(|h| h.to_str().ok())
                        .and_then(|host| {
                            reqwest::Url::parse(&format!("{}://{host}", url.scheme())).ok()
                        })
                        .is_some_and(|expected| expected.origin() == url.origin())
            });
        if !valid {
            return Some(
                (
                    StatusCode::FORBIDDEN,
                    Json(
                        json!({"error":{"code":"forbidden","message":"MCP Origin is not allowed"}}),
                    ),
                )
                    .into_response(),
            );
        }
    }
    if headers.get("mcp-protocol-version").is_some_and(|version| {
        !matches!(
            version.to_str().ok(),
            Some("2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25")
        )
    }) {
        return Some((StatusCode::BAD_REQUEST,Json(json!({"error":{"code":"invalidRequest","message":"Unsupported MCP protocol version"}}))).into_response());
    }
    None
}

fn missing_mcp_session() -> Response {
    (StatusCode::NOT_FOUND,Json(json!({"error":{"code":"sessionExpired","message":"MCP session is missing or expired; initialize again"}}))).into_response()
}

async fn mcp_delete(
    axum::Extension(mcp): axum::Extension<McpHttp>,
    headers: HeaderMap,
) -> Response {
    if let Some(error) = validate_mcp_headers(&headers, &mcp.origin) {
        return error;
    }
    let id = headers
        .get("mcp-session-id")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let session = mcp
        .sessions
        .lock()
        .ok()
        .and_then(|mut sessions| sessions.remove(id));
    let Some(session) = session else {
        return missing_mcp_session();
    };
    session.client.cancel_all();
    StatusCode::OK.into_response()
}

async fn mcp_request(
    axum::Extension(mcp): axum::Extension<McpHttp>,
    headers: HeaderMap,
    request: std::result::Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Some(error) = validate_mcp_headers(&headers, &mcp.origin) {
        return error;
    }
    let request = match request {
        Ok(Json(request)) => request,
        Err(_) => return (
            StatusCode::BAD_REQUEST,
            Json(
                json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}),
            ),
        )
            .into_response(),
    };
    let _slot = if request["method"] == "notifications/cancelled" {
        None
    } else {
        match mcp.slots.clone().try_acquire_owned(){Ok(slot)=>Some(slot),Err(_)=>return (StatusCode::SERVICE_UNAVAILABLE,Json(json!({"error":{"code":"busy","message":"Too many active MCP requests","retryAfterMs":1000}}))).into_response()}
    };
    let initialize = request["method"] == "initialize"
        && request["jsonrpc"] == "2.0"
        && request.get("id").is_some();
    let (client, session_id) = {
        let Ok(mut sessions) = mcp.sessions.lock() else {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        };
        sessions.retain(|_, session| {
            let keep = session.touched.elapsed() < std::time::Duration::from_secs(1800);
            if !keep {
                session.client.cancel_all();
            }
            keep
        });
        if initialize {
            if sessions.len() >= 128 {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error":{"code":"busy","message":"Too many MCP sessions"}})),
                )
                    .into_response();
            }
            let id = uuid::Uuid::new_v4().to_string();
            let client = mcp.client.fork_session();
            sessions.insert(
                id.clone(),
                McpSession {
                    client: client.clone(),
                    touched: std::time::Instant::now(),
                },
            );
            (client, Some(id))
        } else {
            let id = headers
                .get("mcp-session-id")
                .and_then(|value| value.to_str().ok())
                .unwrap_or("");
            let Some(session) = sessions.get_mut(id) else {
                return missing_mcp_session();
            };
            session.touched = std::time::Instant::now();
            (session.client.clone(), None)
        }
    };
    let mut response = match super::mcp::dispatch(&client, request).await {
        Some(response) => Json(response).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    };
    if let Some(id) = session_id {
        response
            .headers_mut()
            .insert("mcp-session-id", id.parse().expect("UUID header"));
    }
    response
}

async fn authenticate(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    request: Request,
    next: Next,
) -> Response {
    if bearer(request.headers()) != Some(runtime.token.as_str()) {
        return ServiceError::new("unauthorized", "A valid service bearer token is required")
            .into_response();
    }
    next.run(request).await
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
}

async fn search(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Input(request): Input<SearchRequest>,
) -> Result<Json<ResultPage>> {
    runtime.search(request).await.map(Json)
}
async fn ask(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Input(request): Input<AskRequest>,
) -> Result<Response> {
    let receiver = runtime.ask(request).await?;
    let stream = ReceiverStream::new(receiver).map(|event| {
        Ok::<_, Infallible>(
            Event::default()
                .event(event.kind.clone())
                .id(event.sequence.to_string())
                .json_data(event)
                .unwrap_or_else(|_| Event::default().data("{}")),
        )
    });
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}
async fn page(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Json<ResultPage>> {
    runtime
        .page(
            query
                .get("cursor")
                .ok_or_else(|| ServiceError::invalid("cursor is required"))?,
        )
        .await
        .map(Json)
}
async fn evidence(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
) -> Result<Json<Evidence>> {
    runtime.evidence(&id).await.map(Json)
}
async fn cancel(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    runtime.cancel(&id).await?;
    Ok(Json(json!({"cancelled":true})))
}
async fn sources(State(runtime): State<Arc<KnowledgeRuntime>>) -> Result<Json<Value>> {
    let summaries = runtime.catalog.source_summaries().sources;
    let mut sources = Vec::with_capacity(summaries.len());
    for summary in summaries {
        match runtime.source_status(&summary.id).await {
            Ok(status) => sources.push(status),
            // A removal, such as startup retirement, can finish after the
            // summary snapshot; the list then omits that source.
            Err(error) if error.code == "notFound" => {}
            Err(error) => return Err(error),
        }
    }
    Ok(Json(json!({"sources":sources,"plugins":runtime.plugins()})))
}
async fn source_summaries(State(runtime): State<Arc<KnowledgeRuntime>>) -> Json<SourceSummaries> {
    Json(runtime.catalog.source_summaries())
}
async fn source(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
) -> Result<Json<SourceStatus>> {
    runtime.source_status(&id).await.map(Json)
}
async fn configure_source(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
    Input(mut body): Input<Value>,
) -> Result<Json<SourceStatus>> {
    if !body.is_object() {
        return Err(ServiceError::invalid(
            "Source configuration must be a JSON object",
        ));
    }
    if body.get("id").is_some_and(|value| value != &id) {
        return Err(ServiceError::invalid("Source body id must match its path"));
    }
    body["id"] = json!(id);
    runtime
        .configure_source(serde_json::from_value(body)?)
        .await
        .map(Json)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EnabledState {
    enabled: bool,
}
async fn set_source_enabled(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
    Input(body): Input<EnabledState>,
) -> Result<Json<SourceStatus>> {
    runtime
        .set_source_enabled(&id, body.enabled)
        .await
        .map(Json)
}
async fn remove_source(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    runtime.remove_source(&id).await.map(Json)
}
async fn sync_source(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    runtime.sync_source(&id).await.map(Json)
}
async fn records(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Input(request): Input<RecordBatch>,
) -> Result<Json<WriteReceipt>> {
    runtime.apply_records(request).await.map(Json)
}
/// The external ID is base64url without padding, because URL parsers drop
/// path segments such as `.` and `..` even when they are percent-encoded.
async fn record(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path((source_id, encoded)): Path<(String, String)>,
) -> Result<Json<ResultPage>> {
    let external_id = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(&encoded)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .ok_or_else(|| {
            ServiceError::invalid("The external record ID must be base64url without padding")
        })?;
    runtime.record(&source_id, &external_id).await.map(Json)
}
async fn readiness(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
) -> Result<Response> {
    let value = runtime.readiness(&id).await?;
    let status = if value["pending"] == true {
        StatusCode::ACCEPTED
    } else {
        StatusCode::OK
    };
    Ok((status, Json(value)).into_response())
}
async fn published(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path(id): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Json<Value>> {
    runtime
        .published(&id, query.get("cursor").map(String::as_str))
        .await
        .map(Json)
}
async fn feedback(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Input(request): Input<Feedback>,
) -> Result<Json<Value>> {
    runtime.feedback(request).await?;
    Ok(Json(json!({"saved":true})))
}
async fn reset_feedback(State(runtime): State<Arc<KnowledgeRuntime>>) -> Result<Json<Value>> {
    runtime.reset_feedback().await?;
    Ok(Json(json!({"reset":true})))
}
async fn settings(State(runtime): State<Arc<KnowledgeRuntime>>) -> Json<SettingsDocument> {
    Json(runtime.settings_document())
}
async fn update_settings(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Input(request): Input<SettingsUpdate>,
) -> Result<Json<SettingsDocument>> {
    runtime
        .update_settings(request.settings, request.expected_revision)
        .await
        .map(Json)
}
async fn capabilities(State(runtime): State<Arc<KnowledgeRuntime>>) -> Json<Value> {
    let native = runtime.platform.call("capabilities", json!({})).await.ok();
    Json(
        json!({"version":1,"search":true,"ask":true,"localEmbeddings":cfg!(feature="local-embeddings"),"platform":native}),
    )
}

#[derive(Deserialize)]
struct CredentialRequest {
    source_id: String,
    credential_ref: String,
}
async fn credentials(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    headers: HeaderMap,
    Json(request): Json<CredentialRequest>,
) -> Result<Json<Value>> {
    let profile = runtime
        .gateway
        .identify(
            bearer(&headers)
                .ok_or_else(|| ServiceError::new("unauthorized", "Missing engine capability"))?,
        )
        .await?;
    let source = runtime.catalog.source(&request.source_id)?;
    if source.profile != profile
        || !source.enabled
        || source.credential_ref.as_deref() != Some(request.credential_ref.as_str())
    {
        return Err(ServiceError::new(
            "unauthorized",
            "Credential is not assigned to this active source",
        ));
    }
    let credentials = runtime
        .platform
        .credentials(&request.credential_ref)
        .await?;
    Ok(Json(json!({"credentials":credentials})))
}
async fn embedding(
    State(runtime): State<Arc<KnowledgeRuntime>>,
    Path((profile, suffix)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    let token = bearer(&headers)
        .or_else(|| headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()))
        .ok_or_else(|| ServiceError::new("unauthorized", "Missing engine capability"))?;
    runtime
        .gateway
        .embedding(&profile, token, &suffix, body)
        .await
        .map(Json)
}
