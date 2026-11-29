//! Rig's model layer behind the service's authorization boundary. No agent,
//! retrieval, provider fallback, or automatic tool execution is installed.
use super::error::{Result, ServiceError};
use super::types::{ModelConnection, ModelProvider};
use futures_util::StreamExt;
use rig_core::{
    completion::{CompletionRequest, CompletionResponse, Message},
    http_client::{
        self, framing::Framing, Bytes, DynHttpClient, HttpClientExt, LazyBody, MultipartForm,
        Request, Response, StreamingResponse,
    },
    operation::Completion,
    providers::{
        anthropic::AnthropicConfig,
        openai::{wire::Auth, OpenAIConfig},
    },
    wasm_compat::WasmCompatSend,
    DynModel, ProviderError,
};
use serde_json::{json, Value};
use std::{borrow::Cow, sync::Arc, time::Duration};

pub(super) const MAX_ANSWER_BYTES: usize = 128 * 1024;
const MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_CHAT_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_EMBEDDING_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Which network path a model request may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// Provider traffic honors the system and environment proxy settings.
    Provider,
    /// Loopback inference connects directly, so no proxy receives local text.
    Local,
}

fn client(route: Route) -> Result<rig_reqwest::reqwest::Client> {
    let builder = rig_reqwest::reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .redirect(rig_reqwest::reqwest::redirect::Policy::none())
        .retry(rig_reqwest::reqwest::retry::never());
    match route {
        Route::Provider => builder,
        Route::Local => builder.no_proxy(),
    }
    .build()
    .map_err(|_| ServiceError::internal("Cannot initialize model client"))
}

pub(super) fn transport(route: Route) -> Result<DynHttpClient> {
    Ok(DynHttpClient::new(BoundedHttp {
        inner: rig_reqwest::ReqwestClient::from(client(route)?),
    }))
}

pub(super) fn model(
    http: DynHttpClient,
    connection: &ModelConnection,
    credential: Option<&str>,
) -> DynModel<Completion> {
    let credential = credential.unwrap_or_default().to_owned();
    match connection.provider {
        ModelProvider::Anthropic => AnthropicConfig::new(credential)
            .with_base_url(connection.base_url.trim_end_matches('/'))
            .connect(http)
            .completion(&connection.model)
            .with_idle_timeout(Some(Duration::from_secs(120)))
            .erase(),
        ModelProvider::Openai => OpenAIConfig::new(credential)
            .with_base_url(connection.base_url.trim_end_matches('/'))
            .with_auth(Auth::OptionalBearer)
            .connect(http)
            .chat(&connection.model)
            .with_idle_timeout(Some(Duration::from_secs(120)))
            .erase(),
    }
}

pub(super) fn request(
    connection: &ModelConnection,
    messages: Value,
    structured: bool,
) -> Result<CompletionRequest> {
    let messages = messages
        .as_array()
        .ok_or_else(|| ServiceError::invalid("Model messages must be an array"))?;
    let mut history = Vec::with_capacity(messages.len());
    for message in messages {
        let content = message["content"]
            .as_str()
            .ok_or_else(|| ServiceError::invalid("Model messages must contain text"))?;
        history.push(Arc::new(match message["role"].as_str() {
            Some("system") => Message::system(content),
            Some("user") => Message::user(content),
            Some("assistant") => Message::assistant(content),
            _ => return Err(ServiceError::invalid("Unsupported model message role")),
        }));
    }
    let prompt = history
        .pop()
        .ok_or_else(|| ServiceError::invalid("Model messages cannot be empty"))?;
    let haiku = matches!(
        connection.model.as_str(),
        "claude-haiku-5-5" | "anthropic/claude-haiku-5.5"
    );
    let mut request = CompletionRequest::new((*prompt).clone())
        .messages(history)
        .record_content_telemetry(false)
        .max_tokens(2048);
    if !haiku {
        request = request.temperature(0.2);
    }
    let mut params = json!({});
    match connection.provider {
        ModelProvider::Anthropic => {
            if haiku {
                params["thinking"] = json!({"type":"disabled"});
            }
            if structured {
                params["output_config"]["format"] = json!({
                    "type":"json_schema",
                    "schema": {
                        "type":"object",
                        "properties":{"queries":{"type":"array","items":{"type":"string"}}},
                        "required":["queries"],
                        "additionalProperties":false
                    }
                });
            }
        }
        ModelProvider::Openai => {
            if haiku {
                params["reasoning"] = json!({"enabled":false});
            }
            if structured {
                params["response_format"] = json!({"type":"json_object"});
            }
        }
    }
    request = request.additional_params(params);
    Ok(request)
}

pub(super) fn response_text(response: CompletionResponse) -> Result<String> {
    if response.stop().is_failure() || response.tool_calls().next().is_some() {
        return Err(ServiceError::internal("Model did not complete an answer"));
    }
    let answer = response.text();
    if answer.is_empty() {
        return Err(ServiceError::internal("Model response has no answer text"));
    }
    if answer.len() > MAX_ANSWER_BYTES {
        return Err(ServiceError::internal("Model answer exceeds the limit"));
    }
    Ok(answer)
}

pub(super) fn failure(error: ProviderError) -> ServiceError {
    // Provider diagnostics can contain credentials, prompts, or response text.
    // Preserve useful status without exposing the SDK's full error payload.
    match &error {
        ProviderError::Truncated => ServiceError::internal("Model stream ended before completion"),
        ProviderError::Stalled(_) => ServiceError::internal("Model stream timed out"),
        _ => match error.provider_response_status() {
            Some(status) if !status.is_success() => {
                ServiceError::internal(format!("Model returned {status}"))
            }
            _ => ServiceError::internal("Model request or response failed"),
        },
    }
}

#[derive(Clone)]
struct BoundedHttp {
    inner: rig_reqwest::ReqwestClient,
}

fn body_limit(path: &str) -> usize {
    if path.ends_with("/chat/completions") || path.ends_with("/messages") {
        MAX_CHAT_BODY_BYTES
    } else {
        MAX_EMBEDDING_BODY_BYTES
    }
}

fn oversized() -> http_client::Error {
    http_client::Error::instance(std::io::Error::other("Model response exceeds the limit"))
}

fn sensitive_headers<T>(mut request: Request<T>) -> Request<T> {
    // Rig builds ordinary HeaderValues. Mark credentials before the shared
    // HTTP stack can format headers in its own diagnostics.
    for name in [
        "authorization",
        "proxy-authorization",
        "x-goog-api-key",
        "x-api-key",
        "api-key",
    ] {
        if let Some(value) = request.headers_mut().get_mut(name) {
            value.set_sensitive(true);
        }
    }
    request
}

impl HttpClientExt for BoundedHttp {
    fn send<T, U>(
        &self,
        request: Request<T>,
    ) -> impl std::future::Future<Output = http_client::Result<Response<LazyBody<U>>>>
           + WasmCompatSend
           + 'static
    where
        T: Into<Bytes> + WasmCompatSend,
        U: From<Bytes> + WasmCompatSend + 'static,
    {
        let inner = self.inner.clone();
        let limit = body_limit(request.uri().path());
        let request = sensitive_headers(request.map(Into::into));
        async move {
            let response = inner.send_streaming(request).await?;
            let (parts, mut stream) = response.into_parts();
            let body: LazyBody<U> = Box::pin(async move {
                let mut bytes = Vec::new();
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk?;
                    if bytes.len().saturating_add(chunk.len()) > limit {
                        return Err(oversized());
                    }
                    bytes.extend_from_slice(&chunk);
                }
                Ok(U::from(Bytes::from(bytes)))
            });
            Ok(Response::from_parts(parts, body))
        }
    }

    fn send_multipart<U>(
        &self,
        _request: Request<MultipartForm>,
    ) -> impl std::future::Future<Output = http_client::Result<Response<LazyBody<U>>>>
           + WasmCompatSend
           + 'static
    where
        U: From<Bytes> + WasmCompatSend + 'static,
    {
        std::future::ready(Err(http_client::Error::instance(std::io::Error::other(
            "Multipart model requests are unsupported",
        ))))
    }

    // The SDK transport trait fixes this error type; boxing it would change the contract.
    #[allow(clippy::result_large_err)]
    fn send_streaming<T>(
        &self,
        request: Request<T>,
    ) -> impl std::future::Future<Output = http_client::Result<StreamingResponse>> + WasmCompatSend
    where
        T: Into<Bytes> + WasmCompatSend,
    {
        let inner = self.inner.clone();
        let limit = body_limit(request.uri().path());
        let request = sensitive_headers(request.map(Into::into));
        async move {
            let response = inner.send_streaming(request).await?;
            let (parts, stream) = response.into_parts();
            let mut framer = Framing::Sse.framer().expect("SSE has a framer");
            let mut total = 0usize;
            let mut utf8_tail = Vec::new();
            let stream = stream.map(move |chunk| {
                let chunk = chunk?;
                total = total.saturating_add(chunk.len());
                if total > limit {
                    return Err(oversized());
                }
                // Rig owns parsing. Its framer is used here only to bound both
                // complete and unfinished SSE events before its decoder sees them.
                validate_utf8(&chunk, &mut utf8_tail)?;
                for part in chunk.chunks(8 * 1024) {
                    for frame in framer.push(part) {
                        if frame.as_bytes().len() > MAX_FRAME_BYTES {
                            return Err(oversized());
                        }
                    }
                    if framer.pending() > MAX_FRAME_BYTES {
                        return Err(oversized());
                    }
                }
                Ok(chunk)
            });
            Ok(Response::from_parts(
                parts,
                Box::pin(stream) as http_client::BoxedStream,
            ))
        }
    }
}

// Keep the SDK error type shared with the bounded transport.
#[allow(clippy::result_large_err)]
fn validate_utf8(bytes: &[u8], tail: &mut Vec<u8>) -> http_client::Result<()> {
    let bytes = if tail.is_empty() {
        Cow::Borrowed(bytes)
    } else {
        Cow::Owned([tail.as_slice(), bytes].concat())
    };
    let next = match std::str::from_utf8(&bytes) {
        Ok(_) => vec![],
        Err(error) if error.error_len().is_none() => bytes[error.valid_up_to()..].to_vec(),
        Err(_) => {
            return Err(http_client::Error::instance(std::io::Error::other(
                "Model stream is not UTF-8",
            )))
        }
    };
    *tail = next;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{client, Route};

    const PROBE: &str = "RAGREP_PROXY_PROBE";

    // Proxy settings are process environment, so the probe runs in a child
    // test process instead of changing the environment of parallel tests.
    #[tokio::test]
    async fn local_route_ignores_proxy_settings() {
        if std::env::var_os(PROBE).is_none() {
            let proxy = "http://127.0.0.1:9";
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "service::rig_model::tests::local_route_ignores_proxy_settings",
                ])
                .env(PROBE, "1")
                .env("HTTP_PROXY", proxy)
                .env("http_proxy", proxy)
                .env("ALL_PROXY", proxy)
                .env_remove("NO_PROXY")
                .env_remove("no_proxy")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let app = axum::Router::new().route("/", axum::routing::get(|| async { "local" }));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let local = client(Route::Local).unwrap().get(&url).send().await;
        assert_eq!(local.unwrap().text().await.unwrap(), "local");
        let provider = client(Route::Provider).unwrap().get(&url).send().await;
        assert!(provider.is_err(), "the probe proxy must be in effect");
    }
}
