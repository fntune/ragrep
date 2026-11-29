//! Rig embedding models behind the service's existing authorization boundary.
//!
//! The provider wires build requests and Rig owns dispatch/folding. The adapter
//! keeps the engine's compatible JSON contract: optional usage, indexed output,
//! omitted dimension overrides, and Gemini's per-input options and header auth.

use super::error::{Result, ServiceError};
use axum::http::{header, HeaderValue, Uri};
use rig_core::{
    embeddings::{Embedding, EmbeddingResponse},
    error::{EncodeError, ProviderError},
    http_client::DynHttpClient,
    operation,
    providers::{gemini, openai, voyageai},
    wire::{
        document::Unreassembled, Body, Capabilities, Decoder, Descriptor, Encoded, Flow, Mode, Out,
        Secret, Wire, WireEvent, WireFrame,
    },
    Model,
};
use serde_json::{json, Map, Value};

pub(super) struct EmbeddingRequest<'a> {
    pub provider: &'a str,
    pub model: &'a str,
    pub dimensions: Option<usize>,
    pub base: &'a str,
    pub credential: Option<&'a str>,
    pub suffix: &'a str,
    pub body: Value,
}

/// `http` must be the gateway's bounded, non-redirecting transport. Admission,
/// profile policy, endpoint authorization, and credential resolution stay there.
pub(super) async fn embed(http: DynHttpClient, request: EmbeddingRequest<'_>) -> Result<Value> {
    let (wire, texts) = GatewayWire::parse(request)?;
    let shape = wire.shape;
    let response = Model::new(wire, http)
        .call(texts)
        .await
        .map_err(provider_error)?;
    let mut output = response.raw;
    let object = output
        .as_object_mut()
        .ok_or_else(|| ServiceError::internal("Embedding provider returned invalid JSON"))?;
    match shape {
        Shape::Indexed => {
            object.insert(
                "data".into(),
                Value::Array(
                    response
                        .embeddings
                        .into_iter()
                        .enumerate()
                        .map(|(index, embedding)| json!({"index":index,"embedding":embedding.vec}))
                        .collect(),
                ),
            );
        }
        Shape::GeminiSingle => {
            let embedding = response.embeddings.into_iter().next().ok_or_else(|| {
                ServiceError::internal("Embedding provider returned an empty response")
            })?;
            object.remove("embeddings");
            object.insert("embedding".into(), json!({"values":embedding.vec}));
        }
        Shape::GeminiBatch => {
            object.remove("embedding");
            object.insert(
                "embeddings".into(),
                Value::Array(
                    response
                        .embeddings
                        .into_iter()
                        .map(|embedding| json!({"values":embedding.vec}))
                        .collect(),
                ),
            );
        }
    }
    Ok(output)
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Indexed,
    GeminiSingle,
    GeminiBatch,
}

#[derive(Clone)]
enum ProviderWire {
    OpenAi(Box<openai::wire::Embeddings>),
    Voyage(voyageai::wire::Embeddings),
    Gemini(gemini::embedding::Embeddings),
}

impl ProviderWire {
    fn describe(&self) -> Descriptor<'_> {
        match self {
            Self::OpenAi(wire) => wire.describe(),
            Self::Voyage(wire) => wire.describe(),
            Self::Gemini(wire) => wire.describe(),
        }
    }

    #[allow(clippy::result_large_err)]
    fn encode(&self, texts: Vec<String>, mode: Mode) -> std::result::Result<Encoded, EncodeError> {
        match self {
            Self::OpenAi(wire) => wire.encode(texts, mode),
            Self::Voyage(wire) => wire.encode(texts, mode),
            Self::Gemini(wire) => wire.encode(texts, mode),
        }
    }
}

#[derive(Clone)]
struct GatewayWire {
    inner: ProviderWire,
    shape: Shape,
    model: String,
    dimensions: Option<usize>,
    count: usize,
    endpoint: Uri,
    credential: Option<Secret>,
    options: Vec<Map<String, Value>>,
}

impl GatewayWire {
    fn parse(request: EmbeddingRequest<'_>) -> Result<(Self, Vec<String>)> {
        let EmbeddingRequest {
            provider,
            model,
            dimensions,
            base,
            credential,
            suffix,
            body,
        } = request;
        if model.trim().is_empty() || dimensions == Some(0) {
            return Err(ServiceError::invalid(
                "Embedding model/dimension is invalid",
            ));
        }
        let object = body
            .as_object()
            .ok_or_else(|| ServiceError::invalid("Embedding request must be an object"))?;
        let endpoint = format!("{}/{}", base.trim_end_matches('/'), suffix)
            .parse()
            .map_err(|_| ServiceError::invalid("Invalid embedding endpoint"))?;
        let key = credential.unwrap_or("").to_owned();
        let (inner, shape, texts, options, requested_dimensions) = match provider {
            "openai" | "voyage" => {
                if suffix != "embeddings" {
                    return Err(ServiceError::invalid("Unsupported embedding operation"));
                }
                check_model(object, model)?;
                let texts = match object.get("input") {
                    Some(Value::String(text)) => vec![text.clone()],
                    Some(Value::Array(values)) => values
                        .iter()
                        .map(|value| {
                            value.as_str().map(str::to_owned).ok_or_else(|| {
                                ServiceError::invalid("Embedding input must contain text strings")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?,
                    _ => {
                        return Err(ServiceError::invalid(
                            "Embedding input must contain text strings",
                        ))
                    }
                };
                let mut options = object.clone();
                options.remove("model");
                options.remove("input");
                let requested_dimensions = dimension(
                    object,
                    if provider == "openai" {
                        "dimensions"
                    } else {
                        "output_dimension"
                    },
                )?;
                let inner = if provider == "openai" {
                    if object
                        .get("encoding_format")
                        .is_some_and(|value| value != "float")
                    {
                        return Err(ServiceError::invalid(
                            "Embedding encoding_format must be float",
                        ));
                    }
                    ProviderWire::OpenAi(Box::new(openai::wire::Embeddings::new(
                        openai::OpenAIConfig::new(key).with_base_url(base),
                        model,
                        requested_dimensions,
                    )))
                } else {
                    let input_type = optional_string(object, "input_type")?;
                    if input_type
                        .as_deref()
                        .is_some_and(|kind| !matches!(kind, "query" | "document"))
                    {
                        return Err(ServiceError::invalid(
                            "Embedding input_type must be query or document",
                        ));
                    }
                    let truncation = object
                        .get("truncation")
                        .map(|value| {
                            value.as_bool().ok_or_else(|| {
                                ServiceError::invalid("Embedding truncation must be a boolean")
                            })
                        })
                        .transpose()?;
                    ProviderWire::Voyage(voyageai::wire::Embeddings {
                        provider: voyageai::VoyageAiConfig::new(key).with_base_url(base),
                        model: model.into(),
                        ndims: dimensions.or(requested_dimensions).unwrap_or(0),
                        input_type,
                        truncation,
                        output_dimension: requested_dimensions,
                    })
                };
                (
                    inner,
                    Shape::Indexed,
                    texts,
                    vec![options],
                    requested_dimensions,
                )
            }
            "gemini" => {
                let shape = if suffix == format!("models/{model}:embedContent") {
                    Shape::GeminiSingle
                } else if suffix == format!("models/{model}:batchEmbedContents") {
                    Shape::GeminiBatch
                } else {
                    return Err(ServiceError::invalid("Unsupported embedding operation"));
                };
                let requests = if shape == Shape::GeminiSingle {
                    vec![&body]
                } else {
                    object
                        .get("requests")
                        .and_then(Value::as_array)
                        .ok_or_else(|| {
                            ServiceError::invalid("Gemini requests must contain embedding requests")
                        })?
                        .iter()
                        .collect()
                };
                let expected_model = format!("models/{model}");
                check_model(object, &expected_model)?;
                let mut texts = Vec::with_capacity(requests.len());
                let mut options = Vec::with_capacity(requests.len());
                let mut requested_dimensions = None;
                for request in requests {
                    let object = request.as_object().ok_or_else(|| {
                        ServiceError::invalid("Gemini embedding request must be an object")
                    })?;
                    check_model(object, &expected_model)?;
                    let parts = object
                        .get("content")
                        .and_then(|content| content.get("parts"))
                        .and_then(Value::as_array)
                        .filter(|parts| !parts.is_empty())
                        .ok_or_else(|| {
                            ServiceError::invalid(
                                "Gemini embedding content must contain text parts",
                            )
                        })?;
                    let mut text = String::new();
                    for part in parts {
                        text.push_str(part.get("text").and_then(Value::as_str).ok_or_else(
                            || {
                                ServiceError::invalid(
                                    "Gemini embedding content must contain text parts",
                                )
                            },
                        )?);
                    }
                    optional_string(object, "taskType")?;
                    let camel = dimension(object, "outputDimensionality")?;
                    let snake = dimension(object, "output_dimensionality")?;
                    if camel.is_some() && snake.is_some() && camel != snake {
                        return Err(ServiceError::invalid(
                            "Gemini embedding dimension fields disagree",
                        ));
                    }
                    let requested = camel.or(snake);
                    if requested_dimensions.is_some()
                        && requested.is_some()
                        && requested_dimensions != requested
                    {
                        return Err(ServiceError::invalid(
                            "Embedding batch dimensions must agree",
                        ));
                    }
                    requested_dimensions = requested_dimensions.or(requested);
                    let mut fields = object.clone();
                    fields.remove("model");
                    options.push(fields);
                    texts.push(text);
                }
                // Rig's native Gemini wire puts credentials in the query and
                // appends /v1beta. The adapter supplies the admitted endpoint
                // and header credential after the native request is encoded.
                let wire = gemini::embedding::Embeddings::new(
                    gemini::GeminiConfig::new("").with_base_url(base),
                    model,
                    dimensions.or(requested_dimensions),
                );
                (
                    ProviderWire::Gemini(wire),
                    shape,
                    texts,
                    options,
                    requested_dimensions,
                )
            }
            _ => return Err(ServiceError::invalid("Unsupported embedding provider")),
        };
        if texts.is_empty() || texts.len() > 1024 {
            return Err(ServiceError::invalid(
                "Embedding input must contain 1-1024 texts",
            ));
        }
        if dimensions.is_some()
            && requested_dimensions.is_some()
            && dimensions != requested_dimensions
        {
            return Err(ServiceError::invalid(
                "Embedding dimensions do not match configured profile",
            ));
        }
        Ok((
            Self {
                inner,
                shape,
                model: model.into(),
                dimensions: dimensions.or(requested_dimensions),
                count: texts.len(),
                endpoint,
                credential: credential.map(|value| Secret::from(value.to_owned())),
                options,
            },
            texts,
        ))
    }
}

impl Wire for GatewayWire {
    type Op = operation::Embedding;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = Value;
    type Decoder<'id> = GatewayDecoder;
    type Reassembler = Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        let mut descriptor = self.inner.describe();
        descriptor.capabilities =
            Capabilities::embedding(1024, self.dimensions.unwrap_or(0)).declaring(self.dimensions);
        descriptor
    }

    fn encode(&self, texts: Vec<String>, mode: Mode) -> std::result::Result<Encoded, EncodeError> {
        let mut encoded = self.inner.encode(texts, mode)?;
        *encoded.request.uri_mut() = self.endpoint.clone();
        if self.credential.is_none() {
            encoded.request.headers_mut().remove(header::AUTHORIZATION);
        }
        if self.shape != Shape::Indexed {
            if let Some(credential) = &self.credential {
                let mut value = HeaderValue::from_str(credential.expose())
                    .map_err(|_| EncodeError::request("Invalid embedding credential"))?;
                value.set_sensitive(true);
                encoded
                    .request
                    .headers_mut()
                    .insert("x-goog-api-key", value);
            }
        }
        let Body::Bytes(bytes) = encoded.request.body() else {
            return Err(EncodeError::request("Embedding wire did not encode JSON"));
        };
        let mut body: Value = serde_json::from_slice(bytes)?;
        if self.shape == Shape::Indexed {
            let fields = body
                .as_object_mut()
                .ok_or_else(|| EncodeError::request("Invalid embedding wire body"))?;
            // Rig can infer a model's default width. The internal caller's
            // omission must remain an omission, including local HTTP models.
            fields.remove("dimensions");
            fields.remove("output_dimension");
            fields.extend(self.options[0].clone());
        } else {
            let requests = body
                .get_mut("requests")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| EncodeError::request("Invalid Gemini embedding wire body"))?;
            if requests.len() != self.options.len() {
                return Err(EncodeError::request(
                    "Invalid Gemini embedding request count",
                ));
            }
            for (request, options) in requests.iter_mut().zip(&self.options) {
                let fields = request
                    .as_object_mut()
                    .ok_or_else(|| EncodeError::request("Invalid Gemini embedding wire body"))?;
                fields.remove("output_dimensionality");
                fields.extend(options.clone());
            }
            if self.shape == Shape::GeminiSingle {
                body = requests.remove(0);
            }
        }
        *encoded.request.body_mut() = Body::Bytes(serde_json::to_vec(&body)?);
        Ok(encoded)
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        GatewayDecoder {
            shape: self.shape,
            model: self.model.clone(),
            count: self.count,
        }
    }
}

struct GatewayDecoder {
    shape: Shape,
    model: String,
    count: usize,
}

impl<'id> Decoder<'id, operation::Embedding> for GatewayDecoder {
    type Event = Value;

    fn classify(&self, frame: WireFrame) -> WireEvent<Value> {
        match serde_json::from_str(&frame.as_str()) {
            Ok(value) => WireEvent::Known(value),
            Err(error) => WireEvent::Corrupt(error),
        }
    }

    // The decoder must propagate the SDK's fixed ProviderError type.
    #[allow(clippy::result_large_err)]
    fn decode(
        &mut self,
        value: Value,
        out: Out<'id, operation::Embedding>,
    ) -> std::result::Result<Flow, ProviderError> {
        let invalid = || ProviderError::Response("Invalid embedding provider response".into());
        if value.get("error").is_some_and(|error| !error.is_null()) {
            return Err(invalid());
        }
        if let Some(model) = value.get("model") {
            let model = model.as_str().ok_or_else(invalid)?;
            if model != self.model
                && !(self.shape != Shape::Indexed && model == format!("models/{}", self.model))
            {
                return Err(invalid());
            }
        }
        let vectors: Vec<Vec<f64>> = if self.shape == Shape::Indexed {
            let data = value
                .get("data")
                .and_then(Value::as_array)
                .ok_or_else(invalid)?;
            let mut ordered = vec![None; self.count];
            for item in data {
                let index = item
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok())
                    .filter(|index| *index < self.count)
                    .ok_or_else(invalid)?;
                if ordered[index].is_some() {
                    return Err(invalid());
                }
                ordered[index] = Some(serde_json::from_value(
                    item.get("embedding").cloned().ok_or_else(invalid)?,
                )?);
            }
            ordered
                .into_iter()
                .map(|value| value.ok_or_else(invalid))
                .collect::<std::result::Result<_, _>>()?
        } else {
            let values = if let Some(embeddings) = value.get("embeddings").and_then(Value::as_array)
            {
                embeddings.iter().collect::<Vec<_>>()
            } else if let Some(embedding) = value.get("embedding") {
                vec![embedding]
            } else {
                return Err(invalid());
            };
            values
                .into_iter()
                .map(|embedding| {
                    serde_json::from_value(embedding.get("values").cloned().ok_or_else(invalid)?)
                        .map_err(ProviderError::from)
                })
                .collect::<std::result::Result<_, _>>()?
        };
        if vectors
            .iter()
            .any(|vector| vector.is_empty() || vector.iter().any(|number| !number.is_finite()))
        {
            return Err(invalid());
        }
        let mut response = EmbeddingResponse::new(
            vectors
                .into_iter()
                .map(|vec| Embedding {
                    document: String::new(),
                    vec,
                })
                .collect(),
        );
        response.model = Some(self.model.clone());
        response.usage.input_tokens = value
            .pointer("/usage/prompt_tokens")
            .or_else(|| value.pointer("/usage/total_tokens"))
            .and_then(Value::as_u64);
        response.usage.total_tokens = value.pointer("/usage/total_tokens").and_then(Value::as_u64);
        Ok(out.end(response))
    }
}

fn check_model(object: &Map<String, Value>, expected: &str) -> Result<()> {
    if object
        .get("model")
        .is_some_and(|model| model.as_str() != Some(expected))
    {
        return Err(ServiceError::invalid(
            "Embedding model does not match configured profile",
        ));
    }
    Ok(())
}

fn optional_string(object: &Map<String, Value>, field: &str) -> Result<Option<String>> {
    object
        .get(field)
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| ServiceError::invalid(format!("Embedding {field} must be a string")))
        })
        .transpose()
}

fn dimension(object: &Map<String, Value>, field: &str) -> Result<Option<usize>> {
    object
        .get(field)
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| {
                    ServiceError::invalid("Embedding dimensions must be positive integers")
                })
        })
        .transpose()
}

fn provider_error(error: ProviderError) -> ServiceError {
    // Never include provider bodies, URLs, input text, or credential diagnostics.
    if let Some(status) = error.provider_response_status() {
        return ServiceError::internal(format!("Embedding provider returned {status}"));
    }
    match error {
        ProviderError::Request(_) | ProviderError::UnsupportedOption(_) => {
            ServiceError::invalid("Embedding request is not supported by the provider")
        }
        ProviderError::MismatchedDimensions {
            requested,
            returned,
            ..
        } => ServiceError::internal(format!(
            "Embedding provider returned dimension {returned}; expected {requested}"
        )),
        _ => ServiceError::internal(
            "Embedding provider returned an invalid response or the request failed",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        extract::OriginalUri,
        http::{HeaderMap, StatusCode},
        routing::post,
        Json, Router,
    };
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct Observed {
        uri: Uri,
        headers: HeaderMap,
        body: Value,
    }

    struct Mock {
        base: String,
        requests: Arc<Mutex<Vec<Observed>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Mock {
        async fn new(reply: Value) -> Self {
            Self::status(StatusCode::OK, reply).await
        }

        async fn status(status: StatusCode, reply: Value) -> Self {
            let requests = Arc::new(Mutex::new(Vec::new()));
            let observed = requests.clone();
            let router = Router::new().route(
                "/*path",
                post(
                    move |OriginalUri(uri): OriginalUri,
                          headers: HeaderMap,
                          Json(body): Json<Value>| {
                        let observed = observed.clone();
                        let reply = reply.clone();
                        async move {
                            observed
                                .lock()
                                .unwrap()
                                .push(Observed { uri, headers, body });
                            (status, Json(reply))
                        }
                    },
                ),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/gateway/v1", listener.local_addr().unwrap());
            let task = tokio::spawn(async move {
                axum::serve(listener, router).await.unwrap();
            });
            Self {
                base,
                requests,
                task,
            }
        }

        async fn call(
            &self,
            provider: &str,
            suffix: &str,
            body: Value,
            credential: Option<&str>,
        ) -> Result<Value> {
            embed(
                super::super::rig_model::transport(super::super::rig_model::Route::Provider)
                    .unwrap(),
                EmbeddingRequest {
                    provider,
                    model: "fixture",
                    dimensions: Some(2),
                    base: &self.base,
                    credential,
                    suffix,
                    body,
                },
            )
            .await
        }

        fn observed(&self) -> Vec<Observed> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for Mock {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    #[tokio::test]
    async fn openai_preserves_dimension_omission_and_sorts_compatible_responses() {
        for explicit in [false, true] {
            let mock = Mock::new(json!({"data":[{"index":1,"embedding":[3.0,4.0]},{"index":0,"embedding":[1.0,2.0]}]})).await;
            let mut body = json!({"model":"text-embedding-3-small","input":["first","second"],"encoding_format":"float"});
            if explicit {
                body["dimensions"] = json!(2);
            }
            let result = embed(
                super::super::rig_model::transport(super::super::rig_model::Route::Provider)
                    .unwrap(),
                EmbeddingRequest {
                    provider: "openai",
                    model: "text-embedding-3-small",
                    dimensions: Some(2),
                    base: &mock.base,
                    credential: Some("fixture-secret"),
                    suffix: "embeddings",
                    body,
                },
            )
            .await
            .unwrap();
            assert_eq!(
                result["data"],
                json!([{"index":0,"embedding":[1.0,2.0]},{"index":1,"embedding":[3.0,4.0]}])
            );
            let requests = mock.observed();
            assert_eq!(requests.len(), 1);
            let sent = &requests[0];
            assert_eq!(sent.uri.path(), "/gateway/v1/embeddings");
            assert_eq!(sent.uri.query(), None);
            assert_eq!(sent.headers["authorization"], "Bearer fixture-secret");
            assert_eq!(sent.body["model"], "text-embedding-3-small");
            assert_eq!(sent.body["input"], json!(["first", "second"]));
            assert_eq!(sent.body["encoding_format"], "float");
            assert_eq!(sent.body.get("dimensions"), explicit.then_some(&json!(2)));
        }
    }

    #[tokio::test]
    async fn voyage_preserves_retrieval_role_options_and_index_order() {
        for kind in ["document", "query"] {
            let mock = Mock::new(json!({"data":[{"index":1,"embedding":[3.0,4.0]},{"index":0,"embedding":[1.0,2.0]}]})).await;
            let result = mock.call("voyage", "embeddings", json!({"model":"fixture","input":["first","second"],"input_type":kind,"truncation":false,"output_dimension":2}), Some("voyage-secret")).await.unwrap();
            assert_eq!(result["data"][0]["embedding"], json!([1.0, 2.0]));
            let sent = &mock.observed()[0];
            assert_eq!(sent.headers["authorization"], "Bearer voyage-secret");
            assert_eq!(sent.uri.query(), None);
            assert_eq!(sent.body["input_type"], kind);
            assert_eq!(sent.body["truncation"], false);
            assert_eq!(sent.body["output_dimension"], 2);
        }
    }

    #[tokio::test]
    async fn gemini_keeps_per_input_tasks_dimensions_content_and_header_auth() {
        let mock =
            Mock::new(json!({"embeddings":[{"values":[1.0,2.0]},{"values":[3.0,4.0]}]})).await;
        let body = json!({"requests":[
            {"model":"models/fixture","content":{"parts":[{"text":"first "},{"text":"document"}]},"taskType":"RETRIEVAL_DOCUMENT","outputDimensionality":2,"title":"Document title"},
            {"model":"models/fixture","content":{"parts":[{"text":"query"}]},"taskType":"RETRIEVAL_QUERY"}
        ]});
        let result = mock
            .call(
                "gemini",
                "models/fixture:batchEmbedContents",
                body.clone(),
                Some("gemini-secret"),
            )
            .await
            .unwrap();
        assert_eq!(
            result["embeddings"],
            json!([{"values":[1.0,2.0]},{"values":[3.0,4.0]}])
        );
        let sent = &mock.observed()[0];
        assert_eq!(
            sent.uri.path(),
            "/gateway/v1/models/fixture:batchEmbedContents"
        );
        assert_eq!(sent.uri.query(), None);
        assert_eq!(sent.headers["x-goog-api-key"], "gemini-secret");
        assert!(!sent.headers.contains_key("authorization"));
        assert_eq!(sent.body, body);
    }

    #[tokio::test]
    async fn gemini_single_keeps_the_single_endpoint_and_normalizes_compatible_reply() {
        for reply in [
            json!({"embedding":{"values":[1.0,2.0]}}),
            json!({"embeddings":[{"values":[1.0,2.0]}]}),
        ] {
            let mock = Mock::new(reply).await;
            let body = json!({"model":"models/fixture","content":{"parts":[{"text":"query"}]},"taskType":"RETRIEVAL_QUERY"});
            let result = mock
                .call("gemini", "models/fixture:embedContent", body.clone(), None)
                .await
                .unwrap();
            assert_eq!(result["embedding"], json!({"values":[1.0,2.0]}));
            assert!(result.get("embeddings").is_none());
            let sent = &mock.observed()[0];
            assert_eq!(sent.uri.path(), "/gateway/v1/models/fixture:embedContent");
            assert_eq!(sent.uri.query(), None);
            assert!(!sent.headers.contains_key("authorization"));
            assert!(!sent.headers.contains_key("x-goog-api-key"));
            assert_eq!(sent.body, body);
        }
    }

    #[tokio::test]
    async fn local_compatible_embeddings_do_not_invent_credentials_or_dimension_overrides() {
        for provider in ["openai", "voyage"] {
            let mock = Mock::new(json!({"data":[{"index":0,"embedding":[1.0,2.0]}]})).await;
            mock.call(
                provider,
                "embeddings",
                json!({"model":"fixture","input":["text"]}),
                None,
            )
            .await
            .unwrap();
            let sent = &mock.observed()[0];
            assert!(!sent.headers.contains_key("authorization"));
            assert_eq!(sent.uri.query(), None);
            assert!(sent.body.get("dimensions").is_none());
            assert!(sent.body.get("output_dimension").is_none());
        }
    }

    #[tokio::test]
    async fn responses_reject_missing_duplicate_out_of_range_indices_and_wrong_dimensions_or_model()
    {
        let invalid = [
            json!({"data":[]}),
            json!({"data":[{"index":0,"embedding":[1.0,2.0]}]}),
            json!({"data":[{"index":0,"embedding":[1.0,2.0]},{"index":0,"embedding":[3.0,4.0]}]}),
            json!({"data":[{"index":0,"embedding":[1.0,2.0]},{"index":2,"embedding":[3.0,4.0]}]}),
            json!({"data":[{"embedding":[1.0,2.0]},{"index":1,"embedding":[3.0,4.0]}]}),
            json!({"data":[{"index":0,"embedding":[1.0]},{"index":1,"embedding":[3.0]}]}),
            json!({"model":"wrong-model-secret","data":[{"index":0,"embedding":[1.0,2.0]},{"index":1,"embedding":[3.0,4.0]}]}),
        ];
        for reply in invalid {
            let mock = Mock::new(reply).await;
            let error = mock
                .call(
                    "openai",
                    "embeddings",
                    json!({"input":["private-one","private-two"]}),
                    Some("credential-secret"),
                )
                .await
                .unwrap_err();
            assert_eq!(error.code, "serviceUnavailable");
            assert!(!error.message.contains("secret"));
            assert!(!error.message.contains("private"));
        }
        let mock = Mock::new(json!({"embeddings":[{"values":[1.0,2.0]}]})).await;
        let error = mock.call("gemini", "models/fixture:batchEmbedContents", json!({"requests":[{"content":{"parts":[{"text":"first"}]}},{"content":{"parts":[{"text":"second"}]}}]}), None).await.unwrap_err();
        assert_eq!(error.code, "serviceUnavailable");
    }

    #[tokio::test]
    async fn request_model_and_dimensions_are_rejected_before_dispatch() {
        let mock = Mock::new(json!({})).await;
        for body in [
            json!({"model":"wrong-model","input":["text"]}),
            json!({"model":"fixture","input":["text"],"dimensions":3}),
            json!({"model":42,"input":["text"]}),
        ] {
            let error = mock
                .call("openai", "embeddings", body, None)
                .await
                .unwrap_err();
            assert_eq!(error.code, "invalidRequest");
        }
        let error = mock.call("gemini", "models/fixture:batchEmbedContents", json!({"requests":[{"model":"models/other","content":{"parts":[{"text":"text"}]}}]}), None).await.unwrap_err();
        assert_eq!(error.code, "invalidRequest");
        assert!(mock.observed().is_empty());
    }

    #[tokio::test]
    async fn provider_errors_never_expose_credentials_or_response_bodies() {
        let mock = Mock::status(
            StatusCode::UNAUTHORIZED,
            json!({"error":{"message":"credential-secret private-input http://sensitive-url"}}),
        )
        .await;
        let error = mock
            .call(
                "voyage",
                "embeddings",
                json!({"input":["private-input"]}),
                Some("credential-secret"),
            )
            .await
            .unwrap_err();
        assert_eq!(
            error.message,
            "Embedding provider returned 401 Unauthorized"
        );
        assert_eq!(
            mock.observed().len(),
            1,
            "Rig must not retry provider dispatch"
        );
    }
}
