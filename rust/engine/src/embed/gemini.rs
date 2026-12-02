//! Google Gemini embeddings — direct HTTP, no SDK.
//!
//! Uses the `batchEmbedContents` endpoint for batched query/document exports
//! and `embedContent` for one-shot served queries. `gemini-embedding-2` takes
//! the retrieval task as a text prefix instead of a `taskType` field, takes
//! image parts, and returns `outputDimensionality` dimensions.

use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use base64::Engine as _;
use reqwest::StatusCode;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use super::{Input, Part};
use crate::http::throttle::Throttle;

const BASE: &str = "https://generativelanguage.googleapis.com/v1beta";
pub const ENV_KEY: &str = "GEMINI_API_KEY";
const KEY_HEADER: &str = "x-goog-api-key";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const PROVIDER: &str = "gemini";
const MAX_API_BATCH: usize = 100;
const MAX_ATTEMPTS: u32 = 5;
/// Output dimensions when `embedding.dim` is not set.
const DEFAULT_DIM: usize = 3072;

const TASK_QUERY: &str = "RETRIEVAL_QUERY";
const TASK_DOCUMENT: &str = "RETRIEVAL_DOCUMENT";

const MULTIMODAL: &str = "gemini-embedding-2";
const QUERY_PREFIX: &str = "task: search result | query: ";
/// Images in one call. Google documents six per request; whether the batch
/// endpoint counts them per call or per sub-request is not verified, so no
/// call carries more.
const MAX_IMAGES: usize = 6;
/// Raw image bytes in one call. Base64 makes them 16 MiB in the body, below
/// the 20 MB request size that Google documents for inline data. One larger
/// image goes in a call alone.
const MAX_REQUEST_IMAGE_BYTES: usize = 12 << 20;
const IMAGE_MIMES: [&str; 2] = ["image/png", "image/jpeg"];

/// How a model takes the retrieval task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    /// A `taskType` field and text only: `gemini-embedding-001`,
    /// `text-embedding-004`, and other models.
    TaskType,
    /// The task as a text prefix, text and image parts, and an
    /// `outputDimensionality` field: `gemini-embedding-2`.
    Prefix,
}

/// The endpoint for the inputs that carry an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImageRoute {
    /// `batchEmbedContents`, together with text inputs, at most
    /// [`MAX_IMAGES`] images per call.
    Batch,
    /// One `embedContent` call per input with an image. An embedder moves
    /// here for the rest of its life when a batch call that carries an image
    /// fails with HTTP 400, because Google does not document image parts in
    /// `batchEmbedContents`.
    Single,
}

/// The purpose of the inputs in a Gemini request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Query,
    Document,
}

/// Runs before each Gemini HTTP send. An error refuses that send.
pub type SendCheck = dyn Fn(&mut SendAttempt) -> Result<()> + Send + Sync;

/// The request being checked and any guard that must live until it returns.
pub struct SendAttempt {
    task: Task,
    guard: Option<Box<dyn Send>>,
}

impl SendAttempt {
    /// Whether the request carries queries or documents.
    pub fn task(&self) -> Task {
        self.task
    }

    /// Keep a caller's guard alive through the send and response handling.
    pub fn hold_guard(&mut self, guard: impl Send + 'static) {
        self.guard = Some(Box::new(guard));
    }
}

/// The caller refused to send a Gemini request. The source is the caller's error.
#[derive(Clone, Debug)]
pub struct SendRefused(Arc<anyhow::Error>);

impl SendRefused {
    fn new(source: anyhow::Error) -> Self {
        Self(Arc::new(source))
    }
}

impl std::fmt::Display for SendRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Gemini send refused: {}", self.0)
    }
}

impl std::error::Error for SendRefused {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref().as_ref())
    }
}

#[cfg(test)]
pub(crate) fn test_refusal() -> anyhow::Error {
    SendRefused::new(anyhow::anyhow!("test authorization refused")).into()
}

pub struct Embedder {
    api_key: Zeroizing<String>,
    model: String,
    /// `models/{model}`, the model name inside a request body.
    name: String,
    dim: usize,
    format: Format,
    image_route: Mutex<ImageRoute>,
    base: String,
    concurrency: usize,
    /// Long-timeout client for ingest document batches.
    client: reqwest::blocking::Client,
    /// Short-timeout client for served queries (fails fast → BM25 + breaker).
    query_client: reqwest::blocking::Client,
    send_check: Option<Arc<SendCheck>>,
}

impl Embedder {
    /// `base_url` overrides the public endpoint (proxies/gateways) and makes
    /// the API key optional — with an empty key no `x-goog-api-key` header is
    /// sent. `dim` is the output dimension, 3072 when `None`; for
    /// `gemini-embedding-2` it is also sent as `outputDimensionality`.
    /// `concurrency` is the document-embed in-flight window (1 = sequential).
    pub fn new(
        api_key: String,
        model: &str,
        base_url: Option<&str>,
        dim: Option<usize>,
        concurrency: usize,
    ) -> Result<Self> {
        ensure!(
            !api_key.is_empty() || base_url.is_some(),
            "Gemini API key is required for the public endpoint"
        );
        let (client, query_client) = super::http_clients(REQUEST_TIMEOUT, concurrency)?;
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            model: model.to_string(),
            name: format!("models/{model}"),
            dim: dim.unwrap_or(DEFAULT_DIM),
            format: if model == MULTIMODAL {
                Format::Prefix
            } else {
                Format::TaskType
            },
            image_route: Mutex::new(ImageRoute::Batch),
            base: super::resolve_base(base_url, BASE),
            concurrency,
            client,
            query_client,
            send_check: None,
        })
    }

    /// Check permission after building each request and before sending it.
    /// Engine retries and image fallback each make a new check.
    pub fn with_send_check(mut self, check: Arc<SendCheck>) -> Result<Self> {
        // Keep all retries on the checked path, including protocol retries.
        (self.client, self.query_client) =
            super::http_clients_with(REQUEST_TIMEOUT, self.concurrency, || {
                crate::http::client().retry(reqwest::retry::never())
            })?;
        self.send_check = Some(check);
        Ok(self)
    }

    fn request<'a>(&'a self, parts: Vec<RequestPart<'a>>, task: Task) -> Request<'a> {
        let (task_type, output_dimensionality) = match (self.format, task) {
            (Format::TaskType, Task::Query) => (Some(TASK_QUERY), None),
            (Format::TaskType, Task::Document) => (Some(TASK_DOCUMENT), None),
            (Format::Prefix, _) => (None, Some(self.dim)),
        };
        Request {
            model: &self.name,
            content: Content { parts },
            task_type,
            output_dimensionality,
        }
    }

    fn query_request<'a>(&'a self, text: &'a str) -> Request<'a> {
        let text = match self.format {
            Format::TaskType => Cow::Borrowed(text),
            Format::Prefix => Cow::Owned(format!("{QUERY_PREFIX}{text}")),
        };
        self.request(vec![RequestPart::Text { text }], Task::Query)
    }

    /// Fail on an input this model does not take.
    fn check(&self, input: &Input<'_>) -> Result<()> {
        for part in &input.parts {
            if let Part::Image { mime, .. } = *part {
                ensure!(
                    self.format == Format::Prefix,
                    "{} embeds text only; {MULTIMODAL} embeds images",
                    self.model
                );
                ensure!(
                    IMAGE_MIMES.contains(&mime),
                    "{} takes PNG or JPEG images, not {mime}",
                    self.model
                );
            }
        }
        let images = images(input).0;
        ensure!(
            images <= MAX_IMAGES,
            "an input has {images} images; {} takes at most {MAX_IMAGES} per request",
            self.model
        );
        Ok(())
    }

    /// The request of a checked input, its images encoded.
    fn document_request<'a>(&'a self, input: &Input<'a>) -> Request<'a> {
        let parts = input
            .parts
            .iter()
            .map(|part| match *part {
                Part::Text(text) => RequestPart::Text {
                    text: document_text(self.format, input.title, text),
                },
                Part::Image { mime, bytes } => RequestPart::Image {
                    inline_data: Blob {
                        mime_type: mime,
                        data: base64::engine::general_purpose::STANDARD.encode(bytes),
                    },
                },
            })
            .collect();
        self.request(parts, Task::Document)
    }

    /// Embed texts as queries or as untitled documents, in batches.
    fn embed_texts(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        task: Task,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        let throttle = Mutex::new(self.ingest_throttle());
        super::checkpoint::embed_documents_with_progress(
            texts,
            batch_size.clamp(1, MAX_API_BATCH),
            checkpoint,
            self.dim,
            self.concurrency,
            || super::pace(&throttle),
            |batch| {
                let requests: Vec<Request<'_>> = batch
                    .iter()
                    .map(|&text| match task {
                        Task::Query => self.query_request(text),
                        Task::Document => self.request(
                            vec![RequestPart::Text {
                                text: document_text(self.format, "", text),
                            }],
                            Task::Document,
                        ),
                    })
                    .collect();
                self.batch(&requests, task, &throttle)
            },
            progress,
        )
    }

    fn embed_prefixed(
        &self,
        inputs: &[Input<'_>],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        let throttle = Mutex::new(self.ingest_throttle());
        super::checkpoint::run(
            inputs,
            super::checkpoint::fingerprint_inputs(inputs),
            batch_size.clamp(1, MAX_API_BATCH),
            checkpoint,
            self.dim,
            self.concurrency,
            || super::pace(&throttle),
            |batch| self.embed_input_batch(batch, &throttle),
            progress,
        )
    }

    /// Embed one driver batch of inputs in as many calls as the image limits
    /// and the image route need, keeping input order. Every input is checked
    /// before the first call; images are encoded per call, so one call's
    /// encoded images are in memory at a time.
    fn embed_input_batch(
        &self,
        inputs: &[Input<'_>],
        throttle: &Mutex<Throttle>,
    ) -> Result<Vec<Vec<f32>>> {
        for input in inputs {
            self.check(input)?;
        }
        let mut vectors = Vec::with_capacity(inputs.len());
        let mut at = 0;
        while at < inputs.len() {
            let route = self.image_route();
            let call = next_call(&inputs[at..], route);
            let requests: Vec<Request<'_>> = inputs[at..at + call.len]
                .iter()
                .map(|input| self.document_request(input))
                .collect();
            let result = if call.single {
                self.one(&requests[0], throttle).map(|vector| vec![vector])
            } else {
                self.batch(&requests, Task::Document, throttle)
            };
            match result {
                Ok(done) => {
                    vectors.extend(done);
                    at += call.len;
                }
                Err(err) if route == ImageRoute::Batch && call.images > 0 && rejected(&err) => {
                    tracing::warn!(
                        target: "ragrep::embed",
                        "{}: batchEmbedContents rejected images ({err:#}); embedding each image input with embedContent",
                        self.model
                    );
                    *self
                        .image_route
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = ImageRoute::Single;
                }
                Err(err) => return Err(err),
            }
        }
        Ok(vectors)
    }

    fn image_route(&self) -> ImageRoute {
        *self
            .image_route
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn one(&self, request: &Request<'_>, throttle: &Mutex<Throttle>) -> Result<Vec<f32>> {
        let response: OneResponse = with_retry(throttle, || {
            self.post(&self.client, "embedContent", Task::Document, request)
        })?;
        Ok(self.checked(vec![response.embedding.values], 1)?.remove(0))
    }

    fn batch(
        &self,
        requests: &[Request<'_>],
        task: Task,
        throttle: &Mutex<Throttle>,
    ) -> Result<Vec<Vec<f32>>> {
        let body = BatchRequest { requests };
        let response: BatchResponse = with_retry(throttle, || {
            self.post(&self.client, "batchEmbedContents", task, &body)
        })?;
        self.checked(
            response.embeddings.into_iter().map(|e| e.values).collect(),
            requests.len(),
        )
    }

    /// One vector of `dim` per input, L2-normalized.
    fn checked(&self, vectors: Vec<Vec<f32>>, inputs: usize) -> Result<Vec<Vec<f32>>> {
        ensure!(
            vectors.len() == inputs,
            "Gemini returned {} vectors for {inputs} inputs",
            vectors.len()
        );
        if let Some(vector) = vectors.iter().find(|v| v.len() != self.dim) {
            bail!(
                "Gemini returned a vector of {} dimensions, not {}",
                vector.len(),
                self.dim
            );
        }
        Ok(vectors.into_iter().map(normalize).collect())
    }

    /// POST `body` to `verb` with the key in `x-goog-api-key`, only when a key
    /// is present (keyless self-hosted endpoints reject or ignore an empty
    /// key).
    fn post<T: DeserializeOwned>(
        &self,
        client: &reqwest::blocking::Client,
        verb: &'static str,
        task: Task,
        body: &impl Serialize,
    ) -> Result<T> {
        let url = format!("{}/models/{}:{verb}", self.base, self.model);
        let request = client.post(&url);
        let request = if self.api_key.is_empty() {
            request
        } else {
            request.header(KEY_HEADER, self.api_key.as_str())
        };
        let context = || format!("sending Gemini {verb} request");
        let request = request.json(body).build().with_context(context)?;
        let mut attempt = SendAttempt { task, guard: None };
        if let Some(check) = &self.send_check {
            check(&mut attempt).map_err(SendRefused::new)?;
        }
        let response = client.execute(request).with_context(context)?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(Failed { verb, status, body }.into());
        }
        response
            .json()
            .with_context(|| format!("parsing Gemini {verb} response"))
    }

    /// Inter-dispatch pacing and retry-backoff state. `concurrency > 1` is an
    /// explicit paid-tier declaration, so pacing starts at the floor instead
    /// of the free-tier default; 429s still raise it adaptively.
    fn ingest_throttle(&self) -> Throttle {
        if self.concurrency > 1 {
            Throttle::new(0.1, 0.1, 60.0)
        } else {
            // Gemini's free tier has tighter limits than OpenAI; start moderate.
            Throttle::new(2.0, 0.1, 60.0)
        }
    }
}

impl super::Embedder for Embedder {
    fn provider(&self) -> &str {
        PROVIDER
    }
    fn model(&self) -> &str {
        &self.model
    }
    fn dim(&self) -> usize {
        self.dim
    }

    fn task_format(&self) -> &str {
        match self.format {
            Format::TaskType => "taskType:RETRIEVAL_DOCUMENT",
            Format::Prefix => "prefix:title|text",
        }
    }

    fn document_text<'t>(&self, title: &str, text: &'t str) -> Cow<'t, str> {
        document_text(self.format, title, text)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let response: OneResponse = self.post(
            &self.query_client,
            "embedContent",
            Task::Query,
            &self.query_request(text),
        )?;
        Ok(self.checked(vec![response.embedding.values], 1)?.remove(0))
    }

    fn embed_queries(&self, texts: &[&str], batch_size: usize) -> Result<Vec<Vec<f32>>> {
        self.embed_texts(texts, batch_size, None, Task::Query, &|_, _| {})
    }

    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_texts(texts, batch_size, checkpoint, Task::Document, &|_, _| {})
    }

    fn embed_documents_with_progress(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_texts(texts, batch_size, checkpoint, Task::Document, progress)
    }

    fn embed_inputs(
        &self,
        inputs: &[Input<'_>],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        match self.format {
            Format::TaskType => {
                super::embed_text_inputs(self, inputs, batch_size, checkpoint, progress)
            }
            Format::Prefix => self.embed_prefixed(inputs, batch_size, checkpoint, progress),
        }
    }
}

/// The document text a model embeds: the raw text, or for
/// `gemini-embedding-2` the text after its title, `none` without one.
fn document_text<'t>(format: Format, title: &str, text: &'t str) -> Cow<'t, str> {
    match format {
        Format::TaskType => Cow::Borrowed(text),
        Format::Prefix => {
            let title = match title.trim() {
                "" => "none",
                title => title,
            };
            Cow::Owned(format!("title: {title} | text: {text}"))
        }
    }
}

/// The inputs of one call from the front of `inputs`.
struct Call {
    len: usize,
    images: usize,
    /// One input with an image, to `embedContent`.
    single: bool,
}

/// The image parts of an input and the sum of their bytes.
fn images(input: &Input<'_>) -> (usize, usize) {
    input
        .parts
        .iter()
        .fold((0, 0), |(n, bytes), part| match part {
            Part::Image { bytes: image, .. } => (n + 1, bytes + image.len()),
            Part::Text(_) => (n, bytes),
        })
}

fn next_call(inputs: &[Input<'_>], route: ImageRoute) -> Call {
    let first = images(&inputs[0]).0;
    if route == ImageRoute::Single && first > 0 {
        return Call {
            len: 1,
            images: first,
            single: true,
        };
    }
    let mut call = Call {
        len: 0,
        images: 0,
        single: false,
    };
    let mut held = 0;
    for input in inputs.iter().take(MAX_API_BATCH) {
        let (images, bytes) = images(input);
        let routed_alone = route == ImageRoute::Single && images > 0;
        if call.len > 0
            && (routed_alone
                || call.images + images > MAX_IMAGES
                || held + bytes > MAX_REQUEST_IMAGE_BYTES)
        {
            break;
        }
        call.len += 1;
        call.images += images;
        held += bytes;
    }
    call
}

/// A non-success HTTP response.
#[derive(Debug, thiserror::Error)]
#[error("Gemini {verb} failed: HTTP {status} — {body}")]
struct Failed {
    verb: &'static str,
    status: StatusCode,
    body: String,
}

fn failed(err: &anyhow::Error) -> Option<&Failed> {
    err.downcast_ref::<Failed>()
}

fn rejected(err: &anyhow::Error) -> bool {
    failed(err).is_some_and(|failed| failed.status == StatusCode::BAD_REQUEST)
}

fn rate_limited(err: &anyhow::Error) -> bool {
    failed(err).is_some_and(|failed| {
        failed.status == StatusCode::TOO_MANY_REQUESTS || failed.body.contains("RESOURCE_EXHAUSTED")
    })
}

/// One call with Gemini's rate-limit retry/backoff.
fn with_retry<T>(throttle: &Mutex<Throttle>, call: impl Fn() -> Result<T>) -> Result<T> {
    let mut attempt = 0u32;
    loop {
        attempt += 1;
        match call() {
            Ok(value) => {
                super::lock_throttle(throttle).on_success();
                return Ok(value);
            }
            Err(e) if rate_limited(&e) => {
                if attempt >= MAX_ATTEMPTS {
                    return Err(e).context("Gemini embed: rate-limit exhausted");
                }
                let delay = {
                    let mut throttle = super::lock_throttle(throttle);
                    throttle.on_rate_limit(None);
                    throttle.delay
                };
                tracing::warn!(
                    target: "ragrep::embed",
                    "gemini rate-limited; sleeping {delay:.1}s (attempt {attempt}/{MAX_ATTEMPTS})"
                );
                thread::sleep(Duration::from_secs_f32(delay));
            }
            Err(e) => return Err(e),
        }
    }
}

#[derive(Serialize)]
struct Content<'a> {
    parts: Vec<RequestPart<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum RequestPart<'a> {
    Text { text: Cow<'a, str> },
    Image { inline_data: Blob<'a> },
}

#[derive(Serialize)]
struct Blob<'a> {
    mime_type: &'a str,
    /// Base64 of the bytes.
    data: String,
}

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    content: Content<'a>,
    #[serde(rename = "taskType", skip_serializing_if = "Option::is_none")]
    task_type: Option<&'a str>,
    #[serde(
        rename = "outputDimensionality",
        skip_serializing_if = "Option::is_none"
    )]
    output_dimensionality: Option<usize>,
}

#[derive(Serialize)]
struct BatchRequest<'a> {
    requests: &'a [Request<'a>],
}

#[derive(Deserialize)]
struct EmbeddingValues {
    values: Vec<f32>,
}

#[derive(Deserialize)]
struct OneResponse {
    embedding: EmbeddingValues,
}

#[derive(Deserialize)]
struct BatchResponse {
    embeddings: Vec<EmbeddingValues>,
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Weak,
    };

    use super::*;
    use crate::embed::mock;
    use crate::embed::Embedder as _;
    use serde_json::{json, Value};

    const DIM: usize = 8;
    const STANDARD: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

    /// A unit vector on the axis that the part names: the digits that end its
    /// text, or the digits of its image bytes.
    fn axis(part: &Value) -> Value {
        let label = match part["text"].as_str() {
            Some(text) => text.to_string(),
            None => {
                let data = part["inline_data"]["data"].as_str().unwrap();
                String::from_utf8(STANDARD.decode(data).unwrap()).unwrap()
            }
        };
        let digits: String = label.chars().filter(char::is_ascii_digit).collect();
        let mut values = vec![0.0; DIM];
        values[digits.parse::<usize>().unwrap()] = 1.0;
        json!({ "values": values })
    }

    fn reply(req: &mock::Captured) -> mock::Reply {
        if req.path.ends_with(":batchEmbedContents") {
            let embeddings: Vec<Value> = req.body["requests"]
                .as_array()
                .unwrap()
                .iter()
                .map(|request| axis(&request["content"]["parts"][0]))
                .collect();
            mock::Reply::ok(json!({ "embeddings": embeddings }))
        } else {
            mock::Reply::ok(json!({ "embedding": axis(&req.body["content"]["parts"][0]) }))
        }
    }

    fn unit(i: usize) -> Vec<f32> {
        let mut v = vec![0.0; DIM];
        v[i] = 1.0;
        v
    }

    fn multimodal(server: &mock::Server) -> Embedder {
        Embedder::new(String::new(), MULTIMODAL, Some(server.base()), Some(DIM), 1).unwrap()
    }

    fn embed(embedder: &Embedder, inputs: &[Input<'_>]) -> Result<Vec<Vec<f32>>> {
        embedder.embed_inputs(inputs, 100, None, &|_, _| {})
    }

    fn calls(server: &mock::Server) -> Vec<(String, usize)> {
        server
            .requests()
            .iter()
            .map(|req| {
                let verb = req.path.rsplit(':').next().unwrap().to_string();
                let n = req.body["requests"].as_array().map_or(1, Vec::len);
                (verb, n)
            })
            .collect()
    }

    fn batch(n: usize) -> (String, usize) {
        ("batchEmbedContents".into(), n)
    }

    fn single() -> (String, usize) {
        ("embedContent".into(), 1)
    }

    #[test]
    fn send_check_runs_once_before_each_retry_and_image_fallback() {
        for checked in [false, true] {
            let guard = Arc::new(Mutex::new(Weak::<()>::new()));
            let guards_at_receive = Arc::new(Mutex::new(Vec::new()));
            let server = Arc::new(mock::Server::start({
                let guard = Arc::clone(&guard);
                let guards_at_receive = Arc::clone(&guards_at_receive);
                move |index, req| {
                    guards_at_receive
                        .lock()
                        .unwrap()
                        .push(guard.lock().unwrap().upgrade().is_some());
                    match index {
                        0 | 1 => mock::Reply {
                            status: if index == 0 { 429 } else { 400 },
                            body: "{}".into(),
                            location: None,
                        },
                        _ => reply(req),
                    }
                }
            }));
            let checks = Arc::new(Mutex::new(Vec::new()));
            let mut embedder = multimodal(&server);
            if checked {
                let server = Arc::clone(&server);
                let checks = Arc::clone(&checks);
                let guard = Arc::clone(&guard);
                embedder = embedder
                    .with_send_check(Arc::new(move |attempt| {
                        checks
                            .lock()
                            .unwrap()
                            .push((attempt.task(), server.requests().len()));
                        let active = Arc::new(());
                        *guard.lock().unwrap() = Arc::downgrade(&active);
                        attempt.hold_guard(active);
                        Ok(())
                    }))
                    .unwrap();
            }

            let inputs = [Input::image("", "image/png", b"img0")];
            assert_eq!(embed(&embedder, &inputs).unwrap(), [unit(0)]);
            assert_eq!(embedder.embed_query("t1").unwrap(), unit(1));
            assert_eq!(calls(&server), [batch(1), batch(1), single(), single()]);
            assert_eq!(*guards_at_receive.lock().unwrap(), [checked; 4]);
            assert!(guard.lock().unwrap().upgrade().is_none());
            let checks = checks.lock().unwrap();
            if checked {
                assert_eq!(
                    *checks,
                    [
                        (Task::Document, 0),
                        (Task::Document, 1),
                        (Task::Document, 2),
                        (Task::Query, 3),
                    ]
                );
            } else {
                assert!(checks.is_empty());
            }
        }
    }

    #[test]
    fn checked_query_batch_is_dispatched_as_a_query() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server)
            .with_send_check(Arc::new(|attempt| {
                assert_eq!(attempt.task(), Task::Query);
                Ok(())
            }))
            .unwrap();

        assert_eq!(
            embedder.embed_queries(&["t0", "t1"], 2).unwrap(),
            [unit(0), unit(1)]
        );
        assert_eq!(calls(&server), [batch(2)]);
    }

    #[test]
    fn checked_send_holds_its_guard_until_the_body_is_read() {
        struct Guard(std::sync::mpsc::Sender<()>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
            }
        }

        let (release, released) = std::sync::mpsc::channel();
        let released = Arc::new(Mutex::new(released));
        let held = Arc::new(Mutex::new(None));
        let server = mock::Server::start_with_body_gate(|_, req| reply(req), {
            let released = Arc::clone(&released);
            let held = Arc::clone(&held);
            move || {
                *held.lock().unwrap() = Some(matches!(
                    released
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_millis(300)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                ));
            }
        });
        let embedder = multimodal(&server)
            .with_send_check(Arc::new(move |attempt| {
                attempt.hold_guard(Guard(release.clone()));
                Ok(())
            }))
            .unwrap();

        assert_eq!(embedder.embed_query("t0").unwrap(), unit(0));
        assert_eq!(*held.lock().unwrap(), Some(true));
        released.lock().unwrap().try_recv().unwrap();
    }

    #[test]
    fn refused_send_does_not_reach_the_server_or_trigger_another_attempt() {
        for first_status in [None, Some(429), Some(400)] {
            let allowed = usize::from(first_status.is_some());
            let server = mock::Server::start(move |_, _| mock::Reply {
                status: first_status.unwrap_or(500),
                body: "{}".into(),
                location: None,
            });
            let checks = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&checks);
            let embedder = multimodal(&server)
                .with_send_check(Arc::new(move |_| {
                    if counted.fetch_add(1, Ordering::Relaxed) < allowed {
                        return Ok(());
                    }
                    // The callback's error must never count as an HTTP response.
                    Err(Failed {
                        verb: "batchEmbedContents",
                        status: StatusCode::BAD_REQUEST,
                        body: "RESOURCE_EXHAUSTED".into(),
                    }
                    .into())
                }))
                .unwrap();

            let error = embed(&embedder, &[Input::image("", "image/png", b"img0")]).unwrap_err();

            assert!(error.is::<SendRefused>(), "{error:#}");
            assert!(error.chain().any(|cause| cause.is::<Failed>()));
            assert_eq!(checks.load(Ordering::Relaxed), allowed + 1);
            assert_eq!(calls(&server), vec![batch(1); allowed]);
        }
    }

    #[test]
    fn multimodal_query_takes_the_task_prefix_and_the_dim() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server);

        assert_eq!(embedder.embed_query("q3").unwrap(), unit(3));
        assert_eq!(embedder.embed_queries(&["q1"], 8).unwrap(), [unit(1)]);

        let requests = server.requests();
        assert_eq!(requests[0].path, "/models/gemini-embedding-2:embedContent");
        assert_eq!(
            requests[0].body,
            json!({"model":"models/gemini-embedding-2","content":{"parts":[{"text":"task: search result | query: q3"}]},"outputDimensionality":8})
        );
        assert_eq!(
            requests[1].body,
            json!({"requests":[{"model":"models/gemini-embedding-2","content":{"parts":[{"text":"task: search result | query: q1"}]},"outputDimensionality":8}]})
        );
    }

    #[test]
    fn multimodal_documents_take_their_title_or_none() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server);

        let vectors = embed(
            &embedder,
            &[Input::text("Receipt", "t0"), Input::text(" ", "t1")],
        )
        .unwrap();
        assert_eq!(
            embedder.embed_documents(&["t2"], 8, None).unwrap(),
            [unit(2)]
        );

        assert_eq!(vectors, [unit(0), unit(1)]);
        let requests = server.requests();
        assert_eq!(
            requests[0].path,
            "/models/gemini-embedding-2:batchEmbedContents"
        );
        assert_eq!(
            requests[0].body,
            json!({"requests":[
                {"model":"models/gemini-embedding-2","content":{"parts":[{"text":"title: Receipt | text: t0"}]},"outputDimensionality":8},
                {"model":"models/gemini-embedding-2","content":{"parts":[{"text":"title: none | text: t1"}]},"outputDimensionality":8}
            ]})
        );
        assert_eq!(
            requests[1].body["requests"][0]["content"]["parts"][0]["text"],
            "title: none | text: t2"
        );
    }

    #[test]
    fn multimodal_image_rides_inline_data() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server);

        let vectors = embed(&embedder, &[Input::image("Shot", "image/png", b"img0")]).unwrap();

        assert_eq!(vectors, [unit(0)]);
        assert_eq!(
            server.requests()[0].body,
            json!({"requests":[{"model":"models/gemini-embedding-2","content":{"parts":[{"inline_data":{"mime_type":"image/png","data":"aW1nMA=="}}]},"outputDimensionality":8}]})
        );
    }

    #[test]
    fn mixed_batch_splits_at_six_images_per_call_in_order() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server);
        let bytes: Vec<Vec<u8>> = (0..DIM).map(|i| format!("img{i}").into_bytes()).collect();
        let inputs: Vec<Input<'_>> = (0..DIM)
            .map(|i| match i {
                3 => Input::text("", "t3"),
                _ => Input::image("", "image/jpeg", &bytes[i]),
            })
            .collect();

        let vectors = embed(&embedder, &inputs).unwrap();

        assert_eq!(vectors, (0..DIM).map(unit).collect::<Vec<_>>());
        assert_eq!(calls(&server), [batch(7), batch(1)]);
        let first = &server.requests()[0].body["requests"];
        assert_eq!(
            first[3]["content"]["parts"][0]["text"],
            "title: none | text: t3"
        );
        assert_eq!(
            first[0]["content"]["parts"][0]["inline_data"]["mime_type"],
            "image/jpeg"
        );
    }

    #[test]
    fn image_bytes_split_calls_at_the_request_limit() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server);
        // Three images of 5 MiB: two fit in the 12 MiB of one call.
        let bytes: Vec<Vec<u8>> = (0..3)
            .map(|i| {
                let mut image = format!("img{i}").into_bytes();
                image.resize(5 << 20, b' ');
                image
            })
            .collect();
        let inputs: Vec<Input<'_>> = bytes
            .iter()
            .map(|image| Input::image("", "image/png", image))
            .collect();

        let vectors = embed(&embedder, &inputs).unwrap();

        assert_eq!(vectors, (0..3).map(unit).collect::<Vec<_>>());
        assert_eq!(calls(&server), [batch(2), batch(1)]);
    }

    #[test]
    fn redirect_is_not_followed_with_the_key_and_the_image() {
        let elsewhere = mock::Server::start(|_, req| reply(req));
        let target = format!(
            "{}/models/gemini-embedding-2:batchEmbedContents",
            elsewhere.base()
        );
        let server = mock::Server::start(move |_, _| mock::Reply::redirect(307, target.clone()));
        let embedder = Embedder::new(
            "g-key".into(),
            MULTIMODAL,
            Some(server.base()),
            Some(DIM),
            1,
        )
        .unwrap();

        let err = embed(&embedder, &[Input::image("", "image/png", b"img0")]).unwrap_err();

        assert!(format!("{err:#}").contains("HTTP 307"), "{err:#}");
        assert_eq!(calls(&server), [batch(1)]);
        assert!(elsewhere.requests().is_empty());
    }

    #[test]
    fn rejected_image_batch_falls_back_to_one_embed_content_per_image() {
        let server = mock::Server::start(|_, req| {
            let batch = req.path.ends_with(":batchEmbedContents");
            if batch && req.body.to_string().contains("inline_data") {
                return mock::Reply {
                    status: 400,
                    body: json!({"error":{"code":400,"status":"INVALID_ARGUMENT"}}).to_string(),
                    location: None,
                };
            }
            reply(req)
        });
        let embedder = multimodal(&server);
        let inputs = [
            Input::text("", "t0"),
            Input::image("", "image/png", b"img1"),
            Input::text("", "t2"),
        ];

        let vectors = embed(&embedder, &inputs).unwrap();

        assert_eq!(vectors, [unit(0), unit(1), unit(2)]);
        assert_eq!(calls(&server), [batch(3), batch(1), single(), batch(1)]);
        assert_eq!(embedder.image_route(), ImageRoute::Single);
        let image = &server.requests()[2].body;
        assert_eq!(
            image,
            &json!({"model":"models/gemini-embedding-2","content":{"parts":[{"inline_data":{"mime_type":"image/png","data":"aW1nMQ=="}}]},"outputDimensionality":8})
        );

        // The route holds: the next image goes straight to embedContent.
        embed(&embedder, &[Input::image("", "image/png", b"img3")]).unwrap();
        assert_eq!(calls(&server).last(), Some(&single()));
        assert_eq!(calls(&server).len(), 5);
    }

    #[test]
    fn rejected_text_batch_fails_without_changing_the_image_route() {
        let server = mock::Server::start(|_, _| mock::Reply {
            status: 400,
            body: "{}".into(),
            location: None,
        });
        let embedder = multimodal(&server);

        let err = embed(&embedder, &[Input::text("", "t0")]).unwrap_err();

        assert!(format!("{err:#}").contains("HTTP 400"), "{err:#}");
        assert_eq!(embedder.image_route(), ImageRoute::Batch);
        assert_eq!(calls(&server), [batch(1)]);
    }

    #[test]
    fn responses_need_one_vector_of_the_dim_per_input() {
        let short =
            mock::Server::start(|_, _| mock::Reply::ok(json!({"embeddings":[{"values":unit(0)}]})));
        let err = embed(
            &multimodal(&short),
            &[Input::text("", "t0"), Input::text("", "t1")],
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("returned 1 vectors for 2 inputs"),
            "{err:#}"
        );

        let narrow =
            mock::Server::start(|_, _| mock::Reply::ok(json!({"embedding":{"values":[1.0, 0.0]}})));
        let err = multimodal(&narrow).embed_query("q0").unwrap_err();
        assert!(
            format!("{err:#}").contains("vector of 2 dimensions, not 8"),
            "{err:#}"
        );
    }

    #[test]
    fn inputs_are_checked_before_any_call() {
        let server = mock::Server::start(|_, req| reply(req));
        let embedder = multimodal(&server);
        let gif = Input::image("", "image/gif", b"img0");
        let err = embed(&embedder, &[gif]).unwrap_err();
        assert!(format!("{err:#}").contains("PNG or JPEG"), "{err:#}");

        let seven = Input {
            title: "",
            parts: vec![
                Part::Image {
                    mime: "image/png",
                    bytes: b"img0"
                };
                7
            ],
        };
        let err = embed(&embedder, &[seven]).unwrap_err();
        assert!(format!("{err:#}").contains("at most 6"), "{err:#}");

        let legacy = Embedder::new(
            String::new(),
            "gemini-embedding-001",
            Some(server.base()),
            None,
            1,
        )
        .unwrap();
        let err = embed(&legacy, &[Input::image("", "image/png", b"img0")]).unwrap_err();
        assert!(format!("{err:#}").contains("embeds text only"), "{err:#}");
        assert!(server.requests().is_empty());
    }

    #[test]
    fn dim_defaults_to_3072_and_follows_the_config() {
        let base = Some("http://127.0.0.1:1");
        let default = Embedder::new(String::new(), MULTIMODAL, base, None, 1).unwrap();
        assert_eq!(default.dim(), 3072);
        assert_eq!(
            serde_json::to_value(default.query_request("q")).unwrap()["outputDimensionality"],
            3072
        );
        let small = Embedder::new(String::new(), MULTIMODAL, base, Some(768), 1).unwrap();
        assert_eq!(small.dim(), 768);
    }

    #[test]
    fn cache_keys_follow_the_text_each_model_sends() {
        let base = Some("http://127.0.0.1:1");
        let two = Embedder::new(String::new(), MULTIMODAL, base, Some(768), 1).unwrap();
        let one = Embedder::new(String::new(), "gemini-embedding-001", base, None, 1).unwrap();
        let keys = crate::embed::cache::Keys::new(&two);
        assert_ne!(keys.text("A", "x"), keys.text("B", "x"));
        let keys = crate::embed::cache::Keys::new(&one);
        assert_eq!(keys.text("A", "x"), keys.text("B", "x"));
    }

    // Requires a key at `.config/ragrep/gemini.key` in the user's home directory.
    #[test]
    #[ignore = "calls the public Gemini API"]
    fn live_image_embeds_near_its_description() {
        let home = std::env::var("HOME").expect("HOME is set");
        let path = Path::new(&home).join(".config/ragrep/gemini.key");
        let key = match std::fs::read_to_string(&path) {
            Ok(key) => key.trim().to_string(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("skipped: {} does not exist", path.display());
                return;
            }
            Err(err) => panic!("reading {}: {err}", path.display()),
        };
        // A 32 x 32 PNG, solid red.
        let png = STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAJ0lEQVR42u3NsQkAAAjAsP7/tF7hIASyp6lTCQQCgUAgEAgEgi/BAjLD/C5w/SM9AAAAAElFTkSuQmCC")
            .unwrap();
        let embedder = Embedder::new(key, MULTIMODAL, None, Some(768), 1).unwrap();

        let query = embedder.embed_query("a solid red square").unwrap();
        let documents = embed(
            &embedder,
            &[
                Input::text("Tax checklist", "documents to file a quarterly tax return"),
                Input::image("", "image/png", &png),
            ],
        )
        .unwrap();

        assert_eq!(query.len(), 768);
        assert!(documents.iter().all(|v| v.len() == 768));
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let (text, image) = (&documents[0], &documents[1]);
        let (matching, unrelated) = (dot(image, &query), dot(image, text));
        eprintln!("image·matching query {matching:.3}, image·unrelated text {unrelated:.3}");
        assert!(matching > unrelated, "{matching} <= {unrelated}");
    }

    /// One test fn so the GEMINI_API_KEY manipulation stays sequential.
    #[test]
    fn base_url_overrides_endpoint_auth_and_dim() {
        let server = mock::Server::start(|_, req| {
            if req.path.contains(":batchEmbedContents") {
                let n = req.body["requests"].as_array().map_or(1, Vec::len);
                let embeddings: Vec<_> = (0..n)
                    .map(|_| serde_json::json!({"values": [3.0, 4.0, 0.0, 0.0]}))
                    .collect();
                mock::Reply::ok(serde_json::json!({"embeddings": embeddings}))
            } else {
                mock::Reply::ok(serde_json::json!({"embedding": {"values": [3.0, 4.0, 0.0, 0.0]}}))
            }
        });

        // Keyless: no key header is sent.
        let embedder = Embedder::new(
            String::new(),
            "local-gemini",
            Some(server.base()),
            Some(4),
            1,
        )
        .unwrap();
        let v = embedder.embed_query("hello").unwrap();
        assert_eq!(v.len(), 4);
        assert!((v[0] - 0.6).abs() < 1e-6, "normalized: {v:?}");

        let first = &server.requests()[0];
        assert_eq!(first.path, "/models/local-gemini:embedContent");
        assert!(!first.headers.contains_key(KEY_HEADER));
        assert_eq!(
            first.body,
            json!({"model":"models/local-gemini","content":{"parts":[{"text":"hello"}]},"taskType":"RETRIEVAL_QUERY"})
        );

        // With a key it rides the header, never the URL, and documents take
        // the batch endpoint through the same base.
        let embedder = Embedder::new(
            "g-key".into(),
            "local-gemini",
            Some(server.base()),
            Some(4),
            1,
        )
        .unwrap();
        let texts = ["a", "b"];
        let vectors = embedder.embed_documents(&texts, 100, None).unwrap();
        assert_eq!(vectors.len(), 2);
        let last = server.requests().pop().unwrap();
        assert_eq!(last.path, "/models/local-gemini:batchEmbedContents");
        assert_eq!(
            last.headers.get(KEY_HEADER).map(String::as_str),
            Some("g-key")
        );
        assert_eq!(
            last.body,
            json!({"requests":[
                {"model":"models/local-gemini","content":{"parts":[{"text":"a"}]},"taskType":"RETRIEVAL_DOCUMENT"},
                {"model":"models/local-gemini","content":{"parts":[{"text":"b"}]},"taskType":"RETRIEVAL_DOCUMENT"}
            ]})
        );

        let Err(err) = Embedder::new(String::new(), "gemini-embedding-001", None, None, 1) else {
            panic!("public endpoint must require a key")
        };
        assert!(format!("{err}").contains("API key"), "actual: {err}");

        // The config-driven factory reads the key from the environment.
        std::env::remove_var(ENV_KEY);
        let cfg = crate::config::EmbeddingConfig {
            provider: "gemini".into(),
            model_name: "gemini-embedding-001".into(),
            ..crate::config::EmbeddingConfig::default()
        };
        let Err(err) = crate::embed::make_configured(&cfg) else {
            panic!("public endpoint must require {ENV_KEY}")
        };
        assert!(format!("{err}").contains(ENV_KEY), "actual: {err}");
    }
}
