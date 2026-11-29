//! OpenAI embeddings — direct HTTP, no SDK.

use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::http::throttle::Throttle;

const BASE: &str = "https://api.openai.com/v1";
const ENV_KEY: &str = "OPENAI_API_KEY";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const PROVIDER: &str = "openai";
/// OpenAI's `/v1/embeddings` accepts up to 2048 inputs. Smaller batches mean
/// lower request bursts under the same total throughput.
const MAX_API_BATCH: usize = 64;
const MAX_ATTEMPTS: u32 = 5;

/// Native dim per OpenAI model. `text-embedding-3-large` defaults to 3072
/// but supports the `dimensions` request param to truncate (we don't use
/// that; we pass the native dim through to the index).
fn dim_for(model: &str) -> usize {
    match model {
        "text-embedding-3-small" => 1536,
        "text-embedding-3-large" => 3072,
        "text-embedding-ada-002" => 1536,
        _ => 1536,
    }
}

pub struct Embedder {
    api_key: String,
    model: String,
    dim: usize,
    base: String,
    concurrency: usize,
    /// Long-timeout client for ingest document batches.
    client: reqwest::blocking::Client,
    /// Short-timeout client for served queries (fails fast → BM25 + breaker).
    query_client: reqwest::blocking::Client,
}

impl Embedder {
    /// `base_url` overrides the public endpoint (any OpenAI-compatible server:
    /// TEI, vLLM, Ollama, gateways) and makes the API key optional — keyless
    /// self-hosted servers get no Authorization header. `dim` declares the
    /// output dim for models missing from [`dim_for`]. `concurrency` is the
    /// document-embed in-flight window (1 = sequential).
    pub fn new(
        model: &str,
        base_url: Option<&str>,
        dim: Option<usize>,
        concurrency: usize,
    ) -> Result<Self> {
        let api_key = super::resolve_api_key(ENV_KEY, base_url)?;
        let (client, query_client) = super::http_clients(REQUEST_TIMEOUT, concurrency)?;
        Ok(Self {
            api_key,
            model: model.to_string(),
            dim: dim.unwrap_or_else(|| dim_for(model)),
            base: super::resolve_base(base_url, BASE),
            concurrency,
            client,
            query_client,
        })
    }

    fn embed_many(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        let api_batch = batch_size.clamp(1, MAX_API_BATCH);
        let throttle = Mutex::new(self.ingest_throttle());
        super::checkpoint::embed_documents_with_progress(
            texts,
            api_batch,
            checkpoint,
            self.dim,
            self.concurrency,
            || super::pace(&throttle),
            |batch| {
                embed_batch_with_retry(
                    &self.client,
                    &self.base,
                    &self.api_key,
                    &self.model,
                    batch,
                    &throttle,
                )
            },
            progress,
        )
    }

    /// Inter-dispatch pacing and retry-backoff state. `concurrency > 1` is an
    /// explicit paid-tier declaration, so pacing starts at the floor instead
    /// of the conservative default; 429s still raise it adaptively.
    fn ingest_throttle(&self) -> Throttle {
        if self.concurrency > 1 {
            Throttle::new(0.05, 0.05, 30.0)
        } else {
            // OpenAI's normal tier has generous rate limits; start fast.
            Throttle::new(0.5, 0.05, 30.0)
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

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let mut out = embed_call(
            &self.query_client,
            &self.base,
            &self.api_key,
            &self.model,
            &[text],
        )?;
        let v = normalize(out.swap_remove(0));
        if v.len() != self.dim {
            bail!(
                "OpenAI embed_query: vector dim {} != expected {}",
                v.len(),
                self.dim
            );
        }
        Ok(v)
    }

    fn embed_queries(&self, texts: &[&str], batch_size: usize) -> Result<Vec<Vec<f32>>> {
        self.embed_many(texts, batch_size, None, &|_, _| {})
    }

    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_many(texts, batch_size, checkpoint, &|_, _| {})
    }

    fn embed_documents_with_progress(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_many(texts, batch_size, checkpoint, progress)
    }
}

/// One batch with OpenAI's rate-limit retry/backoff, L2-normalizing the result
/// (OpenAI returns un-normalized vectors; the index assumes ‖v‖ = 1).
fn embed_batch_with_retry(
    client: &reqwest::blocking::Client,
    base: &str,
    api_key: &str,
    model: &str,
    batch: &[&str],
    throttle: &Mutex<Throttle>,
) -> Result<Vec<Vec<f32>>> {
    let mut attempt = 0u32;
    loop {
        attempt += 1;
        match embed_call(client, base, api_key, model, batch) {
            Ok(vs) => {
                super::lock_throttle(throttle).on_success();
                return Ok(vs.into_iter().map(normalize).collect());
            }
            Err(e) => {
                let msg = format!("{e}");
                if msg.contains("HTTP 429") || msg.contains("HTTP 503") {
                    if attempt >= MAX_ATTEMPTS {
                        return Err(e).context("OpenAI embed: rate-limit exhausted");
                    }
                    let delay = {
                        let mut throttle = super::lock_throttle(throttle);
                        throttle.on_rate_limit(None);
                        throttle.delay
                    };
                    tracing::warn!(
                        target: "ragrep::embed",
                        "openai rate-limited; sleeping {delay:.1}s (attempt {attempt}/{MAX_ATTEMPTS})"
                    );
                    thread::sleep(Duration::from_secs_f32(delay));
                    continue;
                }
                return Err(e);
            }
        }
    }
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedItem>,
}

#[derive(Deserialize)]
struct EmbedItem {
    embedding: Vec<f32>,
    index: usize,
}

fn embed_call(
    client: &reqwest::blocking::Client,
    base: &str,
    api_key: &str,
    model: &str,
    inputs: &[&str],
) -> Result<Vec<Vec<f32>>> {
    let mut req = client.post(format!("{base}/embeddings"));
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req
        .json(&EmbedRequest {
            model,
            input: inputs,
        })
        .send()
        .context("sending embed request")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        bail!("OpenAI embed failed: HTTP {status} — {body}");
    }
    let mut payload: EmbedResponse = resp.json().context("parsing embed response")?;
    if payload.data.is_empty() {
        bail!("OpenAI embed: empty data array");
    }
    payload.data.sort_by_key(|x| x.index);
    Ok(payload.data.into_iter().map(|x| x.embedding).collect())
}

/// L2-normalize. OpenAI returns un-normalized vectors; the rest of the
/// pipeline assumes ‖v‖ = 1 (cosine via inner product on a flat IP index).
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
    use super::*;
    use crate::embed::mock;
    use crate::embed::Embedder as _;

    /// One test fn so the OPENAI_API_KEY manipulation stays sequential.
    #[test]
    fn base_url_overrides_endpoint_auth_and_dim() {
        let server = mock::Server::start(|_, req| {
            let n = req.body["input"].as_array().map_or(1, Vec::len);
            let data: Vec<_> = (0..n)
                .map(|i| serde_json::json!({"embedding": [3.0, 4.0, 0.0, 0.0], "index": i}))
                .collect();
            mock::Reply::ok(serde_json::json!({"data": data}))
        });

        // Keyless self-hosted: base_url set + no env key → constructs fine and
        // sends no Authorization header; trailing slash is trimmed; the
        // unknown model's dim comes from the override.
        std::env::remove_var(ENV_KEY);
        let base = format!("{}/v1/", server.base());
        let embedder = Embedder::new("local-model", Some(&base), Some(4), 1).unwrap();
        assert_eq!(embedder.dim, 4);
        let v = embedder.embed_query("hello").unwrap();
        assert_eq!(v.len(), 4);
        assert!((v[0] - 0.6).abs() < 1e-6, "normalized: {v:?}");

        let first = &server.requests()[0];
        assert_eq!(first.path, "/v1/embeddings");
        assert!(!first.headers.contains_key("authorization"));
        assert_eq!(first.body["model"], "local-model");

        // Without the override the unknown model falls back to the table
        // default, and the 4-wide reply is rejected at the boundary.
        let embedder = Embedder::new("local-model", Some(server.base()), None, 1).unwrap();
        let err = embedder.embed_query("hello").unwrap_err();
        assert!(format!("{err}").contains("dim"), "actual: {err}");

        // With a key in the env the bearer header is sent.
        std::env::set_var(ENV_KEY, "test-key");
        let embedder = Embedder::new("local-model", Some(server.base()), Some(4), 1).unwrap();
        embedder.embed_query("hi").unwrap();
        let last = server.requests().pop().unwrap();
        assert_eq!(
            last.headers.get("authorization").map(String::as_str),
            Some("Bearer test-key")
        );

        // Documents drive the checkpointed batch loop through the same base.
        let texts = ["a", "b", "c"];
        let vectors = embedder.embed_documents(&texts, 2, None).unwrap();
        assert_eq!(vectors.len(), 3);
        assert!(vectors.iter().all(|v| v.len() == 4));
        std::env::remove_var(ENV_KEY);

        // Public endpoint without a key still fails at construction.
        let Err(err) = Embedder::new("text-embedding-3-small", None, None, 1) else {
            panic!("public endpoint must require {ENV_KEY}")
        };
        assert!(format!("{err}").contains(ENV_KEY), "actual: {err}");
    }
}
