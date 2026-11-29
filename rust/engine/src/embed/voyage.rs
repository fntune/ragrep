//! Voyage AI embeddings — direct HTTP, no SDK.

use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::http::throttle::Throttle;

const BASE: &str = "https://api.voyageai.com/v1";
const ENV_KEY: &str = "VOYAGE_API_KEY";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const PROVIDER: &str = "voyage";
/// Cap per-API-call batch to stay under free-tier 10K TPM.
const MAX_API_BATCH: usize = 16;
/// Per-batch retry budget on transient errors (rate-limit etc.).
const MAX_ATTEMPTS: u32 = 5;

/// Voyage embed dimensions per model. All current Voyage embed models output 1024 dims.
fn dim_for(model: &str) -> usize {
    match model {
        "voyage-4"
        | "voyage-4-large"
        | "voyage-4-lite"
        | "voyage-code-3"
        | "voyage-3"
        | "voyage-3-large"
        | "voyage-3-lite"
        | "voyage-multilingual-2"
        | "voyage-large-2-instruct"
        | "voyage-finance-2"
        | "voyage-law-2" => 1024,
        _ => 1024,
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
    /// `base_url` overrides the public endpoint (proxies/gateways) and makes
    /// the API key optional. `dim` declares the output dim for models missing
    /// from [`dim_for`]. `concurrency` is the document-embed in-flight window
    /// (1 = sequential).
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
        input_type: &'static str,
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
                    input_type,
                    &throttle,
                )
            },
            progress,
        )
    }

    /// Inter-dispatch pacing and retry-backoff state. The default starts at
    /// 30s for the keyed free tier (3 RPM); `concurrency > 1` is an explicit
    /// paid-tier declaration, so pacing starts at the floor instead — 429s
    /// still raise it adaptively.
    fn ingest_throttle(&self) -> Throttle {
        if self.concurrency > 1 {
            Throttle::new(0.2, 0.2, 90.0)
        } else {
            Throttle::default()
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
            "query",
        )?;
        let v = out.swap_remove(0);
        if v.len() != self.dim {
            bail!(
                "Voyage embed_query: vector dim {} != expected {}",
                v.len(),
                self.dim
            );
        }
        Ok(v)
    }

    fn embed_queries(&self, texts: &[&str], batch_size: usize) -> Result<Vec<Vec<f32>>> {
        self.embed_many(texts, batch_size, None, "query", &|_, _| {})
    }

    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_many(texts, batch_size, checkpoint, "document", &|_, _| {})
    }

    fn embed_documents_with_progress(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_many(texts, batch_size, checkpoint, "document", progress)
    }
}

/// One document batch with Voyage's rate-limit retry/backoff. Voyage returns
/// L2-normalized vectors, so no post-normalization is needed.
fn embed_batch_with_retry(
    client: &reqwest::blocking::Client,
    base: &str,
    api_key: &str,
    model: &str,
    batch: &[&str],
    input_type: &'static str,
    throttle: &Mutex<Throttle>,
) -> Result<Vec<Vec<f32>>> {
    let mut attempt = 0u32;
    loop {
        attempt += 1;
        match embed_call(client, base, api_key, model, batch, input_type) {
            Ok(vs) => {
                super::lock_throttle(throttle).on_success();
                return Ok(vs);
            }
            Err(e) => {
                if let Some(retry_after) = parse_429_retry_after(&e) {
                    if attempt >= MAX_ATTEMPTS {
                        return Err(e).context("Voyage embed: rate-limit exhausted");
                    }
                    let delay = {
                        let mut throttle = super::lock_throttle(throttle);
                        throttle.on_rate_limit(retry_after);
                        throttle.delay
                    };
                    tracing::warn!(
                        target: "ragrep::embed",
                        "rate-limited; sleeping {delay:.1}s (attempt {attempt}/{MAX_ATTEMPTS}, retry-after={retry_after:?})"
                    );
                    thread::sleep(Duration::from_secs_f32(delay));
                    continue;
                }
                return Err(e);
            }
        }
    }
}

/// Pull `Retry-After` (in seconds) out of an embed error, if it was a 429.
/// Returns Some(secs) on rate-limit (with possibly None retry_after meaning
/// "use default backoff"), and None on any non-429 error.
fn parse_429_retry_after(e: &anyhow::Error) -> Option<Option<f32>> {
    let msg = format!("{e}");
    if !msg.contains("HTTP 429") {
        return None;
    }
    // Look for "retry-after: <num>" in the body.
    let lower = msg.to_lowercase();
    if let Some(idx) = lower.find("retry-after") {
        let tail = &lower[idx..];
        let secs: String = tail
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if let Ok(v) = secs.parse::<f32>() {
            return Some(Some(v));
        }
    }
    Some(None)
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
    input_type: &'a str,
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

/// Single POST to /v1/embeddings. Returns embeddings sorted by their input index.
fn embed_call(
    client: &reqwest::blocking::Client,
    base: &str,
    api_key: &str,
    model: &str,
    inputs: &[&str],
    input_type: &str,
) -> Result<Vec<Vec<f32>>> {
    let mut req = client.post(format!("{base}/embeddings"));
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req
        .json(&EmbedRequest {
            model,
            input: inputs,
            input_type,
        })
        .send()
        .context("sending embed request")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        bail!("Voyage embed failed: HTTP {status} — {body}");
    }

    let mut payload: EmbedResponse = resp.json().context("parsing embed response")?;
    if payload.data.is_empty() {
        bail!("Voyage embed: empty data array");
    }
    payload.data.sort_by_key(|x| x.index);
    Ok(payload.data.into_iter().map(|x| x.embedding).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::mock;
    use crate::embed::Embedder as _;

    /// One test fn so the VOYAGE_API_KEY manipulation stays sequential. A
    /// single-batch document call keeps the test off the 30s free-tier
    /// throttle (only the second batch onward waits).
    #[test]
    fn base_url_overrides_endpoint_auth_and_dim() {
        let server = mock::Server::start(|_, req| {
            let n = req.body["input"].as_array().map_or(1, Vec::len);
            let data: Vec<_> = (0..n)
                .map(|i| serde_json::json!({"embedding": [3.0, 4.0, 0.0, 0.0], "index": i}))
                .collect();
            mock::Reply::ok(serde_json::json!({"data": data}))
        });

        std::env::remove_var(ENV_KEY);
        let embedder = Embedder::new("local-voyage", Some(server.base()), Some(4), 1).unwrap();
        let v = embedder.embed_query("hello").unwrap();
        // Voyage vectors pass through un-renormalized.
        assert_eq!(v, vec![3.0, 4.0, 0.0, 0.0]);

        let first = &server.requests()[0];
        assert_eq!(first.path, "/embeddings");
        assert!(!first.headers.contains_key("authorization"));
        assert_eq!(first.body["input_type"], "query");

        std::env::set_var(ENV_KEY, "v-key");
        let embedder = Embedder::new("local-voyage", Some(server.base()), Some(4), 1).unwrap();
        let texts = ["a", "b"];
        let vectors = embedder.embed_documents(&texts, 16, None).unwrap();
        assert_eq!(vectors.len(), 2);
        let last = server.requests().pop().unwrap();
        assert_eq!(
            last.headers.get("authorization").map(String::as_str),
            Some("Bearer v-key")
        );
        assert_eq!(last.body["input_type"], "document");
        std::env::remove_var(ENV_KEY);

        let Err(err) = Embedder::new("voyage-4", None, None, 1) else {
            panic!("public endpoint must require {ENV_KEY}")
        };
        assert!(format!("{err}").contains(ENV_KEY), "actual: {err}");
    }

    /// Windowed documents against a faulty endpoint: one mid-stream 429 (with
    /// a retry-after) must retry, raise pacing, and still produce every
    /// vector in input order.
    #[test]
    fn windowed_documents_survive_rate_limit_in_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let rate_limited = Arc::new(AtomicUsize::new(0));
        let server = {
            let rate_limited = Arc::clone(&rate_limited);
            mock::Server::start(move |index, req| {
                if index == 2 && rate_limited.fetch_add(1, Ordering::SeqCst) == 0 {
                    return mock::Reply {
                        status: 429,
                        body: "{\"detail\":\"rate limited\",\"retry-after\": 0.1}".into(),
                        location: None,
                    };
                }
                let inputs = req.body["input"].as_array().unwrap();
                let data: Vec<_> = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, text)| {
                        let value: f32 = text.as_str().unwrap().parse().unwrap();
                        serde_json::json!({"embedding": [value], "index": i})
                    })
                    .collect();
                mock::Reply::ok(serde_json::json!({"data": data}))
            })
        };

        let embedder = Embedder::new("local-voyage", Some(server.base()), Some(1), 3).unwrap();
        let owned: Vec<String> = (0..6).map(|i| i.to_string()).collect();
        let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
        // batch_size 1 → one text per request, six requests through a window
        // of three.
        let out = embedder.embed_documents(&texts, 1, None).unwrap();

        let got: Vec<f32> = out.into_iter().map(|v| v[0]).collect();
        assert_eq!(got, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(rate_limited.load(Ordering::SeqCst), 1, "exactly one 429");
        assert_eq!(server.requests().len(), 7, "six batches plus one retry");
    }
}
