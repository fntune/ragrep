//! Embedding providers. Pipeline holds `Box<dyn Embedder>`; switching
//! `cfg.embedding.{provider, model_name}` swaps the concrete impl. All are
//! HTTP-backed except `hash`, `synthetic_dense`, and the feature-gated local
//! FastEmbed provider.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{bail, Context, Result};

pub mod breaker;
pub mod cache;
pub mod checkpoint;
pub mod expand;
#[cfg(feature = "local-embeddings")]
pub mod fastembed;
pub mod gemini;
pub mod hash;
#[cfg(test)]
pub(crate) mod mock;
pub mod openai;
pub mod query_cache;
pub mod synthetic;
pub mod voyage;

/// One part of a document input. All parts of one input embed into one vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Part<'a> {
    Text(&'a str),
    Image { mime: &'a str, bytes: &'a [u8] },
}

/// One document input: the title its text parts are formatted with, and the
/// parts that embed into its one vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Input<'a> {
    pub title: &'a str,
    pub parts: Vec<Part<'a>>,
}

impl<'a> Input<'a> {
    pub fn text(title: &'a str, text: &'a str) -> Self {
        Self {
            title,
            parts: vec![Part::Text(text)],
        }
    }

    pub fn image(title: &'a str, mime: &'a str, bytes: &'a [u8]) -> Self {
        Self {
            title,
            parts: vec![Part::Image { mime, bytes }],
        }
    }

    /// The one text part of an input for a text-only embedder.
    pub fn as_text(&self) -> Result<&'a str> {
        match self.parts.as_slice() {
            [Part::Text(text)] => Ok(text),
            parts if parts.iter().any(|part| matches!(part, Part::Image { .. })) => {
                bail!("an image part needs a multimodal embedder")
            }
            parts => bail!(
                "a text-only embedder takes one text part, not {}",
                parts.len()
            ),
        }
    }
}

pub trait Embedder: Send + Sync {
    fn provider(&self) -> &str;
    fn model(&self) -> &str;
    fn dim(&self) -> usize;

    /// Whether document embeddings should be persisted in the ingest cache.
    /// Provider-backed embedders default to true; deterministic load-test
    /// embedders can opt out when recomputation is cheaper than a large cache.
    fn cache_documents(&self) -> bool {
        true
    }

    /// Names how this embedder shapes a document request beyond its text,
    /// such as a task field. Part of the embed cache key.
    fn task_format(&self) -> &str {
        "raw"
    }

    /// The native dimension of the vectors this embedder repeats to fill
    /// [`Self::dim`], or `None` when its vectors are native. Part of the
    /// generation identity, the embed cache key and the checkpoint name.
    fn tiled_from(&self) -> Option<usize> {
        None
    }

    /// The text this embedder sends for one text part of a document titled
    /// `title`. Part of the embed cache key.
    fn document_text<'t>(&self, title: &str, text: &'t str) -> Cow<'t, str> {
        let _ = title;
        Cow::Borrowed(text)
    }

    /// Embed a single query string. Result is L2-normalized.
    fn embed_query(&self, text: &str) -> Result<Vec<f32>>;

    /// Embed many query strings. Providers with query batch APIs should
    /// override this; simple deterministic embedders can use the default.
    fn embed_queries(&self, texts: &[&str], batch_size: usize) -> Result<Vec<Vec<f32>>> {
        let _ = batch_size;
        texts.iter().map(|text| self.embed_query(text)).collect()
    }

    /// Report successfully completed document vectors. Providers with a batch
    /// driver override this to report each batch, including resumed work.
    fn embed_documents_with_progress(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        progress(0, texts.len());
        let vectors = self.embed_documents(texts, batch_size, checkpoint)?;
        progress(vectors.len(), texts.len());
        Ok(vectors)
    }

    /// Embed many document texts in batches. May checkpoint to `checkpoint`
    /// path every 500 batches and resume from it on restart.
    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>>;

    /// Embed document inputs, one vector per input, with the progress and
    /// checkpoint of [`Self::embed_documents_with_progress`]. The default is
    /// for text-only embedders: it embeds the one text part of each input
    /// through the text path, without the title, and rejects image parts.
    fn embed_inputs(
        &self,
        inputs: &[Input<'_>],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        embed_text_inputs(self, inputs, batch_size, checkpoint, progress)
    }
}

/// The default [`Embedder::embed_inputs`], for embedders that override it
/// only for some models.
pub(crate) fn embed_text_inputs<E: Embedder + ?Sized>(
    embedder: &E,
    inputs: &[Input<'_>],
    batch_size: usize,
    checkpoint: Option<&Path>,
    progress: &dyn Fn(usize, usize),
) -> Result<Vec<Vec<f32>>> {
    let texts = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| input.as_text().with_context(|| format!("input {i}")))
        .collect::<Result<Vec<_>>>()
        .with_context(|| {
            format!(
                "embedder {}/{} embeds text only",
                embedder.provider(),
                embedder.model()
            )
        })?;
    embedder.embed_documents_with_progress(&texts, batch_size, checkpoint, progress)
}

/// Factory: route by `cfg.provider`. Returns a boxed trait object so callers
/// can hold it without naming the concrete type.
pub fn make_configured(cfg: &crate::config::EmbeddingConfig) -> Result<Box<dyn Embedder>> {
    let plan = expand::Plan::from_config(cfg.runtime_dim, cfg.dim_expansion.as_deref())?;
    let inner = make_native(cfg)?;
    expand::wrap(inner, plan)
}

fn make_native(cfg: &crate::config::EmbeddingConfig) -> Result<Box<dyn Embedder>> {
    let model = cfg.model_name.as_str();
    let base_url = cfg.base_url.as_deref();
    let dim = cfg.dim;
    let concurrency = cfg.concurrency;
    match cfg.provider.as_str() {
        "voyage" => Ok(Box::new(voyage::Embedder::new(
            model,
            base_url,
            dim,
            concurrency,
        )?)),
        "openai" => Ok(Box::new(openai::Embedder::new(
            model,
            base_url,
            dim,
            concurrency,
        )?)),
        "gemini" => Ok(Box::new(gemini::Embedder::new(
            resolve_api_key(gemini::ENV_KEY, base_url)?,
            model,
            base_url,
            dim,
            concurrency,
        )?)),
        local => {
            if base_url.is_some() {
                bail!(
                    "embedding.base_url is not supported for the local provider '{local}' (HTTP providers only: voyage/openai/gemini)"
                );
            }
            if dim.is_some() {
                bail!(
                    "embedding.dim is not supported for the local provider '{local}' (its dim is fixed by the model)"
                );
            }
            if concurrency != 1 {
                bail!(
                    "embedding.concurrency is not supported for the local provider '{local}' (HTTP providers only: voyage/openai/gemini)"
                );
            }
            make_local(local, model)
        }
    }
}

fn make_local(provider: &str, model: &str) -> Result<Box<dyn Embedder>> {
    match provider {
        #[cfg(feature = "local-embeddings")]
        "fastembed" => Ok(Box::new(fastembed::Embedder::new(model)?)),
        #[cfg(not(feature = "local-embeddings"))]
        "fastembed" => {
            bail!("embedding provider 'fastembed' requires the 'local-embeddings' cargo feature")
        }
        "hash" => {
            tracing::warn!(
                target: "ragrep::embed",
                "using the 'hash' embedder: deterministic, non-semantic embeddings for offline dev/test only — not for production retrieval"
            );
            Ok(Box::new(hash::Embedder::new(model)))
        }
        "synthetic_dense" => {
            tracing::warn!(
                target: "ragrep::embed",
                "using the 'synthetic_dense' embedder: deterministic dense vectors for local load tests only — not for production retrieval"
            );
            Ok(Box::new(synthetic::Embedder::new(model)?))
        }
        other => bail!("embedding provider '{other}' not yet supported in the Rust port"),
    }
}

/// Sleep the throttle's current delay — the inter-dispatch pacing hook the
/// HTTP providers hand to the checkpointed driver.
pub(crate) fn pace(throttle: &std::sync::Mutex<crate::http::throttle::Throttle>) {
    let delay = lock_throttle(throttle).delay;
    if delay > 0.0 {
        std::thread::sleep(std::time::Duration::from_secs_f32(delay));
    }
}

/// A panicked embed worker must not wedge the remaining workers on a poisoned
/// throttle lock; the throttle's state stays valid under any interleaving.
pub(crate) fn lock_throttle(
    throttle: &std::sync::Mutex<crate::http::throttle::Throttle>,
) -> std::sync::MutexGuard<'_, crate::http::throttle::Throttle> {
    throttle
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn http_clients(
    ingest_timeout: std::time::Duration,
    concurrency: usize,
) -> Result<(reqwest::blocking::Client, reqwest::blocking::Client)> {
    http_clients_with(ingest_timeout, concurrency, crate::http::client)
}

fn http_clients_with(
    ingest_timeout: std::time::Duration,
    concurrency: usize,
    builder: impl Fn() -> reqwest::blocking::ClientBuilder,
) -> Result<(reqwest::blocking::Client, reqwest::blocking::Client)> {
    // HTTP/2 can put all ingest requests behind one flow-control window.
    // Concurrent responses share bandwidth, so their timeout grows with the window.
    let ingest = builder()
        .http1_only()
        .timeout(ingest_timeout * concurrency.max(1) as u32)
        .build()
        .context("building HTTP client")?;
    let query = builder()
        .timeout(query_timeout())
        .build()
        .context("building query HTTP client")?;
    Ok((ingest, query))
}

/// API-key policy shared by the HTTP providers: on the provider's public
/// endpoint the key is mandatory (fail at construction, not first request);
/// behind an explicit `base_url` it is optional — self-hosted servers are
/// usually keyless, and an empty key means "send no credential".
fn resolve_api_key(env_key: &str, base_url: Option<&str>) -> Result<String> {
    match std::env::var(env_key) {
        Ok(key) => Ok(key),
        Err(_) if base_url.is_some() => Ok(String::new()),
        Err(_) => bail!("{env_key} is not set (add to .env or export it)"),
    }
}

/// Effective API base: the override (trailing slashes trimmed, so providers
/// can join paths with a plain `/`) or the provider's public endpoint.
fn resolve_base(base_url: Option<&str>, default: &str) -> String {
    match base_url {
        Some(url) => url.trim_end_matches('/').to_string(),
        None => default.to_string(),
    }
}

/// HTTP timeout for a single *query* embed call on the served-search path. Kept
/// short and separate from the ingest document-embed timeout (30–60s): a hung
/// provider must free the blocking thread fast and degrade to BM25, and a quick,
/// predictable failure is what trips the [`breaker`] circuit. Override with
/// `RAGREP_EMBED_QUERY_TIMEOUT_MS` (default 5000).
pub fn query_timeout() -> std::time::Duration {
    const DEFAULT_MS: u64 = 5000;
    let ms = std::env::var("RAGREP_EMBED_QUERY_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(DEFAULT_MS);
    std::time::Duration::from_millis(ms)
}

/// Whether an embed error was a client timeout (vs. a 4xx/5xx/parse error), so
/// the serve path can count timeouts distinctly. The provider HTTP error is
/// carried as a source in the `anyhow` chain (`.context("sending …")`).
pub fn is_timeout_error(e: &anyhow::Error) -> bool {
    e.chain().any(|cause| {
        cause
            .downcast_ref::<reqwest::Error>()
            .is_some_and(reqwest::Error::is_timeout)
    })
}

#[cfg(test)]
mod tests {
    use crate::config::EmbeddingConfig;

    fn cfg(provider: &str, base_url: Option<&str>, dim: Option<usize>) -> EmbeddingConfig {
        EmbeddingConfig {
            provider: provider.into(),
            model_name: "m-4".into(),
            base_url: base_url.map(Into::into),
            dim,
            ..EmbeddingConfig::default()
        }
    }

    #[test]
    fn local_providers_reject_http_overrides() {
        let Err(err) = super::make_configured(&cfg("hash", Some("http://localhost:1"), None))
        else {
            panic!("base_url must be rejected for local providers")
        };
        assert!(format!("{err}").contains("base_url"), "actual: {err}");

        let Err(err) = super::make_configured(&cfg("hash", None, Some(8))) else {
            panic!("dim must be rejected for local providers")
        };
        assert!(format!("{err}").contains("embedding.dim"), "actual: {err}");

        let mut concurrent = cfg("hash", None, None);
        concurrent.concurrency = 4;
        let Err(err) = super::make_configured(&concurrent) else {
            panic!("concurrency must be rejected for local providers")
        };
        assert!(
            format!("{err}").contains("embedding.concurrency"),
            "actual: {err}"
        );
    }

    #[test]
    fn default_inputs_embed_text_and_reject_images() {
        use super::{Embedder as _, Input, Part};

        let embedder = super::hash::Embedder::new("m");
        let texts = embedder
            .embed_inputs(
                &[Input::text("ignored title", "profile flow")],
                8,
                None,
                &|_, _| {},
            )
            .unwrap();
        assert_eq!(
            texts,
            embedder
                .embed_documents(&["profile flow"], 8, None)
                .unwrap()
        );

        let image = Input::image("", "image/png", b"png");
        let err = embedder
            .embed_inputs(&[Input::text("", "a"), image], 8, None, &|_, _| {})
            .unwrap_err();
        assert_eq!(
            format!("{err:#}"),
            "embedder hash/m embeds text only: input 1: an image part needs a multimodal embedder"
        );

        let two = Input {
            title: "",
            parts: vec![Part::Text("a"), Part::Text("b")],
        };
        let err = embedder
            .embed_inputs(&[two], 8, None, &|_, _| {})
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("one text part, not 2"),
            "{err:#}"
        );
    }

    #[test]
    fn resolve_base_trims_trailing_slashes_and_defaults() {
        assert_eq!(
            super::resolve_base(Some("http://localhost:8080/v1/"), "https://api.example.com"),
            "http://localhost:8080/v1"
        );
        assert_eq!(
            super::resolve_base(None, "https://api.example.com"),
            "https://api.example.com"
        );
    }

    #[test]
    fn api_key_optional_only_behind_base_url() {
        const VAR: &str = "RAGREP_TEST_EMBED_KEY";
        std::env::remove_var(VAR);
        assert!(super::resolve_api_key(VAR, None).is_err());
        assert_eq!(super::resolve_api_key(VAR, Some("http://x")).unwrap(), "");
        std::env::set_var(VAR, "k");
        assert_eq!(super::resolve_api_key(VAR, None).unwrap(), "k");
        std::env::remove_var(VAR);
    }
}
