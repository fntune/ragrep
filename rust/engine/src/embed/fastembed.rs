//! Local FastEmbed provider with bounded inference and resumable document jobs.

use std::path::Path;
use std::sync::Mutex;

use ::fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use anyhow::{bail, Context, Result};

pub const DEFAULT_MODEL: &str = "all-MiniLM-L6-v2-q";
const DIM: usize = 384;
const MAX_BATCH_SIZE: usize = 32;

pub struct Embedder {
    model: String,
    inference_batch_size: usize,
    inner: Mutex<TextEmbedding>,
}

impl Embedder {
    pub fn new(model: &str) -> Result<Self> {
        let model_kind = parse_model(model)?;
        let inner = TextEmbedding::try_new(InitOptions::new(model_kind))
            .with_context(|| format!("initializing fastembed model '{model}'"))?;
        Ok(Self {
            model: model.to_string(),
            inference_batch_size: inference_batch_size(model),
            inner: Mutex::new(inner),
        })
    }

    fn embed_prefixed(
        &self,
        prefix: &str,
        texts: &[&str],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut output = Vec::with_capacity(texts.len());
        for batch in texts.chunks(batch_size.clamp(1, self.inference_batch_size)) {
            let inputs = batch
                .iter()
                .map(|text| format!("{prefix}: {text}"))
                .collect::<Vec<_>>();
            let mut embeddings = {
                let mut inner = self
                    .inner
                    .lock()
                    .map_err(|_| anyhow::anyhow!("fastembed model lock poisoned"))?;
                inner
                    .embed(&inputs, Some(batch.len()))
                    .context("embedding text with fastembed")?
            };
            normalize_embeddings(&mut embeddings)?;
            output.extend(embeddings);
        }
        Ok(output)
    }
}

impl super::Embedder for Embedder {
    fn provider(&self) -> &str {
        "fastembed"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn dim(&self) -> usize {
        DIM
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let mut embeddings = self.embed_prefixed("query", &[text], 1)?;
        Ok(embeddings.pop().unwrap_or_else(|| vec![0.0; DIM]))
    }

    fn embed_queries(&self, texts: &[&str], batch_size: usize) -> Result<Vec<Vec<f32>>> {
        self.embed_prefixed("query", texts, batch_size.max(1))
    }

    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_documents_with_progress(texts, batch_size, checkpoint, &|_, _| {})
    }

    fn embed_documents_with_progress(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        super::checkpoint::embed_documents_with_progress(
            texts,
            batch_size.clamp(1, MAX_BATCH_SIZE),
            checkpoint,
            DIM,
            1,
            || {},
            |batch| self.embed_prefixed("passage", batch, batch_size),
            progress,
        )
    }
}

fn normalize_embeddings(embeddings: &mut [Vec<f32>]) -> Result<()> {
    for embedding in embeddings {
        if embedding.len() != DIM {
            bail!(
                "fastembed model returned dim {}; expected {DIM}",
                embedding.len()
            );
        }
        let norm = embedding
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        if norm > 0.0 {
            for value in embedding {
                *value /= norm;
            }
        }
    }
    Ok(())
}

pub fn parse_model(model: &str) -> Result<EmbeddingModel> {
    match model {
        DEFAULT_MODEL => Ok(EmbeddingModel::AllMiniLML6V2Q),
        "all-MiniLM-L6-v2" => Ok(EmbeddingModel::AllMiniLML6V2),
        other => bail!(
            "unsupported fastembed model '{other}'; expected '{}' or 'all-MiniLM-L6-v2'",
            DEFAULT_MODEL
        ),
    }
}

fn inference_batch_size(model: &str) -> usize {
    // FastEmbed's dynamically quantized model treats batch_size=None as the
    // ENTIRE input corpus. Besides unbounded memory, its quantization ranges
    // depend on neighboring texts. One text per call matches query inference
    // and makes an individual document independent of the surrounding batch.
    // The checkpoint driver still groups progress and persistence in blocks.
    if model == DEFAULT_MODEL {
        1
    } else {
        MAX_BATCH_SIZE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_model_names() {
        assert_eq!(
            parse_model(DEFAULT_MODEL).unwrap(),
            EmbeddingModel::AllMiniLML6V2Q
        );
        assert_eq!(
            parse_model("all-MiniLM-L6-v2").unwrap(),
            EmbeddingModel::AllMiniLML6V2
        );
    }

    #[test]
    fn rejects_unknown_model_names() {
        let err = parse_model("other").unwrap_err();
        assert!(err.to_string().contains("unsupported fastembed model"));
    }

    #[test]
    fn inference_batches_are_bounded_and_dynamic_quantization_is_per_text() {
        assert_eq!(inference_batch_size(DEFAULT_MODEL), 1);
        assert_eq!(inference_batch_size("all-MiniLM-L6-v2"), 32);
    }

    #[test]
    fn normalizes_model_output() {
        let mut non_unit = vec![0.0; DIM];
        non_unit[0] = 3.0;
        non_unit[1] = 4.0;
        let mut embeddings = vec![non_unit, vec![0.0; DIM]];
        normalize_embeddings(&mut embeddings).unwrap();

        let norm = embeddings[0]
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert_eq!(embeddings[1], vec![0.0; DIM]);
    }

    #[test]
    fn rejects_unexpected_model_dim() {
        let mut embeddings = vec![vec![1.0; DIM - 1]];
        let err = normalize_embeddings(&mut embeddings).unwrap_err();
        assert!(err.to_string().contains("expected 384"));
    }

    #[test]
    #[ignore = "requires a cached local MiniLM model"]
    fn local_job_reports_bounded_progress_and_keeps_queries_available() {
        use crate::embed::Embedder as _;
        let embedder = Embedder::new(DEFAULT_MODEL).unwrap();
        let texts = (0..129)
            .map(|index| {
                format!(
                    "Document {index}: {}",
                    "Rust systems provide memory safety and concurrent retrieval. ".repeat(40)
                )
            })
            .collect::<Vec<_>>();
        let refs = texts.iter().map(String::as_str).collect::<Vec<_>>();
        let progress = std::cell::RefCell::new(vec![]);
        let vectors = embedder
            .embed_documents_with_progress(&refs, usize::MAX, None, &|done, total| {
                progress.borrow_mut().push((done, total));
                if done > 0 && done < total {
                    let query = embedder.embed_query("Rust memory safety").unwrap();
                    assert_eq!(query.len(), DIM);
                }
            })
            .unwrap();
        assert_eq!(vectors.len(), texts.len());
        assert_eq!(
            progress.into_inner(),
            vec![
                (0, 129),
                (32, 129),
                (64, 129),
                (96, 129),
                (128, 129),
                (129, 129)
            ]
        );
        let alone = embedder.embed_documents(&refs[..1], 1, None).unwrap();
        assert_eq!(vectors[0], alone[0]);
    }
}
