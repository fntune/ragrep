//! A single cached CPU cross-encoder for final, cross-profile reranking.

use anyhow::{bail, Result};

pub const MODEL: &str = "bge-reranker-base";

#[cfg(feature = "local-embeddings")]
pub fn rerank(model: &str, query: &str, docs: &[&str], top_k: usize) -> Result<Vec<super::Item>> {
    use fastembed::{RerankInitOptions, RerankerModel, TextRerank};
    use std::sync::{Mutex, OnceLock};

    if !matches!(model, MODEL | "BAAI/bge-reranker-base") {
        bail!("unsupported local reranker model");
    }
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    static WORKER: OnceLock<Mutex<Option<TextRerank>>> = OnceLock::new();
    let mut worker = WORKER
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| anyhow::anyhow!("local reranker worker unavailable"))?;
    if worker.is_none() {
        let mut options = RerankInitOptions::new(RerankerModel::BGERerankerBase);
        options.show_download_progress = false;
        options.intra_threads = Some(2);
        options.max_length = 512;
        if let Some(cache) = std::env::var_os("RAGREP_MODEL_CACHE") {
            options.cache_dir = cache.into();
        }
        *worker = Some(TextRerank::try_new(options)?);
    }
    let results =
        worker
            .as_mut()
            .expect("initialized reranker")
            .rerank(query, docs, false, Some(8))?;
    Ok(results
        .into_iter()
        .take(top_k)
        .map(|item| super::Item {
            index: item.index,
            score: item.score,
        })
        .collect())
}

#[cfg(not(feature = "local-embeddings"))]
pub fn rerank(
    _model: &str,
    _query: &str,
    _docs: &[&str],
    _top_k: usize,
) -> Result<Vec<super::Item>> {
    bail!("local reranking requires the local-embeddings build feature")
}
