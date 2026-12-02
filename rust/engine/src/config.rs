use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::index::{hnsw, store};

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub data: DataConfig,
    #[serde(default)]
    pub ingest: IngestConfig,
    #[serde(default)]
    pub embedding: EmbeddingConfig,
    #[serde(default)]
    pub reranker: RerankerConfig,
    #[serde(default)]
    pub retrieval: RetrievalConfig,
    /// Read the old configuration table for compatibility with existing installations.
    #[serde(default, skip_serializing)]
    pub generation: GenerationConfig,
    #[serde(default, rename = "index")]
    pub indexes: Vec<IndexConfig>,
}

impl Config {
    pub fn raw_dir(&self) -> PathBuf {
        PathBuf::from(&self.data.raw_dir)
    }
    pub fn index_dir(&self) -> PathBuf {
        PathBuf::from(&self.data.index_dir)
    }

    /// Reject configs that would make ingest destructive. With
    /// `max_chunk_tokens == 0` the chunker emits zero chunks for any
    /// whitespace-free document, which the ingest pipeline would otherwise read
    /// as an empty corpus and clear the live index.
    pub fn validate(&self) -> Result<()> {
        if self.ingest.max_chunk_tokens == 0 {
            bail!("ingest.max_chunk_tokens must be >= 1");
        }
        if self.retrieval.hnsw_ef_construction == 0 {
            bail!("retrieval.hnsw_ef_construction must be >= 1");
        }
        if self.retrieval.hnsw_ef_search == 0 {
            bail!("retrieval.hnsw_ef_search must be >= 1");
        }
        if self
            .retrieval
            .hnsw_exact_candidate_limit
            .is_some_and(|limit| limit == 0)
        {
            bail!("retrieval.hnsw_exact_candidate_limit must be >= 1 when set");
        }
        if self.embedding.dim.is_some_and(|dim| dim == 0) {
            bail!("embedding.dim must be >= 1 when set");
        }
        if !(1..=64).contains(&self.embedding.concurrency) {
            bail!("embedding.concurrency must be between 1 and 64");
        }
        if self
            .embedding
            .base_url
            .as_deref()
            .is_some_and(|url| url.trim().is_empty())
        {
            bail!("embedding.base_url must be non-empty when set");
        }
        Ok(())
    }
}

/// A named index: a partition addressed by `id`, served by the connector
/// (`Plugin`) named `connector`. Resolved into an `IndexRegistry` at startup.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexConfig {
    pub id: String,
    pub connector: String,
    #[serde(default)]
    pub metadata_indexes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataConfig {
    #[serde(default = "default_raw_dir")]
    pub raw_dir: String,
    #[serde(default = "default_index_dir")]
    pub index_dir: String,
    /// Generations kept on disk, the active one included. One keeps no
    /// rollback copy, so deleted content leaves the index at the next publish.
    #[serde(default = "default_retain_generations")]
    pub retain_generations: NonZeroUsize,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            raw_dir: default_raw_dir(),
            index_dir: default_index_dir(),
            retain_generations: default_retain_generations(),
        }
    }
}

fn default_retain_generations() -> NonZeroUsize {
    store::RETAIN_GENERATIONS
}

fn default_raw_dir() -> String {
    "data/raw".into()
}
fn default_index_dir() -> String {
    "data/index".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestConfig {
    #[serde(default = "default_chunk_tokens")]
    pub max_chunk_tokens: usize,
    #[serde(default = "default_overlap_tokens")]
    pub chunk_overlap_tokens: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            max_chunk_tokens: default_chunk_tokens(),
            chunk_overlap_tokens: default_overlap_tokens(),
            batch_size: default_batch_size(),
        }
    }
}

fn default_chunk_tokens() -> usize {
    512
}
fn default_overlap_tokens() -> usize {
    64
}
fn default_batch_size() -> usize {
    32
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingConfig {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default = "default_model_name")]
    pub model_name: String,
    #[serde(default)]
    pub runtime_dim: Option<usize>,
    #[serde(default)]
    pub dim_expansion: Option<String>,
    /// Override the provider's API endpoint. Points the `openai` provider at
    /// any OpenAI-compatible server (TEI, vLLM, Ollama, LM Studio, gateways);
    /// also honored by `voyage`/`gemini` for proxies. When set, the provider's
    /// API-key env var becomes optional (self-hosted servers are usually
    /// keyless). Unsupported for local providers.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Native output dimension for models the provider's built-in table does
    /// not know (e.g. an arbitrary model served behind `base_url`). Vectors of
    /// any other length are rejected at the provider boundary.
    #[serde(default)]
    pub dim: Option<usize>,
    /// Document-embed in-flight request window. 1 (the default) is strictly
    /// sequential; raising it overlaps provider round-trips and declares a
    /// paid tier, so inter-request pacing starts at the throttle floor
    /// instead of the conservative free-tier default. HTTP providers only.
    #[serde(default = "default_embed_concurrency")]
    pub concurrency: usize,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            provider: default_provider(),
            model_name: default_model_name(),
            runtime_dim: None,
            dim_expansion: None,
            base_url: None,
            dim: None,
            concurrency: default_embed_concurrency(),
        }
    }
}

fn default_embed_concurrency() -> usize {
    1
}

fn default_provider() -> String {
    "voyage".into()
}
fn default_model_name() -> String {
    "voyage-4".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankerConfig {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default = "default_rerank_model")]
    pub model_name: String,
}

impl Default for RerankerConfig {
    fn default() -> Self {
        Self {
            provider: default_provider(),
            model_name: default_rerank_model(),
        }
    }
}

fn default_rerank_model() -> String {
    "rerank-2.5".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetrievalConfig {
    #[serde(default = "default_top_k")]
    pub top_k_dense: usize,
    #[serde(default = "default_top_k")]
    pub top_k_bm25: usize,
    /// Floor on the rerank candidate pool. The pool scales with the requested
    /// result count and is never smaller than this; a wider pool gives the
    /// reranker more to reorder than the final hit count.
    #[serde(default = "default_rerank_k")]
    pub top_k_rerank: usize,
    #[serde(default = "default_rrf_k")]
    pub rrf_k: usize,
    /// Dense-vector backend: "flat" (brute-force) or "hnsw". Operators choose
    /// "hnsw" once a corpus is large enough that flat scan latency dominates.
    #[serde(default = "default_dense_kind")]
    pub dense_kind: String,
    /// Initial multiplier for the dense pre-filter pool when filters are
    /// active: fetch `top_k * dense_overfetch_initial` candidates, then
    /// post-filter. Default 10.
    #[serde(default = "default_dense_overfetch_initial")]
    pub dense_overfetch_initial: usize,
    /// Maximum multiplier for adaptive widening: if the initial pool doesn't
    /// yield `top_k` survivors after filtering, expand up to
    /// `top_k * dense_overfetch_max`. Default 200.
    #[serde(default = "default_dense_overfetch_max")]
    pub dense_overfetch_max: usize,
    /// HNSW construction beam persisted in `hnsw.msgpack`. Higher values cost
    /// more ingest CPU for better graph quality. Default preserves the
    /// original hard-coded build behavior.
    #[serde(default = "default_hnsw_ef_construction")]
    pub hnsw_ef_construction: usize,
    /// HNSW search beam persisted in `hnsw.msgpack`. Higher values spend more
    /// query CPU for better recall. Default preserves the original hard-coded
    /// search behavior.
    #[serde(default = "default_hnsw_ef_search")]
    pub hnsw_ef_search: usize,
    /// Broad-candidate cutoff for HNSW exact candidate scoring. When unset,
    /// the limit derives from the embedding width (a fixed exact-scan byte
    /// budget); an explicit value overrides it. Candidate sets above the
    /// limit fall back to graph search plus post-filtering.
    #[serde(default)]
    pub hnsw_exact_candidate_limit: Option<usize>,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            top_k_dense: default_top_k(),
            top_k_bm25: default_top_k(),
            top_k_rerank: default_rerank_k(),
            rrf_k: default_rrf_k(),
            dense_kind: default_dense_kind(),
            dense_overfetch_initial: default_dense_overfetch_initial(),
            dense_overfetch_max: default_dense_overfetch_max(),
            hnsw_ef_construction: default_hnsw_ef_construction(),
            hnsw_ef_search: default_hnsw_ef_search(),
            hnsw_exact_candidate_limit: None,
        }
    }
}

fn default_top_k() -> usize {
    20
}
fn default_rerank_k() -> usize {
    20
}
fn default_rrf_k() -> usize {
    60
}
fn default_dense_kind() -> String {
    "flat".into()
}
fn default_dense_overfetch_initial() -> usize {
    10
}
fn default_dense_overfetch_max() -> usize {
    200
}
fn default_hnsw_ef_construction() -> usize {
    hnsw::DEFAULT_EF_CONSTRUCTION
}
fn default_hnsw_ef_search() -> usize {
    hnsw::DEFAULT_EF_SEARCH
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationConfig {
    #[serde(default = "default_gen_model")]
    pub model_name: String,
    #[serde(default = "default_ollama_url")]
    pub ollama_url: String,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            model_name: default_gen_model(),
            ollama_url: default_ollama_url(),
            temperature: default_temperature(),
            max_tokens: default_max_tokens(),
        }
    }
}

fn default_gen_model() -> String {
    "gemma3:4b".into()
}
fn default_ollama_url() -> String {
    "http://localhost:11434".into()
}
fn default_temperature() -> f32 {
    0.3
}
fn default_max_tokens() -> usize {
    1024
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_removed_scrape_config() {
        let err = toml::from_str::<Config>(
            r#"
            [scrape.slack]
            include_bots = false
            "#,
        )
        .unwrap_err();

        assert!(err.to_string().contains("unknown field `scrape`"));
    }

    #[test]
    fn retain_generations_defaults_to_two_and_rejects_zero() {
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.data.retain_generations.get(), 2);
        let cfg: Config = toml::from_str("[data]\nretain_generations = 1\n").unwrap();
        assert_eq!(cfg.data.retain_generations.get(), 1);
        assert!(toml::from_str::<Config>("[data]\nretain_generations = 0\n").is_err());
    }

    #[test]
    fn validate_rejects_zero_max_chunk_tokens() {
        // Parses fine (the value is in range for usize) but is destructive at
        // ingest, so validate() must reject it.
        let cfg: Config = toml::from_str(
            r#"
            [ingest]
            max_chunk_tokens = 0
            "#,
        )
        .unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("max_chunk_tokens"));
    }

    #[test]
    fn validate_rejects_zero_hnsw_beams() {
        let cfg: Config = toml::from_str(
            r#"
            [retrieval]
            hnsw_ef_construction = 0
            "#,
        )
        .unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("hnsw_ef_construction"));

        let cfg: Config = toml::from_str(
            r#"
            [retrieval]
            hnsw_ef_search = 0
            "#,
        )
        .unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("hnsw_ef_search"));
    }

    #[test]
    fn validate_rejects_zero_hnsw_exact_candidate_limit() {
        let cfg: Config = toml::from_str(
            r#"
            [retrieval]
            hnsw_exact_candidate_limit = 0
            "#,
        )
        .unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("hnsw_exact_candidate_limit"));
    }

    #[test]
    fn validate_accepts_default_config() {
        Config::default().validate().unwrap();
    }

    #[test]
    fn parses_optional_embedding_runtime_dim() {
        let cfg: Config = toml::from_str(
            r#"
            [embedding]
            provider = "fastembed"
            model_name = "all-MiniLM-L6-v2-q"
            runtime_dim = 3072
            dim_expansion = "tile"
            "#,
        )
        .unwrap();

        assert_eq!(cfg.embedding.runtime_dim, Some(3072));
        assert_eq!(cfg.embedding.dim_expansion.as_deref(), Some("tile"));
    }

    #[test]
    fn parses_embedding_endpoint_overrides() {
        let cfg: Config = toml::from_str(
            r#"
            [embedding]
            provider = "openai"
            model_name = "nomic-embed-text"
            base_url = "http://localhost:11434/v1"
            dim = 768
            "#,
        )
        .unwrap();

        assert_eq!(
            cfg.embedding.base_url.as_deref(),
            Some("http://localhost:11434/v1")
        );
        assert_eq!(cfg.embedding.dim, Some(768));
        cfg.validate().unwrap();
    }

    #[test]
    fn embedding_concurrency_defaults_to_sequential_and_is_bounded() {
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.embedding.concurrency, 1);

        let cfg: Config = toml::from_str("[embedding]\nconcurrency = 8\n").unwrap();
        assert_eq!(cfg.embedding.concurrency, 8);
        cfg.validate().unwrap();

        for bad in [
            "[embedding]\nconcurrency = 0\n",
            "[embedding]\nconcurrency = 65\n",
        ] {
            let cfg: Config = toml::from_str(bad).unwrap();
            let err = cfg.validate().unwrap_err();
            assert!(err.to_string().contains("embedding.concurrency"));
        }
    }

    #[test]
    fn validate_rejects_bad_embedding_overrides() {
        let cfg: Config = toml::from_str("[embedding]\ndim = 0\n").unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("embedding.dim"));

        let cfg: Config = toml::from_str("[embedding]\nbase_url = \" \"\n").unwrap();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("embedding.base_url"));
    }

    #[test]
    fn parses_hnsw_beam_config() {
        let cfg: Config = toml::from_str(
            r#"
            [retrieval]
            hnsw_ef_construction = 64
            hnsw_ef_search = 128
            hnsw_exact_candidate_limit = 4096
            "#,
        )
        .unwrap();

        assert_eq!(cfg.retrieval.hnsw_ef_construction, 64);
        assert_eq!(cfg.retrieval.hnsw_ef_search, 128);
        assert_eq!(cfg.retrieval.hnsw_exact_candidate_limit, Some(4096));
    }

    #[test]
    fn parses_index_metadata_indexes() {
        let cfg: Config = toml::from_str(
            r#"
            [[index]]
            id = "help-articles"
            connector = "freshdesk"
            metadata_indexes = ["portal_id", "status"]

            [[index]]
            id = "help-videos"
            connector = "youtube"
            "#,
        )
        .unwrap();

        assert_eq!(
            cfg.indexes[0].metadata_indexes,
            vec!["portal_id".to_string(), "status".to_string()]
        );
        assert!(cfg.indexes[1].metadata_indexes.is_empty());
    }
}
