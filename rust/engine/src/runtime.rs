use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyhow::Result;
use serde::Serialize;

use crate::config::{Config, IndexConfig};
use crate::embed::Embedder;
use crate::index::bm25::{self, Bm25};
use crate::index::chunks::Chunks;
use crate::index::dense::{self, DenseIndex};
use crate::index::manifest::{EmbedderManifest, Manifest};
use crate::index::{hnsw, metadata, store};
use crate::query::filters::Term;
use crate::query::GrepIndex;

pub struct State {
    /// Mapped from the generation's `chunks.bin`; a heap copy in the same
    /// format for older generations.
    pub chunks: Chunks,
    /// Chunk positions grouped by `index_id`, built once when a generation is
    /// loaded. Index-pinned search legs use this as their candidate base instead
    /// of scanning the whole corpus for every leg.
    index_positions: BTreeMap<String, Positions>,
    /// Config-declared metadata equality indexes, rebuilt from chunks on
    /// runtime load. Search uses these only as candidate accelerators; the
    /// query filter matcher remains the final correctness check.
    metadata_index: metadata::Index,
    /// Case-insensitive substring candidate index for grep. This is an
    /// accelerator only; grep still verifies every candidate with the exact
    /// matcher before counting or returning it.
    pub grep_index: GrepIndex,
    /// Dense backend (`Flat` or `Hnsw`) for `index_kind` from the manifest.
    /// `None` when no generation is published or the generation has no
    /// vectors, so search endpoints can return an empty result instead of
    /// dereferencing.
    pub dense: Option<Box<dyn DenseIndex>>,
    pub bm25: Bm25,
    pub manifest: Option<Manifest>,
}

pub(crate) struct Positions {
    pub values: Arc<Vec<usize>>,
    pub bm25_scope: bm25::CandidateScope,
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub chunks: usize,
    /// Active generation id, or `None` when no generation is published.
    pub generation: Option<String>,
}

impl State {
    pub(crate) fn from_index(index: store::RuntimeIndex, indexes: &[IndexConfig]) -> Self {
        let index_positions = index_positions(&index.chunks);
        let metadata_index = metadata::Index::build(indexes, &index.chunks);
        let grep_index = GrepIndex::build(&index.chunks);
        Self {
            chunks: index.chunks,
            index_positions,
            metadata_index,
            grep_index,
            dense: index.dense.map(dense::with_search_cache),
            bm25: index.bm25,
            manifest: Some(index.manifest),
        }
    }

    pub(crate) fn load_or_empty(cfg: &Config, embedder: Option<&dyn Embedder>) -> Result<Self> {
        let index_dir = cfg.index_dir();
        // Only a genuinely absent CURRENT (fresh volume) is empty-healthy. A
        // corrupt pointer is an `Err` here, so a reload fails loudly and leaves
        // the current in-memory runtime in place rather than swapping in empty.
        if !store::index_exists(&index_dir)? {
            return Ok(Self::empty());
        }
        Ok(Self::from_index(
            store::load_runtime_with_options(
                &index_dir,
                embedder.map(EmbedderManifest::from).as_ref(),
                options(cfg),
            )?,
            &cfg.indexes,
        ))
    }

    pub(crate) fn empty() -> Self {
        Self {
            chunks: Chunks::empty(),
            index_positions: BTreeMap::new(),
            metadata_index: metadata::Index::default(),
            grep_index: GrepIndex::default(),
            dense: None,
            bm25: Bm25::build(std::iter::empty::<&str>()),
            manifest: None,
        }
    }

    pub(crate) fn positions_for_index(&self, index_id: &str) -> Option<&Positions> {
        self.index_positions.get(index_id)
    }

    pub fn metadata_candidates(
        &self,
        explicit_index: Option<&str>,
        allowed_indexes: Option<&[String]>,
        terms: &[Term],
    ) -> Option<metadata::Candidates> {
        self.metadata_index
            .candidates(explicit_index, allowed_indexes, terms)
    }

    pub fn summary(&self) -> Summary {
        Summary {
            chunks: self.chunks.len(),
            generation: self.manifest.as_ref().map(|m| m.generation_id.clone()),
        }
    }
}

pub(crate) fn options(cfg: &Config) -> store::RuntimeOptions {
    store::RuntimeOptions {
        hnsw_search: hnsw::SearchOptions {
            exact_candidate_limit: cfg.retrieval.hnsw_exact_candidate_limit,
        },
    }
}

fn index_positions(chunks: &Chunks) -> BTreeMap<String, Positions> {
    let mut positions: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        match positions.get_mut(chunk.index_id) {
            Some(values) => values.push(idx),
            None => {
                positions.insert(chunk.index_id.to_string(), vec![idx]);
            }
        }
    }
    positions
        .into_iter()
        .map(|(index_id, values)| {
            let len = values.len();
            let bm25_scope = bm25::CandidateScope {
                id: index_candidate_scope_id(&index_id),
                len,
            };
            (
                index_id,
                Positions {
                    values: Arc::new(values),
                    bm25_scope,
                },
            )
        })
        .collect()
}

fn index_candidate_scope_id(index_id: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    "index".hash(&mut hasher);
    index_id.hash(&mut hasher);
    hasher.finish()
}
