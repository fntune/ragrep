//! Public engine API: `grep`, `semantic`, `hybrid`.

pub mod cursor;
pub mod filters;
pub mod fuse;
pub mod generate;
pub mod grep;
pub mod rerank;
pub mod retrieve;

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::Result;

use crate::index::bm25::Bm25;
use crate::index::chunks::{self, Chunks};
use crate::index::dense::DenseIndex;
use crate::ingest::plugin;
use crate::models::SearchResult;

pub use grep::{
    search as grep, search_page_with_index as grep_page_with_index,
    search_page_with_index_scoped as grep_page_with_index_scoped,
    search_with_index as grep_with_index, CandidateBase as GrepCandidateBase,
    CandidateScope as GrepCandidateScope, Index as GrepIndex,
};

#[derive(Debug, Default, Clone)]
pub struct Filters<'a> {
    target: TargetFilter<'a>,
    pub metadata: BTreeMap<String, String>,
    pub after: Option<&'a str>,
    pub before: Option<&'a str>,
    /// Tenant scope: when set and `target` is unrestricted, chunks must belong
    /// to one of these `index_id`s. Mirrors `serve::auth::TenantScope::allow`.
    /// Empty = no restriction.
    allowed_indexes: Vec<String>,
    source_ids: Option<Vec<String>>,
    clauses: Vec<filters::Clause>,
}

impl<'a> Filters<'a> {
    pub fn new(
        index_id: Option<&'a str>,
        metadata: BTreeMap<String, String>,
        after: Option<&'a str>,
        before: Option<&'a str>,
    ) -> Result<Self> {
        Ok(Self {
            target: TargetFilter::new(index_id)?,
            metadata,
            after,
            before,
            allowed_indexes: Vec::new(),
            source_ids: None,
            clauses: Vec::new(),
        })
    }

    /// Attach a tenant scope's allow-list of `index_id`s. Chunks not in the
    /// list (when target is unrestricted) are filtered out. This is the
    /// "implicit restriction when caller doesn't pin an index" path.
    pub fn with_allowed_indexes(mut self, allow: Vec<String>) -> Self {
        self.allowed_indexes = allow;
        self
    }

    /// Restrict retrieval to a union of sources. An empty set matches nothing.
    pub fn with_sources(mut self, sources: Option<Vec<String>>) -> Self {
        self.source_ids = sources;
        self
    }

    /// AND typed metadata clauses into the filter.
    pub fn with_clauses(mut self, clauses: Vec<filters::Clause>) -> Self {
        self.clauses = clauses;
        self
    }

    /// Equality terms the metadata accelerator can answer: every legacy
    /// `key=value` pair and each indexable `Eq` clause.
    pub fn terms(&self) -> Vec<filters::Term> {
        self.metadata
            .iter()
            .map(|(key, needle)| filters::Term::parsed(key, needle))
            .chain(self.clauses.iter().filter_map(filters::Clause::term))
            .collect()
    }

    pub fn matches(&self, chunk: &chunks::Ref<'_>) -> bool {
        if !self.target.matches(chunk) {
            return false;
        }
        if let Some(sources) = &self.source_ids {
            let Some(chunks::Value::Str(source)) = chunk.metadata.get("source_id") else {
                return false;
            };
            if !sources.iter().any(|id| id == source) {
                return false;
            }
        }
        if !self.allowed_indexes_cover(chunk) {
            return false;
        }
        if (!self.metadata.is_empty() || self.after.is_some() || self.before.is_some())
            && !filters::matches(chunk.metadata, &self.metadata, self.after, self.before)
        {
            return false;
        }
        filters::clauses_match(chunk.metadata, &self.clauses)
    }

    pub fn candidate_indices(&self, chunks: &Chunks) -> Option<Vec<usize>> {
        self.candidate_indices_from(chunks, None)
    }

    pub fn candidate_indices_from(
        &self,
        chunks: &Chunks,
        base: Option<&[usize]>,
    ) -> Option<Vec<usize>> {
        self.has_restrictions().then(|| {
            if let Some(base) = base {
                base.iter()
                    .copied()
                    .filter(|idx| chunks.get(*idx).is_some_and(|chunk| self.matches(&chunk)))
                    .collect()
            } else {
                chunks
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, chunk)| self.matches(&chunk).then_some(idx))
                    .collect()
            }
        })
    }

    fn allowed_indexes_cover(&self, chunk: &chunks::Ref<'_>) -> bool {
        if self.allowed_indexes.is_empty() {
            return true;
        }
        self.allowed_indexes.iter().any(|id| id == chunk.index_id)
    }

    pub fn has_restrictions(&self) -> bool {
        self.target.is_restricted()
            || !self.metadata.is_empty()
            || self.after.is_some()
            || self.before.is_some()
            || !self.allowed_indexes.is_empty()
            || self.source_ids.is_some()
            || !self.clauses.is_empty()
    }
}

#[derive(Debug, Default, Clone)]
enum TargetFilter<'a> {
    #[default]
    All,
    Index(&'a str),
}

impl<'a> TargetFilter<'a> {
    fn new(index_id: Option<&'a str>) -> Result<Self> {
        match index_id {
            None => Ok(Self::All),
            Some(id) => {
                plugin::validate_index_id(id)?;
                Ok(Self::Index(id))
            }
        }
    }

    fn matches(&self, chunk: &chunks::Ref<'_>) -> bool {
        match self {
            Self::All => true,
            Self::Index(index_id) => chunk.index_id == *index_id,
        }
    }

    fn is_restricted(&self) -> bool {
        !matches!(self, Self::All)
    }
}

#[derive(Debug, Clone)]
pub struct Hit {
    pub rank: usize,
    /// Internal retrieval order key. This is the chunk's index inside the
    /// active generation and is the tie-breaker used by dense, BM25, RRF, and
    /// grep result ordering.
    pub order_key: usize,
    /// The score this hit's list is ordered by — the positional cursor's sort
    /// key. Each retriever sets it to the value driving its order: grep `0.0`
    /// (orders by `order_key` alone), semantic `dense_score`, lexical
    /// `bm25_score`, and hybrid `rrf_score` when the reranker is off or
    /// degraded. Positional pagination partitions on `(sort_score desc,
    /// order_key asc)`, so it must equal the list's true sort key. Reranked
    /// hybrid is the exception: hits are in rerank-relevance order and paginated
    /// by a snapshot cursor (which carries the ranked tail), so `sort_score`
    /// holds the rerank score but does not drive pagination there.
    pub sort_score: f32,
    pub result: SearchResult,
}

#[derive(Debug, Clone)]
pub struct GrepResult {
    pub query: String,
    pub total_matches: Option<usize>,
    pub hits: Vec<Hit>,
}

fn result_from_chunk(c: &chunks::Ref<'_>) -> SearchResult {
    SearchResult {
        chunk_id: c.id.to_string(),
        content: c.content.to_string(),
        title: c.title.to_string(),
        index_id: c.index_id.to_string(),
        record_id: c.record_id.to_string(),
        metadata: c.metadata.to_map(),
        modality: c.modality(),
        asset: c.asset.map(Into::into),
        dense_score: 0.0,
        bm25_score: 0.0,
        rrf_score: 0.0,
        rerank_score: 0.0,
    }
}

/// Build a `Hit` from a chunk and its carried scores. Used by the serve layer
/// to hydrate a snapshot-cursor continuation page without re-running retrieval
/// or the reranker. Keeps `Hit`/`SearchResult` construction owned by this layer.
pub fn hit_from_scores(
    chunk: &chunks::Ref<'_>,
    rank: usize,
    order_key: usize,
    dense: f32,
    bm25: f32,
    rrf: f32,
    rerank: f32,
) -> Hit {
    Hit {
        rank,
        order_key,
        sort_score: rerank,
        result: SearchResult {
            dense_score: dense,
            bm25_score: bm25,
            rrf_score: rrf,
            rerank_score: rerank,
            ..result_from_chunk(chunk)
        },
    }
}

#[derive(Debug, Clone)]
pub struct SemanticResult {
    pub query: String,
    pub hits: Vec<Hit>,
}

/// Dense vector search via the configured dense backend. Returns top `n`
/// hits with `dense_score` populated. Adaptive overfetch widens the pool
/// when filters are active and the initial pool comes up short.
#[allow(clippy::too_many_arguments)]
pub fn semantic(
    index: &dyn DenseIndex,
    chunks: &Chunks,
    query: &str,
    query_embedding: &[f32],
    filt: &Filters<'_>,
    n: usize,
    overfetch_initial: usize,
    overfetch_max: usize,
) -> SemanticResult {
    semantic_with_candidates(
        index,
        chunks,
        query,
        query_embedding,
        filt,
        n,
        overfetch_initial,
        overfetch_max,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn semantic_with_candidates(
    index: &dyn DenseIndex,
    chunks: &Chunks,
    query: &str,
    query_embedding: &[f32],
    filt: &Filters<'_>,
    n: usize,
    overfetch_initial: usize,
    overfetch_max: usize,
    candidates: Option<&[usize]>,
) -> SemanticResult {
    semantic_with_candidates_cached(
        index,
        chunks,
        query,
        query_embedding,
        filt,
        n,
        overfetch_initial,
        overfetch_max,
        candidates,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn semantic_with_candidates_cached(
    index: &dyn DenseIndex,
    chunks: &Chunks,
    query: &str,
    query_embedding: &[f32],
    filt: &Filters<'_>,
    n: usize,
    overfetch_initial: usize,
    overfetch_max: usize,
    candidates: Option<&[usize]>,
    filtered_scope: Option<crate::index::bm25::CandidateScope>,
    dense_search_cache: Option<&mut retrieve::DenseSearchCache>,
) -> SemanticResult {
    let computed_candidates = if candidates.is_none() {
        filt.candidate_indices(chunks)
    } else {
        None
    };
    let candidates = candidates.or(computed_candidates.as_deref());
    let scored = retrieve::dense_with_candidates_cached(
        index,
        query_embedding,
        chunks,
        n,
        overfetch_initial,
        overfetch_max,
        filt,
        candidates,
        filtered_scope,
        dense_search_cache,
    );
    let hits = scored
        .into_iter()
        .enumerate()
        .map(|(rank, (idx, score))| Hit {
            rank: rank + 1,
            order_key: idx,
            // Semantic results are ordered by dense score.
            sort_score: score,
            result: SearchResult {
                dense_score: score,
                ..result_from_chunk(&chunks.at(idx))
            },
        })
        .collect();
    SemanticResult {
        query: query.to_string(),
        hits,
    }
}

/// Lexical-only retrieval (BM25), no embedding required. Used as the degraded
/// fallback when the embedder is unavailable, so semantic/hybrid queries still
/// return results instead of failing the request. Returns top `n` hits with
/// `bm25_score` populated, ordered by score then chunk index (the same tie-break
/// as the other retrievers, so cursor pagination stays stable).
pub fn lexical(
    bm25_idx: &Bm25,
    chunks: &Chunks,
    query: &str,
    filt: &Filters<'_>,
    n: usize,
) -> SemanticResult {
    lexical_with_candidates(bm25_idx, chunks, query, filt, n, None)
}

pub fn lexical_with_candidates(
    bm25_idx: &Bm25,
    chunks: &Chunks,
    query: &str,
    filt: &Filters<'_>,
    n: usize,
    candidates: Option<&[usize]>,
) -> SemanticResult {
    let computed_candidates = if candidates.is_none() {
        filt.candidate_indices(chunks)
    } else {
        None
    };
    let candidates = candidates.or(computed_candidates.as_deref());
    let scored = retrieve::bm25_with_candidates(bm25_idx, chunks, query, n, filt, candidates);
    let hits = scored
        .into_iter()
        .enumerate()
        .map(|(rank, (idx, score))| Hit {
            rank: rank + 1,
            order_key: idx,
            // Lexical fallback is ordered by BM25 score.
            sort_score: score,
            result: SearchResult {
                bm25_score: score,
                ..result_from_chunk(&chunks.at(idx))
            },
        })
        .collect();
    SemanticResult {
        query: query.to_string(),
        hits,
    }
}

#[derive(Debug, Clone)]
pub struct HybridResult {
    pub query: String,
    pub hits: Vec<Hit>,
    /// True when the configured reranker failed after retries and hits are
    /// served in RRF order. False when rerank succeeded or was disabled
    /// (`reranker.provider = "none"`).
    pub degraded: bool,
    /// True when rerank actually ran and `hits` are in rerank-relevance order
    /// (the serve layer paginates them with a snapshot cursor). False when
    /// `hits` are in RRF order (reranker disabled or degraded → positional
    /// cursor).
    pub reranked: bool,
}

pub struct HybridOpts<'a> {
    pub n: usize,
    pub top_k_dense: usize,
    pub top_k_bm25: usize,
    /// Initial overfetch multiplier for the dense pool under filters. Passed
    /// straight to `retrieve::dense`.
    pub dense_overfetch_initial: usize,
    /// Max overfetch multiplier (adaptive ceiling) for the dense pool.
    pub dense_overfetch_max: usize,
    /// Candidates passed to the reranker.
    pub rerank_pool: usize,
    pub rrf_k: usize,
    pub rerank_provider: &'a str,
    pub rerank_model: &'a str,
    /// Circuit breaker guarding the rerank provider call. `None` disables the
    /// guard (the call is always attempted); `Some` skips the call when open.
    pub rerank_breaker: Option<&'a crate::http::breaker::CircuitBreaker>,
    pub filters: Filters<'a>,
    pub candidates: Option<&'a [usize]>,
    pub bm25_candidate_scope: Option<crate::index::bm25::CandidateScope>,
    /// Optional request-local cache for repeated unrestricted dense searches.
    /// Broad filtered HNSW legs use these global ANN results before post-
    /// filtering; exact candidate searches still go through the index.
    pub dense_search_cache: Option<&'a mut retrieve::DenseSearchCache>,
    /// Optional request-local BM25 score cache for shared-query batch legs.
    /// This avoids recomputing the same full lexical score vector while keeping
    /// candidate-specific top-k selection local to each leg.
    pub bm25_score_cache: Option<&'a mut retrieve::Bm25ScoreCache>,
    /// Optional observer for fixed hybrid retrieval substages. The query layer
    /// owns the boundaries; callers decide whether to record them.
    pub stage_observer: Option<&'a mut dyn FnMut(&'static str, Duration)>,
}

/// Hybrid retrieval: dense + BM25 → RRF fusion → rerank top-`n`. If the
/// reranker fails after retries (or is disabled), hits are returned in RRF
/// order and `HybridResult::degraded` is set.
pub fn hybrid(
    index: &dyn DenseIndex,
    bm25_idx: &Bm25,
    chunks: &Chunks,
    query: &str,
    query_embedding: &[f32],
    mut opts: HybridOpts<'_>,
) -> anyhow::Result<HybridResult> {
    let computed_candidates = if opts.candidates.is_none() {
        opts.filters.candidate_indices(chunks)
    } else {
        None
    };
    let candidates = opts.candidates.or(computed_candidates.as_deref());
    let dense_started = std::time::Instant::now();
    let dense_hits = retrieve::dense_with_candidates_cached(
        index,
        query_embedding,
        chunks,
        opts.top_k_dense,
        opts.dense_overfetch_initial,
        opts.dense_overfetch_max,
        &opts.filters,
        candidates,
        opts.bm25_candidate_scope,
        opts.dense_search_cache.as_deref_mut(),
    );
    observe_hybrid_stage(&mut opts.stage_observer, "dense", dense_started);
    let bm25_started = std::time::Instant::now();
    let use_scoped_topk = candidates.is_some()
        && opts.bm25_candidate_scope.is_some()
        && bm25_idx.topk_cache_enabled();
    let bm25_hits = if use_scoped_topk {
        retrieve::bm25_with_candidates_cached(
            bm25_idx,
            chunks,
            query,
            opts.top_k_bm25,
            &opts.filters,
            candidates,
            opts.bm25_candidate_scope,
        )
    } else if let Some(cache) = opts.bm25_score_cache.as_deref_mut() {
        let scores = cache.scores(bm25_idx, query);
        retrieve::bm25_from_scores(&scores, opts.top_k_bm25, candidates)
    } else {
        retrieve::bm25_with_candidates_cached(
            bm25_idx,
            chunks,
            query,
            opts.top_k_bm25,
            &opts.filters,
            candidates,
            opts.bm25_candidate_scope,
        )
    };
    observe_hybrid_stage(&mut opts.stage_observer, "bm25", bm25_started);
    let rrf_started = std::time::Instant::now();
    let fused = retrieve::rrf(&dense_hits, &bm25_hits, opts.rrf_k);
    observe_hybrid_stage(&mut opts.stage_observer, "rrf", rrf_started);

    // Rerank candidate pool: a FIXED top-K by RRF (page-independent), which
    // bounds snapshot-cursor pagination depth. The RRF fallback below uses the
    // full `fused` pool so non-reranked hybrid keeps positional depth.
    let pool_n = opts.rerank_pool.min(fused.len());
    let pre = &fused[..pool_n];
    let docs: Vec<&str> = pre
        .iter()
        .map(|(idx, _, _, _)| chunks.at(*idx).content)
        .collect();

    // Rank the WHOLE pool (top_k = pool_n), not just the first page, so a
    // snapshot cursor can carry the complete reranked order.
    let rerank_started = std::time::Instant::now();
    let outcome = rerank::rerank(
        opts.rerank_provider,
        opts.rerank_model,
        query,
        &docs,
        pool_n,
        opts.rerank_breaker,
    )?;
    observe_hybrid_stage(&mut opts.stage_observer, "rerank", rerank_started);

    if outcome.items.is_empty() {
        // Reranker disabled (`provider = "none"`) or degraded after retries:
        // serve RRF order over the full fused pool. `sort_score = rrf` drives the
        // positional cursor, and RRF is deterministic, so score-keyed resume is
        // safe and reaches `opts.n` depth.
        let mut hits = hits_from_rrf(chunks, &fused, opts.n);
        sort_by_cursor_key(&mut hits);
        Ok(HybridResult {
            query: query.to_string(),
            hits,
            degraded: outcome.degraded,
            reranked: false,
        })
    } else {
        // Rerank succeeded: return the whole pool in rerank-relevance order
        // (best first), NOT re-sorted by RRF. The serve layer paginates this
        // order with a snapshot cursor that carries the ranked tail — hosted
        // rerank scores are not guaranteed identical across requests, so a
        // score-keyed cursor would drop or duplicate hits.
        let hits = hits_from_rerank(chunks, pre, &outcome.items);
        Ok(HybridResult {
            query: query.to_string(),
            hits,
            degraded: outcome.degraded,
            reranked: true,
        })
    }
}

fn observe_hybrid_stage(
    observer: &mut Option<&mut dyn FnMut(&'static str, Duration)>,
    stage: &'static str,
    started: std::time::Instant,
) {
    if let Some(observer) = observer.as_deref_mut() {
        observer(stage, started.elapsed());
    }
}

fn hits_from_rerank(chunks: &Chunks, pre: &[retrieve::Fused], items: &[rerank::Item]) -> Vec<Hit> {
    items
        .iter()
        .enumerate()
        .filter_map(|(rank, item)| {
            let (idx, dense, bm25_s, rrf_s) = *pre.get(item.index)?;
            let chunk = chunks.at(idx);
            Some(Hit {
                rank: rank + 1,
                order_key: idx,
                // Reranked hits are ordered by rerank relevance and paginated by
                // a snapshot cursor (which carries the ranked tail), not by
                // `sort_score`. Keep `sort_score` as the rerank score for
                // consistency; it is not used to partition pages here.
                sort_score: item.score,
                result: SearchResult {
                    dense_score: dense,
                    bm25_score: bm25_s,
                    rrf_score: rrf_s,
                    rerank_score: item.score,
                    ..result_from_chunk(&chunk)
                },
            })
        })
        .collect()
}

fn hits_from_rrf(chunks: &Chunks, pre: &[retrieve::Fused], n: usize) -> Vec<Hit> {
    pre.iter()
        .take(n)
        .enumerate()
        .map(|(rank, (idx, dense, bm25_s, rrf_s))| Hit {
            rank: rank + 1,
            order_key: *idx,
            // RRF order is the pagination key (same as the rerank path).
            sort_score: *rrf_s,
            result: SearchResult {
                dense_score: *dense,
                bm25_score: *bm25_s,
                rrf_score: *rrf_s,
                rerank_score: 0.0,
                ..result_from_chunk(&chunks.at(*idx))
            },
        })
        .collect()
}

/// Order a hit list by the cursor key: `sort_score` descending, `order_key`
/// ascending on ties. Mirrors `retrieve::rrf`'s ordering so the list handed to
/// the paginator partitions correctly across pages.
fn sort_by_cursor_key(hits: &mut [Hit]) {
    hits.sort_by(|a, b| {
        b.sort_score
            .partial_cmp(&a.sort_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.order_key.cmp(&b.order_key))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::bm25::CandidateScope;
    use crate::models::Chunk;

    fn stored(chunks: &[Chunk]) -> Chunks {
        Chunks::encode(chunks).unwrap()
    }

    fn chunk(index_id: &str) -> Chunk {
        Chunk {
            id: format!("{index_id}:1:0"),
            doc_id: format!("{index_id}:1"),
            content: "content".into(),
            title: "title".into(),
            index_id: index_id.into(),
            record_id: "1".into(),
            metadata: BTreeMap::new(),
            asset: None,
        }
    }

    struct TestDense {
        n: usize,
    }

    impl DenseIndex for TestDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            (0..self.n.min(top_k))
                .map(|idx| (idx as u32, 1.0 / (idx + 1) as f32))
                .collect()
        }

        fn search_candidates(
            &self,
            _query: &[f32],
            candidates: &[usize],
            top_k: usize,
        ) -> Option<Vec<(u32, f32)>> {
            Some(
                candidates
                    .iter()
                    .copied()
                    .take(top_k)
                    .map(|idx| (idx as u32, 1.0 / (idx + 1) as f32))
                    .collect(),
            )
        }

        fn n(&self) -> usize {
            self.n
        }

        fn dim(&self) -> usize {
            1
        }
    }

    fn hit_with(order_key: usize, sort_score: f32) -> Hit {
        Hit {
            rank: 0,
            order_key,
            sort_score,
            result: result_from_chunk(&stored(&[chunk("help-articles")]).at(0)),
        }
    }

    #[test]
    fn filters_reject_invalid_index_id() {
        let err = Filters::new(Some("../x"), BTreeMap::new(), None, None)
            .unwrap_err()
            .to_string();

        assert!(err.contains("invalid index id"));
    }

    #[test]
    fn sort_by_cursor_key_restores_rrf_order_after_rerank() {
        // Reranker may hand back hits in any order; the pagination contract
        // requires the returned list to be (sort_score=rrf desc, order_key asc)
        // so the cursor partitions correctly across pages.
        let mut hits = vec![
            hit_with(7, 0.30),
            hit_with(2, 0.90),
            hit_with(5, 0.50),
            hit_with(1, 0.50), // ties with order_key 5 on score; lower key wins
        ];
        sort_by_cursor_key(&mut hits);
        assert_eq!(
            hits.iter()
                .map(|h| (h.order_key, h.sort_score))
                .collect::<Vec<_>>(),
            vec![(2, 0.90), (1, 0.50), (5, 0.50), (7, 0.30)]
        );
    }

    #[test]
    fn index_filter_matches_index_id() {
        let filters = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let chunks = stored(&[
            chunk("help-articles"),
            chunk("help-offers"),
            chunk("help-videos"),
        ]);

        assert!(filters.matches(&chunks.at(0)));
        assert!(!filters.matches(&chunks.at(1)));
        assert!(!filters.matches(&chunks.at(2)));
    }

    #[test]
    fn allowed_indexes_restrict_unscoped_query() {
        let filters = Filters::new(None, BTreeMap::new(), None, None)
            .unwrap()
            .with_allowed_indexes(vec!["help-articles".into()]);
        let chunks = stored(&[chunk("help-articles"), chunk("help-videos")]);

        assert!(filters.matches(&chunks.at(0)));
        assert!(!filters.matches(&chunks.at(1)));
    }

    #[test]
    fn candidate_indices_follow_the_full_filter_contract() {
        let mut article = chunk("help-articles");
        article.metadata.insert(
            "portal_id".into(),
            crate::models::MetaValue::Str("800".into()),
        );
        let mut other_portal = chunk("help-articles");
        other_portal.metadata.insert(
            "portal_id".into(),
            crate::models::MetaValue::Str("801".into()),
        );
        let mut video = chunk("help-videos");
        video.metadata.insert(
            "portal_id".into(),
            crate::models::MetaValue::Str("800".into()),
        );
        let chunks = stored(&[article, other_portal, video]);
        let mut metadata = BTreeMap::new();
        metadata.insert("portal_id".into(), "800".into());
        let filters = Filters::new(Some("help-articles"), metadata, None, None).unwrap();

        assert_eq!(filters.candidate_indices(&chunks), Some(vec![0]));
    }

    #[test]
    fn candidate_indices_from_base_matches_full_scan_for_base_subset() {
        let mut article = chunk("help-articles");
        article.metadata.insert(
            "portal_id".into(),
            crate::models::MetaValue::Str("800".into()),
        );
        let mut other_portal = chunk("help-articles");
        other_portal.metadata.insert(
            "portal_id".into(),
            crate::models::MetaValue::Str("801".into()),
        );
        let mut video = chunk("help-videos");
        video.metadata.insert(
            "portal_id".into(),
            crate::models::MetaValue::Str("800".into()),
        );
        let chunks = stored(&[video, article, other_portal]);
        let mut metadata = BTreeMap::new();
        metadata.insert("portal_id".into(), "800".into());
        let filters = Filters::new(Some("help-articles"), metadata, None, None).unwrap();

        assert_eq!(
            filters.candidate_indices_from(&chunks, Some(&[1, 2])),
            Some(vec![1])
        );
    }

    #[test]
    fn hybrid_prefers_scoped_bm25_topk_cache_over_request_score_cache() {
        let mut first = chunk("help-articles");
        first.content = "cat sat".into();
        let mut second = chunk("help-articles");
        second.content = "dog ran".into();
        let mut third = chunk("help-articles");
        third.content = "cat dog".into();
        let chunks = stored(&[first, second, third]);
        let bm25 =
            Bm25::build(chunks.iter().map(|chunk| chunk.content)).with_topk_cache_capacity(8);
        let dense = TestDense { n: chunks.len() };
        let mut score_cache = retrieve::Bm25ScoreCache::default();
        let filters = Filters::default();
        let candidates = [0usize, 2];

        let result = hybrid(
            &dense,
            &bm25,
            &chunks,
            "cat dog",
            &[1.0],
            HybridOpts {
                n: 2,
                top_k_dense: 2,
                top_k_bm25: 2,
                dense_overfetch_initial: 10,
                dense_overfetch_max: 200,
                rerank_pool: 2,
                rrf_k: 60,
                rerank_provider: "none",
                rerank_model: "none",
                rerank_breaker: None,
                candidates: Some(&candidates),
                bm25_candidate_scope: Some(CandidateScope { id: 7, len: 2 }),
                filters,
                dense_search_cache: None,
                bm25_score_cache: Some(&mut score_cache),
                stage_observer: None,
            },
        )
        .unwrap();

        assert_eq!(result.hits.len(), 2);
        assert_eq!(bm25.topk_cache_entries(), 1);
    }

    #[test]
    fn grep_ascii_match_is_case_insensitive_and_counts_all_matches() {
        let mut first = chunk("help-articles");
        first.content = "UPLOAD limits".into();
        let mut second = chunk("help-articles");
        second.content = "how to upload files".into();
        let mut miss = chunk("help-articles");
        miss.content = "invoice details".into();
        let filters = Filters::default();

        let result = grep(&stored(&[first, second, miss]), "upload", &filters, 1);

        assert_eq!(result.total_matches, Some(2));
        assert_eq!(result.hits.len(), 1);
        assert_eq!(result.hits[0].order_key, 0);
    }

    #[test]
    fn grep_ascii_single_byte_match_is_case_insensitive() {
        let mut first = chunk("help-articles");
        first.content = "Profile limits".into();
        let mut second = chunk("help-articles");
        second.content = "invoice details".into();
        let filters = Filters::default();

        let result = grep(&stored(&[first, second]), "p", &filters, 10);

        assert_eq!(result.total_matches, Some(1));
        assert_eq!(result.hits[0].order_key, 0);
    }

    #[test]
    fn grep_unicode_fallback_remains_case_insensitive() {
        let mut first = chunk("help-articles");
        first.content = "CAFÉ refund policy".into();
        let mut miss = chunk("help-articles");
        miss.content = "cafe without accent".into();
        let filters = Filters::default();

        let result = grep(&stored(&[first, miss]), "café", &filters, 10);

        assert_eq!(result.total_matches, Some(1));
        assert_eq!(result.hits[0].order_key, 0);
    }
}
