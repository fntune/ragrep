//! Hybrid retrieval primitives: dense + BM25 + RRF fusion.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::Arc;

use crate::index::bm25::{Bm25, CandidateScope};
use crate::index::chunks::Chunks;
use crate::index::dense::{DenseIndex, FilteredProbe};
use crate::query::Filters;

pub type Scored = (usize, f32);

#[derive(Default)]
pub struct DenseSearchCache {
    hits_by_top_k: BTreeMap<usize, Vec<(u32, f32)>>,
}

impl DenseSearchCache {
    pub fn search(
        &mut self,
        index: &dyn DenseIndex,
        query_emb: &[f32],
        top_k: usize,
    ) -> Vec<(u32, f32)> {
        if let Some(hits) = self.hits_by_top_k.get(&top_k) {
            return hits.clone();
        }
        let hits = index.search(query_emb, top_k);
        self.hits_by_top_k.insert(top_k, hits.clone());
        hits
    }
}

#[derive(Default)]
pub struct Bm25ScoreCache {
    scores_by_query: HashMap<String, Arc<Vec<f32>>>,
}

impl Bm25ScoreCache {
    /// A cache already holding `query`'s full score vector — batch legs run
    /// concurrently and each receives the vector their shared parent computed
    /// once.
    pub fn seeded(query: &str, scores: Arc<Vec<f32>>) -> Self {
        let mut scores_by_query = HashMap::new();
        scores_by_query.insert(query.to_string(), scores);
        Self { scores_by_query }
    }

    pub fn scores(&mut self, bm25: &Bm25, query: &str) -> Arc<Vec<f32>> {
        self.scores_by_query
            .entry(query.to_string())
            .or_insert_with(|| bm25.scores_shared(query))
            .clone()
    }
}

/// Safety margin over the expected survivor count when the first graph fetch
/// is sized from a known filter survival rate. Survival of a top-k pool is
/// noisy around its expectation; 1.5x keeps the single-probe hit rate high
/// while staying far below the blind `overfetch_initial` multiplier.
const SELECTIVITY_OVERFETCH_MARGIN: f64 = 1.5;

/// Dense-vector retrieve with adaptive overfetch under filters.
///
/// When no filter is set, fetches exactly `top_k` candidates and returns them.
/// When filters are present, starts at `top_k * overfetch_initial`, post-
/// filters, and widens up to `top_k * overfetch_max` if survivors fall short.
/// When a declared candidate set is too broad for exact scoring, the first
/// fetch is sized from its survival rate instead of the blind multiplier.
/// Caps the pool at the index size so callers can pass an `overfetch_max`
/// large enough to cover worst-case selective tenant filters without
/// over-allocating on small corpora.
pub fn dense(
    index: &dyn DenseIndex,
    query_emb: &[f32],
    chunks: &Chunks,
    top_k: usize,
    overfetch_initial: usize,
    overfetch_max: usize,
    filt: &Filters<'_>,
) -> Vec<Scored> {
    let candidates = filt.candidate_indices(chunks);
    dense_with_candidates(
        index,
        query_emb,
        chunks,
        top_k,
        overfetch_initial,
        overfetch_max,
        filt,
        candidates.as_deref(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dense_with_candidates(
    index: &dyn DenseIndex,
    query_emb: &[f32],
    chunks: &Chunks,
    top_k: usize,
    overfetch_initial: usize,
    overfetch_max: usize,
    filt: &Filters<'_>,
    candidates: Option<&[usize]>,
) -> Vec<Scored> {
    dense_with_candidates_cached(
        index,
        query_emb,
        chunks,
        top_k,
        overfetch_initial,
        overfetch_max,
        filt,
        candidates,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dense_with_candidates_cached(
    index: &dyn DenseIndex,
    query_emb: &[f32],
    chunks: &Chunks,
    top_k: usize,
    overfetch_initial: usize,
    overfetch_max: usize,
    filt: &Filters<'_>,
    candidates: Option<&[usize]>,
    filtered_scope: Option<CandidateScope>,
    mut cache: Option<&mut DenseSearchCache>,
) -> Vec<Scored> {
    if top_k == 0 || index.n() == 0 {
        return Vec::new();
    }
    if !filt.has_restrictions() {
        return dense_search(index, query_emb, top_k, &mut cache)
            .into_iter()
            .map(|(idx, score)| (idx as usize, score))
            .collect();
    }
    let total = index.n();
    let mut known_survival = None;
    if let Some(candidates) = candidates {
        if candidates.is_empty() {
            return Vec::new();
        }
        // When candidates cover the full corpus the exact scan is redundant:
        // HNSW beam walk searches the same set and hits the cross-request
        // cache on repeated queries.  For dim=1024 this avoids a 5-6ms Rayon
        // parallel scan (51MB int8) under concurrent load.
        if candidates.len() >= total {
            return dense_search(index, query_emb, top_k, &mut cache)
                .into_iter()
                .map(|(idx, score)| (idx as usize, score))
                .collect();
        }
        if let Some(hits) = index.search_candidates(query_emb, candidates, top_k) {
            return hits
                .into_iter()
                .map(|(idx, score)| (idx as usize, score))
                .collect();
        }
        // Exact scoring declined (candidate set above the scan budget): one
        // filtered traversal beats restarting unfiltered searches at doubled
        // depth, especially when the filter correlates with the query's
        // neighborhood and post-filter survival collapses.
        match index.search_filtered(query_emb, candidates, top_k, filtered_scope) {
            FilteredProbe::Certified(hits) => {
                return hits
                    .into_iter()
                    .map(|(idx, score)| (idx as usize, score))
                    .collect();
            }
            FilteredProbe::Declined { passing, visited } => {
                // The walk measured survival in the query's actual
                // neighborhood — far more predictive than the declared
                // candidate ratio when the filter correlates with geometry
                // (measured: declared 40%, observed 1-2%). Floor `passing` at
                // one so a zero-survivor probe sizes the fetch to the cap in
                // one shot instead of crawling the doubling ladder.
                known_survival = Some(passing.max(1) as f64 / visited.max(1) as f64);
            }
            FilteredProbe::Unsupported => {
                // The survival rate is still known from the declared set, so
                // size the first overfetch from it instead of the blind
                // multiplier.
                known_survival = Some(candidates.len() as f64 / total as f64);
            }
        }
    }
    let initial = overfetch_initial.max(1);
    let max_mult = overfetch_max.max(initial);
    let cap = top_k.saturating_mul(max_mult).max(top_k).min(total);
    let mut fetch_k = match known_survival {
        Some(survival) => ((top_k as f64 / survival.max(f64::MIN_POSITIVE))
            * SELECTIVITY_OVERFETCH_MARGIN)
            .ceil() as usize,
        None => top_k.saturating_mul(initial),
    }
    .clamp(top_k, cap);
    let trace = std::env::var_os("RAGREP_TRACE_DENSE").is_some();
    loop {
        let started = std::time::Instant::now();
        let raw = dense_search(index, query_emb, fetch_k, &mut cache);
        let search_ms = started.elapsed().as_secs_f64() * 1e3;
        let raw_len = raw.len();
        let mut surviving = Vec::with_capacity(top_k);
        for (idx, score) in raw {
            if filt.matches(&chunks.at(idx as usize)) {
                surviving.push((idx as usize, score));
                if surviving.len() >= top_k {
                    break;
                }
            }
        }
        if trace {
            eprintln!(
                "[dense-trace] fetch_k={fetch_k} raw={raw_len} survivors={} cap={cap} search_ms={search_ms:.3}",
                surviving.len()
            );
        }
        if surviving.len() >= top_k || fetch_k >= cap {
            return surviving;
        }
        fetch_k = fetch_k.saturating_mul(2).min(cap);
    }
}

fn dense_search(
    index: &dyn DenseIndex,
    query_emb: &[f32],
    top_k: usize,
    cache: &mut Option<&mut DenseSearchCache>,
) -> Vec<(u32, f32)> {
    match cache.as_deref_mut() {
        Some(cache) => cache.search(index, query_emb, top_k),
        None => index.search(query_emb, top_k),
    }
}

pub fn bm25(
    bm25: &Bm25,
    chunks: &Chunks,
    query: &str,
    top_k: usize,
    filt: &Filters<'_>,
) -> Vec<Scored> {
    let candidates = filt.candidate_indices(chunks);
    bm25_with_candidates(bm25, chunks, query, top_k, filt, candidates.as_deref())
}

pub fn bm25_with_candidates(
    bm25: &Bm25,
    chunks: &Chunks,
    query: &str,
    top_k: usize,
    filt: &Filters<'_>,
    candidates: Option<&[usize]>,
) -> Vec<Scored> {
    bm25_with_candidates_cached(bm25, chunks, query, top_k, filt, candidates, None)
}

pub fn bm25_with_candidates_cached(
    bm25: &Bm25,
    chunks: &Chunks,
    query: &str,
    top_k: usize,
    filt: &Filters<'_>,
    candidates: Option<&[usize]>,
    candidate_scope: Option<CandidateScope>,
) -> Vec<Scored> {
    if let Some(candidates) = candidates {
        return bm25.top_scores_candidates_cached(query, candidates, top_k, candidate_scope);
    }

    let has_filter = filt.has_restrictions();
    if has_filter {
        let scores = bm25.scores_shared(query);
        return top_k_from_iter(
            scores.iter().copied().enumerate().filter(|(idx, score)| {
                *score > 0.0 && chunks.get(*idx).is_some_and(|chunk| filt.matches(&chunk))
            }),
            top_k,
        );
    }
    bm25.top_scores_shared(query, top_k).as_ref().clone()
}

pub fn bm25_from_scores(scores: &[f32], top_k: usize, candidates: Option<&[usize]>) -> Vec<Scored> {
    match candidates {
        Some(candidates) => top_k_from_iter(
            candidates.iter().copied().filter_map(|idx| {
                scores
                    .get(idx)
                    .copied()
                    .filter(|score| *score > 0.0)
                    .map(|score| (idx, score))
            }),
            top_k,
        ),
        None => top_k_from_iter(
            scores
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, score)| *score > 0.0),
            top_k,
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TopScored {
    idx: usize,
    score: f32,
}

impl Eq for TopScored {}

impl Ord for TopScored {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for TopScored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn top_k_from_iter(items: impl IntoIterator<Item = Scored>, top_k: usize) -> Vec<Scored> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut heap = BinaryHeap::with_capacity(top_k);
    for (idx, score) in items {
        if score <= 0.0 {
            continue;
        }
        let scored = TopScored { idx, score };
        if heap.len() < top_k {
            heap.push(scored);
        } else if heap.peek().is_some_and(|worst| scored < *worst) {
            heap.pop();
            heap.push(scored);
        }
    }
    let mut indexed: Vec<Scored> = heap
        .into_vec()
        .into_iter()
        .map(|scored| (scored.idx, scored.score))
        .collect();
    indexed.sort_by(scored_cmp());
    indexed
}

fn scored_cmp() -> impl Fn(&Scored, &Scored) -> Ordering + Copy {
    // Descending by score, ascending by chunk index on ties (stable pagination).
    |a: &Scored, b: &Scored| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    }
}

/// (chunk_idx, dense_score, bm25_score, rrf_score) sorted by rrf_score desc.
pub type Fused = (usize, f32, f32, f32);

const MISSING_RANK: usize = 1000;

pub fn rrf(dense_results: &[Scored], bm25_results: &[Scored], k: usize) -> Vec<Fused> {
    let kf = k as f32;
    let missing_contrib = 1.0 / (kf + MISSING_RANK as f32);

    // Sort both lists by chunk index so they can be merged in a single pass,
    // avoiding 4 HashMap + 1 HashSet allocations per query. The sort dominates
    // (O(n log n) on ~200 entries each) but eliminates hash-state setup, bucket
    // allocation, and per-entry SipHash overhead — measurably faster at 50 RPS
    // where the allocator sees many concurrent small frees.
    let mut d: Vec<(usize, usize, f32)> = dense_results
        .iter()
        .enumerate()
        .map(|(rank, &(idx, score))| (idx, rank, score))
        .collect();
    d.sort_unstable_by_key(|&(idx, _, _)| idx);

    let mut b: Vec<(usize, usize, f32)> = bm25_results
        .iter()
        .enumerate()
        .map(|(rank, &(idx, score))| (idx, rank, score))
        .collect();
    b.sort_unstable_by_key(|&(idx, _, _)| idx);

    let mut scored: Vec<Fused> = Vec::with_capacity(d.len() + b.len());
    let mut di = 0;
    let mut bi = 0;
    while di < d.len() && bi < b.len() {
        let (d_idx, d_rank, d_score) = d[di];
        let (b_idx, b_rank, b_score) = b[bi];
        match d_idx.cmp(&b_idx) {
            Ordering::Equal => {
                let rrf = 1.0 / (kf + d_rank as f32) + 1.0 / (kf + b_rank as f32);
                scored.push((d_idx, d_score, b_score, rrf));
                di += 1;
                bi += 1;
            }
            Ordering::Less => {
                scored.push((
                    d_idx,
                    d_score,
                    0.0,
                    1.0 / (kf + d_rank as f32) + missing_contrib,
                ));
                di += 1;
            }
            Ordering::Greater => {
                scored.push((
                    b_idx,
                    0.0,
                    b_score,
                    missing_contrib + 1.0 / (kf + b_rank as f32),
                ));
                bi += 1;
            }
        }
    }
    for &(idx, rank, score) in &d[di..] {
        scored.push((idx, score, 0.0, 1.0 / (kf + rank as f32) + missing_contrib));
    }
    for &(idx, rank, score) in &b[bi..] {
        scored.push((idx, 0.0, score, missing_contrib + 1.0 / (kf + rank as f32)));
    }

    scored.sort_by(|a, b| {
        b.3.partial_cmp(&a.3)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Chunk;
    use std::collections::{BTreeMap, HashSet};
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    /// Test-only dense index: returns a fixed ranked list, truncated to
    /// `top_k`. Mirrors the contract callers depend on (descending score,
    /// stable indices) without touching mmap or HNSW build paths.
    struct InMemDense {
        ranked: Vec<(u32, f32)>,
        dim_v: usize,
    }

    impl DenseIndex for InMemDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.ranked.iter().take(top_k).copied().collect()
        }
        fn search_candidates(
            &self,
            _query: &[f32],
            candidates: &[usize],
            top_k: usize,
        ) -> Option<Vec<(u32, f32)>> {
            let allowed: HashSet<usize> = candidates.iter().copied().collect();
            Some(
                self.ranked
                    .iter()
                    .filter(|(idx, _)| allowed.contains(&(*idx as usize)))
                    .take(top_k)
                    .copied()
                    .collect(),
            )
        }
        fn n(&self) -> usize {
            self.ranked.len()
        }
        fn dim(&self) -> usize {
            self.dim_v
        }
    }

    struct CountingDense {
        ranked: Vec<(u32, f32)>,
        calls: AtomicUsize,
    }

    impl DenseIndex for CountingDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.calls.fetch_add(1, AtomicOrdering::SeqCst);
            self.ranked.iter().take(top_k).copied().collect()
        }

        fn n(&self) -> usize {
            self.ranked.len()
        }

        fn dim(&self) -> usize {
            4
        }
    }

    fn stored(chunks: &[Chunk]) -> Chunks {
        Chunks::encode(chunks).unwrap()
    }

    fn chunk(idx: usize, index_id: &str) -> Chunk {
        Chunk {
            id: format!("c{idx}"),
            doc_id: format!("c{idx}"),
            content: format!("content {idx}"),
            title: format!("title {idx}"),
            index_id: index_id.into(),
            record_id: format!("c{idx}"),
            metadata: BTreeMap::new(),
            asset: None,
        }
    }

    #[test]
    fn dense_without_filter_returns_unmodified_top_k() {
        let ranked: Vec<(u32, f32)> = (0..20).map(|i| (i, 1.0 - i as f32 * 0.01)).collect();
        let index = InMemDense {
            ranked: ranked.clone(),
            dim_v: 4,
        };
        let chunks: Vec<Chunk> = (0..20).map(|i| chunk(i, "help-articles")).collect();
        let filt = Filters::default();
        let hits = dense(&index, &[0.0; 4], &stored(&chunks), 5, 10, 200, &filt);
        assert_eq!(hits.len(), 5);
        // No widening, no filter; pass-through of top 5.
        assert_eq!(
            hits.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn dense_search_cache_reuses_same_top_k() {
        let index = CountingDense {
            ranked: (0..10).map(|i| (i, 1.0 - i as f32 * 0.01)).collect(),
            calls: AtomicUsize::new(0),
        };
        let mut cache = DenseSearchCache::default();

        assert_eq!(cache.search(&index, &[0.0; 4], 3).len(), 3);
        assert_eq!(cache.search(&index, &[0.0; 4], 3).len(), 3);
        assert_eq!(index.calls.load(AtomicOrdering::SeqCst), 1);

        assert_eq!(cache.search(&index, &[0.0; 4], 5).len(), 5);
        assert_eq!(index.calls.load(AtomicOrdering::SeqCst), 2);
    }

    #[test]
    fn bm25_score_cache_reuses_same_query_scores() {
        let bm25 = Bm25::build([
            "profile verification refund",
            "password reset",
            "profile document upload",
        ]);
        let mut cache = Bm25ScoreCache::default();

        let first = cache.scores(&bm25, "profile verification");
        let second = cache.scores(&bm25, "profile verification");
        let third = cache.scores(&bm25, "password reset");

        assert!(Arc::ptr_eq(&first, &second));
        assert!(!Arc::ptr_eq(&first, &third));
        assert_eq!(
            first.as_slice(),
            bm25.scores("profile verification").as_slice()
        );
    }

    /// Declines exact candidate scoring (as HNSW does above its scan budget)
    /// and records each graph-fetch size, so tests can assert pool sizing.
    struct RejectingDense {
        ranked: Vec<(u32, f32)>,
        fetches: std::sync::Mutex<Vec<usize>>,
    }

    impl DenseIndex for RejectingDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.fetches.lock().unwrap().push(top_k);
            self.ranked.iter().take(top_k).copied().collect()
        }
        fn n(&self) -> usize {
            self.ranked.len()
        }
        fn dim(&self) -> usize {
            4
        }
    }

    /// Declines exact scoring but offers a filtered traversal, recording use.
    struct FilteredDense {
        ranked: Vec<(u32, f32)>,
        filtered_calls: AtomicUsize,
        search_calls: AtomicUsize,
    }

    impl DenseIndex for FilteredDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.search_calls.fetch_add(1, AtomicOrdering::SeqCst);
            self.ranked.iter().take(top_k).copied().collect()
        }
        fn search_filtered(
            &self,
            _query: &[f32],
            candidates: &[usize],
            top_k: usize,
            _scope: Option<CandidateScope>,
        ) -> FilteredProbe {
            self.filtered_calls.fetch_add(1, AtomicOrdering::SeqCst);
            let allowed: HashSet<usize> = candidates.iter().copied().collect();
            FilteredProbe::Certified(
                self.ranked
                    .iter()
                    .filter(|(idx, _)| allowed.contains(&(*idx as usize)))
                    .take(top_k)
                    .copied()
                    .collect(),
            )
        }
        fn n(&self) -> usize {
            self.ranked.len()
        }
        fn dim(&self) -> usize {
            4
        }
    }

    #[test]
    fn broad_candidates_use_filtered_traversal_without_overfetch() {
        let mut chunks: Vec<Chunk> = (0..100).map(|i| chunk(i, "help-videos")).collect();
        for c in chunks.iter_mut().take(50) {
            c.index_id = "help-articles".into();
        }
        let ranked: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = FilteredDense {
            ranked,
            filtered_calls: AtomicUsize::new(0),
            search_calls: AtomicUsize::new(0),
        };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let candidates: Vec<usize> = (0..50).collect();

        let hits = dense_with_candidates(
            &index,
            &[0.0; 4],
            &stored(&chunks),
            5,
            10,
            200,
            &filt,
            Some(&candidates),
        );

        assert_eq!(
            hits.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(index.filtered_calls.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(index.search_calls.load(AtomicOrdering::SeqCst), 0);
    }

    /// Declines with measured neighborhood survival, as the HNSW traversal
    /// does on budget exhaustion.
    struct DecliningDense {
        ranked: Vec<(u32, f32)>,
        passing: usize,
        visited: usize,
        fetches: std::sync::Mutex<Vec<usize>>,
    }

    impl DenseIndex for DecliningDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.fetches.lock().unwrap().push(top_k);
            self.ranked.iter().take(top_k).copied().collect()
        }
        fn search_filtered(
            &self,
            _query: &[f32],
            _candidates: &[usize],
            _top_k: usize,
            _scope: Option<CandidateScope>,
        ) -> FilteredProbe {
            FilteredProbe::Declined {
                passing: self.passing,
                visited: self.visited,
            }
        }
        fn n(&self) -> usize {
            self.ranked.len()
        }
        fn dim(&self) -> usize {
            4
        }
    }

    #[test]
    fn declined_probe_sizes_fetch_from_observed_survival() {
        // Declared survival is 50% (50 of 100 candidates), but the probe
        // observed 2% (1 passing in 50 visited). The first fetch must follow
        // the observation: ceil(5 / 0.02 * 1.5) = 375, clamped to the corpus
        // size — one search, not a doubling ladder from 15.
        let mut chunks: Vec<Chunk> = (0..100).map(|i| chunk(i, "help-videos")).collect();
        for c in chunks.iter_mut().take(50) {
            c.index_id = "help-articles".into();
        }
        let ranked: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = DecliningDense {
            ranked,
            passing: 1,
            visited: 50,
            fetches: std::sync::Mutex::new(Vec::new()),
        };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let candidates: Vec<usize> = (0..50).collect();

        let hits = dense_with_candidates(
            &index,
            &[0.0; 4],
            &stored(&chunks),
            5,
            10,
            200,
            &filt,
            Some(&candidates),
        );

        assert_eq!(hits.len(), 5);
        assert_eq!(index.fetches.lock().unwrap().as_slice(), &[100]);
    }

    #[test]
    fn rejected_broad_candidates_size_first_fetch_from_survival_rate() {
        // First 50 of 100 chunks match the filter (survival 0.5). The index
        // declines exact scoring, so the fallback should fetch
        // ceil(top_k / 0.5 * 1.5) = 15 — not top_k * overfetch_initial = 50.
        let mut chunks: Vec<Chunk> = (0..100).map(|i| chunk(i, "help-videos")).collect();
        for c in chunks.iter_mut().take(50) {
            c.index_id = "help-articles".into();
        }
        let ranked: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = RejectingDense {
            ranked,
            fetches: std::sync::Mutex::new(Vec::new()),
        };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let candidates: Vec<usize> = (0..50).collect();

        let hits = dense_with_candidates(
            &index,
            &[0.0; 4],
            &stored(&chunks),
            5,
            10,
            200,
            &filt,
            Some(&candidates),
        );

        assert_eq!(
            hits.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(index.fetches.lock().unwrap().as_slice(), &[15]);
    }

    #[test]
    fn rejected_candidates_without_known_rate_keep_blind_initial_fetch() {
        let mut chunks: Vec<Chunk> = (0..100).map(|i| chunk(i, "help-videos")).collect();
        for c in chunks.iter_mut().take(50) {
            c.index_id = "help-articles".into();
        }
        let ranked: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = RejectingDense {
            ranked,
            fetches: std::sync::Mutex::new(Vec::new()),
        };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();

        let hits =
            dense_with_candidates(&index, &[0.0; 4], &stored(&chunks), 5, 10, 200, &filt, None);

        assert_eq!(hits.len(), 5);
        assert_eq!(index.fetches.lock().unwrap().as_slice(), &[50]);
    }

    #[test]
    fn dense_widens_when_selective_filter_misses_initial_pool() {
        // 100 chunks, all `help-videos` except chunk 95 which is
        // `help-articles`. Initial pool top_k=2, overfetch_initial=2 ⇒ 4
        // candidates covering indices 0..4 — none match. Widening doubles
        // fetch_k until 95 is included.
        let mut chunks: Vec<Chunk> = (0..100).map(|i| chunk(i, "help-videos")).collect();
        chunks[95].index_id = "help-articles".into();
        let ranked: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = InMemDense { ranked, dim_v: 4 };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let hits = dense(&index, &[0.0; 4], &stored(&chunks), 1, 2, 200, &filt);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 95);
    }

    #[test]
    fn dense_uses_candidate_search_when_available() {
        let mut chunks: Vec<Chunk> = (0..100).map(|i| chunk(i, "help-videos")).collect();
        chunks[95].index_id = "help-articles".into();
        let ranked: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = InMemDense { ranked, dim_v: 4 };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let candidates = filt.candidate_indices(&stored(&chunks)).unwrap();

        let hits = dense_with_candidates(
            &index,
            &[0.0; 4],
            &stored(&chunks),
            1,
            1,
            1,
            &filt,
            Some(&candidates),
        );

        assert_eq!(hits, vec![(95, 0.905)]);
    }

    #[test]
    fn dense_stops_at_overfetch_max_when_nothing_matches() {
        // No chunk matches `help-articles`; loop must terminate at cap rather
        // than spin.
        let chunks: Vec<Chunk> = (0..50).map(|i| chunk(i, "help-videos")).collect();
        let ranked: Vec<(u32, f32)> = (0..50).map(|i| (i, 1.0 - i as f32 * 0.001)).collect();
        let index = InMemDense { ranked, dim_v: 4 };
        let filt = Filters::new(Some("help-articles"), BTreeMap::new(), None, None).unwrap();
        let hits = dense(&index, &[0.0; 4], &stored(&chunks), 1, 2, 10, &filt);
        assert!(hits.is_empty());
    }

    #[test]
    fn dense_returns_empty_for_empty_index() {
        let index = InMemDense {
            ranked: vec![],
            dim_v: 4,
        };
        let filt = Filters::default();
        let hits = dense(&index, &[0.0; 4], &Chunks::empty(), 10, 10, 200, &filt);
        assert!(hits.is_empty());
    }

    #[test]
    fn bm25_from_scores_matches_candidate_scoring() {
        let docs = ["alpha beta", "alpha", "beta", "gamma alpha beta"];
        let bm25 = Bm25::build(docs);
        let candidates = vec![0, 2, 3];
        let direct = bm25_with_candidates(
            &bm25,
            &Chunks::empty(),
            "alpha beta",
            2,
            &Filters::default(),
            Some(&candidates),
        );
        let cached = bm25_from_scores(&bm25.scores("alpha beta"), 2, Some(&candidates));

        assert_eq!(cached, direct);
    }

    #[test]
    fn bm25_from_scores_keeps_top_k_and_tie_order_without_full_score_vec() {
        let scores = vec![0.0, 0.7, 0.9, 0.9, 0.2, 0.7];

        assert_eq!(
            bm25_from_scores(&scores, 4, None),
            vec![(2, 0.9), (3, 0.9), (1, 0.7), (5, 0.7),]
        );
    }

    #[test]
    fn bm25_from_scores_keeps_top_k_inside_candidate_set() {
        let scores = vec![0.0, 0.7, 0.9, 0.9, 0.2, 0.7];

        assert_eq!(
            bm25_from_scores(&scores, 2, Some(&[5, 4, 2])),
            vec![(2, 0.9), (5, 0.7)]
        );
    }

    /// Tracks which DenseIndex method was called so the bypass can be
    /// verified: `search` (HNSW path) vs `search_candidates` (exact scan).
    struct TrackedDense {
        ranked: Vec<(u32, f32)>,
        search_calls: AtomicUsize,
        candidate_calls: AtomicUsize,
    }

    impl DenseIndex for TrackedDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.search_calls.fetch_add(1, AtomicOrdering::SeqCst);
            self.ranked.iter().take(top_k).copied().collect()
        }
        fn search_candidates(
            &self,
            _query: &[f32],
            candidates: &[usize],
            top_k: usize,
        ) -> Option<Vec<(u32, f32)>> {
            self.candidate_calls.fetch_add(1, AtomicOrdering::SeqCst);
            let allowed: HashSet<usize> = candidates.iter().copied().collect();
            Some(
                self.ranked
                    .iter()
                    .filter(|(idx, _)| allowed.contains(&(*idx as usize)))
                    .take(top_k)
                    .copied()
                    .collect(),
            )
        }
        fn n(&self) -> usize {
            self.ranked.len()
        }
        fn dim(&self) -> usize {
            4
        }
    }

    #[test]
    fn full_corpus_candidate_set_bypasses_exact_scan_to_beam_walk() {
        // Simulates the bench scenario: index=bench-quora, no metadata filter,
        // candidates == all 20 docs.  The bypass must route through search()
        // (the HNSW/cache path), not search_candidates() (Rayon exact scan).
        let ranked: Vec<(u32, f32)> = (0..20).map(|i| (i, 1.0 - i as f32 * 0.01)).collect();
        let index = TrackedDense {
            ranked,
            search_calls: AtomicUsize::new(0),
            candidate_calls: AtomicUsize::new(0),
        };
        let chunks: Vec<Chunk> = (0..20).map(|i| chunk(i, "bench-quora")).collect();
        let filt = Filters::new(Some("bench-quora"), BTreeMap::new(), None, None).unwrap();
        let candidates: Vec<usize> = (0..20).collect();

        let hits = dense_with_candidates(
            &index,
            &[0.0; 4],
            &stored(&chunks),
            5,
            10,
            200,
            &filt,
            Some(&candidates),
        );

        assert_eq!(hits.len(), 5);
        assert_eq!(
            hits.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(
            index.search_calls.load(AtomicOrdering::SeqCst),
            1,
            "should bypass to search()"
        );
        assert_eq!(
            index.candidate_calls.load(AtomicOrdering::SeqCst),
            0,
            "should not call search_candidates()"
        );
    }

    #[test]
    fn partial_candidate_set_still_uses_exact_scan() {
        // When candidates < total, the bypass must NOT fire; exact scoring
        // (search_candidates) should be called to respect the filter boundary.
        let ranked: Vec<(u32, f32)> = (0..20).map(|i| (i, 1.0 - i as f32 * 0.01)).collect();
        let index = TrackedDense {
            ranked,
            search_calls: AtomicUsize::new(0),
            candidate_calls: AtomicUsize::new(0),
        };
        let mut chunks: Vec<Chunk> = (0..20).map(|i| chunk(i, "other")).collect();
        for c in chunks.iter_mut().take(10) {
            c.index_id = "bench-quora".into();
        }
        let filt = Filters::new(Some("bench-quora"), BTreeMap::new(), None, None).unwrap();
        let candidates: Vec<usize> = (0..10).collect(); // 10 of 20

        let hits = dense_with_candidates(
            &index,
            &[0.0; 4],
            &stored(&chunks),
            5,
            10,
            200,
            &filt,
            Some(&candidates),
        );

        assert_eq!(hits.len(), 5);
        assert_eq!(
            index.candidate_calls.load(AtomicOrdering::SeqCst),
            1,
            "should use search_candidates()"
        );
        assert_eq!(
            index.search_calls.load(AtomicOrdering::SeqCst),
            0,
            "should not bypass"
        );
    }
}
