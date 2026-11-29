//! Dense-vector index trait.
//!
//! The runtime holds `Box<dyn DenseIndex + Send + Sync>` so a future HNSW (or
//! other ANN) implementation can be swapped in without touching `query::` or
//! `serve::`. Today's only concrete impl is `index::flat::Flat` (brute-force
//! IP scan over mmapped f32 rows).
//!
use std::sync::Arc;

use moka::sync::Cache;

pub const DEFAULT_SEARCH_CACHE_CAPACITY: usize = 1024;
pub const ENV_SEARCH_CACHE_CAPACITY: &str = "RAGREP_DENSE_SEARCH_CACHE_SIZE";

/// Outcome of a filtered graph traversal over a declared candidate set.
#[derive(Debug, Clone, PartialEq)]
pub enum FilteredProbe {
    /// The index has no filtered traversal.
    Unsupported,
    /// Natural beam termination: the hits carry the standard HNSW guarantee.
    Certified(Vec<(u32, f32)>),
    /// The visit budget cut the walk short — the found set carries no top-k
    /// guarantee, but the walk measured the filter's effective survival near
    /// the query: `passing` candidate hits out of `visited` scored nodes.
    /// Callers use it to size their overfetch fallback.
    Declined { passing: usize, visited: usize },
}

pub trait DenseIndex: Send + Sync {
    /// Top-K nearest by inner product. Returns `(chunk_index, score)` sorted
    /// by descending score.
    fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)>;

    /// Top-K nearest restricted to known-eligible chunk indices. Implementers
    /// return `None` when they cannot search an arbitrary candidate set exactly.
    fn search_candidates(
        &self,
        _query: &[f32],
        _candidates: &[usize],
        _top_k: usize,
    ) -> Option<Vec<(u32, f32)>> {
        None
    }

    /// Filtered traversal for candidate sets too broad for exact scoring.
    /// `Certified` may hold fewer than `top_k` hits when eligible rows are
    /// genuinely scarce near the query. `scope` is the candidate set's
    /// runtime-local identity (same contract as BM25's top-k cache): caching
    /// layers may key probe outcomes on it; `None` disables that reuse.
    fn search_filtered(
        &self,
        _query: &[f32],
        _candidates: &[usize],
        _top_k: usize,
        _scope: Option<crate::index::bm25::CandidateScope>,
    ) -> FilteredProbe {
        FilteredProbe::Unsupported
    }

    /// The stored f32 row of chunk `i`, when the backend keeps one readable.
    fn vector(&self, _i: usize) -> Option<&[f32]> {
        None
    }

    /// Number of vectors in the index.
    fn n(&self) -> usize;

    /// Vector dimension.
    fn dim(&self) -> usize;
}

pub fn with_search_cache(inner: Box<dyn DenseIndex>) -> Box<dyn DenseIndex> {
    let capacity = std::env::var(ENV_SEARCH_CACHE_CAPACITY)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_SEARCH_CACHE_CAPACITY);
    if capacity == 0 {
        return inner;
    }
    Box::new(CachedDenseIndex::new(inner, capacity))
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct SearchKey {
    top_k: usize,
    query: Vec<u32>,
}

impl SearchKey {
    fn new(query: &[f32], top_k: usize) -> Self {
        Self {
            top_k,
            query: query.iter().map(|value| value.to_bits()).collect(),
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct FilteredKey {
    top_k: usize,
    scope: crate::index::bm25::CandidateScope,
    query: Vec<u32>,
}

struct CachedDenseIndex {
    inner: Box<dyn DenseIndex>,
    cache: Cache<SearchKey, Arc<Vec<(u32, f32)>>>,
    filtered_cache: Cache<FilteredKey, FilteredProbe>,
}

impl CachedDenseIndex {
    fn new(inner: Box<dyn DenseIndex>, capacity: usize) -> Self {
        Self {
            inner,
            cache: Cache::builder().max_capacity(capacity as u64).build(),
            filtered_cache: Cache::builder().max_capacity(capacity as u64).build(),
        }
    }
}

impl DenseIndex for CachedDenseIndex {
    fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        let key = SearchKey::new(query, top_k);
        let hits = self
            .cache
            .get_with(key, || Arc::new(self.inner.search(query, top_k)));
        hits.as_ref().clone()
    }

    fn search_candidates(
        &self,
        query: &[f32],
        candidates: &[usize],
        top_k: usize,
    ) -> Option<Vec<(u32, f32)>> {
        self.inner.search_candidates(query, candidates, top_k)
    }

    fn search_filtered(
        &self,
        query: &[f32],
        candidates: &[usize],
        top_k: usize,
        scope: Option<crate::index::bm25::CandidateScope>,
    ) -> FilteredProbe {
        // Probe outcomes are cacheable only when the caller identifies the
        // candidate set; without a scope the key would serve one filter's
        // hits to another.
        let Some(scope) = scope else {
            return self.inner.search_filtered(query, candidates, top_k, None);
        };
        let key = FilteredKey {
            top_k,
            scope,
            query: query.iter().map(|value| value.to_bits()).collect(),
        };
        self.filtered_cache.get_with(key, || {
            self.inner
                .search_filtered(query, candidates, top_k, Some(scope))
        })
    }

    fn vector(&self, i: usize) -> Option<&[f32]> {
        self.inner.vector(i)
    }

    fn n(&self) -> usize {
        self.inner.n()
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }
}

impl DenseIndex for crate::index::flat::Flat {
    fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        crate::index::flat::Flat::search(self, query, top_k)
    }

    fn search_candidates(
        &self,
        query: &[f32],
        candidates: &[usize],
        top_k: usize,
    ) -> Option<Vec<(u32, f32)>> {
        Some(crate::index::flat::Flat::search_candidates(
            self, query, candidates, top_k,
        ))
    }

    fn vector(&self, i: usize) -> Option<&[f32]> {
        Some(crate::index::flat::Flat::row(self, i))
    }

    fn n(&self) -> usize {
        self.n
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingDense {
        calls: Arc<AtomicUsize>,
    }

    impl DenseIndex for CountingDense {
        fn search(&self, _query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            (0..top_k as u32).map(|idx| (idx, 1.0)).collect()
        }

        fn n(&self) -> usize {
            10
        }

        fn dim(&self) -> usize {
            2
        }
    }

    #[test]
    fn cached_search_reuses_same_query_and_top_k() {
        let calls = Arc::new(AtomicUsize::new(0));
        let index = CachedDenseIndex::new(
            Box::new(CountingDense {
                calls: Arc::clone(&calls),
            }),
            8,
        );

        assert_eq!(index.search(&[1.0, 0.0], 3).len(), 3);
        assert_eq!(index.search(&[1.0, 0.0], 3).len(), 3);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cached_search_keys_top_k_separately() {
        let calls = Arc::new(AtomicUsize::new(0));
        let index = CachedDenseIndex::new(
            Box::new(CountingDense {
                calls: Arc::clone(&calls),
            }),
            8,
        );

        assert_eq!(index.search(&[1.0, 0.0], 3).len(), 3);
        assert_eq!(index.search(&[1.0, 0.0], 4).len(), 4);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    struct CountingFiltered {
        calls: Arc<AtomicUsize>,
    }

    impl DenseIndex for CountingFiltered {
        fn search(&self, _query: &[f32], _top_k: usize) -> Vec<(u32, f32)> {
            Vec::new()
        }
        fn search_filtered(
            &self,
            _query: &[f32],
            _candidates: &[usize],
            _top_k: usize,
            _scope: Option<crate::index::bm25::CandidateScope>,
        ) -> FilteredProbe {
            self.calls.fetch_add(1, Ordering::SeqCst);
            FilteredProbe::Declined {
                passing: 1,
                visited: 10,
            }
        }
        fn n(&self) -> usize {
            10
        }
        fn dim(&self) -> usize {
            2
        }
    }

    #[test]
    fn filtered_probe_caches_by_scope_and_skips_without_one() {
        let calls = Arc::new(AtomicUsize::new(0));
        let index = CachedDenseIndex::new(
            Box::new(CountingFiltered {
                calls: Arc::clone(&calls),
            }),
            8,
        );
        let scope = crate::index::bm25::CandidateScope { id: 7, len: 3 };

        let first = index.search_filtered(&[1.0, 0.0], &[0, 1, 2], 5, Some(scope));
        let second = index.search_filtered(&[1.0, 0.0], &[0, 1, 2], 5, Some(scope));
        assert_eq!(first, second);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        index.search_filtered(
            &[1.0, 0.0],
            &[0, 1, 2],
            5,
            Some(crate::index::bm25::CandidateScope { id: 8, len: 3 }),
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        index.search_filtered(&[1.0, 0.0], &[0, 1, 2], 5, None);
        index.search_filtered(&[1.0, 0.0], &[0, 1, 2], 5, None);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
    }
}
