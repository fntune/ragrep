//! Bounded, disk-persisted cache of per-query embedding vectors with
//! single-flight coalescing.
//!
//! A fresh query's latency is dominated by the embedder's HTTP round-trip, so
//! reusing the embedding of a repeated question is the cheapest latency win.
//! Backed by `moka` (TinyLFU eviction + built-in request coalescing):
//!
//! - **Normalized keys.** The key is `sha256(normalize(query))` — lowercased,
//!   whitespace-collapsed, trailing punctuation stripped — so trivially
//!   reworded repeats ("How do I upload?" vs "how do i upload") share an
//!   entry. The stored vector is whichever phrasing was embedded first; for a
//!   retrieval embedder those are semantically interchangeable.
//! - **Single-flight.** [`QueryCache::get_or_compute`] runs the embedder at most
//!   once per key even under concurrent identical misses — the first caller
//!   computes, the rest wait and share the result. A *failed* compute is not
//!   cached, so a transient embedder error doesn't poison the key.
//! - **Persistence.** When constructed with an index dir, the warm set loads
//!   from and flushes to `<index_dir>/query_cache/{provider}--{model}--{dim}--{native|tile<d>}--i{identity}.bin` (the
//!   shared cache binary format), so it survives pod restarts and deploys
//!   instead of cold-starting an embed storm. The file name is keyed by
//!   provider+model, so an embedder swap reads a different file (free
//!   invalidation). Flush is periodic + on graceful shutdown (see
//!   `ragrep serve`), plus a best-effort `Drop` flush.
//!
//! A miss falls back to the embedder, so the cache is correctness-neutral:
//! bounded capacity with TinyLFU eviction, and best-effort disk I/O (load and
//! flush failures are logged, never fatal).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use moka::sync::Cache;

use super::{
    cache::{self, Hash},
    gemini::SendRefused,
};
use crate::index::manifest::EmbedderManifest;

pub const DEFAULT_CAPACITY: usize = 1024;
pub const ENV_CAPACITY: &str = "RAGREP_QUERY_CACHE_SIZE";

/// Where a returned embedding came from, so the caller can record a metric
/// without the cache owning the metric taxonomy. `Computed` means this caller
/// actually ran the embedder; `Coalesced` means it shared an in-flight
/// computation started by a concurrent caller (single-flight), so it did *not*
/// hit the embedder. Counting only `Computed` reflects real embed calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Hit,
    Computed,
    Coalesced,
}

#[derive(Debug)]
pub struct QueryCache {
    /// Vector length, for the on-disk format. Unused when not persisting.
    dim: usize,
    /// `Some` enables disk persistence; `None` is in-process only.
    path: Option<PathBuf>,
    /// `None` disables caching entirely (`capacity == 0`).
    cache: Option<Cache<Hash, Arc<Vec<f32>>>>,
}

/// Lowercase, collapse internal whitespace, strip trailing punctuation.
fn normalize(query: &str) -> String {
    let lowered = query.to_lowercase();
    let collapsed = lowered.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .trim_end_matches(['?', '!', '.', ','])
        .trim()
        .to_string()
}

fn key(query: &str) -> Hash {
    cache::hash(&normalize(query))
}

impl QueryCache {
    /// In-process only (no persistence). A capacity of 0 disables the cache.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::new(capacity, None, 0)
    }

    /// Capacity from `RAGREP_QUERY_CACHE_SIZE` (default [`DEFAULT_CAPACITY`]),
    /// persisting under `index_dir` keyed by the embedder identity. Loads any
    /// existing file (best-effort: a corrupt or dim-mismatched file is ignored).
    pub fn from_env(index_dir: &std::path::Path, embedder: &EmbedderManifest) -> Self {
        let dim = embedder.dim as usize;
        let capacity = std::env::var(ENV_CAPACITY)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_CAPACITY);
        if let Err(err) = cache::remove_legacy_query_caches(index_dir, embedder) {
            tracing::warn!(target: "ragrep::embed", "query cache cleanup: {err:#}");
        }
        let path = (capacity > 0).then(|| cache::query_cache_path(index_dir, embedder));
        Self::new(capacity, path, dim)
    }

    fn new(capacity: usize, path: Option<PathBuf>, dim: usize) -> Self {
        if capacity == 0 {
            return Self {
                dim,
                path: None,
                cache: None,
            };
        }
        let cache: Cache<Hash, Arc<Vec<f32>>> =
            Cache::builder().max_capacity(capacity as u64).build();
        if let Some(p) = &path {
            match cache::read_entries(p, dim) {
                Ok(entries) if !entries.is_empty() => {
                    let n = entries.len();
                    for (k, v) in entries {
                        cache.insert(k, Arc::new(v));
                    }
                    cache.run_pending_tasks();
                    tracing::info!(target: "ragrep::embed", "query cache: loaded {n} entries");
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(target: "ragrep::embed", "query cache load failed ({}): {e:#}", p.display());
                }
            }
        }
        Self {
            dim,
            path,
            cache: Some(cache),
        }
    }

    /// `None` when missing or when the cache is disabled (`capacity == 0`).
    pub fn get(&self, query: &str) -> Option<Vec<f32>> {
        let cache = self.cache.as_ref()?;
        cache.get(&key(query)).map(|v| v.as_ref().clone())
    }

    /// Return the cached embedding for `query`, or compute it via `compute` and
    /// cache the result. Under concurrent identical misses `compute` runs at
    /// most once (moka coalesces); the others wait and share its result. A
    /// failed `compute` is not cached and propagates to all waiters. When the
    /// cache is disabled, `compute` runs every call.
    pub fn get_or_compute(
        &self,
        query: &str,
        compute: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<(Vec<f32>, Source)> {
        let Some(cache) = self.cache.as_ref() else {
            return Ok((compute()?, Source::Computed));
        };
        let k = key(query);
        if let Some(hit) = cache.get(&k) {
            return Ok((hit.as_ref().clone(), Source::Hit));
        }
        // `ran` flips true only in the caller that actually executes `compute`.
        // Concurrent callers for the same key wait on that one (moka
        // single-flight) and leave `ran` false → `Coalesced`.
        let mut ran = false;
        let arc = cache
            .try_get_with(k, || {
                ran = true;
                compute().map(Arc::new)
            })
            .map_err(query_error)?;
        let source = if ran {
            Source::Computed
        } else {
            Source::Coalesced
        };
        Ok((arc.as_ref().clone(), source))
    }

    /// Best-effort snapshot to disk (no-op when not persisting). Called
    /// periodically and on graceful shutdown so the warm set survives restarts.
    pub fn flush(&self) {
        let (Some(cache), Some(path)) = (self.cache.as_ref(), self.path.as_ref()) else {
            return;
        };
        let entries: HashMap<Hash, Vec<f32>> = cache
            .iter()
            .map(|(k, v)| (*k, v.as_ref().clone()))
            .collect();
        if let Err(e) = cache::write_entries(path, self.dim, &entries) {
            tracing::warn!(target: "ragrep::embed", "query cache flush failed: {e:#}");
        }
    }

    pub fn len(&self) -> usize {
        match &self.cache {
            Some(c) => {
                c.run_pending_tasks();
                c.entry_count() as usize
            }
            None => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn query_error(error: Arc<anyhow::Error>) -> anyhow::Error {
    let error = match Arc::try_unwrap(error) {
        Ok(error) => return error,
        Err(shared) => shared,
    };
    let Some(refusal) = error.downcast_ref::<SendRefused>() else {
        return anyhow::anyhow!("{error}");
    };
    let context: Vec<_> = error
        .chain()
        .take_while(|cause| !cause.is::<SendRefused>())
        .map(ToString::to_string)
        .collect();
    context
        .into_iter()
        .rev()
        .fold(anyhow::Error::new(refusal.clone()), anyhow::Error::context)
}

impl Drop for QueryCache {
    fn drop(&mut self) {
        if self.path.is_some() {
            self.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn voyage(dim: usize) -> EmbedderManifest {
        EmbedderManifest::new("voyage", "voyage-code-3", dim)
    }

    fn seed(c: &QueryCache, query: &str, vec: Vec<f32>) {
        let (got, _) = c.get_or_compute(query, || Ok(vec.clone())).unwrap();
        assert_eq!(got, vec);
    }

    #[test]
    fn compute_then_get_roundtrips() {
        let c = QueryCache::with_capacity(4);
        assert!(c.is_empty());
        let (v, src) = c
            .get_or_compute("profile limits", || Ok(vec![1.0, 2.0]))
            .unwrap();
        assert_eq!(v, vec![1.0, 2.0]);
        assert_eq!(src, Source::Computed);
        // Second call is a hit served from cache, not recomputed.
        let (v2, src2) = c
            .get_or_compute("profile limits", || panic!("must not recompute"))
            .unwrap();
        assert_eq!(v2, vec![1.0, 2.0]);
        assert_eq!(src2, Source::Hit);
        assert_eq!(c.get("profile limits").unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn normalization_collapses_case_whitespace_and_trailing_punct() {
        let c = QueryCache::with_capacity(4);
        seed(&c, "How do I  upload?", vec![1.0, 2.0]);
        // Same after lowercasing, whitespace-collapsing, trailing-? stripping.
        assert_eq!(c.get("how do i upload").unwrap(), vec![1.0, 2.0]);
        assert_eq!(c.get("  HOW   DO I UPLOAD!!  ").unwrap(), vec![1.0, 2.0]);
        // A genuinely different query does not collide.
        assert!(c.get("how do i invoice").is_none());
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn evicts_when_over_capacity() {
        let c = QueryCache::with_capacity(2);
        for i in 0..10 {
            seed(&c, &format!("q{i}"), vec![i as f32]);
        }
        // TinyLFU keeps the cache bounded at the configured capacity.
        assert!(c.len() <= 2, "expected <= 2 entries, got {}", c.len());
    }

    #[test]
    fn capacity_zero_disables() {
        let c = QueryCache::with_capacity(0);
        let (v, src) = c.get_or_compute("a", || Ok(vec![1.0])).unwrap();
        assert_eq!(v, vec![1.0]); // computed every time, nothing stored
        assert_eq!(src, Source::Computed);
        assert!(c.get("a").is_none());
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn failed_compute_is_not_cached() {
        let c = QueryCache::with_capacity(4);
        assert!(c
            .get_or_compute("x", || Err(anyhow::anyhow!("boom")))
            .is_err());
        // The failed key is absent; a later success populates it.
        assert!(c.get("x").is_none());
        seed(&c, "x", vec![9.0]);
        assert_eq!(c.get("x").unwrap(), vec![9.0]);
    }

    #[test]
    fn concurrent_queries_share_a_typed_send_refusal() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Barrier,
        };
        use std::time::Duration;

        let cache = QueryCache::with_capacity(4);
        let start = Barrier::new(4);
        let calls = AtomicUsize::new(0);
        let errors = std::thread::scope(|scope| {
            let callers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        cache
                            .get_or_compute("same query", || {
                                calls.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(Duration::from_millis(100));
                                Err(crate::embed::gemini::test_refusal().context("checked query"))
                            })
                            .unwrap_err()
                    })
                })
                .collect();
            callers
                .into_iter()
                .map(|caller| caller.join().unwrap())
                .collect::<Vec<_>>()
        });

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        for error in errors {
            assert!(error.is::<crate::embed::gemini::SendRefused>(), "{error:#}");
            assert!(format!("{error:#}").contains("checked query"));
            assert!(error
                .chain()
                .any(|cause| cause.to_string() == "test authorization refused"));
        }
        assert!(cache.is_empty());
    }

    #[test]
    fn persists_and_reloads_across_instances() {
        let dir = tempdir().unwrap();
        {
            let c = QueryCache::from_env(dir.path(), &voyage(2));
            seed(&c, "How do I upload?", vec![1.0, 2.0]);
            c.flush(); // explicit (drop would also flush)
        }
        // A fresh instance over the same dir/provider/model loads the entry,
        // and normalization still applies to lookups.
        let c2 = QueryCache::from_env(dir.path(), &voyage(2));
        assert_eq!(c2.len(), 1);
        assert_eq!(c2.get("how do i upload").unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn query_cache_file_of_the_previous_identity_is_ignored_and_removed() {
        let dir = tempdir().unwrap();
        let identity = voyage(2);
        let legacy = cache::legacy_query_cache_paths(dir.path(), &identity);
        for path in &legacy {
            cache::write_entries(path, 2, &HashMap::from([(key("q"), vec![1.0, 2.0])])).unwrap();
        }

        let c = QueryCache::from_env(dir.path(), &identity);

        assert!(c.get("q").is_none());
        assert!(legacy.iter().all(|path| !path.exists()));
    }

    #[test]
    fn tiled_and_native_embedders_of_one_model_and_length_use_separate_files() {
        let dir = tempdir().unwrap();
        let native = voyage(2);
        let tiled = EmbedderManifest {
            tiled_from: Some(1),
            ..voyage(2)
        };
        {
            let c = QueryCache::from_env(dir.path(), &tiled);
            seed(&c, "q", vec![1.0, 1.0]);
        }

        assert!(QueryCache::from_env(dir.path(), &native).get("q").is_none());
        assert!(QueryCache::from_env(dir.path(), &tiled).get("q").is_some());
    }

    #[test]
    fn reload_with_different_dim_starts_empty() {
        let dir = tempdir().unwrap();
        {
            let c = QueryCache::from_env(dir.path(), &voyage(2));
            seed(&c, "q", vec![1.0, 2.0]);
            c.flush();
        }
        // Same provider/model but a different dim (embedder changed) → the
        // stale file is ignored, not a hard failure.
        let c2 = QueryCache::from_env(dir.path(), &voyage(4));
        assert_eq!(c2.len(), 0);
    }

    #[test]
    fn drop_flushes_pending_entries() {
        let dir = tempdir().unwrap();
        {
            let c = QueryCache::from_env(dir.path(), &voyage(1));
            seed(&c, "only one", vec![9.0]); // flush via Drop
        }
        let c2 = QueryCache::from_env(dir.path(), &voyage(1));
        assert_eq!(c2.get("only one").unwrap(), vec![9.0]);
    }
}
