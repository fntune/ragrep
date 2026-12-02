#![doc = include_str!("../README.md")]

pub mod config;
pub mod embed;
pub mod http;
pub mod index;
pub mod ingest;
pub mod metrics;
pub mod models;
pub mod query;
pub mod runtime;
pub mod search;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};

use crate::config::Config;
use crate::embed::query_cache::QueryCache;
use crate::embed::Embedder;
use crate::http::breaker::BreakerState;
use crate::index::{manifest, store};
use crate::ingest::pipeline::{self, Progress};
use crate::ingest::plugin::IndexRegistry;
use crate::ingest::Source;
use crate::models::{ChunkVector, IngestStats, Vectors};

pub struct Engine {
    cfg: Config,
    /// Named-index registry resolved from `cfg.indexes` at startup. Resolves
    /// `index_id` → connector for every record/search request.
    registry: IndexRegistry,
    runtime: RwLock<Arc<runtime::State>>,
    /// `None` for a keyword-only engine: publishes write no vectors and
    /// semantic or hybrid queries run as lexical.
    embedder: Option<Box<dyn Embedder>>,
    /// Hot-tail cache of query embeddings keyed by `(provider, model, query)`.
    /// Sized via `RAGREP_QUERY_CACHE_SIZE` (default 1024). Capacity-zero
    /// disables the cache entirely.
    query_cache: QueryCache,
    /// Per-server circuit breaker for the query embedder. When the provider is
    /// failing, query embeds fail fast to BM25 (see `embed_query`) instead of
    /// each paying the full timeout and exhausting the blocking pool.
    breaker: embed::breaker::CircuitBreaker,
    /// Per-server circuit breaker for the reranker. When the rerank provider is
    /// failing, hybrid search skips the call and degrades to RRF order instead
    /// of burning the retry budget on a blocking thread (see `query::rerank`).
    rerank_breaker: query::rerank::breaker::CircuitBreaker,
    /// Serializes the read-CURRENT → load → swap sequence in `reload` with
    /// the write → swap sequences of `publish` and `activate`, so none of them
    /// installs an older generation over another's. Taken before the publish
    /// flock. Not a publish flock itself (macOS flock re-enters within the
    /// same process, causing self-deadlock with the Shared lock that
    /// load_runtime_with_options acquires).
    reload_mutex: Mutex<()>,
}

impl Engine {
    /// Build an engine around a caller-supplied embedder, loading the active
    /// generation from `cfg.index_dir`. Publishes embed with this embedder;
    /// with `None` they write keyword-only generations.
    pub fn open(cfg: Config, embedder: Option<Box<dyn Embedder>>) -> Result<Self> {
        let registry = IndexRegistry::from_config(&cfg.indexes)?;
        let runtime = runtime::State::load_or_empty(&cfg, embedder.as_deref())?;
        let query_cache = match &embedder {
            Some(embedder) => QueryCache::from_env(
                &cfg.index_dir(),
                &manifest::EmbedderManifest::from(embedder.as_ref()),
            ),
            None => QueryCache::with_capacity(0),
        };
        Ok(Self {
            cfg,
            registry,
            runtime: RwLock::new(Arc::new(runtime)),
            embedder,
            query_cache,
            breaker: embed::breaker::from_env(),
            rerank_breaker: query::rerank::breaker::from_env(),
            reload_mutex: Mutex::new(()),
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn registry(&self) -> &IndexRegistry {
        &self.registry
    }

    pub fn embedder(&self) -> Option<&dyn Embedder> {
        self.embedder.as_deref()
    }

    pub fn query_cache(&self) -> &QueryCache {
        &self.query_cache
    }

    pub fn embed_breaker_state(&self) -> BreakerState {
        self.breaker.state()
    }

    pub fn rerank_breaker_state(&self) -> BreakerState {
        self.rerank_breaker.state()
    }

    /// Clone the active runtime `Arc` under a single read lock. The returned
    /// snapshot is a consistent view: a concurrent `reload` swaps the lock's
    /// `Arc` for a fresh one, so an in-flight request keeps reading the
    /// generation it captured (no read guard is held across embed/retrieval).
    pub fn runtime(&self) -> Result<Arc<runtime::State>> {
        self.runtime
            .read()
            .map(|guard| Arc::clone(&guard))
            .map_err(|_| anyhow!("runtime index lock poisoned"))
    }

    pub fn summary(&self) -> Result<runtime::Summary> {
        Ok(self.runtime()?.summary())
    }

    /// Run a search against the active generation. `allow` restricts it to
    /// those index ids; `None` leaves it unrestricted.
    pub fn search(&self, q: &search::Query, allow: Option<&[String]>) -> Result<search::Output> {
        let runtime = metrics::timed_stage(&q.mode, "runtime", || self.runtime())?;
        search::execute(self, &mut search::Context::new(runtime), q, allow)
    }

    /// The chunk vectors of `record_ids` in the active generation, in request
    /// order and chunk order. Records without vectors are absent; a record id
    /// present in several indexes yields one entry per index.
    pub fn vectors(&self, record_ids: &[&str]) -> Result<Vec<Vectors>> {
        let runtime = self.runtime()?;
        let Some(dense) = runtime.dense.as_deref() else {
            return Ok(Vec::new());
        };
        let mut order: HashMap<&str, usize> = HashMap::new();
        for id in record_ids {
            let next = order.len();
            order.entry(id).or_insert(next);
        }
        let mut found: BTreeMap<(usize, &str, &str), Vec<ChunkVector>> = BTreeMap::new();
        for (i, chunk) in runtime.chunks.iter().enumerate() {
            let Some(&position) = order.get(chunk.record_id) else {
                continue;
            };
            let vector = dense
                .vector(i)
                .ok_or_else(|| anyhow!("dense index does not expose stored vectors"))?;
            found
                .entry((position, chunk.index_id, chunk.record_id))
                .or_default()
                .push(ChunkVector {
                    chunk_id: chunk.id.to_string(),
                    vector: vector.to_vec(),
                });
        }
        Ok(found
            .into_iter()
            .map(|((_, index_id, record_id), chunks)| Vectors {
                index_id: index_id.to_string(),
                record_id: record_id.to_string(),
                chunks,
            })
            .collect())
    }

    /// Read one index from `source` and write a new generation. The served
    /// runtime is unchanged until [`Self::reload`].
    pub fn ingest(
        &self,
        index_id: &str,
        source: &dyn Source,
        progress: &dyn Fn(Progress),
    ) -> Result<IngestStats> {
        Ok(self.write(index_id, source, None, progress)?.stats)
    }

    /// Read one index from `source`, write a new generation that carries
    /// `mark`, and serve it from the BM25 the publish built and the mapping
    /// of the chunk file it wrote, with no second hash pass over that file.
    pub fn publish(
        &self,
        index_id: &str,
        source: &dyn Source,
        mark: Option<String>,
        progress: &dyn Fn(Progress),
    ) -> Result<runtime::Summary> {
        // Held from the write to the swap, so a concurrent reload or activate
        // cannot install an older generation over this one.
        let _reload = self
            .reload_mutex
            .lock()
            .map_err(|_| anyhow!("reload lock poisoned"))?;
        let next = match self.write(index_id, source, mark, progress)?.written {
            Some(pipeline::Written {
                bm25,
                manifest,
                lock,
            }) => {
                let index = lock.runtime(bm25, manifest, runtime::options(&self.cfg))?;
                drop(lock);
                runtime::State::from_index(index, &self.cfg.indexes)
            }
            None => runtime::State::empty(),
        };
        let summary = next.summary();
        let previous = std::mem::replace(
            &mut *self
                .runtime
                .write()
                .map_err(|_| anyhow!("runtime index lock poisoned"))?,
            Arc::new(next),
        );
        drop(previous);
        metrics::record_runtime_reload();
        Ok(summary)
    }

    /// The mark of the served generation, as given to [`Self::publish`].
    pub fn mark(&self) -> Result<Option<String>> {
        Ok(self
            .runtime()?
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.mark.clone()))
    }

    fn write(
        &self,
        index_id: &str,
        source: &dyn Source,
        mark: Option<String>,
        progress: &dyn Fn(Progress),
    ) -> Result<pipeline::Output> {
        pipeline::run(
            pipeline::Input {
                cfg: &self.cfg,
                registry: &self.registry,
                embedder: self.embedder.as_deref(),
                source,
                index: Some(index_id),
                force: false,
                mark,
            },
            progress,
        )
    }

    /// Re-read the active generation from `cfg.index_dir` and swap it in.
    /// Invoked after a local ingest publishes a new generation (the record-write
    /// flow, a SIGHUP, or the reload endpoint). Returns the new runtime summary.
    pub fn reload(&self) -> Result<runtime::Summary> {
        // Serialize the read-CURRENT → load → swap sequence with publish and
        // activate. Without this, a concurrent activate can write a new
        // CURRENT and swap the runtime between our read and our swap, leaving
        // us to overwrite it with a stale generation.
        // flock re-enters on macOS (same process, same file, different FD →
        // blocks), so we use an in-process Mutex instead of the publish flock
        // here.
        let _reload = self
            .reload_mutex
            .lock()
            .map_err(|_| anyhow!("reload lock poisoned"))?;
        // Skip the full chunks/bm25/embeddings re-deserialize when this node is
        // already serving the on-disk CURRENT generation. Generations are
        // immutable (content-addressed + sha256-verified at load), so a matching
        // id means the in-memory view is already current — this elides a no-op
        // reload (a spurious SIGHUP, or a reload with no new publish). A corrupt
        // CURRENT pointer still surfaces here, since `read_current` validates it.
        let on_disk = manifest::read_current(&self.cfg.index_dir())?;
        let current = self.summary()?;
        if on_disk == current.generation {
            return Ok(current);
        }
        let next = runtime::State::load_or_empty(&self.cfg, self.embedder.as_deref())?;
        let summary = next.summary();
        *self
            .runtime
            .write()
            .map_err(|_| anyhow!("runtime index lock poisoned"))? = Arc::new(next);
        metrics::record_runtime_reload();
        Ok(summary)
    }

    /// Switch the active generation to a previously-published, retained one
    /// (the dashboard "activate" action). Unlike a fresh ingest, `id` names an
    /// EXISTING generation: it is fully loaded + verified and `CURRENT` is
    /// committed only on success, all under the publish lock
    /// ([`store::PublishGuard::activate`]), so a corrupt generation can never
    /// poison the pointer or race an ingest. The verified runtime is swapped in
    /// without a second disk read.
    pub fn activate(&self, id: &str) -> Result<runtime::Summary> {
        // The same order as `publish`: reload mutex, then publish lock, both
        // held from the `CURRENT` write to the swap. A publish that finishes
        // between the two would otherwise be replaced in memory by this
        // older generation while disk points at the publish.
        let _reload = self
            .reload_mutex
            .lock()
            .map_err(|_| anyhow!("reload lock poisoned"))?;
        let guard = store::lock_publish(&self.cfg.index_dir())?;
        let runtime = guard.activate_with_options(
            id,
            self.embedder
                .as_deref()
                .map(manifest::EmbedderManifest::from)
                .as_ref(),
            runtime::options(&self.cfg),
        )?;
        let next = runtime::State::from_index(runtime, &self.cfg.indexes);
        let summary = next.summary();
        *self
            .runtime
            .write()
            .map_err(|_| anyhow!("runtime index lock poisoned"))? = Arc::new(next);
        metrics::record_runtime_reload();
        Ok(summary)
    }

    /// Embed a query for the served-search path, with a cache and a circuit
    /// breaker in front of the provider. Cache-key includes provider+model so
    /// embedder swaps invalidate cleanly.
    ///
    /// Order is deliberate: a warm cache hit needs no call and serves even when
    /// the breaker is open; otherwise an open breaker fails fast (returns `Err`,
    /// which the caller degrades to BM25) without issuing the call — this is
    /// what protects the blocking-thread pool during a provider outage. On a
    /// miss the single-flight closure runs the embedder once, reporting the
    /// outcome to the breaker and tracking in-flight + timeout metrics.
    pub fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        use crate::embed::query_cache::Source;

        let Some(embedder) = self.embedder.as_deref() else {
            bail!("engine has no embedder");
        };

        // Warm hit: no provider call, so it must serve even with the breaker
        // open (e.g. a popular question during an outage).
        if let Some(v) = self.query_cache.get(query) {
            metrics::record_embed_query("hit");
            return Ok(v);
        }

        let Some(admission) = self.breaker.admit() else {
            metrics::record_embed_query("breaker_open");
            metrics::set_embed_breaker_state(self.breaker.state());
            return Err(anyhow!("embed circuit open"));
        };

        // Disjoint borrow: the single-flight closure touches the embedder and
        // `self.breaker` while `get_or_compute` borrows `self.query_cache`.
        let breaker = &self.breaker;
        let mut computed = false;
        let compute = || {
            computed = true;
            let started = Instant::now();
            metrics::inc_embed_inflight();
            let result = embedder.embed_query(query);
            metrics::dec_embed_inflight();
            match &result {
                Ok(_) => {
                    metrics::observe_embed_query_duration(started);
                    breaker.on_success();
                }
                Err(e) if e.is::<embed::gemini::SendRefused>() => breaker.on_skip(admission),
                Err(e) => {
                    if embed::is_timeout_error(e) {
                        metrics::record_embed_query_timeout();
                    }
                    breaker.on_failure();
                }
            }
            result
        };
        let outcome = self.query_cache.get_or_compute(query, compute);
        if !computed {
            breaker.on_skip(admission);
        }
        metrics::set_embed_breaker_state(self.breaker.state());
        match outcome {
            Ok((v, Source::Hit)) => {
                metrics::record_embed_query("hit");
                Ok(v)
            }
            Ok((v, Source::Computed)) => {
                metrics::record_embed_query("miss");
                Ok(v)
            }
            Ok((v, Source::Coalesced)) => {
                metrics::record_embed_query("coalesced");
                Ok(v)
            }
            Err(e) => {
                metrics::record_embed_query("error");
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::index::bm25::Bm25;
    use crate::index::manifest::EmbedderManifest;
    use crate::models::Chunk;

    /// Baseline `Engine` for tests. Construct with struct-update to override
    /// only what a test cares about: `Engine { cfg, runtime, embedder, ..test_engine() }`.
    fn test_engine() -> Engine {
        Engine {
            cfg: Config::default(),
            registry: IndexRegistry::from_config(&[]).unwrap(),
            runtime: RwLock::new(Arc::new(runtime::State::empty())),
            embedder: Some(Box::new(DummyEmbedder)),
            breaker: embed::breaker::from_env(),
            rerank_breaker: query::rerank::breaker::from_env(),
            reload_mutex: Mutex::new(()),
            query_cache: QueryCache::with_capacity(0),
        }
    }

    struct DummyEmbedder;

    impl Embedder for DummyEmbedder {
        fn provider(&self) -> &str {
            "dummy"
        }

        fn model(&self) -> &str {
            "dummy"
        }

        fn dim(&self) -> usize {
            2
        }

        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }

        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
    }

    #[test]
    fn send_refusal_does_not_trip_the_query_breaker_or_consume_its_probe() {
        struct RefusingEmbedder;
        impl Embedder for RefusingEmbedder {
            fn provider(&self) -> &str {
                "fake"
            }
            fn model(&self) -> &str {
                "fake"
            }
            fn dim(&self) -> usize {
                2
            }
            fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
                match query {
                    "refused" => Err(embed::gemini::test_refusal()),
                    "outage" => Err(anyhow!("test provider failure")),
                    _ => Ok(vec![1.0, 0.0]),
                }
            }
            fn embed_documents(
                &self,
                texts: &[&str],
                batch_size: usize,
                checkpoint: Option<&std::path::Path>,
            ) -> Result<Vec<Vec<f32>>> {
                DummyEmbedder.embed_documents(texts, batch_size, checkpoint)
            }
        }

        let engine = Engine {
            embedder: Some(Box::new(RefusingEmbedder)),
            breaker: embed::breaker::CircuitBreaker::for_test(1, 0),
            ..test_engine()
        };
        for _ in 0..5 {
            assert!(engine
                .embed_query("refused")
                .unwrap_err()
                .is::<embed::gemini::SendRefused>());
        }
        assert_eq!(engine.breaker.state(), embed::breaker::BreakerState::Closed);
        assert_eq!(engine.embed_query("allowed").unwrap(), [1.0, 0.0]);

        assert!(engine.embed_query("outage").is_err());
        assert_eq!(engine.breaker.state(), embed::breaker::BreakerState::Open);
        assert!(engine
            .embed_query("refused")
            .unwrap_err()
            .is::<embed::gemini::SendRefused>());
        assert_eq!(engine.breaker.state(), embed::breaker::BreakerState::Open);
        assert_eq!(engine.embed_query("allowed").unwrap(), [1.0, 0.0]);
        assert_eq!(engine.breaker.state(), embed::breaker::BreakerState::Closed);
    }

    struct PanickingEmbedder;

    impl Embedder for PanickingEmbedder {
        fn provider(&self) -> &str {
            "panic"
        }

        fn model(&self) -> &str {
            "panic"
        }

        fn dim(&self) -> usize {
            2
        }

        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            panic!("empty runtimes must not call the embedder")
        }

        fn embed_documents(
            &self,
            _texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            panic!("empty runtimes must not call the embedder")
        }
    }

    /// Embedder that always errors, standing in for a provider outage or
    /// misconfigured key.
    struct FailingEmbedder;

    impl Embedder for FailingEmbedder {
        fn provider(&self) -> &str {
            "failing"
        }
        fn model(&self) -> &str {
            "failing"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            anyhow::bail!("simulated embedder outage")
        }
        fn embed_documents(
            &self,
            _texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            anyhow::bail!("simulated embedder outage")
        }
    }

    /// Failing embedder that counts query-path invocations, so a test can prove
    /// an OPEN breaker stops issuing calls.
    struct CountingFailingEmbedder {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Embedder for CountingFailingEmbedder {
        fn provider(&self) -> &str {
            "counting-failing"
        }
        fn model(&self) -> &str {
            "counting-failing"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            anyhow::bail!("simulated embedder outage")
        }
        fn embed_documents(
            &self,
            _texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            anyhow::bail!("simulated embedder outage")
        }
    }

    fn chunk(id: &str, content: &str) -> Chunk {
        chunk_in(id, content, "help-articles")
    }

    fn chunk_in(id: &str, content: &str, index_id: &str) -> Chunk {
        Chunk {
            id: id.into(),
            doc_id: id
                .rsplit_once(':')
                .map(|(doc_id, _)| doc_id)
                .unwrap_or(id)
                .into(),
            content: content.into(),
            title: id.into(),
            index_id: index_id.into(),
            record_id: id
                .rsplit_once(':')
                .map(|(doc_id, _)| doc_id)
                .unwrap_or(id)
                .rsplit_once(':')
                .map(|(_, record_id)| record_id)
                .unwrap_or(id)
                .into(),
            metadata: BTreeMap::new(),
            asset: None,
        }
    }

    fn write_index(dir: &std::path::Path, chunks: &[Chunk]) {
        let bm25 = Bm25::build(chunks.iter().map(|chunk| chunk.content.as_str()));
        let embeddings = chunks.iter().map(|_| vec![1.0, 0.0]).collect::<Vec<_>>();
        store::save_generation(
            dir,
            chunks,
            &bm25,
            &embeddings,
            &EmbedderManifest::new("dummy", "dummy", 2),
            store::IndexKind::Flat,
        )
        .unwrap();
    }

    fn clause_engine(dir: &std::path::Path, metadata_indexes: &[&str]) -> Engine {
        use crate::models::MetaValue;
        let rows = [
            ("note", MetaValue::Int(100), "github.com"),
            ("note", MetaValue::Int(200), "example.org"),
            ("link", MetaValue::Int(150), "GitHub.io"),
            ("note", MetaValue::Str("150".into()), "github.dev"),
            ("note", MetaValue::Float(150.0), "github.blog"),
        ];
        let chunks: Vec<Chunk> = rows
            .into_iter()
            .enumerate()
            .map(|(i, (kind, created, site))| {
                let mut chunk = chunk(&format!("help-articles:{i}:0"), "project note");
                chunk
                    .metadata
                    .insert("kind".into(), MetaValue::Str(kind.into()));
                chunk.metadata.insert("created".into(), created);
                chunk
                    .metadata
                    .insert("site".into(), MetaValue::Str(site.into()));
                chunk
            })
            .collect();
        write_index(dir, &chunks);
        let config = config::IndexConfig {
            id: "help-articles".into(),
            connector: "freshdesk".into(),
            metadata_indexes: metadata_indexes.iter().map(|key| key.to_string()).collect(),
        };
        let runtime =
            store::load_runtime(dir, &EmbedderManifest::new("dummy", "dummy", 2)).unwrap();
        Engine {
            runtime: RwLock::new(Arc::new(runtime::State::from_index(runtime, &[config]))),
            ..test_engine()
        }
    }

    fn clause_records(
        engine: &Engine,
        mode: &str,
        filters: Vec<query::filters::Clause>,
    ) -> Vec<String> {
        let q = search::Query {
            source_ids: None,
            rerank: false,
            q: "project".into(),
            mode: mode.into(),
            n: 10,
            offset: 0,
            cursor: None,
            index: None,
            filter: None,
            after: None,
            before: None,
            filters,
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(true),
        };
        let output = engine.search(&q, None).unwrap();
        assert_eq!(output.degraded, None);
        assert_eq!(output.total_matches, Some(output.hits.len()));
        let mut records: Vec<String> = output
            .hits
            .into_iter()
            .map(|hit| hit.result.record_id)
            .collect();
        records.sort();
        records
    }

    /// Each clause kind narrows `mode` both with and without a metadata
    /// accelerator on `kind`, so an accelerated candidate set cannot skip a
    /// clause it does not answer.
    fn assert_clauses_apply(mode: &str) {
        use crate::models::MetaValue;
        use query::filters::Clause;
        let eq = |value: &str| Clause::Eq {
            key: "kind".into(),
            value: MetaValue::Str(value.into()),
        };
        for metadata_indexes in [&["kind"][..], &[]] {
            let dir = tempfile::tempdir().unwrap();
            let engine = clause_engine(dir.path(), metadata_indexes);
            let records = |filters| clause_records(&engine, mode, filters);
            assert_eq!(records(vec![eq("NOTE")]), ["0", "1", "3", "4"]);
            assert_eq!(records(vec![eq("link")]), ["2"]);
            assert_eq!(
                records(vec![
                    eq("note"),
                    Clause::Range {
                        key: "created".into(),
                        min: Some(120),
                        max: Some(250),
                    },
                ]),
                ["1"]
            );
            assert_eq!(
                records(vec![
                    eq("note"),
                    Clause::Contains {
                        key: "site".into(),
                        needle: "GITHUB.C".into(),
                    },
                ]),
                ["0"]
            );
            assert_eq!(
                records(vec![Clause::Range {
                    key: "created".into(),
                    min: None,
                    max: Some(150),
                }]),
                ["0", "2"]
            );
            assert_eq!(
                records(vec![Clause::Eq {
                    key: "created".into(),
                    value: MetaValue::Int(150),
                }]),
                ["2"]
            );
        }
    }

    #[test]
    fn clauses_apply_in_grep() {
        assert_clauses_apply("grep");
    }

    #[test]
    fn clauses_apply_in_lexical() {
        assert_clauses_apply("lexical");
    }

    #[test]
    fn clauses_apply_in_semantic() {
        assert_clauses_apply("semantic");
    }

    #[test]
    fn clauses_apply_in_hybrid() {
        assert_clauses_apply("hybrid");
    }

    /// A corpus where every filter kind selects a different subset.
    fn filter_corpus() -> Vec<Chunk> {
        use crate::models::MetaValue;
        let rows = [
            (
                "note",
                MetaValue::Int(100),
                "github.com",
                "2026-01-15T00:00:00Z",
                "history",
            ),
            (
                "NOTE",
                MetaValue::Int(150),
                "GitHub.io",
                "2026-02-20",
                "saved",
            ),
            (
                "link",
                MetaValue::Str("150".into()),
                "example.org",
                "2025-12-31",
                "history",
            ),
            (
                "note",
                MetaValue::Float(150.0),
                "github.dev",
                "2026-0é",
                "history",
            ),
            (
                "café",
                MetaValue::Int(250),
                "Café.example",
                "2026-03-01",
                "saved",
            ),
        ];
        rows.into_iter()
            .enumerate()
            .map(|(i, (kind, created, site, updated, source))| {
                let index_id = if i == 4 {
                    "help-offers"
                } else {
                    "help-articles"
                };
                let mut chunk = chunk_in(
                    &format!("{index_id}:{i}:0"),
                    &format!("project note {i} upload {kind}"),
                    index_id,
                );
                chunk.metadata = BTreeMap::from([
                    ("kind".into(), MetaValue::Str(kind.into())),
                    ("created".into(), created),
                    ("site".into(), MetaValue::Str(site.into())),
                    ("updated_at".into(), MetaValue::Str(updated.into())),
                    ("source_id".into(), MetaValue::Str(source.into())),
                ]);
                chunk
            })
            .collect()
    }

    fn filter_engine(dir: &std::path::Path, msgpack: bool, metadata_indexes: &[&str]) -> Engine {
        write_index(dir, &filter_corpus());
        if msgpack {
            store::legacy::downgrade(dir);
        }
        let configs: Vec<config::IndexConfig> = ["help-articles", "help-offers"]
            .into_iter()
            .map(|id| config::IndexConfig {
                id: id.into(),
                connector: "freshdesk".into(),
                metadata_indexes: metadata_indexes.iter().map(|key| key.to_string()).collect(),
            })
            .collect();
        let runtime =
            store::load_runtime(dir, &EmbedderManifest::new("dummy", "dummy", 2)).unwrap();
        assert_eq!(
            runtime.manifest.chunks.format,
            if msgpack {
                manifest::ChunksFormat::Msgpack
            } else {
                manifest::ChunksFormat::Bin
            }
        );
        Engine {
            registry: IndexRegistry::from_config(&configs).unwrap(),
            runtime: RwLock::new(Arc::new(runtime::State::from_index(runtime, &configs))),
            ..test_engine()
        }
    }

    /// Everything a search answers except the generation id, which differs
    /// between the two directories.
    fn answer(engine: &Engine, q: &search::Query) -> String {
        let output = engine.search(q, None).unwrap();
        let hits: Vec<_> = output
            .hits
            .iter()
            .map(|hit| {
                serde_json::json!({
                    "rank": hit.rank,
                    "order_key": hit.order_key,
                    "sort_score": hit.sort_score,
                    "result": hit.result,
                })
            })
            .collect();
        serde_json::json!({
            "mode": output.mode,
            "total": output.total_matches,
            "degraded": output.degraded,
            "has_more": output.has_more,
            "hits": hits,
        })
        .to_string()
    }

    #[test]
    fn msgpack_and_mapped_generations_answer_every_filter_alike() {
        use crate::models::MetaValue;
        use query::filters::Clause;
        let base: search::Query =
            serde_json::from_value(serde_json::json!({"q": "project", "n": 10})).unwrap();
        let with = |edit: &dyn Fn(&mut search::Query)| {
            let mut q = base.clone();
            q.total_matches = Some(true);
            q.metadata = true;
            edit(&mut q);
            q
        };
        let eq = |key: &str, value: MetaValue| Clause::Eq {
            key: key.into(),
            value,
        };
        let variants = vec![
            with(&|_| {}),
            with(&|q| q.filter = Some("kind=note".into())),
            with(&|q| q.filter = Some("created=150".into())),
            with(&|q| q.filter = Some("kind=note,site=github.com".into())),
            with(&|q| q.after = Some("2026-01-01".into())),
            with(&|q| q.before = Some("2026-03-01".into())),
            with(&|q| {
                q.after = Some("2026-01-01".into());
                q.before = Some("2026-02-01".into());
            }),
            with(&|q| q.filters = vec![eq("kind", MetaValue::Str("NOTE".into()))]),
            with(&|q| q.filters = vec![eq("kind", MetaValue::Str("CAFÉ".into()))]),
            with(&|q| q.filters = vec![eq("created", MetaValue::Int(150))]),
            with(&|q| q.filters = vec![eq("created", MetaValue::Float(150.0))]),
            with(&|q| q.filters = vec![eq("created", MetaValue::Str("150".into()))]),
            with(&|q| {
                q.filters = vec![Clause::Contains {
                    key: "site".into(),
                    needle: "GITHUB".into(),
                }]
            }),
            with(&|q| {
                q.filters = vec![Clause::Contains {
                    key: "site".into(),
                    needle: "café".into(),
                }]
            }),
            with(&|q| {
                q.filters = vec![Clause::Range {
                    key: "created".into(),
                    min: Some(120),
                    max: Some(250),
                }]
            }),
            with(&|q| {
                q.filters = vec![Clause::Range {
                    key: "created".into(),
                    min: None,
                    max: Some(149),
                }]
            }),
            with(&|q| q.source_ids = Some(vec!["saved".into()])),
            with(&|q| q.index = Some("help-offers".into())),
            with(&|q| {
                q.index = Some("help-articles".into());
                q.filter = Some("kind=note".into());
                q.after = Some("2026-01-01".into());
                q.filters = vec![Clause::Range {
                    key: "created".into(),
                    min: Some(0),
                    max: None,
                }];
            }),
        ];
        for metadata_indexes in [&["kind", "created"][..], &[]] {
            let mapped_dir = tempfile::tempdir().unwrap();
            let msgpack_dir = tempfile::tempdir().unwrap();
            let mapped = filter_engine(mapped_dir.path(), false, metadata_indexes);
            let msgpack = filter_engine(msgpack_dir.path(), true, metadata_indexes);
            let mut subsets = std::collections::BTreeSet::new();
            for mode in ["grep", "lexical", "semantic", "hybrid"] {
                for (i, variant) in variants.iter().enumerate() {
                    let q = search::Query {
                        mode: mode.into(),
                        ..variant.clone()
                    };
                    let expected = answer(&msgpack, &q);
                    assert_eq!(answer(&mapped, &q), expected, "{mode} variant {i}");
                    subsets.insert(expected);
                }
            }
            assert!(
                subsets.len() > 40,
                "filters select {} answers",
                subsets.len()
            );
        }
    }

    #[test]
    fn invalid_clause_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let engine = clause_engine(dir.path(), &[]);
        let q = search::Query {
            filters: vec![query::filters::Clause::Range {
                key: "created".into(),
                min: None,
                max: None,
            }],
            ..serde_json::from_value(serde_json::json!({"q": "project"})).unwrap()
        };
        let err = engine.search(&q, None).unwrap_err().to_string();
        assert!(err.contains("needs min or max"), "{err}");
    }

    #[test]
    fn hybrid_degrades_to_bm25_when_embedder_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk(
            "help-articles:1:0",
            "how to upload files to your workspace",
        )];
        write_index(dir.path(), &chunks);
        let runtime =
            store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2)).unwrap();
        let engine = Engine {
            cfg: Config::default(),
            runtime: RwLock::new(Arc::new(runtime::State::from_index(runtime, &[]))),
            embedder: Some(Box::new(FailingEmbedder)),
            ..test_engine()
        };
        let q = search::Query {
            source_ids: None,
            rerank: true,
            q: "upload".into(),
            mode: "hybrid".into(),
            n: 3,
            offset: 0,
            cursor: None,
            index: None,
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        };

        let output = engine.search(&q, None).unwrap();
        assert_eq!(output.degraded, Some("embed_unavailable"));
        assert!(
            !output.hits.is_empty(),
            "BM25 fallback should still return a lexical hit"
        );
        assert!(output.hits[0].result.bm25_score > 0.0);
    }

    #[test]
    fn open_breaker_stops_calling_the_embedder() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("help-articles:1:0", "how to upload files")];
        write_index(dir.path(), &chunks);
        let runtime =
            store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2)).unwrap();
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine = Engine {
            runtime: RwLock::new(Arc::new(runtime::State::from_index(runtime, &[]))),
            embedder: Some(Box::new(CountingFailingEmbedder {
                calls: Arc::clone(&calls),
            })),
            // Trip after 3 consecutive failures; a long cooldown keeps it open
            // for the whole test, so the assertion is deterministic (no wait).
            breaker: embed::breaker::CircuitBreaker::for_test(3, 60_000),
            ..test_engine()
        };
        let q = search::Query {
            source_ids: None,
            rerank: true,
            q: "upload".into(),
            mode: "semantic".into(),
            n: 3,
            offset: 0,
            cursor: None,
            index: None,
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        };

        for _ in 0..10 {
            let output = engine.search(&q, None).unwrap();
            assert_eq!(output.degraded, Some("embed_unavailable"));
            assert!(!output.hits.is_empty(), "BM25 fallback should still hit");
        }
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "embedder calls must plateau at the failure threshold once open"
        );
    }

    #[test]
    fn reload_runtime_replaces_loaded_index() {
        let dir = tempfile::tempdir().unwrap();
        let old_chunks = vec![chunk("freshdesk:old:0", "old content")];
        write_index(dir.path(), &old_chunks);
        let runtime =
            store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2)).unwrap();
        let old_generation = runtime.manifest.generation_id.clone();
        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(runtime, &[]))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };

        // Ensure the new generation gets a distinct millisecond stamp.
        std::thread::sleep(std::time::Duration::from_millis(2));

        let new_chunks = vec![
            chunk("freshdesk:new:0", "new content"),
            chunk("freshdesk:other:0", "other content"),
        ];
        write_index(dir.path(), &new_chunks);
        let summary = engine.reload().unwrap();

        assert_eq!(summary.chunks, 2);
        assert_ne!(summary.generation, Some(old_generation));
        assert_eq!(engine.summary().unwrap().chunks, 2);
    }

    #[test]
    fn reload_runtime_can_clear_loaded_index() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("freshdesk:old:0", "old content")];
        write_index(dir.path(), &chunks);
        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(
                store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2))
                    .unwrap(),
                &[],
            ))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };

        store::clear_index(dir.path()).unwrap();
        let summary = engine.reload().unwrap();

        assert_eq!(summary.chunks, 0);
        assert_eq!(summary.generation, None);
        assert_eq!(engine.summary().unwrap().chunks, 0);
    }

    #[test]
    fn reload_runtime_rejects_corrupted_generation() {
        use crate::index::manifest;

        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("freshdesk:old:0", "old content")];
        write_index(dir.path(), &chunks);
        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(
                store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2))
                    .unwrap(),
                &[],
            ))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };

        // reload only loads when CURRENT names a generation it isn't
        // already serving, so publish a NEW generation B and corrupt ITS
        // embeddings → that's the load+verify path a real reload exercises.
        std::thread::sleep(std::time::Duration::from_millis(2));
        write_index(
            dir.path(),
            &[
                chunk("freshdesk:new:0", "new content"),
                chunk("freshdesk:new:1", "more new content"),
            ],
        );
        let gen_b = manifest::read_current(dir.path()).unwrap().unwrap();
        let emb_path = manifest::generation_dir(dir.path(), &gen_b).join(manifest::FILE_EMBEDDINGS);
        let mut bytes = std::fs::read(&emb_path).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&emb_path, &bytes).unwrap();

        let err = engine.reload().unwrap_err();
        assert!(format!("{err}").contains("sha256 mismatch"), "got: {err}");
        assert_eq!(engine.summary().unwrap().chunks, 1);
    }

    #[test]
    fn reload_runtime_skips_unchanged_generation_without_revalidating() {
        use crate::index::manifest;

        let dir = tempfile::tempdir().unwrap();
        write_index(dir.path(), &[chunk("freshdesk:a:0", "alpha")]);
        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(
                store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2))
                    .unwrap(),
                &[],
            ))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };

        // Corrupt the LIVE generation's bytes on disk after it was loaded. The
        // CURRENT id is unchanged, so reload short-circuits and returns the
        // already-good in-memory view without re-reading — no error, no reload.
        let id = manifest::read_current(dir.path()).unwrap().unwrap();
        let emb = manifest::generation_dir(dir.path(), &id).join(manifest::FILE_EMBEDDINGS);
        let mut bytes = std::fs::read(&emb).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&emb, &bytes).unwrap();

        let summary = engine.reload().unwrap();
        assert_eq!(summary.chunks, 1);
    }

    #[test]
    fn reload_runtime_rejects_corrupt_current_pointer() {
        use crate::index::manifest;

        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("freshdesk:old:0", "old content")];
        write_index(dir.path(), &chunks);
        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(
                store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2))
                    .unwrap(),
                &[],
            ))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };

        // Overwrite CURRENT with an invalid pointer (a damaged volume or a
        // botched manual edit). A reload must fail loudly, NOT silently swap in
        // an empty runtime and drop the good in-memory index.
        std::fs::write(manifest::current_path(dir.path()), "../escape\n").unwrap();

        let err = engine.reload().unwrap_err();
        assert!(format!("{err:#}").contains("invalid generation id"));
        assert_eq!(engine.summary().unwrap().chunks, 1);
    }

    #[test]
    fn activate_switches_current_to_a_retained_generation() {
        use crate::index::manifest;

        let dir = tempfile::tempdir().unwrap();
        write_index(dir.path(), &[chunk("freshdesk:a:0", "alpha content")]);
        let gen_a = manifest::read_current(dir.path()).unwrap().unwrap();
        // Distinct millisecond stamp so the second generation gets a new id.
        std::thread::sleep(std::time::Duration::from_millis(2));
        write_index(
            dir.path(),
            &[
                chunk("freshdesk:b:0", "bravo content"),
                chunk("freshdesk:b:1", "bravo more content"),
            ],
        );
        let gen_b = manifest::read_current(dir.path()).unwrap().unwrap();
        assert_ne!(gen_a, gen_b);

        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(
                store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2))
                    .unwrap(),
                &[],
            ))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };
        assert_eq!(engine.summary().unwrap().chunks, 2); // serving B

        let summary = engine.activate(&gen_a).unwrap();
        assert_eq!(summary.generation, Some(gen_a.clone()));
        assert_eq!(summary.chunks, 1);
        assert_eq!(manifest::read_current(dir.path()).unwrap(), Some(gen_a));
        assert_eq!(engine.summary().unwrap().chunks, 1);
    }

    #[test]
    fn activate_rejects_corrupt_generation_without_poisoning_current() {
        use crate::index::manifest;

        let dir = tempfile::tempdir().unwrap();
        write_index(dir.path(), &[chunk("freshdesk:a:0", "alpha content")]);
        let gen_a = manifest::read_current(dir.path()).unwrap().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        write_index(
            dir.path(),
            &[
                chunk("freshdesk:b:0", "bravo content"),
                chunk("freshdesk:b:1", "bravo more content"),
            ],
        );
        let gen_b = manifest::read_current(dir.path()).unwrap().unwrap();

        let mut cfg = Config::default();
        cfg.data.index_dir = dir.path().display().to_string();
        let engine = Engine {
            cfg,
            runtime: RwLock::new(Arc::new(runtime::State::from_index(
                store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2))
                    .unwrap(),
                &[],
            ))),
            embedder: Some(Box::new(DummyEmbedder)),
            ..test_engine()
        };

        let emb = manifest::generation_dir(dir.path(), &gen_a).join(manifest::FILE_EMBEDDINGS);
        let mut bytes = std::fs::read(&emb).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&emb, &bytes).unwrap();

        let err = engine.activate(&gen_a).unwrap_err();
        assert!(format!("{err}").contains("sha256 mismatch"), "got: {err}");
        assert_eq!(manifest::read_current(dir.path()).unwrap(), Some(gen_b));
        assert_eq!(engine.summary().unwrap().chunks, 2);
    }

    #[test]
    fn empty_runtime_search_returns_empty_without_embedding() {
        let engine = Engine {
            cfg: Config::default(),
            runtime: RwLock::new(Arc::new(runtime::State::empty())),
            embedder: Some(Box::new(PanickingEmbedder)),
            ..test_engine()
        };
        let q = search::Query {
            source_ids: None,
            rerank: true,
            q: "profile".into(),
            mode: "semantic".into(),
            n: 3,
            offset: 0,
            cursor: None,
            index: None,
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        };

        let output = engine.search(&q, None).unwrap();

        assert_eq!(output.hits.len(), 0);
    }

    #[test]
    fn search_rejects_an_index_outside_the_allow_list() {
        let engine = test_engine();
        let q = search::Query {
            source_ids: None,
            rerank: true,
            q: "profile".into(),
            mode: "grep".into(),
            n: 3,
            offset: 0,
            cursor: None,
            index: Some("help-videos".into()),
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        };

        let allow = vec!["help-articles".to_string()];
        let err = engine.search(&q, Some(&allow)).unwrap_err();
        assert!(
            err.downcast_ref::<search::Forbidden>().is_some(),
            "got: {err}"
        );
        assert_eq!(
            err.to_string(),
            "forbidden: index=\"help-videos\" not permitted"
        );

        let unscoped = search::Query { index: None, ..q };
        let err = engine.search(&unscoped, Some(&[])).unwrap_err();
        assert!(
            err.downcast_ref::<search::Forbidden>().is_some(),
            "got: {err}"
        );
    }

    #[test]
    fn vectors_return_hash_embeddings_of_published_records() {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.data.raw_dir = root.path().join("raw").display().to_string();
        cfg.data.index_dir = root.path().join("index").display().to_string();
        cfg.embedding.provider = "hash".into();
        cfg.embedding.model_name = "test-hash".into();
        cfg.indexes = vec![config::IndexConfig {
            id: "help-articles".into(),
            connector: "freshdesk".into(),
            metadata_indexes: Vec::new(),
        }];
        let target =
            ingest::plugin::Target::new(&ingest::plugin::freshdesk::PLUGIN, "help-articles")
                .unwrap();
        for (id, content) in [
            ("123", "identity verification flow"),
            ("456", "attachment upload limits"),
        ] {
            ingest::records::upsert(
                &cfg.raw_dir(),
                &target,
                id,
                serde_json::json!({"title": id, "content": content}),
            )
            .unwrap();
        }
        let embedder = embed::make_configured(&cfg.embedding).unwrap();
        let raw_dir = cfg.raw_dir();
        let engine = Engine::open(cfg, Some(embedder)).unwrap();
        assert!(engine.vectors(&["123"]).unwrap().is_empty());
        engine
            .publish(
                "help-articles",
                &ingest::records::Jsonl(&raw_dir),
                None,
                &|_| {},
            )
            .unwrap();

        let vectors = engine.vectors(&["456", "missing", "123", "456"]).unwrap();

        assert_eq!(
            vectors
                .iter()
                .map(|v| v.record_id.as_str())
                .collect::<Vec<_>>(),
            ["456", "123"]
        );
        let runtime = engine.runtime().unwrap();
        for record in &vectors {
            assert_eq!(record.index_id, "help-articles");
            assert!(!record.chunks.is_empty());
            for chunk in &record.chunks {
                let content = runtime
                    .chunks
                    .iter()
                    .find(|c| c.id == chunk.chunk_id)
                    .unwrap()
                    .content;
                let expected = engine
                    .embedder()
                    .unwrap()
                    .embed_documents(&[content], 1, None)
                    .unwrap();
                assert_eq!(chunk.vector, expected[0]);
            }
        }
    }

    #[test]
    fn vectors_read_exact_rows_behind_hnsw() {
        let dir = tempfile::tempdir().unwrap();
        let chunks: Vec<Chunk> = (0..4)
            .map(|i| {
                chunk(
                    &format!("help-articles:{i}:0"),
                    &format!("note {i} about project {i}"),
                )
            })
            .collect();
        let embedder = embed::hash::Embedder::new("test-hash");
        let texts: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();
        let embeddings = embedder.embed_documents(&texts, 8, None).unwrap();
        let bm25 = Bm25::build(texts.iter().copied());
        store::save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &embeddings,
            &EmbedderManifest::new("hash", "test-hash", embedder.dim()),
            store::IndexKind::Hnsw,
        )
        .unwrap();
        let runtime = store::load_runtime(
            dir.path(),
            &EmbedderManifest::new("hash", "test-hash", embedder.dim()),
        )
        .unwrap();
        let engine = Engine {
            runtime: RwLock::new(Arc::new(runtime::State::from_index(runtime, &[]))),
            ..test_engine()
        };

        let vectors = engine.vectors(&["2", "0"]).unwrap();

        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0].chunks[0].chunk_id, "help-articles:2:0");
        assert_eq!(vectors[0].chunks[0].vector, embeddings[2]);
        assert_eq!(vectors[1].chunks[0].vector, embeddings[0]);
    }

    #[test]
    fn vectors_fail_when_the_dense_backend_hides_rows() {
        struct Rowless;
        impl index::dense::DenseIndex for Rowless {
            fn search(&self, _query: &[f32], _top_k: usize) -> Vec<(u32, f32)> {
                Vec::new()
            }
            fn n(&self) -> usize {
                1
            }
            fn dim(&self) -> usize {
                2
            }
        }
        let mut state = runtime::State::empty();
        state.chunks =
            index::chunks::Chunks::encode(&[chunk("help-articles:1:0", "project")]).unwrap();
        state.dense = Some(Box::new(Rowless));
        let engine = Engine {
            runtime: RwLock::new(Arc::new(state)),
            ..test_engine()
        };

        assert!(engine.vectors(&["2"]).unwrap().is_empty());
        let err = engine.vectors(&["1"]).unwrap_err().to_string();
        assert!(err.contains("does not expose stored vectors"), "{err}");
    }

    #[test]
    fn publish_ingests_one_index_and_serves_its_generation() {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.data.raw_dir = root.path().join("raw").display().to_string();
        cfg.data.index_dir = root.path().join("index").display().to_string();
        cfg.embedding.provider = "hash".into();
        cfg.embedding.model_name = "test-hash".into();
        cfg.reranker.provider = "none".into();
        cfg.indexes = vec![config::IndexConfig {
            id: "help-articles".into(),
            connector: "freshdesk".into(),
            metadata_indexes: Vec::new(),
        }];
        let target =
            ingest::plugin::Target::new(&ingest::plugin::freshdesk::PLUGIN, "help-articles")
                .unwrap();
        ingest::records::upsert(
            &cfg.raw_dir(),
            &target,
            "123",
            serde_json::json!({"title":"Profile","content":"identity verification flow","status":2}),
        )
        .unwrap();
        let embedder = embed::make_configured(&cfg.embedding).unwrap();
        let raw_dir = cfg.raw_dir();
        let engine = Engine::open(cfg, Some(embedder)).unwrap();
        assert_eq!(engine.summary().unwrap().chunks, 0);
        assert_eq!(engine.mark().unwrap(), None);

        let summary = engine
            .publish(
                "help-articles",
                &ingest::records::Jsonl(&raw_dir),
                Some("cursor-7".into()),
                &|_| {},
            )
            .unwrap();

        assert_eq!(summary.chunks, 1);
        assert_eq!(engine.mark().unwrap().as_deref(), Some("cursor-7"));
        let q = search::Query {
            source_ids: None,
            rerank: false,
            q: "verification".into(),
            mode: "lexical".into(),
            n: 3,
            offset: 0,
            cursor: None,
            index: Some("help-articles".into()),
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        };
        let output = engine.search(&q, None).unwrap();
        assert_eq!(output.hits.len(), 1);
        assert_eq!(output.hits[0].result.record_id, "123");
    }

    /// Caller-owned documents, emitted in the given order.
    struct Docs(Vec<models::Document>);

    impl Source for Docs {
        fn documents(
            &self,
            target: &ingest::plugin::Target,
            emit: &mut dyn FnMut(models::Document) -> Result<()>,
        ) -> Result<()> {
            for doc in self.0.iter().filter(|d| d.index_id == target.index_id()) {
                emit(doc.clone())?;
            }
            Ok(())
        }
    }

    fn doc(record_id: &str, content: &str) -> models::Document {
        models::Document {
            id: format!("history:{record_id}"),
            index_id: "history".into(),
            record_id: record_id.into(),
            content: content.into(),
            title: String::new(),
            metadata: BTreeMap::new(),
            assets: Vec::new(),
        }
    }

    fn history_config(root: &std::path::Path) -> Config {
        let mut cfg = Config::default();
        cfg.data.raw_dir = root.join("raw").display().to_string();
        cfg.data.index_dir = root.join("index").display().to_string();
        cfg.reranker.provider = "none".into();
        cfg.indexes = vec![config::IndexConfig {
            id: "history".into(),
            connector: "document".into(),
            metadata_indexes: Vec::new(),
        }];
        cfg
    }

    #[test]
    fn publish_orders_caller_documents_by_id_and_keeps_the_last_duplicate() {
        let root = tempfile::tempdir().unwrap();
        let engine =
            Engine::open(history_config(root.path()), Some(Box::new(DummyEmbedder))).unwrap();
        let source = Docs(vec![
            doc("b", "bravo first"),
            doc("a", "alpha"),
            doc("b", "bravo second"),
        ]);

        let summary = engine.publish("history", &source, None, &|_| {}).unwrap();

        assert_eq!(summary.chunks, 2);
        let runtime = engine.runtime().unwrap();
        let contents: Vec<&str> = runtime.chunks.iter().map(|c| c.content).collect();
        assert_eq!(contents, vec!["alpha", "bravo second"]);
    }

    #[test]
    fn publish_rejects_a_document_of_another_index() {
        let root = tempfile::tempdir().unwrap();
        let engine =
            Engine::open(history_config(root.path()), Some(Box::new(DummyEmbedder))).unwrap();
        let mut stray = doc("a", "alpha");
        stray.id = "saved:a".into();

        let err = engine
            .publish("history", &Docs(vec![stray]), None, &|_| {})
            .unwrap_err();

        assert!(format!("{err:#}").contains("for index history"), "{err:#}");
    }

    fn query(mode: &str, q: &str) -> search::Query {
        search::Query {
            source_ids: None,
            rerank: false,
            q: q.into(),
            mode: mode.into(),
            n: 5,
            offset: 0,
            cursor: None,
            index: Some("history".into()),
            filter: None,
            filters: Vec::new(),
            after: None,
            before: None,
            context: 0,
            full: true,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        }
    }

    #[test]
    fn keyword_engine_answers_hybrid_lexically_without_calling_a_provider() {
        // The config names an HTTP provider whose endpoint panics if reached;
        // the engine has no embedder, so neither publish nor search may call it.
        let provider = embed::mock::Server::start(|_, _| {
            panic!("keyword engine called the embedding provider")
        });
        let root = tempfile::tempdir().unwrap();
        let mut cfg = history_config(root.path());
        cfg.embedding.provider = "openai".into();
        cfg.embedding.model_name = "text-embedding-3-small".into();
        cfg.embedding.base_url = Some(provider.base().into());
        let engine = Engine::open(cfg, None).unwrap();
        let source = Docs(vec![
            doc("a", "upload limits per day"),
            doc("b", "welcome bonus"),
        ]);
        engine.publish("history", &source, None, &|_| {}).unwrap();

        for mode in ["hybrid", "semantic"] {
            let output = engine.search(&query(mode, "upload"), None).unwrap();
            assert_eq!(output.mode, "lexical", "{mode}");
            assert_eq!(output.degraded, None, "{mode}");
            let ids: Vec<&str> = output
                .hits
                .iter()
                .map(|hit| hit.result.record_id.as_str())
                .collect();
            assert_eq!(ids, vec!["a"], "{mode}");
        }
        assert!(engine.embed_query("upload").is_err());
        assert!(provider.requests().is_empty());
    }

    fn png(id: &str, bytes: &[u8]) -> models::Asset {
        use sha2::Digest;
        models::Asset {
            id: id.into(),
            mime: "image/png".into(),
            hash: format!("{:x}", sha2::Sha256::digest(bytes)),
        }
    }

    #[test]
    fn keyword_engine_keeps_image_segments_that_text_queries_do_not_match() {
        let root = tempfile::tempdir().unwrap();
        let engine = Engine::open(history_config(root.path()), None).unwrap();
        let mut shot = doc("shot", "");
        shot.assets = vec![png("shot-1", b"red square")];
        let mut captioned = doc("captioned", "receipt photo");
        captioned.assets = vec![png("shot-2", b"receipt")];
        let source = Docs(vec![shot, captioned]);

        let summary = engine.publish("history", &source, None, &|_| {}).unwrap();

        assert_eq!(summary.chunks, 3);
        let runtime = engine.runtime().unwrap();
        let segments: Vec<(&str, models::Modality, Option<&str>)> = runtime
            .chunks
            .iter()
            .map(|c| (c.id, c.modality(), c.asset.map(|a| a.id)))
            .collect();
        assert_eq!(
            segments,
            [
                ("history:captioned:0", models::Modality::Text, None),
                (
                    "history:captioned:1",
                    models::Modality::Image,
                    Some("shot-2")
                ),
                ("history:shot:0", models::Modality::Image, Some("shot-1")),
            ]
        );
        for mode in ["grep", "lexical"] {
            let output = engine.search(&query(mode, "receipt"), None).unwrap();
            let ids: Vec<&str> = output
                .hits
                .iter()
                .map(|h| h.result.chunk_id.as_str())
                .collect();
            assert_eq!(ids, ["history:captioned:0"], "{mode}");
            assert_eq!(output.hits[0].result.modality, models::Modality::Text);
        }

        let mut bad = doc("bad", "");
        bad.assets = vec![models::Asset {
            hash: "not-a-hash".into(),
            ..png("shot-3", b"x")
        }];
        let err = engine
            .publish("history", &Docs(vec![bad]), None, &|_| {})
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("document history:bad: asset shot-3"),
            "{err:#}"
        );
    }

    /// Images embed to `[1, 0]` and text to `[0, 1]`; a query that names
    /// "red" embeds near the images.
    struct Multimodal {
        images: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Embedder for Multimodal {
        fn provider(&self) -> &str {
            "multimodal"
        }
        fn model(&self) -> &str {
            "m"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
            Ok(if text.contains("red") {
                vec![0.8, 0.6]
            } else {
                vec![0.0, 1.0]
            })
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![0.0, 1.0]; texts.len()])
        }
        fn embed_inputs(
            &self,
            inputs: &[embed::Input<'_>],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
            _progress: &dyn Fn(usize, usize),
        ) -> Result<Vec<Vec<f32>>> {
            Ok(inputs
                .iter()
                .map(|input| match input.parts.as_slice() {
                    [embed::Part::Image { bytes, .. }] => {
                        assert_eq!(*bytes, RED_PNG);
                        self.images
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        vec![1.0, 0.0]
                    }
                    _ => vec![0.0, 1.0],
                })
                .collect())
        }
    }

    const RED_PNG: &[u8] = b"\x89PNG red square";

    /// Caller documents and the image bytes the caller serves, by
    /// `{document id}/{asset id}`.
    struct Shots {
        docs: Vec<models::Document>,
        bytes: HashMap<String, Vec<u8>>,
        reads: std::cell::Cell<usize>,
    }

    impl Source for Shots {
        fn documents(
            &self,
            target: &ingest::plugin::Target,
            emit: &mut dyn FnMut(models::Document) -> Result<()>,
        ) -> Result<()> {
            Docs(self.docs.clone()).documents(target, emit)
        }

        fn asset(&self, document: &str, asset: &models::Asset) -> Result<Option<Vec<u8>>> {
            self.reads.set(self.reads.get() + 1);
            Ok(self.bytes.get(&format!("{document}/{}", asset.id)).cloned())
        }

        fn permits(&self, document: &str, asset: &models::Asset) -> Result<bool> {
            Ok(self.bytes.contains_key(&format!("{document}/{}", asset.id)))
        }
    }

    /// [`Shots`] with the default [`Source::permits`].
    struct ReadPermits(Shots);

    impl Source for ReadPermits {
        fn documents(
            &self,
            target: &ingest::plugin::Target,
            emit: &mut dyn FnMut(models::Document) -> Result<()>,
        ) -> Result<()> {
            self.0.documents(target, emit)
        }

        fn asset(&self, document: &str, asset: &models::Asset) -> Result<Option<Vec<u8>>> {
            self.0.asset(document, asset)
        }
    }

    #[test]
    fn cached_image_vector_fails_the_publish_when_the_served_bytes_changed() {
        let root = tempfile::tempdir().unwrap();
        let (engine, images) = multimodal_engine(root.path());
        engine
            .publish("history", &shots(&[("shot-1", RED_PNG)]), None, &|_| {})
            .unwrap();
        let written = manifest::read_current(&engine.config().index_dir()).unwrap();

        let unchanged = ReadPermits(shots(&[("shot-1", RED_PNG)]));
        engine
            .publish("history", &unchanged, None, &|_| {})
            .unwrap();
        let changed = ReadPermits(shots(&[("shot-1", b"\x89PNG blue square")]));
        let err = engine
            .publish("history", &changed, None, &|_| {})
            .unwrap_err();

        assert!(format!("{err:#}").contains("not the declared"), "{err:#}");
        assert_eq!(changed.0.reads.get(), 1);
        assert_eq!(images.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_ne!(
            manifest::read_current(&engine.config().index_dir()).unwrap(),
            written,
            "the unchanged bytes published"
        );
    }

    fn shots(bytes: &[(&str, &[u8])]) -> Shots {
        let mut shot = doc("shot", "");
        shot.assets = vec![png("shot-1", RED_PNG)];
        Shots {
            docs: vec![shot, doc("note", "quarterly taxes")],
            bytes: bytes
                .iter()
                .map(|(id, bytes)| (format!("history:shot/{id}"), bytes.to_vec()))
                .collect(),
            reads: std::cell::Cell::new(0),
        }
    }

    fn multimodal_engine(root: &std::path::Path) -> (Engine, Arc<std::sync::atomic::AtomicUsize>) {
        let images = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let embedder = Multimodal {
            images: images.clone(),
        };
        let engine = Engine::open(history_config(root), Some(Box::new(embedder))).unwrap();
        (engine, images)
    }

    #[test]
    fn image_segment_gets_a_vector_that_a_text_query_finds() {
        let root = tempfile::tempdir().unwrap();
        let (engine, images) = multimodal_engine(root.path());
        let source = shots(&[("shot-1", RED_PNG)]);

        let summary = engine.publish("history", &source, None, &|_| {}).unwrap();

        assert_eq!(summary.chunks, 2);
        assert_eq!(source.reads.get(), 1);
        let vectors = engine.vectors(&["shot"]).unwrap();
        assert_eq!(vectors[0].chunks[0].chunk_id, "history:shot:0");
        assert_eq!(vectors[0].chunks[0].vector, [1.0, 0.0]);
        let output = engine
            .search(&query("semantic", "red square"), None)
            .unwrap();
        let top = &output.hits[0].result;
        assert_eq!(top.modality, models::Modality::Image);
        assert_eq!(top.asset.as_ref().map(|a| a.id.as_str()), Some("shot-1"));
        assert_eq!(top.content, "");
        assert_eq!(output.hits[1].result.modality, models::Modality::Text);

        let again = shots(&[("shot-1", RED_PNG)]);
        engine.publish("history", &again, None, &|_| {}).unwrap();
        assert_eq!(again.reads.get(), 0);
        assert_eq!(images.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn cache_of_the_older_key_layout_is_ignored_and_removed() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let embedder = Multimodal {
            images: Arc::default(),
        };
        // The old layout keyed by text alone; this entry would serve a wrong
        // vector for "quarterly taxes" if a publish read it.
        let mut old = embed::cache::Cache::empty("multimodal", "m", 2);
        old.insert(embed::cache::hash("quarterly taxes"), vec![1.0, 0.0]);
        let legacy = embed::cache::cache_dir(&index_dir).join("multimodal--m.bin");
        embed::cache::write_entries(
            &legacy,
            2,
            &old.iter().map(|(k, v)| (*k, v.clone())).collect(),
        )
        .unwrap();
        let engine = Engine::open(cfg, Some(Box::new(embedder))).unwrap();

        engine
            .publish(
                "history",
                &Docs(vec![doc("note", "quarterly taxes")]),
                None,
                &|_| {},
            )
            .unwrap();

        assert_eq!(
            engine.vectors(&["note"]).unwrap()[0].chunks[0].vector,
            [0.0, 1.0]
        );
        assert!(!legacy.exists());
        assert!(embed::cache::cache_path(&index_dir, "multimodal", "m", 2).exists());
    }

    #[test]
    fn image_without_bytes_is_left_out_and_counted() {
        let root = tempfile::tempdir().unwrap();
        let (engine, images) = multimodal_engine(root.path());
        let source = shots(&[]);

        let stats = engine.ingest("history", &source, &|_| {}).unwrap();

        assert_eq!(source.reads.get(), 1);
        assert_eq!(stats.chunks, 1);
        assert_eq!(stats.skipped_assets, 1);
        assert_eq!(images.load(std::sync::atomic::Ordering::SeqCst), 0);
        engine.reload().unwrap();
        let runtime = engine.runtime().unwrap();
        let ids: Vec<&str> = runtime.chunks.iter().map(|c| c.id).collect();
        assert_eq!(ids, ["history:note:0"]);
    }

    #[test]
    fn image_with_other_bytes_than_its_hash_fails_the_publish() {
        let root = tempfile::tempdir().unwrap();
        let (engine, _) = multimodal_engine(root.path());
        let source = shots(&[("shot-1", b"other bytes")]);

        let err = engine
            .publish("history", &source, None, &|_| {})
            .unwrap_err();

        assert!(
            format!("{err:#}").contains("asset shot-1 of document history:shot has sha256"),
            "{err:#}"
        );
        assert_eq!(engine.summary().unwrap().chunks, 0);
    }

    #[test]
    fn keyword_engine_never_reads_image_bytes() {
        let root = tempfile::tempdir().unwrap();
        let engine = Engine::open(history_config(root.path()), None).unwrap();
        let source = shots(&[("shot-1", RED_PNG)]);

        let stats = engine.ingest("history", &source, &|_| {}).unwrap();

        assert_eq!(source.reads.get(), 0);
        assert_eq!((stats.chunks, stats.skipped_assets), (2, 0));
    }

    #[test]
    fn keyword_generation_has_no_vectors_and_reloads_without_an_embedder() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg.clone(), None).unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();

        let id = manifest::read_current(&index_dir).unwrap().unwrap();
        let generation = manifest::generation_dir(&index_dir, &id);
        let mut files: Vec<String> = std::fs::read_dir(&generation)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        assert_eq!(
            files,
            vec![
                manifest::FILE_BM25,
                manifest::FILE_CHUNKS,
                manifest::FILE_MANIFEST
            ]
        );
        assert!(!embed::cache::cache_dir(&index_dir).exists());
        let written = manifest::Manifest::read(&generation).unwrap();
        assert_eq!(written.index_kind, manifest::INDEX_KIND_NONE);
        assert_eq!(written.embedder, None);

        let reopened = Engine::open(cfg.clone(), None).unwrap();
        assert_eq!(reopened.summary().unwrap().chunks, 1);
        let Err(err) = Engine::open(cfg, Some(Box::new(DummyEmbedder))) else {
            panic!("an embedder engine must not serve a keyword generation");
        };
        assert!(format!("{err:#}").contains("manifest has no embedder"));
    }

    fn files_under(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files.extend(files_under(&path));
            } else {
                files.push(path);
            }
        }
        files
    }

    fn containing(files: &[std::path::PathBuf], needle: &[u8]) -> Vec<std::path::PathBuf> {
        files
            .iter()
            .filter(|path| {
                std::fs::read(path)
                    .unwrap()
                    .windows(needle.len())
                    .any(|window| window == needle)
            })
            .cloned()
            .collect()
    }

    #[test]
    fn deleted_record_leaves_no_file_under_the_index_at_the_next_publish() {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = history_config(root.path());
        cfg.data.retain_generations = std::num::NonZeroUsize::MIN;
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg, Some(Box::new(DummyEmbedder))).unwrap();
        let kept = "alpha kept text";
        let deleted = "zqxdeleted unique text";
        engine
            .publish(
                "history",
                &Docs(vec![doc("a", kept), doc("b", deleted)]),
                None,
                &|_| {},
            )
            .unwrap();
        let keys = embed::cache::Keys::new(&DummyEmbedder);
        let before = files_under(&index_dir);
        assert!(!containing(&before, deleted.as_bytes()).is_empty());
        assert!(!containing(&before, &keys.text("", deleted)).is_empty());

        engine
            .publish("history", &Docs(vec![doc("a", kept)]), None, &|_| {})
            .unwrap();

        let after = files_under(&index_dir);
        assert!(embed::cache::cache_dir(&index_dir).is_dir());
        assert!(!containing(&after, &keys.text("", kept)).is_empty());
        assert_eq!(
            containing(&after, deleted.as_bytes()),
            Vec::<std::path::PathBuf>::new()
        );
        assert_eq!(
            containing(&after, &keys.text("", deleted)),
            Vec::<std::path::PathBuf>::new()
        );
    }

    #[test]
    fn empty_marked_publish_keeps_the_mark() {
        let root = tempfile::tempdir().unwrap();
        let engine =
            Engine::open(history_config(root.path()), Some(Box::new(DummyEmbedder))).unwrap();
        engine
            .publish(
                "history",
                &Docs(vec![doc("a", "alpha")]),
                Some("1".into()),
                &|_| {},
            )
            .unwrap();

        let summary = engine
            .publish("history", &Docs(Vec::new()), Some("2".into()), &|_| {})
            .unwrap();

        assert_eq!(summary.chunks, 0);
        assert!(summary.generation.is_some());
        assert_eq!(engine.mark().unwrap().as_deref(), Some("2"));
    }

    fn doc_in(index_id: &str, record_id: &str, content: &str) -> models::Document {
        models::Document {
            id: format!("{index_id}:{record_id}"),
            index_id: index_id.into(),
            ..doc(record_id, content)
        }
    }

    fn indexes_config(root: &std::path::Path, ids: &[&str]) -> Config {
        let mut cfg = history_config(root);
        cfg.indexes = ids
            .iter()
            .map(|id| config::IndexConfig {
                id: (*id).into(),
                connector: "document".into(),
                metadata_indexes: Vec::new(),
            })
            .collect();
        cfg
    }

    fn contents(engine: &Engine) -> Vec<String> {
        let runtime = engine.runtime().unwrap();
        runtime
            .chunks
            .iter()
            .map(|c| c.content.to_string())
            .collect()
    }

    #[test]
    fn scoped_publish_keeps_an_index_the_configuration_no_longer_names() {
        let root = tempfile::tempdir().unwrap();
        let engine = Engine::open(
            indexes_config(root.path(), &["alpha", "bravo"]),
            Some(Box::new(DummyEmbedder)),
        )
        .unwrap();
        let source = Docs(vec![
            doc_in("alpha", "a", "alpha one"),
            doc_in("bravo", "b", "bravo one"),
        ]);
        engine.publish("alpha", &source, None, &|_| {}).unwrap();
        engine.publish("bravo", &source, None, &|_| {}).unwrap();
        drop(engine);
        let mut cfg = indexes_config(root.path(), &["alpha"]);
        cfg.data.retain_generations = std::num::NonZeroUsize::MIN;
        let engine = Engine::open(cfg, Some(Box::new(DummyEmbedder))).unwrap();

        let source = Docs(vec![doc_in("alpha", "a", "alpha two")]);
        let summary = engine.publish("alpha", &source, None, &|_| {}).unwrap();

        assert_eq!(summary.chunks, 2);
        assert_eq!(contents(&engine), ["bravo one", "alpha two"]);
    }

    #[test]
    fn activate_moves_current_only_under_the_reload_lock() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg, Some(Box::new(DummyEmbedder))).unwrap();
        let source = Docs(vec![doc("a", "alpha")]);
        let first = engine
            .publish("history", &source, Some("1".into()), &|_| {})
            .unwrap()
            .generation
            .unwrap();
        let second = engine
            .publish("history", &source, Some("2".into()), &|_| {})
            .unwrap()
            .generation;

        std::thread::scope(|scope| {
            let held = engine.reload_mutex.lock().unwrap();
            let activate = scope.spawn(|| engine.activate(&first));
            std::thread::sleep(std::time::Duration::from_millis(200));
            // A publish holding the reload lock must see the pointer it wrote.
            assert_eq!(manifest::read_current(&index_dir).unwrap(), second);
            drop(held);
            activate.join().unwrap().unwrap();
        });

        assert_eq!(manifest::read_current(&index_dir).unwrap(), Some(first));
        assert_eq!(engine.mark().unwrap().as_deref(), Some("1"));
    }

    #[test]
    fn continuation_returns_no_hit_of_an_index_the_caller_lost() {
        let both = ["alpha".to_string(), "bravo".to_string()];
        let root = tempfile::tempdir().unwrap();
        let engine = Engine::open(
            indexes_config(root.path(), &["alpha", "bravo"]),
            Some(Box::new(DummyEmbedder)),
        )
        .unwrap();
        let source = Docs(vec![
            doc_in("alpha", "a", "shared word"),
            doc_in("bravo", "b", "shared word"),
        ]);
        engine.publish("alpha", &source, None, &|_| {}).unwrap();
        engine.publish("bravo", &source, None, &|_| {}).unwrap();
        let runtime = engine.runtime().unwrap();
        let bravo = runtime
            .chunks
            .iter()
            .position(|c| c.index_id == "bravo")
            .unwrap();
        let mut q = query("hybrid", "shared");
        q.index = None;
        q.cursor = Some(
            query::cursor::SnapshotCursor {
                generation_id: runtime.manifest.as_ref().unwrap().generation_id.clone(),
                digest: search::snapshot_digest(&q),
                scope: search::scope_digest(Some(&both)),
                total_matches: None,
                tail: vec![query::cursor::TailEntry {
                    order_key: bravo,
                    dense: 0.0,
                    bm25: 0.0,
                    rrf: 0.0,
                    rerank: 0.5,
                }],
            }
            .encode(),
        );

        let output = engine.search(&q, Some(&both)).unwrap();
        assert_eq!(output.hits[0].result.index_id, "bravo");
        let err = engine.search(&q, Some(&both[..1])).unwrap_err();
        assert!(format!("{err:#}").starts_with("gone:"), "{err:#}");
    }

    #[test]
    fn snapshot_continuation_of_permitted_hits_ends_when_the_scope_changed() {
        let both = ["alpha".to_string(), "bravo".to_string()];
        let root = tempfile::tempdir().unwrap();
        let engine = Engine::open(
            indexes_config(root.path(), &["alpha", "bravo"]),
            Some(Box::new(DummyEmbedder)),
        )
        .unwrap();
        let source = Docs(vec![
            doc_in("alpha", "a", "shared word"),
            doc_in("bravo", "b", "shared word"),
        ]);
        engine.publish("alpha", &source, None, &|_| {}).unwrap();
        engine.publish("bravo", &source, None, &|_| {}).unwrap();
        let runtime = engine.runtime().unwrap();
        let alpha = runtime
            .chunks
            .iter()
            .position(|c| c.index_id == "alpha")
            .unwrap();
        let mut q = query("hybrid", "shared");
        q.index = None;
        q.total_matches = Some(true);
        // Minted for both indexes: its count of 2 includes the bravo hit of
        // the first page, and its tail holds only the alpha hit.
        q.cursor = Some(
            query::cursor::SnapshotCursor {
                generation_id: runtime.manifest.as_ref().unwrap().generation_id.clone(),
                digest: search::snapshot_digest(&q),
                scope: search::scope_digest(Some(&both)),
                total_matches: Some(2),
                tail: vec![query::cursor::TailEntry {
                    order_key: alpha,
                    dense: 0.0,
                    bm25: 0.0,
                    rrf: 0.0,
                    rerank: 0.5,
                }],
            }
            .encode(),
        );

        let output = engine.search(&q, Some(&both)).unwrap();
        assert_eq!(
            (
                output.hits[0].result.index_id.as_str(),
                output.total_matches
            ),
            ("alpha", Some(2))
        );
        let err = engine.search(&q, Some(&both[..1])).unwrap_err();
        assert!(format!("{err:#}").starts_with("gone:"), "{err:#}");
    }

    #[test]
    fn positional_page_carries_the_cursor_of_the_next_page() {
        let root = tempfile::tempdir().unwrap();
        let engine =
            Engine::open(history_config(root.path()), Some(Box::new(DummyEmbedder))).unwrap();
        let source = Docs(vec![doc("a", "shared word"), doc("b", "shared word")]);
        engine.publish("history", &source, None, &|_| {}).unwrap();
        let mut q = query("lexical", "shared");
        q.n = 1;

        let first = engine.search(&q, None).unwrap();
        assert!(first.has_more);
        q.cursor = Some(first.next_cursor.expect("a page with more mints a cursor"));
        let second = engine.search(&q, None).unwrap();

        assert_ne!(
            first.hits[0].result.record_id,
            second.hits[0].result.record_id
        );
        assert!(!second.has_more);
        assert_eq!(second.next_cursor, None);
    }

    #[test]
    fn empty_publish_removes_the_embed_cache() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let cache = embed::cache::cache_dir(&cfg.index_dir());
        let engine = Engine::open(cfg, Some(Box::new(DummyEmbedder))).unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        assert!(cache.is_dir());

        let summary = engine
            .publish("history", &Docs(Vec::new()), None, &|_| {})
            .unwrap();

        assert_eq!(summary.chunks, 0);
        assert!(!cache.exists());
    }

    /// Two documents that declare one image under different asset ids.
    fn twins(served: &[&str]) -> Shots {
        let mut docs = Vec::new();
        for (record, asset) in [("a", "x"), ("b", "y")] {
            let mut twin = doc(record, "");
            twin.assets = vec![png(asset, RED_PNG)];
            docs.push(twin);
        }
        Shots {
            docs,
            bytes: served
                .iter()
                .map(|key| ((*key).to_string(), RED_PNG.to_vec()))
                .collect(),
            reads: std::cell::Cell::new(0),
        }
    }

    #[test]
    fn each_document_decides_whether_its_image_is_served() {
        for (served, kept) in [
            ("history:b/y", "history:b:0"),
            ("history:a/x", "history:a:0"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let (engine, images) = multimodal_engine(root.path());
            let source = twins(&[served]);

            let summary = engine.publish("history", &source, None, &|_| {}).unwrap();

            assert_eq!(summary.chunks, 1, "{served}");
            assert_eq!(source.reads.get(), 2, "{served}");
            let runtime = engine.runtime().unwrap();
            let ids: Vec<&str> = runtime.chunks.iter().map(|c| c.id).collect();
            assert_eq!(ids, [kept], "{served}");
            assert_eq!(images.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn scoped_publish_keeps_images_of_another_index_after_an_activation() {
        let root = tempfile::tempdir().unwrap();
        let images = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut cfg = indexes_config(root.path(), &["history", "saved"]);
        cfg.data.retain_generations = std::num::NonZeroUsize::new(3).unwrap();
        let engine = Engine::open(
            cfg,
            Some(Box::new(Multimodal {
                images: images.clone(),
            })),
        )
        .unwrap();
        let with_image = engine
            .publish("history", &shots(&[("shot-1", RED_PNG)]), None, &|_| {})
            .unwrap()
            .generation
            .unwrap();
        engine
            .publish("history", &Docs(vec![doc("note", "notes")]), None, &|_| {})
            .unwrap();
        engine.activate(&with_image).unwrap();

        let saved = Shots {
            docs: vec![doc_in("saved", "s", "saved note")],
            bytes: HashMap::new(),
            reads: std::cell::Cell::new(0),
        };
        let summary = engine.publish("saved", &saved, None, &|_| {}).unwrap();

        assert_eq!(summary.chunks, 3);
        assert_eq!(saved.reads.get(), 0);
        assert_eq!(images.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            engine.vectors(&["shot"]).unwrap()[0].chunks[0].vector,
            [1.0, 0.0]
        );
    }

    #[test]
    fn scoped_publish_fails_when_an_image_of_another_index_has_no_vector() {
        let root = tempfile::tempdir().unwrap();
        let cfg = indexes_config(root.path(), &["history", "saved"]);
        let keyword = Engine::open(cfg.clone(), None).unwrap();
        let written = keyword
            .publish("history", &shots(&[("shot-1", RED_PNG)]), None, &|_| {})
            .unwrap()
            .generation;
        let embedder = Multimodal {
            images: Arc::default(),
        };

        let err = pipeline::run(
            pipeline::Input {
                cfg: &cfg,
                registry: keyword.registry(),
                embedder: Some(&embedder),
                source: &Docs(vec![doc_in("saved", "s", "saved note")]),
                index: Some("saved"),
                force: false,
                mark: None,
            },
            &|_| {},
        )
        .err()
        .expect("the image of history has no vector and no bytes");

        assert!(
            format!("{err:#}").contains("image shot-1 of document history:shot in index history"),
            "{err:#}"
        );
        assert_eq!(manifest::read_current(&cfg.index_dir()).unwrap(), written);
    }

    /// Records the image bytes of each embed call.
    struct Budgeted {
        calls: Arc<Mutex<Vec<usize>>>,
    }

    impl Embedder for Budgeted {
        fn provider(&self) -> &str {
            "budgeted"
        }
        fn model(&self) -> &str {
            "b"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![0.0, 1.0]; texts.len()])
        }
        fn embed_inputs(
            &self,
            inputs: &[embed::Input<'_>],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
            _progress: &dyn Fn(usize, usize),
        ) -> Result<Vec<Vec<f32>>> {
            let bytes = inputs
                .iter()
                .flat_map(|input| &input.parts)
                .map(|part| match part {
                    embed::Part::Image { bytes, .. } => bytes.len(),
                    embed::Part::Text(_) => 0,
                })
                .sum();
            self.calls.lock().unwrap().push(bytes);
            Ok(vec![vec![1.0, 0.0]; inputs.len()])
        }
    }

    #[test]
    fn publish_holds_image_bytes_up_to_the_budget_per_embed_call() {
        let root = tempfile::tempdir().unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let engine = Engine::open(
            history_config(root.path()),
            Some(Box::new(Budgeted {
                calls: calls.clone(),
            })),
        )
        .unwrap();
        let size = 11 << 20;
        let mut source = Shots {
            docs: Vec::new(),
            bytes: HashMap::new(),
            reads: std::cell::Cell::new(0),
        };
        for i in 0..3u8 {
            let bytes = vec![i; size];
            let mut shot = doc(&format!("shot{i}"), "");
            shot.assets = vec![png("image", &bytes)];
            source.docs.push(shot);
            source.bytes.insert(format!("history:shot{i}/image"), bytes);
        }
        source.docs.push(doc("note", "a note"));

        let summary = engine.publish("history", &source, None, &|_| {}).unwrap();

        assert_eq!(summary.chunks, 4);
        assert!(2 * size <= ingest::pipeline::IMAGE_BYTES_PER_EMBED);
        assert_eq!(*calls.lock().unwrap(), [0, 2 * size, size]);
    }

    fn active_generation(index_dir: &std::path::Path) -> std::path::PathBuf {
        let id = manifest::read_current(index_dir).unwrap().unwrap();
        manifest::generation_dir(index_dir, &id)
    }

    /// Remove `embedder.identity` from the active manifest, as the engine
    /// wrote it before identity version 1.
    fn strip_identity(index_dir: &std::path::Path) -> std::path::PathBuf {
        let path = active_generation(index_dir).join(manifest::FILE_MANIFEST);
        let mut written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        written["embedder"]
            .as_object_mut()
            .unwrap()
            .remove("identity")
            .unwrap();
        std::fs::write(&path, serde_json::to_vec(&written).unwrap()).unwrap();
        path
    }

    fn written_identity(path: &std::path::Path) -> Option<u64> {
        let written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        written["embedder"]["identity"].as_u64()
    }

    #[test]
    fn old_native_generation_is_served_and_gets_its_identity_at_the_next_publish() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg.clone(), Some(Box::new(DummyEmbedder))).unwrap();
        let source = Docs(vec![doc("a", "alpha"), doc("b", "bravo")]);
        engine.publish("history", &source, None, &|_| {}).unwrap();
        drop(engine);
        let path = strip_identity(&index_dir);

        let engine = Engine::open(cfg, Some(Box::new(DummyEmbedder))).unwrap();

        let output = engine.search(&query("semantic", "alpha"), None).unwrap();
        assert_eq!(output.hits.len(), 2);
        assert_eq!(output.degraded, None);
        assert_eq!(
            written_identity(&path),
            None,
            "open does not rewrite the manifest"
        );
        engine.publish("history", &source, None, &|_| {}).unwrap();
        let next = active_generation(&index_dir).join(manifest::FILE_MANIFEST);
        assert_eq!(written_identity(&next), Some(u64::from(manifest::IDENTITY)));
    }

    /// The provider and model of [`DummyEmbedder`] with one dimension.
    struct OneDummy;

    impl Embedder for OneDummy {
        fn provider(&self) -> &str {
            "dummy"
        }
        fn model(&self) -> &str {
            "dummy"
        }
        fn dim(&self) -> usize {
            1
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![1.0]; texts.len()])
        }
    }

    #[test]
    fn old_native_generation_is_refused_to_a_tiling_embedder_of_its_model() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let engine = Engine::open(cfg.clone(), Some(Box::new(DummyEmbedder))).unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        drop(engine);
        strip_identity(&cfg.index_dir());

        let Err(err) = Engine::open(cfg, Some(tile(OneDummy, 2))) else {
            panic!("native rows must not be served to a tiling embedder");
        };
        assert_rebuild(&err);
    }

    /// Embeds every input to `self.0` equal values, as tiling a one-value
    /// vector writes them.
    struct Repeat(usize);

    impl Embedder for Repeat {
        fn provider(&self) -> &str {
            "repeat"
        }
        fn model(&self) -> &str {
            "r"
        }
        fn dim(&self) -> usize {
            self.0
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0 / (self.0 as f32).sqrt(); self.0])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![
                vec![1.0 / (self.0 as f32).sqrt(); self.0];
                texts.len()
            ])
        }
    }

    #[test]
    fn old_tiled_generation_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg.clone(), Some(Box::new(Repeat(2)))).unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        drop(engine);
        strip_identity(&index_dir);

        let Err(err) = Engine::open(cfg.clone(), Some(Box::new(Repeat(2)))) else {
            panic!("rows that repeat as tiling writes them must not be served");
        };
        assert_rebuild(&err);
        // The configuration that wrote them gets the same instruction, also
        // for a generation of identity version 1, which named the tiling in
        // the model.
        let Err(err) = Engine::open(cfg.clone(), Some(tile(Repeat(1), 2))) else {
            panic!("an old generation must not be served to a tiling embedder");
        };
        assert_rebuild(&err);
        set_embedder(&index_dir, "r+tile1", 1);
        let Err(err) = Engine::open(cfg.clone(), Some(tile(Repeat(1), 2))) else {
            panic!("a version 1 generation must not be served to a tiling embedder");
        };
        assert_rebuild(&err);

        store::clear_index(&index_dir).unwrap();
        let engine = Engine::open(cfg, Some(Box::new(Repeat(2)))).unwrap();
        let summary = engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        assert_eq!(summary.chunks, 1);
    }

    fn assert_rebuild(err: &anyhow::Error) {
        assert!(err.downcast_ref::<manifest::Rebuild>().is_some(), "{err:#}");
        assert!(
            format!("{err:#}").contains("ragrep ingest --force"),
            "{err:#}"
        );
    }

    fn tile(inner: impl Embedder + 'static, dim: usize) -> Box<dyn Embedder> {
        embed::expand::wrap(
            Box::new(inner),
            embed::expand::Plan::from_config(Some(dim), Some("tile")).unwrap(),
        )
        .unwrap()
    }

    /// Rewrite the active manifest's embedder model and identity version.
    fn set_embedder(index_dir: &std::path::Path, model: &str, identity: u32) {
        let path = active_generation(index_dir).join(manifest::FILE_MANIFEST);
        let mut written: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        written["embedder"]["model"] = model.into();
        written["embedder"]["identity"] = identity.into();
        written["embedder"]
            .as_object_mut()
            .unwrap()
            .remove("tiled_from");
        written["chunks"]["format"] = "bin".into();
        std::fs::write(&path, serde_json::to_vec(&written).unwrap()).unwrap();
    }

    /// Embeds a text that contains "tiled" to a vector of four equal values,
    /// as tiling a one-value vector writes it, and other texts natively.
    struct Mixed;

    impl Embedder for Mixed {
        fn provider(&self) -> &str {
            "mixed"
        }
        fn model(&self) -> &str {
            "m"
        }
        fn dim(&self) -> usize {
            4
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![0.6, 0.8, 0.0, 0.0])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|text| match text.contains("tiled") {
                    true => vec![0.5; 4],
                    false => vec![0.6, 0.8, 0.0, 0.0],
                })
                .collect())
        }
    }

    #[test]
    fn old_generation_with_one_tiled_row_among_native_rows_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let docs: Vec<_> = (0..40)
            .map(|i| match i {
                21 => doc(&format!("d{i:02}"), "tiled note"),
                _ => doc(&format!("d{i:02}"), &format!("note {i}")),
            })
            .collect();
        let engine = Engine::open(cfg.clone(), Some(Box::new(Mixed))).unwrap();
        engine
            .publish("history", &Docs(docs), None, &|_| {})
            .unwrap();
        drop(engine);
        strip_identity(&index_dir);
        let rows = crate::index::flat::Flat::open(
            &active_generation(&index_dir).join("embeddings.bin"),
            4,
        )
        .unwrap();
        let tiled: Vec<usize> = (0..rows.n)
            .filter(|&i| embed::expand::tiled(rows.row(i)))
            .collect();
        // The rows the sampled proof of identity version 1 read.
        let sampled: Vec<usize> = (0..16).chain((0..16).map(|i| i * rows.n / 16)).collect();
        assert_eq!(tiled.len(), 1);
        assert!(!sampled.contains(&tiled[0]), "tiled row {}", tiled[0]);

        let Err(err) = Engine::open(cfg, Some(Box::new(Mixed))) else {
            panic!("a generation with a tiled row must not be served as native");
        };
        assert_rebuild(&err);
    }

    /// Embeds like `Repeat(2)` under the model name that identity version 1
    /// gave to `r` tiled from one value.
    struct Alias;

    impl Embedder for Alias {
        fn provider(&self) -> &str {
            "repeat"
        }
        fn model(&self) -> &str {
            "r+tile1"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
            Repeat(2).embed_query(text)
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            batch_size: usize,
            checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Repeat(2).embed_documents(texts, batch_size, checkpoint)
        }
    }

    #[test]
    fn tiled_generation_is_not_served_to_a_native_embedder_of_its_old_model_name() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let engine = Engine::open(cfg.clone(), Some(tile(Repeat(1), 2))).unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        drop(engine);

        for native in [Box::new(Repeat(2)) as Box<dyn Embedder>, Box::new(Alias)] {
            let model = native.model().to_string();
            assert!(Engine::open(cfg.clone(), Some(native)).is_err(), "{model}");
        }
        assert!(Engine::open(cfg, Some(tile(Repeat(1), 2))).is_ok());
    }

    #[test]
    fn tiled_generation_uses_a_format_the_version_one_reader_rejects() {
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum VersionOneChunksFormat {
            Msgpack,
            Bin,
        }

        let root = tempfile::tempdir().unwrap();
        let source = Docs(vec![doc("a", "alpha")]);
        for (name, embedder, old_reader_accepts) in [
            ("native", Box::new(DummyEmbedder) as Box<dyn Embedder>, true),
            ("tiled", tile(OneDummy, 2), false),
        ] {
            let cfg = history_config(&root.path().join(name));
            let index_dir = cfg.index_dir();
            let engine = Engine::open(cfg, Some(embedder)).unwrap();
            engine.publish("history", &source, None, &|_| {}).unwrap();
            let path = active_generation(&index_dir).join(manifest::FILE_MANIFEST);
            let written: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(
                serde_json::from_value::<VersionOneChunksFormat>(
                    written["chunks"]["format"].clone()
                )
                .is_ok(),
                old_reader_accepts,
                "{name}"
            );
        }
    }

    #[test]
    fn tiled_rebuild_removes_version_one_document_and_query_cache_files() {
        legacy_cache_rebuild(Some(1), tile(OneDummy, 2).as_ref());
    }

    #[test]
    fn native_rebuild_removes_tiled_document_and_query_cache_files() {
        legacy_cache_rebuild(Some(1), &DummyEmbedder);
        legacy_cache_rebuild(None, &DummyEmbedder);
    }

    fn legacy_cache_rebuild(legacy_identity: Option<u32>, embedder: &dyn Embedder) {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg.clone(), Some(tile(OneDummy, 2))).unwrap();
        let source = Docs(vec![doc("a", "alpha")]);
        engine.publish("history", &source, None, &|_| {}).unwrap();
        drop(engine);
        if let Some(version) = legacy_identity {
            set_embedder(&index_dir, "dummy+tile1", version);
        }

        let legacy = [
            index_dir.join("embed_cache/dummy--dummy+tile1--2.bin"),
            index_dir.join("embed_cache/dummy--dummy+tile1.bin"),
            index_dir.join("query_cache/dummy--dummy+tile1--2--i1.bin"),
            index_dir.join("query_cache/dummy--dummy+tile1.bin"),
        ];
        for path in &legacy {
            embed::cache::write_entries(path, 2, &HashMap::from([([0; 32], vec![0.5; 2])]))
                .unwrap();
        }

        let registry = IndexRegistry::from_config(&cfg.indexes).unwrap();
        pipeline::run(
            pipeline::Input {
                cfg: &cfg,
                registry: &registry,
                embedder: Some(embedder),
                source: &source,
                index: None,
                force: true,
                mark: None,
            },
            &|_| {},
        )
        .unwrap();

        let remaining: Vec<_> = legacy.iter().filter(|path| path.exists()).collect();
        assert!(remaining.is_empty(), "{remaining:?}");
        assert!(embed::cache::cache_path(&index_dir, "dummy", "dummy", 2).is_file());
    }

    /// The key of the text `text` of an untitled chunk in key format
    /// `format` (2 or 3, which share a layout), for an embedder with the
    /// default task format and document text.
    fn old_key(
        format: u32,
        provider: &str,
        model: &str,
        dim: u64,
        text: &str,
    ) -> embed::cache::Hash {
        use sha2::Digest;
        let field = |h: &mut sha2::Sha256, value: &str| {
            h.update((value.len() as u64).to_le_bytes());
            h.update(value.as_bytes());
        };
        let mut h = sha2::Sha256::new();
        h.update(format.to_le_bytes());
        field(&mut h, provider);
        field(&mut h, model);
        h.update(dim.to_le_bytes());
        field(&mut h, "raw");
        h.update([0]);
        field(&mut h, text);
        h.finalize().into()
    }

    /// Publish one note over a cache that holds `vector` under the key of
    /// its text in key `format`; the vector the note gets and the embed
    /// calls made.
    fn publish_over_old_entry(
        format: u32,
        vector: Vec<f32>,
        tiled: bool,
    ) -> (Vec<f32>, Vec<usize>) {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        embed::cache::write_entries(
            &embed::cache::cache_path(&cfg.index_dir(), "budgeted", "b", 2),
            2,
            &HashMap::from([(
                old_key(format, "budgeted", "b", 2, "quarterly taxes"),
                vector,
            )]),
        )
        .unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let budgeted = Budgeted {
            calls: calls.clone(),
        };
        let embedder: Box<dyn Embedder> = match tiled {
            true => Box::new(Halved(budgeted)),
            false => Box::new(budgeted),
        };
        let engine = Engine::open(cfg, Some(embedder)).unwrap();

        engine
            .publish(
                "history",
                &Docs(vec![doc("note", "quarterly taxes")]),
                None,
                &|_| {},
            )
            .unwrap();

        let vector = engine.vectors(&["note"]).unwrap()[0].chunks[0]
            .vector
            .clone();
        let calls = calls.lock().unwrap().clone();
        (vector, calls)
    }

    /// [`Budgeted`] reporting that it tiles one-value vectors to its two.
    struct Halved(Budgeted);

    impl Embedder for Halved {
        fn provider(&self) -> &str {
            self.0.provider()
        }
        fn model(&self) -> &str {
            self.0.model()
        }
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn tiled_from(&self) -> Option<usize> {
            Some(1)
        }
        fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
            self.0.embed_query(text)
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            batch_size: usize,
            checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            self.0.embed_documents(texts, batch_size, checkpoint)
        }
        fn embed_inputs(
            &self,
            inputs: &[embed::Input<'_>],
            batch_size: usize,
            checkpoint: Option<&std::path::Path>,
            progress: &dyn Fn(usize, usize),
        ) -> Result<Vec<Vec<f32>>> {
            self.0
                .embed_inputs(inputs, batch_size, checkpoint, progress)
        }
    }

    #[test]
    fn native_cache_entry_of_a_previous_key_format_is_reused() {
        for format in [2, 3] {
            let (vector, calls) = publish_over_old_entry(format, vec![0.6, 0.8], false);

            assert_eq!(vector, [0.6, 0.8], "format {format}");
            assert_eq!(calls, Vec::<usize>::new(), "format {format}");
        }
    }

    #[test]
    fn tiled_cache_entry_of_a_previous_key_format_misses() {
        for format in [2, 3] {
            let (vector, calls) = publish_over_old_entry(format, vec![0.6, 0.6], false);

            assert_eq!(vector, [1.0, 0.0], "format {format}");
            assert_eq!(calls, [0], "format {format}");
        }
    }

    #[test]
    fn tiling_embedder_reuses_no_cache_entry_of_a_previous_key_format() {
        for format in [2, 3] {
            let (vector, calls) = publish_over_old_entry(format, vec![0.6, 0.8], true);

            assert_eq!(vector, [1.0, 0.0], "format {format}");
            assert_eq!(calls, [0], "format {format}");
        }
    }

    #[test]
    fn empty_publish_removes_embed_checkpoints() {
        let root = tempfile::tempdir().unwrap();
        let cfg = history_config(root.path());
        let index_dir = cfg.index_dir();
        let engine = Engine::open(cfg, Some(Box::new(DummyEmbedder))).unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        let identity = manifest::EmbedderManifest::from(&DummyEmbedder as &dyn Embedder);
        let checkpoints = [
            embed::checkpoint::path(&index_dir, &identity),
            index_dir.join(".embed_checkpoint.bin"),
        ];
        for path in &checkpoints {
            std::fs::write(path, b"vectors of a failed run").unwrap();
        }

        engine
            .publish("history", &Docs(Vec::new()), None, &|_| {})
            .unwrap();

        for path in &checkpoints {
            assert!(!path.exists(), "{}", path.display());
        }
    }

    #[test]
    fn cached_image_vector_is_left_out_when_the_source_withholds_the_image() {
        let root = tempfile::tempdir().unwrap();
        let (engine, images) = multimodal_engine(root.path());
        engine
            .publish("history", &shots(&[("shot-1", RED_PNG)]), None, &|_| {})
            .unwrap();

        let withheld = shots(&[]);
        let stats = engine.ingest("history", &withheld, &|_| {}).unwrap();

        assert_eq!((stats.chunks, stats.skipped_assets), (1, 1));
        assert_eq!(withheld.reads.get(), 0);
        assert_eq!(images.load(std::sync::atomic::Ordering::SeqCst), 1);
        engine.reload().unwrap();
        let runtime = engine.runtime().unwrap();
        let ids: Vec<&str> = runtime.chunks.iter().map(|c| c.id).collect();
        assert_eq!(ids, ["history:note:0"]);
    }

    fn two_index_engine(root: &std::path::Path) -> Engine {
        let engine = Engine::open(
            indexes_config(root, &["history", "saved"]),
            Some(Box::new(DummyEmbedder)),
        )
        .unwrap();
        engine
            .publish("history", &Docs(vec![doc("a", "alpha")]), None, &|_| {})
            .unwrap();
        engine
    }

    #[test]
    fn preserved_chunk_keeps_its_row_over_a_cache_entry_of_its_key() {
        let root = tempfile::tempdir().unwrap();
        let engine = two_index_engine(root.path());
        let index_dir = engine.config().index_dir();
        let runtime = engine.runtime().unwrap();
        let chunk = runtime.chunks.at(0);
        let key = embed::cache::Keys::new(&DummyEmbedder).text(chunk.title, chunk.content);
        drop(runtime);
        embed::cache::write_entries(
            &embed::cache::cache_path(&index_dir, "dummy", "dummy", 2),
            2,
            &HashMap::from([(key, vec![0.0, 1.0])]),
        )
        .unwrap();

        engine
            .publish(
                "saved",
                &Docs(vec![doc_in("saved", "s", "saved")]),
                None,
                &|_| {},
            )
            .unwrap();

        assert_eq!(
            engine.vectors(&["a"]).unwrap()[0].chunks[0].vector,
            [1.0, 0.0]
        );
    }

    #[test]
    fn scoped_ingest_refuses_tiling_change_even_at_the_same_output_dimension() {
        let root = tempfile::tempdir().unwrap();
        let cfg = indexes_config(root.path(), &["history", "saved"]);
        let tiled = Engine::open(cfg.clone(), Some(tile(OneDummy, 2))).unwrap();
        for (index, id) in [("history", "a"), ("saved", "s")] {
            tiled
                .publish(index, &Docs(vec![doc_in(index, id, id)]), None, &|_| {})
                .unwrap();
        }
        assert_ne!(
            tiled.vectors(&["a"]).unwrap()[0].chunks[0].vector,
            [1.0, 0.0]
        );
        drop(tiled);

        let native = DummyEmbedder;
        let registry = IndexRegistry::from_config(&cfg.indexes).unwrap();
        let initial = manifest::read_current(&cfg.index_dir()).unwrap();
        let replacement = Docs(vec![doc_in("saved", "s", "replacement")]);
        for force in [false, true] {
            let result = pipeline::run(
                pipeline::Input {
                    cfg: &cfg,
                    registry: &registry,
                    embedder: Some(&native),
                    source: &replacement,
                    index: Some("saved"),
                    force,
                    mark: None,
                },
                &|_| {},
            );
            let Err(error) = result else {
                panic!("Scoped ingest changed tiling");
            };
            assert!(error.to_string().contains("ragrep ingest --force"));
            assert_eq!(manifest::read_current(&cfg.index_dir()).unwrap(), initial);
        }

        pipeline::run(
            pipeline::Input {
                cfg: &cfg,
                registry: &registry,
                embedder: Some(&native),
                source: &Docs(vec![
                    doc_in("history", "a", "a"),
                    doc_in("saved", "s", "replacement"),
                ]),
                index: None,
                force: true,
                mark: None,
            },
            &|_| {},
        )
        .unwrap();

        let engine = Engine::open(cfg, Some(Box::new(native))).unwrap();
        let vectors = engine.vectors(&["a", "s"]).unwrap();
        assert_eq!(vectors.len(), 2);
        for record in vectors {
            assert_eq!(record.chunks[0].vector, [1.0, 0.0], "{}", record.record_id);
        }
    }

    #[test]
    fn direct_engine_search_returns_invalid_date_for_out_of_range_ages() {
        let root = tempfile::tempdir().unwrap();
        let engine = two_index_engine(root.path());
        for input in [
            "106751991167301d",
            "-106751991167301d",
            "9223372036854775807w",
            "-9223372036854775808d",
            "7日",
        ] {
            for (after, before) in [(Some(input.into()), None), (None, Some(input.into()))] {
                let query = search::Query {
                    after,
                    before,
                    ..query("grep", "alpha")
                };
                let err = engine.search(&query, None).unwrap_err();
                assert!(
                    err.to_string().starts_with("invalid date"),
                    "{input}: {err:#}"
                );
            }
        }
    }

    #[test]
    fn scoped_publish_fails_on_a_damaged_vector_file_of_the_active_generation() {
        let root = tempfile::tempdir().unwrap();
        let engine = two_index_engine(root.path());
        let index_dir = engine.config().index_dir();
        let written = manifest::read_current(&index_dir).unwrap();
        let path = active_generation(&index_dir).join(manifest::FILE_EMBEDDINGS);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&path, bytes).unwrap();

        let err = engine
            .publish(
                "saved",
                &Docs(vec![doc_in("saved", "s", "saved")]),
                None,
                &|_| {},
            )
            .unwrap_err();

        assert!(format!("{err:#}").contains("sha256 mismatch"), "{err:#}");
        assert_eq!(manifest::read_current(&index_dir).unwrap(), written);
    }

    #[test]
    fn scoped_publish_fails_on_changed_chunk_text_of_the_active_generation() {
        let root = tempfile::tempdir().unwrap();
        let engine = two_index_engine(root.path());
        let index_dir = engine.config().index_dir();
        let written = manifest::read_current(&index_dir).unwrap();
        let path = active_generation(&index_dir).join("chunks.bin");
        let mut bytes = std::fs::read(&path).unwrap();
        let at = bytes
            .windows(5)
            .position(|w| w == b"alpha")
            .expect("chunk text in chunks.bin");
        bytes[at..at + 5].copy_from_slice(b"omega");
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(
            store::load_chunks(&index_dir).unwrap().at(0).content,
            "omega",
            "the file still reads"
        );

        let err = engine
            .publish(
                "saved",
                &Docs(vec![doc_in("saved", "s", "saved")]),
                None,
                &|_| {},
            )
            .unwrap_err();

        assert!(format!("{err:#}").contains("sha256 mismatch"), "{err:#}");
        assert_eq!(manifest::read_current(&index_dir).unwrap(), written);
    }

    /// Embeds documents, and queries only while `up` is set.
    struct Flaky {
        up: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Embedder for Flaky {
        fn provider(&self) -> &str {
            "flaky"
        }
        fn model(&self) -> &str {
            "f"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            if self.up.load(std::sync::atomic::Ordering::SeqCst) {
                Ok(vec![1.0, 0.0])
            } else {
                anyhow::bail!("simulated embedder outage")
            }
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&std::path::Path>,
        ) -> Result<Vec<Vec<f32>>> {
            // Distinct rows, so a dense ranking differs from the BM25 one.
            Ok((0..texts.len())
                .map(|i| vec![1.0 / (i + 1) as f32, 0.5])
                .collect())
        }
    }

    #[test]
    fn page_ranked_by_bm25_in_an_outage_continues_by_bm25() {
        let root = tempfile::tempdir().unwrap();
        let up = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut cfg = history_config(root.path());
        cfg.retrieval.dense_kind = "flat".into();
        let engine = Engine::open(cfg, Some(Box::new(Flaky { up: up.clone() }))).unwrap();
        let source = Docs(vec![
            doc("a", "shared word"),
            doc("b", "shared"),
            doc("c", "shared word word"),
        ]);
        engine.publish("history", &source, None, &|_| {}).unwrap();
        let mut q = query("semantic", "word");
        q.n = 1;

        let first = engine.search(&q, None).unwrap();
        assert_eq!(first.degraded, Some(search::EMBED_UNAVAILABLE));
        q.cursor = first.next_cursor.clone();
        let down = engine.search(&q, None).unwrap();
        up.store(true, std::sync::atomic::Ordering::SeqCst);
        let back = engine.search(&q, None).unwrap();

        for page in [&down, &back] {
            assert_eq!(page.degraded, Some(search::EMBED_UNAVAILABLE));
            assert_eq!(page.hits.len(), 1);
            assert_ne!(
                page.hits[0].result.record_id,
                first.hits[0].result.record_id
            );
            assert!(!page.has_more, "only two documents hold the word");
        }
        assert_eq!(down.hits[0].result.record_id, back.hits[0].result.record_id);
    }

    #[test]
    fn positional_cursor_ends_when_the_allow_list_changes() {
        let root = tempfile::tempdir().unwrap();
        let engine = Engine::open(
            indexes_config(root.path(), &["alpha", "bravo"]),
            Some(Box::new(DummyEmbedder)),
        )
        .unwrap();
        let source = Docs(vec![
            doc_in("alpha", "a", "shared word"),
            doc_in("alpha", "b", "shared word"),
            doc_in("bravo", "c", "shared word"),
        ]);
        engine.publish("alpha", &source, None, &|_| {}).unwrap();
        engine.publish("bravo", &source, None, &|_| {}).unwrap();
        let both = ["alpha".to_string(), "bravo".to_string()];
        let mut q = query("lexical", "shared");
        q.index = None;
        q.n = 1;
        q.total_matches = Some(true);

        let first = engine.search(&q, Some(&both)).unwrap();
        assert_eq!(first.total_matches, Some(3));
        q.cursor = first.next_cursor;

        assert!(engine.search(&q, Some(&both)).is_ok());
        let err = engine.search(&q, Some(&both[..1])).unwrap_err();
        assert!(format!("{err:#}").starts_with("gone:"), "{err:#}");
    }
}
