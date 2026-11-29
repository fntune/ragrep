use std::sync::Arc;

use anyhow::{bail, Context as _, Result};
use serde::Deserialize;

use crate::index::chunks::Chunks;
use crate::index::metadata;
use crate::metrics::{self, timed_stage};
use crate::query::cursor::{self, Cursor};
use crate::query::{self, filters};
use crate::runtime;
use crate::Engine;

pub const DEFAULT_MODE: &str = "grep";
pub const DEFAULT_N: usize = 5;
pub const DEFAULT_CONTEXT: usize = 300;
/// `Output.degraded` of a page that BM25 ranked because the embedder was
/// unavailable.
pub const EMBED_UNAVAILABLE: &str = "embed_unavailable";

/// The caller's allow-list does not cover the requested index, or is empty
/// for an unscoped search.
#[derive(Debug, thiserror::Error)]
#[error("forbidden: index={index:?} not permitted")]
pub struct Forbidden {
    pub index: String,
}

/// Whether an allow-list admits a search pinned to `index`, or an unscoped
/// search when `index` is `None`.
pub fn permits(allow: &[String], index: Option<&str>) -> bool {
    let Some(index) = index else {
        return !allow.is_empty();
    };
    allow.iter().any(|allowed| allowed == index)
}

#[derive(Clone)]
struct CandidateSet {
    values: Arc<Vec<usize>>,
    bm25_key: Option<crate::index::bm25::CandidateScope>,
    grep_key: Option<query::GrepCandidateScope>,
    covers_filter: bool,
}

impl CandidateSet {
    fn indexed(candidates: metadata::Candidates) -> Self {
        let len = candidates.values.len();
        let id = candidates.id;
        Self {
            values: candidates.values,
            bm25_key: Some(crate::index::bm25::CandidateScope { id, len }),
            grep_key: Some(query::GrepCandidateScope { id, len }),
            covers_filter: true,
        }
    }

    fn computed(values: Vec<usize>) -> Self {
        Self {
            values: Arc::new(values),
            bm25_key: None,
            grep_key: None,
            covers_filter: false,
        }
    }

    fn index_base(base: &runtime::Positions) -> Self {
        Self {
            values: Arc::clone(&base.values),
            bm25_key: Some(base.bm25_scope),
            grep_key: Some(query::GrepCandidateScope {
                id: base.bm25_scope.id,
                len: base.bm25_scope.len,
            }),
            covers_filter: true,
        }
    }

    fn as_slice(&self) -> &[usize] {
        self.values.as_slice()
    }

    fn len(&self) -> usize {
        self.values.len()
    }
}

#[derive(Deserialize, Clone)]
pub struct Query {
    pub q: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_n")]
    pub n: usize,
    /// Pagination offset; skipped from the head of the result list. Mutex with
    /// `cursor`: callers must pass at most one.
    #[serde(default)]
    pub offset: usize,
    /// Opaque pagination cursor returned by a previous call. Encodes the
    /// generation id served from + the position of the last hit, so
    /// `(generation_id, score, order_key)` together resume the result list.
    /// Pagination covers at most the top `MAX_N` results (the retrieval depth
    /// ceiling); `has_more`/`next_cursor` stop at that boundary rather than
    /// advertising an unreachable page.
    pub cursor: Option<String>,
    /// Index to scope the search to. When omitted the search is unscoped
    /// (tenant allow-list, if any, still applies).
    pub index: Option<String>,
    pub filter: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    /// Typed metadata clauses, ANDed with `filter`/`after`/`before`. JSON
    /// bodies only; see [`filters::Clause`] for the shape.
    #[serde(default)]
    pub filters: Vec<filters::Clause>,
    #[serde(default = "default_context")]
    pub context: usize,
    #[serde(default)]
    pub full: bool,
    #[serde(default = "default_true")]
    pub scores: bool,
    #[serde(default)]
    pub metadata: bool,
    /// Compute `total_matches`.
    ///
    /// Semantic/hybrid default this off because it can require an O(n) filter
    /// scan. Grep defaults it on for compatibility, but callers may explicitly
    /// pass `total_matches=false` to stop after the requested page look-ahead
    /// instead of counting broad terms across the whole corpus.
    pub total_matches: Option<bool>,
    /// JSON requests can select a union of source IDs. Empty means none.
    pub source_ids: Option<Vec<String>>,
    /// Disable per-leg reranking when a caller performs one final rerank.
    #[serde(default = "default_true")]
    pub rerank: bool,
}

/// Hard ceiling on `?n=N` for search. Above this the request is 400'd to
/// avoid 30-second responses when callers send `n=1000000`.
const MAX_N: usize = 200;
/// Hard ceiling on `q` length to bound embedder cost / token use.
pub const MAX_QUERY_LEN: usize = 4096;

fn default_mode() -> String {
    DEFAULT_MODE.into()
}

fn default_n() -> usize {
    DEFAULT_N
}

fn default_context() -> usize {
    DEFAULT_CONTEXT
}

fn default_true() -> bool {
    true
}

pub fn include_total_matches(q: &Query) -> bool {
    q.total_matches.unwrap_or(q.mode == "grep")
}

pub fn has_candidate_restrictions(q: &Query) -> bool {
    q.filter.as_deref().is_some_and(|s| !s.is_empty())
        || q.after.is_some()
        || q.before.is_some()
        || q.source_ids.is_some()
        || !q.filters.is_empty()
}

#[derive(Debug)]
pub struct Output {
    pub query: String,
    pub mode: String,
    pub total_matches: Option<usize>,
    pub hits: Vec<query::Hit>,
    /// `Some("rerank_unavailable")` when hybrid served RRF order because the
    /// reranker failed after retries. `None` otherwise.
    pub degraded: Option<&'static str>,
    /// Active generation id at the time the search executed. Used to mint the
    /// next cursor and to compare against an incoming `cursor.generation_id`
    /// for the 410 Gone check. `None` when no generation is published.
    pub generation_id: Option<String>,
    /// True when a follow-up page exists. Set by `paginate`.
    pub has_more: bool,
    /// The cursor of the next page, `Some` exactly when `has_more` and a
    /// generation is published: a snapshot cursor carrying the ranked tail
    /// for reranked hybrid, else a positional cursor at the last hit.
    pub next_cursor: Option<String>,
}

pub struct Context {
    runtime: Arc<runtime::State>,
    query_embedding: Option<std::result::Result<Vec<f32>, String>>,
    shared_dense_search: bool,
    shared_bm25_scores: bool,
    dense_search_cache: Option<query::retrieve::DenseSearchCache>,
    bm25_score_cache: Option<query::retrieve::Bm25ScoreCache>,
}

impl Context {
    pub fn new(runtime: Arc<runtime::State>) -> Self {
        Self {
            runtime,
            query_embedding: None,
            shared_dense_search: false,
            shared_bm25_scores: false,
            dense_search_cache: None,
            bm25_score_cache: None,
        }
    }

    pub fn seed_embedding(&mut self, embedding: std::result::Result<Vec<f32>, String>) {
        self.query_embedding = Some(embedding);
    }

    pub fn seed_bm25_scores(&mut self, query: &str, scores: Arc<Vec<f32>>) {
        self.shared_bm25_scores = true;
        self.bm25_score_cache = Some(query::retrieve::Bm25ScoreCache::seeded(query, scores));
    }

    fn embed_query(&mut self, engine: &Engine, query: &str) -> Result<Vec<f32>> {
        if self.query_embedding.is_none() {
            self.query_embedding = Some(engine.embed_query(query).map_err(|e| format!("{e:#}")));
        }
        match self.query_embedding.as_ref().expect("query embedding set") {
            Ok(embedding) => Ok(embedding.clone()),
            Err(msg) => Err(anyhow::anyhow!(msg.clone())),
        }
    }

    fn dense_search_cache(&mut self) -> Option<&mut query::retrieve::DenseSearchCache> {
        if !self.shared_dense_search {
            return None;
        }
        Some(
            self.dense_search_cache
                .get_or_insert_with(query::retrieve::DenseSearchCache::default),
        )
    }

    fn retrieval_caches(
        &mut self,
    ) -> (
        Option<&mut query::retrieve::DenseSearchCache>,
        Option<&mut query::retrieve::Bm25ScoreCache>,
    ) {
        let dense_search_cache = if self.shared_dense_search {
            Some(
                self.dense_search_cache
                    .get_or_insert_with(query::retrieve::DenseSearchCache::default),
            )
        } else {
            None
        };
        let bm25_score_cache = if self.shared_bm25_scores {
            Some(
                self.bm25_score_cache
                    .get_or_insert_with(query::retrieve::Bm25ScoreCache::default),
            )
        } else {
            None
        };
        (dense_search_cache, bm25_score_cache)
    }
}

/// The cursor of `q`, checked against the generation of `runtime` and the
/// caller's allow-list `allow`.
fn decode_cursor(
    runtime: &runtime::State,
    q: &Query,
    allow: Option<&[String]>,
) -> Result<Option<cursor::Decoded>> {
    let Some(token) = &q.cursor else {
        return Ok(None);
    };
    let d = cursor::decode_any(token).map_err(|e| anyhow::anyhow!("invalid query: cursor: {e}"))?;
    match runtime.manifest.as_ref().map(|m| m.generation_id.as_str()) {
        Some(active) if d.generation_id() != active => {
            bail!(
                "gone: cursor generation {} stale; current {}",
                d.generation_id(),
                active
            );
        }
        Some(_) => {}
        None => {
            bail!(
                "gone: cursor generation {} stale; current none",
                d.generation_id()
            );
        }
    }
    // A snapshot page echoes the `total_matches` of the scope it was minted
    // for, so a changed allow-list ends the pagination.
    if d.scope() != scope_digest(allow) {
        bail!("gone: search scope changed; restart pagination");
    }
    Ok(Some(d))
}

/// Whether a search of `q` by a caller with allow-list `allow` ranks by the
/// query embedding over `runtime`. A semantic or hybrid query does, unless no
/// source can match or its cursor continues a page served without one: a
/// reranked snapshot, or a page that BM25 ranked in an embedder outage. A
/// query whose cursor the search rejects needs none either.
pub fn needs_embedding(runtime: &runtime::State, q: &Query, allow: Option<&[String]>) -> bool {
    if !matches!(q.mode.as_str(), "semantic" | "hybrid")
        || q.source_ids.as_ref().is_some_and(Vec::is_empty)
    {
        return false;
    }
    match decode_cursor(runtime, q, allow) {
        Ok(None) => true,
        Ok(Some(cursor::Decoded::Positional(c))) => !c.lexical,
        Ok(Some(cursor::Decoded::Snapshot(_))) | Err(_) => false,
    }
}

pub fn execute(
    engine: &Engine,
    ctx: &mut Context,
    q: &Query,
    allow: Option<&[String]>,
) -> Result<Output> {
    if engine.embedder.is_none() && matches!(q.mode.as_str(), "semantic" | "hybrid") {
        let lexical = Query {
            mode: "lexical".into(),
            ..q.clone()
        };
        return execute(engine, ctx, &lexical, allow);
    }
    if !matches!(q.mode.as_str(), "grep" | "semantic" | "hybrid" | "lexical") {
        bail!("invalid mode: {}", q.mode);
    }
    if q.q.is_empty() {
        bail!("invalid query: q is required");
    }
    if q.q.len() > MAX_QUERY_LEN {
        bail!(
            "invalid query: q length {} exceeds max {MAX_QUERY_LEN}",
            q.q.len()
        );
    }
    if q.n == 0 {
        bail!("invalid n: must be at least 1");
    }
    if q.n > MAX_N {
        bail!("invalid n: {} exceeds max {MAX_N}", q.n);
    }
    if q.cursor.is_some() && q.offset != 0 {
        bail!("invalid query: cursor and offset are mutually exclusive");
    }

    if let Some(sources) = &q.source_ids {
        if sources.len() > 1000 {
            bail!("invalid query: source_ids exceeds maximum 1000");
        }
        for id in sources {
            crate::ingest::plugin::validate_index_id(id)
                .map_err(|_| anyhow::anyhow!("invalid query: invalid source id"))?;
        }
    }

    for clause in &q.filters {
        clause.validate()?;
    }

    // Scope check BEFORE the registry lookup: the registry miss-error
    // enumerates every configured id, so a tenant-keyed caller must not be able
    // to tell an out-of-scope index (403) from an unknown one (400). Checking
    // scope first yields a uniform 403 for both, matching the record handlers.
    // Unscoped (open / single-tenant) callers fall through to the lookup.
    if let Some(allow) = allow {
        if !permits(allow, q.index.as_deref()) {
            return Err(Forbidden {
                index: q.index.clone().unwrap_or_default(),
            }
            .into());
        }
    }

    // Resolve an explicit index against the registry for a clear 4xx on a
    // typo'd id, rather than silently returning empty results.
    if let Some(index_id) = q.index.as_deref() {
        engine.registry.connector(index_id)?;
    }

    // One runtime snapshot for the whole request: generation capture, cursor
    // validation, and dense/bm25/chunks retrieval all read this same Arc. A
    // concurrent reload swaps the lock's Arc, so the served generation stays
    // identical to the one we validate against and report.
    let runtime = Arc::clone(&ctx.runtime);

    let active_generation_id = runtime.manifest.as_ref().map(|m| m.generation_id.clone());
    let decoded_cursor = timed_stage(&q.mode, "cursor", || decode_cursor(&runtime, q, allow))?;

    let filters_started = std::time::Instant::now();
    let filt_metadata = match &q.filter {
        Some(s) if !s.is_empty() => {
            let parts: Vec<String> = s.split(',').map(str::to_string).collect();
            filters::parse_filters(&parts)?
        }
        _ => Default::default(),
    };
    let after = q.after.as_deref().map(filters::parse_date).transpose()?;
    let before = q.before.as_deref().map(filters::parse_date).transpose()?;
    let mut filt = query::Filters::new(
        q.index.as_deref(),
        filt_metadata,
        after.as_deref(),
        before.as_deref(),
    )?
    .with_sources(q.source_ids.clone())
    .with_clauses(q.filters.clone());
    if let Some(allow) = allow {
        if q.index.is_none() {
            filt = filt.with_allowed_indexes(allow.to_vec());
        }
    }
    metrics::observe_search_stage(&q.mode, "filters", filters_started);

    // Reranked-hybrid continuation: the snapshot cursor carries the already
    // ranked tail, so slice it and hydrate chunks without re-retrieving or
    // re-reranking (hosted rerank scores are not stable across requests).
    // Positional cursors fall through to the retrieval path below.
    let parsed_cursor = match decoded_cursor {
        Some(cursor::Decoded::Snapshot(snap)) => {
            return timed_stage(&q.mode, "paginate", || {
                resume_snapshot(&runtime.chunks, q, &filt, snap, active_generation_id)
            });
        }
        Some(cursor::Decoded::Positional(c)) => {
            // Bind the positional cursor to this request: one minted for a
            // different query/filter/mode/index would silently skip valid hits.
            if c.digest != snapshot_digest(q) {
                bail!("invalid query: cursor does not match this request");
            }
            Some(c)
        }
        None => None,
    };

    // The cursor of a page that BM25 ranked during an embedder outage carries
    // a BM25 score, so its continuation is ranked by BM25 too, also after the
    // embedder is back.
    let lexical_cursor = parsed_cursor.as_ref().is_some_and(|c| c.lexical);

    let candidates = timed_stage(&q.mode, "candidates", || {
        candidate_indices(&runtime, q, allow, &filt)
    });

    if candidates.as_ref().is_some_and(|set| set.len() == 0) {
        return Ok(empty_output(
            &q.q,
            &q.mode,
            include_total_matches(q).then_some(0),
            active_generation_id,
        ));
    }

    // Fetch sizing.
    //
    // - Without a cursor: `n + offset + 1`, bounded by MAX_N. The extra hit
    //   lets `paginate` detect `has_more` inside the supported window.
    // - With a cursor: pull the full `MAX_N` pool. We don't know in advance
    //   how many hits will be filtered out by the cursor predicate, so we
    //   need enough headroom to find `n` survivors past the cursor's
    //   `(score, chunk_id)` position.
    let fetch_n = fetch_window_size(parsed_cursor.is_some(), q.offset, q.n);

    let mut reranked = false;
    let mut output = match q.mode.as_str() {
        "grep" => {
            let count_total = include_total_matches(q);
            let r = timed_stage(&q.mode, "retrieval", || {
                query::grep_page_with_index_scoped(
                    &runtime.chunks,
                    &runtime.grep_index,
                    &q.q,
                    &filt,
                    fetch_n,
                    count_total,
                    candidates
                        .as_ref()
                        .map(|candidates| query::GrepCandidateBase {
                            values: candidates.as_slice(),
                            scope: candidates.grep_key,
                            covers_filter: candidates.covers_filter,
                        }),
                )
            });
            Output {
                query: r.query,
                mode: "grep".to_string(),
                total_matches: r.total_matches,
                hits: r.hits,
                degraded: None,
                generation_id: active_generation_id.clone(),
                has_more: false,
                next_cursor: None,
            }
        }
        "lexical" => {
            let r = timed_stage(&q.mode, "retrieval", || {
                query::lexical_with_candidates(
                    &runtime.bm25,
                    &runtime.chunks,
                    &q.q,
                    &filt,
                    fetch_n,
                    candidates.as_ref().map(|candidates| candidates.as_slice()),
                )
            });
            Output {
                query: r.query,
                mode: "lexical".into(),
                total_matches: include_total_matches(q)
                    .then(|| filter_match_count(&runtime.chunks, &filt)),
                hits: r.hits,
                degraded: None,
                generation_id: active_generation_id.clone(),
                has_more: false,
                next_cursor: None,
            }
        }
        "semantic" => {
            if runtime.chunks.is_empty() {
                return Ok(empty_output(&q.q, "semantic", None, active_generation_id));
            }
            let embedded = if lexical_cursor {
                Err(anyhow::anyhow!("the cursor continues a BM25-ranked page"))
            } else {
                timed_stage(&q.mode, "embed", || ctx.embed_query(engine, &q.q))
            };
            match embedded {
                Ok(emb) => {
                    let dense = runtime
                        .dense
                        .as_deref()
                        .context("runtime index missing embeddings")?;
                    let (total, r) = timed_stage(&q.mode, "retrieval", || {
                        let total = include_total_matches(q).then(|| {
                            candidates.as_ref().map_or_else(
                                || filter_match_count(&runtime.chunks, &filt),
                                |candidates| candidates.len(),
                            )
                        });
                        let r = query::semantic_with_candidates_cached(
                            dense,
                            &runtime.chunks,
                            &q.q,
                            &emb,
                            &filt,
                            fetch_n,
                            engine.cfg.retrieval.dense_overfetch_initial,
                            engine.cfg.retrieval.dense_overfetch_max,
                            candidates.as_ref().map(|candidates| candidates.as_slice()),
                            candidates
                                .as_ref()
                                .and_then(|candidates| candidates.bm25_key),
                            ctx.dense_search_cache(),
                        );
                        (total, r)
                    });
                    Output {
                        query: r.query,
                        mode: "semantic".to_string(),
                        total_matches: total,
                        hits: r.hits,
                        degraded: None,
                        generation_id: active_generation_id.clone(),
                        has_more: false,
                        next_cursor: None,
                    }
                }
                Err(e) => {
                    // A cursor minted on a dense page encodes a cosine score.
                    // A BM25 fallback page uses an incompatible score space, so
                    // apply_cursor would silently drop every hit.  Force the
                    // client to restart rather than return an empty page.
                    if parsed_cursor.is_some() && !lexical_cursor {
                        bail!("gone: search degraded; restart pagination");
                    }
                    bm25_fallback(
                        &runtime,
                        q,
                        &filt,
                        candidates.as_ref().map(|candidates| candidates.as_slice()),
                        fetch_n,
                        "semantic",
                        &active_generation_id,
                        e,
                    )?
                }
            }
        }
        "hybrid" => {
            if runtime.chunks.is_empty() {
                return Ok(empty_output(&q.q, "hybrid", None, active_generation_id));
            }
            let embedded = if lexical_cursor {
                Err(anyhow::anyhow!("the cursor continues a BM25-ranked page"))
            } else {
                timed_stage(&q.mode, "embed", || ctx.embed_query(engine, &q.q))
            };
            match embedded {
                Ok(emb) => {
                    let dense = runtime
                        .dense
                        .as_deref()
                        .context("runtime index missing embeddings")?;
                    let cfg = &engine.cfg;
                    let (total, r) = timed_stage(&q.mode, "retrieval", || -> Result<_> {
                        let total = include_total_matches(q).then(|| {
                            candidates.as_ref().map_or_else(
                                || filter_match_count(&runtime.chunks, &filt),
                                |candidates| candidates.len(),
                            )
                        });
                        let (dense_search_cache, bm25_score_cache) = ctx.retrieval_caches();
                        let mut observe_hybrid_stage = |stage, elapsed| {
                            metrics::observe_search_stage_duration(&q.mode, stage, elapsed);
                        };
                        let opts = query::HybridOpts {
                            n: fetch_n,
                            // Fuse at least the fetch window so the non-reranked
                            // (positional) path has >= fetch_n RRF candidates.
                            top_k_dense: cfg.retrieval.top_k_dense.max(fetch_n),
                            top_k_bm25: cfg.retrieval.top_k_bm25.max(fetch_n),
                            dense_overfetch_initial: cfg.retrieval.dense_overfetch_initial,
                            dense_overfetch_max: cfg.retrieval.dense_overfetch_max,
                            // Page-independent floor plus the requested window:
                            // page 1 and an offset jump rank the same candidate set
                            // for that window, while the configured value can still
                            // widen the rerank depth beyond the requested page.
                            rerank_pool: rerank_pool_size(cfg.retrieval.top_k_rerank, fetch_n),
                            rrf_k: cfg.retrieval.rrf_k,
                            rerank_provider: if q.rerank {
                                &cfg.reranker.provider
                            } else {
                                "none"
                            },
                            rerank_model: &cfg.reranker.model_name,
                            rerank_breaker: Some(&engine.rerank_breaker),
                            candidates: candidates.as_ref().map(|candidates| candidates.as_slice()),
                            bm25_candidate_scope: candidates
                                .as_ref()
                                .and_then(|candidates| candidates.bm25_key),
                            filters: filt.clone(),
                            dense_search_cache,
                            bm25_score_cache,
                            stage_observer: Some(&mut observe_hybrid_stage),
                        };
                        let r =
                            query::hybrid(dense, &runtime.bm25, &runtime.chunks, &q.q, &emb, opts)?;
                        Ok((total, r))
                    })?;
                    reranked = r.reranked;
                    Output {
                        query: r.query,
                        mode: "hybrid".to_string(),
                        total_matches: total,
                        hits: r.hits,
                        degraded: degraded_label(r.degraded),
                        generation_id: active_generation_id.clone(),
                        has_more: false,
                        next_cursor: None,
                    }
                }
                Err(e) => {
                    if parsed_cursor.is_some() && !lexical_cursor {
                        bail!("gone: search degraded; restart pagination");
                    }
                    bm25_fallback(
                        &runtime,
                        q,
                        &filt,
                        candidates.as_ref().map(|candidates| candidates.as_slice()),
                        fetch_n,
                        "hybrid",
                        &active_generation_id,
                        e,
                    )?
                }
            }
        }
        m => bail!("invalid mode: {m}"),
    };

    if let Some(reason) = output.degraded {
        metrics::record_search_degraded(reason, &q.mode);
    }
    metrics::set_rerank_breaker_state(engine.rerank_breaker.state());

    if reranked {
        // Reranked hybrid (page 1 / offset jump): `output.hits` is the full pool
        // in rerank-relevance order. A positional cursor here means the reranker
        // was off when that cursor was minted and is now on (config reload) — the
        // orders are incompatible, so force a restart rather than silently reset.
        if parsed_cursor.is_some() {
            bail!("gone: search configuration changed; restart pagination");
        }
        return Ok(timed_stage(&q.mode, "paginate", || {
            finalize_reranked(output, q, allow, active_generation_id)
        }));
    }

    Ok(timed_stage(&q.mode, "paginate", || {
        if let Some(c) = parsed_cursor.as_ref() {
            apply_cursor(&mut output, c);
        }
        let mut output = paginate(output, q.offset, q.n, parsed_cursor.is_some());
        output.next_cursor = next_positional(&output, q, allow);
        output
    }))
}

/// The cursor of the page after a positional page: the position of its last
/// hit, bound to the request, the allow-list and the generation it was served
/// from, and marked when BM25 ranked the page in place of the embedder.
fn next_positional(output: &Output, q: &Query, allow: Option<&[String]>) -> Option<String> {
    let (true, Some(generation_id), Some(last)) = (
        output.has_more,
        output.generation_id.as_ref(),
        output.hits.last(),
    ) else {
        return None;
    };
    Some(
        Cursor {
            generation_id: generation_id.clone(),
            digest: snapshot_digest(q),
            scope: scope_digest(allow),
            last_score: last.sort_score as f64,
            last_order_key: last.order_key,
            lexical: output.degraded == Some(EMBED_UNAVAILABLE),
        }
        .encode(),
    )
}

/// Reranked-hybrid page 1 (or an offset jump): `output.hits` is the full pool
/// in rerank-relevance order. Return the requested page and, if more remain,
/// mint a snapshot cursor carrying the ranked tail so continuation pages never
/// re-rank. `offset` slices into the ranked order; depth is bounded by the
/// rerank pool.
fn finalize_reranked(
    mut output: Output,
    q: &Query,
    allow: Option<&[String]>,
    active_generation_id: Option<String>,
) -> Output {
    let total = output.total_matches;
    let post: Vec<query::Hit> = std::mem::take(&mut output.hits)
        .into_iter()
        .skip(q.offset)
        .collect();
    let page_len = q.n.min(post.len());
    let remaining: Vec<cursor::TailEntry> = post[page_len..].iter().map(tail_entry).collect();
    let page: Vec<query::Hit> = post
        .into_iter()
        .take(page_len)
        .enumerate()
        .map(|(i, mut h)| {
            h.rank = i + 1;
            h
        })
        .collect();
    let has_more = !remaining.is_empty();
    let next_cursor = has_more.then(|| {
        cursor::SnapshotCursor {
            generation_id: active_generation_id.clone().unwrap_or_default(),
            digest: snapshot_digest(q),
            scope: scope_digest(allow),
            total_matches: total,
            tail: remaining,
        }
        .encode()
    });
    output.hits = page;
    output.has_more = has_more;
    output.next_cursor = next_cursor;
    output.generation_id = active_generation_id;
    output
}

/// Serve a reranked-hybrid continuation page from a snapshot cursor: slice the
/// carried tail and hydrate chunk content from the pinned generation. No
/// retrieval and no rerank — the order was fixed when the cursor was minted, so
/// the page is immune to rerank-score drift across requests. Each hit must
/// still pass `filt`, which carries the caller's current allow-list: the
/// caller can lose an index after the cursor was minted, and a cursor is a
/// token the caller can write.
fn resume_snapshot(
    chunks: &Chunks,
    q: &Query,
    filt: &query::Filters<'_>,
    snap: cursor::SnapshotCursor,
    active_generation_id: Option<String>,
) -> Result<Output> {
    if snap.digest != snapshot_digest(q) {
        bail!("invalid query: cursor does not match this request");
    }
    let take = q.n.min(snap.tail.len());
    let mut hits = Vec::with_capacity(take);
    for (rank, e) in snap.tail.iter().take(take).enumerate() {
        let chunk = chunks
            .get(e.order_key)
            .context("invalid cursor: references a chunk outside the active generation")?;
        if !filt.matches(&chunk) {
            bail!("gone: search scope changed; restart pagination");
        }
        hits.push(query::hit_from_scores(
            &chunk,
            rank + 1,
            e.order_key,
            e.dense,
            e.bm25,
            e.rrf,
            e.rerank,
        ));
    }
    let remaining = snap.tail[take..].to_vec();
    let has_more = !remaining.is_empty();
    let next_cursor = has_more.then(|| {
        cursor::SnapshotCursor {
            generation_id: snap.generation_id.clone(),
            digest: snap.digest.clone(),
            scope: snap.scope.clone(),
            total_matches: snap.total_matches,
            tail: remaining,
        }
        .encode()
    });
    Ok(Output {
        query: q.q.clone(),
        mode: "hybrid".to_string(),
        total_matches: snap.total_matches,
        hits,
        degraded: None,
        generation_id: active_generation_id,
        has_more,
        next_cursor,
    })
}

fn tail_entry(h: &query::Hit) -> cursor::TailEntry {
    cursor::TailEntry {
        order_key: h.order_key,
        dense: h.result.dense_score,
        bm25: h.result.bm25_score,
        rrf: h.result.rrf_score,
        rerank: h.result.rerank_score,
    }
}

/// The allow-list a cursor is bound to: a digest of its sorted, distinct
/// index ids, or of no list for an unrestricted caller.
pub fn scope_digest(allow: Option<&[String]>) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    match allow {
        None => h.update(b"all"),
        Some(allow) => {
            let mut ids: Vec<&str> = allow.iter().map(String::as_str).collect();
            ids.sort_unstable();
            ids.dedup();
            h.update(b"allow:");
            for id in ids {
                h.update(id.as_bytes());
                h.update([0]);
            }
        }
    }
    let digest = h.finalize();
    digest[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// Bind a snapshot cursor to its originating request so it can't be replayed
/// against a different query/filter/mode/index. The generation is validated
/// separately (the tail's `order_key`s index into a specific generation). Page
/// size `n` is intentionally excluded so a client may vary it across pages.
pub fn snapshot_digest(q: &Query) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for part in [
        q.q.as_str(),
        q.mode.as_str(),
        q.index.as_deref().unwrap_or(""),
        q.filter.as_deref().unwrap_or(""),
        q.after.as_deref().unwrap_or(""),
        q.before.as_deref().unwrap_or(""),
    ] {
        h.update(part.as_bytes());
        h.update([0u8]);
    }
    if let Some(ids) = &q.source_ids {
        let mut ids = ids.clone();
        ids.sort();
        ids.dedup();
        h.update(b"sources:");
        for id in ids {
            h.update(id.as_bytes());
            h.update([0]);
        }
    }
    if !q.filters.is_empty() {
        h.update(b"clauses:");
        h.update(filters::clauses_key(&q.filters).as_bytes());
    }
    if !q.rerank {
        h.update(b"rerank:false");
    }
    let digest = h.finalize();
    digest[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// Embed failed (provider down / misconfigured) — serve BM25-only so the query
/// degrades to lexical results instead of erroring. BM25 is already built and
/// resident, so this needs no embedding. The `embed_unavailable` label is
/// surfaced in the response and recorded as a metric by `execute`, so the
/// fallback is observable, not silent.
#[allow(clippy::too_many_arguments)]
fn bm25_fallback(
    runtime: &runtime::State,
    q: &Query,
    filt: &query::Filters<'_>,
    candidates: Option<&[usize]>,
    fetch_n: usize,
    mode: &'static str,
    active_generation_id: &Option<String>,
    err: anyhow::Error,
) -> Result<Output> {
    tracing::warn!(
        target: "ragrep::search",
        "embed unavailable; serving BM25-only ({mode}, degraded): {err:#}"
    );
    let (total, r) = timed_stage(mode, "retrieval", || {
        let total = include_total_matches(q).then(|| {
            candidates.map_or_else(|| filter_match_count(&runtime.chunks, filt), <[_]>::len)
        });
        let r = query::lexical_with_candidates(
            &runtime.bm25,
            &runtime.chunks,
            &q.q,
            filt,
            fetch_n,
            candidates,
        );
        (total, r)
    });
    Ok(Output {
        query: r.query,
        mode: mode.to_string(),
        total_matches: total,
        hits: r.hits,
        degraded: Some(EMBED_UNAVAILABLE),
        generation_id: active_generation_id.clone(),
        has_more: false,
        next_cursor: None,
    })
}

/// Count chunks matching the active filter. Bounded by the corpus size; for
/// semantic/hybrid this is the universe a wider scan would consider, which is
/// the most honest definition of `total_matches` short of running an
/// exhaustive ANN scan.
fn filter_match_count(chunks: &Chunks, filt: &query::Filters<'_>) -> usize {
    if !filt.has_restrictions() {
        return chunks.len();
    }
    chunks.iter().filter(|c| filt.matches(c)).count()
}

fn candidate_indices(
    runtime: &runtime::State,
    q: &Query,
    allow: Option<&[String]>,
    filt: &query::Filters<'_>,
) -> Option<CandidateSet> {
    let indexed_filter_candidates = runtime.metadata_candidates(
        q.index.as_deref(),
        if q.index.is_none() { allow } else { None },
        &filt.terms(),
    );
    if let Some(indexed) = indexed_filter_candidates {
        if metadata_candidates_cover_filter(q) {
            return Some(CandidateSet::indexed(indexed));
        }
        return filt
            .candidate_indices_from(&runtime.chunks, Some(indexed.values.as_slice()))
            .map(CandidateSet::computed);
    }

    let index_candidate_base = q
        .index
        .as_deref()
        .and_then(|index_id| runtime.positions_for_index(index_id));
    if let Some(base) = index_candidate_base {
        if index_base_covers_filter(q) {
            return Some(CandidateSet::index_base(base));
        }
    }
    filt.candidate_indices_from(
        &runtime.chunks,
        index_candidate_base.map(|base| base.values.as_slice()),
    )
    .map(CandidateSet::computed)
}

fn metadata_candidates_cover_filter(q: &Query) -> bool {
    q.source_ids.is_none()
        && q.after.is_none()
        && q.before.is_none()
        && q.filters.iter().all(|clause| clause.term().is_some())
}

fn index_base_covers_filter(q: &Query) -> bool {
    q.source_ids.is_none()
        && q.filter.as_deref().is_none_or(str::is_empty)
        && q.after.is_none()
        && q.before.is_none()
        && q.filters.is_empty()
}

/// Size of the retrieval window.
///
/// MAX_N pagination ceiling: retrieval never pulls more than `MAX_N` candidates,
/// so the top `MAX_N` results are the entire reachable window and deep pages
/// past that boundary do not exist. Without a cursor the window is
/// `n + offset + 1` (the `+1` is the look-ahead sentinel) capped at `MAX_N`;
/// with a cursor it is the full `MAX_N` pool, since the cursor predicate trims
/// an unknown number of leading hits. `has_more` treats the ceiling as a cap on
/// reachability, not a reason to advertise a page past it (see `has_more`).
fn fetch_window_size(has_cursor: bool, offset: usize, n: usize) -> usize {
    if has_cursor {
        MAX_N
    } else {
        n.saturating_add(offset).saturating_add(1).min(MAX_N)
    }
}

fn rerank_pool_size(configured: usize, fetch_n: usize) -> usize {
    configured.max(fetch_n)
}

/// Drop hits at or before the cursor's `(last_score, last_order_key)`
/// position. Each hit's `sort_score` is the value its list is actually ordered
/// by (set per-mode by the retriever), so the survival predicate is the strict
/// tail of `(sort_score desc, order_key asc)`.
fn apply_cursor(output: &mut Output, cursor: &Cursor) {
    let last_score = cursor.last_score as f32;
    let last_order_key = cursor.last_order_key;
    output
        .hits
        .retain(|h| match h.sort_score.partial_cmp(&last_score) {
            Some(std::cmp::Ordering::Less) => true,
            // Equal score → past the cursor only at a higher order_key. The exact
            // partial_cmp matches the strict sort comparator (the cursor round-trips
            // losslessly), so there is no f32::EPSILON band — that band let a hit one
            // ULP above the cursor survive onto a second page (a cross-page dup).
            Some(std::cmp::Ordering::Equal) => h.order_key > last_order_key,
            _ => false,
        });
}

fn paginate(mut output: Output, offset: usize, n: usize, had_cursor: bool) -> Output {
    let fetched = output.hits.len();
    let hits: Vec<query::Hit> = output
        .hits
        .into_iter()
        .skip(offset)
        .take(n)
        .enumerate()
        .map(|(i, mut h)| {
            h.rank = i + 1;
            h
        })
        .collect();
    let returned = hits.len();
    output.has_more = has_more(
        &output.mode,
        output.total_matches,
        offset,
        returned,
        fetched,
        had_cursor,
    );
    output.hits = hits;
    output
}

/// Honest `has_more`: report `true` only when another page is actually
/// *reachable*, never merely because more matches exist somewhere.
///
/// Retrieval is bounded by the `MAX_N` ceiling, so pagination can only ever walk
/// the top `MAX_N` results — that is the reachable window. Advertising a page
/// for matches *past* `MAX_N` is a lie: the cursor minted from it re-fetches the
/// same top-`MAX_N` pool, `apply_cursor` trims it to nothing, and the follow-up
/// page comes back empty with the tail silently dropped. So the ceiling caps
/// reachability rather than extending it.
///
/// - grep WITHOUT a cursor uses exact `total_matches` when requested, so more
///   are reachable iff `offset + returned < min(total_matches, MAX_N)` — the
///   `min` is what stops it advertising the unreachable tail past the ceiling.
///   Page-only grep (`total_matches=false`) has no exact total and falls through
///   to the look-ahead. WITH a cursor, `apply_cursor` trims the hits to the
///   survivors past the cursor but leaves `total_matches` at the full pre-cursor
///   corpus count when present, so that comparison would over-report; grep then
///   falls through to the look-ahead, which keys off the post-cursor survivor
///   count and is exact for the cursor.
/// - semantic/hybrid have no exact count, so reachability is the in-window
///   look-ahead: more remain iff the fetched window holds more than this page
///   returned. The window is itself bounded by `MAX_N`, so when it filled to the
///   ceiling and was fully consumed the look-ahead is `false` — honest, because
///   nothing past the ceiling is reachable.
fn has_more(
    mode: &str,
    total_matches: Option<usize>,
    offset: usize,
    returned: usize,
    fetched: usize,
    had_cursor: bool,
) -> bool {
    if mode == "grep" && !had_cursor {
        if let Some(total) = total_matches {
            return offset.saturating_add(returned) < total.min(MAX_N);
        }
    }
    // Look-ahead within the fetched window. The window is bounded by MAX_N, so
    // this never advertises a page past the reachable ceiling.
    fetched.saturating_sub(offset) > returned
}

fn degraded_label(degraded: bool) -> Option<&'static str> {
    degraded.then_some("rerank_unavailable")
}

fn empty_output(
    query: &str,
    mode: &str,
    total_matches: Option<usize>,
    generation_id: Option<String>,
) -> Output {
    Output {
        query: query.to_string(),
        mode: mode.to_string(),
        total_matches,
        hits: Vec::new(),
        degraded: None,
        generation_id,
        has_more: false,
        next_cursor: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::manifest::EmbedderManifest;

    fn query(mode: &str) -> Query {
        Query {
            source_ids: None,
            rerank: true,
            q: "auth".to_string(),
            mode: mode.to_string(),
            n: 5,
            offset: 0,
            cursor: None,
            index: None,
            filter: None,
            after: None,
            before: None,
            filters: Vec::new(),
            context: 300,
            full: false,
            scores: true,
            metadata: false,
            total_matches: Some(false),
        }
    }

    #[test]
    fn empty_output_has_no_hits() {
        let output = empty_output("profile", "hybrid", None, None);

        assert_eq!(output.query, "profile");
        assert_eq!(output.mode, "hybrid");
        assert_eq!(output.hits.len(), 0);
    }

    fn fake_hit(rank: usize, id: &str) -> query::Hit {
        fake_hit_scored(rank, id, 0.0)
    }

    fn fake_hit_scored(rank: usize, id: &str, sort_score: f32) -> query::Hit {
        query::Hit {
            rank,
            order_key: rank - 1,
            sort_score,
            result: crate::models::SearchResult {
                chunk_id: id.into(),
                content: String::new(),
                title: String::new(),
                index_id: "help-articles".into(),
                record_id: String::new(),
                metadata: std::collections::BTreeMap::new(),
                dense_score: 0.0,
                bm25_score: 0.0,
                rrf_score: 0.0,
                rerank_score: 0.0,
                modality: crate::models::Modality::Text,
                asset: None,
            },
        }
    }

    fn fake_chunk(i: usize) -> crate::models::Chunk {
        crate::models::Chunk {
            id: format!("chunk-{i}"),
            doc_id: format!("doc-{i}"),
            content: format!("content {i}"),
            title: format!("title {i}"),
            index_id: "help-articles".into(),
            record_id: format!("rec-{i}"),
            metadata: std::collections::BTreeMap::new(),
            asset: None,
        }
    }

    #[test]
    fn reranked_hybrid_snapshot_pages_cover_all_without_drop_or_dup() {
        let chunks = Chunks::encode(&(0..5).map(fake_chunk).collect::<Vec<_>>()).unwrap();
        // Make the relevance order disagree with the RRF order so the test
        // detects a cursor that uses the wrong ranking.
        let order = [0usize, 2, 4, 1, 3];
        let hits: Vec<query::Hit> = order
            .iter()
            .enumerate()
            .map(|(rank, &ok)| {
                query::hit_from_scores(
                    &chunks.at(ok),
                    rank + 1,
                    ok,
                    0.0,
                    0.0,
                    0.1 * ok as f32,
                    1.0 - 0.1 * rank as f32,
                )
            })
            .collect();
        let output = Output {
            query: "auth".into(),
            mode: "hybrid".into(),
            total_matches: Some(5),
            hits,
            degraded: None,
            generation_id: Some("gen".into()),
            has_more: false,
            next_cursor: None,
        };

        let mut q = query("hybrid");
        q.n = 2;

        let page1 = finalize_reranked(output, &q, None, Some("gen".into()));
        let ids1: Vec<String> = page1
            .hits
            .iter()
            .map(|h| h.result.chunk_id.clone())
            .collect();
        assert_eq!(ids1, vec!["chunk-0", "chunk-2"]);
        assert!(page1.has_more);
        let token1 = page1.next_cursor.expect("page 1 mints a snapshot cursor");

        let cursor::Decoded::Snapshot(snap1) = cursor::decode_any(&token1).unwrap() else {
            panic!("expected a snapshot cursor");
        };
        let page2 = resume_snapshot(&chunks, &q, &unfiltered(), snap1, Some("gen".into())).unwrap();
        let ids2: Vec<String> = page2
            .hits
            .iter()
            .map(|h| h.result.chunk_id.clone())
            .collect();
        assert_eq!(ids2, vec!["chunk-4", "chunk-1"]);
        assert!(page2.has_more);
        let token2 = page2.next_cursor.unwrap();

        let cursor::Decoded::Snapshot(snap2) = cursor::decode_any(&token2).unwrap() else {
            panic!("expected a snapshot cursor");
        };
        let page3 = resume_snapshot(&chunks, &q, &unfiltered(), snap2, Some("gen".into())).unwrap();
        let ids3: Vec<String> = page3
            .hits
            .iter()
            .map(|h| h.result.chunk_id.clone())
            .collect();
        assert_eq!(ids3, vec!["chunk-3"]);
        assert!(!page3.has_more);
        assert!(page3.next_cursor.is_none());

        let mut all = ids1;
        all.extend(ids2);
        all.extend(ids3);
        assert_eq!(
            all,
            vec!["chunk-0", "chunk-2", "chunk-4", "chunk-1", "chunk-3"]
        );
    }

    fn unfiltered() -> query::Filters<'static> {
        query::Filters::new(None, Default::default(), None, None).unwrap()
    }

    #[test]
    fn snapshot_resume_rejects_a_hit_outside_the_current_allow_list() {
        let mut chunk = fake_chunk(1);
        chunk.index_id = "help-videos".into();
        let chunks = Chunks::encode(&[fake_chunk(0), chunk]).unwrap();
        let q = query("hybrid");
        let snap = |order_key| cursor::SnapshotCursor {
            generation_id: "gen".into(),
            digest: snapshot_digest(&q),
            scope: String::new(),
            total_matches: None,
            tail: vec![cursor::TailEntry {
                order_key,
                dense: 0.0,
                bm25: 0.0,
                rrf: 0.0,
                rerank: 0.5,
            }],
        };
        let allowed = unfiltered().with_allowed_indexes(vec!["help-articles".to_string()]);

        let page = resume_snapshot(&chunks, &q, &allowed, snap(0), Some("gen".into())).unwrap();
        assert_eq!(page.hits[0].result.chunk_id, "chunk-0");
        let err = resume_snapshot(&chunks, &q, &allowed, snap(1), Some("gen".into())).unwrap_err();
        assert!(format!("{err}").starts_with("gone:"), "{err}");
    }

    #[test]
    fn snapshot_cursor_rejects_mismatched_request() {
        let chunks = Chunks::encode(&(0..2).map(fake_chunk).collect::<Vec<_>>()).unwrap();
        let q = query("hybrid");
        let snap = cursor::SnapshotCursor {
            generation_id: "gen".into(),
            digest: "deadbeef".into(),
            scope: String::new(),
            total_matches: None,
            tail: vec![cursor::TailEntry {
                order_key: 0,
                dense: 0.0,
                bm25: 0.0,
                rrf: 0.0,
                rerank: 0.5,
            }],
        };
        let err =
            resume_snapshot(&chunks, &q, &unfiltered(), snap, Some("gen".into())).unwrap_err();
        assert!(format!("{err}").contains("does not match"));
    }

    #[test]
    fn paginate_skips_offset_and_renumbers_ranks() {
        let raw = (0..10)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "semantic".into(),
            total_matches: None,
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 3, 4, false);
        assert_eq!(paged.hits.len(), 4);
        assert_eq!(paged.hits[0].result.chunk_id, "chunk-3");
        assert_eq!(paged.hits[0].rank, 1);
        assert_eq!(paged.hits[3].result.chunk_id, "chunk-6");
        assert_eq!(paged.hits[3].rank, 4);
        assert!(paged.has_more);
    }

    #[test]
    fn paginate_returns_empty_when_offset_exceeds_available() {
        let raw = (0..5)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "semantic".into(),
            total_matches: None,
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 10, 5, false);
        assert!(paged.hits.is_empty());
        assert!(!paged.has_more);
    }

    #[test]
    fn fetch_window_never_exceeds_bounded_cursor_window() {
        assert_eq!(fetch_window_size(false, 0, MAX_N), MAX_N);
        assert_eq!(fetch_window_size(false, 199, 1), MAX_N);
        assert_eq!(fetch_window_size(true, 0, 1), MAX_N);
    }

    #[test]
    fn indexed_candidates_are_trusted_only_without_date_bounds() {
        let mut q = query("hybrid");
        q.filter = Some("portal_id=800".into());
        assert!(metadata_candidates_cover_filter(&q));

        q.after = Some("2026-06-01".into());
        assert!(!metadata_candidates_cover_filter(&q));

        q.after = None;
        q.before = Some("2026-07-01".into());
        assert!(!metadata_candidates_cover_filter(&q));
    }

    #[test]
    fn index_base_is_trusted_only_for_plain_index_scope() {
        let mut q = query("hybrid");
        q.index = Some("help-articles".into());
        assert!(index_base_covers_filter(&q));

        q.filter = Some("portal_id=800".into());
        assert!(!index_base_covers_filter(&q));

        q.filter = None;
        q.after = Some("2026-06-01".into());
        assert!(!index_base_covers_filter(&q));
    }

    fn eq(key: &str, value: &str) -> filters::Clause {
        filters::Clause::Eq {
            key: key.into(),
            value: crate::models::MetaValue::Str(value.into()),
        }
    }

    fn contains(key: &str, needle: &str) -> filters::Clause {
        filters::Clause::Contains {
            key: key.into(),
            needle: needle.into(),
        }
    }

    #[test]
    fn clauses_reach_cover_checks_and_restriction_check() {
        let mut q = query("hybrid");
        assert!(!has_candidate_restrictions(&q));
        q.filters = vec![eq("kind", "note")];
        assert!(has_candidate_restrictions(&q));
        assert!(metadata_candidates_cover_filter(&q));
        q.filters.push(contains("site", "git"));
        assert!(!metadata_candidates_cover_filter(&q));

        let mut q = query("hybrid");
        q.index = Some("help-articles".into());
        q.filters = vec![contains("site", "git")];
        assert!(!index_base_covers_filter(&q));
    }

    #[test]
    fn digest_binds_cursor_to_clauses() {
        let mut first = query("semantic");
        first.filters = vec![eq("kind", "note")];
        let mut second = query("semantic");
        second.filters = vec![eq("kind", "link")];
        assert_ne!(snapshot_digest(&first), snapshot_digest(&second));
        assert_ne!(snapshot_digest(&first), snapshot_digest(&query("semantic")));
    }

    #[test]
    fn json_query_accepts_typed_filters() {
        let q: Query = serde_json::from_value(serde_json::json!({
            "q": "project",
            "filters": [
                {"op": "eq", "key": "kind", "value": "note"},
                {"op": "range", "key": "created", "max": 200}
            ]
        }))
        .unwrap();
        assert_eq!(q.filters.len(), 2);
        let q: Query = serde_json::from_value(serde_json::json!({"q": "project"})).unwrap();
        assert!(q.filters.is_empty());
    }

    #[test]
    fn eq_clause_uses_metadata_accelerator_and_other_clauses_rescan_it() {
        use crate::index::{bm25::Bm25, store};
        use crate::models::MetaValue;

        let chunks: Vec<crate::models::Chunk> = [
            ("note", "github.com"),
            ("note", "x.org"),
            ("link", "github.io"),
        ]
        .iter()
        .enumerate()
        .map(|(i, (kind, site))| {
            let mut chunk = fake_chunk(i);
            chunk
                .metadata
                .insert("kind".into(), MetaValue::Str((*kind).into()));
            chunk
                .metadata
                .insert("site".into(), MetaValue::Str((*site).into()));
            chunk
        })
        .collect();
        let dir = tempfile::tempdir().unwrap();
        let bm25 = Bm25::build(chunks.iter().map(|chunk| chunk.content.as_str()));
        let embeddings = vec![vec![1.0, 0.0]; chunks.len()];
        store::save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &embeddings,
            &EmbedderManifest::new("dummy", "dummy", 2),
            store::IndexKind::Flat,
        )
        .unwrap();
        let config = crate::config::IndexConfig {
            id: "help-articles".into(),
            connector: "freshdesk".into(),
            metadata_indexes: vec!["kind".into()],
        };
        let state = runtime::State::from_index(
            store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2)).unwrap(),
            &[config],
        );
        let candidates = |clauses: Vec<filters::Clause>| {
            let mut q = query("lexical");
            q.filters = clauses.clone();
            let filt = query::Filters::new(None, Default::default(), None, None)
                .unwrap()
                .with_clauses(clauses);
            candidate_indices(&state, &q, None, &filt).unwrap()
        };

        let indexed = candidates(vec![eq("kind", "NOTE")]);
        assert!(indexed.covers_filter);
        assert!(indexed.bm25_key.is_some());
        assert_eq!(indexed.as_slice(), &[0, 1]);

        let rescanned = candidates(vec![eq("kind", "note"), contains("site", "GITHUB")]);
        assert!(!rescanned.covers_filter);
        assert_eq!(rescanned.as_slice(), &[0]);

        let scanned = candidates(vec![contains("site", "github")]);
        assert!(!scanned.covers_filter);
        assert_eq!(scanned.as_slice(), &[0, 2]);
    }

    #[test]
    fn only_a_query_that_ranks_by_the_embedding_needs_it() {
        use crate::index::{bm25::Bm25, store};

        let chunks: Vec<crate::models::Chunk> = (0..2).map(fake_chunk).collect();
        let dir = tempfile::tempdir().unwrap();
        store::save_generation(
            dir.path(),
            &chunks,
            &Bm25::build(chunks.iter().map(|chunk| chunk.content.as_str())),
            &vec![vec![1.0, 0.0]; chunks.len()],
            &EmbedderManifest::new("dummy", "dummy", 2),
            store::IndexKind::Flat,
        )
        .unwrap();
        let state = runtime::State::from_index(
            store::load_runtime(dir.path(), &EmbedderManifest::new("dummy", "dummy", 2)).unwrap(),
            &[],
        );
        let generation = state.manifest.as_ref().unwrap().generation_id.clone();
        let positional = |generation: &str, lexical: bool| {
            Cursor {
                generation_id: generation.into(),
                digest: String::new(),
                scope: scope_digest(None),
                last_score: 0.0,
                last_order_key: 0,
                lexical,
            }
            .encode()
        };
        let snapshot = cursor::SnapshotCursor {
            generation_id: generation.clone(),
            digest: String::new(),
            scope: scope_digest(None),
            total_matches: None,
            tail: Vec::new(),
        }
        .encode();
        let needs = |mode: &str, cursor: Option<String>| {
            let mut q = query(mode);
            q.cursor = cursor;
            needs_embedding(&state, &q, None)
        };

        assert!(needs("semantic", None));
        assert!(needs("hybrid", Some(positional(&generation, false))));
        assert!(!needs("grep", None));
        assert!(!needs("lexical", None));
        assert!(!needs("semantic", Some(positional(&generation, true))));
        assert!(!needs("hybrid", Some(snapshot)));
        assert!(!needs("semantic", Some(positional("old", false))));
        assert!(!needs("semantic", Some("not a cursor".into())));
        let mut none = query("semantic");
        none.source_ids = Some(Vec::new());
        assert!(!needs_embedding(&state, &none, None));
    }

    #[test]
    fn rerank_pool_covers_request_window() {
        assert_eq!(rerank_pool_size(20, 26), 26);
        assert_eq!(rerank_pool_size(50, 26), 50);
    }

    #[test]
    fn cursor_uses_internal_order_key_for_equal_scores() {
        let mut output = Output {
            query: "x".into(),
            mode: "semantic".into(),
            total_matches: None,
            hits: vec![fake_hit(1, "z"), fake_hit(2, "a"), fake_hit(3, "m")],
            degraded: None,
            generation_id: Some("gen".into()),
            has_more: false,
            next_cursor: None,
        };
        let cursor = Cursor {
            generation_id: "gen".into(),
            digest: String::new(),
            scope: String::new(),
            last_score: 0.0,
            last_order_key: 0,
            lexical: false,
        };

        apply_cursor(&mut output, &cursor);

        assert_eq!(
            output
                .hits
                .iter()
                .map(|h| h.result.chunk_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "m"]
        );
    }

    #[test]
    fn cursor_partitions_on_sort_score_not_mode_fields() {
        // Hybrid hits carry sort_score == rrf. The cursor keys on sort_score
        // alone, so a hit at exactly the cursor score is dropped and lower-
        // scored hits survive — independent of rerank_score.
        let mut hits = vec![
            fake_hit_scored(1, "hi", 0.9),
            fake_hit_scored(2, "at", 0.5),
            fake_hit_scored(3, "lo", 0.2),
        ];
        // Distinct order keys so the score comparison is what partitions.
        hits[0].order_key = 0;
        hits[1].order_key = 1;
        hits[2].order_key = 2;
        let mut output = Output {
            query: "x".into(),
            mode: "hybrid".into(),
            total_matches: None,
            hits,
            degraded: None,
            generation_id: Some("gen".into()),
            has_more: false,
            next_cursor: None,
        };
        let cursor = Cursor {
            generation_id: "gen".into(),
            digest: String::new(),
            scope: String::new(),
            last_score: 0.5,
            last_order_key: 1,
            lexical: false,
        };

        apply_cursor(&mut output, &cursor);

        assert_eq!(
            output
                .hits
                .iter()
                .map(|h| h.result.chunk_id.as_str())
                .collect::<Vec<_>>(),
            vec!["lo"]
        );
    }

    #[test]
    fn grep_has_more_tracks_total_matches() {
        let raw = (0..3)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "grep".into(),
            total_matches: Some(50),
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, 3, false);
        assert_eq!(paged.hits.len(), 3);
        assert!(paged.has_more);

        let raw = (0..3)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "grep".into(),
            total_matches: Some(3),
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, 3, false);
        assert!(!paged.has_more);
    }

    #[test]
    fn grep_with_cursor_uses_lookahead_not_global_total() {
        // After apply_cursor trims a grep result to the survivors past the
        // cursor, total_matches still holds the full pre-cursor corpus count.
        // has_more must key off the survivor look-ahead, not that stale total:
        // a page of 3 with 3 survivors and total_matches=50 is the last page.
        let raw = (0..3)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "grep".into(),
            total_matches: Some(50),
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, 3, true);
        assert!(!paged.has_more);

        // The empty over-run page must not advertise has_more (it would mint no
        // cursor), so the grep total branch must stay disabled under a cursor.
        let output = Output {
            query: "x".into(),
            mode: "grep".into(),
            total_matches: Some(50),
            hits: Vec::new(),
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, 3, true);
        assert_eq!(paged.hits.len(), 0);
        assert!(!paged.has_more);
    }

    #[test]
    fn semantic_has_more_false_at_max_n_ceiling_so_no_unreachable_cursor() {
        // Window filled to the MAX_N ceiling and fully consumed. Nothing past
        // MAX_N is reachable — a cursor minted here would re-fetch the same
        // top-MAX_N pool, `apply_cursor` would trim it to empty, and the
        // follow-up page would drop the tail. So has_more must be false; the
        // ceiling caps reachability rather than advertising a phantom next page.
        let raw = (0..MAX_N)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "semantic".into(),
            total_matches: None,
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, MAX_N, false);
        assert_eq!(paged.hits.len(), MAX_N);
        assert!(!paged.has_more);
    }

    #[test]
    fn grep_has_more_clamps_to_max_n_ceiling() {
        // An exact total can exceed the window that a cursor can reach.
        let raw = (0..MAX_N)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "grep".into(),
            total_matches: Some(MAX_N + 10),
            hits: raw,
            degraded: None,
            generation_id: Some("gen".into()),
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, MAX_N, false);
        assert_eq!(paged.hits.len(), MAX_N);
        assert!(
            !paged.has_more,
            "must not advertise the unreachable tail past MAX_N"
        );
    }

    #[test]
    fn semantic_has_more_false_when_window_not_ceiling_bound() {
        let raw = (0..3)
            .map(|i| fake_hit(i + 1, &format!("chunk-{i}")))
            .collect();
        let output = Output {
            query: "x".into(),
            mode: "semantic".into(),
            total_matches: None,
            hits: raw,
            degraded: None,
            generation_id: None,
            has_more: false,
            next_cursor: None,
        };
        let paged = paginate(output, 0, 5, false);
        assert_eq!(paged.hits.len(), 3);
        assert!(!paged.has_more);
    }
}
