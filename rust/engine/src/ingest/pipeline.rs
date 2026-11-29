//! Ingest orchestrator: plugin records -> normalize -> chunk -> embed -> store.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::config::Config;
use crate::embed::{self, Embedder};
use crate::index::bm25::Bm25;
use crate::index::chunks::Staged;
use crate::index::flat::Flat;
use crate::index::hnsw::BuildOptions as HnswBuildOptions;
use crate::index::manifest::{EmbedderManifest, Manifest, IDENTITY};
use crate::index::store;
use crate::ingest::plugin::{IndexRegistry, Target};
use crate::ingest::{chunk, plugin, Source};
use crate::models::{self, IngestStats};

/// Image bytes a publish holds at once: it reads images up to this sum,
/// embeds them, and drops them before it reads more. One larger image is read
/// and embedded alone.
pub const IMAGE_BYTES_PER_EMBED: usize = 32 << 20;
const DEFAULT_EMBED_PROGRESS_INTERVAL: Duration = Duration::from_secs(10);

/// Ephemeral progress for one publication attempt; never a durable cursor.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub stage: String,
    pub completed: Option<usize>,
    pub total: Option<usize>,
    pub unit: String,
    pub cached: usize,
    pub updated_at: String,
}

impl Progress {
    pub fn new(
        stage: &str,
        completed: Option<usize>,
        total: Option<usize>,
        unit: &str,
        cached: usize,
    ) -> Self {
        Self {
            stage: stage.into(),
            completed,
            total,
            unit: unit.into(),
            cached,
            updated_at: time::OffsetDateTime::now_utc()
                .format(&time::format_description::well_known::Rfc3339)
                .unwrap_or_default(),
        }
    }
}

/// One publish: which documents to read, how to embed them, and which index
/// they replace.
pub struct Input<'a> {
    pub cfg: &'a Config,
    pub registry: &'a IndexRegistry,
    /// `None` writes a keyword-only generation: no vectors, no embed cache.
    pub embedder: Option<&'a dyn Embedder>,
    pub source: &'a dyn Source,
    /// The index to replace, or every configured index when `None`.
    pub index: Option<&'a str>,
    /// Re-embed every chunk, ignoring the embedding cache.
    pub force: bool,
    pub mark: Option<String>,
}

pub struct Output {
    pub stats: IngestStats,
    /// The generation this run wrote, still under the publish lock, for a
    /// caller that serves it from memory. `None` when the run cleared the
    /// index.
    pub written: Option<Written>,
}

pub struct Written {
    pub bm25: Bm25,
    pub manifest: Manifest,
    pub lock: store::PublishGuard,
}

pub fn run(input: Input<'_>, progress: &dyn Fn(Progress)) -> Result<Output> {
    let Input {
        cfg,
        registry,
        embedder,
        source,
        index,
        force,
        mark,
    } = input;
    let start = Instant::now();
    progress(Progress::new("preparing", None, None, "records", 0));
    let index_dir = cfg.index_dir();
    std::fs::create_dir_all(&index_dir)
        .with_context(|| format!("creating {}", index_dir.display()))?;
    let scope = plugin::scope(registry, index)?;

    // Lock before reading so an older snapshot cannot publish after a newer one.
    // Publishes for different indexes also share the same generation.
    let publish = store::lock_publish(&index_dir)?;

    let mut active = publish.active()?;
    let embedder = embedder.map(|embedder| (embedder, EmbedderManifest::from(embedder)));
    let requested = embedder.as_ref().map(|(_, identity)| identity);
    if let Some(active) = active.as_mut().filter(|_| !force || index.is_some()) {
        check_tiling_change(active, requested)?;
    }
    let previous = active
        .as_ref()
        .and_then(|active| active.manifest.embedder.as_ref());

    let mut chunks = Staged::default();
    let kept_identity = requested.filter(|_| !force);
    let preserved = preserve_other_indexes(active.as_ref(), &scope, kept_identity, &mut chunks)?;
    tracing::info!(target: "ragrep::ingest", "step 1/4 read + chunk: {}", scope_label(&scope));
    progress(Progress::new("normalizing", None, None, "records", 0));
    let indexes = read_scope(cfg, registry, source, &scope, &mut chunks)?;
    let documents: usize = indexes.values().sum();
    let replaced = chunks.len() - preserved.rows.len();
    tracing::info!(
        target: "ragrep::ingest",
        "read {} documents into {} chunks ({})",
        documents,
        replaced,
        scope_label(&scope)
    );
    progress(Progress::new(
        "chunking",
        None,
        Some(documents),
        "records",
        0,
    ));
    // Documents that chunk to nothing is a chunker failure (e.g. a
    // misconfigured max_chunk_tokens), not an empty corpus. Refuse to publish:
    // the empty-chunks branch below clears the live index, so letting this
    // through would silently drop this scope's content.
    if documents > 0 && replaced == 0 {
        bail!(
            "chunking produced 0 chunks from {} document(s); refusing to clear the index (check ingest.max_chunk_tokens)",
            documents
        );
    }
    if !preserved.rows.is_empty() {
        tracing::info!(
            target: "ragrep::ingest",
            "scoped publish: replaced {}, preserved {} existing chunks, runtime now has {} chunks",
            scope_label(&scope),
            preserved.rows.len(),
            chunks.len()
        );
    }
    let stats = |chunks: usize, skipped_assets: usize| IngestStats {
        documents,
        chunks,
        skipped_assets,
        indexes: indexes.clone(),
        elapsed_s: start.elapsed().as_secs_f64(),
    };
    if force {
        for identity in requested.into_iter().chain(previous.filter(|identity| {
            Some(*identity) != requested
                && (identity.tiled_from.is_some() || identity.legacy_tiled_from().is_some())
        })) {
            embed::cache::remove_legacy_query_caches(&index_dir, identity)?;
            embed::cache::remove_legacy_tiled_document_caches(&index_dir, identity)?;
        }
    }
    if chunks.is_empty() && mark.is_none() {
        // Genuinely empty: no documents in scope and no other index's chunks to
        // preserve. Publishing an empty generation is the correct outcome. A
        // marked publish writes an empty generation instead, so the mark
        // survives.
        tracing::warn!(target: "ragrep::ingest", "no chunks to ingest");
        publish.clear()?;
        return Ok(Output {
            stats: stats(0, 0),
            written: None,
        });
    }

    let (vectors, cached, skipped) = match embedder {
        Some(embedder) => {
            tracing::info!(target: "ragrep::ingest", "step 2/4 embed: {} chunks", chunks.len());
            let embedded = embed(cfg, embedder, source, &chunks, &preserved, force, progress)?;
            if !embedded.skipped.is_empty() {
                tracing::warn!(
                    target: "ragrep::ingest",
                    "left out {} image segments: the source served no bytes",
                    embedded.skipped.len()
                );
                let kept: Vec<usize> = (0..chunks.len())
                    .filter(|i| embedded.skipped.binary_search(i).is_err())
                    .collect();
                chunks.reorder(kept);
            }
            (
                Some(embedded.vectors),
                embedded.cached,
                embedded.skipped.len(),
            )
        }
        None => {
            tracing::info!(target: "ragrep::ingest", "step 2/4 embed: skipped, no embedder");
            (None, 0, 0)
        }
    };

    tracing::info!(target: "ragrep::ingest", "step 3/4 store: writing index files");
    progress(Progress::new(
        "publishing",
        Some(chunks.len()),
        Some(chunks.len()),
        "chunks",
        cached,
    ));
    let bm25 = Bm25::build(chunks.iter().map(|c| c.content));
    let manifest = publish.write(&chunks, &bm25, vectors, mark, cfg.data.retain_generations)?;
    let stats = stats(chunks.len(), skipped);
    // The caller serves the written `chunks.bin` from its mapping; this heap
    // copy goes before that runtime is built.
    drop(chunks);
    tracing::info!(
        target: "ragrep::ingest",
        "step 4/4 published generation {}: {} docs → {} chunks in {:.1}s",
        manifest.generation_id,
        stats.documents,
        stats.chunks,
        stats.elapsed_s
    );
    Ok(Output {
        stats,
        written: Some(Written {
            bm25,
            manifest,
            lock: publish,
        }),
    })
}

struct Embedded {
    /// One row per chunk that is not skipped, in chunk order.
    vectors: store::Vectors,
    /// Chunks the cache served.
    cached: usize,
    /// Positions, ascending, of the image segments whose bytes the source did
    /// not serve.
    skipped: Vec<usize>,
}

/// Embed every chunk, reusing the per-(provider, model, dim) cache for input
/// it has seen and the active generation's vectors for preserved chunks, and
/// reading image bytes from `source` only for cache misses. The saved cache
/// keeps only this generation's content, so text of deleted chunks does not
/// stay on disk.
fn embed(
    cfg: &Config,
    embedder: (&dyn Embedder, EmbedderManifest),
    source: &dyn Source,
    chunks: &Staged,
    preserved: &Preserved,
    force: bool,
    progress: &dyn Fn(Progress),
) -> Result<Embedded> {
    let index_dir = cfg.index_dir();
    let (embedder, identity) = embedder;
    let dim = identity.dim as usize;
    tracing::info!(
        target: "ragrep::ingest",
        "embedder ready: provider={} model={} dim={}",
        identity.provider,
        identity.model,
        dim
    );

    let cache_documents = embedder.cache_documents();
    let mut cache = if !cache_documents || force {
        embed::cache::Cache::empty(&identity.provider, &identity.model, dim)
    } else {
        embed::cache::load(&index_dir, &identity.provider, &identity.model, dim)?
    };
    tracing::info!(
        target: "ragrep::ingest",
        "embed cache: {} entries ({})",
        cache.len(),
        if cache_documents { "enabled" } else { "disabled" }
    );

    let keys = embed::cache::Keys::new(embedder);
    let hashes: Vec<embed::cache::Hash> = chunks
        .iter()
        .map(|c| match c.asset {
            Some(asset) => keys.image(asset.mime, asset.hash),
            None => keys.text(c.title, c.content),
        })
        .collect();
    // For a native embedder, an entry of a previous key format serves under
    // the current key when its vector is not a repeat as tiling writes it:
    // before the current format, a tiled embedder could share keys with a
    // native one of the same length.
    if !cache.is_empty() && embedder.tiled_from().is_none() {
        let previous = embed::cache::Keys::previous(embedder);
        for (i, chunk) in chunks.iter().enumerate() {
            for keys in &previous {
                if cache.contains(&hashes[i]) {
                    break;
                }
                let old = match chunk.asset {
                    Some(asset) => keys.image(asset.mime, asset.hash),
                    None => keys.text(chunk.title, chunk.content),
                };
                if let Some(vector) = cache.remove(&old) {
                    if vector.len() == dim && !embed::expand::tiled(&vector) {
                        cache.insert(hashes[i], vector);
                    }
                }
            }
        }
    }

    // A preserved chunk keeps the exact row it is served with: its source is
    // not part of this publish, and the cache can lack it after an
    // activation of an older generation. The cache gets a copy for chunks of
    // this publish with the same input.
    if let Some(rows) = &preserved.vectors {
        for (i, &row) in preserved.rows.iter().enumerate() {
            if !cache.contains(&hashes[i]) {
                cache.insert(hashes[i], rows.row(row).to_vec());
            }
        }
    }

    // Chunks the cache misses, in chunk order. Identical input embeds once,
    // but the source decides each image segment on its own: whether it serves
    // an image is a decision per document and asset, not per hash, and holds
    // also when a vector for that hash is already at hand.
    let mut skipped: Vec<usize> = Vec::new();
    let mut texts: Vec<usize> = Vec::new();
    let mut images: Vec<usize> = Vec::new();
    for (i, hash) in hashes.iter().enumerate() {
        let chunk = chunks.at(i);
        match (chunk.asset, cache.contains(hash)) {
            (None, false) => texts.push(i),
            (Some(_), false) => images.push(i),
            (Some(asset), true) if i >= preserved.rows.len() => {
                let asset = models::Asset::from(asset);
                let permitted = source.permits(chunk.doc_id, &asset).with_context(|| {
                    format!("checking asset {} of document {}", asset.id, chunk.doc_id)
                })?;
                if !permitted {
                    skipped.push(i);
                }
            }
            _ => {}
        }
    }
    let mut queued: HashSet<embed::cache::Hash> = HashSet::new();
    let texts: Vec<usize> = texts
        .into_iter()
        .filter(|&i| queued.insert(hashes[i]))
        .collect();
    let planned = texts.len()
        + images
            .iter()
            .map(|&i| hashes[i])
            .collect::<HashSet<_>>()
            .len();
    let cached_count = chunks.len() - texts.len() - images.len() - skipped.len();
    tracing::info!(
        target: "ragrep::ingest",
        "embed plan: {} new, {} cached",
        planned,
        cached_count
    );

    let mut run = Run {
        cfg,
        embedder,
        chunks,
        checkpoint: embed::checkpoint::path(&index_dir, &identity),
        progress,
        planned,
        cached: cached_count,
        done: 0,
    };
    let embed_start = Instant::now();
    let log_progress = EmbedProgress::start(planned, cached_count);
    tracing::info!(
        target: "ragrep::ingest",
        "embed started: new={} cached={} dim={}",
        planned,
        cached_count,
        dim
    );
    let inputs: Vec<(usize, Option<Vec<u8>>)> = texts.into_iter().map(|i| (i, None)).collect();
    run.embed(&inputs, &hashes, &mut cache)?;
    drop(inputs);

    let mut batch: Vec<(usize, Option<Vec<u8>>)> = Vec::new();
    let mut held = 0usize;
    for i in images {
        let chunk = chunks.at(i);
        let asset = models::Asset::from(chunk.asset.expect("image segment has an asset"));
        let Some(bytes) = read_image(source, chunk.doc_id, &asset)? else {
            if i < preserved.rows.len() {
                bail!(
                    "image {} of document {} in index {} has no vector to keep and the source served no bytes; publish index {} first",
                    asset.id,
                    chunk.doc_id,
                    chunk.index_id,
                    chunk.index_id
                );
            }
            skipped.push(i);
            continue;
        };
        if !queued.insert(hashes[i]) {
            continue;
        }
        if held > 0 && held + bytes.len() > IMAGE_BYTES_PER_EMBED {
            run.embed(&batch, &hashes, &mut cache)?;
            batch.clear();
            held = 0;
        }
        held += bytes.len();
        batch.push((i, Some(bytes)));
    }
    run.embed(&batch, &hashes, &mut cache)?;
    drop(batch);
    drop(log_progress);
    skipped.sort_unstable();
    tracing::info!(
        target: "ragrep::ingest",
        "embed complete: new={} cached={} dim={} elapsed={:.1}s",
        run.done,
        cached_count,
        dim,
        embed_start.elapsed().as_secs_f64()
    );
    let embedded = run.done;

    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(chunks.len() - skipped.len());
    let mut live: Vec<(embed::cache::Hash, usize)> = Vec::new();
    let mut saved: HashSet<embed::cache::Hash> = HashSet::new();
    let mut taken: HashMap<embed::cache::Hash, usize> = HashMap::new();
    for (i, hash) in hashes.iter().enumerate() {
        if skipped.binary_search(&i).is_ok() {
            continue;
        }
        let row = match (&preserved.vectors, preserved.rows.get(i)) {
            (Some(active), Some(&at)) => active.row(at).to_vec(),
            _ => match taken.entry(*hash) {
                Entry::Occupied(at) => rows[*at.get()].clone(),
                Entry::Vacant(slot) => {
                    slot.insert(rows.len());
                    cache
                        .remove(hash)
                        .context("embedding missing for hash after embed step")?
                }
            },
        };
        if saved.insert(*hash) {
            live.push((*hash, rows.len()));
        }
        rows.push(row);
    }
    drop(cache);
    if cache_documents {
        embed::cache::save_rows(
            &index_dir,
            &identity.provider,
            &identity.model,
            dim,
            live.iter().map(|(hash, at)| (hash, rows[*at].as_slice())),
        )?;
    }
    if !force {
        embed::cache::remove_legacy_tiled_document_caches(&index_dir, &identity)?;
    }

    let kind = store::IndexKind::parse(&cfg.retrieval.dense_kind).with_context(|| {
        format!(
            "invalid retrieval.dense_kind={:?} in config",
            cfg.retrieval.dense_kind
        )
    })?;
    let vectors = store::Vectors {
        rows,
        embedder: identity,
        kind,
        hnsw: HnswBuildOptions {
            ef_construction: cfg.retrieval.hnsw_ef_construction,
            ef_search: cfg.retrieval.hnsw_ef_search,
        },
    };
    Ok(Embedded {
        vectors,
        cached: chunks.len() - embedded - skipped.len(),
        skipped,
    })
}

/// The embed calls of one publish and their shared progress.
struct Run<'a> {
    cfg: &'a Config,
    embedder: &'a dyn Embedder,
    chunks: &'a Staged,
    checkpoint: std::path::PathBuf,
    progress: &'a dyn Fn(Progress),
    /// Inputs the publish expects to embed; image segments the source does
    /// not serve lower the real count.
    planned: usize,
    cached: usize,
    /// Inputs embedded so far.
    done: usize,
}

impl Run<'_> {
    /// Embed the chunks at the positions of `inputs`, with the bytes of each
    /// image segment, into `cache`.
    // SHORTCUT: each call checkpoints on its own, so a publish that embeds
    // its images in several calls resumes only the call that failed, and only
    // when no earlier call runs first. Upgrade path: save the embed cache
    // after each call.
    fn embed(
        &mut self,
        inputs: &[(usize, Option<Vec<u8>>)],
        hashes: &[embed::cache::Hash],
        cache: &mut embed::cache::Cache,
    ) -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        let parts: Vec<embed::Input<'_>> = inputs
            .iter()
            .map(|(i, bytes)| {
                let chunk = self.chunks.at(*i);
                match (chunk.asset, bytes) {
                    (Some(asset), Some(bytes)) => {
                        embed::Input::image(chunk.title, asset.mime, bytes)
                    }
                    _ => embed::Input::text(chunk.title, chunk.content),
                }
            })
            .collect();
        let (done, planned, cached) = (self.done, self.planned, self.cached);
        let progress = self.progress;
        let vectors = self
            .embedder
            .embed_inputs(
                &parts,
                self.cfg.ingest.batch_size,
                Some(&self.checkpoint),
                &|finished, _| {
                    progress(Progress::new(
                        "embedding",
                        Some(done + finished + cached),
                        Some(planned + cached),
                        "chunks",
                        cached,
                    ));
                },
            )
            .context("embedding new chunks")?;
        if vectors.len() != inputs.len() {
            bail!(
                "embedder returned {} vectors for {} chunks",
                vectors.len(),
                inputs.len()
            );
        }
        for ((i, _), vector) in inputs.iter().zip(vectors) {
            cache.insert(hashes[*i], vector);
        }
        self.done += inputs.len();
        Ok(())
    }
}

/// The checked bytes of image `asset` of document `document`, or `None` when
/// the source does not serve them.
fn read_image(
    source: &dyn Source,
    document: &str,
    asset: &models::Asset,
) -> Result<Option<Vec<u8>>> {
    let Some(bytes) = source
        .asset(document, asset)
        .with_context(|| format!("reading asset {} of document {document}", asset.id))?
    else {
        return Ok(None);
    };
    super::verify_asset(document, asset, &bytes)?;
    Ok(Some(bytes))
}

/// Read and chunk every document of the scope, one document at a time, into
/// `chunks` after the records already there. The new chunks come out grouped
/// by index (sorted by id) and then by document id, so a publish is
/// deterministic whatever order the source emits.
fn read_scope(
    cfg: &Config,
    registry: &IndexRegistry,
    source: &dyn Source,
    scope: &plugin::Scope,
    chunks: &mut Staged,
) -> Result<BTreeMap<String, usize>> {
    let mut targets: Vec<Target> = match scope {
        plugin::Scope::All => registry
            .ids()
            .map(|id| registry.target(id))
            .collect::<Result<_>>()?,
        plugin::Scope::Index(target) => vec![target.clone()],
    };
    targets.sort_by(|a, b| a.index_id().cmp(b.index_id()));

    let mut order: Vec<usize> = (0..chunks.len()).collect();
    let mut indexes = BTreeMap::new();
    for target in &targets {
        // A later document with the same id replaces the earlier one; the
        // earlier records stay in the segments but leave the order.
        let mut docs: BTreeMap<String, Range<usize>> = BTreeMap::new();
        source.documents(target, &mut |doc| {
            if doc.index_id != target.index_id()
                || doc.id != format!("{}:{}", doc.index_id, doc.record_id)
            {
                bail!(
                    "source returned document {} (index {}, record {}) for index {}",
                    doc.id,
                    doc.index_id,
                    doc.record_id,
                    target.index_id()
                );
            }
            crate::models::validate_assets(&doc.assets)
                .with_context(|| format!("document {}", doc.id))?;
            let start = chunks.len();
            for chunk in chunk::chunk_document(
                &doc,
                cfg.ingest.max_chunk_tokens,
                cfg.ingest.chunk_overlap_tokens,
            ) {
                chunks.push(&chunk)?;
            }
            docs.insert(doc.id, start..chunks.len());
            Ok(())
        })?;
        if !docs.is_empty() {
            indexes.insert(target.index_id().to_string(), docs.len());
        }
        order.extend(docs.into_values().flatten());
    }
    chunks.reorder(order);
    Ok(indexes)
}

/// The chunks of the indexes a scoped publish does not replace, staged
/// first.
#[derive(Default)]
struct Preserved {
    /// The row in the active generation of each preserved chunk, in staged
    /// order.
    rows: Vec<usize>,
    /// The vector rows of the active generation, when this publish's embedder
    /// wrote them.
    vectors: Option<Flat>,
}

fn check_tiling_change(
    active: &mut store::ActiveGeneration<'_>,
    requested: Option<&EmbedderManifest>,
) -> Result<()> {
    let tiling =
        |identity: &EmbedderManifest| identity.tiled_from.map(|native| (native, identity.dim));
    let requested = requested.and_then(tiling);
    let previous = active.manifest.embedder.as_ref();
    let differs = if previous.is_some_and(|identity| identity.identity < IDENTITY) {
        requested.is_some() || !active.verify_legacy_native()?
    } else {
        previous.and_then(tiling) != requested
    };
    if differs {
        bail!(
            "Cannot change vector tiling for generation {}. Run ragrep ingest --force without --index to rebuild all indexes.",
            active.manifest.generation_id
        );
    }
    Ok(())
}

/// Stage the chunks of every index a scoped publish does not replace. The
/// active generation decides what that is, not the configuration: an index
/// the configuration no longer names keeps its chunks until a publish of all
/// indexes.
fn preserve_other_indexes(
    active: Option<&store::ActiveGeneration<'_>>,
    scope: &plugin::Scope,
    embedder: Option<&EmbedderManifest>,
    chunks: &mut Staged,
) -> Result<Preserved> {
    if matches!(scope, plugin::Scope::All) {
        return Ok(Preserved::default());
    }
    let Some(active) = active else {
        return Ok(Preserved::default());
    };
    let existing = active.load_chunks()?;
    let keep = |chunk: crate::index::chunks::Ref<'_>| !scope_matches(scope, chunk.index_id);
    chunks.extend(&existing, keep)?;
    let rows: Vec<usize> = existing
        .iter()
        .enumerate()
        .filter(|(_, chunk)| keep(*chunk))
        .map(|(i, _)| i)
        .collect();
    let vectors = match embedder {
        Some(embedder) if !rows.is_empty() => active.load_rows(embedder)?,
        _ => None,
    };
    Ok(Preserved { rows, vectors })
}

fn scope_matches(scope: &plugin::Scope, index_id: &str) -> bool {
    match scope {
        plugin::Scope::All => true,
        plugin::Scope::Index(target) => index_id == target.index_id(),
    }
}

fn scope_label(scope: &plugin::Scope) -> String {
    match scope {
        plugin::Scope::All => "all indexes".into(),
        plugin::Scope::Index(target) => format!("index {}", target.index_id()),
    }
}

struct EmbedProgress {
    stop: Option<mpsc::Sender<()>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl EmbedProgress {
    fn start(new_count: usize, cached_count: usize) -> Self {
        let interval = embed_progress_interval();
        if interval.is_zero() {
            return Self {
                stop: None,
                handle: None,
            };
        }
        let (stop_tx, stop_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let start = Instant::now();
            while stop_rx.recv_timeout(interval).is_err() {
                tracing::info!(
                    target: "ragrep::ingest",
                    "embed still running: new={} cached={} elapsed={:.1}s",
                    new_count,
                    cached_count,
                    start.elapsed().as_secs_f64()
                );
            }
        });
        Self {
            stop: Some(stop_tx),
            handle: Some(handle),
        }
    }
}

impl Drop for EmbedProgress {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn embed_progress_interval() -> Duration {
    let Some(ms) = std::env::var("RAGREP_EMBED_PROGRESS_INTERVAL_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    else {
        return DEFAULT_EMBED_PROGRESS_INTERVAL;
    };
    Duration::from_millis(ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IndexConfig;
    use crate::index::chunks::Chunks;
    use crate::models::Chunk;

    fn chunk(id: &str, index_id: &str) -> Chunk {
        Chunk {
            id: id.to_string(),
            doc_id: id.to_string(),
            content: format!("{id} content"),
            title: format!("{id} title"),
            index_id: index_id.to_string(),
            record_id: id.to_string(),
            metadata: Default::default(),
            asset: None,
        }
    }

    fn registry(entries: &[(&str, &str)]) -> IndexRegistry {
        let cfg: Vec<IndexConfig> = entries
            .iter()
            .map(|(id, connector)| IndexConfig {
                id: id.to_string(),
                connector: connector.to_string(),
                metadata_indexes: Vec::new(),
            })
            .collect();
        IndexRegistry::from_config(&cfg).unwrap()
    }

    fn replace(existing: &[Chunk], replacement: &[Chunk], scope: &plugin::Scope) -> Vec<String> {
        let mut chunks = Staged::default();
        chunks
            .extend(&Chunks::encode(existing).unwrap(), |chunk| {
                !scope_matches(scope, chunk.index_id)
            })
            .unwrap();
        for chunk in replacement {
            chunks.push(chunk).unwrap();
        }
        chunks.iter().map(|chunk| chunk.id.to_string()).collect()
    }

    #[test]
    fn index_scoped_chunks_replace_only_selected_index() {
        let existing = vec![
            chunk("old-articles", "help-articles"),
            chunk("other-offers", "help-offers"),
            chunk("youtube-video", "help-videos"),
        ];
        let replacement = vec![chunk("new-articles", "help-articles")];
        let registry = registry(&[
            ("help-articles", "freshdesk"),
            ("help-offers", "freshdesk"),
            ("help-videos", "youtube"),
        ]);
        let scope = plugin::scope(&registry, Some("help-articles")).unwrap();

        let ids = replace(&existing, &replacement, &scope);

        assert_eq!(ids, vec!["other-offers", "youtube-video", "new-articles"]);
    }

    #[test]
    fn scope_all_replaces_every_chunk() {
        let existing = vec![
            chunk("old-articles", "help-articles"),
            chunk("youtube-video", "help-videos"),
        ];
        let replacement = vec![chunk("new-articles", "help-articles")];

        let ids = replace(&existing, &replacement, &plugin::Scope::All);

        assert_eq!(ids, vec!["new-articles"]);
    }
}
