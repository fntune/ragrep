//! Per-generation runtime index store.
//!
//! Generation layout:
//!
//! ```text
//! data/index/
//!   CURRENT                  # one line: "g/<active_id>"  (commit point)
//!   g/
//!     01H...abc/             # previous generation (kept until N+1 publishes)
//!       manifest.json
//!       chunks.bin           # chunks.msgpack in generations written before it
//!       embeddings.bin
//!       bm25.msgpack
//!     01H...def/             # active generation
//!       manifest.json
//!       chunks.bin
//!       embeddings.bin
//!       bm25.msgpack
//! ```
//!
//! - **Publish** writes the new generation directory in full, then renames
//!   `CURRENT.tmp` → `CURRENT`. The single rename is the atomic commit. A
//!   crash mid-publish leaves `CURRENT` pointing at the previous generation;
//!   `load_runtime` continues to load it cleanly.
//! - **Load** reads `CURRENT`, opens the referenced generation, and verifies
//!   each data file's byte count + sha256 against the manifest, plus the
//!   embedder identity against the runtime-configured embedder. Mismatches
//!   fail loudly rather than producing silent corruption.
//! - **GC** retains the active + one previous generation; older directories
//!   are deleted on successful publish.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use fs2::FileExt;
use sha2::{Digest, Sha256};

use crate::embed::expand;
use crate::index::bm25::Bm25;
use crate::index::chunks::{self, Chunks, Staged};
use crate::index::dense::DenseIndex;
use crate::index::flat::Flat;
use crate::index::hnsw::{
    BuildOptions as HnswBuildOptions, Hnsw, HnswGraph, SearchOptions as HnswSearchOptions,
};
use crate::index::manifest::{
    self, Bm25Entry, ChunksEntry, ChunksFormat, EmbedderManifest, EmbedderMismatch,
    EmbeddingsEntry, FileEntry, Manifest, Rebuild, FILE_BM25, FILE_EMBEDDINGS, FILE_HNSW, FILE_SQ8,
    IDENTITY, INDEX_KIND_FLAT, INDEX_KIND_HNSW, INDEX_KIND_NONE,
};
use crate::models::Chunk;

const LOCK_FILE: &str = ".index.lock";
const HNSW_BUILD_HEARTBEAT: Duration = Duration::from_secs(10);
/// Generations the server retains on disk: the active one plus one previous
/// (rollback window). Older directories are removed on successful publish.
pub const RETAIN_GENERATIONS: NonZeroUsize = NonZeroUsize::new(2).unwrap();

/// Dense index variant chosen at ingest time. Determines which file shape is
/// written under `g/<id>/` (embeddings + optional hnsw.msgpack) and which
/// `DenseIndex` backend is loaded at serve time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexKind {
    Flat,
    Hnsw,
}

impl IndexKind {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "flat" => Ok(IndexKind::Flat),
            "hnsw" => Ok(IndexKind::Hnsw),
            other => bail!("unknown index kind {other:?}; expected flat or hnsw"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            IndexKind::Flat => INDEX_KIND_FLAT,
            IndexKind::Hnsw => INDEX_KIND_HNSW,
        }
    }
}

pub struct RuntimeIndex {
    pub chunks: Chunks,
    /// Boxed dense backend. `Flat` for `index_kind = "flat"`, `Hnsw` for
    /// `"hnsw"`, `None` for `"none"`. Callers in `query::` consume this
    /// through `&dyn DenseIndex`.
    pub dense: Option<Box<dyn DenseIndex>>,
    pub bm25: Bm25,
    pub manifest: Manifest,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeOptions {
    pub hnsw_search: HnswSearchOptions,
}

pub struct VectorExport {
    pub manifest: Manifest,
    pub chunks: Chunks,
    pub embeddings: Vec<Vec<f32>>,
}

/// Stream the active generation's chunks and raw dense vectors for benchmark
/// adapters. This verifies the generation exactly like [`load_vector_export`],
/// but keeps only one embedding row in memory while the caller writes output.
pub fn stream_vector_export(
    index_dir: &Path,
    embedder: &EmbedderManifest,
    mut write_manifest: impl FnMut(&Manifest) -> Result<()>,
    mut write_row: impl FnMut(chunks::Ref<'_>, &[f32]) -> Result<()>,
) -> Result<usize> {
    let expected_dim = embedder.dim as usize;
    if expected_dim == 0 {
        bail!("embedding dim must be > 0");
    }

    let _lock = lock(index_dir, LockMode::Shared)?;
    let Some(id) = manifest::read_current(index_dir)? else {
        bail!("no active generation in {}", index_dir.display());
    };
    let generation_dir = manifest::generation_dir(index_dir, &id);
    if !generation_dir.is_dir() {
        bail!("generation {id} not found: {}", generation_dir.display());
    }
    let mut manifest = Manifest::read(&generation_dir)?;
    verify_embedder(
        &generation_dir,
        &mut manifest,
        Some(embedder),
        Manifest::verify_data,
    )?;
    let rows = vector_rows(&manifest)?;
    let chunks = read_chunks(&generation_dir, &manifest)?;
    if chunks.len() != rows {
        bail!(
            "chunk count {} does not match embedding rows {rows} in generation {id}",
            chunks.len(),
        );
    }

    write_manifest(&manifest)?;

    let mut embeddings = File::open(generation_dir.join(FILE_EMBEDDINGS))
        .with_context(|| format!("opening {}", generation_dir.join(FILE_EMBEDDINGS).display()))?;
    let mut row = vec![0.0_f32; expected_dim];
    for chunk in chunks.iter() {
        {
            let row_bytes = bytemuck::cast_slice_mut(row.as_mut_slice());
            embeddings.read_exact(row_bytes).with_context(|| {
                format!(
                    "reading embedding row for chunk {} from {}",
                    chunk.id,
                    generation_dir.join(FILE_EMBEDDINGS).display()
                )
            })?;
        }
        write_row(chunk, row.as_slice())?;
    }

    Ok(chunks.len())
}

pub fn load_runtime(index_dir: &Path, embedder: &EmbedderManifest) -> Result<RuntimeIndex> {
    load_runtime_with_options(index_dir, Some(embedder), RuntimeOptions::default())
}

/// Load the active generation for an engine with the given embedder, `None`
/// for an engine without one.
pub fn load_runtime_with_options(
    index_dir: &Path,
    embedder: Option<&EmbedderManifest>,
    options: RuntimeOptions,
) -> Result<RuntimeIndex> {
    let _lock = lock(index_dir, LockMode::Shared)?;
    let Some(id) = manifest::read_current(index_dir)? else {
        bail!("no active generation in {}", index_dir.display());
    };
    load_generation(index_dir, &id, embedder, options)
}

/// Check that the generation's vectors are `expected`'s. A generation written
/// before [`IDENTITY`] passes for a native embedder when none of its rows is
/// tiled, and then counts as the current version in `manifest`; the file on
/// disk keeps its manifest until the next publish. For a tiling embedder it
/// stays a [`Rebuild`] error: rows of an unknown native dimension cannot be
/// proven to be its own.
fn verify_embedder(
    generation_dir: &Path,
    manifest: &mut Manifest,
    expected: Option<&EmbedderManifest>,
    verify_files: impl FnOnce(&Manifest, &Path) -> Result<()>,
) -> Result<()> {
    let legacy = match manifest.verify_embedder(expected) {
        Ok(()) => None,
        Err(err) if err.is::<Rebuild>() && expected.is_some_and(|e| e.tiled_from.is_none()) => {
            Some(err)
        }
        Err(err) => return Err(err),
    };
    verify_files(manifest, generation_dir)?;
    if let Some(err) = legacy {
        if !verify_legacy_native(generation_dir, manifest)? {
            return Err(err);
        }
    }
    Ok(())
}

fn verify_legacy_native(generation_dir: &Path, manifest: &mut Manifest) -> Result<bool> {
    if !proven_native(generation_dir, manifest)? {
        return Ok(false);
    }
    manifest
        .embedder
        .as_mut()
        .expect("legacy vector generation has an embedder")
        .identity = IDENTITY;
    Ok(true)
}

/// Whether no row of the embeddings file is tiled (see [`expand::tiled`]).
// SHORTCUT: the check reads every row, O(rows x dim), at each load of a
// generation written before IDENTITY, because the manifest on disk keeps its
// old version until the next publish writes the current one. Upgrade path:
// publish once after the upgrade.
fn proven_native(generation_dir: &Path, manifest: &Manifest) -> Result<bool> {
    let dim = manifest
        .embedder
        .as_ref()
        .with_context(|| format!("generation {} has no embedder", manifest.generation_id))?
        .dim as usize;
    let path = generation_dir.join(FILE_EMBEDDINGS);
    let rows = Flat::open(&path, dim).with_context(|| format!("opening {}", path.display()))?;
    Ok(!(0..rows.n).any(|i| expand::tiled(rows.row(i))))
}

fn vector_rows(manifest: &Manifest) -> Result<usize> {
    manifest
        .embeddings
        .as_ref()
        .map(|embeddings| embeddings.rows as usize)
        .with_context(|| format!("generation {} has no embeddings", manifest.generation_id))
}

/// Fraction of physical RAM the mmapped rows may occupy and still be
/// prefaulted at load. Above it, walking the file would evict the pages a
/// serving process needs hot (the HNSW traversal set, chunks, BM25), so the
/// rows fault lazily instead.
const PREFAULT_RAM_FRACTION: f64 = 0.75;

/// Fraction of physical RAM the f32 rows may occupy for the HNSW beam to
/// rely on their residency. Stricter than the prefault gate: prefaulting is
/// a one-time cost, but a beam betting on residency loses to chunks, BM25,
/// and everything else competing for the same pages — measured as 144-255ms
/// filtered p99 tails with f32 rows at 71% of RAM. Above this, the beam
/// walks the int8 mirror instead.
const BEAM_F32_RESIDENCY_FRACTION: f64 = 0.6;

fn should_prefault(bytes: usize) -> bool {
    fits_ram_fraction(bytes, PREFAULT_RAM_FRACTION)
}

fn beam_relies_on_f32(bytes: usize) -> bool {
    fits_ram_fraction(bytes, BEAM_F32_RESIDENCY_FRACTION)
}

fn fits_ram_fraction(bytes: usize, fraction: f64) -> bool {
    match physical_ram_bytes() {
        Some(ram) => (bytes as f64) <= (ram as f64) * fraction,
        // Unknown RAM: keep the historical prefault-always behavior.
        None => true,
    }
}

fn physical_ram_bytes() -> Option<u64> {
    // SAFETY: sysconf takes no pointers and returns -1 on unsupported names.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGE_SIZE) };
    (pages > 0 && page_size > 0).then(|| pages as u64 * page_size as u64)
}

/// Load and fully verify a specific generation (data integrity + embedder
/// identity), independent of `CURRENT`. Lock-free: the caller already holds an
/// index lock — a shared lock when [`load_runtime`] reads the active
/// generation, or the exclusive [`PublishGuard`] when [`PublishGuard::activate`]
/// loads a generation to verify it BEFORE committing `CURRENT` to it.
fn load_generation(
    index_dir: &Path,
    id: &str,
    embedder: Option<&EmbedderManifest>,
    options: RuntimeOptions,
) -> Result<RuntimeIndex> {
    let generation_dir = manifest::generation_dir(index_dir, id);
    if !generation_dir.is_dir() {
        bail!("generation {id} not found: {}", generation_dir.display());
    }
    let mut manifest = Manifest::read(&generation_dir)?;
    if manifest.generation_id != id {
        bail!(
            "manifest generation id {} does not match directory {id}",
            manifest.generation_id
        );
    }
    verify_embedder(
        &generation_dir,
        &mut manifest,
        embedder,
        Manifest::verify_data,
    )?;
    let chunks = read_chunks(&generation_dir, &manifest)?;
    let bm25 = read_bm25(&generation_dir.join(FILE_BM25))?;
    let dense = open_dense(&generation_dir, &manifest, chunks.len(), options)?;
    Ok(RuntimeIndex {
        chunks,
        dense,
        bm25,
        manifest,
    })
}

/// Open the dense backend the manifest names over the generation's vector
/// files; `None` for a generation without vectors.
fn open_dense(
    generation_dir: &Path,
    manifest: &Manifest,
    chunks: usize,
    options: RuntimeOptions,
) -> Result<Option<Box<dyn DenseIndex>>> {
    let id = &manifest.generation_id;
    if manifest.index_kind == INDEX_KIND_NONE {
        return Ok(None);
    }
    let expected_rows = vector_rows(manifest)?;
    if chunks != expected_rows {
        bail!(
            "chunk count {chunks} does not match embedding rows {expected_rows} in generation {id}"
        );
    }
    let expected_dim = manifest
        .embedder
        .as_ref()
        .with_context(|| format!("generation {id} has no embedder"))?
        .dim as usize;
    let dense: Box<dyn DenseIndex> = match manifest.index_kind.as_str() {
        INDEX_KIND_FLAT => Box::new({
            let flat = if manifest.sq8.is_some() {
                Flat::open_with_sq8(
                    &generation_dir.join(FILE_EMBEDDINGS),
                    &generation_dir.join(FILE_SQ8),
                    expected_dim,
                )
                .with_context(|| format!("mmapping embeddings+sq8 for generation {id}"))?
            } else {
                Flat::open(&generation_dir.join(FILE_EMBEDDINGS), expected_dim)
                    .with_context(|| format!("mmapping embeddings for generation {id}"))?
            };
            // Exact scans stream every row; pay the page faults at load time so
            // /ready means scan-ready instead of SSD-bound first queries. With
            // an int8 mirror the scan store is the mirror; the f32 rows serve
            // only short rescore reads, warmed only when both stores fit
            // together (walking a too-big f32 file would evict the mirror).
            if should_prefault(flat.scan_byte_len()) {
                flat.prefault_scan();
            }
            if flat.has_sq8() && should_prefault(flat.scan_byte_len() + flat.byte_len()) {
                flat.prefault();
            }
            flat
        }),
        INDEX_KIND_HNSW => Box::new({
            // Use the int8 mirror when the f32 rows can exceed available RAM.
            // Both paths compute exact f32 scores for the final ranking.
            let fp32_bytes = std::fs::metadata(generation_dir.join(FILE_EMBEDDINGS))
                .map(|m| m.len() as usize)
                .unwrap_or(usize::MAX);
            let sq8_path = (manifest.sq8.is_some() && !beam_relies_on_f32(fp32_bytes))
                .then(|| generation_dir.join(FILE_SQ8));
            tracing::info!(
                generation = %id,
                beam_store = if sq8_path.is_some() { "sq8" } else { "f32" },
                fp32_bytes,
                "hnsw beam store selected"
            );
            let hnsw = Hnsw::load_with_exact(
                &generation_dir.join(FILE_HNSW),
                &generation_dir.join(FILE_EMBEDDINGS),
                sq8_path.as_deref(),
                expected_dim,
                options.hnsw_search,
            )
            .with_context(|| format!("loading hnsw graph for generation {id}"))?;
            // Warm exactly the store the beam walks; warming the f32 rows on
            // top is only safe when both stores fit together — otherwise the
            // walk evicts the mirror it exists to protect.
            if should_prefault(hnsw.scan_byte_len()) {
                hnsw.prefault_scan();
            }
            if hnsw.scan_byte_len() != hnsw.byte_len()
                && should_prefault(hnsw.scan_byte_len() + hnsw.byte_len())
            {
                hnsw.prefault_exact();
            }
            hnsw
        }),
        other => bail!("unsupported index_kind {other:?} in generation {id}"),
    };
    Ok(Some(dense))
}

pub fn runtime_manifest(index_dir: &Path) -> Result<Manifest> {
    let _lock = lock(index_dir, LockMode::Shared)?;
    let Some(id) = manifest::read_current(index_dir)? else {
        bail!("no active generation in {}", index_dir.display());
    };
    Manifest::read(&manifest::generation_dir(index_dir, &id))
}

/// Load the active generation's chunks and raw dense vectors for diagnostics
/// and benchmark adapters. This verifies the generation exactly like
/// [`load_runtime`] but does not instantiate a search backend.
pub fn load_vector_export(index_dir: &Path, embedder: &EmbedderManifest) -> Result<VectorExport> {
    let expected_dim = embedder.dim as usize;
    let _lock = lock(index_dir, LockMode::Shared)?;
    let Some(id) = manifest::read_current(index_dir)? else {
        bail!("no active generation in {}", index_dir.display());
    };
    let generation_dir = manifest::generation_dir(index_dir, &id);
    if !generation_dir.is_dir() {
        bail!("generation {id} not found: {}", generation_dir.display());
    }
    let mut manifest = Manifest::read(&generation_dir)?;
    verify_embedder(
        &generation_dir,
        &mut manifest,
        Some(embedder),
        Manifest::verify_data,
    )?;
    let chunks = read_chunks(&generation_dir, &manifest)?;
    let embeddings = read_embeddings(&generation_dir.join(FILE_EMBEDDINGS), expected_dim)?;
    if chunks.len() != embeddings.len() {
        bail!(
            "chunk count {} does not match embedding rows {} in generation {id}",
            chunks.len(),
            embeddings.len()
        );
    }
    Ok(VectorExport {
        manifest,
        chunks,
        embeddings,
    })
}

pub fn load_chunks(index_dir: &Path) -> Result<Chunks> {
    let _lock = lock(index_dir, LockMode::Shared)?;
    let (generation_dir, manifest) = current_generation(index_dir)?;
    read_chunks(&generation_dir, &manifest)
}

/// Lock-free read of the active generation's directory and manifest. Callers
/// must already hold an index lock.
fn current_generation(index_dir: &Path) -> Result<(PathBuf, Manifest)> {
    read_active(index_dir)?
        .with_context(|| format!("no active generation in {}", index_dir.display()))
}

fn read_active(index_dir: &Path) -> Result<Option<(PathBuf, Manifest)>> {
    manifest::read_current(index_dir)?
        .map(|id| {
            let dir = manifest::generation_dir(index_dir, &id);
            let manifest = Manifest::read(&dir)?;
            Ok((dir, manifest))
        })
        .transpose()
}

/// Dense vectors of a generation, one row per chunk, and the embedder that
/// produced them.
pub struct Vectors {
    pub rows: Vec<Vec<f32>>,
    pub embedder: EmbedderManifest,
    pub kind: IndexKind,
    pub hnsw: HnswBuildOptions,
}

/// Atomically publish a new generation. Writes the data files into a fresh
/// `g/<id>/` directory (chunks + embeddings + bm25 always; hnsw.msgpack when
/// `kind == IndexKind::Hnsw`), then swaps `CURRENT`. Older generations beyond
/// the retain window are deleted on success.
///
/// Acquires the exclusive index lock for the publish. A read-modify-write
/// publish that must read the current corpus first (scoped ingest) holds the
/// lock across the whole span via [`PublishGuard`] instead, so this standalone
/// entry point is for full-corpus publishes that need no prior read.
pub fn save_generation(
    index_dir: &Path,
    chunks: &[Chunk],
    bm25: &Bm25,
    embeddings: &[Vec<f32>],
    embedder: &EmbedderManifest,
    kind: IndexKind,
) -> Result<Manifest> {
    let _lock = lock(index_dir, LockMode::Exclusive)?;
    write_generation(
        index_dir,
        &Staged::from_chunks(chunks)?,
        bm25,
        Some(Vectors {
            rows: embeddings.to_vec(),
            embedder: embedder.clone(),
            kind,
            hnsw: HnswBuildOptions::default(),
        }),
        None,
        RETAIN_GENERATIONS,
    )
}

/// Lock-free generation write. The caller must hold the exclusive index lock
/// (either via [`save_generation`] or a held [`PublishGuard`]); this performs
/// the data-file writes, the `CURRENT` swap, and GC without acquiring any lock
/// itself so it cannot self-deadlock against a lock the caller already owns.
fn write_generation(
    index_dir: &Path,
    chunks: &Staged,
    bm25: &Bm25,
    vectors: Option<Vectors>,
    mark: Option<String>,
    retain: NonZeroUsize,
) -> Result<Manifest> {
    if let Some(vectors) = &vectors {
        let dim = vectors.embedder.dim as usize;
        if vectors.rows.len() != chunks.len() {
            bail!(
                "embedding count {} does not match chunk count {}",
                vectors.rows.len(),
                chunks.len()
            );
        }
        for v in &vectors.rows {
            if v.len() != dim {
                bail!("embedding dim mismatch: expected {dim}, got {}", v.len());
            }
        }
    }

    let id = manifest::new_generation_id();
    let generation_dir = manifest::generation_dir(index_dir, &id);
    std::fs::create_dir_all(&generation_dir)
        .with_context(|| format!("creating {}", generation_dir.display()))?;

    let result = (|| -> Result<Manifest> {
        // Write each data file directly into the generation dir. The
        // generation only becomes visible when CURRENT is swapped at the end,
        // so partial writes here are recoverable.
        let chunks_format = if vectors
            .as_ref()
            .is_some_and(|v| v.embedder.tiled_from.is_some())
        {
            ChunksFormat::BinTiled
        } else {
            ChunksFormat::Bin
        };
        let chunks_path = generation_dir.join(chunks_format.file());
        let (chunks_sha, chunks_len) = write_hashed(&chunks_path, |writer| chunks.write(writer))?;
        let (bm25_sha, bm25_len) = write_msgpack(&generation_dir.join(FILE_BM25), bm25)?;
        let written = vectors
            .map(|vectors| write_vectors(&generation_dir, vectors))
            .transpose()?;

        let manifest = Manifest {
            generation_id: id.clone(),
            created_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or_default(),
            chunks: ChunksEntry {
                bytes: chunks_len,
                sha256: chunks_sha,
                count: chunks.len() as u32,
                format: chunks_format,
            },
            bm25: Bm25Entry {
                bytes: bm25_len,
                sha256: bm25_sha,
                n_docs: chunks.len() as u32,
            },
            index_kind: written
                .as_ref()
                .map_or(INDEX_KIND_NONE, |w| w.kind.as_str())
                .to_string(),
            embedder: written.as_ref().map(|w| w.embedder.clone()),
            embeddings: written.as_ref().map(|w| w.embeddings.clone()),
            hnsw: written.as_ref().and_then(|w| w.hnsw.clone()),
            sq8: written.map(|w| w.sq8),
            mark,
        };
        manifest.write(&generation_dir)?;

        // The caller holds the exclusive lock; the `CURRENT` swap is the atomic
        // commit point and needs no further locking here.
        manifest::write_current(index_dir, &id)?;
        Ok(manifest)
    })();

    match result {
        Ok(manifest) => {
            gc_old_generations(index_dir, retain).ok();
            Ok(manifest)
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&generation_dir);
            Err(e)
        }
    }
}

/// Manifest entries of the vector files a generation wrote.
struct Written {
    embedder: EmbedderManifest,
    embeddings: EmbeddingsEntry,
    sq8: FileEntry,
    hnsw: Option<FileEntry>,
    kind: IndexKind,
}

fn write_vectors(generation_dir: &Path, vectors: Vectors) -> Result<Written> {
    let Vectors {
        rows,
        embedder,
        kind,
        hnsw,
    } = vectors;
    let n = rows.len();
    let dim = embedder.dim as usize;
    let (emb_sha, emb_len) = write_embeddings(&generation_dir.join(FILE_EMBEDDINGS), &rows)?;
    // Both backends carry the int8 mirror: flat scans rank on it, and
    // the HNSW beam walks it at scales where the f32 rows are not
    // resident (final scores are f32-rescored either way).
    let (sq8_sha, sq8_len) = write_sq8(&generation_dir.join(FILE_SQ8), &rows, dim)?;
    // An empty generation has no graph to build; flat serves zero rows.
    let kind = if rows.is_empty() {
        IndexKind::Flat
    } else {
        kind
    };
    let hnsw = match kind {
        IndexKind::Flat => None,
        IndexKind::Hnsw => {
            let mut progress = HnswBuildProgress::start(n, dim);
            let graph = HnswGraph::build_owned_with_options(rows, hnsw)
                .context("building hnsw graph at ingest")?;
            progress.finish();
            let (sha, len) = write_hnsw(&generation_dir.join(FILE_HNSW), &graph)?;
            Some(FileEntry {
                bytes: len,
                sha256: sha,
                count: n as u32,
            })
        }
    };
    Ok(Written {
        embedder,
        embeddings: EmbeddingsEntry {
            bytes: emb_len,
            sha256: emb_sha,
            rows: n as u32,
            dim: dim as u32,
        },
        sq8: FileEntry {
            bytes: sq8_len,
            sha256: sq8_sha,
            count: n as u32,
        },
        hnsw,
        kind,
    })
}

/// Remove all generations and `CURRENT`. Intended for tests and explicit
/// "wipe the index" workflows.
pub fn clear_index(index_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(index_dir)
        .with_context(|| format!("creating {}", index_dir.display()))?;
    let _lock = lock(index_dir, LockMode::Exclusive)?;
    wipe(index_dir)
}

/// Lock-free wipe of `CURRENT`, all generations, the document embed caches,
/// which keep only the content of the active generation, and the embed
/// checkpoints of failed publishes. The caller must hold the exclusive index
/// lock (via [`clear_index`] or a held [`PublishGuard`]).
fn wipe(index_dir: &Path) -> Result<()> {
    let current = manifest::current_path(index_dir);
    match std::fs::remove_file(&current) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("removing {}", current.display()));
        }
    }
    for dir in [
        manifest::generations_dir(index_dir),
        crate::embed::cache::cache_dir(index_dir),
    ] {
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).with_context(|| format!("removing {}", dir.display())),
        }
    }
    for entry in
        std::fs::read_dir(index_dir).with_context(|| format!("listing {}", index_dir.display()))?
    {
        let path = entry?.path();
        let checkpoint = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(crate::embed::checkpoint::FILE_PREFIX));
        if checkpoint {
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        }
    }
    Ok(())
}

/// Whether a generation has been published in `index_dir`.
///
/// - `Ok(false)` — no `CURRENT` pointer (a fresh, never-ingested volume).
/// - `Ok(true)` — a `CURRENT` pointer is present; callers load it next, which
///   verifies the generation fully (missing dir, bad manifest, sha mismatch all
///   fail loudly in `load_runtime`).
/// - `Err` — `CURRENT` is present but unreadable / not a valid generation id.
///   This is corruption, NOT a fresh index: returning `false` here would let a
///   damaged volume masquerade as empty, so `serve` would start blank and a
///   reload could wipe a good in-memory runtime. Surface it instead. Cheap;
///   does not read generation data.
pub fn index_exists(index_dir: &Path) -> Result<bool> {
    Ok(manifest::read_current(index_dir)?.is_some())
}

/// The generation's chunks: `chunks.bin` mapped in place, or an older
/// generation's `chunks.msgpack` decoded once into a heap copy of that format.
fn read_chunks(generation_dir: &Path, manifest: &Manifest) -> Result<Chunks> {
    let path = generation_dir.join(manifest.chunks.format.file());
    let chunks = match manifest.chunks.format {
        ChunksFormat::Bin | ChunksFormat::BinTiled => Chunks::map(&path)?,
        ChunksFormat::Msgpack => {
            let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            let owned: Vec<Chunk> = rmp_serde::from_read(BufReader::new(file))
                .with_context(|| format!("parsing {}", path.display()))?;
            Chunks::encode(&owned).with_context(|| format!("encoding {}", path.display()))?
        }
    };
    let expected = manifest.chunks.count as usize;
    if chunks.len() != expected {
        bail!(
            "{} holds {} chunks; the manifest of generation {} names {expected}",
            path.display(),
            chunks.len(),
            manifest.generation_id
        );
    }
    Ok(chunks)
}

fn read_bm25(path: &Path) -> Result<Bm25> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    rmp_serde::from_read(BufReader::new(file))
        .with_context(|| format!("parsing {}", path.display()))
}

fn read_embeddings(path: &Path, dim: usize) -> Result<Vec<Vec<f32>>> {
    if dim == 0 {
        bail!("embedding dim must be > 0");
    }
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", path.display()))?;
    let row_bytes = dim * std::mem::size_of::<f32>();
    if bytes.len() % row_bytes != 0 {
        bail!(
            "embedding byte length {} is not divisible by row byte length {}",
            bytes.len(),
            row_bytes
        );
    }
    let (words, _) = bytes.as_chunks::<4>();
    let floats = words
        .iter()
        .map(|&chunk| f32::from_ne_bytes(chunk))
        .collect::<Vec<_>>();
    Ok(floats
        .chunks_exact(dim)
        .map(|row| row.to_vec())
        .collect::<Vec<_>>())
}

/// Encode `value` as named msgpack straight into the file, hashing as it
/// goes, so no in-memory copy of the encoding exists.
fn write_msgpack<T: serde::Serialize + ?Sized>(path: &Path, value: &T) -> Result<(String, u64)> {
    write_hashed(path, |writer| {
        rmp_serde::encode::write_named(writer, value)
            .with_context(|| format!("encoding {}", path.display()))
    })
}

fn write_embeddings(path: &Path, embeddings: &[Vec<f32>]) -> Result<(String, u64)> {
    write_hashed(path, |writer| {
        for v in embeddings {
            writer
                .write_all(bytemuck::cast_slice(v))
                .with_context(|| format!("writing {}", path.display()))?;
        }
        Ok(())
    })
}

fn write_hnsw(path: &Path, graph: &HnswGraph) -> Result<(String, u64)> {
    write_hashed(path, |writer| graph.write_to(writer))
}

fn write_sq8(path: &Path, embeddings: &[Vec<f32>], dim: usize) -> Result<(String, u64)> {
    write_hashed(path, |writer| {
        crate::index::sq8::Sq8::write_rows(
            writer,
            embeddings.iter().map(|v| v.as_slice()),
            dim,
            embeddings.len(),
        )
        .with_context(|| format!("writing {}", path.display()))
    })
}

fn write_hashed(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<HashingWriter<File>>) -> Result<()>,
) -> Result<(String, u64)> {
    let tmp = path.with_extension("tmp");
    let file = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    // Buffer above the hasher so it digests whole blocks, not each small
    // encoder write.
    let mut writer = BufWriter::with_capacity(1 << 16, HashingWriter::new(file));
    write(&mut writer)?;
    let (sha, len) = writer
        .into_inner()
        .map_err(|err| err.into_error())
        .with_context(|| format!("flushing {}", tmp.display()))?
        .finish();
    std::fs::rename(&tmp, path)
        .with_context(|| format!("renaming {} → {}", tmp.display(), path.display()))?;
    Ok((sha, len))
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes: u64,
}

impl<W> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    fn finish(self) -> (String, u64) {
        let digest = self.hasher.finalize();
        let sha = digest.iter().map(|b| format!("{b:02x}")).collect();
        (sha, self.bytes)
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Keep the active generation and the newest others up to `retain` in all.
/// Called only under the held exclusive lock (from [`write_generation`]);
/// does not lock itself.
fn gc_old_generations(index_dir: &Path, retain: NonZeroUsize) -> Result<()> {
    let Some(active) = manifest::read_current(index_dir)? else {
        return Ok(());
    };
    let mut ids = manifest::list_generation_ids(index_dir)?;
    // Newest first; keep the active id + one rollback window.
    ids.sort();
    ids.reverse();
    let mut to_keep = Vec::with_capacity(retain.get());
    to_keep.push(active.clone());
    for id in &ids {
        if to_keep.len() >= retain.get() {
            break;
        }
        if *id != active {
            to_keep.push(id.clone());
        }
    }
    for id in ids {
        if to_keep.contains(&id) {
            continue;
        }
        let dir = manifest::generation_dir(index_dir, &id);
        let _ = std::fs::remove_dir_all(&dir);
    }
    Ok(())
}

struct HnswBuildProgress {
    stop: Option<mpsc::Sender<()>>,
    handle: Option<JoinHandle<()>>,
    started: Instant,
    rows: usize,
    dim: usize,
}

impl HnswBuildProgress {
    fn start(rows: usize, dim: usize) -> Self {
        let started = Instant::now();
        eprintln!("hnsw build started: vectors={rows} dim={dim}");
        let (tx, rx) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("ragrep-hnsw-progress".into())
            .spawn(move || loop {
                match rx.recv_timeout(HNSW_BUILD_HEARTBEAT) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        eprintln!(
                            "hnsw build still running: vectors={rows} dim={dim} elapsed={:.1}s",
                            started.elapsed().as_secs_f64()
                        );
                    }
                }
            })
            .ok();

        Self {
            stop: Some(tx),
            handle,
            started,
            rows,
            dim,
        }
    }

    fn finish(&mut self) {
        self.stop();
        eprintln!(
            "hnsw build complete: vectors={} dim={} elapsed={:.1}s",
            self.rows,
            self.dim,
            self.started.elapsed().as_secs_f64()
        );
    }

    fn stop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for HnswBuildProgress {
    fn drop(&mut self) {
        self.stop();
    }
}

enum LockMode {
    Shared,
    Exclusive,
}

struct IndexLock(File);

fn lock(index_dir: &Path, mode: LockMode) -> Result<IndexLock> {
    std::fs::create_dir_all(index_dir)
        .with_context(|| format!("creating {}", index_dir.display()))?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(index_dir.join(LOCK_FILE))
        .with_context(|| format!("opening {}", index_dir.join(LOCK_FILE).display()))?;
    match mode {
        LockMode::Shared => file.lock_shared(),
        LockMode::Exclusive => file.lock_exclusive(),
    }
    .with_context(|| format!("locking {}", index_dir.join(LOCK_FILE).display()))?;
    Ok(IndexLock(file))
}

impl Drop for IndexLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Exclusive hold on an index for a read-modify-write publish.
///
/// Scoped ingest must read the current chunk corpus, drop the chunks belonging
/// to the scope, append the freshly-built ones, and republish. Doing the read
/// and the write under separate locks lets two concurrent publishes to
/// different indexes interleave and lost-update the shared corpus. The guard
/// holds the exclusive lock across the entire span so those publishes
/// serialize. Holding it across the embed call is acceptable: write QPS is low
/// and corpus correctness matters more than publish concurrency.
pub struct PublishGuard {
    index_dir: PathBuf,
    _lock: IndexLock,
}

/// Acquire the exclusive index lock for a read-modify-write publish. The
/// returned guard's methods run the lock-free internals so the whole
/// load-modify-save span happens under a single lock with no self-deadlock.
pub fn lock_publish(index_dir: &Path) -> Result<PublishGuard> {
    let lock = lock(index_dir, LockMode::Exclusive)?;
    Ok(PublishGuard {
        index_dir: index_dir.to_path_buf(),
        _lock: lock,
    })
}

pub(crate) struct ActiveGeneration<'a> {
    dir: PathBuf,
    pub(crate) manifest: Manifest,
    _guard: &'a PublishGuard,
    embeddings_verified: bool,
}

impl ActiveGeneration<'_> {
    pub(crate) fn load_chunks(&self) -> Result<Chunks> {
        self.manifest.verify_chunks(&self.dir)?;
        read_chunks(&self.dir, &self.manifest)
    }

    pub(crate) fn verify_legacy_native(&mut self) -> Result<bool> {
        self.manifest.verify_embeddings(&self.dir)?;
        if !verify_legacy_native(&self.dir, &mut self.manifest)? {
            return Ok(false);
        }
        self.embeddings_verified = true;
        Ok(true)
    }

    pub(crate) fn load_rows(&self, embedder: &EmbedderManifest) -> Result<Option<Flat>> {
        let mut manifest = self.manifest.clone();
        if let Err(err) =
            verify_embedder(&self.dir, &mut manifest, Some(embedder), |manifest, dir| {
                if self.embeddings_verified {
                    Ok(())
                } else {
                    manifest.verify_embeddings(dir)
                }
            })
        {
            if err.is::<EmbedderMismatch>() || err.is::<Rebuild>() {
                return Ok(None);
            }
            return Err(err);
        }
        let path = self.dir.join(FILE_EMBEDDINGS);
        let rows = Flat::open(&path, embedder.dim as usize)
            .with_context(|| format!("opening {}", path.display()))?;
        if rows.n != manifest.chunks.count as usize {
            bail!(
                "{} holds {} rows; generation {} has {} chunks",
                path.display(),
                rows.n,
                manifest.generation_id,
                manifest.chunks.count
            );
        }
        Ok(Some(rows))
    }
}

impl PublishGuard {
    pub(crate) fn active(&self) -> Result<Option<ActiveGeneration<'_>>> {
        Ok(
            read_active(&self.index_dir)?.map(|(dir, manifest)| ActiveGeneration {
                dir,
                manifest,
                _guard: self,
                embeddings_verified: false,
            }),
        )
    }

    /// Publish a new generation under the held exclusive lock and keep
    /// `retain` generations. `mark` is the caller's opaque cursor, committed
    /// together with `CURRENT`.
    pub fn write(
        &self,
        chunks: &Staged,
        bm25: &Bm25,
        vectors: Option<Vectors>,
        mark: Option<String>,
        retain: NonZeroUsize,
    ) -> Result<Manifest> {
        write_generation(&self.index_dir, chunks, bm25, vectors, mark, retain)
    }

    /// Serve the generation just written with the BM25 that built it: map its
    /// chunk file and open its vector files, with no hash pass over files
    /// this publish just hashed. Runs under the held lock, so GC of a later
    /// publish cannot remove those files first.
    pub fn runtime(
        &self,
        bm25: Bm25,
        manifest: Manifest,
        options: RuntimeOptions,
    ) -> Result<RuntimeIndex> {
        let generation_dir = manifest::generation_dir(&self.index_dir, &manifest.generation_id);
        let chunks = read_chunks(&generation_dir, &manifest)?;
        let dense = open_dense(&generation_dir, &manifest, chunks.len(), options)?;
        Ok(RuntimeIndex {
            chunks,
            dense,
            bm25,
            manifest,
        })
    }

    /// Wipe the index under the held exclusive lock.
    pub fn clear(&self) -> Result<()> {
        wipe(&self.index_dir)
    }

    /// Switch `CURRENT` to an existing retained generation, committing the
    /// pointer only AFTER the target fully loads (data integrity + embedder
    /// identity). Verifying before the swap means a corrupt or
    /// embedder-mismatched generation returns an error without poisoning
    /// `CURRENT` (which would brick the next restart). The held exclusive lock
    /// serializes this against ingest publishes + their GC, so the target can't
    /// be deleted between the existence check and the swap. Returns the loaded
    /// runtime so the caller can swap it in without a second disk read.
    pub fn activate(&self, id: &str, embedder: &EmbedderManifest) -> Result<RuntimeIndex> {
        self.activate_with_options(id, Some(embedder), RuntimeOptions::default())
    }

    pub fn activate_with_options(
        &self,
        id: &str,
        embedder: Option<&EmbedderManifest>,
        options: RuntimeOptions,
    ) -> Result<RuntimeIndex> {
        if !manifest::list_generation_ids(&self.index_dir)?
            .iter()
            .any(|g| g == id)
        {
            bail!("unknown generation {id}");
        }
        let runtime = load_generation(&self.index_dir, id, embedder, options)?;
        manifest::write_current(&self.index_dir, id)?;
        Ok(runtime)
    }
}

/// Path to the chunks file inside the active generation, useful for diagnostics.
/// Returns `None` when no generation is active.
pub fn active_chunks_path(index_dir: &Path) -> Option<PathBuf> {
    let id = manifest::read_current(index_dir).ok().flatten()?;
    let generation_dir = manifest::generation_dir(index_dir, &id);
    let format = Manifest::read(&generation_dir).ok()?.chunks.format;
    Some(generation_dir.join(format.file()))
}

/// The generation shape of builds before `chunks.bin`, for tests that load
/// one.
#[cfg(test)]
pub(crate) mod legacy {
    use super::*;

    /// Rewrite the active generation of `index_dir` as those builds wrote
    /// it: `chunks.msgpack`, and a manifest whose chunks entry has no format.
    pub(crate) fn downgrade(index_dir: &Path) {
        let id = manifest::read_current(index_dir).unwrap().unwrap();
        let dir = manifest::generation_dir(index_dir, &id);
        let current = Manifest::read(&dir).unwrap();
        assert_eq!(current.chunks.format, ChunksFormat::Bin);
        let owned: Vec<Chunk> = read_chunks(&dir, &current)
            .unwrap()
            .iter()
            .map(Chunk::from)
            .collect();
        let (sha256, bytes) =
            write_msgpack(&dir.join(manifest::FILE_CHUNKS_MSGPACK), &owned).unwrap();
        std::fs::remove_file(dir.join(manifest::FILE_CHUNKS)).unwrap();
        let mut raw = serde_json::to_value(&current).unwrap();
        raw["chunks"] = serde_json::json!({
            "bytes": bytes,
            "sha256": sha256,
            "count": owned.len(),
        });
        std::fs::write(
            dir.join(manifest::FILE_MANIFEST),
            serde_json::to_vec_pretty(&raw).unwrap(),
        )
        .unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::MetaValue;
    use std::collections::BTreeMap;

    const PROV: &str = "voyage";
    const MODEL: &str = "voyage-code-3";

    #[test]
    fn prefault_gates_on_physical_ram() {
        let ram = physical_ram_bytes().expect("RAM probe works on macOS/Linux");
        assert!(should_prefault(0));
        assert!(should_prefault((ram / 2) as usize));
        assert!(!should_prefault(usize::MAX));
    }

    fn chunk(id: &str, index_id: &str, content: &str) -> Chunk {
        Chunk {
            id: id.to_string(),
            doc_id: id.to_string(),
            content: content.to_string(),
            title: format!("title {id}"),
            index_id: index_id.to_string(),
            record_id: id.to_string(),
            metadata: BTreeMap::new(),
            asset: None,
        }
    }

    /// Read-modify-write a single index's chunks under the publish guard:
    /// replace the rows belonging to `index_id`, keep the rest. Mirrors what
    /// `pipeline::run` does for a scoped publish, so the concurrency test
    /// exercises the same lost-update window.
    fn republish_scope(index_dir: &Path, index_id: &str, content: &str) {
        let guard = lock_publish(index_dir).unwrap();
        let mut chunks: Vec<Chunk> = if let Some(active) = guard.active().unwrap() {
            active
                .load_chunks()
                .unwrap()
                .iter()
                .filter(|c| c.index_id != index_id)
                .map(Chunk::from)
                .collect()
        } else {
            Vec::new()
        };
        // A brief yield widens the read-modify-write window so an unserialized
        // implementation would reliably lose one side's update.
        std::thread::yield_now();
        chunks.push(chunk(index_id, index_id, content));
        let vectors = Vectors {
            rows: vec![vec![1.0_f32, 0.0]; chunks.len()],
            embedder: EmbedderManifest::new(PROV, MODEL, 2),
            kind: IndexKind::Flat,
            hnsw: HnswBuildOptions::default(),
        };
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        guard
            .write(
                &Staged::from_chunks(&chunks).unwrap(),
                &bm25,
                Some(vectors),
                None,
                RETAIN_GENERATIONS,
            )
            .unwrap();
    }

    #[test]
    fn concurrent_scoped_publishes_to_different_indexes_do_not_lost_update() {
        let dir = tempfile::tempdir().unwrap();
        republish_scope(dir.path(), "index-a", "seed-a");
        republish_scope(dir.path(), "index-b", "seed-b");

        std::thread::scope(|s| {
            let path = dir.path();
            s.spawn(move || republish_scope(path, "index-a", "updated-a"));
            s.spawn(move || republish_scope(path, "index-b", "updated-b"));
        });

        let chunks = load_chunks(dir.path()).unwrap();
        let mut by_index: BTreeMap<&str, &str> = BTreeMap::new();
        for c in chunks.iter() {
            by_index.insert(c.index_id, c.content);
        }
        assert_eq!(by_index.get("index-a"), Some(&"updated-a"));
        assert_eq!(by_index.get("index-b"), Some(&"updated-b"));
    }

    #[test]
    fn publish_guard_round_trips_read_modify_write() {
        let dir = tempfile::tempdir().unwrap();
        republish_scope(dir.path(), "index-a", "alpha");
        republish_scope(dir.path(), "index-b", "beta");
        republish_scope(dir.path(), "index-a", "alpha2");

        let runtime = load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();
        let mut by_index: BTreeMap<&str, &str> = BTreeMap::new();
        for c in runtime.chunks.iter() {
            by_index.insert(c.index_id, c.content);
        }
        assert_eq!(by_index.get("index-a"), Some(&"alpha2"));
        assert_eq!(by_index.get("index-b"), Some(&"beta"));
    }

    #[test]
    fn save_generation_publishes_complete_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));

        let manifest = save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        assert!(manifest::current_path(dir.path()).exists());
        let id = manifest::read_current(dir.path()).unwrap().unwrap();
        let gen_dir = manifest::generation_dir(dir.path(), &id);
        assert!(gen_dir.join(manifest::FILE_CHUNKS).exists());
        assert!(gen_dir.join(FILE_EMBEDDINGS).exists());
        assert!(gen_dir.join(FILE_BM25).exists());
        assert!(gen_dir.join(manifest::FILE_MANIFEST).exists());
        assert_eq!(manifest.generation_id, id);
        assert_eq!(manifest.embeddings.unwrap().bytes, 8);
        assert_eq!(manifest.chunks.count, 1);
    }

    #[test]
    fn load_runtime_succeeds_for_published_generation() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        let runtime = load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();
        assert_eq!(runtime.chunks.len(), 1);
        assert_eq!(runtime.dense.unwrap().n(), 1);
        assert_eq!(runtime.manifest.chunks.count, 1);
    }

    #[test]
    fn load_vector_export_returns_chunks_and_embeddings() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![
            chunk("c1", "help-articles", "alpha"),
            chunk("c2", "help-articles", "beta"),
        ];
        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &embeddings,
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        let export =
            load_vector_export(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();

        assert_eq!(export.chunks.len(), 2);
        assert_eq!(export.embeddings, embeddings);
        assert_eq!(export.manifest.embeddings.unwrap().rows, 2);
    }

    #[test]
    fn stream_vector_export_visits_rows_without_materializing_export() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![
            chunk("c1", "help-articles", "alpha"),
            chunk("c2", "help-articles", "beta"),
        ];
        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &embeddings,
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        let mut manifest_rows = 0;
        let mut rows = Vec::new();
        let count = stream_vector_export(
            dir.path(),
            &EmbedderManifest::new(PROV, MODEL, 2),
            |manifest| {
                manifest_rows += 1;
                assert_eq!(manifest.embeddings.as_ref().unwrap().rows, 2);
                Ok(())
            },
            |chunk, vector| {
                rows.push((chunk.id.to_string(), vector.to_vec()));
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(count, 2);
        assert_eq!(manifest_rows, 1);
        assert_eq!(
            rows,
            vec![
                ("c1".to_string(), vec![1.0, 0.0]),
                ("c2".to_string(), vec![0.0, 1.0])
            ]
        );
    }

    #[test]
    fn save_generation_failure_preserves_active_generation() {
        let dir = tempfile::tempdir().unwrap();
        let old_chunks = vec![chunk("old", "freshdesk", "old content")];
        let old_bm25 = Bm25::build(old_chunks.iter().map(|c| c.content.as_str()));
        let old_manifest = save_generation(
            dir.path(),
            &old_chunks,
            &old_bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        let new_chunks = vec![chunk("new", "freshdesk", "new content")];
        let new_bm25 = Bm25::build(new_chunks.iter().map(|c| c.content.as_str()));
        let err = save_generation(
            dir.path(),
            &new_chunks,
            &new_bm25,
            &[vec![1.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .expect_err("dim mismatch should fail before publish");
        assert!(format!("{err}").contains("embedding dim mismatch"));

        let active = manifest::read_current(dir.path()).unwrap().unwrap();
        assert_eq!(active, old_manifest.generation_id);
        let runtime = load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();
        assert_eq!(runtime.chunks.at(0).id, "old");
    }

    #[test]
    fn load_runtime_rejects_corrupted_embeddings() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        let manifest = save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        let emb_path =
            manifest::generation_dir(dir.path(), &manifest.generation_id).join(FILE_EMBEDDINGS);
        let mut bytes = std::fs::read(&emb_path).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&emb_path, &bytes).unwrap();

        let err = expect_load_err(load_runtime(
            dir.path(),
            &EmbedderManifest::new(PROV, MODEL, 2),
        ));
        assert!(err.contains("sha256 mismatch"), "actual: {err}");
    }

    #[test]
    fn load_runtime_rejects_embedder_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        let err = expect_load_err(load_runtime(
            dir.path(),
            &EmbedderManifest::new(PROV, MODEL, 4),
        ));
        assert!(
            err.contains("manifest dim 2 vs configured embedder dim 4"),
            "actual: {err}"
        );

        let err = expect_load_err(load_runtime(
            dir.path(),
            &EmbedderManifest::new("openai", "text-embedding-3-small", 2),
        ));
        assert!(
            err.contains("manifest embedder voyage/voyage-code-3"),
            "actual: {err}"
        );
    }

    fn expect_load_err(result: Result<RuntimeIndex>) -> String {
        match result {
            Ok(_) => panic!("expected load_runtime to fail"),
            Err(e) => format!("{e}"),
        }
    }

    #[test]
    fn load_runtime_after_crash_mid_publish_returns_previous_generation() {
        let dir = tempfile::tempdir().unwrap();
        let v1_chunks = vec![chunk("v1", "freshdesk", "first")];
        let v1_bm25 = Bm25::build(v1_chunks.iter().map(|c| c.content.as_str()));
        let v1 = save_generation(
            dir.path(),
            &v1_chunks,
            &v1_bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        // Simulate a crash mid-publish: write a partial new generation dir
        // (missing embeddings.bin) but do not swap CURRENT.
        let crashed_id = manifest::new_generation_id();
        let crashed_dir = manifest::generation_dir(dir.path(), &crashed_id);
        std::fs::create_dir_all(&crashed_dir).unwrap();
        std::fs::write(crashed_dir.join(manifest::FILE_CHUNKS), b"junk").unwrap();

        let runtime = load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();
        assert_eq!(runtime.chunks.at(0).id, "v1");
        assert_eq!(runtime.manifest.generation_id, v1.generation_id);
    }

    #[test]
    fn clear_index_removes_current_and_generations() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &[vec![1.0, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap();

        clear_index(dir.path()).unwrap();

        assert!(!manifest::current_path(dir.path()).exists());
        assert!(manifest::list_generation_ids(dir.path())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn save_generation_with_hnsw_kind_writes_graph_and_loads() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![
            chunk("a", "freshdesk", "alpha"),
            chunk("b", "freshdesk", "beta"),
            chunk("c", "freshdesk", "gamma"),
        ];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        let embs = vec![vec![1.0_f32, 0.0], vec![0.0_f32, 1.0], vec![0.5_f32, 0.5]];

        let manifest = save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &embs,
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Hnsw,
        )
        .unwrap();

        assert_eq!(manifest.index_kind, "hnsw");
        let hnsw_entry = manifest.hnsw.as_ref().expect("manifest.hnsw recorded");
        assert!(hnsw_entry.bytes > 0);
        let gen_dir = manifest::generation_dir(dir.path(), &manifest.generation_id);
        assert!(gen_dir.join(FILE_HNSW).exists());

        let runtime = load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();
        assert_eq!(runtime.manifest.index_kind, "hnsw");
        let dense = runtime.dense.unwrap();
        assert_eq!(dense.n(), 3);
        let hits = dense.search(&[1.0, 0.0], 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 0, "nearest to (1,0) is chunk 0");
    }

    #[test]
    fn load_runtime_rejects_corrupted_hnsw_graph() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        let manifest = save_generation(
            dir.path(),
            &chunks,
            &bm25,
            &[vec![1.0_f32, 0.0]],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Hnsw,
        )
        .unwrap();

        let graph_path =
            manifest::generation_dir(dir.path(), &manifest.generation_id).join(FILE_HNSW);
        let mut bytes = std::fs::read(&graph_path).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&graph_path, &bytes).unwrap();

        let err = expect_load_err(load_runtime(
            dir.path(),
            &EmbedderManifest::new(PROV, MODEL, 2),
        ));
        assert!(err.contains("sha256 mismatch"), "actual: {err}");
    }

    #[test]
    fn gc_keeps_active_plus_one_previous() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));

        for _ in 0..5 {
            // Tiny sleep to avoid same-ms ids on fast hardware.
            std::thread::sleep(std::time::Duration::from_millis(2));
            save_generation(
                dir.path(),
                &chunks,
                &bm25,
                &[vec![1.0, 0.0]],
                &EmbedderManifest::new(PROV, MODEL, 2),
                IndexKind::Flat,
            )
            .unwrap();
        }

        let on_disk = manifest::list_generation_ids(dir.path()).unwrap();
        assert!(
            on_disk.len() <= RETAIN_GENERATIONS.get(),
            "expected ≤ {RETAIN_GENERATIONS} retained, found {on_disk:?}"
        );
    }

    #[test]
    fn gc_with_retain_one_keeps_only_the_active_generation() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = vec![chunk("a", "freshdesk", "alpha")];
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        for _ in 0..3 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            lock_publish(dir.path())
                .unwrap()
                .write(
                    &Staged::from_chunks(&chunks).unwrap(),
                    &bm25,
                    None,
                    None,
                    NonZeroUsize::MIN,
                )
                .unwrap();
        }

        let active = manifest::read_current(dir.path()).unwrap().unwrap();
        assert_eq!(
            manifest::list_generation_ids(dir.path()).unwrap(),
            vec![active]
        );
    }

    fn mixed_corpus() -> Vec<Chunk> {
        let mut chunks = vec![
            chunk("history:a:0", "history", "café über naïve"),
            chunk("history:b:0", "history", "plain text"),
            chunk("saved:c:0", "saved", ""),
        ];
        chunks[0].metadata = BTreeMap::from([
            ("chunk_idx".into(), MetaValue::Int(0)),
            ("kind".into(), MetaValue::Str("Note".into())),
            ("score".into(), MetaValue::Float(0.25)),
        ]);
        chunks[1].metadata = BTreeMap::from([("created".into(), MetaValue::Int(-3))]);
        chunks
    }

    fn save(dir: &Path, chunks: &[Chunk]) -> Manifest {
        let bm25 = Bm25::build(chunks.iter().map(|c| c.content.as_str()));
        save_generation(
            dir,
            chunks,
            &bm25,
            &vec![vec![1.0, 0.0]; chunks.len()],
            &EmbedderManifest::new(PROV, MODEL, 2),
            IndexKind::Flat,
        )
        .unwrap()
    }

    fn owned(chunks: &Chunks) -> String {
        serde_json::to_string(&chunks.iter().map(Chunk::from).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn msgpack_generation_loads_the_same_chunks_as_its_mapped_twin() {
        let mapped = tempfile::tempdir().unwrap();
        let older = tempfile::tempdir().unwrap();
        let corpus = mixed_corpus();
        save(mapped.path(), &corpus);
        save(older.path(), &corpus);
        legacy::downgrade(older.path());

        let from_bin = load_runtime(mapped.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();
        let from_msgpack =
            load_runtime(older.path(), &EmbedderManifest::new(PROV, MODEL, 2)).unwrap();

        assert_eq!(from_msgpack.manifest.chunks.format, ChunksFormat::Msgpack);
        assert!(format!("{:?}", from_bin.chunks).contains("mapped: true"));
        assert!(format!("{:?}", from_msgpack.chunks).contains("mapped: false"));
        assert_eq!(owned(&from_msgpack.chunks), owned(&from_bin.chunks));
        assert_eq!(
            owned(&from_bin.chunks),
            serde_json::to_string(&corpus).unwrap()
        );
        assert_eq!(
            owned(&load_chunks(older.path()).unwrap()),
            owned(&from_bin.chunks)
        );
    }

    /// Rewrite the active `chunks.bin` and record the new bytes in the
    /// manifest, as a buggy writer would, so only the structure check stands
    /// between the file and the readers.
    fn rewrite_chunks(dir: &Path, edit: impl FnOnce(&mut Vec<u8>)) {
        let id = manifest::read_current(dir).unwrap().unwrap();
        let generation = manifest::generation_dir(dir, &id);
        let path = generation.join(manifest::FILE_CHUNKS);
        let mut bytes = std::fs::read(&path).unwrap();
        edit(&mut bytes);
        std::fs::write(&path, &bytes).unwrap();
        let mut current = Manifest::read(&generation).unwrap();
        current.chunks.bytes = bytes.len() as u64;
        current.chunks.sha256 = manifest::hex_encode(&Sha256::digest(&bytes));
        current.write(&generation).unwrap();
    }

    #[test]
    fn corrupt_or_truncated_chunk_file_fails_at_load() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), &mixed_corpus());
        let id = manifest::read_current(dir.path()).unwrap().unwrap();
        let path = manifest::generation_dir(dir.path(), &id).join(manifest::FILE_CHUNKS);
        let mut flipped = std::fs::read(&path).unwrap();
        let last = flipped.len() - 1;
        flipped[last] ^= 0xff;
        std::fs::write(&path, &flipped).unwrap();
        let err = expect_load_err(load_runtime(
            dir.path(),
            &EmbedderManifest::new(PROV, MODEL, 2),
        ));
        assert!(err.contains("chunks.bin sha256 mismatch"), "{err}");

        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), &mixed_corpus());
        rewrite_chunks(dir.path(), |bytes| bytes.truncate(bytes.len() - 1));
        let err = format!(
            "{:#}",
            load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2))
                .err()
                .unwrap()
        );
        assert!(
            err.contains("chunks.bin") && err.contains("but its header describes"),
            "{err}"
        );

        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), &mixed_corpus());
        let content = "café über naïve";
        rewrite_chunks(dir.path(), |bytes| {
            let at = bytes
                .windows(content.len())
                .position(|w| w == content.as_bytes())
                .unwrap();
            bytes[at + 3] = 0xff;
        });
        let err = format!(
            "{:#}",
            load_runtime(dir.path(), &EmbedderManifest::new(PROV, MODEL, 2))
                .err()
                .unwrap()
        );
        assert!(
            err.contains("chunk record 0: content is not UTF-8"),
            "{err}"
        );
    }

    #[test]
    fn index_exists_false_when_no_current() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!index_exists(dir.path()).unwrap());
    }

    #[test]
    fn index_exists_errors_on_corrupt_current() {
        // A present-but-invalid CURRENT is corruption, not a fresh index. It
        // must surface as an error so callers fail loudly instead of treating a
        // damaged volume as empty.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(manifest::current_path(dir.path()), "../escape\n").unwrap();
        let err = index_exists(dir.path()).unwrap_err();
        assert!(format!("{err:#}").contains("invalid generation id"));
    }
}
