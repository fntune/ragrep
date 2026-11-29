//! Per-(provider, model, dim) embedding cache, on-disk binary format.
//!
//! Lives at `<index_dir>/embed_cache/{provider}--{model}--{dim}.bin`, keyed
//! by [`Keys`]. A file without the dim in its name holds keys of an older
//! layout; no build reads it, and a save removes it. Compact layout
//! (~½ the size of msgpack-of-f64-lists, ~2× faster to load via mmap +
//! `bytemuck::cast_slice`):
//!
//! ```text
//! [0..4]    u32 magic   = 0x52414331  ("RAG1")
//! [4..8]    u32 version = 1
//! [8..12]   u32 dim
//! [12..20]  u64 n_entries
//! [20..]    n × (32 bytes sha256 || dim × 4 bytes f32, little-endian)
//! ```
//!
//! Multibyte ints are little-endian. The sha256 keys are raw bytes. The f32
//! vectors are written as raw bytes via `bytemuck::cast_slice`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};

use super::Embedder;
use crate::index::manifest::EmbedderManifest;

const MAGIC: u32 = 0x5241_4331;
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 4 + 4 + 4 + 8;
const HASH_BYTES: usize = 32;
/// The layout of a [`Keys`] key; a change of layout bumps it. Version 4 adds
/// the native dimension of a tiled embedder, so tiled and native vectors of
/// one model and length never share a key.
const KEY_FORMAT: u32 = 4;
/// Formats before [`KEY_FORMAT`], without the tiling field. Format 2 shared
/// keys between a tiled embedder and a native one; format 3 named the tiling
/// in the model, a name a native model can also have. A publish of a native
/// embedder reuses such an entry only when its vector is not tiled.
const PREVIOUS_KEY_FORMATS: [u32; 2] = [3, 2];
const TAG_TEXT: u8 = 0;
const TAG_IMAGE: u8 = 1;

pub type Hash = [u8; HASH_BYTES];

/// Embed cache keys of one embedder. A key is the sha256 of, each string
/// length-prefixed: the key format, provider, model, dim, the native
/// dimension of a tiled embedder (0 when native) and task format, then the
/// one part of a segment: tag 0 and the text the embedder sends, or tag 1, the
/// mime and the sha256 of the image. An image key needs no bytes, so a
/// publish reads only the images the cache misses.
pub struct Keys<'a> {
    embedder: &'a dyn Embedder,
    base: Sha256,
}

impl<'a> Keys<'a> {
    pub fn new(embedder: &'a dyn Embedder) -> Self {
        Self::with_format(embedder, KEY_FORMAT)
    }

    /// The keys the same input had in each previous key format.
    pub fn previous(embedder: &'a dyn Embedder) -> Vec<Self> {
        PREVIOUS_KEY_FORMATS
            .iter()
            .map(|&format| Self::with_format(embedder, format))
            .collect()
    }

    fn with_format(embedder: &'a dyn Embedder, format: u32) -> Self {
        let mut base = Sha256::new();
        base.update(format.to_le_bytes());
        field(&mut base, embedder.provider());
        field(&mut base, embedder.model());
        base.update((embedder.dim() as u64).to_le_bytes());
        if format >= 4 {
            base.update((embedder.tiled_from().unwrap_or(0) as u64).to_le_bytes());
        }
        field(&mut base, embedder.task_format());
        Self { embedder, base }
    }

    pub fn text(&self, title: &str, text: &str) -> Hash {
        let mut hasher = self.base.clone();
        hasher.update([TAG_TEXT]);
        field(&mut hasher, &self.embedder.document_text(title, text));
        hasher.finalize().into()
    }

    pub fn image(&self, mime: &str, hash: &str) -> Hash {
        let mut hasher = self.base.clone();
        hasher.update([TAG_IMAGE]);
        field(&mut hasher, mime);
        field(&mut hasher, hash);
        hasher.finalize().into()
    }
}

fn field(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

#[derive(Debug)]
pub struct Cache {
    provider: String,
    model: String,
    dim: usize,
    entries: HashMap<Hash, Vec<f32>>,
}

impl Cache {
    pub fn empty(provider: &str, model: &str, dim: usize) -> Self {
        Self {
            provider: provider.to_string(),
            model: model.to_string(),
            dim,
            entries: HashMap::new(),
        }
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }
    pub fn model(&self) -> &str {
        &self.model
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, key: &Hash) -> Option<&Vec<f32>> {
        self.entries.get(key)
    }

    pub fn insert(&mut self, key: Hash, vec: Vec<f32>) {
        debug_assert_eq!(vec.len(), self.dim, "vector dim mismatch");
        self.entries.insert(key, vec);
    }

    pub fn contains(&self, key: &Hash) -> bool {
        self.entries.contains_key(key)
    }

    pub fn remove(&mut self, key: &Hash) -> Option<Vec<f32>> {
        self.entries.remove(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Hash, &Vec<f32>)> {
        self.entries.iter()
    }
}

/// Sha256 of the UTF-8 bytes of `text`. Stable content hash for cache keying.
pub fn hash(text: &str) -> Hash {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hasher.finalize().into()
}

pub fn cache_dir(index_dir: &Path) -> PathBuf {
    index_dir.join("embed_cache")
}

pub fn cache_path(index_dir: &Path, provider: &str, model: &str, dim: usize) -> PathBuf {
    cache_dir(index_dir).join(format!("{provider}--{model}--{dim}.bin"))
}

/// The file of the key layout before [`Keys`].
fn legacy_path(index_dir: &Path, provider: &str, model: &str) -> PathBuf {
    cache_dir(index_dir).join(format!("{provider}--{model}.bin"))
}

/// On-disk location of the persisted *query* embedding cache — a sibling of
/// `embed_cache/` so it survives generation swaps and pod restarts (it is
/// generation-independent). Keyed by `{provider}--{model}--{dim}`, the
/// tiling and the embedder identity version so an embedder swap reads a
/// different file (free invalidation), mirroring the ingest cache.
pub fn query_cache_path(index_dir: &Path, embedder: &EmbedderManifest) -> PathBuf {
    let EmbedderManifest {
        provider,
        model,
        dim,
        ..
    } = embedder;
    let vectors = match embedder.tiled_from {
        Some(native) => format!("tile{native}"),
        None => "native".to_string(),
    };
    query_cache_dir(index_dir).join(format!(
        "{provider}--{model}--{dim}--{vectors}--i{}.bin",
        crate::index::manifest::IDENTITY
    ))
}

/// The query cache files of earlier identity rules, where an entry of a
/// tiled embedder can serve a native one.
pub fn legacy_query_cache_paths(index_dir: &Path, embedder: &EmbedderManifest) -> [PathBuf; 2] {
    let EmbedderManifest {
        provider,
        model,
        dim,
        ..
    } = embedder;
    legacy_query_paths(&query_cache_dir(index_dir), provider, model, *dim)
}

fn legacy_query_paths(dir: &Path, provider: &str, model: &str, dim: u32) -> [PathBuf; 2] {
    [
        dir.join(format!("{provider}--{model}.bin")),
        dir.join(format!("{provider}--{model}--{dim}--i1.bin")),
    ]
}

pub(crate) fn remove_legacy_query_caches(
    index_dir: &Path,
    embedder: &EmbedderManifest,
) -> Result<()> {
    let tiled = embedder.legacy_tiled_model().map(|model| {
        legacy_query_paths(
            &query_cache_dir(index_dir),
            &embedder.provider,
            &model,
            embedder.dim,
        )
    });
    legacy_query_cache_paths(index_dir, embedder)
        .into_iter()
        .chain(tiled.into_iter().flatten())
        .try_for_each(|path| remove_if_present(&path))
}

pub(crate) fn remove_legacy_tiled_document_caches(
    index_dir: &Path,
    embedder: &EmbedderManifest,
) -> Result<()> {
    let alias = embedder.legacy_tiled_model();
    let legacy = alias.as_deref().or_else(|| {
        embedder
            .legacy_tiled_from()
            .map(|_| embedder.model.as_str())
    });
    if let Some(model) = legacy {
        remove_if_present(&cache_path(
            index_dir,
            &embedder.provider,
            model,
            embedder.dim as usize,
        ))?;
        remove_if_present(&legacy_path(index_dir, &embedder.provider, model))?;
    }
    Ok(())
}

fn query_cache_dir(index_dir: &Path) -> PathBuf {
    index_dir.join("query_cache")
}

/// Load a cache from disk. Returns an empty cache if the file doesn't exist.
pub fn load(index_dir: &Path, provider: &str, model: &str, expected_dim: usize) -> Result<Cache> {
    let entries = read_entries(
        &cache_path(index_dir, provider, model, expected_dim),
        expected_dim,
    )?;
    Ok(Cache {
        provider: provider.to_string(),
        model: model.to_string(),
        dim: expected_dim,
        entries,
    })
}

/// Save the cache atomically (tempfile + rename).
pub fn save(cache: &Cache, index_dir: &Path) -> Result<()> {
    write_entries(
        &cache_path(index_dir, &cache.provider, &cache.model, cache.dim),
        cache.dim,
        &cache.entries,
    )
}

/// Replace the cache file with exactly `rows`, so content no generation uses
/// any more leaves the disk, and remove the file of the older key layout.
/// Keys must be unique.
pub fn save_rows<'a>(
    index_dir: &Path,
    provider: &str,
    model: &str,
    dim: usize,
    rows: impl ExactSizeIterator<Item = (&'a Hash, &'a [f32])>,
) -> Result<()> {
    write_rows(&cache_path(index_dir, provider, model, dim), dim, rows)?;
    remove_if_present(&legacy_path(index_dir, provider, model))
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("removing {}", path.display())),
    }
}

/// Read `hash → vector` entries from a cache file at `path` in the binary
/// format above. Empty map when the file is missing. Errors on a corrupt
/// header, an unsupported version, or a dim that does not match the caller's
/// embedder. Shared by the ingest cache and the persisted query cache.
pub fn read_entries(path: &Path, expected_dim: usize) -> Result<HashMap<Hash, Vec<f32>>> {
    if !path.exists() {
        return Ok(HashMap::new());
    }
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("statting {}", path.display()))?
        .len() as usize;
    let mut r = BufReader::new(file);

    let mut header = [0u8; HEADER_BYTES];
    r.read_exact(&mut header)
        .with_context(|| format!("reading header of {}", path.display()))?;
    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    let dim = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    let n = u64::from_le_bytes(header[12..20].try_into().unwrap()) as usize;

    if magic != MAGIC {
        bail!(
            "{}: bad magic 0x{:08x} (expected 0x{:08x})",
            path.display(),
            magic,
            MAGIC
        );
    }
    if version != VERSION {
        bail!(
            "{}: unsupported cache version {} (this binary supports {})",
            path.display(),
            version,
            VERSION
        );
    }
    if dim != expected_dim {
        bail!(
            "{}: dim mismatch — file has {}, embedder expects {}",
            path.display(),
            dim,
            expected_dim
        );
    }

    let row_bytes = HASH_BYTES + dim * 4;
    // Clamp n against the actual file contents so a corrupt header with a large
    // entry count cannot trigger a multi-GB with_capacity before any row is read
    // (mirroring the checkpoint reader's clamp at embed/checkpoint.rs:294).
    let max_rows = file_len.saturating_sub(HEADER_BYTES) / row_bytes.max(1);
    if n > max_rows {
        bail!(
            "{}: entry count {} exceeds what fits in the file ({} bytes, {} entries max)",
            path.display(),
            n,
            file_len,
            max_rows
        );
    }
    let mut entries = HashMap::with_capacity(n);
    let mut row = vec![0u8; row_bytes];
    for i in 0..n {
        r.read_exact(&mut row)
            .with_context(|| format!("reading entry {i} from {}", path.display()))?;
        let mut key = [0u8; HASH_BYTES];
        key.copy_from_slice(&row[..HASH_BYTES]);
        let vec_bytes = &row[HASH_BYTES..];
        let vec: Vec<f32> = bytemuck::cast_slice(vec_bytes).to_vec();
        entries.insert(key, vec);
    }
    Ok(entries)
}

/// Write `hash → vector` entries to `path` atomically (tempfile + rename),
/// creating the parent directory. Shared by the ingest cache and the
/// persisted query cache.
pub fn write_entries(path: &Path, dim: usize, entries: &HashMap<Hash, Vec<f32>>) -> Result<()> {
    write_rows(
        path,
        dim,
        entries.iter().map(|(key, vec)| (key, vec.as_slice())),
    )
}

fn write_rows<'a>(
    path: &Path,
    dim: usize,
    rows: impl ExactSizeIterator<Item = (&'a Hash, &'a [f32])>,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    // Unique temp path per call: a fixed `.bin.tmp` is corrupted when two
    // flushes race (the periodic flush task and the graceful-shutdown flush both
    // call this). With distinct temp files each writer's bytes stay intact and
    // the atomic rename just lets the last writer win — no torn file.
    let tmp_path = unique_tmp_path(path);

    let result = (|| -> Result<()> {
        let file =
            File::create(&tmp_path).with_context(|| format!("creating {}", tmp_path.display()))?;
        let mut w = BufWriter::new(file);

        w.write_all(&MAGIC.to_le_bytes())?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(dim as u32).to_le_bytes())?;
        w.write_all(&(rows.len() as u64).to_le_bytes())?;

        for (key, vec) in rows {
            if vec.len() != dim {
                return Err(anyhow!(
                    "vec dim mismatch for key {:?}: expected {}, got {}",
                    &key[..8],
                    dim,
                    vec.len()
                ));
            }
            w.write_all(key)?;
            w.write_all(bytemuck::cast_slice(vec))?;
        }
        w.flush()?;
        drop(w);

        fs::rename(&tmp_path, path)
            .with_context(|| format!("renaming {} → {}", tmp_path.display(), path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

/// A per-call temp path so concurrent writers never share one file. The PID
/// guards against other processes; the atomic counter guards against threads in
/// this process (the periodic and graceful-shutdown query-cache flushes).
fn unique_tmp_path(path: &Path) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    path.with_extension(format!("bin.tmp-{}-{}", std::process::id(), seq))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn roundtrip_empty() {
        let dir = tempdir().unwrap();
        let c = Cache::empty("voyage", "voyage-code-3", 4);
        save(&c, dir.path()).unwrap();
        let loaded = load(dir.path(), "voyage", "voyage-code-3", 4).unwrap();
        assert_eq!(loaded.len(), 0);
        assert_eq!(loaded.dim(), 4);
    }

    #[test]
    fn roundtrip_with_entries() {
        let dir = tempdir().unwrap();
        let mut c = Cache::empty("voyage", "voyage-code-3", 4);
        let h1 = hash("hello");
        let h2 = hash("world");
        c.insert(h1, vec![1.0, 2.0, 3.0, 4.0]);
        c.insert(h2, vec![5.0, 6.0, 7.0, 8.0]);
        save(&c, dir.path()).unwrap();

        let loaded = load(dir.path(), "voyage", "voyage-code-3", 4).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.get(&h1), Some(&vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(loaded.get(&h2), Some(&vec![5.0, 6.0, 7.0, 8.0]));
    }

    #[test]
    fn missing_file_yields_empty() {
        let dir = tempdir().unwrap();
        let loaded = load(dir.path(), "voyage", "voyage-code-3", 1024).unwrap();
        assert!(loaded.is_empty());
        assert_eq!(loaded.dim(), 1024);
    }

    #[test]
    fn dim_mismatch_errors() {
        let dir = tempdir().unwrap();
        let c = Cache::empty("voyage", "v", 4);
        save(&c, dir.path()).unwrap();
        let err = read_entries(&cache_path(dir.path(), "voyage", "v", 4), 8).unwrap_err();
        assert!(format!("{err}").contains("dim mismatch"));
    }

    #[test]
    fn keys_differ_by_identity_and_part() {
        let embedder = crate::embed::hash::Embedder::new("m");
        let other = crate::embed::hash::Embedder::new("n");
        let keys = Keys::new(&embedder);
        let png = "ab".repeat(32);

        assert_eq!(keys.text("", "a"), Keys::new(&embedder).text("", "a"));
        assert_eq!(keys.text("a title", "a"), keys.text("", "a"), "raw text");
        assert_ne!(keys.text("", "a"), Keys::new(&other).text("", "a"));
        assert_ne!(keys.text("", "a"), keys.text("", "b"));
        assert_ne!(
            keys.image("image/png", &png),
            keys.image("image/png", &"cd".repeat(32))
        );
        assert_ne!(
            keys.image("image/png", &png),
            keys.image("image/jpeg", &png)
        );
        assert_ne!(keys.text("", ""), keys.image("image/png", &png));
        assert_ne!(keys.text("", "a"), hash("a"), "no key of the old layout");
    }

    #[test]
    fn save_names_the_dim_and_removes_the_old_layout() {
        let dir = tempdir().unwrap();
        let legacy = legacy_path(dir.path(), "voyage", "v");
        let mut old = Cache::empty("voyage", "v", 4);
        old.insert(hash("hello"), vec![1.0; 4]);
        write_entries(&legacy, 4, &old.entries).unwrap();
        assert!(load(dir.path(), "voyage", "v", 4).unwrap().is_empty());

        let key = [7u8; 32];
        let row = [0.5f32; 4];
        save_rows(dir.path(), "voyage", "v", 4, [(&key, &row[..])].into_iter()).unwrap();

        assert!(!legacy.exists());
        assert!(cache_path(dir.path(), "voyage", "v", 4).ends_with("voyage--v--4.bin"));
        assert_eq!(
            load(dir.path(), "voyage", "v", 4).unwrap().get(&key),
            Some(&row.to_vec())
        );
        assert!(load(dir.path(), "voyage", "v", 8).unwrap().is_empty());
    }

    #[test]
    fn hash_is_stable() {
        let h1 = hash("hello");
        let h2 = hash("hello");
        assert_eq!(h1, h2);
        let h3 = hash("hello!");
        assert_ne!(h1, h3);
    }
}
