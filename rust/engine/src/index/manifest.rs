//! Index generation manifest.
//!
//! Each generation lives in its own directory under `data/index/g/<id>/`.
//! The manifest records the embedder identity, file byte counts + sha256s,
//! and the dense-index kind, so `load_runtime` can verify the generation is
//! intact and compatible with the configured embedder before serving it.
//!
//! `CURRENT` (a one-line file under `data/index/`) is the atomic commit
//! point. Publishing a new generation = create `g/<new_id>/`, then rename
//! `CURRENT.tmp` to `CURRENT`. A crash between any of the per-generation
//! file writes leaves the active `CURRENT` pointing at the previous
//! generation.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::embed::Embedder;

pub const FILE_MANIFEST: &str = "manifest.json";
pub const FILE_CHUNKS: &str = "chunks.bin";
/// The chunk file of generations written before `chunks.bin`.
pub const FILE_CHUNKS_MSGPACK: &str = "chunks.msgpack";
pub const FILE_EMBEDDINGS: &str = "embeddings.bin";
pub const FILE_BM25: &str = "bm25.msgpack";
pub const FILE_HNSW: &str = "hnsw.bin";
pub const FILE_SQ8: &str = "embeddings_sq8.bin";

pub const FILE_CURRENT: &str = "CURRENT";
pub const DIR_GENERATIONS: &str = "g";

pub const INDEX_KIND_FLAT: &str = "flat";
pub const INDEX_KIND_HNSW: &str = "hnsw";
/// A generation built without an embedder: chunks and BM25 only.
pub const INDEX_KIND_NONE: &str = "none";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Manifest {
    pub generation_id: String,
    pub created_ms: u64,
    /// Absent iff `index_kind == "none"`, together with `embeddings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedder: Option<EmbedderManifest>,
    pub chunks: ChunksEntry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<EmbeddingsEntry>,
    pub bm25: Bm25Entry,
    pub index_kind: String,
    /// Present iff `index_kind == "hnsw"`. Records the persisted graph file's
    /// byte length + sha256 so corruption is caught at load alongside the
    /// other data files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hnsw: Option<FileEntry>,
    /// Optional int8 mirror of the embeddings for bandwidth-bound flat scans
    /// (see `index::sq8`). Generations without it scan f32 rows directly, so
    /// older manifests and older binaries both keep working.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sq8: Option<FileEntry>,
    /// The publisher's opaque change cursor, committed atomically with this
    /// generation through `CURRENT`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mark: Option<String>,
}

/// The identity rules that [`EmbedderManifest`] follows. Version 2 records
/// tiling in `tiled_from`. Version 1 named it in `model` as
/// `{model}+tile{d}`, a name a native model can also have, and version 0
/// (absent) did not record it.
pub const IDENTITY: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbedderManifest {
    pub provider: String,
    pub model: String,
    pub dim: u32,
    /// The native dimension of vectors repeated to fill `dim`, `None` for
    /// native vectors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiled_from: Option<u32>,
    /// [`IDENTITY`] when written. A generation of an earlier version cannot
    /// tell vectors tiled to `dim` from native vectors of `dim`.
    #[serde(default)]
    pub identity: u32,
}

impl EmbedderManifest {
    /// The identity of a native embedder.
    pub fn new(provider: &str, model: &str, dim: usize) -> Self {
        Self {
            provider: provider.to_string(),
            model: model.to_string(),
            dim: dim as u32,
            tiled_from: None,
            identity: IDENTITY,
        }
    }

    pub(crate) fn legacy_tiled_from(&self) -> Option<u32> {
        if self.identity != 1 {
            return None;
        }
        let (_, suffix) = self.model.rsplit_once("+tile")?;
        let native: u32 = suffix.parse().ok()?;
        (native > 0 && native < self.dim && self.dim.is_multiple_of(native)).then_some(native)
    }

    pub(crate) fn legacy_tiled_model(&self) -> Option<String> {
        self.tiled_from
            .map(|native| format!("{}+tile{native}", self.model))
    }
}

impl From<&dyn Embedder> for EmbedderManifest {
    fn from(embedder: &dyn Embedder) -> Self {
        Self {
            tiled_from: embedder.tiled_from().map(|dim| dim as u32),
            ..Self::new(embedder.provider(), embedder.model(), embedder.dim())
        }
    }
}

/// A generation with vectors written before [`IDENTITY`] that this engine
/// cannot serve: one of its stored rows repeats as tiling writes it, or the
/// engine tiles, so the vectors can be tiled ones of an unknown native
/// dimension.
#[derive(Debug, thiserror::Error)]
#[error(
    "generation {generation} holds {provider}/{model} vectors of {dim} dimensions written before \
     embedder identity version {IDENTITY}, and they can be tiled vectors of a smaller native \
     dimension; rebuild the index: run `ragrep ingest --force`, or in the engine library call \
     `index::store::clear_index` on the index directory and publish every index again"
)]
pub struct Rebuild {
    pub generation: String,
    pub provider: String,
    pub model: String,
    pub dim: u32,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(super) struct EmbedderMismatch(String);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileEntry {
    pub bytes: u64,
    pub sha256: String,
    pub count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChunksEntry {
    pub bytes: u64,
    pub sha256: String,
    pub count: u32,
    /// Absent in manifests written before `chunks.bin`, which read as msgpack.
    #[serde(default)]
    pub format: ChunksFormat,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChunksFormat {
    #[default]
    Msgpack,
    /// `chunks.bin`, versioned in its own header (see `index::chunks`).
    Bin,
    /// The same chunk layout, with a marker that older readers cannot ignore.
    BinTiled,
}

impl ChunksFormat {
    pub fn file(self) -> &'static str {
        match self {
            Self::Msgpack => FILE_CHUNKS_MSGPACK,
            Self::Bin | Self::BinTiled => FILE_CHUNKS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingsEntry {
    pub bytes: u64,
    pub sha256: String,
    pub rows: u32,
    pub dim: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Bm25Entry {
    pub bytes: u64,
    pub sha256: String,
    pub n_docs: u32,
}

impl Manifest {
    /// Read manifest from `<generation_dir>/manifest.json`.
    pub fn read(generation_dir: &Path) -> Result<Self> {
        let path = generation_dir.join(FILE_MANIFEST);
        let file =
            File::open(&path).with_context(|| format!("opening manifest {}", path.display()))?;
        let manifest: Self = serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("parsing manifest {}", path.display()))?;
        if manifest.chunks.format == ChunksFormat::BinTiled
            && !manifest.embedder.as_ref().is_some_and(|embedder| {
                embedder.identity >= IDENTITY && embedder.tiled_from.is_some()
            })
        {
            bail!(
                "manifest {} marks tiled vectors but lacks their identity",
                path.display()
            );
        }
        Ok(manifest)
    }

    /// Write manifest atomically to `<generation_dir>/manifest.json`.
    pub fn write(&self, generation_dir: &Path) -> Result<()> {
        let path = generation_dir.join(FILE_MANIFEST);
        let tmp = path.with_extension("json.tmp");
        let file =
            File::create(&tmp).with_context(|| format!("creating manifest {}", tmp.display()))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, self)
            .with_context(|| format!("writing manifest {}", tmp.display()))?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&tmp, &path)
            .with_context(|| format!("renaming manifest {} → {}", tmp.display(), path.display()))?;
        Ok(())
    }

    /// Files that make up this generation. The manifest itself is always
    /// first so remote pulls can discover the dense-index shape before
    /// downloading data files.
    pub fn artifact_files(&self) -> Result<Vec<&'static str>> {
        let mut files = vec![FILE_MANIFEST];
        files.extend(
            self.data_file_entries()?
                .into_iter()
                .map(|(name, _, _)| name),
        );
        Ok(files)
    }

    /// Data files protected by this manifest, excluding `manifest.json`.
    pub fn data_file_entries(&self) -> Result<Vec<(&'static str, u64, &str)>> {
        let id = &self.generation_id;
        let mut entries: Vec<(&'static str, u64, &str)> = vec![(
            self.chunks.format.file(),
            self.chunks.bytes,
            self.chunks.sha256.as_str(),
        )];
        match self.index_kind.as_str() {
            INDEX_KIND_NONE => {
                if self.embedder.is_some()
                    || self.embeddings.is_some()
                    || self.hnsw.is_some()
                    || self.sq8.is_some()
                {
                    bail!("manifest index_kind=none but vector entries are present in generation {id}");
                }
            }
            kind @ (INDEX_KIND_FLAT | INDEX_KIND_HNSW) => {
                let (Some(embeddings), Some(_)) = (&self.embeddings, &self.embedder) else {
                    bail!("manifest index_kind={kind} but no embedder or embeddings entry in generation {id}");
                };
                entries.push((
                    FILE_EMBEDDINGS,
                    embeddings.bytes,
                    embeddings.sha256.as_str(),
                ));
            }
            other => bail!("unsupported index_kind {other:?} in generation {id}"),
        }
        entries.push((FILE_BM25, self.bm25.bytes, self.bm25.sha256.as_str()));
        match (self.index_kind.as_str(), &self.hnsw) {
            (INDEX_KIND_HNSW, Some(hnsw)) => {
                entries.push((FILE_HNSW, hnsw.bytes, hnsw.sha256.as_str()));
            }
            (INDEX_KIND_HNSW, None) => {
                bail!("manifest index_kind=hnsw but no hnsw entry in generation {id}")
            }
            (INDEX_KIND_FLAT, Some(_)) => {
                bail!("manifest index_kind=flat but hnsw entry is present in generation {id}")
            }
            _ => {}
        }
        if let Some(sq8) = &self.sq8 {
            entries.push((FILE_SQ8, sq8.bytes, sq8.sha256.as_str()));
        }
        Ok(entries)
    }

    /// Verify the manifest's data files in `generation_dir`. Checks file
    /// existence, byte count, and sha256 for every artifact named by the
    /// manifest.
    pub fn verify_data(&self, generation_dir: &Path) -> Result<()> {
        for (name, expected_bytes, expected_sha) in self.data_file_entries()? {
            self.verify_file(generation_dir, name, expected_bytes, expected_sha)?;
        }
        Ok(())
    }

    /// Verify the chunk file against its byte count and sha256.
    pub fn verify_chunks(&self, generation_dir: &Path) -> Result<()> {
        self.verify_file(
            generation_dir,
            self.chunks.format.file(),
            self.chunks.bytes,
            &self.chunks.sha256,
        )
    }

    /// Verify the embeddings file of a generation with vectors against its
    /// byte count and sha256.
    pub fn verify_embeddings(&self, generation_dir: &Path) -> Result<()> {
        let entry = self
            .embeddings
            .as_ref()
            .with_context(|| format!("generation {} has no embeddings", self.generation_id))?;
        self.verify_file(generation_dir, FILE_EMBEDDINGS, entry.bytes, &entry.sha256)
    }

    fn verify_file(
        &self,
        generation_dir: &Path,
        name: &str,
        expected_bytes: u64,
        expected_sha: &str,
    ) -> Result<()> {
        let path = generation_dir.join(name);
        let metadata = std::fs::metadata(&path)
            .with_context(|| format!("stat {} in generation {}", name, self.generation_id))?;
        if metadata.len() != expected_bytes {
            bail!(
                "{name} byte mismatch in generation {}: expected {expected_bytes}, found {}",
                self.generation_id,
                metadata.len()
            );
        }
        let actual_sha = sha256_file(&path)?;
        if actual_sha != expected_sha {
            bail!(
                "{name} sha256 mismatch in generation {}: manifest {expected_sha}, file {actual_sha}",
                self.generation_id
            );
        }
        Ok(())
    }

    /// Verify the embedder identity matches the runtime-configured embedder,
    /// `None` meaning the engine has no embedder.
    pub fn verify_embedder(&self, expected: Option<&EmbedderManifest>) -> Result<()> {
        let id = &self.generation_id;
        let mismatch = match (&self.embedder, expected) {
            (None, None) => return Ok(()),
            (Some(found), Some(expected)) => {
                if found.dim != expected.dim {
                    bail!(EmbedderMismatch(format!(
                        "manifest dim {} vs configured embedder dim {} (generation {id})",
                        found.dim, expected.dim
                    )));
                }
                let model = found.model == expected.model
                    || (found.identity == 1
                        && expected.legacy_tiled_model().as_deref() == Some(found.model.as_str()));
                if found.provider != expected.provider || !model {
                    bail!(EmbedderMismatch(format!(
                        "manifest embedder {}/{} vs configured {}/{} (generation {id})",
                        found.provider, found.model, expected.provider, expected.model
                    )));
                }
                // `index::store` can still prove such a generation native from
                // its rows, which this manifest cannot see.
                if found.identity < IDENTITY {
                    return Err(Rebuild {
                        generation: id.clone(),
                        provider: found.provider.clone(),
                        model: found.model.clone(),
                        dim: found.dim,
                    }
                    .into());
                }
                if found.tiled_from == expected.tiled_from {
                    return Ok(());
                }
                format!(
                    "manifest vectors tiled from {:?} vs configured {:?} (generation {id})",
                    found.tiled_from, expected.tiled_from
                )
            }
            (Some(found), None) => format!(
                "manifest embedder {}/{} vs no configured embedder (generation {id})",
                found.provider, found.model
            ),
            (None, Some(expected)) => format!(
                "manifest has no embedder vs configured {}/{} (generation {id})",
                expected.provider, expected.model
            ),
        };
        Err(EmbedderMismatch(mismatch).into())
    }
}

/// Mint a new generation id: 13-digit unix-ms (lexicographically sortable for
/// the next ~300 years) plus an 8-hex-char tail to avoid same-ms collisions.
pub fn new_generation_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(ms.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    let suffix = hex_encode(&hasher.finalize()[..4]);
    format!("{ms:013}-{suffix}")
}

pub fn current_path(index_dir: &Path) -> PathBuf {
    index_dir.join(FILE_CURRENT)
}

pub fn generations_dir(index_dir: &Path) -> PathBuf {
    index_dir.join(DIR_GENERATIONS)
}

pub fn generation_dir(index_dir: &Path, id: &str) -> PathBuf {
    generations_dir(index_dir).join(id)
}

/// Read the `CURRENT` pointer; returns `None` when no generation is published.
pub fn read_current(index_dir: &Path) -> Result<Option<String>> {
    let path = current_path(index_dir);
    if !path.exists() {
        return Ok(None);
    }
    let raw =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let id = raw.trim();
    if id.is_empty() {
        return Ok(None);
    }
    if !is_valid_generation_id(id) {
        bail!("invalid generation id in {}: {id}", path.display());
    }
    Ok(Some(id.to_string()))
}

/// Atomically point `CURRENT` at `new_id`. Caller must have already written
/// the generation directory.
pub fn write_current(index_dir: &Path, new_id: &str) -> Result<()> {
    let path = current_path(index_dir);
    let tmp = path.with_extension("tmp");
    {
        let mut file = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        writeln!(file, "{new_id}").with_context(|| format!("writing {}", tmp.display()))?;
        file.flush()?;
    }
    std::fs::rename(&tmp, &path)
        .with_context(|| format!("renaming {} → {}", tmp.display(), path.display()))?;
    Ok(())
}

/// List all generation directory ids on disk under `g/`, sorted lexicographically
/// (which equals chronological order since ids start with millis).
pub fn list_generation_ids(index_dir: &Path) -> Result<Vec<String>> {
    let dir = generations_dir(index_dir);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry.with_context(|| format!("reading entry in {}", dir.display()))?;
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("invalid generation name in {}", dir.display()))?;
        if is_valid_generation_id(&name) {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

/// Generation ids must be path-safe (alnum + `-`) and bounded so a corrupted
/// `CURRENT` cannot point at `..` or another directory.
pub fn is_valid_generation_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn sha256_file(path: &Path) -> Result<String> {
    let file =
        File::open(path).with_context(|| format!("opening {} for sha256", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let read = reader
            .read(&mut buf)
            .with_context(|| format!("reading {} for sha256", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

/// Hex-encode a byte slice (lowercase). Avoids a dep on `hex`.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest_with_kind(index_kind: &str, hnsw: Option<FileEntry>) -> Manifest {
        Manifest {
            generation_id: "test-id".into(),
            created_ms: 12345,
            embedder: Some(EmbedderManifest::new("voyage", "voyage-code-3", 1024)),
            chunks: ChunksEntry {
                bytes: 100,
                sha256: "a".repeat(64),
                count: 5,
                format: ChunksFormat::Bin,
            },
            embeddings: Some(EmbeddingsEntry {
                bytes: 200,
                sha256: "b".repeat(64),
                rows: 5,
                dim: 1024,
            }),
            bm25: Bm25Entry {
                bytes: 50,
                sha256: "c".repeat(64),
                n_docs: 5,
            },
            index_kind: index_kind.into(),
            hnsw,
            sq8: None,
            mark: None,
        }
    }

    #[test]
    fn generation_ids_are_unique() {
        let a = new_generation_id();
        let b = new_generation_id();
        assert_ne!(a, b);
        assert!(is_valid_generation_id(&a));
        assert!(is_valid_generation_id(&b));
    }

    #[test]
    fn generation_ids_are_chronologically_ordered_when_minted_in_distinct_ms() {
        let a = new_generation_id();
        // Force a distinct millisecond stamp.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = new_generation_id();
        assert!(a < b, "expected {a} < {b}");
    }

    #[test]
    fn rejects_invalid_generation_ids() {
        assert!(!is_valid_generation_id(""));
        assert!(!is_valid_generation_id("../escape"));
        assert!(!is_valid_generation_id("with spaces"));
        assert!(!is_valid_generation_id("a/b"));
        assert!(is_valid_generation_id("0001234567890-deadbeef"));
        assert!(is_valid_generation_id("safe_id-01"));
    }

    #[test]
    fn manifest_roundtrip_preserves_fields() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = manifest_with_kind(INDEX_KIND_FLAT, None);
        manifest.write(dir.path()).unwrap();
        let read_back = Manifest::read(dir.path()).unwrap();
        assert_eq!(manifest, read_back);
    }

    #[test]
    fn flat_artifact_list_excludes_hnsw() {
        let manifest = manifest_with_kind(INDEX_KIND_FLAT, None);

        assert_eq!(
            manifest.artifact_files().unwrap(),
            vec![FILE_MANIFEST, FILE_CHUNKS, FILE_EMBEDDINGS, FILE_BM25]
        );
        assert_eq!(
            manifest
                .data_file_entries()
                .unwrap()
                .into_iter()
                .map(|(name, _, _)| name)
                .collect::<Vec<_>>(),
            vec![FILE_CHUNKS, FILE_EMBEDDINGS, FILE_BM25]
        );
    }

    #[test]
    fn hnsw_artifact_list_includes_graph() {
        let manifest = manifest_with_kind(
            INDEX_KIND_HNSW,
            Some(FileEntry {
                bytes: 80,
                sha256: "d".repeat(64),
                count: 5,
            }),
        );

        assert_eq!(
            manifest.artifact_files().unwrap(),
            vec![
                FILE_MANIFEST,
                FILE_CHUNKS,
                FILE_EMBEDDINGS,
                FILE_BM25,
                FILE_HNSW
            ]
        );
        assert_eq!(
            manifest
                .data_file_entries()
                .unwrap()
                .into_iter()
                .map(|(name, _, _)| name)
                .collect::<Vec<_>>(),
            vec![FILE_CHUNKS, FILE_EMBEDDINGS, FILE_BM25, FILE_HNSW]
        );
    }

    #[test]
    fn hnsw_artifact_list_requires_graph_entry() {
        let manifest = manifest_with_kind(INDEX_KIND_HNSW, None);
        let err = manifest.artifact_files().unwrap_err();
        assert!(format!("{err}").contains("index_kind=hnsw but no hnsw entry"));
    }

    #[test]
    fn vectorless_manifest_lists_chunks_and_bm25_and_needs_no_embedder() {
        let mut manifest = manifest_with_kind(INDEX_KIND_NONE, None);
        manifest.embedder = None;
        manifest.embeddings = None;

        assert_eq!(
            manifest.artifact_files().unwrap(),
            vec![FILE_MANIFEST, FILE_CHUNKS, FILE_BM25]
        );
        manifest.verify_embedder(None).unwrap();
        let err = manifest
            .verify_embedder(manifest_with_kind(INDEX_KIND_FLAT, None).embedder.as_ref())
            .unwrap_err();
        assert!(format!("{err}").contains("manifest has no embedder"));
        let err = manifest_with_kind(INDEX_KIND_FLAT, None)
            .verify_embedder(None)
            .unwrap_err();
        assert!(format!("{err}").contains("no configured embedder"));
    }

    #[test]
    fn vectorless_kind_rejects_vector_entries() {
        let manifest = manifest_with_kind(INDEX_KIND_NONE, None);
        let err = manifest.data_file_entries().unwrap_err();
        assert!(format!("{err}").contains("index_kind=none but vector entries"));
    }

    #[test]
    fn manifest_without_chunk_format_reads_as_msgpack() {
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = manifest_with_kind(INDEX_KIND_FLAT, None);
        manifest.write(dir.path()).unwrap();
        let path = dir.path().join(FILE_MANIFEST);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains(r#""format": "bin""#), "{raw}");
        std::fs::write(&path, raw.replace(r#""format": "bin""#, r#""unused": 0"#)).unwrap();

        let older = Manifest::read(dir.path()).unwrap();

        manifest.chunks.format = ChunksFormat::Msgpack;
        assert_eq!(older, manifest);
        assert_eq!(
            older.artifact_files().unwrap(),
            vec![
                FILE_MANIFEST,
                FILE_CHUNKS_MSGPACK,
                FILE_EMBEDDINGS,
                FILE_BM25
            ]
        );
    }

    #[test]
    fn manifest_without_mark_or_vectors_reads_older_shape() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = manifest_with_kind(INDEX_KIND_FLAT, None);
        manifest.write(dir.path()).unwrap();
        let raw = std::fs::read_to_string(dir.path().join(FILE_MANIFEST)).unwrap();
        assert!(!raw.contains("mark"), "unset mark stays off disk: {raw}");
        assert_eq!(Manifest::read(dir.path()).unwrap(), manifest);
    }

    #[test]
    fn current_roundtrip_writes_and_reads_pointer() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_current(dir.path()).unwrap().is_none());

        write_current(dir.path(), "01234567890-abc").unwrap();
        assert_eq!(
            read_current(dir.path()).unwrap().unwrap(),
            "01234567890-abc"
        );
    }

    #[test]
    fn read_current_rejects_invalid_pointer() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(current_path(dir.path()), "../escape\n").unwrap();
        let err = read_current(dir.path()).unwrap_err();
        assert!(format!("{err:#}").contains("invalid generation id"));
    }

    #[test]
    fn verify_embedder_catches_dim_drift() {
        let manifest = Manifest {
            generation_id: "g".into(),
            created_ms: 0,
            embedder: Some(EmbedderManifest::new("voyage", "voyage-code-3", 1024)),
            chunks: ChunksEntry {
                bytes: 0,
                sha256: String::new(),
                count: 0,
                format: ChunksFormat::Bin,
            },
            embeddings: Some(EmbeddingsEntry {
                bytes: 0,
                sha256: String::new(),
                rows: 0,
                dim: 1024,
            }),
            bm25: Bm25Entry {
                bytes: 0,
                sha256: String::new(),
                n_docs: 0,
            },
            index_kind: "flat".into(),
            hnsw: None,
            sq8: None,
            mark: None,
        };
        let err = manifest
            .verify_embedder(Some(&EmbedderManifest::new(
                "voyage",
                "voyage-code-3",
                1536,
            )))
            .unwrap_err();
        assert!(format!("{err}").contains("manifest dim 1024 vs configured embedder dim 1536"));
    }

    #[test]
    fn verify_embedder_catches_model_drift() {
        let manifest = Manifest {
            generation_id: "g".into(),
            created_ms: 0,
            embedder: Some(EmbedderManifest::new("voyage", "voyage-code-3", 1024)),
            chunks: ChunksEntry {
                bytes: 0,
                sha256: String::new(),
                count: 0,
                format: ChunksFormat::Bin,
            },
            embeddings: Some(EmbeddingsEntry {
                bytes: 0,
                sha256: String::new(),
                rows: 0,
                dim: 1024,
            }),
            bm25: Bm25Entry {
                bytes: 0,
                sha256: String::new(),
                n_docs: 0,
            },
            index_kind: "flat".into(),
            hnsw: None,
            sq8: None,
            mark: None,
        };
        let err = manifest
            .verify_embedder(Some(&EmbedderManifest::new(
                "openai",
                "text-embedding-3-small",
                1024,
            )))
            .unwrap_err();
        assert!(format!("{err}").contains("manifest embedder voyage/voyage-code-3"));
    }
}
