use std::collections::{BTreeMap, HashSet};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub index_id: String,
    pub record_id: String,
    pub content: String,
    pub title: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, MetaValue>,
    /// Images of the document; each becomes one image segment. The caller
    /// serves their bytes through [`crate::ingest::Source::asset`].
    #[serde(default)]
    pub assets: Vec<Asset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: String,
    pub doc_id: String,
    pub content: String,
    pub title: String,
    pub index_id: String,
    pub record_id: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, MetaValue>,
    /// The image of an image segment, whose content is empty.
    #[serde(default)]
    pub asset: Option<Asset>,
}

impl Chunk {
    pub fn modality(&self) -> Modality {
        Modality::of(self.asset.is_some())
    }
}

/// An image a document refers to. The engine stores this description, not
/// the bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    /// The caller's id for the image, unique within its document.
    pub id: String,
    /// An `image/*` media type.
    pub mime: String,
    /// Lowercase hex sha256 of the bytes.
    pub hash: String,
}

impl Asset {
    pub fn validate(&self) -> Result<()> {
        check_asset(&self.id, &self.mime, &self.hash)
    }
}

/// Fail on an invalid asset or on two assets with one id.
pub fn validate_assets(assets: &[Asset]) -> Result<()> {
    let mut ids = HashSet::with_capacity(assets.len());
    for asset in assets {
        asset.validate()?;
        ensure!(
            ids.insert(asset.id.as_str()),
            "asset id {} repeats",
            asset.id
        );
    }
    Ok(())
}

pub(crate) fn check_asset(id: &str, mime: &str, hash: &str) -> Result<()> {
    ensure!(!id.trim().is_empty(), "asset id is empty");
    ensure!(
        mime.strip_prefix("image/")
            .is_some_and(|subtype| !subtype.is_empty()),
        "asset {id}: mime {mime:?} is not an image type"
    );
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "asset {id}: hash {hash:?} is not a lowercase hex sha256"
    );
    Ok(())
}

/// What a segment holds: text, or one image with empty text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Text,
    Image,
}

impl Modality {
    pub fn of(has_asset: bool) -> Self {
        if has_asset {
            Self::Image
        } else {
            Self::Text
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetaValue {
    Str(String),
    Int(i64),
    Float(f64),
}

/// The chunk vectors of one record in the active generation.
#[derive(Debug, Clone, Serialize)]
pub struct Vectors {
    pub index_id: String,
    pub record_id: String,
    pub chunks: Vec<ChunkVector>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkVector {
    pub chunk_id: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub chunk_id: String,
    pub content: String,
    pub title: String,
    pub index_id: String,
    pub record_id: String,
    pub metadata: BTreeMap<String, MetaValue>,
    pub modality: Modality,
    /// The image of an image hit, for a thumbnail.
    pub asset: Option<Asset>,
    #[serde(default)]
    pub dense_score: f32,
    #[serde(default)]
    pub bm25_score: f32,
    #[serde(default)]
    pub rrf_score: f32,
    #[serde(default)]
    pub rerank_score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryResult {
    pub query: String,
    pub answer: String,
    pub results: Vec<SearchResult>,
    #[serde(default)]
    pub timings: BTreeMap<String, f64>,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct IngestStats {
    pub documents: usize,
    pub chunks: usize,
    /// Image segments left out because the source served no bytes for them.
    pub skipped_assets: usize,
    pub indexes: BTreeMap<String, usize>,
    pub elapsed_s: f64,
}
