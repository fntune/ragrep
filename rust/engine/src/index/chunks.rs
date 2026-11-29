//! The chunks of a generation, read in place from `chunks.bin`.
//!
//! Version 2 layout; every integer is little-endian:
//!
//! ```text
//! header   magic "RGCHUNKS" | version u32 | reserved u32 = 0 | count u64 | blob u64
//! starts   (count + 1) x u64: record offsets into the blob, starts[count] = blob
//! blob     count records, back to back
//! record   u32 lengths of id, doc_id, content, title, index_id, record_id
//!          | u32 metadata entries | u8 asset: 0 none, 1 an image segment
//!          | asset 1: u32 lengths of asset id, mime, hash
//!          | the six strings | asset 1: the three asset strings | the entries
//! entry    u32 key length | key | u8 tag | str: u32 length + bytes, int: i64, float: f64
//! ```
//!
//! A version 1 record has no asset byte. [`Chunks`] reads both versions, and
//! a publish writes version 2. A record's entries are sorted by key without
//! duplicates, the order of the `BTreeMap` they were encoded from.
//! [`Chunks::open`] checks every bound, string, asset and entry once, so the
//! readers after it slice without parsing errors. A publish builds its
//! records in a [`Staged`] and writes the file from it.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use memmap2::{Mmap, MmapMut};

use crate::models::{self, Chunk, MetaValue, Modality};

const MAGIC: &[u8; 8] = b"RGCHUNKS";
pub const VERSION: u32 = 2;
/// The format before assets; still read.
const V1: u32 = 1;
const HEADER: usize = 32;
/// id, doc_id, content, title, index_id, record_id.
const FIELDS: usize = 6;
const NAMES: [&str; FIELDS] = ["id", "doc_id", "content", "title", "index_id", "record_id"];
/// Asset id, mime, hash.
const ASSET_FIELDS: usize = 3;
/// The record header of a version 2 record without an asset.
const RECORD_HEADER: usize = 4 * (FIELDS + 1) + 1;
const NO_ASSET: u8 = 0;
const HAS_ASSET: u8 = 1;
const TAG_STR: u8 = 0;
const TAG_INT: u8 = 1;
const TAG_FLOAT: u8 = 2;
/// Staged records go into anonymous mappings of at least this size.
const SEGMENT: usize = 16 << 20;

pub struct Chunks {
    bytes: Bytes,
    count: usize,
    version: u32,
}

enum Bytes {
    Heap(Vec<u8>),
    Map(Mmap),
}

impl Bytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(bytes) => bytes,
            Self::Map(map) => map,
        }
    }
}

/// One chunk, borrowed from its [`Chunks`].
#[derive(Clone, Copy, Debug)]
pub struct Ref<'a> {
    pub id: &'a str,
    pub doc_id: &'a str,
    pub content: &'a str,
    pub title: &'a str,
    pub index_id: &'a str,
    pub record_id: &'a str,
    pub metadata: Meta<'a>,
    pub asset: Option<Asset<'a>>,
}

impl Ref<'_> {
    pub fn modality(&self) -> Modality {
        Modality::of(self.asset.is_some())
    }
}

/// The image of an image segment, borrowed from its [`Chunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asset<'a> {
    pub id: &'a str,
    pub mime: &'a str,
    pub hash: &'a str,
}

impl From<Asset<'_>> for models::Asset {
    fn from(asset: Asset<'_>) -> Self {
        Self {
            id: asset.id.to_string(),
            mime: asset.mime.to_string(),
            hash: asset.hash.to_string(),
        }
    }
}

impl<'a> From<&'a models::Asset> for Asset<'a> {
    fn from(asset: &'a models::Asset) -> Self {
        Self {
            id: &asset.id,
            mime: &asset.mime,
            hash: &asset.hash,
        }
    }
}

/// A chunk's metadata entries in key order.
#[derive(Clone, Copy)]
pub struct Meta<'a> {
    entries: &'a [u8],
    len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value<'a> {
    Str(&'a str),
    Int(i64),
    Float(f64),
}

impl Chunks {
    pub fn empty() -> Self {
        Self::encode(&[]).expect("an empty chunk list encodes")
    }

    /// A heap copy in the file format, for chunks that do not come from a
    /// `chunks.bin` (older generations, tests).
    pub fn encode(chunks: &[Chunk]) -> Result<Self> {
        let mut image = Vec::new();
        Staged::from_chunks(chunks)?.write(&mut image)?;
        Self::open(Bytes::Heap(image))
    }

    /// Map and check `path`. Fails on a truncated or corrupt file.
    pub fn map(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: a generation file is written under a temporary name and
        // renamed into `g/<id>/`; nothing writes it after the rename. GC and
        // a wipe only unlink it, which leaves this mapping's pages intact.
        // `open` checks the mapped bytes once, and the readers rely on them
        // staying as checked.
        let map =
            unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        Self::open(Bytes::Map(map)).with_context(|| format!("reading {}", path.display()))
    }

    fn open(bytes: Bytes) -> Result<Self> {
        let (count, version) = check(bytes.as_slice())?;
        Ok(Self {
            bytes,
            count,
            version,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn get(&self, i: usize) -> Option<Ref<'_>> {
        (i < self.count).then(|| decode(self.record(i), self.version))
    }

    /// Chunk `i`. Panics when `i` is out of range, as slice indexing does.
    pub fn at(&self, i: usize) -> Ref<'_> {
        assert!(i < self.count, "chunk {i} out of range of {}", self.count);
        decode(self.record(i), self.version)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Ref<'_>> + '_ {
        (0..self.count).map(|i| decode(self.record(i), self.version))
    }

    fn record(&self, i: usize) -> &[u8] {
        let bytes = self.bytes.as_slice();
        let blob = HEADER + 8 * (self.count + 1);
        let start = u64_at(bytes, HEADER + 8 * i) as usize;
        let end = u64_at(bytes, HEADER + 8 * (i + 1)) as usize;
        &bytes[blob + start..blob + end]
    }
}

impl fmt::Debug for Chunks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Chunks")
            .field("count", &self.count)
            .field("version", &self.version)
            .field("bytes", &self.bytes.as_slice().len())
            .field("mapped", &matches!(self.bytes, Bytes::Map(_)))
            .finish()
    }
}

impl From<Ref<'_>> for Chunk {
    fn from(chunk: Ref<'_>) -> Self {
        Self {
            id: chunk.id.to_string(),
            doc_id: chunk.doc_id.to_string(),
            content: chunk.content.to_string(),
            title: chunk.title.to_string(),
            index_id: chunk.index_id.to_string(),
            record_id: chunk.record_id.to_string(),
            metadata: chunk.metadata.to_map(),
            asset: chunk.asset.map(Into::into),
        }
    }
}

impl<'a> Meta<'a> {
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, key: &str) -> Option<Value<'a>> {
        for (name, value) in self.iter() {
            match name.cmp(key) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return Some(value),
                std::cmp::Ordering::Greater => return None,
            }
        }
        None
    }

    pub fn iter(&self) -> Entries<'a> {
        Entries {
            reader: Reader::new(self.entries),
            left: self.len,
        }
    }

    pub fn to_map(&self) -> BTreeMap<String, MetaValue> {
        self.iter()
            .map(|(key, value)| (key.to_string(), value.into()))
            .collect()
    }
}

impl fmt::Debug for Meta<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

pub struct Entries<'a> {
    reader: Reader<'a>,
    left: usize,
}

impl<'a> Iterator for Entries<'a> {
    type Item = (&'a str, Value<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        Some(entry(&mut self.reader).expect("entries checked at open"))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl<'a> From<&'a MetaValue> for Value<'a> {
    fn from(value: &'a MetaValue) -> Self {
        match value {
            MetaValue::Str(s) => Self::Str(s),
            MetaValue::Int(i) => Self::Int(*i),
            MetaValue::Float(f) => Self::Float(*f),
        }
    }
}

impl From<Value<'_>> for MetaValue {
    fn from(value: Value<'_>) -> Self {
        match value {
            Value::Str(s) => Self::Str(s.to_string()),
            Value::Int(i) => Self::Int(i),
            Value::Float(f) => Self::Float(f),
        }
    }
}

/// Chunk records for a publish, in the record format of `chunks.bin`, before
/// that file exists. The records sit in a few anonymous mappings, not in
/// seven heap strings per chunk, and [`Staged::write`] copies them to the
/// file. A drop unmaps them: macOS malloc keeps freed blocks, even large
/// ones, dirty and counted in the footprint of the process.
#[derive(Default)]
pub struct Staged {
    segments: Vec<Segment>,
    spans: Vec<Span>,
}

struct Segment {
    map: MmapMut,
    len: usize,
}

#[derive(Clone, Copy)]
struct Span {
    segment: usize,
    start: usize,
    len: usize,
}

impl Staged {
    pub fn from_chunks(chunks: &[Chunk]) -> Result<Self> {
        let mut staged = Self::default();
        for chunk in chunks {
            staged.push(chunk)?;
        }
        Ok(staged)
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Append `chunk` as the last record. Fails when a field exceeds the u32
    /// length of the format.
    pub fn push(&mut self, chunk: &Chunk) -> Result<()> {
        let len = encoded_len(chunk).with_context(|| format!("encoding chunk {}", chunk.id))?;
        let mut slot = self.slot(len as usize)?;
        encode(chunk, &mut slot)?;
        debug_assert!(slot.is_empty(), "encoded_len matches encode");
        Ok(())
    }

    /// Append the records of `chunks` that `keep` selects: copied as they
    /// are, or re-encoded from an older version.
    pub fn extend(&mut self, chunks: &Chunks, keep: impl Fn(Ref<'_>) -> bool) -> Result<()> {
        for i in 0..chunks.len() {
            let record = chunks.record(i);
            let chunk = decode(record, chunks.version);
            if !keep(chunk) {
                continue;
            }
            if chunks.version == VERSION {
                self.slot(record.len())?.copy_from_slice(record);
            } else {
                self.push(&Chunk::from(chunk))?;
            }
        }
        Ok(())
    }

    /// Keep only the records at the positions `order` names, in that order.
    pub fn reorder(&mut self, order: impl IntoIterator<Item = usize>) {
        self.spans = order.into_iter().map(|i| self.spans[i]).collect();
    }

    /// Chunk `i`. Panics when `i` is out of range, as slice indexing does.
    pub fn at(&self, i: usize) -> Ref<'_> {
        decode(self.record(i), VERSION)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Ref<'_>> + '_ {
        (0..self.len()).map(|i| self.at(i))
    }

    /// Write the records as a `chunks.bin` image into `out`.
    pub fn write(&self, out: &mut impl Write) -> Result<()> {
        let blob: u64 = self.spans.iter().map(|span| span.len as u64).sum();
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&(self.len() as u64).to_le_bytes())?;
        out.write_all(&blob.to_le_bytes())?;
        let mut start = 0u64;
        out.write_all(&start.to_le_bytes())?;
        for span in &self.spans {
            start += span.len as u64;
            out.write_all(&start.to_le_bytes())?;
        }
        for i in 0..self.len() {
            out.write_all(self.record(i))?;
        }
        Ok(())
    }

    fn record(&self, i: usize) -> &[u8] {
        let span = self.spans[i];
        &self.segments[span.segment].map[span.start..span.start + span.len]
    }

    /// Claim the next `len` bytes for a record that the caller writes in full.
    fn slot(&mut self, len: usize) -> Result<&mut [u8]> {
        let fits = self
            .segments
            .last()
            .is_some_and(|segment| segment.map.len() - segment.len >= len);
        if !fits {
            let size = len.max(SEGMENT);
            let map = MmapMut::map_anon(size)
                .with_context(|| format!("mapping {size} bytes to stage chunks"))?;
            self.segments.push(Segment { map, len: 0 });
        }
        let index = self.segments.len() - 1;
        let segment = &mut self.segments[index];
        let start = segment.len;
        segment.len += len;
        self.spans.push(Span {
            segment: index,
            start,
            len,
        });
        Ok(&mut segment.map[start..start + len])
    }
}

fn encoded_len(chunk: &Chunk) -> Result<u64> {
    let mut len = RECORD_HEADER as u64;
    for field in fields(chunk) {
        len += u64::from(u32_len(field.len())?);
    }
    if let Some(asset) = &chunk.asset {
        len += 4 * ASSET_FIELDS as u64;
        for field in asset_fields(asset) {
            len += u64::from(u32_len(field.len())?);
        }
    }
    u32_len(chunk.metadata.len())?;
    for (key, value) in &chunk.metadata {
        len += 4 + u64::from(u32_len(key.len())?) + 1;
        len += match value {
            MetaValue::Str(s) => 4 + u64::from(u32_len(s.len())?),
            MetaValue::Int(_) | MetaValue::Float(_) => 8,
        };
    }
    Ok(len)
}

fn u32_len(len: usize) -> Result<u32> {
    u32::try_from(len).with_context(|| format!("field of {len} bytes exceeds the u32 limit"))
}

fn fields(chunk: &Chunk) -> [&str; FIELDS] {
    [
        &chunk.id,
        &chunk.doc_id,
        &chunk.content,
        &chunk.title,
        &chunk.index_id,
        &chunk.record_id,
    ]
}

fn asset_fields(asset: &models::Asset) -> [&str; ASSET_FIELDS] {
    [&asset.id, &asset.mime, &asset.hash]
}

/// Write chunk's record; `encoded_len` already checked every length.
fn encode(chunk: &Chunk, out: &mut impl Write) -> std::io::Result<()> {
    let fields = fields(chunk);
    let asset = chunk.asset.as_ref().map(asset_fields);
    for field in fields {
        out.write_all(&(field.len() as u32).to_le_bytes())?;
    }
    out.write_all(&(chunk.metadata.len() as u32).to_le_bytes())?;
    match asset {
        None => out.write_all(&[NO_ASSET])?,
        Some(asset) => {
            out.write_all(&[HAS_ASSET])?;
            for field in asset {
                out.write_all(&(field.len() as u32).to_le_bytes())?;
            }
        }
    }
    for field in fields.into_iter().chain(asset.into_iter().flatten()) {
        out.write_all(field.as_bytes())?;
    }
    for (key, value) in &chunk.metadata {
        out.write_all(&(key.len() as u32).to_le_bytes())?;
        out.write_all(key.as_bytes())?;
        match value {
            MetaValue::Str(s) => {
                out.write_all(&[TAG_STR])?;
                out.write_all(&(s.len() as u32).to_le_bytes())?;
                out.write_all(s.as_bytes())?;
            }
            MetaValue::Int(i) => {
                out.write_all(&[TAG_INT])?;
                out.write_all(&i.to_le_bytes())?;
            }
            MetaValue::Float(f) => {
                out.write_all(&[TAG_FLOAT])?;
                out.write_all(&f.to_bits().to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// Check a whole image and return its chunk count and format version.
fn check(bytes: &[u8]) -> Result<(usize, u32)> {
    let mut header = Reader::new(bytes);
    let magic = header
        .take(8)
        .context("chunks file truncated in its header")?;
    ensure!(magic == MAGIC, "not a chunks file: bad magic");
    let version = header
        .u32()
        .context("chunks file truncated in its header")?;
    ensure!(
        version == V1 || version == VERSION,
        "unsupported chunks format version {version}; this build reads versions {V1} and {VERSION}"
    );
    let reserved = header
        .u32()
        .context("chunks file truncated in its header")?;
    ensure!(
        reserved == 0,
        "chunks header reserved field is {reserved}, not 0"
    );
    let count = header
        .u64()
        .context("chunks file truncated in its header")?;
    let blob = header
        .u64()
        .context("chunks file truncated in its header")?;
    let expected = count
        .checked_add(1)
        .and_then(|starts| starts.checked_mul(8))
        .and_then(|starts| starts.checked_add(HEADER as u64))
        .and_then(|len| len.checked_add(blob))
        .context("chunks header sizes overflow")?;
    ensure!(
        expected == bytes.len() as u64,
        "chunks file is {} bytes but its header describes {expected} ({count} chunks, {blob} blob bytes)",
        bytes.len()
    );
    let count = count as usize;
    let blob_at = HEADER + 8 * (count + 1);
    let mut start = 0u64;
    ensure!(
        u64_at(bytes, HEADER) == 0,
        "chunk record 0 does not start at offset 0"
    );
    for i in 0..count {
        let end = u64_at(bytes, HEADER + 8 * (i + 1));
        ensure!(
            start <= end && end <= blob,
            "chunk record {i} spans {start}..{end}, outside the {blob}-byte blob"
        );
        let record = &bytes[blob_at + start as usize..blob_at + end as usize];
        check_record(record, version).with_context(|| format!("chunk record {i}"))?;
        start = end;
    }
    ensure!(
        start == blob,
        "chunk records end at {start}, not at the blob end {blob}"
    );
    Ok((count, version))
}

fn check_record(record: &[u8], version: u32) -> Result<()> {
    let mut reader = Reader::new(record);
    let mut lens = [0usize; FIELDS];
    for len in &mut lens {
        *len = reader.u32().context("truncated record header")? as usize;
    }
    let entries = reader.u32().context("truncated record header")?;
    let asset_lens = if version == V1 {
        None
    } else {
        match reader.u8().context("truncated record header")? {
            NO_ASSET => None,
            HAS_ASSET => {
                let mut lens = [0usize; ASSET_FIELDS];
                for len in &mut lens {
                    *len = reader.u32().context("truncated asset header")? as usize;
                }
                Some(lens)
            }
            flag => bail!("asset flag is {flag}, not {NO_ASSET} or {HAS_ASSET}"),
        }
    };
    for (name, len) in NAMES.into_iter().zip(lens) {
        let field = reader
            .take(len)
            .with_context(|| format!("{name} overruns the record"))?;
        std::str::from_utf8(field).with_context(|| format!("{name} is not UTF-8"))?;
    }
    if let Some(lens) = asset_lens {
        let mut fields = ["", "", ""];
        for ((field, name), len) in fields.iter_mut().zip(["id", "mime", "hash"]).zip(lens) {
            let bytes = reader
                .take(len)
                .with_context(|| format!("asset {name} overruns the record"))?;
            *field =
                std::str::from_utf8(bytes).with_context(|| format!("asset {name} is not UTF-8"))?;
        }
        let [id, mime, hash] = fields;
        models::check_asset(id, mime, hash)?;
    }
    let mut previous: Option<&str> = None;
    for n in 0..entries {
        let (key, _) = checked_entry(&mut reader).with_context(|| format!("metadata entry {n}"))?;
        if previous.is_some_and(|previous| previous >= key) {
            bail!("metadata key {key:?} is out of order");
        }
        previous = Some(key);
    }
    ensure!(
        reader.rest().is_empty(),
        "{} bytes follow the last metadata entry",
        reader.rest().len()
    );
    Ok(())
}

fn checked_entry<'a>(reader: &mut Reader<'a>) -> Result<(&'a str, Value<'a>)> {
    let len = reader.u32().context("truncated key length")? as usize;
    let key = reader.take(len).context("key overruns the record")?;
    let key = std::str::from_utf8(key).context("key is not UTF-8")?;
    let value = match reader.u8().context("truncated value tag")? {
        TAG_STR => {
            let len = reader.u32().context("truncated string length")? as usize;
            let value = reader.take(len).context("string overruns the record")?;
            Value::Str(std::str::from_utf8(value).context("string value is not UTF-8")?)
        }
        TAG_INT => Value::Int(reader.u64().context("truncated integer")? as i64),
        TAG_FLOAT => Value::Float(f64::from_bits(reader.u64().context("truncated float")?)),
        tag => bail!("unknown value tag {tag}"),
    };
    Ok((key, value))
}

fn decode(record: &[u8], version: u32) -> Ref<'_> {
    let mut reader = Reader::new(record);
    let mut lens = [0usize; FIELDS];
    for len in &mut lens {
        *len = reader.u32().expect("record header checked at open") as usize;
    }
    let entries = reader.u32().expect("record header checked at open") as usize;
    let has_asset =
        version != V1 && reader.u8().expect("record header checked at open") == HAS_ASSET;
    let asset_lens = has_asset.then(|| {
        std::array::from_fn::<usize, ASSET_FIELDS, _>(|_| {
            reader.u32().expect("asset header checked at open") as usize
        })
    });
    let mut text = |len: usize| {
        let field = reader.take(len).expect("record fields checked at open");
        // SAFETY: the record is either part of an image that `check_record`
        // proved UTF-8 at open and that does not change after (see
        // `Chunks::map`), or a `Staged` record that `encode` wrote from `&str`
        // fields or `Staged::extend` copied from such an image.
        unsafe { std::str::from_utf8_unchecked(field) }
    };
    let [id, doc_id, content, title, index_id, record_id] = lens.map(&mut text);
    let asset = asset_lens.map(|lens| {
        let [id, mime, hash] = lens.map(&mut text);
        Asset { id, mime, hash }
    });
    Ref {
        id,
        doc_id,
        content,
        title,
        index_id,
        record_id,
        metadata: Meta {
            entries: reader.rest(),
            len: entries,
        },
        asset,
    }
}

fn entry<'a>(reader: &mut Reader<'a>) -> Option<(&'a str, Value<'a>)> {
    let len = reader.u32()? as usize;
    // SAFETY: keys and string values come from a checked image or from
    // `&str` values that `encode` wrote, as in `decode`.
    let key = unsafe { std::str::from_utf8_unchecked(reader.take(len)?) };
    let value = match reader.u8()? {
        TAG_STR => {
            let len = reader.u32()? as usize;
            Value::Str(unsafe { std::str::from_utf8_unchecked(reader.take(len)?) })
        }
        TAG_INT => Value::Int(reader.u64()? as i64),
        _ => Value::Float(f64::from_bits(reader.u64()?)),
    };
    Some((key, value))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(*bytes[at..].first_chunk().expect("offset checked at open"))
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.bytes.split_at_checked(len)?;
        self.bytes = rest;
        Some(head)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(*self.take(4)?.first_chunk()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(*self.take(8)?.first_chunk()?))
    }

    fn rest(&self) -> &'a [u8] {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: &str, content: &str, metadata: &[(&str, MetaValue)]) -> Chunk {
        Chunk {
            id: format!("history:{id}:0"),
            doc_id: format!("history:{id}"),
            content: content.into(),
            title: format!("title {id}"),
            index_id: "history".into(),
            record_id: id.into(),
            metadata: metadata
                .iter()
                .map(|(key, value)| ((*key).to_string(), value.clone()))
                .collect(),
            asset: None,
        }
    }

    fn screenshot() -> Chunk {
        Chunk {
            asset: Some(models::Asset {
                id: "shot-1".into(),
                mime: "image/png".into(),
                hash: "ab".repeat(32),
            }),
            ..chunk("d", "", &[("chunk_idx", MetaValue::Int(1))])
        }
    }

    fn corpus() -> Vec<Chunk> {
        vec![
            chunk(
                "a",
                "café über naïve",
                &[
                    ("created", MetaValue::Int(-7)),
                    ("kind", MetaValue::Str("Note".into())),
                    ("score", MetaValue::Float(0.25)),
                ],
            ),
            chunk("b", "", &[]),
            chunk("c", "plain", &[("site", MetaValue::Str(String::new()))]),
            screenshot(),
        ]
    }

    /// A version 1 image of text chunks, as builds before assets wrote it:
    /// each record is its version 2 record without the asset byte.
    fn v1_image(chunks: &[Chunk]) -> Vec<u8> {
        let header = 4 * (FIELDS + 1);
        let records: Vec<Vec<u8>> = chunks
            .iter()
            .map(|chunk| {
                assert!(chunk.asset.is_none(), "version 1 has no assets");
                let mut record = Vec::new();
                encode(chunk, &mut record).unwrap();
                record.remove(header);
                record
            })
            .collect();
        let blob: usize = records.iter().map(Vec::len).sum();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&V1.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(records.len() as u64).to_le_bytes());
        out.extend_from_slice(&(blob as u64).to_le_bytes());
        let mut start = 0u64;
        out.extend_from_slice(&start.to_le_bytes());
        for record in &records {
            start += record.len() as u64;
            out.extend_from_slice(&start.to_le_bytes());
        }
        for record in &records {
            out.extend_from_slice(record);
        }
        out
    }

    fn image(chunks: &[Chunk]) -> Vec<u8> {
        let mut bytes = Vec::new();
        Staged::from_chunks(chunks)
            .unwrap()
            .write(&mut bytes)
            .unwrap();
        bytes
    }

    #[test]
    fn round_trips_every_field_and_value_kind() {
        let chunks = corpus();
        let store = Chunks::encode(&chunks).unwrap();

        assert_eq!(store.len(), 4);
        for (stored, original) in store.iter().zip(&chunks) {
            let owned = Chunk::from(stored);
            assert_eq!(owned.id, original.id);
            assert_eq!(owned.doc_id, original.doc_id);
            assert_eq!(owned.content, original.content);
            assert_eq!(owned.title, original.title);
            assert_eq!(owned.index_id, original.index_id);
            assert_eq!(owned.record_id, original.record_id);
            assert_eq!(owned.metadata, original.metadata);
            assert_eq!(owned.asset, original.asset);
        }
        assert_eq!(store.at(0).modality(), Modality::Text);
        let shot = store.at(3);
        assert_eq!(shot.modality(), Modality::Image);
        assert_eq!(shot.asset.map(|asset| asset.id), Some("shot-1"));
        assert_eq!(shot.metadata.get("chunk_idx"), Some(Value::Int(1)));
        let first = store.at(0).metadata;
        assert_eq!(first.get("kind"), Some(Value::Str("Note")));
        assert_eq!(first.get("created"), Some(Value::Int(-7)));
        assert_eq!(first.get("score"), Some(Value::Float(0.25)));
        assert_eq!(first.get("absent"), None);
        assert_eq!(first.get("a"), None);
        assert_eq!(first.get("zzz"), None);
        assert!(store.at(1).metadata.is_empty());
        assert_eq!(store.at(2).metadata.get("site"), Some(Value::Str("")));
        assert!(store.get(4).is_none());
    }

    #[test]
    fn reads_version_1_and_restages_it_as_version_2() {
        let text: Vec<Chunk> = corpus().into_iter().filter(|c| c.asset.is_none()).collect();
        let old = Chunks::open(Bytes::Heap(v1_image(&text))).unwrap();
        assert!(format!("{old:?}").contains("version: 1"));
        let read: Vec<Chunk> = old.iter().map(Chunk::from).collect();
        assert_eq!(
            read.iter()
                .map(|c| (&c.id, &c.content, &c.metadata))
                .collect::<Vec<_>>(),
            text.iter()
                .map(|c| (&c.id, &c.content, &c.metadata))
                .collect::<Vec<_>>()
        );
        assert!(old.iter().all(|chunk| chunk.asset.is_none()));

        let mut staged = Staged::default();
        staged.extend(&old, |chunk| chunk.record_id != "b").unwrap();
        staged.push(&screenshot()).unwrap();
        let mut bytes = Vec::new();
        staged.write(&mut bytes).unwrap();
        let new = Chunks::open(Bytes::Heap(bytes)).unwrap();

        assert!(format!("{new:?}").contains("version: 2"));
        let ids: Vec<&str> = new.iter().map(|chunk| chunk.record_id).collect();
        assert_eq!(ids, ["a", "c", "d"]);
        assert_eq!(new.at(0).metadata.to_map(), text[0].metadata);
        assert_eq!(new.at(2).asset, screenshot().asset.as_ref().map(Into::into));
    }

    #[test]
    fn empty_store_has_no_chunks() {
        let store = Chunks::empty();
        assert!(store.is_empty());
        assert!(store.get(0).is_none());
        assert_eq!(store.iter().count(), 0);
    }

    #[test]
    fn maps_a_written_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunks.bin");
        std::fs::write(&path, image(&corpus())).unwrap();

        let store = Chunks::map(&path).unwrap();

        assert_eq!(store.len(), 4);
        assert_eq!(store.at(0).content, "café über naïve");
        assert!(format!("{store:?}").contains("mapped: true"));
    }

    #[test]
    fn staged_records_write_in_the_chosen_order() {
        let chunks = corpus();
        let existing = Chunks::encode(&chunks).unwrap();
        let mut staged = Staged::default();
        staged
            .extend(&existing, |chunk| chunk.record_id != "b")
            .unwrap();
        let big = chunk("big", &"x".repeat(SEGMENT), &[]);
        staged.push(&big).unwrap();
        staged.push(&chunks[1]).unwrap();
        assert_eq!(staged.segments.len(), 3);

        staged.reorder([4, 0, 3, 2]);
        let mut bytes = Vec::new();
        staged.write(&mut bytes).unwrap();
        let store = Chunks::open(Bytes::Heap(bytes)).unwrap();

        let ids: Vec<&str> = store.iter().map(|chunk| chunk.record_id).collect();
        assert_eq!(ids, ["b", "a", "big", "d"]);
        assert_eq!(store.at(1).content, chunks[0].content);
        assert_eq!(store.at(1).metadata.to_map(), chunks[0].metadata);
        assert_eq!(store.at(2).content.len(), SEGMENT);
        assert_eq!(Chunk::from(store.at(3)).asset, chunks[3].asset);
    }

    fn open_err(bytes: Vec<u8>) -> String {
        format!("{:#}", Chunks::open(Bytes::Heap(bytes)).unwrap_err())
    }

    #[test]
    fn every_truncation_fails_at_open() {
        let bytes = image(&corpus());
        for len in 0..bytes.len() {
            let err = open_err(bytes[..len].to_vec());
            assert!(
                err.contains("truncated") || err.contains("header describes"),
                "length {len}: {err}"
            );
        }
    }

    #[test]
    fn corruption_fails_at_open_with_a_named_cause() {
        let good = image(&corpus());
        let blob_at = HEADER + 8 * 5;

        let mut bad = good.clone();
        bad[0] = b'X';
        assert!(open_err(bad).contains("bad magic"));

        let mut bad = good.clone();
        bad[8] = 3;
        assert!(open_err(bad).contains("unsupported chunks format version 3"));

        let mut bad = good.clone();
        bad[HEADER + 8 + 6] = 0xff;
        assert!(open_err(bad).contains("chunk record 0 spans"));

        // The content of record 0 starts after its header, id and doc_id.
        let content_at = blob_at + RECORD_HEADER + "history:a:0".len() + "history:a".len();
        let mut bad = good.clone();
        bad[content_at] = 0xff;
        let err = open_err(bad);
        assert!(
            err.contains("chunk record 0") && err.contains("content is not UTF-8"),
            "{err}"
        );

        let mut bad = good.clone();
        bad[blob_at + 4 * FIELDS] = 9;
        let err = open_err(bad);
        assert!(err.contains("chunk record 0: metadata entry 3"), "{err}");

        // Swap the first key's leading byte so the keys fall out of order.
        let key_at = blob_at
            + RECORD_HEADER
            + fields(&corpus()[0]).iter().map(|f| f.len()).sum::<usize>()
            + 4;
        let mut bad = good.clone();
        bad[key_at] = b'z';
        let err = open_err(bad);
        assert!(err.contains("out of order"), "{err}");

        let mut bad = good.clone();
        bad[key_at + "created".len()] = 7;
        let err = open_err(bad);
        assert!(err.contains("unknown value tag 7"), "{err}");

        let mut bad = good.clone();
        bad[blob_at + 4 * (FIELDS + 1)] = 2;
        let err = open_err(bad);
        assert!(
            err.contains("chunk record 0: asset flag is 2, not 0 or 1"),
            "{err}"
        );

        // The image record is the last: its asset hash ends the strings,
        // before its one metadata entry.
        let entry = 4 + "chunk_idx".len() + 1 + 8;
        let hash_at = good.len() - entry - 64;
        let mut bad = good;
        bad[hash_at] = b'G';
        let err = open_err(bad);
        assert!(
            err.contains("chunk record 3") && err.contains("is not a lowercase hex sha256"),
            "{err}"
        );
    }
}
