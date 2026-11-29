use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use memchr::{memchr, memchr2};
use moka::sync::Cache;

use crate::index::chunks::Chunks;

use super::{result_from_chunk, Filters, GrepResult, Hit, TargetFilter};

pub struct Index {
    postings: HashMap<u32, Vec<u32>>,
    dropped: HashSet<u32>,
    result_cache: Option<ResultCache>,
}

pub const DEFAULT_RESULT_CACHE_CAPACITY: usize = 128;
pub const ENV_RESULT_CACHE_CAPACITY: &str = "RAGREP_GREP_RESULT_CACHE_SIZE";

type ResultCache = Cache<SearchKey, Arc<GrepResult>>;

impl Default for Index {
    fn default() -> Self {
        Self {
            postings: HashMap::new(),
            dropped: HashSet::new(),
            result_cache: result_cache_from_env(),
        }
    }
}

impl fmt::Debug for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Index")
            .field("postings", &self.postings.len())
            .field("dropped", &self.dropped.len())
            .field("result_cache", &self.result_cache.is_some())
            .finish()
    }
}

fn result_cache_from_env() -> Option<ResultCache> {
    let capacity = std::env::var(ENV_RESULT_CACHE_CAPACITY)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_RESULT_CACHE_CAPACITY);
    result_cache_with_capacity(capacity)
}

fn result_cache_with_capacity(capacity: usize) -> Option<ResultCache> {
    (capacity > 0).then(|| Cache::builder().max_capacity(capacity as u64).build())
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct SearchKey {
    term: String,
    n: usize,
    count_total: bool,
    filter: FilterKey,
    candidate_scope: Option<CandidateScope>,
    filter_covered_by_candidates: bool,
}

impl SearchKey {
    fn new(
        term: &str,
        filt: &Filters<'_>,
        n: usize,
        count_total: bool,
        candidate_scope: Option<CandidateScope>,
        filter_covered_by_candidates: bool,
    ) -> Self {
        Self {
            term: term.to_string(),
            n,
            count_total,
            filter: FilterKey::new(filt),
            candidate_scope,
            filter_covered_by_candidates,
        }
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct FilterKey {
    index_id: Option<String>,
    metadata: Vec<(String, String)>,
    after: Option<String>,
    before: Option<String>,
    allowed_indexes: Vec<String>,
    source_ids: Option<Vec<String>>,
    clauses: String,
}

impl FilterKey {
    fn new(filt: &Filters<'_>) -> Self {
        let mut allowed_indexes = filt.allowed_indexes.clone();
        allowed_indexes.sort();
        let source_ids = filt.source_ids.clone().map(|mut ids| {
            ids.sort();
            ids.dedup();
            ids
        });
        Self {
            index_id: match filt.target {
                TargetFilter::All => None,
                TargetFilter::Index(index_id) => Some(index_id.to_string()),
            },
            metadata: filt
                .metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            after: filt.after.map(str::to_string),
            before: filt.before.map(str::to_string),
            allowed_indexes,
            source_ids,
            clauses: super::filters::clauses_key(&filt.clauses),
        }
    }
}

impl Index {
    pub fn build(chunks: &Chunks) -> Self {
        Self::build_with_max_posting_len(chunks, max_posting_len(chunks.len()))
    }

    fn build_with_max_posting_len(chunks: &Chunks, max_posting_len: usize) -> Self {
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for chunk in chunks.iter() {
            let mut grams = trigrams(chunk.content.as_bytes());
            grams.sort_unstable();
            grams.dedup();
            for gram in grams {
                *counts.entry(gram).or_insert(0) += 1;
            }
        }
        let dropped: HashSet<u32> = counts
            .iter()
            .filter_map(|(gram, count)| (*count > max_posting_len).then_some(*gram))
            .collect();

        let mut postings: HashMap<u32, Vec<u32>> = HashMap::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            let idx = u32::try_from(idx).expect("grep index supports up to u32::MAX chunks");
            let mut grams = trigrams(chunk.content.as_bytes());
            grams.sort_unstable();
            grams.dedup();
            for gram in grams {
                if dropped.contains(&gram) {
                    continue;
                }
                postings.entry(gram).or_default().push(idx);
            }
        }
        Self {
            postings,
            dropped,
            result_cache: result_cache_from_env(),
        }
    }

    fn candidates(&self, needle_lower: &str) -> CandidateDocs<'_> {
        if !needle_lower.is_ascii() || needle_lower.len() < 3 {
            return CandidateDocs::All;
        }
        let mut grams = trigrams(needle_lower.as_bytes());
        grams.sort_unstable();
        grams.dedup();
        let mut postings = Vec::new();
        for gram in grams {
            let Some(posting) = self.postings.get(&gram) else {
                if self.dropped.contains(&gram) {
                    continue;
                }
                return CandidateDocs::Empty;
            };
            postings.push(posting.as_slice());
        }
        postings.sort_unstable_by_key(|posting| posting.len());
        let Some((rarest, rest)) = postings.split_first() else {
            return CandidateDocs::All;
        };
        if rest.is_empty() {
            CandidateDocs::Indexed(rarest)
        } else {
            CandidateDocs::Postings(postings)
        }
    }

    fn search_cached(
        &self,
        chunks: &Chunks,
        term: &str,
        needle: &str,
        filt: &Filters<'_>,
        options: SearchOptions<'_>,
    ) -> Option<GrepResult> {
        let cache = self.result_cache.as_ref()?;
        let key = SearchKey::new(
            term,
            filt,
            options.n,
            options.count_total,
            options.candidate_base.and_then(|base| base.scope),
            options
                .candidate_base
                .is_some_and(|base| base.covers_filter),
        );
        let result = cache.get_with(key, || {
            Arc::new(search_uncached(
                chunks,
                Some(self),
                term,
                needle,
                filt,
                options,
            ))
        });
        Some(result.as_ref().clone())
    }
}

fn max_posting_len(chunks: usize) -> usize {
    chunks.saturating_div(10).max(1024)
}

fn intersect_sorted_u32(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(left.len().min(right.len()));
    let mut left_i = 0usize;
    let mut right_i = 0usize;
    while left_i < left.len() && right_i < right.len() {
        match left[left_i].cmp(&right[right_i]) {
            std::cmp::Ordering::Less => left_i += 1,
            std::cmp::Ordering::Greater => right_i += 1,
            std::cmp::Ordering::Equal => {
                out.push(left[left_i]);
                left_i += 1;
                right_i += 1;
            }
        }
    }
    out
}

fn intersect_postings(postings: &[&[u32]]) -> Vec<u32> {
    let Some((rarest, rest)) = postings.split_first() else {
        return Vec::new();
    };
    let mut intersection = rarest.to_vec();
    for posting in rest {
        intersection = intersect_sorted_u32(&intersection, posting);
        if intersection.is_empty() {
            break;
        }
    }
    intersection
}

fn postings_contain(postings: &[&[u32]], idx: u32) -> bool {
    postings
        .iter()
        .all(|posting| posting.binary_search(&idx).is_ok())
}

#[derive(Debug)]
enum CandidateDocs<'a> {
    All,
    Indexed(&'a [u32]),
    Postings(Vec<&'a [u32]>),
    Empty,
}

#[derive(Clone, Copy)]
struct SearchOptions<'a> {
    n: usize,
    count_total: bool,
    candidate_base: Option<CandidateBase<'a>>,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct CandidateScope {
    pub id: u64,
    pub len: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct CandidateBase<'a> {
    pub values: &'a [usize],
    pub scope: Option<CandidateScope>,
    pub covers_filter: bool,
}

/// Case-insensitive substring search over chunks. Returns the top `n` matches
/// plus the total match count.
pub fn search(chunks: &Chunks, term: &str, filt: &Filters<'_>, n: usize) -> GrepResult {
    search_inner(
        chunks,
        None,
        term,
        filt,
        SearchOptions {
            n,
            count_total: true,
            candidate_base: None,
        },
    )
}

pub fn search_with_index(
    chunks: &Chunks,
    index: &Index,
    term: &str,
    filt: &Filters<'_>,
    n: usize,
    candidates: Option<&[usize]>,
) -> GrepResult {
    search_inner(
        chunks,
        Some(index),
        term,
        filt,
        SearchOptions {
            n,
            count_total: true,
            candidate_base: candidates.map(|values| CandidateBase {
                values,
                scope: None,
                covers_filter: false,
            }),
        },
    )
}

pub fn search_page_with_index(
    chunks: &Chunks,
    index: &Index,
    term: &str,
    filt: &Filters<'_>,
    n: usize,
    count_total: bool,
    candidates: Option<&[usize]>,
) -> GrepResult {
    search_page_with_index_scoped(
        chunks,
        index,
        term,
        filt,
        n,
        count_total,
        candidates.map(|values| CandidateBase {
            values,
            scope: None,
            covers_filter: false,
        }),
    )
}

pub fn search_page_with_index_scoped(
    chunks: &Chunks,
    index: &Index,
    term: &str,
    filt: &Filters<'_>,
    n: usize,
    count_total: bool,
    candidate_base: Option<CandidateBase<'_>>,
) -> GrepResult {
    search_inner(
        chunks,
        Some(index),
        term,
        filt,
        SearchOptions {
            n,
            count_total,
            candidate_base,
        },
    )
}

fn search_inner(
    chunks: &Chunks,
    index: Option<&Index>,
    term: &str,
    filt: &Filters<'_>,
    options: SearchOptions<'_>,
) -> GrepResult {
    let needle = if term.is_ascii() {
        term.to_ascii_lowercase()
    } else {
        term.to_lowercase()
    };
    if let Some(index) = index.filter(|_| {
        options.candidate_base.is_none()
            || options.candidate_base.and_then(|base| base.scope).is_some()
    }) {
        if let Some(result) = index.search_cached(chunks, term, &needle, filt, options) {
            return result;
        }
    }
    search_uncached(chunks, index, term, &needle, filt, options)
}

fn search_uncached(
    chunks: &Chunks,
    index: Option<&Index>,
    term: &str,
    needle: &str,
    filt: &Filters<'_>,
    options: SearchOptions<'_>,
) -> GrepResult {
    let docs = index.map_or(CandidateDocs::All, |index| index.candidates(needle));
    let candidates = options.candidate_base.map(|base| base.values);
    let filter_required = !options
        .candidate_base
        .is_some_and(|base| base.covers_filter)
        && filt.has_restrictions();
    let matcher = Matcher::new(needle);
    let mut collector = Collector {
        chunks,
        filt,
        filter_required,
        matcher,
        n: options.n,
        count_total: options.count_total,
        total: 0,
        hits: Vec::with_capacity(options.n),
    };

    match (docs, candidates) {
        (CandidateDocs::Empty, _) => {}
        (CandidateDocs::All, Some(base)) => collector.scan_usize(base.iter().copied()),
        (CandidateDocs::All, None) => collector.scan_all(),
        (CandidateDocs::Indexed(indexed), Some(base)) => collector.scan_intersection(indexed, base),
        (CandidateDocs::Indexed(indexed), None) => collector.scan_u32(indexed.iter().copied()),
        (CandidateDocs::Postings(postings), Some(base)) if collector.count_total => {
            let indexed = intersect_postings(&postings);
            collector.scan_intersection(&indexed, base);
        }
        (CandidateDocs::Postings(postings), None) if collector.count_total => {
            let indexed = intersect_postings(&postings);
            collector.scan_u32(indexed);
        }
        (CandidateDocs::Postings(postings), Some(base)) => {
            collector.scan_postings_intersection(&postings, base);
        }
        (CandidateDocs::Postings(postings), None) => collector.scan_postings(&postings),
    }

    GrepResult {
        query: term.to_string(),
        total_matches: options.count_total.then_some(collector.total),
        hits: collector.hits,
    }
}

struct Collector<'a> {
    chunks: &'a Chunks,
    filt: &'a Filters<'a>,
    filter_required: bool,
    matcher: Matcher<'a>,
    n: usize,
    count_total: bool,
    total: usize,
    hits: Vec<Hit>,
}

impl Collector<'_> {
    fn scan_all(&mut self) {
        for idx in 0..self.chunks.len() {
            if !self.visit(idx) {
                break;
            }
        }
    }

    fn scan_usize(&mut self, iter: impl IntoIterator<Item = usize>) {
        for idx in iter {
            if !self.visit(idx) {
                break;
            }
        }
    }

    fn scan_u32(&mut self, iter: impl IntoIterator<Item = u32>) {
        for idx in iter {
            if !self.visit(idx as usize) {
                break;
            }
        }
    }

    fn scan_intersection(&mut self, indexed: &[u32], base: &[usize]) {
        let mut indexed_i = 0usize;
        let mut base_i = 0usize;
        while indexed_i < indexed.len() && base_i < base.len() {
            let indexed_idx = indexed[indexed_i] as usize;
            let base_idx = base[base_i];
            match indexed_idx.cmp(&base_idx) {
                std::cmp::Ordering::Less => indexed_i += 1,
                std::cmp::Ordering::Greater => base_i += 1,
                std::cmp::Ordering::Equal => {
                    if !self.visit(indexed_idx) {
                        break;
                    }
                    indexed_i += 1;
                    base_i += 1;
                }
            }
        }
    }

    fn scan_postings(&mut self, postings: &[&[u32]]) {
        let Some((rarest, rest)) = postings.split_first() else {
            self.scan_all();
            return;
        };
        for &idx in *rarest {
            if !postings_contain(rest, idx) {
                continue;
            }
            if !self.visit(idx as usize) {
                break;
            }
        }
    }

    fn scan_postings_intersection(&mut self, postings: &[&[u32]], base: &[usize]) {
        let Some((rarest, rest)) = postings.split_first() else {
            self.scan_usize(base.iter().copied());
            return;
        };
        let mut indexed_i = 0usize;
        let mut base_i = 0usize;
        while indexed_i < rarest.len() && base_i < base.len() {
            let indexed_idx = rarest[indexed_i] as usize;
            let base_idx = base[base_i];
            match indexed_idx.cmp(&base_idx) {
                std::cmp::Ordering::Less => indexed_i += 1,
                std::cmp::Ordering::Greater => base_i += 1,
                std::cmp::Ordering::Equal => {
                    if postings_contain(rest, rarest[indexed_i]) && !self.visit(indexed_idx) {
                        break;
                    }
                    indexed_i += 1;
                    base_i += 1;
                }
            }
        }
    }

    fn visit(&mut self, idx: usize) -> bool {
        let Some(chunk) = self.chunks.get(idx) else {
            return true;
        };
        if (self.filter_required && !self.filt.matches(&chunk))
            || !self.matcher.is_match(chunk.content)
        {
            return true;
        }
        self.total += 1;
        if self.hits.len() < self.n {
            self.hits.push(Hit {
                rank: self.hits.len() + 1,
                order_key: idx,
                // grep paginates by order_key only; no score drives its order.
                sort_score: 0.0,
                result: result_from_chunk(&chunk),
            });
        }
        self.count_total || self.hits.len() < self.n
    }
}

fn trigrams(bytes: &[u8]) -> Vec<u32> {
    if bytes.len() < 3 {
        return Vec::new();
    }
    bytes
        .windows(3)
        .map(|window| {
            let a = lower_ascii(window[0]) as u32;
            let b = lower_ascii(window[1]) as u32;
            let c = lower_ascii(window[2]) as u32;
            (a << 16) | (b << 8) | c
        })
        .collect()
}

fn lower_ascii(byte: u8) -> u8 {
    byte.to_ascii_lowercase()
}

#[derive(Debug, Clone, Copy)]
enum Matcher<'a> {
    Ascii(AsciiMatcher<'a>),
    Unicode(&'a str),
}

impl<'a> Matcher<'a> {
    fn new(needle_lower: &'a str) -> Self {
        if needle_lower.is_ascii() {
            Self::Ascii(AsciiMatcher::new(needle_lower))
        } else {
            Self::Unicode(needle_lower)
        }
    }

    fn is_match(self, haystack: &str) -> bool {
        match self {
            Self::Ascii(matcher) if haystack.is_ascii() => matcher.is_match(haystack.as_bytes()),
            Self::Ascii(matcher) => haystack.to_lowercase().contains(matcher.needle_lower),
            Self::Unicode(needle_lower) => haystack.to_lowercase().contains(needle_lower),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AsciiMatcher<'a> {
    needle_lower: &'a str,
    needle: &'a [u8],
    anchor_index: usize,
    anchor_lower: u8,
    anchor_upper: u8,
}

impl<'a> AsciiMatcher<'a> {
    fn new(needle_lower: &'a str) -> Self {
        let needle = needle_lower.as_bytes();
        let anchor_index = anchor_index(needle);
        let anchor = needle.get(anchor_index).copied().unwrap_or_default();
        Self {
            needle_lower,
            needle,
            anchor_index,
            anchor_lower: anchor.to_ascii_lowercase(),
            anchor_upper: anchor.to_ascii_uppercase(),
        }
    }

    fn is_match(self, haystack: &[u8]) -> bool {
        if self.needle.is_empty() {
            return true;
        }
        if self.needle.len() > haystack.len() {
            return false;
        }
        if self.needle.len() == 1 {
            return memchr_ascii_byte_case_insensitive(
                haystack,
                self.anchor_lower,
                self.anchor_upper,
            )
            .is_some();
        }

        let mut search_from = 0usize;
        while search_from < haystack.len() {
            let Some(found) = memchr_ascii_byte_case_insensitive(
                &haystack[search_from..],
                self.anchor_lower,
                self.anchor_upper,
            ) else {
                return false;
            };
            let anchor_pos = search_from + found;
            if anchor_pos >= self.anchor_index {
                let start = anchor_pos - self.anchor_index;
                if start + self.needle.len() <= haystack.len()
                    && haystack[start..start + self.needle.len()]
                        .iter()
                        .zip(self.needle)
                        .all(|(a, b)| a.eq_ignore_ascii_case(b))
                {
                    return true;
                }
            }
            search_from = anchor_pos + 1;
        }
        false
    }
}

fn anchor_index(needle: &[u8]) -> usize {
    needle
        .iter()
        .enumerate()
        .max_by_key(|(_, byte)| ascii_rarity_score(byte.to_ascii_lowercase()))
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn ascii_rarity_score(byte: u8) -> u8 {
    match byte {
        b'z' => 26,
        b'q' => 25,
        b'x' => 24,
        b'j' => 23,
        b'k' => 22,
        b'v' => 21,
        b'b' => 20,
        b'0'..=b'9' => 20,
        b'p' => 19,
        b'_' | b'-' | b'/' | b'.' | b'=' | b':' => 18,
        b'y' => 18,
        b'g' => 17,
        b'f' => 16,
        b'w' => 15,
        b'm' => 14,
        b'c' => 13,
        b'u' => 12,
        b'l' => 11,
        b'd' => 10,
        b'r' => 9,
        b'h' => 8,
        b's' => 7,
        b'n' => 6,
        b'i' => 5,
        b'o' => 4,
        b'a' => 3,
        b't' => 2,
        b'e' => 1,
        _ => 0,
    }
}

fn memchr_ascii_byte_case_insensitive(haystack: &[u8], lower: u8, upper: u8) -> Option<usize> {
    if lower == upper {
        memchr(lower, haystack)
    } else {
        memchr2(lower, upper, haystack)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::models::{Chunk, MetaValue};

    use super::*;

    fn stored(chunks: &[Chunk]) -> Chunks {
        Chunks::encode(chunks).unwrap()
    }

    fn chunk(id: &str, content: &str) -> Chunk {
        Chunk {
            id: id.into(),
            doc_id: id.into(),
            index_id: "help-articles".into(),
            record_id: id.into(),
            title: id.into(),
            content: content.into(),
            metadata: BTreeMap::new(),
            asset: None,
        }
    }

    fn filters() -> Filters<'static> {
        Filters::new(None, BTreeMap::new(), None, None).unwrap()
    }

    #[test]
    fn ascii_matcher_anchors_inside_query_without_changing_semantics() {
        let matcher = Matcher::new("support");
        let Matcher::Ascii(ascii) = matcher else {
            panic!("expected ASCII matcher");
        };
        assert!(ascii.anchor_index > 0);

        let cases = [
            ("support article", true),
            ("SUPPORT article", true),
            ("prefix support suffix", true),
            ("p appears before split su pport", false),
            ("sup port is not contiguous", false),
            ("short record", false),
        ];
        for (haystack, expected) in cases {
            assert_eq!(matcher.is_match(haystack), expected, "{haystack}");
            assert_eq!(
                matcher.is_match(haystack),
                haystack.to_lowercase().contains("support"),
                "{haystack}"
            );
        }
    }

    #[test]
    fn matcher_preserves_unicode_fallback_semantics() {
        let matcher = Matcher::new("café");

        assert!(matcher.is_match("CAFÉ verification"));
        assert!(!matcher.is_match("cafe verification"));
    }

    fn cache_entries(index: &Index) -> u64 {
        index
            .result_cache
            .as_ref()
            .map(|cache| {
                cache.run_pending_tasks();
                cache.entry_count()
            })
            .unwrap_or(0)
    }

    #[test]
    fn indexed_search_matches_full_scan() {
        let chunks = stored(&[
            chunk("a", "Profile verification overview"),
            chunk("b", "upload limits"),
            chunk("c", "complete profile verification today"),
        ]);
        let filt = filters();
        let index = Index::build(&chunks);

        let full = search(&chunks, "profile verification", &filt, 10);
        let indexed = search_with_index(&chunks, &index, "profile verification", &filt, 10, None);

        assert_eq!(indexed.total_matches, full.total_matches);
        assert_eq!(
            indexed
                .hits
                .iter()
                .map(|hit| hit.order_key)
                .collect::<Vec<_>>(),
            full.hits
                .iter()
                .map(|hit| hit.order_key)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn indexed_search_preserves_unicode_fallback() {
        let chunks = stored(&[chunk("a", "cafe"), chunk("b", "CAFÉ verification")]);
        let filt = filters();
        let index = Index::build(&chunks);

        let full = search(&chunks, "café", &filt, 10);
        let indexed = search_with_index(&chunks, &index, "café", &filt, 10, None);

        assert_eq!(indexed.total_matches, full.total_matches);
        assert_eq!(indexed.hits[0].order_key, 1);
    }

    #[test]
    fn indexed_search_intersects_candidate_base() {
        let chunks = stored(&[
            chunk("a", "refund policy article"),
            chunk("b", "refund policy offer"),
            chunk("c", "password reset"),
        ]);
        let filt = filters();
        let index = Index::build(&chunks);

        let indexed = search_with_index(&chunks, &index, "refund policy", &filt, 10, Some(&[1]));

        assert_eq!(indexed.total_matches, Some(1));
        assert_eq!(indexed.hits[0].order_key, 1);
    }

    #[test]
    fn indexed_search_still_verifies_exact_substring() {
        let chunks = stored(&[
            chunk("a", "profile verification"),
            chunk("b", "profile support verification"),
        ]);
        let filt = filters();
        let index = Index::build(&chunks);

        let indexed = search_with_index(&chunks, &index, "profile verification", &filt, 10, None);

        assert_eq!(indexed.total_matches, Some(1));
        assert_eq!(indexed.hits[0].order_key, 0);
    }

    #[test]
    fn indexed_search_keeps_filter_contract() {
        let mut article = chunk("a", "refund policy");
        article
            .metadata
            .insert("portal_id".into(), MetaValue::Str("800".into()));
        let mut offer = chunk("b", "refund policy");
        offer
            .metadata
            .insert("portal_id".into(), MetaValue::Str("801".into()));
        let chunks = stored(&[article, offer]);
        let index = Index::build(&chunks);
        let filt = Filters::new(
            None,
            BTreeMap::from([("portal_id".into(), "800".into())]),
            None,
            None,
        )
        .unwrap();

        let indexed = search_with_index(&chunks, &index, "refund policy", &filt, 10, None);

        assert_eq!(indexed.total_matches, Some(1));
        assert_eq!(indexed.hits[0].order_key, 0);
    }

    #[test]
    fn dropped_common_trigrams_fall_back_to_full_scan() {
        let chunks = stored(&[
            chunk("a", "aaa refund"),
            chunk("b", "aaa password"),
            chunk("c", "bbb password"),
        ]);
        let filt = filters();
        let index = Index::build_with_max_posting_len(&chunks, 1);

        let indexed = search_with_index(&chunks, &index, "aaa", &filt, 10, None);

        assert_eq!(indexed.total_matches, Some(2));
        assert_eq!(
            indexed
                .hits
                .iter()
                .map(|hit| hit.order_key)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn result_cache_reuses_unfiltered_indexed_results() {
        let chunks = stored(&[
            chunk("a", "support refund"),
            chunk("b", "support password"),
            chunk("c", "invoice details"),
        ]);
        let filt = filters();
        let mut index = Index::build_with_max_posting_len(&chunks, 1);
        index.result_cache = result_cache_with_capacity(8);

        let first = search_with_index(&chunks, &index, "support", &filt, 10, None);
        let second = search_with_index(&chunks, &index, "support", &filt, 10, None);

        assert_eq!(first.total_matches, Some(2));
        assert_eq!(second.total_matches, Some(2));
        assert_eq!(cache_entries(&index), 1);
    }

    #[test]
    fn result_cache_reuses_scoped_candidate_results() {
        let chunks = stored(&[
            chunk("a", "support refund"),
            chunk("b", "support password"),
            chunk("c", "support invoice"),
        ]);
        let filt = filters();
        let mut index = Index::build_with_max_posting_len(&chunks, 1);
        index.result_cache = result_cache_with_capacity(8);
        let scope = CandidateScope { id: 42, len: 1 };

        let first = search_page_with_index_scoped(
            &chunks,
            &index,
            "support",
            &filt,
            10,
            true,
            Some(CandidateBase {
                values: &[1],
                scope: Some(scope),
                covers_filter: true,
            }),
        );
        let second = search_page_with_index_scoped(
            &chunks,
            &index,
            "support",
            &filt,
            10,
            true,
            Some(CandidateBase {
                values: &[1],
                scope: Some(scope),
                covers_filter: true,
            }),
        );
        let unscoped = search_with_index(&chunks, &index, "support", &filt, 10, None);

        assert_eq!(first.total_matches, Some(1));
        assert_eq!(second.total_matches, Some(1));
        assert_eq!(unscoped.total_matches, Some(3));
        assert_eq!(cache_entries(&index), 2);
    }

    #[test]
    fn trusted_candidate_base_can_cover_filter_checks() {
        let mut chunk = chunk("a", "support refund");
        chunk
            .metadata
            .insert("portal_id".into(), MetaValue::Str("801".into()));
        let chunks = stored(&[chunk]);
        let index = Index::build_with_max_posting_len(&chunks, 1);
        let filt = Filters::new(
            None,
            BTreeMap::from([("portal_id".into(), "800".into())]),
            None,
            None,
        )
        .unwrap();

        let rechecked = search_page_with_index_scoped(
            &chunks,
            &index,
            "support",
            &filt,
            10,
            true,
            Some(CandidateBase {
                values: &[0],
                scope: Some(CandidateScope { id: 1, len: 1 }),
                covers_filter: false,
            }),
        );
        let covered = search_page_with_index_scoped(
            &chunks,
            &index,
            "support",
            &filt,
            10,
            true,
            Some(CandidateBase {
                values: &[0],
                scope: Some(CandidateScope { id: 1, len: 1 }),
                covers_filter: true,
            }),
        );

        assert_eq!(rechecked.total_matches, Some(0));
        assert_eq!(covered.total_matches, Some(1));
        assert_eq!(covered.hits[0].order_key, 0);
    }

    #[test]
    fn arbitrary_candidate_slices_bypass_result_cache() {
        let chunks = stored(&[
            chunk("a", "support refund"),
            chunk("b", "support password"),
            chunk("c", "support invoice"),
        ]);
        let filt = filters();
        let mut index = Index::build_with_max_posting_len(&chunks, 1);
        index.result_cache = result_cache_with_capacity(8);

        let first = search_page_with_index(&chunks, &index, "support", &filt, 10, true, Some(&[1]));
        let second =
            search_page_with_index(&chunks, &index, "support", &filt, 10, true, Some(&[2]));

        assert_eq!(first.total_matches, Some(1));
        assert_eq!(second.total_matches, Some(1));
        assert_eq!(cache_entries(&index), 0);
    }

    #[test]
    fn no_total_search_stops_after_requested_page() {
        let chunks = stored(&[
            chunk("a", "support refund"),
            chunk("b", "support password"),
            chunk("c", "support invoice"),
            chunk("d", "support profile"),
        ]);
        let filt = filters();
        let index = Index::build(&chunks);

        let result = search_page_with_index(&chunks, &index, "support", &filt, 2, false, None);

        assert_eq!(result.total_matches, None);
        assert_eq!(
            result
                .hits
                .iter()
                .map(|hit| hit.order_key)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn result_cache_keys_by_filter_and_fetch_size() {
        let mut article = chunk("a", "support refund");
        article
            .metadata
            .insert("portal_id".into(), MetaValue::Str("800".into()));
        let mut offer = chunk("b", "support password");
        offer
            .metadata
            .insert("portal_id".into(), MetaValue::Str("801".into()));
        let chunks = stored(&[article, offer]);
        let mut index = Index::build_with_max_posting_len(&chunks, 1);
        index.result_cache = result_cache_with_capacity(8);
        let portal_800 = Filters::new(
            None,
            BTreeMap::from([("portal_id".into(), "800".into())]),
            None,
            None,
        )
        .unwrap();
        let portal_801 = Filters::new(
            None,
            BTreeMap::from([("portal_id".into(), "801".into())]),
            None,
            None,
        )
        .unwrap();

        assert_eq!(
            search_with_index(&chunks, &index, "support", &portal_800, 1, None).total_matches,
            Some(1)
        );
        assert_eq!(
            search_with_index(&chunks, &index, "support", &portal_800, 2, None).total_matches,
            Some(1)
        );
        assert_eq!(
            search_with_index(&chunks, &index, "support", &portal_801, 1, None).total_matches,
            Some(1)
        );

        assert_eq!(cache_entries(&index), 3);
    }

    #[test]
    fn absent_indexed_trigrams_short_circuit_to_empty() {
        let chunks = stored(&[chunk("a", "aaa refund"), chunk("b", "aaa password")]);
        let filt = filters();
        let index = Index::build_with_max_posting_len(&chunks, 1);

        let indexed = search_with_index(&chunks, &index, "zzz", &filt, 10, None);

        assert_eq!(indexed.total_matches, Some(0));
        assert!(indexed.hits.is_empty());
    }

    #[test]
    fn indexed_query_intersects_all_available_trigrams() {
        let chunks = stored(&[
            chunk("a", "alpha beta"),
            chunk("b", "alpha gamma"),
            chunk("c", "beta gamma"),
        ]);
        let filt = filters();
        let index = Index::build_with_max_posting_len(&chunks, 10);

        let exact = search_with_index(&chunks, &index, "alpha gamma", &filt, 10, None);
        let page = search_page_with_index(&chunks, &index, "alpha gamma", &filt, 10, false, None);

        assert_eq!(exact.total_matches, Some(1));
        assert_eq!(exact.hits[0].order_key, 1);
        assert_eq!(page.total_matches, None);
        assert_eq!(page.hits[0].order_key, 1);
    }

    #[test]
    fn trigram_intersection_short_circuits_disjoint_phrase() {
        let chunks = stored(&[chunk("a", "alpha support"), chunk("b", "beta help")]);
        let filt = filters();
        let index = Index::build_with_max_posting_len(&chunks, 10);

        let indexed = search_with_index(&chunks, &index, "alpha beta", &filt, 10, None);

        assert_eq!(indexed.total_matches, Some(0));
        assert!(indexed.hits.is_empty());
    }
}
