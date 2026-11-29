//! Okapi BM25 over whitespace+lowercase tokens.
//!
//! Uses k1=1.5, b=0.75, and IDF formula
//! `ln((N - df + 0.5) / (df + 0.5) + 1)`.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::sync::Arc;

use moka::sync::Cache;
use serde::{Deserialize, Serialize};

const K1: f32 = 1.5;
const B: f32 = 0.75;
const SCORE_CACHE_MIN_CANDIDATES: usize = 4096;

pub const DEFAULT_SCORE_CACHE_CAPACITY: usize = 64;
pub const ENV_SCORE_CACHE_CAPACITY: &str = "RAGREP_BM25_SCORE_CACHE_SIZE";
pub const DEFAULT_TOPK_CACHE_CAPACITY: usize = 1024;
pub const ENV_TOPK_CACHE_CAPACITY: &str = "RAGREP_BM25_TOPK_CACHE_SIZE";

type ScoreCache = Cache<Vec<String>, Arc<Vec<f32>>>;
type TopKCache = Cache<TopKKey, Arc<Vec<(usize, f32)>>>;

/// Runtime-local identity for a candidate set whose contents are owned by the
/// loaded generation. Callers must only pass this when the same `(id, len)`
/// identifies the same candidate indices for the lifetime of this BM25 index.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct CandidateScope {
    pub id: u64,
    pub len: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Bm25 {
    /// Doc length (token count) per document.
    doc_lens: Vec<u32>,
    /// Average doc length.
    avg_doc_len: f32,
    /// term -> Vec<(doc_idx, term_freq_in_doc)>
    postings: HashMap<String, Vec<(u32, u32)>>,
    /// term -> idf
    idf: HashMap<String, f32>,
    /// Total number of docs.
    n_docs: u32,
    /// Full score vectors keyed by the query's token stream. Each value has
    /// `n_docs` floats, so this cache is intentionally much smaller than the
    /// embedding query cache.
    #[serde(skip, default = "score_cache_from_env")]
    score_cache: Option<ScoreCache>,
    /// Top-k BM25 result lists keyed by query tokens and requested depth.
    /// Values are tiny compared with full score vectors and remove repeated
    /// scans over cached score vectors on hot unrestricted hybrid queries.
    #[serde(skip, default = "topk_cache_from_env")]
    topk_cache: Option<TopKCache>,
}

impl fmt::Debug for Bm25 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bm25")
            .field("doc_lens", &self.doc_lens.len())
            .field("avg_doc_len", &self.avg_doc_len)
            .field("postings", &self.postings.len())
            .field("idf", &self.idf.len())
            .field("n_docs", &self.n_docs)
            .field("score_cache", &self.score_cache.is_some())
            .field("topk_cache", &self.topk_cache.is_some())
            .finish()
    }
}

fn score_cache_from_env() -> Option<ScoreCache> {
    let capacity = std::env::var(ENV_SCORE_CACHE_CAPACITY)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_SCORE_CACHE_CAPACITY);
    score_cache_with_capacity(capacity)
}

fn score_cache_with_capacity(capacity: usize) -> Option<ScoreCache> {
    (capacity > 0).then(|| Cache::builder().max_capacity(capacity as u64).build())
}

fn topk_cache_from_env() -> Option<TopKCache> {
    let capacity = std::env::var(ENV_TOPK_CACHE_CAPACITY)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_TOPK_CACHE_CAPACITY);
    topk_cache_with_capacity(capacity)
}

fn topk_cache_with_capacity(capacity: usize) -> Option<TopKCache> {
    (capacity > 0).then(|| Cache::builder().max_capacity(capacity as u64).build())
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct TopKKey {
    terms: Vec<String>,
    top_k: usize,
    candidate_scope: Option<CandidateScope>,
}

impl Bm25 {
    pub fn build<I, S>(docs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut doc_lens: Vec<u32> = Vec::new();
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();

        for (i, doc) in docs.into_iter().enumerate() {
            let tokens = tokenize(doc.as_ref());
            doc_lens.push(tokens.len() as u32);

            let mut tf: HashMap<String, u32> = HashMap::new();
            for tok in tokens {
                *tf.entry(tok).or_insert(0) += 1;
            }
            for (term, count) in tf {
                postings.entry(term).or_default().push((i as u32, count));
            }
        }

        let n_docs = doc_lens.len() as u32;
        let avg_doc_len = if n_docs == 0 {
            0.0
        } else {
            doc_lens.iter().map(|&l| l as f32).sum::<f32>() / n_docs as f32
        };

        let idf: HashMap<String, f32> = postings
            .iter()
            .map(|(term, plist)| {
                let df = plist.len() as f32;
                let v = ((n_docs as f32 - df + 0.5) / (df + 0.5) + 1.0).ln();
                (term.clone(), v)
            })
            .collect();

        Self {
            doc_lens,
            avg_doc_len,
            postings,
            idf,
            n_docs,
            score_cache: score_cache_from_env(),
            topk_cache: topk_cache_from_env(),
        }
    }

    pub fn n_docs(&self) -> usize {
        self.n_docs as usize
    }

    pub fn topk_cache_enabled(&self) -> bool {
        self.topk_cache.is_some()
    }

    /// Score every document against the query. Returns a Vec of length `n_docs`
    /// where index i is the score for doc i. Mirrors `BM25Okapi.get_scores`.
    pub fn scores(&self, query: &str) -> Vec<f32> {
        self.scores_shared(query).as_ref().clone()
    }

    pub fn scores_shared(&self, query: &str) -> Arc<Vec<f32>> {
        let terms = tokenize(query);
        self.scores_terms_cached(&terms)
    }

    pub fn top_scores_shared(&self, query: &str, top_k: usize) -> Arc<Vec<(usize, f32)>> {
        let terms = tokenize(query);
        if top_k == 0 || terms.is_empty() {
            return Arc::new(Vec::new());
        }
        let Some(cache) = &self.topk_cache else {
            let scores = self.scores_terms_cached(&terms);
            return Arc::new(top_k_from_scores(&scores, top_k));
        };
        let key = TopKKey {
            terms,
            top_k,
            candidate_scope: None,
        };
        cache.get_with(key.clone(), || {
            let scores = self.scores_terms_cached(&key.terms);
            Arc::new(top_k_from_scores(&scores, top_k))
        })
    }

    fn scores_terms_cached(&self, terms: &[String]) -> Arc<Vec<f32>> {
        if terms.is_empty() {
            return Arc::new(self.scores_terms(terms));
        }
        let Some(cache) = &self.score_cache else {
            return Arc::new(self.scores_terms(terms));
        };
        let key = terms.to_vec();
        cache.get_with(key.clone(), || Arc::new(self.scores_terms(&key)))
    }

    fn scores_terms(&self, terms: &[String]) -> Vec<f32> {
        let mut scores = vec![0.0f32; self.n_docs as usize];
        if self.n_docs == 0 {
            return scores;
        }
        for term in terms {
            let Some(idf) = self.idf.get(term.as_str()) else {
                continue;
            };
            let Some(plist) = self.postings.get(term.as_str()) else {
                continue;
            };
            for &(doc_idx, tf) in plist {
                let tf = tf as f32;
                let dl = self.doc_lens[doc_idx as usize] as f32;
                let denom = tf + K1 * (1.0 - B + B * dl / self.avg_doc_len);
                scores[doc_idx as usize] += idf * (tf * (K1 + 1.0)) / denom;
            }
        }
        scores
    }

    /// Score only known-eligible document indices. Returns positive-scoring
    /// `(doc_idx, score)` pairs; callers own top-k selection and ordering.
    pub fn scores_candidates(&self, query: &str, candidates: &[usize]) -> Vec<(usize, f32)> {
        if self.n_docs == 0 || candidates.is_empty() {
            return Vec::new();
        }
        let terms = tokenize(query);
        let candidates = sorted_unique_candidates(candidates, self.n_docs as usize);
        if candidates.is_empty() {
            return Vec::new();
        }
        if self.score_cache.is_some() && candidates.len() >= SCORE_CACHE_MIN_CANDIDATES {
            return scores_from_candidates(&self.scores_terms_cached(&terms), &candidates);
        }
        self.scores_candidates_terms(&terms, &candidates)
    }

    /// Score known-eligible document indices and return only the top-k hits.
    /// This keeps filtered search from materializing every positive-scoring
    /// candidate when the caller only needs a bounded retrieval window.
    pub fn top_scores_candidates(
        &self,
        query: &str,
        candidates: &[usize],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        self.top_scores_candidates_cached(query, candidates, top_k, None)
    }

    /// Score known-eligible document indices and return only the top-k hits.
    /// When `candidate_scope` is supplied, it must identify the candidate
    /// contents for the lifetime of this BM25 generation; the cache key does
    /// not hash the full candidate vector on the hot path.
    pub fn top_scores_candidates_cached(
        &self,
        query: &str,
        candidates: &[usize],
        top_k: usize,
        candidate_scope: Option<CandidateScope>,
    ) -> Vec<(usize, f32)> {
        if self.n_docs == 0 || candidates.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let terms = tokenize(query);
        if terms.is_empty() {
            return Vec::new();
        }
        if let (Some(cache), Some(candidate_scope)) = (&self.topk_cache, candidate_scope) {
            let key = TopKKey {
                terms,
                top_k,
                candidate_scope: Some(candidate_scope),
            };
            return cache
                .get_with(key.clone(), || {
                    let candidates = sorted_unique_candidates(candidates, self.n_docs as usize);
                    if candidates.is_empty() {
                        return Arc::new(Vec::new());
                    }
                    Arc::new(self.compute_top_scores_candidates(&key.terms, &candidates, top_k))
                })
                .as_ref()
                .clone();
        }
        let candidates = sorted_unique_candidates(candidates, self.n_docs as usize);
        if candidates.is_empty() {
            return Vec::new();
        }
        self.compute_top_scores_candidates(&terms, &candidates, top_k)
    }

    fn compute_top_scores_candidates(
        &self,
        terms: &[String],
        candidates: &[usize],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        if self.score_cache.is_some() && candidates.len() >= SCORE_CACHE_MIN_CANDIDATES {
            return top_k_from_candidate_scores(
                &self.scores_terms_cached(terms),
                candidates,
                top_k,
            );
        }
        self.top_scores_candidates_terms(terms, candidates, top_k)
    }

    fn top_scores_candidates_terms(
        &self,
        terms: &[String],
        candidates: &[usize],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        top_k_from_iter(self.scores_candidates_terms(terms, candidates), top_k)
    }

    fn scores_candidates_terms(&self, terms: &[String], candidates: &[usize]) -> Vec<(usize, f32)> {
        if candidates.len() >= SCORE_CACHE_MIN_CANDIDATES {
            return self.scores_candidates_terms_touched(terms, candidates);
        }
        let mut scores: HashMap<usize, f32> = HashMap::new();
        for term in terms {
            let Some(idf) = self.idf.get(term.as_str()) else {
                continue;
            };
            let Some(plist) = self.postings.get(term.as_str()) else {
                continue;
            };
            let mut candidate_i = 0;
            let mut posting_i = 0;
            while candidate_i < candidates.len() && posting_i < plist.len() {
                let candidate = candidates[candidate_i];
                let doc_idx = plist[posting_i].0 as usize;
                match doc_idx.cmp(&candidate) {
                    std::cmp::Ordering::Less => {
                        posting_i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        candidate_i += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        *scores.entry(doc_idx).or_insert(0.0) +=
                            self.score_term(doc_idx, plist[posting_i].1, *idf);
                        candidate_i += 1;
                        posting_i += 1;
                    }
                }
            }
        }
        scores
            .into_iter()
            .filter(|(_, score)| *score > 0.0)
            .collect()
    }

    fn scores_candidates_terms_touched(
        &self,
        terms: &[String],
        candidates: &[usize],
    ) -> Vec<(usize, f32)> {
        let mut scores = vec![0.0f32; self.n_docs as usize];
        let mut touched = Vec::new();
        for term in terms {
            let Some(idf) = self.idf.get(term.as_str()) else {
                continue;
            };
            let Some(plist) = self.postings.get(term.as_str()) else {
                continue;
            };
            let mut candidate_i = 0;
            let mut posting_i = 0;
            while candidate_i < candidates.len() && posting_i < plist.len() {
                let candidate = candidates[candidate_i];
                let doc_idx = plist[posting_i].0 as usize;
                match doc_idx.cmp(&candidate) {
                    std::cmp::Ordering::Less => posting_i += 1,
                    std::cmp::Ordering::Greater => candidate_i += 1,
                    std::cmp::Ordering::Equal => {
                        if scores[doc_idx] == 0.0 {
                            touched.push(doc_idx);
                        }
                        scores[doc_idx] += self.score_term(doc_idx, plist[posting_i].1, *idf);
                        candidate_i += 1;
                        posting_i += 1;
                    }
                }
            }
        }
        touched
            .into_iter()
            .filter_map(|idx| {
                let score = scores[idx];
                (score > 0.0).then_some((idx, score))
            })
            .collect()
    }

    fn score_term(&self, doc_idx: usize, tf: u32, idf: f32) -> f32 {
        let tf = tf as f32;
        let dl = self.doc_lens[doc_idx] as f32;
        let denom = tf + K1 * (1.0 - B + B * dl / self.avg_doc_len);
        idf * (tf * (K1 + 1.0)) / denom
    }

    #[cfg(test)]
    fn with_score_cache_capacity(mut self, capacity: usize) -> Self {
        self.score_cache = score_cache_with_capacity(capacity);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_topk_cache_capacity(mut self, capacity: usize) -> Self {
        self.topk_cache = topk_cache_with_capacity(capacity);
        self
    }

    #[cfg(test)]
    pub(crate) fn topk_cache_entries(&self) -> u64 {
        self.topk_cache
            .as_ref()
            .map(|cache| {
                cache.run_pending_tasks();
                cache.entry_count()
            })
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TopScored {
    idx: usize,
    score: f32,
}

impl Eq for TopScored {}

impl Ord for TopScored {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for TopScored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn top_k_from_scores(scores: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    top_k_from_iter(
        scores
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, score)| *score > 0.0),
        top_k,
    )
}

fn top_k_from_candidate_scores(
    scores: &[f32],
    candidates: &[usize],
    top_k: usize,
) -> Vec<(usize, f32)> {
    top_k_from_iter(
        candidates.iter().copied().filter_map(|idx| {
            scores
                .get(idx)
                .copied()
                .filter(|score| *score > 0.0)
                .map(|score| (idx, score))
        }),
        top_k,
    )
}

fn top_k_from_iter(
    items: impl IntoIterator<Item = (usize, f32)>,
    top_k: usize,
) -> Vec<(usize, f32)> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut heap = BinaryHeap::with_capacity(top_k);
    for (idx, score) in items {
        if score <= 0.0 {
            continue;
        }
        let scored = TopScored { idx, score };
        if heap.len() < top_k {
            heap.push(scored);
        } else if heap.peek().is_some_and(|worst| scored < *worst) {
            heap.pop();
            heap.push(scored);
        }
    }
    let mut hits: Vec<(usize, f32)> = heap
        .into_vec()
        .into_iter()
        .map(|scored| (scored.idx, scored.score))
        .collect();
    hits.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    hits
}

fn sorted_unique_candidates(candidates: &[usize], n_docs: usize) -> Cow<'_, [usize]> {
    if candidates_are_sorted_unique_and_valid(candidates, n_docs) {
        return Cow::Borrowed(candidates);
    }

    let mut owned: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|idx| *idx < n_docs)
        .collect();
    owned.sort_unstable();
    owned.dedup();
    Cow::Owned(owned)
}

fn candidates_are_sorted_unique_and_valid(candidates: &[usize], n_docs: usize) -> bool {
    let mut previous = None;
    for &idx in candidates {
        if idx >= n_docs {
            return false;
        }
        if let Some(previous) = previous {
            if idx <= previous {
                return false;
            }
        }
        previous = Some(idx);
    }
    true
}

fn scores_from_candidates(scores: &[f32], candidates: &[usize]) -> Vec<(usize, f32)> {
    candidates
        .iter()
        .copied()
        .filter_map(|idx| {
            scores
                .get(idx)
                .copied()
                .filter(|score| *score > 0.0)
                .map(|score| (idx, score))
        })
        .collect()
}

pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split_whitespace()
        .map(|s| s.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_match_python_reference() {
        // 3 docs, the same as a rank_bm25 example
        let docs = ["the cat sat", "the dog ran", "cats and dogs"];
        let bm = Bm25::build(docs);
        let s = bm.scores("cat");
        // doc 0 contains "cat", others don't → only s[0] > 0
        assert!(s[0] > 0.0);
        assert_eq!(s[1], 0.0);
        assert_eq!(s[2], 0.0);
    }

    #[test]
    fn empty_query_zero_scores() {
        let bm = Bm25::build(["a b c", "d e f"]);
        let s = bm.scores("");
        assert_eq!(s, vec![0.0, 0.0]);
    }

    #[test]
    fn unknown_term_zero_scores() {
        let bm = Bm25::build(["a b c", "d e f"]);
        let s = bm.scores("zzz");
        assert_eq!(s, vec![0.0, 0.0]);
    }

    #[test]
    fn candidate_scores_match_full_scores_for_subset() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]);
        let full = bm.scores("cat dog");
        let mut subset = bm.scores_candidates("cat dog", &[0, 2]);
        subset.sort_by_key(|(idx, _)| *idx);
        let expected: Vec<(usize, f32)> = [0usize, 2]
            .into_iter()
            .filter_map(|idx| (full[idx] > 0.0).then_some((idx, full[idx])))
            .collect();
        assert_eq!(subset, expected);
    }

    #[test]
    fn candidate_scores_dedup_and_ignore_invalid_indices() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]);
        let full = bm.scores("cat dog");
        let mut subset = bm.scores_candidates("cat dog", &[99, 2, 0, 2]);
        subset.sort_by_key(|(idx, _)| *idx);
        let expected: Vec<(usize, f32)> = [0usize, 2]
            .into_iter()
            .filter_map(|idx| (full[idx] > 0.0).then_some((idx, full[idx])))
            .collect();
        assert_eq!(subset, expected);
    }

    #[test]
    fn top_candidate_scores_match_candidate_scores_ordering() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog", "cat cat"]);
        let mut expected = bm.scores_candidates("cat dog", &[3, 2, 0, 99, 2]);
        expected.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        expected.truncate(2);

        assert_eq!(
            bm.top_scores_candidates("cat dog", &[3, 2, 0, 99, 2], 2),
            expected
        );
    }

    #[test]
    fn score_cache_keys_by_token_stream() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]).with_score_cache_capacity(8);

        assert_eq!(bm.scores("Cat  dog"), bm.scores("cat dog"));
        let cache = bm.score_cache.as_ref().expect("cache enabled");
        cache.run_pending_tasks();
        assert_eq!(cache.entry_count(), 1);
    }

    #[test]
    fn zero_score_cache_capacity_disables_cache() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]).with_score_cache_capacity(0);

        assert_eq!(bm.scores("cat"), bm.scores("cat"));
        assert!(bm.score_cache.is_none());
    }

    #[test]
    fn top_scores_match_full_scores_ordering() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]);
        let top = bm.top_scores_shared("cat dog", 2);
        let full = bm.scores("cat dog");
        let mut expected: Vec<(usize, f32)> = full
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, score)| *score > 0.0)
            .collect();
        expected.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        expected.truncate(2);

        assert_eq!(top.as_ref(), &expected);
    }

    #[test]
    fn top_scores_without_caches_match_full_scores_ordering() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog", "cat cat"])
            .with_score_cache_capacity(0)
            .with_topk_cache_capacity(0);
        let top = bm.top_scores_shared("cat dog", 3);
        let full = bm.scores("cat dog");
        let mut expected: Vec<(usize, f32)> = full
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, score)| *score > 0.0)
            .collect();
        expected.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        expected.truncate(3);

        assert_eq!(top.as_ref(), &expected);
    }

    #[test]
    fn large_candidate_scores_without_cache_match_full_scores() {
        let docs: Vec<String> = (0..5000)
            .map(|idx| {
                if idx % 2 == 0 {
                    format!("cat topic {idx}")
                } else {
                    format!("dog topic {idx}")
                }
            })
            .collect();
        let bm = Bm25::build(&docs).with_score_cache_capacity(0);
        let full = bm.scores("cat dog");
        let candidates: Vec<usize> = (0..5000).step_by(3).collect();
        let mut actual = bm.scores_candidates("cat dog", &candidates);
        actual.sort_by_key(|(idx, _)| *idx);
        let expected: Vec<(usize, f32)> = candidates
            .into_iter()
            .filter_map(|idx| (full[idx] > 0.0).then_some((idx, full[idx])))
            .collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn top_score_cache_keys_by_token_stream_and_top_k() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]).with_topk_cache_capacity(8);

        assert_eq!(
            bm.top_scores_shared("Cat  dog", 2),
            bm.top_scores_shared("cat dog", 2)
        );
        assert_eq!(bm.topk_cache_entries(), 1);

        let _ = bm.top_scores_shared("cat dog", 1);
        assert_eq!(bm.topk_cache_entries(), 2);
    }

    #[test]
    fn top_score_cache_keys_candidate_scopes_separately() {
        let bm =
            Bm25::build(["cat sat", "dog ran", "cat dog", "dog dog"]).with_topk_cache_capacity(8);
        let cats = CandidateScope { id: 10, len: 2 };
        let dogs = CandidateScope { id: 11, len: 2 };

        assert_eq!(
            bm.top_scores_candidates_cached("cat dog", &[0, 2], 2, Some(cats)),
            bm.top_scores_candidates("cat dog", &[0, 2], 2)
        );
        assert_eq!(bm.topk_cache_entries(), 1);

        let _ = bm.top_scores_candidates_cached("cat dog", &[0, 2], 2, Some(cats));
        assert_eq!(bm.topk_cache_entries(), 1);

        assert_eq!(
            bm.top_scores_candidates_cached("cat dog", &[1, 3], 2, Some(dogs)),
            bm.top_scores_candidates("cat dog", &[1, 3], 2)
        );
        assert_eq!(bm.topk_cache_entries(), 2);
    }

    #[test]
    fn top_score_cache_hit_trusts_candidate_scope_identity() {
        let bm =
            Bm25::build(["cat sat", "dog ran", "cat dog", "dog dog"]).with_topk_cache_capacity(8);
        let cats = CandidateScope { id: 10, len: 2 };
        let first = bm.top_scores_candidates_cached("cat dog", &[0, 2], 2, Some(cats));

        assert_eq!(
            bm.top_scores_candidates_cached("cat dog", &[1, 3], 2, Some(cats)),
            first
        );
        assert_ne!(bm.top_scores_candidates("cat dog", &[1, 3], 2), first);
    }

    #[test]
    fn zero_top_score_cache_capacity_disables_cache() {
        let bm = Bm25::build(["cat sat", "dog ran", "cat dog"]).with_topk_cache_capacity(0);

        assert_eq!(
            bm.top_scores_shared("cat", 2),
            bm.top_scores_shared("cat", 2)
        );
        assert!(bm.topk_cache.is_none());
    }
}
