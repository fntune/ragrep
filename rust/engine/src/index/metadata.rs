use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use moka::sync::Cache;

use crate::config::IndexConfig;
use crate::index::chunks::Chunks;
use crate::query::filters::{self, Term, ValueKey};

type MutableBuckets = BTreeMap<String, BTreeMap<String, BTreeMap<ValueKey, Vec<usize>>>>;
type Buckets = BTreeMap<String, BTreeMap<String, BTreeMap<ValueKey, Arc<Vec<usize>>>>>;
type CandidateCache = Cache<CandidateKey, Candidates>;

pub const DEFAULT_CANDIDATE_CACHE_CAPACITY: usize = 64;
pub const ENV_CANDIDATE_CACHE_CAPACITY: &str = "RAGREP_METADATA_CANDIDATE_CACHE_SIZE";

#[derive(Default)]
pub struct Index {
    keys_by_index: BTreeMap<String, BTreeSet<String>>,
    scan_keys_by_index: BTreeMap<String, BTreeSet<String>>,
    buckets: Buckets,
    candidate_cache: Option<CandidateCache>,
}

impl fmt::Debug for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Index")
            .field("keys_by_index", &self.keys_by_index)
            .field("scan_keys_by_index", &self.scan_keys_by_index)
            .field("buckets", &self.buckets.len())
            .field("candidate_cache", &self.candidate_cache.is_some())
            .finish()
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct CandidateKey {
    explicit_index: Option<String>,
    allowed_indexes: Vec<String>,
    terms: Vec<Term>,
}

impl CandidateKey {
    fn new(
        explicit_index: Option<&str>,
        allowed_indexes: Option<&[String]>,
        terms: &[Term],
    ) -> Self {
        let mut allowed_indexes = allowed_indexes.map_or_else(Vec::new, <[_]>::to_vec);
        allowed_indexes.sort();
        let mut terms = terms.to_vec();
        terms.sort();
        terms.dedup();
        Self {
            explicit_index: explicit_index.map(str::to_string),
            allowed_indexes,
            terms,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Candidates {
    pub values: Arc<Vec<usize>>,
    pub id: u64,
}

impl Candidates {
    fn new(key: &CandidateKey, values: Arc<Vec<usize>>) -> Self {
        Self {
            values,
            id: candidate_id(key),
        }
    }
}

fn candidate_id(key: &CandidateKey) -> u64 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

fn candidate_cache_from_env() -> Option<CandidateCache> {
    let capacity = std::env::var(ENV_CANDIDATE_CACHE_CAPACITY)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CANDIDATE_CACHE_CAPACITY);
    candidate_cache_with_capacity(capacity)
}

fn candidate_cache_with_capacity(capacity: usize) -> Option<CandidateCache> {
    (capacity > 0).then(|| Cache::builder().max_capacity(capacity as u64).build())
}

impl Index {
    pub fn build(config: &[IndexConfig], chunks: &Chunks) -> Self {
        let mut keys_by_index = config
            .iter()
            .map(|index| {
                (
                    index.id.clone(),
                    index
                        .metadata_indexes
                        .iter()
                        .cloned()
                        .collect::<BTreeSet<_>>(),
                )
            })
            .collect::<BTreeMap<_, _>>();

        let mut buckets: MutableBuckets = BTreeMap::new();
        let mut scan_keys_by_index = BTreeMap::<String, BTreeSet<String>>::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            let index_keys = keys_by_index.entry(chunk.index_id.to_string()).or_default();
            for key in index_keys.iter() {
                let Some(value) = chunk.metadata.get(key) else {
                    continue;
                };
                let Some(value_key) = filters::index_value_key(value) else {
                    scan_keys_by_index
                        .entry(chunk.index_id.to_string())
                        .or_default()
                        .insert(key.clone());
                    continue;
                };
                buckets
                    .entry(chunk.index_id.to_string())
                    .or_default()
                    .entry(key.clone())
                    .or_default()
                    .entry(value_key)
                    .or_default()
                    .push(idx);
            }
        }
        let buckets = buckets
            .into_iter()
            .map(|(index_id, keys)| {
                let keys = keys
                    .into_iter()
                    .map(|(key, values)| {
                        let values = values
                            .into_iter()
                            .map(|(value, candidates)| (value, Arc::new(candidates)))
                            .collect();
                        (key, values)
                    })
                    .collect();
                (index_id, keys)
            })
            .collect();

        Self {
            keys_by_index,
            scan_keys_by_index,
            buckets,
            candidate_cache: candidate_cache_from_env(),
        }
    }

    pub fn candidates(
        &self,
        explicit_index: Option<&str>,
        allowed_indexes: Option<&[String]>,
        terms: &[Term],
    ) -> Option<Candidates> {
        if terms.is_empty() {
            return None;
        }
        let key = CandidateKey::new(explicit_index, allowed_indexes, terms);
        if let Some(cache) = &self.candidate_cache {
            if let Some(cached) = cache.get(&key) {
                return Some(cached);
            }
            let computed = self
                .compute_candidates(
                    key.explicit_index.as_deref(),
                    non_empty_slice(&key.allowed_indexes),
                    &key.terms,
                )
                .map(|values| Candidates::new(&key, values))?;
            cache.insert(key, computed.clone());
            return Some(computed);
        }
        self.compute_candidates(explicit_index, allowed_indexes, &key.terms)
            .map(|values| Candidates::new(&key, values))
    }

    fn compute_candidates(
        &self,
        explicit_index: Option<&str>,
        allowed_indexes: Option<&[String]>,
        terms: &[Term],
    ) -> Option<Arc<Vec<usize>>> {
        let targets = self.target_indexes(explicit_index, allowed_indexes)?;
        let mut candidates: Option<Arc<Vec<usize>>> = None;
        for index_id in targets {
            let declared = self.keys_by_index.get(index_id)?;
            if terms.iter().any(|term| !declared.contains(&term.key)) {
                return None;
            }
            if let Some(scan_keys) = self.scan_keys_by_index.get(index_id) {
                if terms.iter().any(|term| scan_keys.contains(&term.key)) {
                    return None;
                }
            }

            let mut index_candidates: Option<Arc<Vec<usize>>> = None;
            for term in terms {
                let key_candidates = self.bucket_candidates(index_id, term);
                index_candidates = Some(match index_candidates {
                    Some(previous) => Arc::new(intersect_sorted(&previous, &key_candidates)),
                    None => key_candidates,
                });
                if index_candidates
                    .as_ref()
                    .is_some_and(|values| values.is_empty())
                {
                    break;
                }
            }
            let index_candidates = index_candidates.unwrap_or_else(|| Arc::new(Vec::new()));
            candidates = Some(match candidates {
                Some(previous) => Arc::new(union_sorted(&previous, &index_candidates)),
                None => index_candidates,
            });
        }
        Some(candidates.unwrap_or_else(|| Arc::new(Vec::new())))
    }

    #[cfg(test)]
    fn with_candidate_cache_capacity(mut self, capacity: usize) -> Self {
        self.candidate_cache = candidate_cache_with_capacity(capacity);
        self
    }

    fn target_indexes<'a>(
        &'a self,
        explicit_index: Option<&'a str>,
        allowed_indexes: Option<&'a [String]>,
    ) -> Option<Vec<&'a str>> {
        if let Some(index_id) = explicit_index {
            return Some(vec![index_id]);
        }
        if let Some(allowed) = allowed_indexes {
            if !allowed.is_empty() {
                return Some(allowed.iter().map(String::as_str).collect());
            }
        }
        if self.keys_by_index.is_empty() {
            return None;
        }
        Some(self.keys_by_index.keys().map(String::as_str).collect())
    }

    fn bucket_candidates(&self, index_id: &str, term: &Term) -> Arc<Vec<usize>> {
        let Some(values) = self
            .buckets
            .get(index_id)
            .and_then(|keys| keys.get(&term.key))
        else {
            return Arc::new(Vec::new());
        };

        let mut candidates: Option<Arc<Vec<usize>>> = None;
        for value_key in &term.values {
            if let Some(indexed) = values.get(value_key) {
                candidates = Some(match candidates {
                    Some(previous) => Arc::new(union_sorted(&previous, indexed)),
                    None => Arc::clone(indexed),
                });
            }
        }
        candidates.unwrap_or_else(|| Arc::new(Vec::new()))
    }
}

fn non_empty_slice(values: &[String]) -> Option<&[String]> {
    (!values.is_empty()).then_some(values)
}

fn union_sorted(left: &[usize], right: &[usize]) -> Vec<usize> {
    if left.is_empty() {
        return right.to_vec();
    }
    if right.is_empty() {
        return left.to_vec();
    }
    if left[left.len() - 1] < right[0] {
        let mut out = Vec::with_capacity(left.len() + right.len());
        out.extend_from_slice(left);
        out.extend_from_slice(right);
        return out;
    }
    if right[right.len() - 1] < left[0] {
        let mut out = Vec::with_capacity(left.len() + right.len());
        out.extend_from_slice(right);
        out.extend_from_slice(left);
        return out;
    }

    let mut out = Vec::with_capacity(left.len() + right.len());
    let mut left_i = 0;
    let mut right_i = 0;
    while left_i < left.len() && right_i < right.len() {
        match left[left_i].cmp(&right[right_i]) {
            std::cmp::Ordering::Less => {
                out.push(left[left_i]);
                left_i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(right[right_i]);
                right_i += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(left[left_i]);
                left_i += 1;
                right_i += 1;
            }
        }
    }
    out.extend_from_slice(&left[left_i..]);
    out.extend_from_slice(&right[right_i..]);
    out
}

fn intersect_sorted(left: &[usize], right: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(left.len().min(right.len()));
    let mut left_i = 0;
    let mut right_i = 0;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Chunk, MetaValue};

    fn build(config: &[IndexConfig], chunks: &[Chunk]) -> Index {
        Index::build(config, &Chunks::encode(chunks).unwrap())
    }

    fn config(id: &str, keys: &[&str]) -> IndexConfig {
        IndexConfig {
            id: id.to_string(),
            connector: "freshdesk".to_string(),
            metadata_indexes: keys.iter().map(|key| (*key).to_string()).collect(),
        }
    }

    fn chunk(index_id: &str, pairs: &[(&str, MetaValue)]) -> Chunk {
        Chunk {
            id: format!("{index_id}:{}", pairs.len()),
            doc_id: "doc".to_string(),
            content: "content".to_string(),
            title: "title".to_string(),
            index_id: index_id.to_string(),
            record_id: "record".to_string(),
            metadata: pairs
                .iter()
                .map(|(key, value)| ((*key).to_string(), value.clone()))
                .collect(),
            asset: None,
        }
    }

    fn filters(pairs: &[(&str, &str)]) -> Vec<Term> {
        pairs
            .iter()
            .map(|(key, value)| Term::parsed(key, value))
            .collect()
    }

    fn assert_candidates_eq(actual: Option<Candidates>, expected: &[usize]) {
        assert_eq!(
            actual
                .as_ref()
                .map(|candidates| candidates.values.as_slice()),
            Some(expected),
            "candidates mismatch"
        );
    }

    #[test]
    fn indexes_declared_keys_only_and_intersects_filters() {
        let index = build(
            &[config("help-articles", &["portal_id", "status"])],
            &[
                chunk(
                    "help-articles",
                    &[
                        ("portal_id", MetaValue::Str("800".into())),
                        ("status", MetaValue::Int(2)),
                    ],
                ),
                chunk(
                    "help-articles",
                    &[
                        ("portal_id", MetaValue::Str("801".into())),
                        ("status", MetaValue::Int(2)),
                    ],
                ),
                chunk(
                    "help-articles",
                    &[
                        ("portal_id", MetaValue::Str("800".into())),
                        ("status", MetaValue::Int(3)),
                    ],
                ),
            ],
        );

        assert_candidates_eq(
            index.candidates(
                Some("help-articles"),
                None,
                &filters(&[("portal_id", "800"), ("status", "2")]),
            ),
            &[0],
        );
        assert!(index
            .candidates(
                Some("help-articles"),
                None,
                &filters(&[("folder_id", "support")]),
            )
            .is_none(),);
    }

    #[test]
    fn unscoped_candidate_union_stays_sorted_across_interleaved_indexes() {
        let index = build(
            &[
                config("help-articles", &["portal_id"]),
                config("help-offers", &["portal_id"]),
            ],
            &[
                chunk(
                    "help-articles",
                    &[("portal_id", MetaValue::Str("800".into()))],
                ),
                chunk(
                    "help-offers",
                    &[("portal_id", MetaValue::Str("800".into()))],
                ),
                chunk(
                    "help-articles",
                    &[("portal_id", MetaValue::Str("800".into()))],
                ),
            ],
        );

        assert_candidates_eq(
            index.candidates(None, None, &filters(&[("portal_id", "800")])),
            &[0, 1, 2],
        );
    }

    #[test]
    fn candidate_cache_reuses_repeated_filter_results() {
        let index = build(
            &[config("help-articles", &["portal_id"])],
            &[
                chunk(
                    "help-articles",
                    &[("portal_id", MetaValue::Str("800".into()))],
                ),
                chunk(
                    "help-articles",
                    &[("portal_id", MetaValue::Str("801".into()))],
                ),
            ],
        )
        .with_candidate_cache_capacity(8);
        let filter = filters(&[("portal_id", "800")]);

        let first = index
            .candidates(Some("help-articles"), None, &filter)
            .unwrap();
        let second = index
            .candidates(Some("help-articles"), None, &filter)
            .unwrap();

        assert_eq!(first.values.as_slice(), &[0]);
        assert!(Arc::ptr_eq(&first.values, &second.values));
        assert_eq!(first.id, second.id);
    }

    #[test]
    fn zero_candidate_cache_capacity_still_returns_stable_candidates() {
        let index = build(
            &[config("help-articles", &["portal_id"])],
            &[chunk(
                "help-articles",
                &[("portal_id", MetaValue::Str("800".into()))],
            )],
        )
        .with_candidate_cache_capacity(0);
        let filter = filters(&[("portal_id", "800")]);

        let first = index
            .candidates(Some("help-articles"), None, &filter)
            .unwrap();
        let second = index
            .candidates(Some("help-articles"), None, &filter)
            .unwrap();

        assert_eq!(first.values.as_slice(), &[0]);
        assert_eq!(second.values.as_slice(), &[0]);
        assert_eq!(first.id, second.id);
    }

    #[test]
    fn string_lookup_is_case_insensitive_and_int_lookup_is_exact() {
        let index = build(
            &[config("help-articles", &["portal_id", "status"])],
            &[
                chunk(
                    "help-articles",
                    &[
                        ("portal_id", MetaValue::Str("AbC".into())),
                        ("status", MetaValue::Int(2)),
                    ],
                ),
                chunk("help-articles", &[("status", MetaValue::Int(20))]),
                chunk("help-articles", &[("status", MetaValue::Int(12))]),
            ],
        );

        assert_candidates_eq(
            index.candidates(
                Some("help-articles"),
                None,
                &filters(&[("portal_id", "abc")]),
            ),
            &[0],
        );
        assert_candidates_eq(
            index.candidates(Some("help-articles"), None, &filters(&[("status", "2")])),
            &[0],
        );
    }

    #[test]
    fn unscoped_queries_require_all_target_indexes_to_declare_filter_keys() {
        let index = build(
            &[
                config("help-articles", &["portal_id"]),
                config("help-videos", &[]),
            ],
            &[
                chunk(
                    "help-articles",
                    &[("portal_id", MetaValue::Str("800".into()))],
                ),
                chunk(
                    "help-videos",
                    &[("portal_id", MetaValue::Str("800".into()))],
                ),
            ],
        );

        assert!(index
            .candidates(None, None, &filters(&[("portal_id", "800")]))
            .is_none());
        assert_candidates_eq(
            index.candidates(
                None,
                Some(&["help-articles".to_string()]),
                &filters(&[("portal_id", "800")]),
            ),
            &[0],
        );
    }

    #[test]
    fn unindexable_declared_values_force_scan_fallback_for_that_key() {
        let index = build(
            &[config("help-articles", &["score", "portal_id"])],
            &[chunk(
                "help-articles",
                &[
                    ("score", MetaValue::Float(0.3)),
                    ("portal_id", MetaValue::Str("800".into())),
                ],
            )],
        );

        assert!(index
            .candidates(Some("help-articles"), None, &filters(&[("score", "0.3")]))
            .is_none(),);
        assert_candidates_eq(
            index.candidates(
                Some("help-articles"),
                None,
                &filters(&[("portal_id", "800")]),
            ),
            &[0],
        );
    }
}
