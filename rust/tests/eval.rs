//! Retrieval-quality harness.
//!
//! Loads `tests/fixtures/eval.json` (a small set of {query, expected_chunk_ids}
//! pairs) and measures recall@k with an in-process corpus and exact vector search.
//!
//! Run via `make eval` or `cargo test --test eval --release`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::PathBuf;

use anyhow::Result;
use ragrep::embed::Embedder;
use ragrep::index::manifest::EmbedderManifest;
use ragrep::index::{bm25::Bm25, dense::DenseIndex, flat::Flat, store};
use ragrep::models::Chunk;
use ragrep::query;
use serde::Deserialize;

const FIXTURE: &str = "tests/fixtures/eval.json";
/// recall@K target. The shipped synthetic corpus matches exactly so we
/// require 1.0; tighten or relax when swapping in production fixtures.
const RECALL_AT_5_THRESHOLD: f32 = 1.0;
const MRR_THRESHOLD: f32 = 1.0;

#[derive(Debug, Deserialize)]
struct EvalCase {
    #[serde(rename = "id")]
    _id: String,
    query: String,
    expected_chunk_ids: Vec<String>,
}

// Each coordinate indicates whether the text contains its term.
// The same vocabulary drives document and query vectors without a provider.
struct OneHotEmbedder {
    vocab: Vec<&'static str>,
}

impl OneHotEmbedder {
    fn new() -> Self {
        // The vocab is the union of distinct keywords used in fixtures + the
        // synthetic corpus below; ordering fixes the dim mapping.
        Self {
            vocab: vec![
                "profile",
                "verification",
                "sign-in",
                "upload",
                "limit",
                "two",
                "factor",
                "authentication",
                "security",
                "overview",
                "maximum",
                "size",
                "enable",
            ],
        }
    }

    fn one_hot(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0_f32; self.vocab.len()];
        let lower = text.to_lowercase();
        for (i, term) in self.vocab.iter().enumerate() {
            if lower.contains(term) {
                v[i] = 1.0;
            }
        }
        // L2-normalize so inner-product ranking equals cosine similarity.
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        v
    }
}

impl Embedder for OneHotEmbedder {
    fn provider(&self) -> &str {
        "onehot"
    }
    fn model(&self) -> &str {
        "smoke"
    }
    fn dim(&self) -> usize {
        self.vocab.len()
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.one_hot(text))
    }
    fn embed_documents(
        &self,
        texts: &[&str],
        _batch: usize,
        _ckpt: Option<&std::path::Path>,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.one_hot(t)).collect())
    }
}

fn chunk(id: &str, content: &str) -> Chunk {
    Chunk {
        id: id.into(),
        doc_id: id.into(),
        content: content.into(),
        title: id.into(),
        index_id: "help-articles".into(),
        record_id: id.into(),
        metadata: BTreeMap::new(),
        asset: None,
    }
}

fn fixture_corpus() -> Vec<Chunk> {
    vec![
        chunk(
            "freshdesk:default:profile-flow:0",
            "Profile verification explains how to confirm your email address.",
        ),
        chunk(
            "freshdesk:default:profile-sign-in:0",
            "Profile verification checks happen on first sign-in.",
        ),
        chunk(
            "freshdesk:default:upload-limits:0",
            "Maximum upload size and per-day limit details.",
        ),
        chunk(
            "freshdesk:default:two-factor:0",
            "Enable two factor authentication from the security settings.",
        ),
        chunk(
            "freshdesk:default:security-overview:0",
            "Security overview: passwords, two factor, and session expiry.",
        ),
        chunk(
            "freshdesk:default:delivery-fees:0",
            "Delivery fees vary by zone and package size.",
        ),
    ]
}

fn load_fixture() -> Vec<EvalCase> {
    let path: PathBuf = PathBuf::from(FIXTURE);
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("read {} — run from rust/ root", path.display()));
    serde_json::from_str(&raw).expect("parse eval fixture")
}

fn recall_at_k(found: &[&str], expected: &HashSet<String>) -> f32 {
    if expected.is_empty() {
        return 1.0;
    }
    let hits = found.iter().filter(|id| expected.contains(**id)).count() as f32;
    hits / expected.len() as f32
}

fn reciprocal_rank(found: &[&str], expected: &HashSet<String>) -> f32 {
    for (rank, id) in found.iter().enumerate() {
        if expected.contains(*id) {
            return 1.0 / (rank as f32 + 1.0);
        }
    }
    0.0
}

#[test]
fn recall_at_5_meets_threshold_on_smoke_corpus() {
    let cases = load_fixture();
    let corpus = fixture_corpus();
    let embedder = OneHotEmbedder::new();
    let dim = embedder.dim();

    // Build an in-memory generation on a tempdir, then load via the public
    // store::load_runtime to verify the same path serve uses.
    let dir = tempfile::tempdir().unwrap();
    let docs: Vec<&str> = corpus.iter().map(|c| c.content.as_str()).collect();
    let embs = embedder.embed_documents(&docs, 4, None).unwrap();
    let bm25 = Bm25::build(corpus.iter().map(|c| c.content.as_str()));
    store::save_generation(
        dir.path(),
        &corpus,
        &bm25,
        &embs,
        &EmbedderManifest::from(&embedder as &dyn Embedder),
        store::IndexKind::Flat,
    )
    .unwrap();
    let runtime = store::load_runtime(
        dir.path(),
        &EmbedderManifest::from(&embedder as &dyn Embedder),
    )
    .unwrap();
    // Sanity: trait-driven Flat backend.
    let dense = runtime.dense.as_deref().unwrap();
    assert!(dense.dim() == dim);
    let _ = Flat::open; // ensure the symbol stays in scope across the crate.

    let mut total_recall = 0.0f32;
    let mut total_mrr = 0.0f32;
    for case in &cases {
        let qe = embedder.embed_query(&case.query).unwrap();
        let filt = query::Filters::new(None, BTreeMap::new(), None, None).unwrap();
        let result = query::semantic(
            dense as &dyn DenseIndex,
            &runtime.chunks,
            &case.query,
            &qe,
            &filt,
            5,
            10,
            200,
        );
        let ids: Vec<&str> = result
            .hits
            .iter()
            .map(|h| h.result.chunk_id.as_str())
            .collect();
        let expected: HashSet<String> = case.expected_chunk_ids.iter().cloned().collect();
        total_recall += recall_at_k(&ids, &expected);
        total_mrr += reciprocal_rank(&ids, &expected);
    }
    let cases_len = cases.len() as f32;
    let recall = total_recall / cases_len;
    let mrr = total_mrr / cases_len;
    println!(
        "eval smoke: recall@5={:.3} mrr={:.3} over {} cases",
        recall,
        mrr,
        cases.len()
    );
    assert!(
        recall >= RECALL_AT_5_THRESHOLD,
        "recall@5 {recall:.3} < threshold {RECALL_AT_5_THRESHOLD:.3}"
    );
    assert!(
        mrr >= MRR_THRESHOLD,
        "mrr {mrr:.3} < threshold {MRR_THRESHOLD:.3}"
    );
}
