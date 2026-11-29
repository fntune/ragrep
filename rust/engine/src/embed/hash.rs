//! Deterministic, dependency-free embedder for offline dev/test/CI.
//!
//! Feature-hashes the bag of words into a fixed-dim unit vector, so two texts
//! that share terms land near each other under cosine — a crude *lexical*
//! embedding with no model, network, or API key. It is NOT semantic: synonyms
//! and paraphrase do not match, so it is unfit for production retrieval and is
//! reachable only via `provider = "hash"` (which logs a warning in [`super::make`]).
//! Its purpose is to let the real ingest/serve paths run end-to-end offline.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use anyhow::Result;

/// Output dimension. Large enough that token-hash collisions stay rare while
/// remaining cheap to store and score for the smoke corpora this serves.
const DIM: usize = 512;

pub struct Embedder {
    model: String,
}

impl Embedder {
    /// Infallible — no key, no network. The model string is echoed back so the
    /// manifest's embedder identity round-trips like any other provider.
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
        }
    }

    /// Feature-hash one text into a unit vector. Tokenization mirrors
    /// [`crate::index::bm25::tokenize`] (lowercase + whitespace split) so the
    /// dense and lexical legs agree on term boundaries in hybrid search.
    /// Empty/whitespace-only input yields the zero vector (ranks last, no NaN).
    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0_f32; DIM];
        for token in text.to_lowercase().split_whitespace() {
            let mut hasher = DefaultHasher::new();
            token.hash(&mut hasher);
            v[hasher.finish() as usize % DIM] += 1.0;
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        v
    }
}

impl super::Embedder for Embedder {
    fn provider(&self) -> &str {
        "hash"
    }
    fn model(&self) -> &str {
        &self.model
    }
    fn dim(&self) -> usize {
        DIM
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed_one(text))
    }
    fn embed_documents(
        &self,
        texts: &[&str],
        _batch_size: usize,
        _checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::Embedder as _;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn deterministic_for_same_text() {
        let e = Embedder::new("smoke");
        assert_eq!(
            e.embed_query("profile upload limit").unwrap(),
            e.embed_query("profile upload limit").unwrap()
        );
    }

    #[test]
    fn output_is_unit_norm_and_correct_dim() {
        let e = Embedder::new("smoke");
        let v = e.embed_query("two factor authentication").unwrap();
        assert_eq!(v.len(), DIM);
        assert_eq!(e.dim(), DIM);
        let norm = dot(&v, &v).sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm was {norm}");
    }

    #[test]
    fn shared_terms_score_higher_than_disjoint() {
        let e = Embedder::new("smoke");
        let q = e.embed_query("upload limit").unwrap();
        let shared = e.embed_query("daily upload limit details").unwrap();
        let disjoint = e.embed_query("two factor authentication").unwrap();
        assert!(
            dot(&q, &shared) > dot(&q, &disjoint),
            "shared={} disjoint={}",
            dot(&q, &shared),
            dot(&q, &disjoint)
        );
    }

    #[test]
    fn query_and_document_paths_agree() {
        let e = Embedder::new("smoke");
        let one = e.embed_query("profile verification flow").unwrap();
        let many = e
            .embed_documents(&["profile verification flow"], 8, None)
            .unwrap();
        assert_eq!(many.len(), 1);
        assert_eq!(one, many[0]);
    }

    #[test]
    fn empty_input_is_zero_vector_not_nan() {
        let e = Embedder::new("smoke");
        let v = e.embed_query("   ").unwrap();
        assert_eq!(v.len(), DIM);
        assert!(
            v.iter().all(|x| *x == 0.0),
            "expected all-zero, got non-zero"
        );
    }
}
