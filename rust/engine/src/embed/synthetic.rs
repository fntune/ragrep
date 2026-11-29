//! Deterministic dense embedder for large local load tests.
//!
//! This provider is deliberately synthetic: it creates dense, unit-normalized
//! vectors quickly without a model download or provider call. It is useful for
//! stressing 3072-dimensional storage/search cost at 1M-scale, but it is not
//! semantic-quality evidence.

use std::path::Path;

use anyhow::{bail, Result};

const MODEL_PREFIX: &str = "synthetic-dense-";
const TOKEN_PROBES: usize = 64;
const TOKEN_WEIGHT: f32 = 4.0;
const NOISE_WEIGHT: f32 = 0.05;

pub struct Embedder {
    model: String,
    dim: usize,
}

impl Embedder {
    pub fn new(model: &str) -> Result<Self> {
        let Some(raw_dim) = model.strip_prefix(MODEL_PREFIX) else {
            bail!("synthetic_dense model must be named synthetic-dense-<dim>");
        };
        let dim = raw_dim
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("invalid synthetic_dense dimension '{raw_dim}'"))?;
        if dim == 0 {
            bail!("synthetic_dense dimension must be >= 1");
        }
        Ok(Self {
            model: model.to_string(),
            dim,
        })
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0_f32; self.dim];
        self.add_dense_noise(text, &mut v);
        for token in text.to_lowercase().split_whitespace() {
            self.add_token(token, &mut v);
        }
        normalize(v)
    }

    fn add_dense_noise(&self, text: &str, out: &mut [f32]) {
        let mut state = stable_hash("dense", text);
        for value in out {
            state = next(state);
            *value += signed_unit(state) * NOISE_WEIGHT;
        }
    }

    fn add_token(&self, token: &str, out: &mut [f32]) {
        let mut state = stable_hash("token", token);
        for _ in 0..TOKEN_PROBES.min(self.dim) {
            state = next(state);
            let idx = (state as usize) % self.dim;
            state = next(state);
            out[idx] += signed_unit(state) * TOKEN_WEIGHT;
        }
    }
}

impl super::Embedder for Embedder {
    fn provider(&self) -> &str {
        "synthetic_dense"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn cache_documents(&self) -> bool {
        false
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
        Ok(texts.iter().map(|text| self.embed_one(text)).collect())
    }
}

fn stable_hash(prefix: &str, text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in prefix.bytes().chain([0]).chain(text.bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn next(mut state: u64) -> u64 {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn signed_unit(state: u64) -> f32 {
    let raw = ((state >> 40) as u32) as f32 / ((1_u32 << 24) as f32);
    raw.mul_add(2.0, -1.0)
}

fn normalize(mut vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::Embedder as _;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn norm(v: &[f32]) -> f32 {
        dot(v, v).sqrt()
    }

    #[test]
    fn parses_dimension_from_model_name() {
        let embedder = Embedder::new("synthetic-dense-3072").unwrap();
        assert_eq!(embedder.dim(), 3072);
        assert_eq!(embedder.model(), "synthetic-dense-3072");
    }

    #[test]
    fn disables_document_cache() {
        let embedder = Embedder::new("synthetic-dense-3072").unwrap();
        assert!(!embedder.cache_documents());
    }

    #[test]
    fn rejects_invalid_model_names() {
        assert!(Embedder::new("synthetic").is_err());
        assert!(Embedder::new("synthetic-dense-0").is_err());
        assert!(Embedder::new("synthetic-dense-nope").is_err());
    }

    #[test]
    fn deterministic_for_same_text() {
        let embedder = Embedder::new("synthetic-dense-128").unwrap();
        assert_eq!(
            embedder.embed_query("profile upload limit").unwrap(),
            embedder.embed_query("profile upload limit").unwrap()
        );
    }

    #[test]
    fn output_is_dense_finite_unit_vector() {
        let embedder = Embedder::new("synthetic-dense-128").unwrap();
        let vector = embedder.embed_query("two factor authentication").unwrap();
        assert_eq!(vector.len(), 128);
        assert!(vector.iter().all(|value| value.is_finite()));
        assert!(vector.iter().filter(|value| **value != 0.0).count() > 100);
        assert!((norm(&vector) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn shared_terms_score_above_disjoint_terms() {
        let embedder = Embedder::new("synthetic-dense-512").unwrap();
        let q = embedder.embed_query("upload limit").unwrap();
        let shared = embedder
            .embed_query("daily upload limit details")
            .unwrap();
        let disjoint = embedder.embed_query("two factor authentication").unwrap();
        assert!(dot(&q, &shared) > dot(&q, &disjoint));
    }

    #[test]
    fn query_and_document_paths_agree() {
        let embedder = Embedder::new("synthetic-dense-128").unwrap();
        let one = embedder.embed_query("profile verification flow").unwrap();
        let many = embedder
            .embed_documents(&["profile verification flow"], 8, None)
            .unwrap();
        assert_eq!(many.len(), 1);
        assert_eq!(one, many[0]);
    }
}
