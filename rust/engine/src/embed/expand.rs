//! Runtime dimension expansion for local load-test embedders.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{bail, Result};

use super::{Embedder, Input};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Tile,
}

impl Mode {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "tile" => Ok(Self::Tile),
            other => bail!("unsupported embedding dim_expansion '{other}'; expected 'tile'"),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Tile => "tile",
        }
    }
}

pub struct Plan {
    runtime_dim: Option<usize>,
    mode: Option<Mode>,
}

impl Plan {
    pub fn from_config(runtime_dim: Option<usize>, dim_expansion: Option<&str>) -> Result<Self> {
        let mode = dim_expansion.map(Mode::parse).transpose()?;
        Ok(Self { runtime_dim, mode })
    }

    fn validate(&self, native_dim: usize) -> Result<Option<(usize, Mode)>> {
        let Some(runtime_dim) = self.runtime_dim else {
            if let Some(mode) = self.mode {
                bail!(
                    "embedding dim_expansion '{}' requires embedding.runtime_dim",
                    mode.as_str()
                );
            }
            return Ok(None);
        };
        if runtime_dim == 0 {
            bail!("embedding.runtime_dim must be >= 1");
        }
        if runtime_dim == native_dim && self.mode.is_none() {
            return Ok(None);
        }
        let mode = self.mode.ok_or_else(|| {
            anyhow::anyhow!(
                "embedding.runtime_dim {runtime_dim} differs from native dim {native_dim}; set embedding.dim_expansion = 'tile'"
            )
        })?;
        if runtime_dim % native_dim != 0 {
            bail!(
                "embedding.runtime_dim {runtime_dim} must be an integer multiple of native dim {native_dim} for dim_expansion '{}'",
                mode.as_str()
            );
        }
        Ok(Some((runtime_dim, mode)))
    }
}

pub fn wrap(inner: Box<dyn Embedder>, plan: Plan) -> Result<Box<dyn Embedder>> {
    match plan.validate(inner.dim())? {
        Some((runtime_dim, Mode::Tile)) => {
            if inner.tiled_from().is_some() {
                bail!("cannot tile an embedder that is already tiled");
            }
            Ok(Box::new(Tiled { inner, runtime_dim }))
        }
        None => Ok(inner),
    }
}

/// Vectors of 768 dimensions tiled to 1536 and native 1536-dimension vectors
/// share provider, model and length but not a vector space, so a tiled
/// embedder reports its native dimension through `tiled_from`.
struct Tiled {
    inner: Box<dyn Embedder>,
    runtime_dim: usize,
}

impl Tiled {
    fn expand(&self, vector: Vec<f32>) -> Vec<f32> {
        tile(vector, self.runtime_dim)
    }
}

impl Embedder for Tiled {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model(&self) -> &str {
        self.inner.model()
    }

    fn dim(&self) -> usize {
        self.runtime_dim
    }

    fn tiled_from(&self) -> Option<usize> {
        Some(self.inner.dim())
    }

    fn cache_documents(&self) -> bool {
        self.inner.cache_documents()
    }

    fn task_format(&self) -> &str {
        self.inner.task_format()
    }

    fn document_text<'t>(&self, title: &str, text: &'t str) -> Cow<'t, str> {
        self.inner.document_text(title, text)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.expand(self.inner.embed_query(text)?))
    }

    fn embed_queries(&self, texts: &[&str], batch_size: usize) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .inner
            .embed_queries(texts, batch_size)?
            .into_iter()
            .map(|vector| self.expand(vector))
            .collect())
    }

    fn embed_documents(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .inner
            .embed_documents(texts, batch_size, checkpoint)?
            .into_iter()
            .map(|vector| self.expand(vector))
            .collect())
    }

    fn embed_documents_with_progress(
        &self,
        texts: &[&str],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .inner
            .embed_documents_with_progress(texts, batch_size, checkpoint, progress)?
            .into_iter()
            .map(|vector| self.expand(vector))
            .collect())
    }

    fn embed_inputs(
        &self,
        inputs: &[Input<'_>],
        batch_size: usize,
        checkpoint: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .inner
            .embed_inputs(inputs, batch_size, checkpoint, progress)?
            .into_iter()
            .map(|vector| self.expand(vector))
            .collect())
    }
}

/// Whether `row` is, for some tile factor `k >= 2` that divides its length,
/// `k` exact repeats of its first `len / k` values, as [`tile`] writes every
/// row. A native embedder writes such a row by chance only. A zero row
/// repeats under both and ranks the same under both, so it does not count.
pub fn tiled(row: &[f32]) -> bool {
    let dim = row.len();
    if row.iter().all(|value| *value == 0.0) {
        return false;
    }
    (2..=dim).filter(|k| dim.is_multiple_of(*k)).any(|k| {
        let native = dim / k;
        row.chunks_exact(native)
            .all(|block| block == &row[..native])
    })
}

fn tile(vector: Vec<f32>, runtime_dim: usize) -> Vec<f32> {
    if vector.iter().all(|value| *value == 0.0) {
        return vec![0.0; runtime_dim];
    }
    let repeats = runtime_dim / vector.len();
    let scale = 1.0 / (repeats as f32).sqrt();
    let mut out = Vec::with_capacity(runtime_dim);
    for _ in 0..repeats {
        out.extend(vector.iter().map(|value| value * scale));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn norm(v: &[f32]) -> f32 {
        dot(v, v).sqrt()
    }

    #[test]
    fn tile_expands_384_to_3072() {
        let v = vec![1.0; 384];
        let expanded = tile(v, 3072);
        assert_eq!(expanded.len(), 3072);
    }

    #[test]
    fn tile_preserves_unit_norm() {
        let v = vec![0.6, 0.8];
        let expanded = tile(v, 8);
        assert!((norm(&expanded) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tile_preserves_dot_products() {
        let a = vec![0.6, 0.8];
        let b = vec![0.8, 0.6];
        assert!((dot(&a, &b) - dot(&tile(a, 8), &tile(b, 8))).abs() < 1e-6);
    }

    #[test]
    fn a_row_counts_as_tiled_when_it_repeats_at_any_tile_factor() {
        // Repeats at factor 2, not at factor 3.
        let half = [0.6_f32, 0.8, 0.1, 0.6, 0.8, 0.1];
        // Repeats at factor 3, not at factor 2.
        let third = [0.6_f32, 0.8, 0.6, 0.8, 0.6, 0.8];

        assert!(!tiled(&[0.6, 0.8, 0.0, 0.0, 0.1, 0.2]));
        assert!(tiled(&tile(vec![0.6, 0.8], 6)));
        assert!(tiled(&half));
        assert!(tiled(&third));
        assert!(!tiled(&[0.0; 6]));
        assert!(!tiled(&[0.5]));
    }

    #[test]
    fn tile_keeps_zero_vectors_zero() {
        let expanded = tile(vec![0.0, 0.0], 8);
        assert_eq!(expanded, vec![0.0; 8]);
    }

    #[test]
    fn plan_rejects_non_multiple_runtime_dims() {
        let plan = Plan::from_config(Some(1000), Some("tile")).unwrap();
        let err = plan.validate(384).unwrap_err();
        assert!(err.to_string().contains("integer multiple"));
    }

    #[test]
    fn plan_rejects_expansion_without_runtime_dim() {
        let plan = Plan::from_config(None, Some("tile")).unwrap();
        let err = plan.validate(384).unwrap_err();
        assert!(err.to_string().contains("requires embedding.runtime_dim"));
    }

    #[test]
    fn tiled_embedder_delegates_document_cache_policy() {
        let inner: Box<dyn Embedder> =
            Box::new(crate::embed::synthetic::Embedder::new("synthetic-dense-384").unwrap());
        let plan = Plan::from_config(Some(768), Some("tile")).unwrap();
        let wrapped = wrap(inner, plan).unwrap();
        assert!(!wrapped.cache_documents());
    }

    /// Embeds every input, images included, to one fixed two-dim vector.
    struct Multimodal;

    impl Embedder for Multimodal {
        fn provider(&self) -> &str {
            "multimodal"
        }
        fn model(&self) -> &str {
            "m"
        }
        fn dim(&self) -> usize {
            2
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![0.6, 0.8])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![0.6, 0.8]; texts.len()])
        }
        fn embed_inputs(
            &self,
            inputs: &[Input<'_>],
            _batch_size: usize,
            _checkpoint: Option<&Path>,
            _progress: &dyn Fn(usize, usize),
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![0.6, 0.8]; inputs.len()])
        }
    }

    #[test]
    fn tiled_embedder_passes_image_inputs_to_its_inner_embedder() {
        let plan = Plan::from_config(Some(4), Some("tile")).unwrap();
        let wrapped = wrap(Box::new(Multimodal), plan).unwrap();

        let image = Input::image("", "image/png", b"png");
        let vectors = wrapped.embed_inputs(&[image], 1, None, &|_, _| {}).unwrap();

        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors[0].len(), 4);
    }

    /// A text embedder of provider `p`, model `self.0`, and `self.1`
    /// dimensions.
    struct Native(&'static str, usize);

    impl Embedder for Native {
        fn provider(&self) -> &str {
            "p"
        }
        fn model(&self) -> &str {
            self.0
        }
        fn dim(&self) -> usize {
            self.1
        }
        fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0; self.1])
        }
        fn embed_documents(
            &self,
            texts: &[&str],
            _batch_size: usize,
            _checkpoint: Option<&Path>,
        ) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![1.0; self.1]; texts.len()])
        }
    }

    #[test]
    fn a_tiling_wrapper_rejects_an_already_tiled_embedder() {
        let first = Plan::from_config(Some(768), Some("tile")).unwrap();
        let inner = wrap(Box::new(Native("m", 384)), first).unwrap();
        assert_eq!(inner.tiled_from(), Some(384));
        let second = Plan::from_config(Some(1536), Some("tile")).unwrap();

        let Err(err) = wrap(inner, second) else {
            panic!("a second tiling wrapper would report the wrong native dimension");
        };
        assert!(err.to_string().contains("already tiled"), "{err:#}");
    }

    #[test]
    fn tiled_vectors_have_another_identity_than_native_ones_of_their_length() {
        let plan = || Plan::from_config(Some(1536), Some("tile")).unwrap();
        let native = wrap(
            Box::new(Native("m", 1536)),
            Plan::from_config(None, None).unwrap(),
        )
        .unwrap();
        // A native model whose name the previous identity rule gave to `m`
        // tiled from 768.
        let alias = wrap(
            Box::new(Native("m+tile768", 1536)),
            Plan::from_config(None, None).unwrap(),
        )
        .unwrap();
        let tiled = wrap(Box::new(Native("m", 768)), plan()).unwrap();
        let other = wrap(Box::new(Native("m", 512)), plan()).unwrap();

        assert_eq!(
            (tiled.provider(), tiled.model(), tiled.dim()),
            ("p", "m", 1536)
        );
        assert_eq!(tiled.tiled_from(), Some(768));
        assert_eq!(native.tiled_from(), None);
        let all = [&native, &alias, &tiled, &other];
        let manifests: Vec<_> = all
            .iter()
            .map(|e| crate::index::manifest::EmbedderManifest::from(e.as_ref()))
            .collect();
        let keys: Vec<_> = all
            .iter()
            .map(|e| crate::embed::cache::Keys::new(e.as_ref()).text("", "x"))
            .collect();
        let dir = Path::new("/index");
        let checkpoints: Vec<_> = manifests
            .iter()
            .map(|m| crate::embed::checkpoint::path(dir, m))
            .collect();
        for i in 0..all.len() {
            for j in i + 1..all.len() {
                assert_ne!(manifests[i], manifests[j], "{i} {j}");
                assert_ne!(keys[i], keys[j], "{i} {j}");
                assert_ne!(checkpoints[i], checkpoints[j], "{i} {j}");
            }
        }
    }

    #[test]
    fn tiled_embedder_expands_batched_queries() {
        let inner: Box<dyn Embedder> =
            Box::new(crate::embed::synthetic::Embedder::new("synthetic-dense-384").unwrap());
        let plan = Plan::from_config(Some(768), Some("tile")).unwrap();
        let wrapped = wrap(inner, plan).unwrap();

        let vectors = wrapped.embed_queries(&["alpha", "beta"], 2).unwrap();

        assert_eq!(vectors.len(), 2);
        assert!(vectors.iter().all(|vector| vector.len() == 768));
    }
}
