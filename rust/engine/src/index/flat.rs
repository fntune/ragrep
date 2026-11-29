use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io;
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::index::simd::inner_product;
use crate::index::sq8::{Sq8, RESCORE_OVERFETCH};

pub struct Flat {
    mmap: Mmap,
    pub dim: usize,
    pub n: usize,
    /// Optional int8 mirror: scans rank by the quantized rows (4x less
    /// bandwidth) and the short list is rescored against the exact f32 rows
    /// here, so returned scores and ordering stay full-precision.
    sq8: Option<Sq8>,
}

impl Flat {
    pub fn open(path: &Path, dim: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let row_bytes = dim * 4;
        if mmap.len() % row_bytes != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "file size {} not a multiple of dim*4 ({})",
                    mmap.len(),
                    row_bytes
                ),
            ));
        }
        let n = mmap.len() / row_bytes;
        Ok(Self {
            mmap,
            dim,
            n,
            sq8: None,
        })
    }

    /// Open with the generation's int8 mirror. Row counts must agree; a
    /// mismatched mirror is corruption, not a fallback case.
    pub fn open_with_sq8(path: &Path, sq8_path: &Path, dim: usize) -> io::Result<Self> {
        let mut flat = Self::open(path, dim)?;
        let sq8 = Sq8::open(sq8_path, dim)?;
        if sq8.n != flat.n {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("sq8 rows {} != f32 rows {}", sq8.n, flat.n),
            ));
        }
        flat.sq8 = Some(sq8);
        Ok(flat)
    }

    pub fn has_sq8(&self) -> bool {
        self.sq8.is_some()
    }

    /// Bytes of the store a full scan actually reads (the int8 mirror when
    /// present, else the f32 rows) — the prefault gate's input.
    pub fn scan_byte_len(&self) -> usize {
        self.sq8
            .as_ref()
            .map_or(self.mmap.len(), |sq8| sq8.byte_len())
    }

    /// Fault the scanned store into the page cache (int8 mirror when
    /// present). Callers gate on [`Self::scan_byte_len`] fitting in RAM.
    pub fn prefault_scan(&self) {
        match &self.sq8 {
            Some(sq8) => sq8.prefault(),
            None => self.prefault(),
        }
    }

    /// Exact-rescore an approximate candidate list against the f32 rows.
    fn rescore(&self, query: &[f32], approx: Vec<(u32, f32)>, top_k: usize) -> Vec<(u32, f32)> {
        let mut top = TopK::new(top_k);
        for (idx, _) in approx {
            top.push(idx, inner_product(query, self.row(idx as usize)));
        }
        top.into_sorted()
    }

    fn embeddings(&self) -> &[f32] {
        bytemuck::cast_slice(&self.mmap[..])
    }

    /// One contiguous embedding row. Panics when `i >= n`.
    pub fn row(&self, i: usize) -> &[f32] {
        &self.embeddings()[i * self.dim..(i + 1) * self.dim]
    }

    /// Total bytes of the mmapped rows.
    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    /// Fault the mmapped rows into the page cache so the first scans after a
    /// generation load do not pay SSD latency. Callers gate this on the rows
    /// fitting in RAM; walking a larger-than-memory file costs a full
    /// sequential read only to evict the pages a serving process needs hot.
    pub fn prefault(&self) {
        let _ = self.mmap.advise(memmap2::Advice::WillNeed);
        let mut checksum = 0u8;
        for chunk in self.mmap.chunks(4096) {
            checksum ^= chunk[0];
        }
        std::hint::black_box(checksum);
    }

    pub fn search(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if top_k == 0 || self.n == 0 {
            return Vec::new();
        }
        if let Some(sq8) = &self.sq8 {
            let pool = sq8.scan(query, top_k.saturating_mul(RESCORE_OVERFETCH));
            return self.rescore(query, pool, top_k);
        }
        let embs = self.embeddings();
        let k = top_k.min(self.n);
        let heap = (0..self.n)
            .into_par_iter()
            .fold(
                || TopK::new(k),
                |mut top, i| {
                    let row = &embs[i * self.dim..(i + 1) * self.dim];
                    let score = inner_product(query, row);
                    if score >= top.floor() {
                        top.push(i as u32, score);
                    }
                    top
                },
            )
            .reduce(
                || TopK::new(k),
                |mut a, b| {
                    a.extend(b);
                    a
                },
            );

        heap.into_sorted()
    }

    pub fn search_candidates(
        &self,
        query: &[f32],
        candidates: &[usize],
        top_k: usize,
    ) -> Vec<(u32, f32)> {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        if top_k == 0 || candidates.is_empty() || self.n == 0 {
            return Vec::new();
        }
        if let Some(sq8) = &self.sq8 {
            let pool =
                sq8.scan_candidates(query, candidates, top_k.saturating_mul(RESCORE_OVERFETCH));
            return self.rescore(query, pool, top_k);
        }
        let embs = self.embeddings();
        let k = top_k.min(candidates.len());
        let heap = candidates
            .par_iter()
            .map(|i| {
                if *i >= self.n {
                    return None;
                }
                let row = &embs[*i * self.dim..(*i + 1) * self.dim];
                Some((*i as u32, inner_product(query, row)))
            })
            .fold(
                || TopK::new(k),
                |mut top, scored| {
                    if let Some((idx, score)) = scored {
                        if score >= top.floor() {
                            top.push(idx, score);
                        }
                    }
                    top
                },
            )
            .reduce(
                || TopK::new(k),
                |mut a, b| {
                    a.extend(b);
                    a
                },
            );

        heap.into_sorted()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Scored {
    idx: u32,
    score: f32,
}

impl Eq for Scored {}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug)]
struct TopK {
    k: usize,
    heap: BinaryHeap<Scored>,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k),
        }
    }

    fn push(&mut self, idx: u32, score: f32) {
        if self.k == 0 {
            return;
        }
        let scored = Scored { idx, score };
        if self.heap.len() < self.k {
            self.heap.push(scored);
        } else if self.heap.peek().is_some_and(|worst| scored < *worst) {
            self.heap.pop();
            self.heap.push(scored);
        }
    }

    /// Lowest score that could still enter; see `sq8::ApproxTop::floor` —
    /// same measured push-call overhead, same `>=` tie contract.
    #[inline]
    fn floor(&self) -> f32 {
        if self.heap.len() < self.k {
            f32::NEG_INFINITY
        } else {
            self.heap.peek().map_or(f32::NEG_INFINITY, |w| w.score)
        }
    }

    fn extend(&mut self, other: TopK) {
        for scored in other.heap {
            self.push(scored.idx, scored.score);
        }
    }

    fn into_sorted(self) -> Vec<(u32, f32)> {
        let mut scored = self.heap.into_vec();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.idx.cmp(&b.idx))
        });
        scored.into_iter().map(|s| (s.idx, s.score)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn flat(vectors: &[Vec<f32>]) -> (tempfile::TempDir, Flat) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("embeddings.bin");
        let mut file = File::create(&path).unwrap();
        for value in vectors.iter().flatten() {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        drop(file);
        let index = Flat::open(&path, vectors[0].len()).unwrap();
        (dir, index)
    }

    fn flat_with_sq8(vectors: &[Vec<f32>]) -> (tempfile::TempDir, Flat) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("embeddings.bin");
        let mut file = File::create(&path).unwrap();
        for value in vectors.iter().flatten() {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        drop(file);
        let sq8_path = dir.path().join("embeddings_sq8.bin");
        let mut file = File::create(&sq8_path).unwrap();
        crate::index::sq8::Sq8::write_rows(
            &mut file,
            vectors.iter().map(|v| v.as_slice()),
            vectors[0].len(),
            vectors.len(),
        )
        .unwrap();
        drop(file);
        let index = Flat::open_with_sq8(&path, &sq8_path, vectors[0].len()).unwrap();
        (dir, index)
    }

    fn spread(seed: u64, dim: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
        let mut v: Vec<f32> = (0..dim)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    #[test]
    fn sq8_search_matches_f32_search_after_rescore() {
        let vectors: Vec<Vec<f32>> = (0..400).map(|i| spread(i as u64, 96)).collect();
        let (_d1, plain) = flat(&vectors);
        let (_d2, mirrored) = flat_with_sq8(&vectors);
        assert!(mirrored.has_sq8());
        let query = spread(31337, 96);

        assert_eq!(plain.search(&query, 10), mirrored.search(&query, 10));

        let evens: Vec<usize> = (0..400).step_by(2).collect();
        assert_eq!(
            plain.search_candidates(&query, &evens, 10),
            mirrored.search_candidates(&query, &evens, 10)
        );
    }

    #[test]
    fn search_keeps_exact_top_k_order_without_full_score_vec() {
        let (_dir, index) = flat(&[
            vec![1.0, 0.0],
            vec![0.5, 0.0],
            vec![1.0, 0.0],
            vec![-1.0, 0.0],
        ]);

        assert_eq!(
            index.search(&[1.0, 0.0], 3),
            vec![(0, 1.0), (2, 1.0), (1, 0.5)]
        );
    }

    #[test]
    fn search_candidates_keeps_exact_top_k_inside_candidate_set() {
        let (_dir, index) = flat(&[
            vec![1.0, 0.0],
            vec![0.5, 0.0],
            vec![1.0, 0.0],
            vec![-1.0, 0.0],
        ]);

        assert_eq!(
            index.search_candidates(&[1.0, 0.0], &[1, 3, 999], 2),
            vec![(1, 0.5), (3, -1.0)]
        );
    }
}
