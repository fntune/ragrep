//! Scalar-quantized (int8) mirror of a generation's dense rows.
//!
//! Flat scans are memory-bandwidth-bound (measured ~37ms for 300k x 3072 f32
//! rows at ~120GiB/s), so the only large remaining lever is fewer bytes: each
//! row is stored as a per-row scale plus `dim` int8 values — 4x less traffic
//! than f32. Scans rank by the quantized approximation and callers rescore
//! the short list against the exact f32 rows, so final scores and ordering
//! stay full-precision (TurboQuant/RaBitQ-style quantize-then-rescore, at the
//! conservative 8-bit point).
//!
//! Format (little-endian): a 64-byte header (magic `RGS9`, dim u32, n u32,
//! zero padding), then `n` rows at a 64-byte-aligned stride of
//! `[dim x i8][scale f32][zero pad]` — values lead each row so the hot scan
//! stream is cache-line aligned (a 4-byte offset measurably halves scan
//! throughput; every load straddles lines). The file lives beside
//! `embeddings.bin` and the manifest records its sha256; generations without
//! it scan f32 as before.

use std::cmp::Ordering;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;

pub const MAGIC: [u8; 4] = *b"RGS9";
const HEADER_BYTES: usize = 64;

/// The i8 scan keeps `top_k * RESCORE_OVERFETCH` approximate hits for exact
/// f32 rescoring. Per-row max-abs quantization keeps relative inner-product
/// error well under 1%, so a 4x pool covers rank inversions with margin; the
/// SciFact gate is the acceptance check.
pub const RESCORE_OVERFETCH: usize = 4;

pub struct Sq8 {
    mmap: Mmap,
    pub dim: usize,
    pub n: usize,
}

impl Sq8 {
    pub fn open(path: &Path, dim: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_BYTES || mmap[0..4] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sq8 file missing RGS9 header",
            ));
        }
        let header_dim = u32::from_le_bytes(mmap[4..8].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        if header_dim != dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("sq8 dim {header_dim} does not match embedder dim {dim}"),
            ));
        }
        let expected = HEADER_BYTES + n * row_stride(dim);
        if mmap.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("sq8 file size {} != expected {expected}", mmap.len()),
            ));
        }
        Ok(Self { mmap, dim, n })
    }

    /// Stream-quantize f32 rows into `writer` in file order.
    pub fn write_rows<'a, W: Write>(
        writer: &mut W,
        rows: impl Iterator<Item = &'a [f32]>,
        dim: usize,
        n: usize,
    ) -> io::Result<()> {
        let mut header = [0u8; HEADER_BYTES];
        header[0..4].copy_from_slice(&MAGIC);
        header[4..8].copy_from_slice(&(dim as u32).to_le_bytes());
        header[8..12].copy_from_slice(&(n as u32).to_le_bytes());
        writer.write_all(&header)?;
        let stride = row_stride(dim);
        let pad = vec![0u8; stride - dim - 4];
        let mut quantized = vec![0i8; dim];
        let mut written = 0usize;
        for row in rows {
            let scale = quantize_row(row, &mut quantized);
            writer.write_all(bytemuck::cast_slice(&quantized))?;
            writer.write_all(&scale.to_le_bytes())?;
            writer.write_all(&pad)?;
            written += 1;
        }
        if written != n {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("sq8 writer saw {written} rows, expected {n}"),
            ));
        }
        Ok(())
    }

    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    /// Fault the quantized rows into the page cache; callers gate on RAM fit
    /// exactly like the f32 prefault.
    pub fn prefault(&self) {
        let _ = self.mmap.advise(memmap2::Advice::WillNeed);
        let mut checksum = 0u8;
        for chunk in self.mmap.chunks(4096) {
            checksum ^= chunk[0];
        }
        std::hint::black_box(checksum);
    }

    /// Hint a row's leading cache lines ahead of scoring (the traversal
    /// gathers, prefetches, then scores — same pattern as the f32 rows).
    #[inline]
    pub(crate) fn prefetch_row(&self, i: usize) {
        let start = HEADER_BYTES + i * row_stride(self.dim);
        crate::index::simd::prefetch_lines(self.mmap[start..].as_ptr());
    }

    #[inline]
    pub(crate) fn row(&self, i: usize) -> (f32, &[i8]) {
        let start = HEADER_BYTES + i * row_stride(self.dim);
        let values: &[i8] = bytemuck::cast_slice(&self.mmap[start..start + self.dim]);
        let scale = f32::from_le_bytes(
            self.mmap[start + self.dim..start + self.dim + 4]
                .try_into()
                .unwrap(),
        );
        (scale, values)
    }

    /// Approximate top-`keep` by quantized inner product, score descending
    /// with the row index as the stable tiebreak. The floor prefilter keeps
    /// the parallel scan at the memory bound (heap-push calls per row were
    /// the measured floor: 12ms of a 19ms scan at 300k x 3072).
    pub fn scan(&self, query: &[f32], keep: usize) -> Vec<(u32, f32)> {
        if keep == 0 || self.n == 0 {
            return Vec::new();
        }
        let (q_scale, q) = quantize_query(query);
        let keep = keep.min(self.n);
        let top = (0..self.n)
            .into_par_iter()
            .fold(
                || ApproxTop::new(keep),
                |mut top, i| {
                    let (scale, row) = self.row(i);
                    let score = scale * q_scale * dot_i8(&q, row) as f32;
                    if score >= top.floor() {
                        top.push(i as u32, score);
                    }
                    top
                },
            )
            .reduce(
                || ApproxTop::new(keep),
                |mut a, b| {
                    a.extend(b);
                    a
                },
            );
        top.into_sorted()
    }

    /// Approximate top-`keep` restricted to `candidates` (indices into rows).
    pub fn scan_candidates(
        &self,
        query: &[f32],
        candidates: &[usize],
        keep: usize,
    ) -> Vec<(u32, f32)> {
        if keep == 0 || candidates.is_empty() || self.n == 0 {
            return Vec::new();
        }
        let (q_scale, q) = quantize_query(query);
        let keep = keep.min(candidates.len());
        let top = candidates
            .par_iter()
            .fold(
                || ApproxTop::new(keep),
                |mut top, &i| {
                    if i < self.n {
                        let (scale, row) = self.row(i);
                        let score = scale * q_scale * dot_i8(&q, row) as f32;
                        if score >= top.floor() {
                            top.push(i as u32, score);
                        }
                    }
                    top
                },
            )
            .reduce(
                || ApproxTop::new(keep),
                |mut a, b| {
                    a.extend(b);
                    a
                },
            );
        top.into_sorted()
    }
}

/// 64-byte-aligned stride: `dim` value bytes, the trailing f32 scale, and
/// zero padding so every row's value stream starts on a cache line.
#[inline]
fn row_stride(dim: usize) -> usize {
    (dim + 4).next_multiple_of(64)
}

/// Per-row max-abs symmetric quantization. Returns the dequantization scale;
/// an all-zero row keeps scale 0 so its approximate products stay 0.
pub fn quantize_row(row: &[f32], out: &mut [i8]) -> f32 {
    let max_abs = row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    if max_abs == 0.0 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for (slot, v) in out.iter_mut().zip(row) {
        *slot = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

fn quantize_query(query: &[f32]) -> (f32, Vec<i8>) {
    let mut q = vec![0i8; query.len()];
    let scale = quantize_row(query, &mut q);
    (scale, q)
}

/// i8 dot product with i32 accumulation. Prefers SDOT (`vdotq_s32`, 16 MACs
/// per instruction) when the CPU has the dotprod extension — every Apple M
/// series does — which keeps the scan bandwidth-bound instead of
/// compute-bound (measured: the widening-multiply idiom capped the 4x byte
/// reduction at ~2x end-to-end). Falls back to the widening idiom on older
/// aarch64 and to scalar elsewhere.
#[inline]
pub(crate) fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert_eq!(a.len(), b.len());
        if dotprod_available() {
            // SAFETY: gated on runtime dotprod detection.
            return unsafe { dot_i8_sdot(a, b) };
        }
        // SAFETY: NEON is baseline on aarch64.
        unsafe { dot_i8_neon(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_i8_scalar(a, b)
}

#[cfg(target_arch = "aarch64")]
fn dotprod_available() -> bool {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// 64 bytes per iteration across four independent accumulators, hiding SDOT
/// latency behind the loads. Inline asm because `vdotq_s32` is still
/// unstable in std::arch; callers gate on runtime dotprod detection, and the
/// `target_feature` lets the assembler accept `sdot` on baselines that lack
/// it (generic aarch64-linux — Apple Silicon's baseline includes it).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_sdot(a: &[i8], b: &[i8]) -> i32 {
    let chunks = a.len() / 64;
    let mut sum: i32 = 0;
    if chunks > 0 {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let n = chunks;
        core::arch::asm!(
            "movi v16.4s, #0",
            "movi v17.4s, #0",
            "movi v18.4s, #0",
            "movi v19.4s, #0",
            "2:",
            "ld1 {{v0.16b, v1.16b, v2.16b, v3.16b}}, [{pa}], #64",
            "ld1 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{pb}], #64",
            "sdot v16.4s, v0.16b, v4.16b",
            "sdot v17.4s, v1.16b, v5.16b",
            "sdot v18.4s, v2.16b, v6.16b",
            "sdot v19.4s, v3.16b, v7.16b",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            "add v16.4s, v16.4s, v17.4s",
            "add v18.4s, v18.4s, v19.4s",
            "add v16.4s, v16.4s, v18.4s",
            "addv s16, v16.4s",
            "fmov {sum:w}, s16",
            pa = inout(reg) pa => _,
            pb = inout(reg) pb => _,
            n = inout(reg) n => _,
            sum = out(reg) sum,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(readonly, nostack)
        );
    }
    for i in chunks * 64..a.len() {
        sum += a[i] as i32 * b[i] as i32;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::aarch64::*;
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let chunks = a.len() / 16;
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    for _ in 0..chunks {
        let va = vld1q_s8(pa);
        let vb = vld1q_s8(pb);
        let lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        let hi = vmull_high_s8(va, vb);
        acc0 = vpadalq_s16(acc0, lo);
        acc1 = vpadalq_s16(acc1, hi);
        pa = pa.add(16);
        pb = pb.add(16);
    }
    let mut sum = vaddvq_s32(acc0) + vaddvq_s32(acc1);
    for i in chunks * 16..a.len() {
        sum += a[i] as i32 * b[i] as i32;
    }
    sum
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(x, y)| *x as i32 * *y as i32).sum()
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Approx {
    idx: u32,
    score: f32,
}

impl Eq for Approx {}

impl Ord for Approx {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for Approx {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug)]
struct ApproxTop {
    k: usize,
    heap: std::collections::BinaryHeap<Approx>,
}

impl ApproxTop {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: std::collections::BinaryHeap::with_capacity(k),
        }
    }

    fn push(&mut self, idx: u32, score: f32) {
        if self.k == 0 {
            return;
        }
        let scored = Approx { idx, score };
        if self.heap.len() < self.k {
            self.heap.push(scored);
        } else if self.heap.peek().is_some_and(|worst| scored < *worst) {
            self.heap.pop();
            self.heap.push(scored);
        }
    }

    /// Lowest score that could still enter the heap. Scans compare against
    /// this before calling [`Self::push`]: the call-per-row was the measured
    /// scan floor (~40ns/row, 12ms of a 19ms scan at 300k), while this
    /// prefilter is one inlined float compare. `>=` at the boundary keeps
    /// score-ties flowing into `push`, which resolves them by index, so
    /// results stay identical to the unfiltered heap.
    #[inline]
    fn floor(&self) -> f32 {
        if self.heap.len() < self.k {
            f32::NEG_INFINITY
        } else {
            self.heap.peek().map_or(f32::NEG_INFINITY, |w| w.score)
        }
    }

    fn extend(&mut self, other: ApproxTop) {
        for scored in other.heap {
            self.push(scored.idx, scored.score);
        }
    }

    fn into_sorted(self) -> Vec<(u32, f32)> {
        let mut scored = self.heap.into_vec();
        scored.sort();
        scored.into_iter().map(|s| (s.idx, s.score)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as IoWrite;

    fn unit_vec(seed: u64, dim: usize) -> Vec<f32> {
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

    fn write_sq8(dir: &Path, rows: &[Vec<f32>]) -> std::path::PathBuf {
        let path = dir.join("embeddings_sq8.bin");
        let mut file = File::create(&path).unwrap();
        Sq8::write_rows(
            &mut file,
            rows.iter().map(|r| r.as_slice()),
            rows[0].len(),
            rows.len(),
        )
        .unwrap();
        file.flush().unwrap();
        path
    }

    /// Diagnostic, not a test gate: bisects where scan wall-time goes on a
    /// real generation file. Run with
    /// `RAGREP_PROFILE_SQ8=<embeddings_sq8.bin> RAGREP_PROFILE_DIM=<dim> \
    ///  cargo test --release --lib profile_sq8_scan -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn profile_sq8_scan() {
        use rayon::prelude::*;
        let path = std::path::PathBuf::from(std::env::var("RAGREP_PROFILE_SQ8").unwrap());
        let dim: usize = std::env::var("RAGREP_PROFILE_DIM")
            .unwrap()
            .parse()
            .unwrap();
        let sq8 = Sq8::open(&path, dim).unwrap();
        let n = sq8.n;
        let query = unit_vec(31337, dim);
        let (q_scale, q) = quantize_query(&query);

        let time = |label: &str, reps: usize, f: &dyn Fn() -> usize| {
            let mut sink = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..reps {
                sink = sink.wrapping_add(f());
            }
            let per = started.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!("{label:<44} {per:9.3} ms/op (sink {sink})");
        };

        time("scan(production, keep=80)", 20, &|| {
            sq8.scan(&query, 80).len()
        });
        time("kernel+stream only (par, no heap)", 20, &|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let (_, row) = sq8.row(i);
                    dot_i8(&q, row) as usize
                })
                .reduce(|| 0usize, usize::wrapping_add)
        });
        time("kernel+stream only (single thread)", 5, &|| {
            let mut acc = 0usize;
            for i in 0..n {
                let (_, row) = sq8.row(i);
                acc = acc.wrapping_add(dot_i8(&q, row) as usize);
            }
            acc
        });
        time("byte touch only (par, 1 per 64B)", 20, &|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let (_, row) = sq8.row(i);
                    let mut acc = 0usize;
                    let mut j = 0;
                    while j < row.len() {
                        acc = acc.wrapping_add(row[j] as usize);
                        j += 64;
                    }
                    acc
                })
                .reduce(|| 0usize, usize::wrapping_add)
        });
        let _ = q_scale;
    }

    #[test]
    fn dot_i8_matches_scalar_reference_across_lengths() {
        for len in [0usize, 1, 15, 16, 17, 63, 64, 65, 100, 768, 3072, 3079] {
            let a: Vec<i8> = (0..len).map(|i| ((i * 37 + 11) % 255) as i8).collect();
            let b: Vec<i8> = (0..len).map(|i| ((i * 91 + 3) % 255) as i8).collect();
            let reference: i32 = a.iter().zip(&b).map(|(x, y)| *x as i32 * *y as i32).sum();
            assert_eq!(dot_i8(&a, &b), reference, "dispatch len {len}");
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline; sdot additionally gated on detection.
                assert_eq!(unsafe { dot_i8_neon(&a, &b) }, reference, "neon len {len}");
                if dotprod_available() {
                    assert_eq!(unsafe { dot_i8_sdot(&a, &b) }, reference, "sdot len {len}");
                }
            }
        }
    }

    #[test]
    fn quantized_inner_product_stays_close_to_exact() {
        let dim = 768;
        let q = unit_vec(7, dim);
        for seed in 0..50u64 {
            let row = unit_vec(seed + 100, dim);
            let exact: f32 = q.iter().zip(&row).map(|(a, b)| a * b).sum();
            let mut qi = vec![0i8; dim];
            let mut ri = vec![0i8; dim];
            let qs = quantize_row(&q, &mut qi);
            let rs = quantize_row(&row, &mut ri);
            let approx = qs * rs * dot_i8(&qi, &ri) as f32;
            assert!(
                (approx - exact).abs() < 0.01,
                "seed {seed}: approx {approx} vs exact {exact}"
            );
        }
    }

    #[test]
    fn scan_roundtrip_ranks_like_exact_after_rescore_pool() {
        let dim = 64;
        let rows: Vec<Vec<f32>> = (0..500).map(|i| unit_vec(i as u64, dim)).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = write_sq8(dir.path(), &rows);
        let sq8 = Sq8::open(&path, dim).unwrap();
        let query = unit_vec(9999, dim);

        let exact_top: Vec<u32> = {
            let mut scored: Vec<(u32, f32)> = rows
                .iter()
                .enumerate()
                .map(|(i, r)| (i as u32, q_dot(&query, r)))
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
            scored.into_iter().take(5).map(|(i, _)| i).collect()
        };
        let approx_pool: Vec<u32> = sq8
            .scan(&query, 5 * RESCORE_OVERFETCH)
            .into_iter()
            .map(|(i, _)| i)
            .collect();
        for id in exact_top {
            assert!(
                approx_pool.contains(&id),
                "exact top-5 row {id} missing from 4x approximate pool"
            );
        }
    }

    #[test]
    fn scan_candidates_restricts_to_candidate_set() {
        let dim = 32;
        let rows: Vec<Vec<f32>> = (0..100).map(|i| unit_vec(i as u64, dim)).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = write_sq8(dir.path(), &rows);
        let sq8 = Sq8::open(&path, dim).unwrap();
        let evens: Vec<usize> = (0..100).step_by(2).collect();

        let hits = sq8.scan_candidates(&unit_vec(424242, dim), &evens, 10);
        assert_eq!(hits.len(), 10);
        assert!(hits.iter().all(|(id, _)| id % 2 == 0));
    }

    #[test]
    fn open_rejects_mismatched_dim_and_truncation() {
        let dim = 16;
        let rows: Vec<Vec<f32>> = (0..10).map(|i| unit_vec(i as u64, dim)).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = write_sq8(dir.path(), &rows);

        assert!(Sq8::open(&path, dim + 1).is_err());
        let bytes = std::fs::read(&path).unwrap();
        let truncated = dir.path().join("truncated.bin");
        std::fs::write(&truncated, &bytes[..bytes.len() - 3]).unwrap();
        assert!(Sq8::open(&truncated, dim).is_err());
    }

    fn q_dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}
