//! SIMD inner-product kernel shared by the Flat scan and HNSW graph distances.
//!
//! A 3072-dim dot product with one accumulator is latency-bound on the
//! floating-point add chain (~384 dependent vector ops). Both implementations
//! below split the sum across independent accumulators so the FMA pipes stay
//! saturated; on aarch64 the `wide` crate cannot emit fused multiply-adds at
//! all (its `mul_add` only fuses on x86 FMA), so that path uses NEON
//! intrinsics directly. Splitting the accumulation reorders float additions,
//! so results differ from a sequential sum in the low-order bits — callers
//! treat scores as approximate ranking keys, never as exact values.

/// Hint the first cache lines of a row toward L1 ahead of scoring. A hint
/// only — cannot fault, no-op off aarch64.
///
/// Eight lines (512 bytes) covers the entire int8 sq8 row (1024 bytes ÷ 2)
/// and gives the hardware prefetcher enough sequential signal to handle the
/// remainder before the SIMD kernel reaches it.
#[inline(always)]
#[allow(unused_variables)]
pub(crate) fn prefetch_lines(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: prfm is a hint; it cannot fault even on invalid addresses.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            "prfm pldl1keep, [{p}, #64]",
            "prfm pldl1keep, [{p}, #128]",
            "prfm pldl1keep, [{p}, #192]",
            "prfm pldl1keep, [{p}, #256]",
            "prfm pldl1keep, [{p}, #320]",
            "prfm pldl1keep, [{p}, #384]",
            "prfm pldl1keep, [{p}, #448]",
            p = in(reg) ptr,
            options(readonly, nostack, preserves_flags)
        );
    }
}

#[cfg(target_arch = "aarch64")]
pub fn inner_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    use std::arch::aarch64::*;

    let len = a.len().min(b.len());
    let blocks = len / 32;
    // SAFETY: every load below reads four f32s starting at an offset that is
    // checked against `len` (block loop covers `blocks * 32 <= len`, the tail
    // loop checks `i + 4 <= len`), and NEON is a baseline aarch64 feature.
    unsafe {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut acc4 = vdupq_n_f32(0.0);
        let mut acc5 = vdupq_n_f32(0.0);
        let mut acc6 = vdupq_n_f32(0.0);
        let mut acc7 = vdupq_n_f32(0.0);
        for block in 0..blocks {
            let base = block * 32;
            let a_lo = vld1q_f32_x4(pa.add(base));
            let b_lo = vld1q_f32_x4(pb.add(base));
            let a_hi = vld1q_f32_x4(pa.add(base + 16));
            let b_hi = vld1q_f32_x4(pb.add(base + 16));
            acc0 = vfmaq_f32(acc0, a_lo.0, b_lo.0);
            acc1 = vfmaq_f32(acc1, a_lo.1, b_lo.1);
            acc2 = vfmaq_f32(acc2, a_lo.2, b_lo.2);
            acc3 = vfmaq_f32(acc3, a_lo.3, b_lo.3);
            acc4 = vfmaq_f32(acc4, a_hi.0, b_hi.0);
            acc5 = vfmaq_f32(acc5, a_hi.1, b_hi.1);
            acc6 = vfmaq_f32(acc6, a_hi.2, b_hi.2);
            acc7 = vfmaq_f32(acc7, a_hi.3, b_hi.3);
        }
        let sum01 = vaddq_f32(acc0, acc1);
        let sum23 = vaddq_f32(acc2, acc3);
        let sum45 = vaddq_f32(acc4, acc5);
        let sum67 = vaddq_f32(acc6, acc7);
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(sum01, sum23), vaddq_f32(sum45, sum67)));

        let mut i = blocks * 32;
        while i + 4 <= len {
            sum += vaddvq_f32(vmulq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i))));
            i += 4;
        }
        while i < len {
            sum += a.get_unchecked(i) * b.get_unchecked(i);
            i += 1;
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn inner_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    use wide::f32x8;

    let mut acc = [f32x8::ZERO; 4];
    let (a_blocks, a_rest) = a.as_chunks::<32>();
    let (b_blocks, b_rest) = b.as_chunks::<32>();
    for (ab, bb) in a_blocks.iter().zip(b_blocks) {
        for (lane, acc) in acc.iter_mut().enumerate() {
            let av: [f32; 8] = ab[lane * 8..lane * 8 + 8].try_into().unwrap();
            let bv: [f32; 8] = bb[lane * 8..lane * 8 + 8].try_into().unwrap();
            *acc = f32x8::new(av).mul_add(f32x8::new(bv), *acc);
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])).reduce_add();

    let (a_chunks, a_tail) = a_rest.as_chunks::<8>();
    let (b_chunks, b_tail) = b_rest.as_chunks::<8>();
    let mut tail = f32x8::ZERO;
    for (&av, &bv) in a_chunks.iter().zip(b_chunks) {
        tail = f32x8::new(av).mul_add(f32x8::new(bv), tail);
    }
    sum += tail.reduce_add();
    for (x, y) in a_tail.iter().zip(b_tail) {
        sum += x * y;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum()
    }

    fn deterministic(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    #[test]
    fn matches_reference_across_block_and_remainder_lengths() {
        for len in [
            0, 1, 3, 4, 7, 8, 9, 31, 32, 33, 40, 64, 100, 384, 1024, 3072, 3079,
        ] {
            let a = deterministic(1, len);
            let b = deterministic(2, len);
            let got = f64::from(inner_product(&a, &b));
            let want = reference(&a, &b);
            let tolerance = 1e-4 * (len.max(1) as f64).sqrt();
            assert!(
                (got - want).abs() <= tolerance,
                "len={len}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn exact_on_small_inputs() {
        assert_eq!(inner_product(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
        assert_eq!(inner_product(&[], &[]), 0.0);
    }
}
