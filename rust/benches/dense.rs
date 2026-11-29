//! Dense scoring kernel and flat-scan benchmarks.
//!
//! The inner-product kernel is the hot path for both the Flat scan and every
//! HNSW graph-distance call, so kernel-level wins translate directly to dense
//! search latency at scale. Run with `cargo bench --bench dense`.

use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use ragrep::index::flat::Flat;
use ragrep::index::simd::inner_product;

const DIM: usize = 3072;
const SCAN_ROWS: usize = 100_000;

/// Deterministic unit vector so runs are comparable without rand.
fn unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut v: Vec<f32> = (0..dim)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect();
    let norm = v
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt()
        .max(f32::MIN_POSITIVE);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn bench_inner_product(c: &mut Criterion) {
    let a = unit_vec(1, DIM);
    let b = unit_vec(2, DIM);
    let mut group = c.benchmark_group("inner_product");
    group.throughput(Throughput::Bytes((DIM * 4 * 2) as u64));
    group.bench_function("dim3072", |bench| {
        bench.iter(|| inner_product(black_box(&a), black_box(&b)))
    });
    group.finish();
}

fn bench_flat_scan(c: &mut Criterion) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("embeddings.bin");
    {
        let mut writer = BufWriter::new(File::create(&path).expect("create embeddings"));
        for row in 0..SCAN_ROWS {
            let v = unit_vec(row as u64 + 10, DIM);
            for value in v {
                writer.write_all(&value.to_le_bytes()).expect("write");
            }
        }
        writer.flush().expect("flush");
    }
    let flat = Flat::open(&path, DIM).expect("open flat");
    let query = unit_vec(3, DIM);
    // Touch every page once so the first sample is not a cold page-cache read.
    black_box(flat.search(&query, 100));

    let mut group = c.benchmark_group("flat_scan");
    group.sample_size(20);
    group.throughput(Throughput::Bytes((SCAN_ROWS * DIM * 4) as u64));
    group.bench_function("rows100k_dim3072_top100", |bench| {
        bench.iter(|| flat.search(black_box(&query), 100))
    });
    group.finish();
}

criterion_group!(benches, bench_inner_product, bench_flat_scan);
criterion_main!(benches);
