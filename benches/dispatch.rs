//! Cost of runtime backend selection, which every dispatched call pays, and
//! what it means for short slices: `dot`, `axpy` and `sum` against a scalar loop the
//! compiler can inline.
//!
//! ```sh
//! taskset -c 2 cargo bench --bench dispatch
//! ```

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use simdly::{SliceExt, SliceReduce};

/// Feature detection (cached by `std`) plus the fastest-first checks.
fn backend(c: &mut Criterion) {
    c.bench_function("backend", |b| b.iter(|| black_box(simdly::backend())));
}

fn short_slices(c: &mut Criterion) {
    let x: Vec<f64> = (0..64).map(|i| f64::from(i) * 0.5 + 1.0).collect();
    let mut group = c.benchmark_group("short");
    for n in [1, 2, 4, 8, 16, 32, 64] {
        let x = &x[..n];
        group.bench_function(BenchmarkId::new("dot/simdly", n), |b| {
            b.iter(|| black_box(x).dot(black_box(x)))
        });
        group.bench_function(BenchmarkId::new("dot/scalar", n), |b| {
            b.iter(|| {
                let (x, y) = (black_box(x), black_box(x));
                x.iter().zip(y).fold(0.0, |sum, (x, y)| sum + x * y)
            })
        });
        let mut y = x.to_vec();
        group.bench_function(BenchmarkId::new("axpy/simdly", n), |b| {
            b.iter(|| black_box(&mut y[..]).axpy(black_box(1e-9), black_box(x)))
        });
        group.bench_function(BenchmarkId::new("axpy/scalar", n), |b| {
            b.iter(|| {
                let a = black_box(1e-9);
                for (y, x) in black_box(&mut y[..]).iter_mut().zip(black_box(x)) {
                    *y += a * x;
                }
            })
        });
        group.bench_function(BenchmarkId::new("sum/simdly", n), |b| {
            b.iter(|| black_box(x).sum())
        });
        group.bench_function(BenchmarkId::new("sum/scalar", n), |b| {
            b.iter(|| black_box(x).iter().fold(0.0, |sum, x| sum + x))
        });
    }
    group.finish();
}

criterion_group!(benches, backend, short_slices);
criterion_main!(benches);
