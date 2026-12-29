//! `SliceMatMul::matmul_into` against faer's `matmul`, single-threaded
//! (`Par::Seq`), on the same row-major data, into an existing output; with
//! `--features rayon`, also `ParSliceMatMul::par_matmul_into` against
//! `Par::rayon(0)` (group `parallel`). Group `matrix`: `gemm` with transposed
//! operands, `α` and `β`, and `syrk_lower`, against faer's `matmul` and its
//! triangular `matmul`.
//!
//! Throughput is `2·m·n·k` "elements": criterion's elements per second are
//! floating-point operations per second.
//!
//! ```sh
//! cargo bench --bench matmul
//! taskset -c 2 cargo bench --bench matmul -- square   # pinned, one group
//! cargo bench --bench matmul --features rayon -- parallel
//! ```

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::{Accum, MatMut, MatRef, Par};
use simdly::SliceMatMul;
use simdly::matrix::{self, MatElement};

/// Square products, `n × n · n × n`.
const SQUARE: &[usize] = &[
    8, 16, 32, 64, 100, 128, 255, 256, 512, 1000, 1023, 1024, 2048,
];

/// Other shapes `(m, k, n)`: around faer's 16³ small-product cutoff, a
/// rank-32 update, and matrix–vector products.
const SHAPES: &[(usize, usize, usize)] = &[
    (12, 16, 20),
    (20, 16, 12),
    (24, 24, 24),
    (2048, 32, 2048),
    (2048, 2048, 1),
    (1, 2048, 2048),
];

trait Float: faer::traits::ComplexField + MatElement
where
    [Self]: SliceMatMul<Self>,
{
    const NAME: &str;
    fn from_f64(x: f64) -> Self;
}

impl Float for f32 {
    const NAME: &str = "f32";
    fn from_f64(x: f64) -> Self {
        x as f32
    }
}

impl Float for f64 {
    const NAME: &str = "f64";
    fn from_f64(x: f64) -> Self {
        x
    }
}

fn input<T: Float>(len: usize, seed: usize) -> Vec<T>
where
    [T]: SliceMatMul<T>,
{
    (0..len)
        .map(|i| T::from_f64(((i * 7 + seed * 13) % 23) as f64 / 23.0 - 0.5))
        .collect()
}

fn bench_shape<T: Float>(
    c: &mut Criterion,
    group: &str,
    label: String,
    (m, k, n): (usize, usize, usize),
) where
    [T]: SliceMatMul<T>,
{
    let a = input::<T>(m * k, 1);
    let b = input::<T>(k * n, 2);
    let mut out = vec![T::from_f64(0.0); m * n];
    let flops = 2 * m * n * k;

    let mut group = c.benchmark_group(group);
    group.throughput(Throughput::Elements(flops as u64));
    // Large products take long per iteration: fewer, longer samples.
    if flops > 1 << 30 {
        group.sample_size(10);
        group.measurement_time(Duration::from_secs(10));
    }
    group.bench_function(
        BenchmarkId::new(format!("simdly/{}", T::NAME), &label),
        |bench| bench.iter(|| black_box(&a[..]).matmul_into(black_box(&b), &mut out, m, k, n)),
    );
    group.bench_function(
        BenchmarkId::new(format!("faer/{}", T::NAME), &label),
        |bench| {
            bench.iter(|| {
                let lhs = MatRef::from_row_major_slice(black_box(&a[..]), m, k);
                let rhs = MatRef::from_row_major_slice(black_box(&b[..]), k, n);
                let dst = MatMut::from_row_major_slice_mut(&mut out, m, n);
                matmul(dst, Accum::Replace, lhs, rhs, T::from_f64(1.0), Par::Seq);
            })
        },
    );
    group.finish();
}

fn square(c: &mut Criterion) {
    for &n in SQUARE {
        bench_shape::<f32>(c, "square", n.to_string(), (n, n, n));
        bench_shape::<f64>(c, "square", n.to_string(), (n, n, n));
    }
}

fn shapes(c: &mut Criterion) {
    for &(m, k, n) in SHAPES {
        let label = format!("{m}x{k}x{n}");
        bench_shape::<f32>(c, "shapes", label.clone(), (m, k, n));
        bench_shape::<f64>(c, "shapes", label, (m, k, n));
    }
}

/// `C = 0.5 · op(A) · op(B) + C` for `n × n` matrices, `op` a transpose or
/// not, and `C = 0.5 · Aᵀ · A + C` on the lower triangle. The throughput of
/// `syrk_lower` counts the operations of the triangle only.
fn matrix_functions(c: &mut Criterion) {
    fn bench<T: Float>(c: &mut Criterion, n: usize)
    where
        [T]: SliceMatMul<T>,
    {
        let half = T::from_f64(0.5);
        let one = T::from_f64(1.0);
        let a = input::<T>(n * n, 1);
        let b = input::<T>(n * n, 2);
        let mut out = vec![T::from_f64(0.0); n * n];
        let mut group = c.benchmark_group("matrix");
        group.throughput(Throughput::Elements(2 * (n * n * n) as u64));
        for (name, ta, tb) in [
            ("gemm", false, false),
            ("gemm-at", true, false),
            ("gemm-bt", false, true),
        ] {
            group.bench_function(
                BenchmarkId::new(format!("{name}-simdly/{}", T::NAME), n),
                |bench| {
                    bench.iter(|| {
                        let a = matrix::MatRef::row_major(black_box(&a[..]), n, n);
                        let b = matrix::MatRef::row_major(black_box(&b[..]), n, n);
                        let (a, b) = (if ta { a.t() } else { a }, if tb { b.t() } else { b });
                        let c = matrix::MatMut::row_major(&mut out, n, n);
                        matrix::gemm(half, a, b, one, c);
                    })
                },
            );
            group.bench_function(
                BenchmarkId::new(format!("{name}-faer/{}", T::NAME), n),
                |bench| {
                    bench.iter(|| {
                        let a = MatRef::from_row_major_slice(black_box(&a[..]), n, n);
                        let b = MatRef::from_row_major_slice(black_box(&b[..]), n, n);
                        let a = if ta { a.transpose() } else { a };
                        let b = if tb { b.transpose() } else { b };
                        let c = MatMut::from_row_major_slice_mut(&mut out, n, n);
                        matmul(c, Accum::Add, a, b, half, Par::Seq);
                    })
                },
            );
        }
        group.throughput(Throughput::Elements((n * n * (n + 1)) as u64));
        group.bench_function(
            BenchmarkId::new(format!("syrk-simdly/{}", T::NAME), n),
            |bench| {
                bench.iter(|| {
                    let a = matrix::MatRef::row_major(black_box(&a[..]), n, n);
                    let c = matrix::MatMut::row_major(&mut out, n, n);
                    matrix::syrk_lower(half, a, one, c);
                })
            },
        );
        group.bench_function(
            BenchmarkId::new(format!("syrk-faer/{}", T::NAME), n),
            |bench| {
                bench.iter(|| {
                    let a = MatRef::from_row_major_slice(black_box(&a[..]), n, n);
                    let c = MatMut::from_row_major_slice_mut(&mut out, n, n);
                    triangular_matmul(
                        c,
                        BlockStructure::TriangularLower,
                        Accum::Add,
                        a.transpose(),
                        BlockStructure::Rectangular,
                        a,
                        BlockStructure::Rectangular,
                        half,
                        Par::Seq,
                    );
                })
            },
        );
        group.finish();
    }

    for n in [10, 30, 100, 300, 1000] {
        bench::<f32>(c, n);
        bench::<f64>(c, n);
    }
}

/// Square products on every thread: rayon's global pool for both.
#[cfg(feature = "rayon")]
fn parallel(c: &mut Criterion) {
    use simdly::ParSliceMatMul;

    fn bench<T: Float>(c: &mut Criterion, n: usize)
    where
        [T]: SliceMatMul<T> + ParSliceMatMul<T>,
    {
        let a = input::<T>(n * n, 1);
        let b = input::<T>(n * n, 2);
        let mut out = vec![T::from_f64(0.0); n * n];
        let mut group = c.benchmark_group("parallel");
        group.throughput(Throughput::Elements(2 * (n * n * n) as u64));
        if n >= 2048 {
            group.sample_size(10);
            group.measurement_time(Duration::from_secs(10));
        }
        group.bench_function(
            BenchmarkId::new(format!("simdly/{}", T::NAME), n),
            |bench| {
                bench.iter(|| black_box(&a[..]).par_matmul_into(black_box(&b), &mut out, n, n, n))
            },
        );
        group.bench_function(BenchmarkId::new(format!("faer/{}", T::NAME), n), |bench| {
            bench.iter(|| {
                let lhs = MatRef::from_row_major_slice(black_box(&a[..]), n, n);
                let rhs = MatRef::from_row_major_slice(black_box(&b[..]), n, n);
                let dst = MatMut::from_row_major_slice_mut(&mut out, n, n);
                matmul(
                    dst,
                    Accum::Replace,
                    lhs,
                    rhs,
                    T::from_f64(1.0),
                    Par::rayon(0),
                );
            })
        });
        group.finish();
    }

    for n in [256, 512, 1024, 2048, 4096] {
        bench::<f32>(c, n);
        bench::<f64>(c, n);
    }
}

#[cfg(not(feature = "rayon"))]
fn parallel(_: &mut Criterion) {}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    targets = square, shapes, matrix_functions, parallel
}
criterion_main!(benches);
