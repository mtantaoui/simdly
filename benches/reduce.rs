//! `SliceReduce` against the plain scalar loop and, for `dot`, the product of
//! a row and a column with `matmul`. With `--features rayon`, also
//! `ParSliceReduce` (`par`).
//!
//! ```sh
//! taskset -c 2 cargo bench --bench reduce
//! cargo bench --bench reduce --features rayon
//! ```

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
#[cfg(feature = "rayon")]
use simdly::ParSliceReduce;
use simdly::{SliceMatMul, SliceReduce};

const LENS: &[usize] = &[64, 4_096, 262_144, 4_194_304];

/// One benchmark group per reduction of one slice: `simdly`, `scalar` and, with
/// the `rayon` feature, `par`.
macro_rules! reductions {
    ($c:ident, $T:ident, $x:ident; $($name:ident, $par:ident: |$s:ident| $scalar:expr;)*) => {
        $(
            let mut group = $c.benchmark_group(stringify!($name));
            for &n in LENS {
                let x = &$x[..n];
                group.throughput(Throughput::Elements(n as u64));
                group.bench_function(BenchmarkId::new(concat!("simdly_", stringify!($T)), n), |b| {
                    b.iter(|| SliceReduce::$name(black_box(x)))
                });
                group.bench_function(BenchmarkId::new(concat!("scalar_", stringify!($T)), n), |b| {
                    b.iter(|| {
                        let $s = black_box(x);
                        $scalar
                    })
                });
                #[cfg(feature = "rayon")]
                group.bench_function(BenchmarkId::new(concat!("par_", stringify!($T)), n), |b| {
                    b.iter(|| black_box(x).$par())
                });
            }
            group.finish();
        )*
    };
}

macro_rules! benches {
    ($name:ident, $T:ident) => {
        fn $name(c: &mut Criterion) {
            let max = LENS[LENS.len() - 1];
            // Both signs, no zero, and the extremes anywhere.
            let x: Vec<$T> = (0..max as u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as $T * 1e-5 - 83.0)
                .collect();
            let y: Vec<$T> = x.iter().rev().copied().collect();

            reductions! { c, $T, x;
                sum, par_sum: |x| x.iter().sum::<$T>();
                asum, par_asum: |x| x.iter().map(|x| x.abs()).sum::<$T>();
                nrm2, par_nrm2: |x| x.iter().map(|x| x * x).sum::<$T>().sqrt();
                amax, par_amax: |x| x.iter().fold(0.0, |m: $T, x| m.max(x.abs()));
                min, par_min: |x| x.iter().copied().reduce($T::min);
                max, par_max: |x| x.iter().copied().reduce($T::max);
                argmin, par_argmin: |x| {
                    let mut best = 0;
                    for (i, &v) in x.iter().enumerate() {
                        if v < x[best] {
                            best = i;
                        }
                    }
                    best
                };
                argmax, par_argmax: |x| {
                    let mut best = 0;
                    for (i, &v) in x.iter().enumerate() {
                        if v > x[best] {
                            best = i;
                        }
                    }
                    best
                };
            }

            let mut group = c.benchmark_group("dot");
            for &n in LENS {
                let (x, y) = (&x[..n], &y[..n]);
                group.throughput(Throughput::Elements(n as u64));
                group.bench_function(
                    BenchmarkId::new(concat!("simdly_", stringify!($T)), n),
                    |b| b.iter(|| black_box(x).dot(black_box(y))),
                );
                group.bench_function(
                    BenchmarkId::new(concat!("scalar_", stringify!($T)), n),
                    |b| {
                        b.iter(|| {
                            let (x, y) = (black_box(x), black_box(y));
                            x.iter().zip(y).map(|(x, y)| x * y).sum::<$T>()
                        })
                    },
                );
                group.bench_function(
                    BenchmarkId::new(concat!("matmul_", stringify!($T)), n),
                    |b| b.iter(|| black_box(x).matmul(black_box(y), 1, n, 1)[0]),
                );
                #[cfg(feature = "rayon")]
                group.bench_function(BenchmarkId::new(concat!("par_", stringify!($T)), n), |b| {
                    b.iter(|| black_box(x).par_dot(black_box(y)))
                });
            }
            group.finish();
        }
    };
}

benches!(reduce_f32, f32);
benches!(reduce_f64, f64);

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = reduce_f32, reduce_f64
}
criterion_main!(benches);
