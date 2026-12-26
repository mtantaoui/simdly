//! Tests of the slice reductions.

use std::format;
use std::vec::Vec;

use super::driver::{Extreme, ExtremeOp, Find, Fold, FoldOp, Kernel, Predicate};
use super::lanes::GreaterOrNanLanes;
use super::{
    AsumOp, DotOp, Greatest, Least, ReduceElement, SliceReduce, SumOp, Threads, arg_extreme,
    extreme, nrm2,
};
use crate::PARALLEL_CHUNK_SIZE as CHUNK;
use crate::testing::dd::{dd_add, dd_mul, norm_dd};
use crate::testing::{TestFloat, assert_same};

trait Real: ReduceElement + TestFloat {
    /// Accumulators of `sum`: part of its documentation.
    const W: usize;
    const EPSILON: f64;

    /// Sum with an operation of `sum`'s family, on every backend.
    fn sums<Op: FoldOp<1>>(x: &[Self]) -> Vec<(&'static str, Self)> {
        Self::run_sum_every_backend(|| Fold::<_, Op, 1>::new([x]))
    }

    fn dots(x: &[Self], y: &[Self]) -> Vec<(&'static str, Self)> {
        Self::run_every_backend(|| Fold::<_, DotOp, 2>::new([x, y]))
    }
}

impl Real for f32 {
    const W: usize = 64;
    const EPSILON: f64 = f32::EPSILON as f64;
}

impl Real for f64 {
    const W: usize = 32;
    const EPSILON: f64 = f64::EPSILON;
}

/// Pseudo-random numbers of both signs, over `2^±range`.
fn random<T: TestFloat>(n: usize, range: i32, seed: u64) -> Vec<T> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 32
    };
    (0..n)
        .map(|_| {
            let x = next() as f64 / 2f64.powi(31) - 1.0;
            let e = next() as i32 % (2 * range + 1) - range;
            T::from_f64(x * 2f64.powi(e))
        })
        .collect()
}

/// Every length up to a few blocks of every backend, and around the chunks'
/// boundaries.
fn lengths() -> impl Iterator<Item = usize> {
    (0..=3 * 128 + 1)
        .chain([CHUNK - 1, CHUNK, CHUNK + 1])
        .chain([2, 3, 5, 7, 8, 11].map(|c| c * CHUNK - 77))
}

/// The documented order of `sum`, one element at a time.
fn sum_model<T: Real>(x: &[T]) -> T {
    let chunks = x.len().div_ceil(CHUNK);
    if chunks > 1 {
        let mut left = 1;
        while 2 * left < chunks {
            left *= 2;
        }
        let (a, b) = x.split_at(left * CHUNK);
        return sum_model(a) + sum_model(b);
    }
    let mut partial = std::vec![T::from_f64(0.0); T::W];
    for (i, &x) in x.iter().enumerate() {
        partial[i % T::W] = partial[i % T::W] + x;
    }
    while partial.len() > 1 {
        let (lo, hi) = partial.split_at(partial.len() / 2);
        partial = lo.iter().zip(hi).map(|(&a, &b)| a + b).collect();
    }
    partial[0]
}

fn check_sum_order<T: Real>() {
    for n in lengths() {
        let x = random::<T>(n, 20, n as u64);
        let want = sum_model(&x);
        for (backend, got) in T::sums::<SumOp>(&x) {
            assert_same(&[got], &[want], &format!("sum {} {backend} n={n}", T::NAME));
        }
        let abs: Vec<T> = x.iter().map(|x| x.abs()).collect();
        let want = sum_model(&abs);
        for (backend, got) in T::sums::<AsumOp>(&x) {
            assert_same(
                &[got],
                &[want],
                &format!("asum {} {backend} n={n}", T::NAME),
            );
        }
    }
}

/// Every backend adds in the documented order, so they all agree.
#[test]
fn sum_has_the_same_bits_on_every_backend() {
    check_sum_order::<f32>();
    check_sum_order::<f64>();
}

/// The documented `d(W)`.
fn depth(n: usize, lanes: usize) -> f64 {
    let log2 = |n: usize| n.next_power_of_two().ilog2() as usize;
    let depth = n.min(CHUNK).div_ceil(lanes) + log2(lanes) + log2(n.div_ceil(CHUNK));
    n.min(depth) as f64
}

/// The accumulators of `dot` and `nrm2` on `backend`.
fn lanes<T>(backend: &str) -> usize {
    let bytes = match backend {
        "scalar" => size_of::<T>(),
        "avx2" => 32,
        "avx512" => 64,
        _ => 16,
    };
    8 * bytes / size_of::<T>()
}

/// `|got − want| ≤ bound`, `want` in double-double.
fn assert_near<T: Real>(got: T, want: (f64, f64), bound: f64, what: &str) {
    let error = ((got.to_f64() - want.0) - want.1).abs();
    assert!(error <= bound, "{what}: error {error:e} > {bound:e}");
}

fn check_bounds<T: Real>() {
    for n in lengths() {
        // Terms that cancel almost entirely, then terms that do not.
        for cancel in [true, false] {
            let mut x = random::<T>(n, 8, 1 + n as u64);
            let mut y = random::<T>(n, 8, 2 + n as u64);
            if cancel {
                for i in n / 2 + 1..n {
                    x[i] = T::from_f64(-x[i - n / 2 - 1].to_f64());
                    y[i] = y[i - n / 2 - 1];
                }
            }
            let what = |op, backend| format!("{op} {} {backend} n={n} cancel={cancel}", T::NAME);

            let sum = |f: &dyn Fn(f64, f64) -> (f64, f64)| {
                x.iter().zip(&y).fold((0.0, 0.0), |acc, (x, y)| {
                    dd_add(acc, f(x.to_f64(), y.to_f64()))
                })
            };
            let want = sum(&|x, _| (x, 0.0));
            let magnitude = sum(&|x, _| (x.abs(), 0.0)).0;
            for (backend, got) in T::sums::<SumOp>(&x) {
                let bound = depth(n, T::W) * T::EPSILON * magnitude;
                assert_near(got, want, bound, &what("sum", backend));
            }
            let want = sum(&|x, y| dd_mul((x, 0.0), (y, 0.0)));
            let magnitude = sum(&|x, y| ((x * y).abs(), 0.0)).0;
            for (backend, got) in T::dots(&x, &y) {
                let d = depth(n, lanes::<T>(backend)) + 1.0;
                assert_near(got, want, d * T::EPSILON * magnitude, &what("dot", backend));
            }
        }
    }
}

#[test]
fn errors_are_within_the_documented_bounds() {
    check_bounds::<f32>();
    check_bounds::<f64>();
}

fn check_special<T: Real>() {
    let [zero, neg_zero, inf, neg_inf, nan, ..] = T::SPECIAL;
    let one = T::from_f64(1.0);
    let check = |x: &[T], want: T| {
        let ones = std::vec![one; x.len()];
        for (backend, got) in T::sums::<SumOp>(x).into_iter().chain(T::dots(x, &ones)) {
            assert_same(&[got], &[want], &format!("{} {backend} {x:?}", T::NAME));
        }
    };
    check(&[], zero);
    for n in [1, 2, 3, 7, 8, 64, 130] {
        check(&std::vec![neg_zero; n], zero);
        for i in 0..n {
            for (value, want) in [(inf, inf), (neg_inf, neg_inf), (nan, nan)] {
                let mut x = std::vec![one; n];
                x[i] = value;
                check(&x, want);
                if n > 1 {
                    x[(i + 1) % n] = inf;
                    let want = if value.bits() == inf.bits() { inf } else { nan };
                    check(&x, want);
                }
            }
        }
    }
}

#[test]
fn special_values() {
    check_special::<f32>();
    check_special::<f64>();
}

/// Backend number `I`, in the order of `run_every_backend`: runs the functions
/// made of several loops on one backend.
struct Only<const I: usize>;

impl<const I: usize> Only<I> {
    fn run<T: Real, K: Kernel<T>>(kernel: impl Fn() -> K) -> K::Output {
        T::run_every_backend(kernel).swap_remove(I).1
    }
}

impl<T: Real, const I: usize> Threads<T> for Only<I> {
    fn fold<Op: FoldOp<1>>(x: &[T]) -> T {
        Self::run(|| Fold::<_, Op, 1>::new([x]))
    }

    fn extreme<Op: ExtremeOp>(x: &[T]) -> T {
        Self::run(|| Extreme::<_, Op>::new(x))
    }

    fn any<P: Predicate>(x: &[T], target: T) -> bool {
        Self::run(|| Find::<_, P>::new(x, target)).is_some()
    }

    fn chunk_extreme<Op: ExtremeOp>(x: &[T]) -> (usize, T) {
        let mut best = (0, T::from_f32(Op::START));
        for (c, x) in x.chunks(CHUNK).enumerate() {
            let value = Self::extreme::<Op>(x);
            if Op::apply(value, best.1).to_f64() != best.1.to_f64() {
                best = (c, value);
            }
        }
        best
    }

    fn find<P: Predicate>(x: &[T], target: T) -> Option<usize> {
        Self::run(|| Find::<_, P>::new(x, target))
    }
}

/// `$check::<T, Only<I>>(backend, args)` for every backend.
macro_rules! on_every_backend {
    ($check:ident::<$T:ty>($($arg:expr),*)) => {{
        let names = <$T>::run_every_backend(|| Extreme::<_, GreaterOrNanLanes>::new(&[]));
        for (i, (backend, _)) in names.iter().enumerate() {
            match i {
                0 => $check::<$T, Only<0>>(backend, $($arg),*),
                1 => $check::<$T, Only<1>>(backend, $($arg),*),
                2 => $check::<$T, Only<2>>(backend, $($arg),*),
                3 => $check::<$T, Only<3>>(backend, $($arg),*),
                _ => unreachable!("add a backend here"),
            }
        }
    }};
}

fn check_nrm2<T: Real, On: Threads<T>>(backend: &str, x: &[T]) {
    let n = x.len();
    let wide: Vec<f64> = x.iter().map(|x| x.to_f64()).collect();
    let (hi, lo, k) = norm_dd(&wide);
    let got = nrm2::<T, On>(x).to_f64();
    // In units of `2^k`, so that nothing underflows.
    let scale = |x: f64| x * 2f64.powi(-k / 2) * 2f64.powi(-(k - k / 2));
    let bound = (depth(n, lanes::<T>(backend)) / 2.0 + 2.0) * T::EPSILON * hi;
    let subnormal = scale(T::from_bits64(1).to_f64());
    let error = ((scale(got) - hi) - lo).abs();
    let what = format!("nrm2 {} {backend} n={n} 2^{k}", T::NAME);
    assert!(
        error <= bound + subnormal,
        "{what}: error {error:e} > {bound:e}"
    );
}

fn check_nrm2_scales<T: Real>(max: i32, min: i32) {
    for n in lengths() {
        // Ordinary numbers, then ones whose squares overflow or underflow, all
        // or only some.
        let half = [
            max / 2 - 2,
            min / 2 - 2,
            min / 2 + 12,
            max / 2 - 30,
            min + 60,
        ];
        for e in [0, max - 40, min + 12].into_iter().chain(half) {
            if n > 200 && n % 7 != 0 && n < CHUNK - 1 {
                continue;
            }
            let x: Vec<T> = random::<f64>(n, 4, n as u64 + 9)
                .iter()
                .map(|x| T::from_f64(x * 2f64.powi(e)))
                .collect();
            on_every_backend!(check_nrm2::<T>(&x));
        }
    }
}

/// Where the direct sum of squares is not accurate: squares that overflow, or
/// that underflow without all being 0.
#[test]
fn nrm2_is_accurate_at_every_scale() {
    check_nrm2_scales::<f32>(127, -149);
    check_nrm2_scales::<f64>(1023, -1074);
    on_every_backend!(check_nrm2::<f64>(&[3e-162, 4e-162]));
    on_every_backend!(check_nrm2::<f64>(&[f64::MAX, 1.0]));
    on_every_backend!(check_nrm2::<f32>(&[f32::MAX / 2.0; 3]));
    on_every_backend!(check_nrm2::<f32>(&[1e-45, 1e-20, 1e10]));
}

fn check_nrm2_special<T: Real, On: Threads<T>>(backend: &str) {
    let [zero, neg_zero, inf, neg_inf, nan, ..] = T::SPECIAL;
    let one = T::from_f64(1.0);
    let max = T::from_bits64(inf.bits() - 1);
    for (x, want) in [
        (&[][..], zero),
        (&[neg_zero, zero], zero),
        (&[inf, one], inf),
        (&[one, neg_inf], inf),
        (&[nan, one, inf], inf),
        (&[neg_inf, nan], inf),
        (&[one, nan], nan),
        (&[max, nan], nan),
        (&[max], max),
        (&[max, max], inf),
        (&[T::from_bits64(1)], T::from_bits64(1)),
    ] {
        let what = format!("nrm2 {} {backend} {x:?}", T::NAME);
        assert_same(&[nrm2::<T, On>(x)], &[want], &what);
    }
}

#[test]
fn nrm2_special_values() {
    on_every_backend!(check_nrm2_special::<f32>());
    on_every_backend!(check_nrm2_special::<f64>());
}

/// The first index of the best element that is not NaN, `better(a, b)` telling
/// whether `a` replaces an earlier `b`.
fn best<T: Real>(x: &[T], better: impl Fn(f64, f64) -> bool) -> Option<usize> {
    (0..x.len())
        .filter(|&i| !TestFloat::is_nan(x[i]))
        .reduce(|a, b| {
            if better(x[b].to_f64(), x[a].to_f64()) {
                b
            } else {
                a
            }
        })
}

/// `min`, `max`, `argmin`, `argmax` and `amax` of `x` against scalar loops.
fn check_extremes<T: Real, On: Threads<T>>(backend: &str, x: &[T]) {
    let what = |name| format!("{name} {} {backend} n={}", T::NAME, x.len());
    let assert_value = |got: Option<T>, want: Option<usize>, name| {
        assert_eq!(got.is_some(), want.is_some(), "{}", what(name));
        if let (Some(got), Some(i)) = (got, want) {
            assert_same(&[got], &[x[i]], &what(name));
        }
    };
    // Ties go to the first; the values also order the zeros.
    let negative = f64::is_sign_negative;
    let least = |a: f64, b: f64| a < b || (a == b && negative(a) && !negative(b));
    let greatest = |a: f64, b: f64| a > b || (a == b && !negative(a) && negative(b));
    assert_value(extreme::<T, Least, On>(x), best(x, least), "min");
    assert_value(extreme::<T, Greatest, On>(x), best(x, greatest), "max");
    let got = arg_extreme::<T, Least, On>(x);
    assert_eq!(got, best(x, |a, b| a < b), "{}", what("argmin"));
    let got = arg_extreme::<T, Greatest, On>(x);
    assert_eq!(got, best(x, |a, b| a > b), "{}", what("argmax"));

    let abs: Vec<T> = x.iter().map(|x| x.abs()).collect();
    let want = match abs.iter().position(|x| TestFloat::is_nan(*x)) {
        Some(i) => abs[i],
        None => best(&abs, |a, b| a > b).map_or(T::from_f64(0.0), |i| abs[i]),
    };
    assert_same(
        &[On::extreme::<GreaterOrNanLanes>(x)],
        &[want],
        &what("amax"),
    );
}

fn check_extremes_everywhere<T: Real>() {
    let [zero, neg_zero, inf, neg_inf, nan, tiny, neg_tiny, one] = T::SPECIAL;
    let signaling = T::from_bits64(inf.bits() | 1);
    let specials = [
        zero, neg_zero, inf, neg_inf, nan, signaling, tiny, neg_tiny, one,
    ];
    for n in lengths() {
        let mut x = random::<T>(n, 20, n as u64);
        on_every_backend!(check_extremes::<T>(&x));
        // Few distinct values: ties.
        for x in &mut x {
            *x = T::from_f64(x.to_f64().clamp(-2.0, 2.0).round());
        }
        on_every_backend!(check_extremes::<T>(&x));
    }
    // One special value, at every position, among copies of another.
    for n in [1, 2, 3, 4, 5, 8, 9, 16, 17, 31, 64, 67, 130] {
        for fill in specials {
            let mut x = std::vec![fill; n];
            for i in 0..n {
                for other in specials {
                    x[i] = other;
                    on_every_backend!(check_extremes::<T>(&x));
                }
                x[i] = fill;
            }
        }
    }
    // Around the chunks' boundaries.
    let n = 3 * CHUNK + 5;
    for fill in [nan, inf, neg_inf, zero, one] {
        let mut x = std::vec![fill; n];
        for i in [0, CHUNK - 1, CHUNK, 2 * CHUNK + 1, n - 1] {
            for other in specials {
                x[i] = other;
                on_every_backend!(check_extremes::<T>(&x));
            }
            x[i] = fill;
        }
    }
}

#[test]
fn extremes_f32() {
    check_extremes_everywhere::<f32>();
}

#[test]
fn extremes_f64() {
    check_extremes_everywhere::<f64>();
}

#[test]
fn public_methods() {
    let x: Vec<f64> = (0..1000).map(f64::from).collect();
    assert_eq!(x.sum(), 499_500.0);
    assert_eq!(x.dot(&x), 332_833_500.0);
    assert_eq!(x.nrm2(), 332_833_500_f64.sqrt());
    let x = [1.0_f32, -4.0, 3.0, -4.0];
    assert_eq!((x.sum(), x.asum(), x.amax()), (-4.0, 12.0, 4.0));
    assert_eq!((x.min(), x.max()), (Some(-4.0), Some(3.0)));
    assert_eq!((x.argmin(), x.argmax()), (Some(1), Some(2)));
}

#[test]
#[should_panic(expected = "length mismatch")]
fn dot_rejects_different_lengths() {
    [1.0_f32, 2.0].dot(&[1.0]);
}

#[cfg(feature = "rayon")]
mod parallel {
    use super::*;
    use crate::ParSliceReduce;

    const THRESHOLD: usize = crate::PARALLEL_EXT_THRESHOLD;

    fn check<T: Real>(x: &[T], what: &str)
    where
        [T]: SliceReduce<T> + ParSliceReduce<T>,
    {
        let what = format!("{what} {} n={}", T::NAME, x.len());
        let y = random::<T>(x.len(), 20, 4);
        let some = |x: Option<T>| x.map(|x| x.bits());
        assert_same(&[x.par_sum()], &[x.sum()], &format!("par_sum {what}"));
        assert_same(&[x.par_asum()], &[x.asum()], &format!("par_asum {what}"));
        assert_same(&[x.par_dot(&y)], &[x.dot(&y)], &format!("par_dot {what}"));
        assert_same(&[x.par_nrm2()], &[x.nrm2()], &format!("par_nrm2 {what}"));
        assert_same(&[x.par_amax()], &[x.amax()], &format!("par_amax {what}"));
        assert_eq!(some(x.par_min()), some(x.min()), "par_min {what}");
        assert_eq!(some(x.par_max()), some(x.max()), "par_max {what}");
        assert_eq!(x.par_argmin(), x.argmin(), "par_argmin {what}");
        assert_eq!(x.par_argmax(), x.argmax(), "par_argmax {what}");
    }

    fn check_all<T: Real>()
    where
        [T]: SliceReduce<T> + ParSliceReduce<T>,
    {
        for n in [
            0,
            100,
            THRESHOLD,
            THRESHOLD + 1,
            37 * CHUNK,
            45 * CHUNK + 5,
            64 * CHUNK + 1,
            71 * CHUNK - 3,
        ] {
            check(&random::<T>(n, 20, 3), "random");
        }
        let n = 33 * CHUNK + 9;
        let [zero, neg_zero, inf, neg_inf, nan, tiny, ..] = T::SPECIAL;
        // Every slow path, and ties between chunks.
        for fill in [zero, neg_zero, inf, neg_inf, nan, tiny, T::from_f64(1e30)] {
            let mut x = std::vec![fill; n];
            check(&x, "constant");
            for other in [zero, neg_zero, inf, neg_inf, nan] {
                x[7 * CHUNK + 3] = other;
                x[20 * CHUNK] = other;
                check(&x, "two others");
            }
        }
    }

    #[test]
    fn same_results_as_on_one_thread_f32() {
        check_all::<f32>();
    }

    #[test]
    fn same_results_as_on_one_thread_f64() {
        check_all::<f64>();
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn par_dot_rejects_different_lengths() {
        [1.0_f32, 2.0].par_dot(&[1.0]);
    }
}
