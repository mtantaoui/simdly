//! Matrix products on every backend this CPU supports, against a
//! double-double reference, with the documented bound
//! `|error| ≤ k · ε · Σₚ |a_ip · b_pj|` (plus slack for the final rounding
//! and unfused backends).

use std::vec::Vec;

use super::blocking::Blocking;
use super::view::{MatMut, MatRef};
use super::{Accum, MatMulElement, SliceMatMul, Strategy};
use crate::Backend;
use crate::testing::TestFloat;
use crate::testing::dd::{dd_add, dd_mul};

const BACKENDS: [Backend; 6] = [
    Backend::Scalar,
    Backend::Sse41,
    Backend::Avx2,
    Backend::Avx512,
    Backend::Neon,
    Backend::Wasm,
];

trait Element: MatMulElement + TestFloat {
    const EPS: f64;
}

impl Element for f32 {
    const EPS: f64 = f32::EPSILON as f64;
}

impl Element for f64 {
    const EPS: f64 = f64::EPSILON;
}

/// Values in `[−1, 1)` from a xorshift generator.
fn random<T: Element>(len: usize, seed: u64) -> Vec<T> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            T::from_f64((state >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
        })
        .collect()
}

/// A matrix stored row-major or column-major, with its view.
struct Matrix<T> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
    col_major: bool,
}

impl<T: Copy> Matrix<T> {
    fn new(data: Vec<T>, rows: usize, cols: usize, col_major: bool) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self {
            data,
            rows,
            cols,
            col_major,
        }
    }

    fn view(&self) -> MatRef<'_, T> {
        if self.col_major {
            MatRef::new(&self.data, self.rows, self.cols, 1, self.rows)
        } else {
            MatRef::row_major(&self.data, self.rows, self.cols)
        }
    }

    fn get(&self, i: usize, j: usize) -> T {
        self.data[if self.col_major {
            i + j * self.rows
        } else {
            i * self.cols + j
        }]
    }
}

/// `c0 + a · b` (`c0` column-major, may be absent) to about 106 bits, and
/// `|c0| + Σ |a·b|`, per element, column-major.
fn reference<T: Element>(a: &Matrix<T>, b: &Matrix<T>, c0: Option<&[T]>) -> (Vec<f64>, Vec<f64>) {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    let mut sums = Vec::with_capacity(m * n);
    let mut sizes = Vec::with_capacity(m * n);
    for j in 0..n {
        for i in 0..m {
            let init = c0.map_or(0.0, |c| c[i + j * m].to_f64());
            let mut sum = (init, 0.0);
            let mut size = init.abs();
            for p in 0..k {
                let (x, y) = (a.get(i, p).to_f64(), b.get(p, j).to_f64());
                sum = dd_add(sum, dd_mul((x, 0.0), (y, 0.0)));
                size += (x * y).abs();
            }
            sums.push(sum.0 + sum.1);
            sizes.push(size);
        }
    }
    (sums, sizes)
}

/// `got` (column-major) is within the bound of the reference.
fn assert_close<T: Element>(what: &str, got: &[T], (sums, sizes): &(Vec<f64>, Vec<f64>), k: usize) {
    let bound = (k + 2) as f64 * T::EPS;
    for (idx, (&g, (&want, &size))) in got.iter().zip(sums.iter().zip(sizes)).enumerate() {
        let err = (g.to_f64() - want).abs();
        assert!(
            err <= bound * size,
            "{what}, element {idx}: got {g:?}, want {want}, error {err:e} > {:e}",
            bound * size,
        );
    }
}

/// `Auto` without block sizes, the packed nest with them.
fn strategy(blocking: Option<Blocking>) -> Strategy {
    blocking.map_or(Strategy::Auto, |b| Strategy::Packed(Some(b)))
}

/// `c = a · b` (or `c += a · b`) on every available backend, column-major
/// destination, checked against the reference.
fn check_product<T: Element>(a: &Matrix<T>, b: &Matrix<T>, blocking: Option<Blocking>, seed: u64) {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    let c0: Vec<T> = random(m * n, seed);
    let replace = reference(a, b, None);
    let add = reference(a, b, Some(&c0));
    for backend in BACKENDS {
        let what = std::format!(
            "{} {backend} {m}×{k}·{k}×{n} a{} b{} {blocking:?}",
            T::NAME,
            if a.col_major { "ᶜ" } else { "ʳ" },
            if b.col_major { "ᶜ" } else { "ʳ" },
        );
        // `Replace` must not read the destination: start it with NaNs.
        let mut c = std::vec![T::from_f64(f64::NAN); m * n];
        let dst = MatMut::new(&mut c, m, n, 1, m);
        if !T::gemm_on(
            backend,
            dst,
            a.view(),
            b.view(),
            Accum::Replace,
            strategy(blocking),
        ) {
            continue;
        }
        assert_close(&std::format!("{what} replace"), &c, &replace, k);

        let mut c = c0.clone();
        let dst = MatMut::new(&mut c, m, n, 1, m);
        T::gemm_on(
            backend,
            dst,
            a.view(),
            b.view(),
            Accum::Add,
            strategy(blocking),
        );
        assert_close(&std::format!("{what} add"), &c, &add, k);
    }
}

/// Sizes around every tile edge: `MR` is 4, 8, 16 or 32 and `NR` 4, 6 or
/// 12.
const DIMS: [usize; 18] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 31, 32, 33];

fn every_shape<T: Element>() {
    let mut seed = 1;
    for m in DIMS {
        for k in DIMS {
            for n in DIMS {
                seed += 1;
                let a = Matrix::new(random::<T>(m * k, seed), m, k, false);
                let b = Matrix::new(random::<T>(k * n, !seed), k, n, false);
                // The shortcuts for small and thin products, then the packed
                // loop nest.
                check_product(&a, &b, None, seed);
                check_product(&a, &b, Some(DEFAULT_BLOCKS), seed);
            }
        }
    }
}

/// Blocks larger than the small products tested: passing any blocking
/// forces the packed loop nest, and with these each product is one block.
const DEFAULT_BLOCKS: Blocking = Blocking {
    mc: 128,
    kc: 512,
    nc: 4096,
};

/// Small products are multiplied in place, without packing; the results
/// must be the packed nest's, bit for bit (the tiles and the order of the
/// sums are the same), as `par_` relies on.
fn in_place_matches_packed<T: Element>() {
    let mut seed = 3000;
    for (m, k, n) in [
        (2, 3, 2),
        (17, 40, 23),
        (64, 512, 64),
        (33, 100, 7),
        (16, 1, 6),
    ] {
        seed += 1;
        let a = Matrix::new(random::<T>(m * k, seed), m, k, false);
        let b = Matrix::new(random::<T>(k * n, !seed), k, n, false);
        for backend in BACKENDS {
            let mut results = std::vec::Vec::new();
            for blocking in [None, Some(DEFAULT_BLOCKS)] {
                let mut c = std::vec![T::from_f64(0.0); m * n];
                let dst = MatMut::new(&mut c, m, n, 1, m);
                if T::gemm_on(
                    backend,
                    dst,
                    a.view(),
                    b.view(),
                    Accum::Replace,
                    strategy(blocking),
                ) {
                    results.push(c);
                }
            }
            if let [in_place, packed] = &results[..] {
                let what = std::format!("{} {backend} {m}×{k}×{n}", T::NAME);
                crate::testing::assert_same(in_place, packed, &what);
            }
        }
    }
}

#[test]
fn in_place_matches_packed_f32() {
    in_place_matches_packed::<f32>();
}

#[test]
fn in_place_matches_packed_f64() {
    in_place_matches_packed::<f64>();
}

/// Matrix–vector products, long enough for several tiles and partial
/// registers, both ways round and with both layouts.
fn thin<T: Element>() {
    let mut seed = 4000;
    for (m, k, n) in [
        (1, 300, 1),
        (1, 77, 45),
        (300, 77, 1),
        (129, 5, 1),
        (1, 5, 130),
        (2, 300, 1),
    ] {
        for a_col in [false, true] {
            for b_col in [false, true] {
                seed += 1;
                let a = Matrix::new(random::<T>(m * k, seed), m, k, a_col);
                let b = Matrix::new(random::<T>(k * n, !seed), k, n, b_col);
                check_product(&a, &b, None, seed);
            }
        }
    }
}

#[test]
fn thin_f32() {
    thin::<f32>();
}

#[test]
fn thin_f64() {
    thin::<f64>();
}

#[test]
fn every_shape_f32() {
    every_shape::<f32>();
}

#[test]
fn every_shape_f64() {
    every_shape::<f64>();
}

/// Tiny blocks, so that shapes of a few dozen run every loop of the nest
/// several times, and later passes over `k` add to the earlier ones.
fn small_blocks<T: Element>() {
    let blockings = [
        Blocking {
            mc: 16,
            kc: 3,
            nc: 12,
        },
        Blocking {
            mc: 5,
            kc: 1,
            nc: 7,
        },
        Blocking {
            mc: 32,
            kc: 7,
            nc: 6,
        },
    ];
    let mut seed = 1000;
    for blocking in blockings {
        for (m, k, n) in [
            (1, 1, 1),
            (17, 9, 13),
            (40, 23, 29),
            (64, 30, 50),
            (33, 64, 7),
        ] {
            seed += 1;
            let a = Matrix::new(random::<T>(m * k, seed), m, k, false);
            let b = Matrix::new(random::<T>(k * n, !seed), k, n, false);
            check_product(&a, &b, Some(blocking), seed);
        }
    }
}

#[test]
fn small_blocks_f32() {
    small_blocks::<f32>();
}

#[test]
fn small_blocks_f64() {
    small_blocks::<f64>();
}

/// Every combination of row- and column-major operands, which takes the
/// strided packing paths, also with block boundaries.
fn layouts<T: Element>() {
    let mut seed = 2000;
    for (m, k, n) in [(19, 11, 23), (37, 70, 29)] {
        for a_col in [false, true] {
            for b_col in [false, true] {
                for blocking in [
                    None,
                    Some(Blocking {
                        mc: 16,
                        kc: 8,
                        nc: 12,
                    }),
                ] {
                    seed += 1;
                    let a = Matrix::new(random::<T>(m * k, seed), m, k, a_col);
                    let b = Matrix::new(random::<T>(k * n, !seed), k, n, b_col);
                    check_product(&a, &b, blocking, seed);
                }
            }
        }
    }
}

#[test]
fn layouts_f32() {
    layouts::<f32>();
}

#[test]
fn layouts_f64() {
    layouts::<f64>();
}

/// One product larger than the default blocks in every dimension.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow without optimisations")]
fn larger_than_the_blocks() {
    let (m, k, n) = (300, 1100, 4200);
    let a = Matrix::new(random::<f32>(m * k, 7), m, k, false);
    let b = Matrix::new(random::<f32>(k * n, 8), k, n, false);
    check_product(&a, &b, None, 9);
}

/// The public, row-major API agrees with the plain triple loop.
#[test]
fn row_major_api() {
    let (m, k, n) = (7, 5, 3);
    let a: Vec<f64> = random(m * k, 1);
    let b: Vec<f64> = random(k * n, 2);
    let mut want = std::vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            want[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    let close =
        |got: &[f64], want: &[f64]| got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-14);
    assert!(close(&a.matmul(&b, m, k, n), &want));

    let mut out = std::vec![f64::NAN; m * n];
    a.matmul_into(&b, &mut out, m, k, n);
    assert!(close(&out, &want));

    let mut out = std::vec![1.0; m * n];
    a.matmul_add_into(&b, &mut out, m, k, n);
    let want_plus_one: Vec<f64> = want.iter().map(|w| w + 1.0).collect();
    assert!(close(&out, &want_plus_one));
}

/// `k = 0`: the product is all zeros.
#[test]
fn empty_sum() {
    let mut out = [f32::NAN; 6];
    [0.0_f32; 0].matmul_into(&[], &mut out, 2, 0, 3);
    assert_eq!(out, [0.0; 6]);
    let mut out = [5.0_f32; 6];
    [0.0_f32; 0].matmul_add_into(&[], &mut out, 2, 0, 3);
    assert_eq!(out, [5.0; 6]);
}

/// NaN and infinities propagate as in the plain loop.
#[test]
fn special_values() {
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    // Row i of A meets column j of B; each case is one row and one column.
    let cases: [([f32; 2], [f32; 2], f32); 5] = [
        ([1.0, nan], [1.0, 1.0], nan),
        ([inf, 1.0], [1.0, 1.0], inf),
        ([inf, 1.0], [0.0, 1.0], nan),  // ∞ · 0
        ([inf, inf], [1.0, -1.0], nan), // ∞ − ∞
        ([-inf, 2.0], [1.0, 3.0], -inf),
    ];
    for (backend, strategy) in BACKENDS
        .into_iter()
        .flat_map(|b| [(b, Strategy::Auto), (b, Strategy::Packed(None))])
    {
        for (a, b, want) in cases {
            let mut c = [0.0_f32];
            let a_view = MatRef::row_major(&a, 1, 2);
            let b_view = MatRef::row_major(&b, 2, 1);
            if !f32::gemm_on(
                backend,
                MatMut::new(&mut c, 1, 1, 1, 1),
                a_view,
                b_view,
                Accum::Replace,
                strategy,
            ) {
                continue;
            }
            let same = c[0] == want || (c[0].is_nan() && want.is_nan());
            assert!(same, "{backend}: {a:?} · {b:?} = {}, want {want}", c[0]);
        }
    }
    // A NaN or infinity in one element must not leak into the others
    // through the zero padding of a partial tile.
    let mut a = [1.0_f32; 3 * 2];
    a[0] = inf;
    let b = [1.0_f32, f32::NAN, 1.0, 1.0]; // 2 × 2; column 1 holds the NaN
    let c = a.matmul(&b, 3, 2, 2);
    assert_eq!(c[0], inf);
    assert!(c[1].is_nan() && c[3].is_nan() && c[5].is_nan());
    assert_eq!([c[2], c[4]], [2.0, 2.0]);
}

#[test]
#[should_panic(expected = "length is not m · k")]
fn rejects_a_short_left_matrix() {
    [1.0_f32; 5].matmul(&[1.0; 6], 2, 3, 2);
}

#[test]
#[should_panic(expected = "length is not k · n")]
fn rejects_a_short_right_matrix() {
    [1.0_f32; 6].matmul(&[1.0; 5], 2, 3, 2);
}

#[test]
#[should_panic(expected = "length is not m · n")]
fn rejects_a_short_output() {
    [1.0_f64; 6].matmul_into(&[1.0; 6], &mut [0.0; 3], 2, 3, 2);
}

#[test]
#[should_panic(expected = "overflows")]
fn rejects_overflowing_sizes() {
    [0.0_f32; 0].matmul(&[], usize::MAX, 2, 0);
}
