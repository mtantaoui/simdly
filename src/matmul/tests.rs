//! Matrix products on every backend this CPU supports, against a
//! double-double reference, with the documented bounds.

use std::vec::Vec;

use super::blocking::Blocking;
use super::view::{MatMut, MatRef};
use super::{MatMulElement, Product, SliceMatMul, Strategy};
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

    /// The transpose, of the same elements.
    fn transposed(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            col_major: !self.col_major,
            ..self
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

/// Values of `(α, β)`: `SliceMatMul`'s two, then others.
const SCALES: [(f64, f64); 4] = [(1.0, 0.0), (1.0, 1.0), (-1.0, 0.0), (0.7, -1.3)];
/// [`SCALES`] without scaling, for the tests of the kernel, which does none.
const UNSCALED: &[(f64, f64)] = &[SCALES[0], SCALES[1]];

/// `a · b`, to about 106 bits for `f64`, and the sum of the magnitudes of its
/// terms, per element, column-major; and a `c0`, to check `α · a · b + β · c0`
/// for any `(α, β)`.
struct Reference<T> {
    c0: Vec<T>,
    products: Vec<((f64, f64), f64)>,
}

impl<T: Element> Reference<T> {
    fn new(a: &Matrix<T>, b: &Matrix<T>, c0: Vec<T>) -> Self {
        let mut products = Vec::with_capacity(c0.len());
        for j in 0..b.cols {
            for i in 0..a.rows {
                let (mut sum, mut size) = ((0.0, 0.0), 0.0);
                for p in 0..a.cols {
                    let (x, y) = (a.get(i, p).to_f64(), b.get(p, j).to_f64());
                    if T::EPS > 1e-10 {
                        // Products of `f32` are exact in `f64`, and their sum
                        // in `f64` is far more accurate than the bound.
                        sum.0 += x * y;
                    } else {
                        sum = dd_add(sum, dd_mul((x, 0.0), (y, 0.0)));
                    }
                    size += (x * y).abs();
                }
                products.push((sum, size));
            }
        }
        Self { c0, products }
    }

    /// `got` (column-major) is `α · a · b + β · c0`, within the bound of
    /// `crate::matrix` for sums of `k` terms.
    fn assert_close(
        &self,
        what: impl Fn() -> std::string::String,
        got: &[T],
        (alpha, beta): (T, T),
        k: usize,
    ) {
        let (alpha, beta) = (alpha.to_f64(), beta.to_f64());
        let bound = (k + 1) as f64 * T::EPS;
        for (idx, (&g, (&c0, &(sum, size)))) in got
            .iter()
            .zip(self.c0.iter().zip(&self.products))
            .enumerate()
        {
            let c0 = c0.to_f64();
            let want = dd_add(dd_mul(sum, (alpha, 0.0)), dd_mul((c0, 0.0), (beta, 0.0)));
            let err = ((g.to_f64() - want.0) - want.1).abs();
            let bound = bound * (size * alpha.abs() + (beta * c0).abs());
            assert!(
                err <= bound,
                "{}, element {idx}: got {g:?}, want {}, error {err:e} > {bound:e}",
                what(),
                want.0,
            );
        }
    }
}

/// Runs `product` on `backend`, packed with the given block sizes if any;
/// `false` if the CPU does not support it.
fn run_on<T: Element>(
    backend: Backend,
    product: Option<Product<'_, T>>,
    blocking: Option<Blocking>,
) -> bool {
    let Some(p) = product else {
        return backend.is_available();
    };
    let strategy = blocking.map_or(p.strategy, |b| Strategy::Packed(Some(b)));
    T::gemm_on(backend, p.dst, p.lhs, p.rhs, p.update, strategy)
}

/// `c = α · a · b + β · c` on every available backend, for [`SCALES`] and a
/// column-major `c`, checked against the reference.
fn check_product<T: Element>(a: &Matrix<T>, b: &Matrix<T>, blocking: Option<Blocking>, seed: u64) {
    check_scaled(a, b, blocking, &SCALES, seed);
}

/// [`check_product`] for these `(α, β)`.
fn check_scaled<T: Element>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    blocking: Option<Blocking>,
    scales: &[(f64, f64)],
    seed: u64,
) {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    let reference = Reference::new(a, b, random(m * n, seed));
    for backend in BACKENDS {
        for &(alpha, beta) in scales {
            // `β = 0` must not read the destination: start it with NaNs.
            let mut c = if beta == 0.0 {
                std::vec![T::from_f64(f64::NAN); m * n]
            } else {
                reference.c0.clone()
            };
            let scales = (T::from_f64(alpha), T::from_f64(beta));
            let dst = MatMut::col_major(&mut c, m, n);
            let product = Product::gemm(scales.0, a.view(), b.view(), scales.1, dst);
            if !run_on(backend, product, blocking) {
                break;
            }
            let what = || {
                std::format!(
                    "{} {backend} {alpha} · {m}×{k}·{k}×{n} + {beta} · c, a{} b{} {blocking:?}",
                    T::NAME,
                    if a.col_major { "ᶜ" } else { "ʳ" },
                    if b.col_major { "ᶜ" } else { "ʳ" },
                )
            };
            reference.assert_close(what, &c, scales, k);
        }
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
                check_scaled(&a, &b, None, UNSCALED, seed);
                check_scaled(&a, &b, Some(DEFAULT_BLOCKS), UNSCALED, seed);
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
                let zero = T::from_f64(0.0);
                let mut c = std::vec![zero; m * n];
                let dst = MatMut::col_major(&mut c, m, n);
                let product = Product::gemm(T::ONE, a.view(), b.view(), zero, dst);
                if run_on(backend, product, blocking) {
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
    check_scaled(&a, &b, None, &[SCALES[0], SCALES[3]], 9);
}

/// Where the elements of a matrix are in its slice.
#[derive(Clone, Copy, Debug)]
enum Layout {
    Rows,
    Columns,
    /// Row-major, with a gap after each row.
    PaddedRows,
    /// Column-major, with a gap after each column.
    PaddedColumns,
    /// Neither the rows nor the columns contiguous.
    Strided,
}

const LAYOUTS: [Layout; 5] = [
    Layout::Rows,
    Layout::Columns,
    Layout::PaddedRows,
    Layout::PaddedColumns,
    Layout::Strided,
];

impl Layout {
    fn strides(self, rows: usize, cols: usize) -> (usize, usize) {
        match self {
            Self::Rows => (cols, 1),
            Self::Columns => (1, rows),
            Self::PaddedRows => (cols + 3, 1),
            Self::PaddedColumns => (1, rows + 5),
            Self::Strided => (3 * cols + 1, 3),
        }
    }

    fn len(self, rows: usize, cols: usize) -> usize {
        let (rs, cs) = self.strides(rows, cols);
        rs * rows + cs * cols
    }

    fn view<T>(self, data: &[T], rows: usize, cols: usize) -> MatRef<'_, T> {
        let (rs, cs) = self.strides(rows, cols);
        MatRef::new(data, rows, cols, rs, cs)
    }

    fn view_mut<T>(self, data: &mut [T], rows: usize, cols: usize) -> MatMut<'_, T> {
        let (rs, cs) = self.strides(rows, cols);
        MatMut::new(data, rows, cols, rs, cs)
    }
}

/// The elements of a view, row by row.
fn elements<T: Copy>(m: MatRef<'_, T>) -> Vec<T> {
    (0..m.rows)
        .flat_map(|i| (0..m.cols).map(move |j| *m.get(i, j).unwrap()))
        .collect()
}

/// Every layout of `a`, `b` and `c`, transposed operands included (a
/// transposed layout is another one): right products, with the elements of
/// `c`'s slice outside the matrix untouched.
fn strided<T: Element>() {
    let mut seed = 5000;
    for (m, k, n) in [(1, 9, 1), (1, 6, 14), (14, 6, 1), (3, 2, 5), (37, 11, 29)] {
        for (la, lb) in LAYOUTS
            .into_iter()
            .flat_map(|la| LAYOUTS.map(|lb| (la, lb)))
        {
            seed += 1;
            let (a, b) = (
                random::<T>(la.len(m, k), seed),
                random::<T>(lb.len(k, n), !seed),
            );
            let (a, b) = (la.view(&a, m, k), lb.view(&b, k, n));
            let reference = Reference::new(
                &Matrix::new(elements(b), k, n, false).transposed(),
                &Matrix::new(elements(a), m, k, false).transposed(),
                random(m * n, seed ^ 5),
            );
            for lc in LAYOUTS {
                for backend in BACKENDS {
                    for (alpha, beta) in SCALES {
                        let scales = (T::from_f64(alpha), T::from_f64(beta));
                        let gap = T::from_f64(77.0);
                        let mut c = std::vec![gap; lc.len(m, n)];
                        let mut dst = lc.view_mut(&mut c, m, n);
                        for i in 0..m {
                            for j in 0..n {
                                // SAFETY: inside the matrix.
                                unsafe { *dst.ptr(i, j) = reference.c0[i * n + j] };
                            }
                        }
                        let product = Product::gemm(scales.0, a, b, scales.1, dst);
                        if !run_on(backend, product, None) {
                            break;
                        }
                        let what = || {
                            std::format!(
                                "{} {backend} {m}×{k}×{n} {la:?} {lb:?} {lc:?} {alpha} {beta}",
                                T::NAME
                            )
                        };
                        let got = elements(lc.view(&c, m, n));
                        reference.assert_close(what, &got, scales, k);
                        let gaps = c.iter().filter(|x| x.to_f64() == 77.0).count();
                        assert_eq!(gaps, c.len() - m * n, "{}: gaps written", what());
                    }
                }
            }
        }
    }
}

#[test]
fn strided_f32() {
    strided::<f32>();
}

#[test]
fn strided_f64() {
    strided::<f64>();
}

/// `syrk_lower` gives `gemm`'s bits on and below the diagonal, and touches
/// nothing above it, for every layout and with blocks small enough to cut the
/// triangle everywhere.
fn syrk_is_half_of_gemm<T: Element>() {
    let blocks = Blocking {
        mc: 32,
        kc: 5,
        nc: 24,
    };
    let mut seed = 6000;
    for (k, n) in [(3, 2), (5, 7), (1, 13), (12, 33), (7, 70)] {
        for la in LAYOUTS {
            for lc in LAYOUTS {
                for blocking in [None, Some(blocks)] {
                    seed += 1;
                    let a = random::<T>(la.len(k, n), seed);
                    let a = la.view(&a, k, n);
                    let mut c0 = random::<T>(lc.len(n, n), !seed);
                    // Never read: a NaN there must not spread.
                    let mut view = lc.view_mut(&mut c0, n, n);
                    // SAFETY: `n > 1`.
                    unsafe { *view.ptr(0, n - 1) = T::from_f64(f64::NAN) };
                    for backend in BACKENDS {
                        for (alpha, beta) in SCALES {
                            let (alpha, beta) = (T::from_f64(alpha), T::from_f64(beta));
                            let (mut half, mut full) = (c0.clone(), c0.clone());
                            let dst = lc.view_mut(&mut half, n, n);
                            let product = Product::syrk_lower(alpha, a, beta, dst);
                            if !run_on(backend, product, blocking) {
                                break;
                            }
                            let dst = lc.view_mut(&mut full, n, n);
                            run_on(backend, Product::gemm(alpha, a.t(), a, beta, dst), blocking);
                            // Above the diagonal, what was there.
                            let (full, before) = (lc.view(&full, n, n), lc.view(&c0, n, n));
                            let mut want = c0.clone();
                            let mut dst = lc.view_mut(&mut want, n, n);
                            for i in 0..n {
                                for j in 0..n {
                                    let x = if i >= j { full } else { before };
                                    // SAFETY: inside the matrix.
                                    unsafe { *dst.ptr(i, j) = *x.ptr(i, j) };
                                }
                            }
                            let what = std::format!(
                                "{} {backend} syrk {k}×{n} {la:?} {lc:?} {blocking:?}",
                                T::NAME
                            );
                            crate::testing::assert_same(&half, &want, &what);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn syrk_is_half_of_gemm_f32() {
    syrk_is_half_of_gemm::<f32>();
}

#[test]
fn syrk_is_half_of_gemm_f64() {
    syrk_is_half_of_gemm::<f64>();
}

/// `gemm(1, a, b, 0 or 1, c)` is `matmul_into` or `matmul_add_into`.
#[test]
fn gemm_is_matmul() {
    for (m, k, n) in [(1, 40, 1), (1, 9, 30), (30, 9, 1), (23, 17, 31)] {
        let (a, b): (Vec<f32>, Vec<f32>) = (random(m * k, 1), random(k * n, 2));
        let c0: Vec<f32> = random(m * n, 3);
        for beta in [0.0, 1.0] {
            let (mut got, mut want) = (c0.clone(), c0.clone());
            crate::matrix::gemm(
                1.0,
                MatRef::row_major(&a, m, k),
                MatRef::row_major(&b, k, n),
                beta,
                MatMut::row_major(&mut got, m, n),
            );
            if beta == 0.0 {
                a.matmul_into(&b, &mut want, m, k, n);
            } else {
                a.matmul_add_into(&b, &mut want, m, k, n);
            }
            crate::testing::assert_same(&got, &want, &std::format!("{m}×{k}×{n} β = {beta}"));
        }
    }
}

/// `α = 0` and `k = 0` do not read the operands; `β` is still applied, and
/// only below the diagonal by `syrk_lower`.
#[test]
fn nothing_to_multiply() {
    use crate::matrix::{gemm, syrk_lower};
    let nan = [f64::NAN; 4];
    let nan = MatRef::row_major(&nan, 2, 2);
    let empty = MatRef::row_major(&[], 0, 2);
    for (a, alpha) in [(nan, 0.0), (empty, 1.0)] {
        for (beta, want) in [(0.0, 0.0), (1.0, 3.0), (-2.0, -6.0)] {
            // `β = 0` does not read `c`.
            let start = if beta == 0.0 { f64::NAN } else { 3.0 };
            let mut c = [start; 4];
            gemm(alpha, a.t(), a, beta, MatMut::row_major(&mut c, 2, 2));
            assert_eq!(c, [want; 4]);
            let mut c = [start, 5.0, start, start];
            syrk_lower(alpha, a, beta, MatMut::row_major(&mut c, 2, 2));
            assert_eq!(c, [want, 5.0, want, want]);
        }
    }
}

#[test]
#[should_panic(expected = "columns of a and rows of b differ")]
fn gemm_rejects_mismatched_operands() {
    let a = MatRef::row_major(&[1.0_f32; 6], 2, 3);
    crate::matrix::gemm(1.0, a, a, 0.0, MatMut::row_major(&mut [0.0; 6], 2, 3));
}

#[test]
#[should_panic(expected = "c is not square")]
fn syrk_rejects_a_rectangular_output() {
    let a = MatRef::row_major(&[1.0_f32; 6], 2, 3);
    crate::matrix::syrk_lower(1.0, a, 0.0, MatMut::row_major(&mut [0.0; 6], 2, 3));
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
    for (backend, blocking) in BACKENDS
        .into_iter()
        .flat_map(|b| [(b, None), (b, Some(DEFAULT_BLOCKS))])
    {
        for (a, b, want) in cases {
            let mut c = [0.0_f32];
            let a_view = MatRef::row_major(&a, 1, 2);
            let b_view = MatRef::row_major(&b, 2, 1);
            let dst = MatMut::row_major(&mut c, 1, 1);
            if !run_on(
                backend,
                Product::gemm(1.0, a_view, b_view, 0.0, dst),
                blocking,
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
