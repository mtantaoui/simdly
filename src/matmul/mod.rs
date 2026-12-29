//! Matrix multiplication of `f32` and `f64` matrices: row-major slices
//! through [`SliceMatMul`], strided views through [`crate::matrix`].
//!
//! One algorithm, written once over the register type (see `driver`):
//! operands are packed into cache-sized blocks and an `MR × NR` register
//! tile of the product is accumulated at a time (`kernel`). Each backend
//! only picks a register type and a tile shape:
//!
//! | Backend       | `f32` tile (register, MV, NR) | `f64` tile | Accumulators   |
//! |---------------|-------------------------------|------------|----------------|
//! | AVX-512       | `F32x16`, 2, 12 → 32 × 12     | 16 × 12    | 24 of 32 `zmm` |
//! | AVX2          | `F32x8`, 2, 6 → 16 × 6        | 8 × 6      | 12 of 16 `ymm` |
//! | SSE4.1, wasm  | `F32x4`, 2, 4 → 8 × 4         | 4 × 4      | 8 of 16        |
//! | NEON          | `F32x4`, 4, 6 → 16 × 6        | 8 × 6      | 24 of 32       |
//! | scalar        | `f32`, 4, 4 → 4 × 4           | 4 × 4      | 16             |
//!
//! `MR = MV · LANES` rows by `NR` columns: `MV · NR` accumulators, plus `MV`
//! registers for a column of the left operand and one broadcast. SSE4.1 and
//! wasm have no fused multiply-add, and need registers for the products.

mod blocking;
mod driver;
mod kernel;
mod pack;
#[cfg(feature = "rayon")]
pub(crate) mod par;
#[cfg(test)]
mod tests;
mod update;
pub(crate) mod view;

use alloc::vec;
use alloc::vec::Vec;
#[cfg(feature = "rayon")]
use core::mem::MaybeUninit;

use blocking::Blocking;
use update::{Part, Update};
use view::{MatMut, MatRef};

use crate::math::Float;
use crate::simd::SimdVector;

/// How a product `dst = lhs · rhs` is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// `dst` is one row: a dot product per element, whose partial sums are
    /// added in another order than the other strategies'. `lhs` and the
    /// columns of `rhs` must be contiguous.
    Row,
    /// `dst` is one column: it is updated by a few columns of `lhs` at a time.
    /// They and `dst` must be contiguous.
    Column,
    /// The packed loop nest, with the given block sizes or the default ones
    /// (or, for small products and the same results, its in-place form).
    Packed(Option<Blocking>),
}

impl Strategy {
    /// The fastest for these operands. The whole product must use one, as the
    /// results differ between them: a parallel product chooses it before
    /// cutting `dst`.
    #[inline(always)]
    fn new<T>(dst: &MatMut<'_, T>, lhs: MatRef<'_, T>, rhs: MatRef<'_, T>) -> Self {
        if dst.rows == 1 && lhs.cs == 1 && rhs.rs == 1 {
            Self::Row
        } else if dst.cols == 1 && lhs.rs == 1 && (dst.rs == 1 || dst.rows == 1) {
            Self::Column
        } else {
            Self::Packed(None)
        }
    }
}

/// Matrix multiplication of row-major `f32` and `f64` matrices stored in
/// slices, using the fastest backend available (see
/// [`backend`](crate::backend)). Needs the `alloc` feature.
///
/// `self` is the left matrix `A`, `m × k`; `rhs` is the right one `B`,
/// `k × n`; the product `C = A · B` is `m × n`. Element `(i, j)` of an
/// `r × c` matrix is at index `i · c + j`.
///
/// ```
/// use simdly::SliceMatMul;
///
/// // A is 2 × 3, B is 3 × 2.
/// let a = [1.0_f32, 2.0, 3.0,
///          4.0, 5.0, 6.0];
/// let b = [7.0_f32, 8.0,
///          9.0, 10.0,
///          11.0, 12.0];
/// let c = a.matmul(&b, 2, 3, 2);
/// assert_eq!(c, [58.0, 64.0,
///                139.0, 154.0]);
/// ```
///
/// # Accuracy
///
/// Each element of the product is within `k · ε · Σₚ |a_ip · b_pj|` of the
/// exact sum (`ε` is `f32::EPSILON` or `f64::EPSILON`). Sums are taken in a
/// different order than the plain triple loop, and multiply-adds are fused
/// on AVX2, so results differ from it, and between backends, in the last
/// bits.
///
/// NaN and infinities propagate as in the plain loop: an element of `C` is
/// NaN when its sum meets a NaN, `0 · ∞` or `∞ − ∞`.
///
/// # Panics
///
/// If `self.len() != m · k`, `rhs.len() != k · n`, or `out.len() != m · n`
/// for the `_into` forms.
pub trait SliceMatMul<T>: crate::ops::sealed::Sealed {
    /// `A · B`, a new `m × n` matrix.
    fn matmul(&self, rhs: &[T], m: usize, k: usize, n: usize) -> Vec<T>;

    /// `out = A · B`. `out` is only written, so its previous contents,
    /// NaNs included, do not matter.
    ///
    /// ```
    /// use simdly::SliceMatMul;
    ///
    /// let a = [1.0_f64, 2.0, 3.0, 4.0]; // 2 × 2
    /// let mut out = [f64::NAN; 4];
    /// a.matmul_into(&[1.0, 0.0, 0.0, 1.0], &mut out, 2, 2, 2);
    /// assert_eq!(out, a);
    /// ```
    fn matmul_into(&self, rhs: &[T], out: &mut [T], m: usize, k: usize, n: usize);

    /// `out += A · B`.
    ///
    /// ```
    /// use simdly::SliceMatMul;
    ///
    /// let a = [1.0_f32, 2.0]; // 1 × 2
    /// let mut out = [10.0_f32];
    /// a.matmul_add_into(&[3.0, 4.0], &mut out, 1, 2, 1);
    /// assert_eq!(out, [21.0]);
    /// ```
    fn matmul_add_into(&self, rhs: &[T], out: &mut [T], m: usize, k: usize, n: usize);
}

/// `m · k`, `k · n` and `m · n`, checked against the slices' lengths.
fn check_shapes(a: usize, b: usize, out: usize, m: usize, k: usize, n: usize) {
    let len = |r: usize, c: usize| r.checked_mul(c).expect("matrix size overflows usize");
    assert_eq!(a, len(m, k), "left matrix: length is not m · k");
    assert_eq!(b, len(k, n), "right matrix: length is not k · n");
    assert_eq!(out, len(m, n), "output: length is not m · n");
}

/// An element type with a matrix product: `f32` or `f64`.
///
/// `pub` only as the supertrait of [`MatElement`](crate::matrix::MatElement):
/// the crate does not export it.
pub trait MatMulElement:
    Copy + Default + PartialEq + core::ops::Mul<Output = Self> + Send + Sync + 'static
{
    const ONE: Self;

    /// `dst = α · lhs · rhs + β · dst` for the `α`, `β` and part of `dst` in
    /// `update`, on the fastest backend.
    fn gemm(
        dst: MatMut<'_, Self>,
        lhs: MatRef<'_, Self>,
        rhs: MatRef<'_, Self>,
        update: Update<Self>,
        strategy: Strategy,
    );

    /// The fastest backend's tile, `(MR, NR)`.
    #[cfg(feature = "rayon")]
    fn tile() -> (usize, usize);

    /// [`pack::pack_rhs`] with the fastest backend's `NR`.
    #[cfg(feature = "rayon")]
    fn pack_rhs<'a>(
        dst: &'a mut [MaybeUninit<Self>],
        src: MatRef<'_, Self>,
        alpha: Self,
    ) -> &'a [Self];

    /// [`driver::multiply_packed`] on the fastest backend, `mc` rows of
    /// `lhs` packed at a time.
    #[cfg(feature = "rayon")]
    fn multiply_packed(
        dst: MatMut<'_, Self>,
        lhs: MatRef<'_, Self>,
        rhs_pack: &[Self],
        update: Update<Self>,
        mc: usize,
    );

    /// [`gemm`](Self::gemm) on `backend`; `false` if the CPU does not
    /// support it.
    #[cfg(test)]
    fn gemm_on(
        backend: crate::Backend,
        dst: MatMut<'_, Self>,
        lhs: MatRef<'_, Self>,
        rhs: MatRef<'_, Self>,
        update: Update<Self>,
        strategy: Strategy,
    ) -> bool;
}

/// `dst = α · lhs · rhs + β · dst`, ready to run: `dst` is column-major if the
/// matrices allow it.
pub(crate) struct Product<'a, T> {
    dst: MatMut<'a, T>,
    lhs: MatRef<'a, T>,
    rhs: MatRef<'a, T>,
    update: Update<T>,
    strategy: Strategy,
}

impl<'a, T: MatMulElement> Product<'a, T> {
    /// `c = α · a · b + β · c`, computed as `cᵀ = α · bᵀ · aᵀ + β · cᵀ` when `c`
    /// is row-major. `None` if there is nothing to multiply, once `c` has been
    /// multiplied by `β`.
    ///
    /// # Panics
    ///
    /// If the shapes do not match.
    #[inline(always)]
    pub(crate) fn gemm(
        alpha: T,
        a: MatRef<'a, T>,
        b: MatRef<'a, T>,
        beta: T,
        c: MatMut<'a, T>,
    ) -> Option<Self> {
        assert_eq!(a.cols, b.rows, "columns of a and rows of b differ");
        assert_eq!(a.rows, c.rows, "rows of a and of c differ");
        assert_eq!(b.cols, c.cols, "columns of b and of c differ");
        // One row or column of `c` is contiguous both ways round: the
        // operand that is not a vector then decides, by whether its columns
        // are (a shortcut applies only one way round; see `Strategy`).
        let column_major = |x: MatRef<'_, T>| x.rs == 1 && x.cs != 1;
        let transpose = if c.cols == 1 {
            !(c.rs == 1 && column_major(a))
        } else if c.rows == 1 {
            !column_major(b)
        } else {
            c.cs == 1
        };
        if transpose {
            Self::new(alpha, b.t(), a.t(), beta, c.t(), Part::All)
        } else {
            Self::new(alpha, a, b, beta, c, Part::All)
        }
    }

    /// `c = α · aᵀ · a + β · c` on the lower triangle of `c`, or `None` as for
    /// [`gemm`](Self::gemm).
    ///
    /// # Panics
    ///
    /// If the shapes do not match.
    #[inline(always)]
    pub(crate) fn syrk_lower(
        alpha: T,
        a: MatRef<'a, T>,
        beta: T,
        c: MatMut<'a, T>,
    ) -> Option<Self> {
        assert_eq!(c.rows, c.cols, "c is not square");
        assert_eq!(a.cols, c.cols, "columns of a and of c differ");
        // `aᵀ · a` is its own transpose, but a transposed `c` keeps its upper
        // triangle.
        let (c, part) = if c.cs == 1 {
            (c.t(), Part::Upper(0))
        } else {
            (c, Part::Lower(0))
        };
        Self::new(alpha, a.t(), a, beta, c, part)
    }

    #[inline(always)]
    fn new(
        alpha: T,
        lhs: MatRef<'a, T>,
        rhs: MatRef<'a, T>,
        beta: T,
        dst: MatMut<'a, T>,
        part: Part,
    ) -> Option<Self> {
        let update = Update::new(alpha, beta, part);
        if alpha == T::default() || lhs.cols == 0 {
            update.without_product(dst);
            return None;
        }
        let strategy = Strategy::new(&dst, lhs, rhs);
        Some(Self {
            dst,
            lhs,
            rhs,
            update,
            strategy,
        })
    }

    /// Runs it on the calling thread.
    #[inline(always)]
    pub(crate) fn run(self) {
        T::gemm(self.dst, self.lhs, self.rhs, self.update, self.strategy);
    }
}

/// The row-major product `out (m × n) = a (m × k) · b (k × n) + β · out`.
#[inline(always)]
fn row_major<'a, T: MatMulElement>(
    a: &'a [T],
    b: &'a [T],
    beta: T,
    out: &'a mut [T],
    (m, k, n): (usize, usize, usize),
) -> Option<Product<'a, T>> {
    check_shapes(a.len(), b.len(), out.len(), m, k, n);
    let (a, b) = (MatRef::row_major(a, m, k), MatRef::row_major(b, k, n));
    Product::gemm(T::ONE, a, b, beta, MatMut::row_major(out, m, n))
}

macro_rules! matmul_element {
    ($(
        $T:ty =>
            avx512: ($avx512:ident, $avx512_mv:literal, $avx512_nr:literal),
            avx2: ($avx2:ident, $avx2_mv:literal, $avx2_nr:literal),
            sse41: ($sse41:ident, $sse41_mv:literal, $sse41_nr:literal),
            neon: ($neon:ident, $neon_mv:literal, $neon_nr:literal),
            wasm: ($wasm:ident, $wasm_mv:literal, $wasm_nr:literal),
            scalar: ($scalar_mv:literal, $scalar_nr:literal);
    )*) => {
        $(
            impl MatMulElement for $T {
                const ONE: $T = 1.0;

                #[inline]
                fn gemm(
                    dst: MatMut<'_, $T>,
                    lhs: MatRef<'_, $T>,
                    rhs: MatRef<'_, $T>,
                    update: Update<$T>,
                    strategy: Strategy,
                ) {
                    dispatch! {
                        avx512 => x86::avx512_gemm::<x86::$avx512, $avx512_mv, $avx512_nr>(dst, lhs, rhs, update, strategy),
                        avx2 => x86::avx2_gemm::<x86::$avx2, $avx2_mv, $avx2_nr>(dst, lhs, rhs, update, strategy),
                        sse41 => x86::sse41_gemm::<x86::$sse41, $sse41_mv, $sse41_nr>(dst, lhs, rhs, update, strategy),
                        neon => neon::gemm::<neon::$neon, $neon_mv, $neon_nr>(dst, lhs, rhs, update, strategy),
                        wasm => wasm::gemm::<wasm::$wasm, $wasm_mv, $wasm_nr>(dst, lhs, rhs, update, strategy),
                        scalar => scalar_gemm::<$T, $scalar_mv, $scalar_nr>(dst, lhs, rhs, update, strategy),
                    }
                }

                #[cfg(feature = "rayon")]
                #[inline]
                fn tile() -> (usize, usize) {
                    use crate::simd::SimdVector;
                    dispatch! {
                        avx512 => (<x86::$avx512 as SimdVector>::LANES * $avx512_mv, $avx512_nr),
                        avx2 => (<x86::$avx2 as SimdVector>::LANES * $avx2_mv, $avx2_nr),
                        sse41 => (<x86::$sse41 as SimdVector>::LANES * $sse41_mv, $sse41_nr),
                        neon => (<neon::$neon as SimdVector>::LANES * $neon_mv, $neon_nr),
                        wasm => (<wasm::$wasm as SimdVector>::LANES * $wasm_mv, $wasm_nr),
                        scalar => ($scalar_mv, $scalar_nr),
                    }
                }

                #[cfg(feature = "rayon")]
                #[inline]
                fn pack_rhs<'a>(
                    dst: &'a mut [MaybeUninit<$T>],
                    src: MatRef<'_, $T>,
                    alpha: $T,
                ) -> &'a [$T] {
                    dispatch! {
                        avx512 => pack::pack_rhs::<$T, $avx512_nr>(dst, src, alpha),
                        avx2 => pack::pack_rhs::<$T, $avx2_nr>(dst, src, alpha),
                        sse41 => pack::pack_rhs::<$T, $sse41_nr>(dst, src, alpha),
                        neon => pack::pack_rhs::<$T, $neon_nr>(dst, src, alpha),
                        wasm => pack::pack_rhs::<$T, $wasm_nr>(dst, src, alpha),
                        scalar => pack::pack_rhs::<$T, $scalar_nr>(dst, src, alpha),
                    }
                }

                #[cfg(feature = "rayon")]
                #[inline]
                fn multiply_packed(
                    dst: MatMut<'_, $T>,
                    lhs: MatRef<'_, $T>,
                    rhs_pack: &[$T],
                    update: Update<$T>,
                    mc: usize,
                ) {
                    dispatch! {
                        avx512 => x86::avx512_multiply::<x86::$avx512, $avx512_mv, $avx512_nr>(dst, lhs, rhs_pack, update, mc),
                        avx2 => x86::avx2_multiply::<x86::$avx2, $avx2_mv, $avx2_nr>(dst, lhs, rhs_pack, update, mc),
                        sse41 => x86::sse41_multiply::<x86::$sse41, $sse41_mv, $sse41_nr>(dst, lhs, rhs_pack, update, mc),
                        neon => neon::multiply::<neon::$neon, $neon_mv, $neon_nr>(dst, lhs, rhs_pack, update, mc),
                        wasm => wasm::multiply::<wasm::$wasm, $wasm_mv, $wasm_nr>(dst, lhs, rhs_pack, update, mc),
                        scalar => scalar_multiply::<$T, $scalar_mv, $scalar_nr>(dst, lhs, rhs_pack, update, mc),
                    }
                }

                #[cfg(test)]
                fn gemm_on(
                    backend: crate::Backend,
                    dst: MatMut<'_, $T>,
                    lhs: MatRef<'_, $T>,
                    rhs: MatRef<'_, $T>,
                    update: Update<$T>,
                    strategy: Strategy,
                ) -> bool {
                    use crate::Backend;
                    if !backend.is_available() {
                        return false;
                    }
                    match backend {
                        Backend::Scalar => {
                            scalar_gemm::<$T, $scalar_mv, $scalar_nr>(dst, lhs, rhs, update, strategy);
                            true
                        }
                        Backend::Avx512 => cfg_x86!(if {
                            // SAFETY: AVX-512F was just detected.
                            unsafe { x86::avx512_gemm::<x86::$avx512, $avx512_mv, $avx512_nr>(dst, lhs, rhs, update, strategy) };
                            true
                        } else { false }),
                        Backend::Avx2 => cfg_x86!(if {
                            // SAFETY: AVX2 and FMA were just detected.
                            unsafe { x86::avx2_gemm::<x86::$avx2, $avx2_mv, $avx2_nr>(dst, lhs, rhs, update, strategy) };
                            true
                        } else { false }),
                        Backend::Sse41 => cfg_x86!(if {
                            // SAFETY: SSE4.1 was just detected.
                            unsafe { x86::sse41_gemm::<x86::$sse41, $sse41_mv, $sse41_nr>(dst, lhs, rhs, update, strategy) };
                            true
                        } else { false }),
                        Backend::Neon => cfg_neon!(if {
                            neon::gemm::<neon::$neon, $neon_mv, $neon_nr>(dst, lhs, rhs, update, strategy);
                            true
                        } else { false }),
                        Backend::Wasm => cfg_wasm!(if {
                            wasm::gemm::<wasm::$wasm, $wasm_mv, $wasm_nr>(dst, lhs, rhs, update, strategy);
                            true
                        } else { false }),
                    }
                }
            }

            impl SliceMatMul<$T> for [$T] {
                fn matmul(&self, rhs: &[$T], m: usize, k: usize, n: usize) -> Vec<$T> {
                    // Zeroed memory is cheap (the allocator gets it from
                    // the OS), and the product overwrites it anyway.
                    let mut out = vec![0.0; m.checked_mul(n).expect("matrix size overflows usize")];
                    self.matmul_into(rhs, &mut out, m, k, n);
                    out
                }

                fn matmul_into(&self, rhs: &[$T], out: &mut [$T], m: usize, k: usize, n: usize) {
                    if let Some(product) = row_major(self, rhs, 0.0, out, (m, k, n)) {
                        product.run();
                    }
                }

                fn matmul_add_into(&self, rhs: &[$T], out: &mut [$T], m: usize, k: usize, n: usize) {
                    if let Some(product) = row_major(self, rhs, 1.0, out, (m, k, n)) {
                        product.run();
                    }
                }
            }
        )*
    };
}

// The tile table: (register, MV, NR) per backend, `MR = MV · LANES` rows by
// `NR` columns, `MV · NR` accumulators. See the module docs.
matmul_element! {
    f32 =>
        avx512: (F32x16, 2, 12),
        avx2: (F32x8, 2, 6),
        sse41: (F32x4, 2, 4),
        neon: (F32x4, 4, 6),
        wasm: (F32x4, 2, 4),
        scalar: (4, 4);
    f64 =>
        avx512: (F64x8, 2, 12),
        avx2: (F64x4, 2, 6),
        sse41: (F64x2, 2, 4),
        neon: (F64x2, 4, 6),
        wasm: (F64x2, 2, 4),
        scalar: (4, 4);
}

/// Defines a backend's entry points, `$gemm` (the whole product) and
/// `$multiply` (one pass over a shared packed block, for `par_`), compiled
/// with the attributes `$attr`: the backend's `#[target_feature]`s, or
/// `#[inline]` where the ISA is always enabled.
macro_rules! backend_fns {
    ($(#[$attr:meta])* $gemm:ident, $multiply:ident) => {
        $(#[$attr])*
        pub(super) fn $gemm<V, const MV: usize, const NR: usize>(
            dst: MatMut<'_, V::Scalar>,
            lhs: MatRef<'_, V::Scalar>,
            rhs: MatRef<'_, V::Scalar>,
            update: Update<V::Scalar>,
            strategy: Strategy,
        ) where
            V: SimdVector + Float,
            V::Scalar: Float + MatMulElement,
        {
            // SAFETY: the attributes enable `V`'s ISA here (or the target
            // always has it), and callers only reach this function once the
            // CPU is known to support it.
            unsafe { driver::gemm::<V, MV, NR>(dst, lhs, rhs, update, strategy) }
        }

        #[cfg(feature = "rayon")]
        $(#[$attr])*
        pub(super) fn $multiply<V, const MV: usize, const NR: usize>(
            dst: MatMut<'_, V::Scalar>,
            lhs: MatRef<'_, V::Scalar>,
            rhs_pack: &[V::Scalar],
            update: Update<V::Scalar>,
            mc: usize,
        ) where
            V: SimdVector + Float,
            V::Scalar: Float + MatMulElement,
        {
            let mr = MV * V::LANES;
            let mut lhs_pack =
                driver::AlignedBuf::new(mc.min(dst.rows).next_multiple_of(mr) * lhs.cols);
            // SAFETY: as for the whole product.
            unsafe {
                driver::multiply_packed::<V, MV, NR>(
                    dst,
                    lhs,
                    rhs_pack,
                    update,
                    mc,
                    lhs_pack.as_mut_slice(),
                )
            }
        }
    };
}

// The scalar backend: the same code on one-lane "registers".
backend_fns!(
    #[inline]
    scalar_gemm,
    scalar_multiply
);

cfg_x86! {
    mod x86 {
        use super::view::{MatMut, MatRef};
        use super::{MatMulElement, Strategy, Update, driver};
        use crate::math::Float;
        use crate::simd::SimdVector;
        pub(super) use crate::simd::avx2::{f32x8::F32x8, f64x4::F64x4};
        pub(super) use crate::simd::avx512::{f32x16::F32x16, f64x8::F64x8};
        pub(super) use crate::simd::sse::{f32x4::F32x4, f64x2::F64x2};

        backend_fns!(#[target_feature(enable = "avx512f")] avx512_gemm, avx512_multiply);
        backend_fns!(#[target_feature(enable = "avx2,fma")] avx2_gemm, avx2_multiply);
        backend_fns!(#[target_feature(enable = "sse4.1")] sse41_gemm, sse41_multiply);
    }
}

cfg_neon! {
    mod neon {
        use super::view::{MatMut, MatRef};
        use super::{MatMulElement, Strategy, Update, driver};
        use crate::math::Float;
        use crate::simd::SimdVector;
        pub(super) use crate::simd::neon::{f32x4::F32x4, f64x2::F64x2};

        backend_fns!(#[inline] gemm, multiply);
    }
}

cfg_wasm! {
    mod wasm {
        use super::view::{MatMut, MatRef};
        use super::{MatMulElement, Strategy, Update, driver};
        use crate::math::Float;
        use crate::simd::SimdVector;
        pub(super) use crate::simd::wasm::{f32x4::F32x4, f64x2::F64x2};

        backend_fns!(#[inline] gemm, multiply);
    }
}
