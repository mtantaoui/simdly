//! General matrix products on strided views: [`gemm`] and [`syrk_lower`].
//!
//! [`SliceMatMul`](crate::SliceMatMul) multiplies whole row-major matrices.
//! The functions here take [`MatRef`] and [`MatMut`] views instead, so the
//! operands can be transposed, column-major, or blocks of larger matrices,
//! without copying them first; and they scale the product and the
//! destination, as BLAS's functions of the same names do. Needs the `alloc`
//! feature.
//!
//! ```
//! use simdly::matrix::{MatMut, MatRef, gemm};
//!
//! // Squared distances between the rows of X (2 × 3) and of Y (2 × 3):
//! // D = ‖x‖² + ‖y‖² − 2 · X · Yᵀ.
//! let x = [1.0_f64, 0.0, 0.0,
//!          0.0, 2.0, 0.0];
//! let y = [0.0_f64, 0.0, 3.0,
//!          1.0, 0.0, 0.0];
//! // ‖xᵢ‖² + ‖yⱼ‖².
//! let mut d = [1.0 + 9.0, 1.0 + 1.0,
//!              4.0 + 9.0, 4.0 + 1.0];
//! let (x, y) = (MatRef::row_major(&x, 2, 3), MatRef::row_major(&y, 2, 3));
//! gemm(-2.0, x, y.t(), 1.0, MatMut::row_major(&mut d, 2, 2));
//! assert_eq!(d, [10.0, 0.0,
//!                13.0, 5.0]);
//! ```
//!
//! # Accuracy
//!
//! Without overflow or underflow, each element of `α · A · B + β · C` is
//! within `(k + 1) · ε · (|β · c_ij| + Σₚ |α · a_ip · b_pj|)` of the exact
//! value, `k` being the number of terms of the sum and `ε` `f32::EPSILON` or
//! `f64::EPSILON`.
//!
//! Results differ in the last bits between backends, and between layouts of
//! the matrices. On one backend and for the same layouts they are always the
//! same, and the `par_` functions' are the same, bit for bit, as the
//! single-threaded ones'.
//!
//! # Special values
//!
//! - `β = 0`: `C` is only written, so its previous contents, NaNs included, do
//!   not matter.
//! - `α = 0`: `A` and `B` are not read, so their NaNs and infinities do not
//!   reach `C`, which is only multiplied by `β`.
//! - Otherwise NaN and infinities propagate as in the plain loop.

pub use crate::matmul::view::{MatMut, MatRef};

use crate::matmul::{MatMulElement, Product};

/// An element type of the matrix functions: `f32` or `f64`. Sealed.
pub trait MatElement: MatMulElement + crate::ops::sealed::Sealed {}

impl MatElement for f32 {}
impl MatElement for f64 {}

/// `C = α · A · B + β · C`, with `A` `m × k`, `B` `k × n` and `C` `m × n`.
///
/// To transpose an operand, pass its [transpose](MatRef::t). The product is
/// fastest when the rows or the columns of `C` are contiguous.
///
/// See the [module](self) for the accuracy and special values.
///
/// ```
/// use simdly::matrix::{MatMut, MatRef, gemm};
///
/// let a = [1.0_f32, 2.0, 3.0, 4.0]; // 2 × 2
/// let b = [1.0_f32, 0.0, 1.0, 1.0]; // 2 × 2
/// let mut c = [10.0_f32, 20.0, 30.0, 40.0];
/// let (a, b) = (MatRef::row_major(&a, 2, 2), MatRef::row_major(&b, 2, 2));
///
/// // C = 2 · Aᵀ · B + 0.5 · C
/// gemm(2.0, a.t(), b, 0.5, MatMut::row_major(&mut c, 2, 2));
/// assert_eq!(c, [13.0, 16.0, 27.0, 28.0]);
/// ```
///
/// # Panics
///
/// If the shapes do not match.
pub fn gemm<T: MatElement>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatMut<'_, T>,
) {
    if let Some(product) = Product::gemm(alpha, a, b, beta, c) {
        product.run();
    }
}

/// `C = α · Aᵀ · A + β · C` on and below the diagonal of `C`, with `A` `k × n`
/// and `C` `n × n`.
///
/// Elements above the diagonal are neither read nor written: for a symmetric
/// `C`, the lower triangle is all there is to know. It gives [`gemm`]'s bits
/// (except for `n = 1`, where the two may add in different orders), in about
/// half the time for large matrices; up to a few dozen columns it takes about
/// as long, as most of the tiles it computes cross the diagonal.
///
/// For `C = α · A · Aᵀ + β · C`, pass `a.t()`. For a weighted
/// `Aᵀ · diag(w) · A` with no negative weight, multiply the rows of `A` by
/// `√w` first.
///
/// See the [module](self) for the accuracy and special values.
///
/// ```
/// use simdly::matrix::{MatMut, MatRef, syrk_lower};
///
/// let a = [1.0_f64, 2.0,
///          3.0, 4.0,
///          5.0, 6.0]; // 3 × 2
/// let mut c = [0.0, -1.0,
///              0.0, 0.0];
/// syrk_lower(1.0, MatRef::row_major(&a, 3, 2), 0.0, MatMut::row_major(&mut c, 2, 2));
/// assert_eq!(c, [35.0, -1.0,
///                44.0, 56.0]);
/// ```
///
/// # Panics
///
/// If `C` is not square, or does not have as many columns as `A`.
pub fn syrk_lower<T: MatElement>(alpha: T, a: MatRef<'_, T>, beta: T, c: MatMut<'_, T>) {
    if let Some(product) = Product::syrk_lower(alpha, a, beta, c) {
        product.run();
    }
}

/// [`gemm`] on several threads (with the `rayon` feature), for products of
/// more than [`PARALLEL_MATMUL_THRESHOLD`](crate::PARALLEL_MATMUL_THRESHOLD)
/// multiply-adds, or half as many for a matrix–vector product. The results are
/// the same, bit for bit.
///
/// ```
/// use simdly::matrix::{MatMut, MatRef, par_gemm};
///
/// let n = 300;
/// let a = vec![1.0_f32; n * n];
/// let mut c = vec![1.0_f32; n * n];
/// let a = MatRef::row_major(&a, n, n);
/// par_gemm(0.5, a, a.t(), 2.0, MatMut::row_major(&mut c, n, n));
/// assert!(c.iter().all(|&x| x == 152.0));
/// ```
///
/// # Panics
///
/// If the shapes do not match.
#[cfg(feature = "rayon")]
pub fn par_gemm<T: MatElement>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatMut<'_, T>,
) {
    if let Some(product) = Product::gemm(alpha, a, b, beta, c) {
        product.par_run();
    }
}

/// [`syrk_lower`] on several threads (with the `rayon` feature), above
/// [`PARALLEL_MATMUL_THRESHOLD`](crate::PARALLEL_MATMUL_THRESHOLD)
/// multiply-adds, counting only the lower triangle's. The results are the
/// same, bit for bit.
///
/// ```
/// use simdly::matrix::{MatMut, MatRef, par_syrk_lower};
///
/// let n = 300;
/// let a = vec![1.0_f32; n * n];
/// let mut c = vec![0.0_f32; n * n];
/// par_syrk_lower(1.0, MatRef::row_major(&a, n, n), 0.0, MatMut::row_major(&mut c, n, n));
/// assert_eq!((c[n], c[1]), (300.0, 0.0)); // below and above the diagonal
/// ```
///
/// # Panics
///
/// If `C` is not square, or does not have as many columns as `A`.
#[cfg(feature = "rayon")]
pub fn par_syrk_lower<T: MatElement>(alpha: T, a: MatRef<'_, T>, beta: T, c: MatMut<'_, T>) {
    if let Some(product) = Product::syrk_lower(alpha, a, beta, c) {
        product.par_run();
    }
}
