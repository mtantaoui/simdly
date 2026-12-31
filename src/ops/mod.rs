//! Element-wise arithmetic and comparisons on slices, through [`SliceExt`].
//!
//! Reductions (`sum`, `min`, …) are in `reduce`.

mod arith;
mod cmp;
#[cfg(feature = "rayon")]
pub(crate) mod par;
mod update;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::mem::MaybeUninit;

pub(crate) use arith::Arith;
#[cfg(feature = "alloc")]
use arith::BinaryOp;
use arith::{AddOp, ArithElement, DivOp, MulOp, SubOp};
#[cfg(feature = "alloc")]
use cmp::CmpOp;
pub(crate) use cmp::Compare;
use cmp::{CmpElement, EqOp, GeOp, GtOp, LeOp, LtOp, NeOp};

#[cfg(feature = "alloc")]
use update::MapOp;
use update::{
    AxpbyOp, AxpyOp, ClampBoundsOp, Map, MaxOp, MinOp, MulAddOp, MulAddScalarOp, Outer, Select,
};

use crate::reduce::ReduceElement;

pub(crate) mod sealed {
    pub trait Sealed {}
    impl Sealed for [f32] {}
    impl Sealed for [f64] {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Element-wise arithmetic and comparisons on slices, using the fastest
/// backend available (see [`backend`](crate::backend)).
///
/// Implemented for `[f32]` and `[f64]`, so it also applies to `Vec<f32>`,
/// arrays and anything else that dereferences to a slice. Results are identical to the
/// plain scalar loop, bit for bit, except those of the
/// [multiply-add methods](#multiply-add).
///
/// The `_assign` methods, `axpy` and `axpby` work in place, and the `_into`
/// methods write to a slice, so they need no allocator; the others return a new
/// `Vec` and need the `alloc` feature. The `_scalar` variants
/// take one value as the right operand of every element.
///
/// Comparisons follow NumPy (`numpy.less`, …) and Rust's operators: any
/// comparison with NaN is `false`, except `not_equal`, which is `true`, and
/// `-0.0 == 0.0`.
///
/// ```
/// use simdly::SliceExt;
///
/// let mut a = [1.0_f32, 2.0, 3.0];
/// a.mul_assign(&[4.0, 5.0, 6.0]);
/// assert_eq!(a, [4.0, 10.0, 18.0]);
///
/// let mut b = [1.0_f64, 2.0, 3.0];
/// b.sub_assign(&[0.5, 0.5, 0.5]);
/// assert_eq!(b, [0.5, 1.5, 2.5]);
/// ```
///
/// # Multiply-add
///
/// `axpy`, `axpby`, `mul_add`, `mul_add_assign` and `mul_add_scalar_assign` use
/// the CPU's fused multiply-add, with one rounding, on AVX2, AVX-512 and NEON.
/// SSE4.1, wasm and the scalar backend have none and round the product too, so
/// the last bits depend on the backend.
///
/// On each of them, an element `p·q + r·s` is within
/// `ε·(|p·q| + |r·s|)` of the exact value (to first order in `ε = T::EPSILON`,
/// and unless a product underflows). If the two terms nearly cancel, that is
/// many ULPs of the result.
///
/// # Panics
///
/// Every method taking slices panics if one of them and `self` have different
/// lengths, except [`outer_into`](Self::outer_into), which takes slices of any
/// lengths and panics if `out` does not have the length of the product.
pub trait SliceExt<T>: sealed::Sealed {
    /// `self[i] + rhs[i]`.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let a = vec![1.0_f32, 2.0, 3.0];
    /// assert_eq!(a.add(&[4.0, 5.0, 6.0]), [5.0, 7.0, 9.0]);
    /// ```
    #[cfg(feature = "alloc")]
    fn add(&self, rhs: &[T]) -> Vec<T>;

    /// `self[i] - rhs[i]`.
    #[cfg(feature = "alloc")]
    fn sub(&self, rhs: &[T]) -> Vec<T>;

    /// `self[i] * rhs[i]`.
    #[cfg(feature = "alloc")]
    fn mul(&self, rhs: &[T]) -> Vec<T>;

    /// `self[i] / rhs[i]`.
    #[cfg(feature = "alloc")]
    fn div(&self, rhs: &[T]) -> Vec<T>;

    /// `self[i] += rhs[i]`.
    fn add_assign(&mut self, rhs: &[T]);

    /// `self[i] -= rhs[i]`.
    fn sub_assign(&mut self, rhs: &[T]);

    /// `self[i] *= rhs[i]`.
    fn mul_assign(&mut self, rhs: &[T]);

    /// `self[i] /= rhs[i]`.
    fn div_assign(&mut self, rhs: &[T]);

    /// `self[i] + rhs`.
    #[cfg(feature = "alloc")]
    fn add_scalar(&self, rhs: T) -> Vec<T>;

    /// `self[i] - rhs`.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let a = vec![1.0_f32, 2.0, 3.0];
    /// assert_eq!(a.sub_scalar(0.5), [0.5, 1.5, 2.5]);
    ///
    /// let mut b = [1.0_f64, 2.0, 3.0];
    /// b.sub_scalar_assign(1.0);
    /// assert_eq!(b, [0.0, 1.0, 2.0]);
    /// ```
    #[cfg(feature = "alloc")]
    fn sub_scalar(&self, rhs: T) -> Vec<T>;

    /// `self[i] * rhs`.
    #[cfg(feature = "alloc")]
    fn mul_scalar(&self, rhs: T) -> Vec<T>;

    /// `self[i] / rhs`.
    #[cfg(feature = "alloc")]
    fn div_scalar(&self, rhs: T) -> Vec<T>;

    /// `self[i] += rhs`.
    fn add_scalar_assign(&mut self, rhs: T);

    /// `self[i] -= rhs`.
    fn sub_scalar_assign(&mut self, rhs: T);

    /// `self[i] *= rhs`.
    fn mul_scalar_assign(&mut self, rhs: T);

    /// `self[i] /= rhs`.
    fn div_scalar_assign(&mut self, rhs: T);

    /// `self[i] < rhs[i]`.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let a = [1.0_f32, 5.0, f32::NAN, 2.0];
    /// assert_eq!(a.less(&[2.0, 3.0, 1.0, 2.0]), [true, false, false, false]);
    /// assert_eq!(a.less_scalar(2.0), [true, false, false, false]);
    /// ```
    #[cfg(feature = "alloc")]
    fn less(&self, rhs: &[T]) -> Vec<bool>;

    /// `self[i] <= rhs[i]`.
    #[cfg(feature = "alloc")]
    fn less_equal(&self, rhs: &[T]) -> Vec<bool>;

    /// `self[i] > rhs[i]`.
    #[cfg(feature = "alloc")]
    fn greater(&self, rhs: &[T]) -> Vec<bool>;

    /// `self[i] >= rhs[i]`.
    #[cfg(feature = "alloc")]
    fn greater_equal(&self, rhs: &[T]) -> Vec<bool>;

    /// `self[i] == rhs[i]`.
    #[cfg(feature = "alloc")]
    fn equal(&self, rhs: &[T]) -> Vec<bool>;

    /// `self[i] != rhs[i]`; `true` if either is NaN.
    #[cfg(feature = "alloc")]
    fn not_equal(&self, rhs: &[T]) -> Vec<bool>;

    /// `self[i] < rhs`.
    #[cfg(feature = "alloc")]
    fn less_scalar(&self, rhs: T) -> Vec<bool>;

    /// `self[i] <= rhs`.
    #[cfg(feature = "alloc")]
    fn less_equal_scalar(&self, rhs: T) -> Vec<bool>;

    /// `self[i] > rhs`.
    #[cfg(feature = "alloc")]
    fn greater_scalar(&self, rhs: T) -> Vec<bool>;

    /// `self[i] >= rhs`.
    #[cfg(feature = "alloc")]
    fn greater_equal_scalar(&self, rhs: T) -> Vec<bool>;

    /// `self[i] == rhs`.
    #[cfg(feature = "alloc")]
    fn equal_scalar(&self, rhs: T) -> Vec<bool>;

    /// `self[i] != rhs`; `true` if either is NaN.
    #[cfg(feature = "alloc")]
    fn not_equal_scalar(&self, rhs: T) -> Vec<bool>;

    /// `self[i] += a * x[i]`. See [multiply-add](#multiply-add) for the error.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let mut y = [1.0_f64, 2.0, 3.0];
    /// y.axpy(2.0, &[10.0, 20.0, 30.0]);
    /// assert_eq!(y, [21.0, 42.0, 63.0]);
    /// ```
    fn axpy(&mut self, a: T, x: &[T]);

    /// `self[i] = a * x[i] + b * self[i]`. See [multiply-add](#multiply-add) for
    /// the error.
    ///
    /// The products are always computed: with `b = 0`, a NaN or an infinity in
    /// `self` gives NaN.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let mut y = [1.0_f64, 2.0, 3.0];
    /// y.axpby(2.0, &[10.0, 20.0, 30.0], -1.0);
    /// assert_eq!(y, [19.0, 38.0, 57.0]);
    /// ```
    fn axpby(&mut self, a: T, x: &[T], b: T);

    /// `self[i] * b[i] + c[i]`. See [multiply-add](#multiply-add) for the error.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let x = [1.0_f32, 2.0, 3.0];
    /// assert_eq!(x.mul_add(&[4.0, 5.0, 6.0], &[0.5, 0.5, 0.5]), [4.5, 10.5, 18.5]);
    /// ```
    #[cfg(feature = "alloc")]
    fn mul_add(&self, b: &[T], c: &[T]) -> Vec<T>;

    /// `self[i] = self[i] * b[i] + c[i]`. See [multiply-add](#multiply-add) for
    /// the error.
    fn mul_add_assign(&mut self, b: &[T], c: &[T]);

    /// `self[i] = a * self[i] + b`. See [multiply-add](#multiply-add) for the
    /// error.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// // From [0, 1] to [-5, 5].
    /// let mut x = [0.0_f64, 0.5, 1.0];
    /// x.mul_add_scalar_assign(10.0, -5.0);
    /// assert_eq!(x, [-5.0, 0.0, 5.0]);
    /// ```
    fn mul_add_scalar_assign(&mut self, a: T, b: T);

    /// The smaller of `self[i]` and `rhs[i]`, in `self[i]`.
    ///
    /// A NaN is ignored: the result is the other element, and NaN only if both
    /// are. `-0.0` is smaller than `+0.0`. So the order of the operands does not
    /// matter. For the smallest element of one slice, see
    /// [`SliceReduce::min`](crate::SliceReduce::min).
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let mut x = [1.0_f32, 5.0, f32::NAN];
    /// x.min_assign(&[2.0, 3.0, 4.0]);
    /// assert_eq!(x, [1.0, 3.0, 4.0]);
    /// ```
    fn min_assign(&mut self, rhs: &[T]);

    /// The larger of `self[i]` and `rhs[i]`, in `self[i]`, with the rules of
    /// [`min_assign`](Self::min_assign).
    fn max_assign(&mut self, rhs: &[T]);

    /// `self[i]` clamped to `[lo[i], hi[i]]`: a projection onto a box.
    ///
    /// An element less than `lo[i]` becomes `lo[i]`, then one greater than
    /// `hi[i]` becomes `hi[i]`; the others keep their bits. NaN elements stay
    /// NaN. A bound can be infinite, or NaN, for no bound on that side. For the
    /// same bounds everywhere, see
    /// [`SliceMath::clamp_in_place`](crate::SliceMath::clamp_in_place).
    ///
    /// Bounds with `lo[i] > hi[i]` are a mistake: they panic with debug
    /// assertions, and give `hi[i]` without.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let mut x = [-1.0_f64, 0.5, 7.0];
    /// x.clamp_bounds_assign(&[0.0, 0.0, 0.0], &[1.0, 1.0, f64::INFINITY]);
    /// assert_eq!(x, [0.0, 0.5, 7.0]);
    /// ```
    fn clamp_bounds_assign(&mut self, lo: &[T], hi: &[T]);

    /// `self[i] = other[i]` where `mask[i]` is `true`; other elements stay.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// // Keep the better of two candidates, by cost.
    /// let mut best = [1.0_f64, 2.0, 3.0];
    /// let mut better = [false; 3];
    /// [0.1_f64, 0.9, 0.2].less_into(&[0.5, 0.5, 0.5], &mut better);
    /// best.select_assign(&better, &[10.0, 20.0, 30.0]);
    /// assert_eq!(best, [10.0, 2.0, 30.0]);
    /// ```
    fn select_assign(&mut self, mask: &[bool], other: &[T]);

    /// The outer product of two vectors, of any two lengths: the row-major
    /// `self.len() × rhs.len()` matrix whose element `(i, j)`, at index
    /// `i · rhs.len() + j`, is `self[i] * rhs[j]`.
    ///
    /// Each element is one product, correctly rounded, so the results are the
    /// same on every backend. To add a multiple of an outer product to a matrix,
    /// see `matrix::gemm`.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let a = [1.0_f32, 2.0];
    /// assert_eq!(a.outer(&[3.0, 4.0, 5.0]), [3.0, 4.0, 5.0,
    ///                                        6.0, 8.0, 10.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// If `self.len() * rhs.len()` overflows `usize`, or the matrix does not
    /// fit in memory.
    #[cfg(feature = "alloc")]
    fn outer(&self, rhs: &[T]) -> Vec<T>;

    /// `outer` into `out`, which is only written.
    ///
    /// ```
    /// use simdly::SliceExt;
    ///
    /// let mut out = [0.0_f64; 4];
    /// [1.0, 2.0].outer_into(&[3.0, 4.0], &mut out);
    /// assert_eq!(out, [3.0, 4.0, 6.0, 8.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// If `out.len() != self.len() * rhs.len()`.
    fn outer_into(&self, rhs: &[T], out: &mut [T]);

    /// `out[i] = self[i] < rhs[i]`.
    fn less_into(&self, rhs: &[T], out: &mut [bool]);

    /// `out[i] = self[i] <= rhs[i]`.
    fn less_equal_into(&self, rhs: &[T], out: &mut [bool]);

    /// `out[i] = self[i] > rhs[i]`.
    fn greater_into(&self, rhs: &[T], out: &mut [bool]);

    /// `out[i] = self[i] >= rhs[i]`.
    fn greater_equal_into(&self, rhs: &[T], out: &mut [bool]);

    /// `out[i] = self[i] == rhs[i]`.
    fn equal_into(&self, rhs: &[T], out: &mut [bool]);

    /// `out[i] = self[i] != rhs[i]`; `true` if either is NaN.
    fn not_equal_into(&self, rhs: &[T], out: &mut [bool]);

    /// `out[i] = self[i] < rhs`.
    fn less_scalar_into(&self, rhs: T, out: &mut [bool]);

    /// `out[i] = self[i] <= rhs`.
    fn less_equal_scalar_into(&self, rhs: T, out: &mut [bool]);

    /// `out[i] = self[i] > rhs`.
    fn greater_scalar_into(&self, rhs: T, out: &mut [bool]);

    /// `out[i] = self[i] >= rhs`.
    fn greater_equal_scalar_into(&self, rhs: T, out: &mut [bool]);

    /// `out[i] = self[i] == rhs`.
    fn equal_scalar_into(&self, rhs: T, out: &mut [bool]);

    /// `out[i] = self[i] != rhs`; `true` if either is NaN.
    fn not_equal_scalar_into(&self, rhs: T, out: &mut [bool]);
}

macro_rules! impl_slice_ext {
    ($($T:ty),*) => {
        $(
            impl SliceExt<$T> for [$T] {
                #[cfg(feature = "alloc")]
                #[inline]
                fn add(&self, rhs: &[$T]) -> Vec<$T> {
                    binary_to_vec::<AddOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn sub(&self, rhs: &[$T]) -> Vec<$T> {
                    binary_to_vec::<SubOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn mul(&self, rhs: &[$T]) -> Vec<$T> {
                    binary_to_vec::<MulOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn div(&self, rhs: &[$T]) -> Vec<$T> {
                    binary_to_vec::<DivOp, _>(self, rhs)
                }

                #[inline]
                fn add_assign(&mut self, rhs: &[$T]) {
                    check_lengths(self.len(), rhs.len());
                    <$T as ArithElement>::binary_in_place::<AddOp>(self, rhs);
                }

                #[inline]
                fn sub_assign(&mut self, rhs: &[$T]) {
                    check_lengths(self.len(), rhs.len());
                    <$T as ArithElement>::binary_in_place::<SubOp>(self, rhs);
                }

                #[inline]
                fn mul_assign(&mut self, rhs: &[$T]) {
                    check_lengths(self.len(), rhs.len());
                    <$T as ArithElement>::binary_in_place::<MulOp>(self, rhs);
                }

                #[inline]
                fn div_assign(&mut self, rhs: &[$T]) {
                    check_lengths(self.len(), rhs.len());
                    <$T as ArithElement>::binary_in_place::<DivOp>(self, rhs);
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn add_scalar(&self, rhs: $T) -> Vec<$T> {
                    binary_scalar_to_vec::<AddOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn sub_scalar(&self, rhs: $T) -> Vec<$T> {
                    binary_scalar_to_vec::<SubOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn mul_scalar(&self, rhs: $T) -> Vec<$T> {
                    binary_scalar_to_vec::<MulOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn div_scalar(&self, rhs: $T) -> Vec<$T> {
                    binary_scalar_to_vec::<DivOp, _>(self, rhs)
                }

                #[inline]
                fn add_scalar_assign(&mut self, rhs: $T) {
                    <$T as ArithElement>::binary_scalar_in_place::<AddOp>(self, rhs);
                }

                #[inline]
                fn sub_scalar_assign(&mut self, rhs: $T) {
                    <$T as ArithElement>::binary_scalar_in_place::<SubOp>(self, rhs);
                }

                #[inline]
                fn mul_scalar_assign(&mut self, rhs: $T) {
                    <$T as ArithElement>::binary_scalar_in_place::<MulOp>(self, rhs);
                }

                #[inline]
                fn div_scalar_assign(&mut self, rhs: $T) {
                    <$T as ArithElement>::binary_scalar_in_place::<DivOp>(self, rhs);
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn less(&self, rhs: &[$T]) -> Vec<bool> {
                    cmp_to_vec::<LtOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn less_equal(&self, rhs: &[$T]) -> Vec<bool> {
                    cmp_to_vec::<LeOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn greater(&self, rhs: &[$T]) -> Vec<bool> {
                    cmp_to_vec::<GtOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn greater_equal(&self, rhs: &[$T]) -> Vec<bool> {
                    cmp_to_vec::<GeOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn equal(&self, rhs: &[$T]) -> Vec<bool> {
                    cmp_to_vec::<EqOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn not_equal(&self, rhs: &[$T]) -> Vec<bool> {
                    cmp_to_vec::<NeOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn less_scalar(&self, rhs: $T) -> Vec<bool> {
                    cmp_scalar_to_vec::<LtOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn less_equal_scalar(&self, rhs: $T) -> Vec<bool> {
                    cmp_scalar_to_vec::<LeOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn greater_scalar(&self, rhs: $T) -> Vec<bool> {
                    cmp_scalar_to_vec::<GtOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn greater_equal_scalar(&self, rhs: $T) -> Vec<bool> {
                    cmp_scalar_to_vec::<GeOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn equal_scalar(&self, rhs: $T) -> Vec<bool> {
                    cmp_scalar_to_vec::<EqOp, _>(self, rhs)
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn not_equal_scalar(&self, rhs: $T) -> Vec<bool> {
                    cmp_scalar_to_vec::<NeOp, _>(self, rhs)
                }

                #[inline]
                fn axpy(&mut self, a: $T, x: &[$T]) {
                    <$T>::run(Map::<_, AxpyOp, 2, 1>::in_place(self, [x], [a]));
                }

                #[inline]
                fn axpby(&mut self, a: $T, x: &[$T], b: $T) {
                    <$T>::run(Map::<_, AxpbyOp, 2, 2>::in_place(self, [x], [a, b]));
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn mul_add(&self, b: &[$T], c: &[$T]) -> Vec<$T> {
                    map_to_vec::<MulAddOp, _, 3>([self, b, c])
                }

                #[inline]
                fn mul_add_assign(&mut self, b: &[$T], c: &[$T]) {
                    <$T>::run(Map::<_, MulAddOp, 3, 0>::in_place(self, [b, c], []));
                }

                #[inline]
                fn mul_add_scalar_assign(&mut self, a: $T, b: $T) {
                    <$T>::run(Map::<_, MulAddScalarOp, 1, 2>::in_place(self, [], [a, b]));
                }

                #[inline]
                fn min_assign(&mut self, rhs: &[$T]) {
                    <$T>::run(Map::<_, MinOp, 2, 0>::in_place(self, [rhs], []));
                }

                #[inline]
                fn max_assign(&mut self, rhs: &[$T]) {
                    <$T>::run(Map::<_, MaxOp, 2, 0>::in_place(self, [rhs], []));
                }

                #[inline]
                fn clamp_bounds_assign(&mut self, lo: &[$T], hi: &[$T]) {
                    debug_check_bounds(lo, hi);
                    <$T>::run(Map::<_, ClampBoundsOp, 3, 0>::in_place(self, [lo, hi], []));
                }

                #[inline]
                fn select_assign(&mut self, mask: &[bool], other: &[$T]) {
                    <$T>::run(Select::new(self, mask, other));
                }

                #[cfg(feature = "alloc")]
                #[inline]
                fn outer(&self, rhs: &[$T]) -> Vec<$T> {
                    outer_to_vec(self, rhs)
                }

                #[inline]
                fn outer_into(&self, rhs: &[$T], out: &mut [$T]) {
                    check_outer(self.len(), rhs.len(), out.len());
                    <$T>::run(Outer::new(self, rhs, 0, as_uninit(out)));
                }

                #[inline]
                fn less_into(&self, rhs: &[$T], out: &mut [bool]) {
                    <$T>::cmp_uninit::<LtOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn less_equal_into(&self, rhs: &[$T], out: &mut [bool]) {
                    <$T>::cmp_uninit::<LeOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn greater_into(&self, rhs: &[$T], out: &mut [bool]) {
                    <$T>::cmp_uninit::<GtOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn greater_equal_into(&self, rhs: &[$T], out: &mut [bool]) {
                    <$T>::cmp_uninit::<GeOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn equal_into(&self, rhs: &[$T], out: &mut [bool]) {
                    <$T>::cmp_uninit::<EqOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn not_equal_into(&self, rhs: &[$T], out: &mut [bool]) {
                    <$T>::cmp_uninit::<NeOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn less_scalar_into(&self, rhs: $T, out: &mut [bool]) {
                    <$T>::cmp_scalar_uninit::<LtOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn less_equal_scalar_into(&self, rhs: $T, out: &mut [bool]) {
                    <$T>::cmp_scalar_uninit::<LeOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn greater_scalar_into(&self, rhs: $T, out: &mut [bool]) {
                    <$T>::cmp_scalar_uninit::<GtOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn greater_equal_scalar_into(&self, rhs: $T, out: &mut [bool]) {
                    <$T>::cmp_scalar_uninit::<GeOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn equal_scalar_into(&self, rhs: $T, out: &mut [bool]) {
                    <$T>::cmp_scalar_uninit::<EqOp>(self, rhs, as_uninit(out));
                }

                #[inline]
                fn not_equal_scalar_into(&self, rhs: $T, out: &mut [bool]) {
                    <$T>::cmp_scalar_uninit::<NeOp>(self, rhs, as_uninit(out));
                }
            }
        )*
    };
}

impl_slice_ext!(f32, f64);

#[cfg(feature = "alloc")]
fn binary_to_vec<Op: BinaryOp, T: ArithElement>(a: &[T], b: &[T]) -> Vec<T> {
    check_lengths(a.len(), b.len());
    let mut out = Vec::with_capacity(a.len());
    T::binary_uninit::<Op>(a, b, &mut out.spare_capacity_mut()[..a.len()]);
    // SAFETY: `binary_uninit` initialised the first `a.len()` elements.
    unsafe { out.set_len(a.len()) };
    out
}

#[cfg(feature = "alloc")]
fn binary_scalar_to_vec<Op: BinaryOp, T: ArithElement>(a: &[T], b: T) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len());
    T::binary_scalar_uninit::<Op>(a, b, &mut out.spare_capacity_mut()[..a.len()]);
    // SAFETY: `binary_scalar_uninit` initialised the first `a.len()` elements.
    unsafe { out.set_len(a.len()) };
    out
}

#[cfg(feature = "alloc")]
fn cmp_to_vec<Op: CmpOp, T: CmpElement>(a: &[T], b: &[T]) -> Vec<bool> {
    check_lengths(a.len(), b.len());
    let mut out = Vec::with_capacity(a.len());
    T::cmp_uninit::<Op>(a, b, &mut out.spare_capacity_mut()[..a.len()]);
    // SAFETY: `cmp_uninit` initialised the first `a.len()` elements.
    unsafe { out.set_len(a.len()) };
    out
}

#[cfg(feature = "alloc")]
fn cmp_scalar_to_vec<Op: CmpOp, T: CmpElement>(a: &[T], b: T) -> Vec<bool> {
    let mut out = Vec::with_capacity(a.len());
    T::cmp_scalar_uninit::<Op>(a, b, &mut out.spare_capacity_mut()[..a.len()]);
    // SAFETY: `cmp_scalar_uninit` initialised the first `a.len()` elements.
    unsafe { out.set_len(a.len()) };
    out
}

#[cfg(feature = "alloc")]
fn map_to_vec<Op: MapOp<N, 0>, T: ReduceElement, const N: usize>(src: [&[T]; N]) -> Vec<T> {
    let len = src[0].len();
    let mut out = Vec::with_capacity(len);
    T::run(Map::<_, Op, N, 0>::uninit(
        src,
        [],
        &mut out.spare_capacity_mut()[..len],
    ));
    // SAFETY: the kernel initialised the first `len` elements.
    unsafe { out.set_len(len) };
    out
}

#[cfg(feature = "alloc")]
fn outer_to_vec<T: ReduceElement>(x: &[T], y: &[T]) -> Vec<T> {
    let len = outer_len(x.len(), y.len());
    let mut out = Vec::with_capacity(len);
    T::run(Outer::new(x, y, 0, &mut out.spare_capacity_mut()[..len]));
    // SAFETY: the kernel initialised the first `len` elements.
    unsafe { out.set_len(len) };
    out
}

/// `m · n`, the length of an outer product.
#[track_caller]
fn outer_len(m: usize, n: usize) -> usize {
    m.checked_mul(n).expect("matrix size overflows usize")
}

#[track_caller]
fn check_outer(m: usize, n: usize, out: usize) {
    assert_eq!(
        out,
        outer_len(m, n),
        "length mismatch: out has {out} elements, the outer product {m} × {n}"
    );
}

/// `out` as the kernels take it. They only write initialised values.
fn as_uninit<T>(out: &mut [T]) -> &mut [MaybeUninit<T>] {
    let (ptr, len) = (out.as_mut_ptr().cast(), out.len());
    // SAFETY: `MaybeUninit<T>` has the layout of `T`. This crate's
    // kernels never write an uninitialised value through it.
    unsafe { core::slice::from_raw_parts_mut(ptr, len) }
}

/// With debug assertions, panics if a lower bound is above its upper bound.
#[inline]
#[track_caller]
fn debug_check_bounds<T: PartialOrd + core::fmt::Debug>(lo: &[T], hi: &[T]) {
    if cfg!(debug_assertions) {
        for (i, (lo, hi)) in lo.iter().zip(hi).enumerate() {
            // Never true for a NaN bound, which is allowed.
            if lo > hi {
                panic!("clamp_bounds: lo[{i}] = {lo:?} > hi[{i}] = {hi:?}");
            }
        }
    }
}

#[track_caller]
fn check_lengths(lhs: usize, rhs: usize) {
    assert_eq!(
        lhs, rhs,
        "length mismatch: lhs has {lhs} elements, rhs has {rhs}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    #[cfg_attr(panic = "abort", ignore = "needs panics to unwind")]
    fn length_mismatch_panics() {
        let panics = |f: &mut dyn FnMut()| catch_unwind(AssertUnwindSafe(f)).is_err();
        let (a, b) = ([1.0_f32; 9], [1.0_f32; 8]);
        let mut c = a;
        assert!(panics(&mut || c.add_assign(&b)));
        #[cfg(feature = "alloc")]
        assert!(panics(&mut || drop(a.div(&b))));
        #[cfg(feature = "alloc")]
        assert!(panics(&mut || drop(a.less(&b))));
        #[cfg(feature = "alloc")]
        assert!(panics(&mut || drop(a.mul_add(&a, &b))));
        assert!(panics(&mut || c.axpy(1.0, &b)));
        assert!(panics(&mut || c.axpby(1.0, &b, 1.0)));
        assert!(panics(&mut || c.mul_add_assign(&b, &a)));
        assert!(panics(&mut || c.mul_add_assign(&a, &b)));
        assert!(panics(&mut || c.min_assign(&b)));
        assert!(panics(&mut || c.max_assign(&b)));
        assert!(panics(&mut || c.clamp_bounds_assign(&b, &a)));
        assert!(panics(&mut || c.clamp_bounds_assign(&a, &b)));
        assert!(panics(&mut || c.select_assign(&[true; 8], &a)));
        assert!(panics(&mut || c.select_assign(&[true; 9], &b)));
        assert!(panics(&mut || a.less_into(&b, &mut [false; 9])));
        assert!(panics(&mut || a.less_into(&a, &mut [false; 8])));
        assert!(panics(&mut || a.less_scalar_into(1.0, &mut [false; 8])));
        // Nothing was written before the panics.
        assert_eq!(c, a);
    }

    #[test]
    fn works_on_vec_and_arrays() {
        let mut v = std::vec![1.0_f32, 2.0, 3.0];
        v.sub_assign(&[1.0, 1.0, 1.0]);
        assert_eq!(v, [0.0, 1.0, 2.0]);
        #[cfg(feature = "alloc")]
        assert_eq!([2.0_f32, 4.0].div(&[2.0, 8.0]), [1.0, 0.5]);
        let mut w = std::vec![1.0_f64, 2.0, 3.0];
        w.mul_assign(&[2.0, 2.0, 2.0]);
        assert_eq!(w, [2.0, 4.0, 6.0]);
        #[cfg(feature = "alloc")]
        assert_eq!(w.less_scalar(4.0), [true, false, false]);
    }

    #[test]
    #[cfg_attr(not(debug_assertions), ignore = "checked with debug assertions")]
    #[should_panic(expected = "clamp_bounds: lo[1]")]
    fn crossed_bounds_panic() {
        [0.0_f64; 3].clamp_bounds_assign(&[0.0, 2.0, 0.0], &[1.0; 3]);
    }

    /// Each public method calls its own operation.
    #[test]
    fn public_updates() {
        let x = [1.0_f64, -2.0, 3.0];
        let run = |f: &dyn Fn(&mut [f64])| {
            let mut y = [10.0, 20.0, -30.0];
            f(&mut y);
            y
        };
        assert_eq!(run(&|y| y.axpy(2.0, &x)), [12.0, 16.0, -24.0]);
        assert_eq!(run(&|y| y.axpby(2.0, &x, 0.5)), [7.0, 6.0, -9.0]);
        assert_eq!(
            run(&|y| y.mul_add_assign(&x, &[1.0; 3])),
            [11.0, -39.0, -89.0]
        );
        #[cfg(feature = "alloc")]
        assert_eq!(x.mul_add(&[2.0; 3], &x), [3.0, -6.0, 9.0]);
        assert_eq!(
            run(&|y| y.mul_add_scalar_assign(0.5, 1.0)),
            [6.0, 11.0, -14.0]
        );
        assert_eq!(run(&|y| y.min_assign(&x)), [1.0, -2.0, -30.0]);
        assert_eq!(run(&|y| y.max_assign(&x)), [10.0, 20.0, 3.0]);
        let nan = f64::NAN;
        let clamp = |y: &mut [f64]| y.clamp_bounds_assign(&[-1.0, nan, -5.0], &[1.0, 2.0, nan]);
        assert_eq!(run(&clamp), [1.0, 2.0, -5.0]);
        assert_eq!(
            run(&|y| y.select_assign(&[true, false, true], &x)),
            [1.0, 20.0, 3.0]
        );
    }

    #[test]
    fn public_outer() {
        let (x, y) = ([1.0_f64, -2.0], [3.0, 0.0, 5.0]);
        let want = [3.0, 0.0, 5.0, -6.0, -0.0, -10.0];
        let mut out = [f64::NAN; 6];
        x.outer_into(&y, &mut out);
        assert_eq!(out.map(f64::to_bits), want.map(f64::to_bits));
        #[cfg(feature = "alloc")]
        {
            assert_eq!(x.outer(&y), want);
            assert!(x.outer(&[]).is_empty());
            assert!([].outer(&y).is_empty());
        }
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn outer_into_wrong_length_panics() {
        [1.0_f32; 2].outer_into(&[1.0; 3], &mut [0.0; 5]);
    }

    /// The `_into` comparisons, against the operators.
    #[test]
    fn comparisons_into() {
        let a: [f32; 37] =
            core::array::from_fn(|i| if i % 5 == 0 { f32::NAN } else { (i % 3) as f32 });
        let b: [f32; 37] = core::array::from_fn(|i| (i % 4) as f32);
        type Into = fn(&[f32], &[f32], &mut [bool]);
        type ScalarInto = fn(&[f32], f32, &mut [bool]);
        type Op = fn(f32, f32) -> bool;
        let cases: [(Into, ScalarInto, Op); 6] = [
            (SliceExt::less_into, SliceExt::less_scalar_into, |a, b| {
                a < b
            }),
            (
                SliceExt::less_equal_into,
                SliceExt::less_equal_scalar_into,
                |a, b| a <= b,
            ),
            (
                SliceExt::greater_into,
                SliceExt::greater_scalar_into,
                |a, b| a > b,
            ),
            (
                SliceExt::greater_equal_into,
                SliceExt::greater_equal_scalar_into,
                |a, b| a >= b,
            ),
            (SliceExt::equal_into, SliceExt::equal_scalar_into, |a, b| {
                a == b
            }),
            (
                SliceExt::not_equal_into,
                SliceExt::not_equal_scalar_into,
                |a, b| a != b,
            ),
        ];
        for (k, (into, scalar_into, op)) in cases.into_iter().enumerate() {
            for start in [false, true] {
                let mut out = [start; 37];
                into(&a, &b, &mut out);
                assert_eq!(out, core::array::from_fn(|i| op(a[i], b[i])), "case {k}");
                let mut out = [start; 37];
                scalar_into(&a, 1.0, &mut out);
                assert_eq!(
                    out,
                    core::array::from_fn(|i| op(a[i], 1.0)),
                    "scalar case {k}"
                );
            }
        }
    }
}
