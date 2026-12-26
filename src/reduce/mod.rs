//! Reductions: a slice, or the lanes of a register, down to one value.
//!
//! `driver` has the loops, `lanes` the operations on registers; this module
//! defines each reduction with them, for one thread, and `par` for several.

mod driver;
pub(crate) mod lanes;
#[cfg(feature = "rayon")]
pub(crate) mod par;
#[cfg(test)]
mod tests;

pub(crate) use driver::Kernel;
use driver::{Extreme, ExtremeOp, Find, Fold, FoldOp, Predicate};
use lanes::{GreaterLanes, GreaterOrNanLanes, LesserLanes};
pub(crate) use lanes::{LaneOp, MaxLanes, MinLanes, Reduce};

use crate::PARALLEL_CHUNK_SIZE as CHUNK_SIZE;
use crate::math::{Element, Float};
use crate::ops::Compare;
use crate::ops::sealed::Sealed;
use crate::simd::SimdVector;

/// Reductions of a slice to one value, using the fastest backend available
/// (see [`backend`](crate::backend)).
///
/// Implemented for `[f32]` and `[f64]`, so it also applies to `Vec<f32>`,
/// arrays and anything else that dereferences to a slice.
///
/// ```
/// use simdly::SliceReduce;
///
/// let x = [3.0_f64, -4.0, 1.0];
/// assert_eq!(x.sum(), 0.0);
/// assert_eq!(x.dot(&[1.0, 2.0, 5.0]), 0.0);
/// assert_eq!(x.min(), Some(-4.0));
/// assert_eq!(x.argmin(), Some(1));
/// ```
///
/// | Method | NaN elements | Same bits on every backend |
/// |---|---|---|
/// | [`sum`](Self::sum), [`asum`](Self::asum) | give NaN | yes |
/// | [`dot`](Self::dot), [`nrm2`](Self::nrm2) | give NaN (`nrm2`: unless an element is infinite) | no |
/// | [`amax`](Self::amax) | give NaN | yes |
/// | [`min`](Self::min), [`max`](Self::max), [`argmin`](Self::argmin), [`argmax`](Self::argmax) | are ignored | yes |
///
/// (NaN results may differ in sign and payload.) With the `rayon` feature,
/// `ParSliceReduce` runs the same reductions on several threads, with the same
/// results.
///
/// # Error bounds
///
/// `min`, `max`, `argmin`, `argmax` and `amax` are exact. For the others,
/// with `n` the length, `ε = T::EPSILON` and `W` partial sums,
///
/// `d(W) = min(n, ⌈min(n, 16384) / W⌉ + log₂ W + ⌈log₂⌈n / 16384⌉⌉)`
///
/// bounds the number of roundings each element goes through. It grows slowly:
/// 523 for a million `f64`, where `iter().sum()` has a million.
pub trait SliceReduce<T>: Sealed {
    /// The sum of the elements; `+0.0` for an empty slice.
    ///
    /// Within `d(W)·ε·Σ|self[i]|` of the exact sum, `W` being 64 for `f32` and
    /// 32 for `f64`.
    ///
    /// **The result has the same bits on every backend**, because the
    /// elements are always added in the same order.
    ///
    /// ```
    /// use simdly::SliceReduce;
    ///
    /// let x = [1.0_f32, 2.0, 3.0];
    /// assert_eq!(x.sum(), 6.0);
    /// ```
    fn sum(&self) -> T;

    /// The sum of the absolute values (the L1 norm); `+0.0` for an empty
    /// slice.
    ///
    /// Within a relative error of `d(W)·ε`, with the `W` of
    /// [`sum`](Self::sum), and the same bits on every backend.
    ///
    /// ```
    /// use simdly::SliceReduce;
    ///
    /// assert_eq!([1.0_f32, -2.0, 3.0].asum(), 6.0);
    /// ```
    fn asum(&self) -> T;

    /// The dot product, `Σ self[i] · rhs[i]`; `+0.0` for empty slices.
    ///
    /// Within `(d(W) + 1)·ε·Σ|self[i] · rhs[i]|` of the exact value, barring
    /// underflow, `W` being 8 times the lanes of the backend's registers.
    ///
    /// The last bits may differ between backends: only AVX2, AVX-512 and NEON
    /// fuse the multiplications with the additions.
    ///
    /// # Panics
    ///
    /// If `rhs` and `self` have different lengths.
    fn dot(&self, rhs: &[T]) -> T;

    /// The Euclidean norm, `√Σ self[i]²`; `+0.0` for an empty slice.
    ///
    /// No intermediate overflow or underflow: the result is infinite only if
    /// the norm is too large for `T`, or an element is infinite. As with
    /// `hypot`, an infinite element gives `+∞` even
    /// if another one is NaN.
    ///
    /// Within a relative error of `(d(W)/2 + 2)·ε`, with the `W` of
    /// [`dot`](Self::dot), if the result is a normal number.
    ///
    /// ```
    /// use simdly::SliceReduce;
    ///
    /// assert_eq!([3.0_f32, -4.0].nrm2(), 5.0);
    /// assert_eq!([3e30_f32, -4e30].nrm2(), 5e30);
    /// ```
    fn nrm2(&self) -> T;

    /// The largest absolute value (the L∞ norm); `+0.0` for an empty slice.
    ///
    /// **NaN if any element is NaN**, unlike [`max`](Self::max): a test such as
    /// `gradient.amax() < tolerance` is then false for a gradient with a NaN.
    ///
    /// ```
    /// use simdly::SliceReduce;
    ///
    /// assert_eq!([1.0_f32, -3.0, 2.0].amax(), 3.0);
    /// assert!([1.0, f32::NAN].amax().is_nan());
    /// ```
    fn amax(&self) -> T;

    /// The smallest element, ignoring NaNs; `None` if there is no other.
    /// `-0.0` is smaller than `+0.0`.
    ///
    /// ```
    /// use simdly::SliceReduce;
    ///
    /// assert_eq!([2.0, f32::NAN, 1.0].min(), Some(1.0));
    /// assert_eq!([f32::NAN].min(), None);
    /// ```
    fn min(&self) -> Option<T>;

    /// The largest element, ignoring NaNs; `None` if there is no other.
    /// `+0.0` is larger than `-0.0`.
    fn max(&self) -> Option<T>;

    /// The index of the smallest element, ignoring NaNs; `None` if there is no
    /// other. The first one if several are equal, `-0.0` and `+0.0` included.
    ///
    /// ```
    /// use simdly::SliceReduce;
    ///
    /// assert_eq!([2.0, f32::NAN, 1.0, 1.0].argmin(), Some(2));
    /// ```
    fn argmin(&self) -> Option<usize>;

    /// The index of the largest element, with the rules of
    /// [`argmin`](Self::argmin).
    fn argmax(&self) -> Option<usize>;
}

macro_rules! impl_slice_reduce {
    ($($T:ty),*) => {
        $(
            impl SliceReduce<$T> for [$T] {
                #[inline]
                fn sum(&self) -> $T {
                    <$T>::run_sum(Fold::<_, SumOp, 1>::new([self]))
                }

                #[inline]
                fn asum(&self) -> $T {
                    <$T>::run_sum(Fold::<_, AsumOp, 1>::new([self]))
                }

                #[inline]
                fn dot(&self, rhs: &[$T]) -> $T {
                    <$T>::run(Fold::<_, DotOp, 2>::new([self, rhs]))
                }

                #[inline]
                fn nrm2(&self) -> $T {
                    nrm2::<$T, OneThread>(self)
                }

                #[inline]
                fn amax(&self) -> $T {
                    <$T>::run(Extreme::<_, GreaterOrNanLanes>::new(self))
                }

                #[inline]
                fn min(&self) -> Option<$T> {
                    extreme::<$T, Least, OneThread>(self)
                }

                #[inline]
                fn max(&self) -> Option<$T> {
                    extreme::<$T, Greatest, OneThread>(self)
                }

                #[inline]
                fn argmin(&self) -> Option<usize> {
                    arg_extreme::<$T, Least, OneThread>(self)
                }

                #[inline]
                fn argmax(&self) -> Option<usize> {
                    arg_extreme::<$T, Greatest, OneThread>(self)
                }
            }
        )*
    };
}

impl_slice_reduce!(f32, f64);

macro_rules! fold_ops {
    ($($(#[$doc:meta])* $Op:ident<$N:literal>: |$acc:ident, $x:pat_param| $step:expr;)*) => {
        $(
            $(#[$doc])*
            struct $Op;

            impl FoldOp<$N> for $Op {
                #[inline(always)]
                fn step<V: Float>($acc: V, $x: [V; $N]) -> V {
                    $step
                }
            }
        )*
    };
}

fold_ops! {
    /// Adds the elements.
    SumOp<1>: |acc, [x]| acc + x;
    /// Adds their absolute values.
    AsumOp<1>: |acc, [x]| acc + x.abs();
    /// Adds the products of two slices' elements.
    DotOp<2>: |acc, [x, y]| x.mul_add(y, acc);
    /// Adds the squares: [`DotOp`] of a slice with itself, to the bit.
    SquareOp<1>: |acc, [x]| x.mul_add(x, acc);
    /// Adds the squares of the elements times `SCALE_DOWN`.
    SquareDownOp<1>: |acc, [x]| {
        let x = x * x.constant(V::Elem::SCALE_DOWN);
        x.mul_add(x, acc)
    };
    /// Adds the squares of the elements times `SCALE_UP`.
    SquareUpOp<1>: |acc, [x]| {
        let x = x * x.constant(V::Elem::SCALE_UP);
        x.mul_add(x, acc)
    };
}

impl ExtremeOp for LesserLanes {
    const START: f32 = f32::INFINITY;
}

impl ExtremeOp for GreaterLanes {
    const START: f32 = f32::NEG_INFINITY;
}

impl ExtremeOp for GreaterOrNanLanes {
    const START: f32 = 0.0;

    #[inline(always)]
    fn term<V: Float>(x: V) -> V {
        x.abs()
    }
}

/// `x == target`.
struct Equal;

impl Predicate for Equal {
    #[inline(always)]
    fn matches<V: Float>(x: V, target: V) -> V::Mask {
        x.eq(target)
    }
}

/// `x` is a zero with the sign of the zero `target`, given that neither
/// `x < 0` with `target = -0.0` nor `x > 0` with `target = +0.0` occurs.
struct SameZero;

impl Predicate for SameZero {
    #[inline(always)]
    fn matches<V: Float>(x: V, target: V) -> V::Mask {
        // The only division whose result is that infinity: `x` has the other
        // sign if it is not zero, and NaN stays NaN.
        let one = x.constant(V::Elem::from_f32(1.0));
        (one / x).eq(one / target)
    }
}

/// Which extreme a function looks for.
trait Direction {
    /// Combines elements; leaves out NaNs and the signs of zeros.
    type Op: ExtremeOp;
    /// The zero that comes first in this direction.
    const ZERO: f32;
}

/// Towards the smallest element.
struct Least;

impl Direction for Least {
    type Op = LesserLanes;
    const ZERO: f32 = -0.0;
}

/// Towards the largest element.
struct Greatest;

impl Direction for Greatest {
    type Op = GreaterLanes;
    const ZERO: f32 = 0.0;
}

/// Where the loops run: on the calling thread, or on several.
trait Threads<T: ReduceElement> {
    /// The sum of the terms of `x`.
    fn fold<Op: FoldOp<1>>(x: &[T]) -> T;

    /// The elements of `x` combined with `Op`.
    fn extreme<Op: ExtremeOp>(x: &[T]) -> T;

    /// The index of the first element that matches `target`, on the calling
    /// thread.
    fn find<P: Predicate>(x: &[T], target: T) -> Option<usize> {
        T::run(Find::<_, P>::new(x, target))
    }

    /// Whether an element matches `target`.
    fn any<P: Predicate>(x: &[T], target: T) -> bool;

    /// The chunk (of [`CHUNK_SIZE`] elements) with the extreme element and
    /// that element, the first one if several have it.
    fn chunk_extreme<Op: ExtremeOp>(x: &[T]) -> (usize, T);
}

/// The calling thread.
struct OneThread;

impl<T: ReduceElement> Threads<T> for OneThread {
    #[inline]
    fn fold<Op: FoldOp<1>>(x: &[T]) -> T {
        T::run(Fold::<_, Op, 1>::new([x]))
    }

    #[inline]
    fn extreme<Op: ExtremeOp>(x: &[T]) -> T {
        T::run(Extreme::<_, Op>::new(x))
    }

    #[inline]
    fn any<P: Predicate>(x: &[T], target: T) -> bool {
        Self::find::<P>(x, target).is_some()
    }

    #[inline]
    fn chunk_extreme<Op: ExtremeOp>(x: &[T]) -> (usize, T) {
        let mut best = (0, T::from_f32(Op::START));
        for (c, x) in x.chunks(CHUNK_SIZE).enumerate() {
            let value = Self::extreme::<Op>(x);
            // Strictly better: `Op` keeps its second operand otherwise.
            if Op::apply(value, best.1).ne(best.1) {
                best = (c, value);
            }
        }
        best
    }
}

/// [`SliceReduce::nrm2`].
#[inline]
fn nrm2<T: ReduceElement, On: Threads<T>>(x: &[T]) -> T {
    let sum = On::fold::<SquareOp>(x);
    let infinity = T::from_f32(f32::INFINITY);
    // At or above this, the error of the squares that underflow, half the
    // smallest subnormal each, is at most `ε/2` of the sum.
    let tiny = T::from_usize(x.len()) * T::MIN_POSITIVE;
    if sum.ge(tiny) && sum.lt(infinity) {
        sum.sqrt()
    } else if sum.lt(tiny) {
        On::fold::<SquareUpOp>(x).sqrt() * T::SCALE_DOWN
    } else if sum.eq(infinity) {
        On::fold::<SquareDownOp>(x).sqrt() * T::SCALE_UP
    } else if On::any::<Equal>(x, infinity) || On::any::<Equal>(x, -infinity) {
        infinity
    } else {
        // NaN: there is no other way to get one.
        sum
    }
}

/// [`SliceReduce::min`] or [`SliceReduce::max`].
#[inline]
fn extreme<T: ReduceElement, D: Direction, On: Threads<T>>(x: &[T]) -> Option<T> {
    let value = On::extreme::<D::Op>(x);
    let start = T::from_f32(D::Op::START);
    if value.eq(T::from_f32(0.0)) {
        // The loop does not tell the zeros apart.
        let zero = T::from_f32(D::ZERO);
        Some(if On::any::<SameZero>(x, zero) {
            zero
        } else {
            -zero
        })
    } else if value.eq(start) && !On::any::<Equal>(x, start) {
        None
    } else {
        Some(value)
    }
}

/// [`SliceReduce::argmin`] or [`SliceReduce::argmax`].
#[inline]
fn arg_extreme<T: ReduceElement, D: Direction, On: Threads<T>>(x: &[T]) -> Option<usize> {
    let (chunk, value) = On::chunk_extreme::<D::Op>(x);
    // If no element is better than the start, the first one equal to it can be
    // in any chunk.
    let start = if value.eq(T::from_f32(D::Op::START)) {
        0
    } else {
        chunk * CHUNK_SIZE
    };
    On::find::<Equal>(&x[start..], value).map(|i| start + i)
}

/// An element type with [`Kernel`]s: `f32` or `f64`. The reductions run on it,
/// and the element-wise operations of `ops::update`.
pub(crate) trait ReduceElement:
    Element
    + Float<Elem = Self>
    + Compare<Mask = bool>
    + SimdVector<Scalar = Self>
    + Reduce
    + Send
    + Sync
{
    /// `n`, rounded.
    fn from_usize(n: usize) -> Self;

    /// Runs `kernel` on the fastest backend, with 8 registers of accumulators:
    /// enough to start two multiply-adds of latency 4 in each cycle.
    fn run<K: Kernel<Self>>(kernel: K) -> K::Output;

    /// Runs `kernel` on the fastest backend, with [`SUM_BYTES`] of
    /// accumulators.
    fn run_sum<K: Kernel<Self>>(kernel: K) -> K::Output;

    /// [`run`](Self::run) on every backend this CPU supports, whatever
    /// dispatch would pick: `(backend, result)` pairs.
    #[cfg(test)]
    fn run_every_backend<K: Kernel<Self>>(
        kernel: impl Fn() -> K,
    ) -> std::vec::Vec<(&'static str, K::Output)>;

    /// [`run_sum`](Self::run_sum) on every backend this CPU supports.
    #[cfg(test)]
    fn run_sum_every_backend<K: Kernel<Self>>(
        kernel: impl Fn() -> K,
    ) -> std::vec::Vec<(&'static str, K::Output)>;
}

/// Bytes of accumulators [`run_sum`](ReduceElement::run_sum) uses, the same on
/// every backend: with the tree of the driver, that makes sums identical
/// everywhere. Changing it changes the results.
const SUM_BYTES: usize = 256;

/// Registers of accumulators for `run_sum`, for registers of `bytes` bytes.
const fn sum_registers(bytes: usize) -> usize {
    SUM_BYTES / bytes
}

/// Registers of accumulators for `run`.
const fn registers(_bytes: usize) -> usize {
    8
}

/// `$kernel` on the fastest backend, with `$registers(size of a register)`
/// accumulators.
macro_rules! run {
    ($registers:ident, $kernel:expr;
     $T:ty, $avx512:ident, $avx2:ident, $sse41:ident, $neon:ident, $wasm:ident) => {
        dispatch! {
            avx512 => x86::avx512_run::<x86::$avx512, _, _, { $registers(size_of::<x86::$avx512>()) }>($kernel),
            avx2 => x86::avx2_run::<x86::$avx2, _, _, { $registers(size_of::<x86::$avx2>()) }>($kernel),
            sse41 => x86::sse41_run::<x86::$sse41, _, _, { $registers(size_of::<x86::$sse41>()) }>($kernel),
            neon => neon::run::<neon::$neon, _, _, { $registers(size_of::<neon::$neon>()) }>($kernel),
            wasm => wasm::run::<wasm::$wasm, _, _, { $registers(size_of::<wasm::$wasm>()) }>($kernel),
            scalar => scalar_run::<$T, _, { $registers(size_of::<$T>()) }>($kernel),
        }
    };
}

/// [`run!`] on every backend this CPU supports, with a kernel from each call of
/// `$kernel`.
#[cfg(test)]
macro_rules! run_every_backend {
    ($registers:ident, $kernel:expr;
     $T:ty, $avx512:ident, $avx2:ident, $sse41:ident, $neon:ident, $wasm:ident) => {{
        #[allow(unused_mut, reason = "only scalar on some targets")]
        let mut results = std::vec![(
            "scalar",
            scalar_run::<$T, _, { $registers(size_of::<$T>()) }>($kernel()),
        )];
        cfg_x86!(if {
            if crate::detect::has_sse41() {
                // SAFETY: SSE4.1 checked just above.
                let result = unsafe { x86::sse41_run::<x86::$sse41, _, _, { $registers(size_of::<x86::$sse41>()) }>($kernel()) };
                results.push(("sse41", result));
            }
            if crate::detect::has_avx2_fma() {
                // SAFETY: AVX2 + FMA checked just above.
                let result = unsafe { x86::avx2_run::<x86::$avx2, _, _, { $registers(size_of::<x86::$avx2>()) }>($kernel()) };
                results.push(("avx2", result));
            }
            if crate::detect::has_avx512f() {
                // SAFETY: AVX-512F checked just above.
                let result = unsafe { x86::avx512_run::<x86::$avx512, _, _, { $registers(size_of::<x86::$avx512>()) }>($kernel()) };
                results.push(("avx512", result));
            }
        } else {});
        cfg_neon!(if {
            let result = neon::run::<neon::$neon, _, _, { $registers(size_of::<neon::$neon>()) }>($kernel());
            results.push(("neon", result));
        } else {});
        cfg_wasm!(if {
            let result = wasm::run::<wasm::$wasm, _, _, { $registers(size_of::<wasm::$wasm>()) }>($kernel());
            results.push(("wasm", result));
        } else {});
        results
    }};
}

macro_rules! reduce_element {
    ($($T:ty => $($V:ident),*);* $(;)?) => {
        $(
            impl ReduceElement for $T {
                #[inline(always)]
                fn from_usize(n: usize) -> Self {
                    n as $T
                }

                #[inline]
                fn run<K: Kernel<Self>>(kernel: K) -> K::Output {
                    run!(registers, kernel; $T, $($V),*)
                }

                #[inline]
                fn run_sum<K: Kernel<Self>>(kernel: K) -> K::Output {
                    run!(sum_registers, kernel; $T, $($V),*)
                }

                #[cfg(test)]
                fn run_every_backend<K: Kernel<Self>>(
                    kernel: impl Fn() -> K,
                ) -> std::vec::Vec<(&'static str, K::Output)> {
                    run_every_backend!(registers, kernel; $T, $($V),*)
                }

                #[cfg(test)]
                fn run_sum_every_backend<K: Kernel<Self>>(
                    kernel: impl Fn() -> K,
                ) -> std::vec::Vec<(&'static str, K::Output)> {
                    run_every_backend!(sum_registers, kernel; $T, $($V),*)
                }
            }
        )*
    };
}

reduce_element!(
    f32 => F32x16, F32x8, F32x4, F32x4, F32x4;
    f64 => F64x8, F64x4, F64x2, F64x2, F64x2;
);

fn scalar_run<T: ReduceElement, K: Kernel<T>, const R: usize>(kernel: K) -> K::Output {
    // SAFETY: `f32` and `f64` need no ISA.
    unsafe { kernel.run::<T, R>() }
}

cfg_x86! {
    mod x86 {
        use super::ReduceElement;
        use super::driver::Kernel;
        use super::lanes::Reduce;
        use crate::simd::SimdVector;
        pub(super) use crate::simd::avx2::{f32x8::F32x8, f64x4::F64x4};
        pub(super) use crate::simd::avx512::{f32x16::F32x16, f64x8::F64x8};
        pub(super) use crate::simd::sse::{f32x4::F32x4, f64x2::F64x2};

        #[target_feature(enable = "avx512f")]
        pub(super) fn avx512_run<V, T, K, const R: usize>(kernel: K) -> K::Output
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: ReduceElement,
            K: Kernel<T>,
        {
            // SAFETY: AVX-512F is enabled in this function, and `V` is an
            // AVX-512 register type.
            unsafe { kernel.run::<V, R>() }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) fn avx2_run<V, T, K, const R: usize>(kernel: K) -> K::Output
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: ReduceElement,
            K: Kernel<T>,
        {
            // SAFETY: AVX2 + FMA are enabled in this function, and `V` is an
            // AVX2 register type.
            unsafe { kernel.run::<V, R>() }
        }

        #[target_feature(enable = "sse4.1")]
        pub(super) fn sse41_run<V, T, K, const R: usize>(kernel: K) -> K::Output
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: ReduceElement,
            K: Kernel<T>,
        {
            // SAFETY: SSE4.1 is enabled in this function, and `V` is an SSE
            // register type.
            unsafe { kernel.run::<V, R>() }
        }
    }
}

cfg_neon! {
    mod neon {
        use super::ReduceElement;
        use super::driver::Kernel;
        use super::lanes::Reduce;
        use crate::simd::SimdVector;
        pub(super) use crate::simd::neon::{f32x4::F32x4, f64x2::F64x2};

        #[inline]
        pub(super) fn run<V, T, K, const R: usize>(kernel: K) -> K::Output
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: ReduceElement,
            K: Kernel<T>,
        {
            // SAFETY: NEON is enabled at compile time, and `V` is a NEON
            // register type.
            unsafe { kernel.run::<V, R>() }
        }
    }
}

cfg_wasm! {
    mod wasm {
        use super::ReduceElement;
        use super::driver::Kernel;
        use super::lanes::Reduce;
        use crate::simd::SimdVector;
        pub(super) use crate::simd::wasm::{f32x4::F32x4, f64x2::F64x2};

        #[inline]
        pub(super) fn run<V, T, K, const R: usize>(kernel: K) -> K::Output
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: ReduceElement,
            K: Kernel<T>,
        {
            // SAFETY: `simd128` is enabled at compile time, and `V` is a wasm
            // register type.
            unsafe { kernel.run::<V, R>() }
        }
    }
}
