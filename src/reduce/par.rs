//! [`ParSliceReduce`]: [`SliceReduce`](super::SliceReduce) on several
//! threads, from [`PARALLEL_EXT_THRESHOLD`] elements on.
//!
//! For sums, slices are cut along the tree in which the driver combines its
//! chunks, so the results have the same bits as on one thread. For the
//! extremes the order does not matter.

use rayon::prelude::*;

use super::driver::{Extreme, ExtremeOp, Find, Fold, FoldOp, Predicate};
use super::lanes::GreaterOrNanLanes;
use super::{
    AsumOp, DotOp, Greatest, Least, ReduceElement, SliceReduce, SumOp, Threads, arg_extreme,
    extreme, nrm2,
};
use crate::{PARALLEL_CHUNK_SIZE, PARALLEL_EXT_THRESHOLD};

/// Longest slice handed to one task. A power of two times the chunk size, so
/// that it is a whole subtree.
const TASK_SIZE: usize = 4 * PARALLEL_CHUNK_SIZE;

/// The reductions of [`SliceReduce`](crate::SliceReduce) on several threads,
/// for `[f32]` and `[f64]` (with the `rayon` feature).
///
/// Slices up to 524 288 elements (twice
/// [`PARALLEL_SIMD_THRESHOLD`](crate::PARALLEL_SIMD_THRESHOLD)) run on the
/// calling thread. The results are the same, bit for bit, as `SliceReduce`'s,
/// whatever the number of threads (NaN results may differ in sign and
/// payload).
///
/// ```
/// use simdly::ParSliceReduce;
///
/// let x = vec![0.5_f32; 1_000_000];
/// assert_eq!(x.par_sum(), 500_000.0);
/// assert_eq!(x.par_dot(&x), 250_000.0);
/// assert_eq!(x.par_argmax(), Some(0));
/// ```
pub trait ParSliceReduce<T>: crate::ops::sealed::Sealed {
    /// [`SliceReduce::sum`](crate::SliceReduce::sum) on several threads.
    fn par_sum(&self) -> T;
    /// [`SliceReduce::asum`](crate::SliceReduce::asum) on several threads.
    fn par_asum(&self) -> T;
    /// [`SliceReduce::dot`](crate::SliceReduce::dot) on several threads.
    ///
    /// # Panics
    ///
    /// If `rhs` and `self` have different lengths.
    fn par_dot(&self, rhs: &[T]) -> T;
    /// [`SliceReduce::nrm2`](crate::SliceReduce::nrm2) on several threads.
    fn par_nrm2(&self) -> T;
    /// [`SliceReduce::amax`](crate::SliceReduce::amax) on several threads.
    fn par_amax(&self) -> T;
    /// [`SliceReduce::min`](crate::SliceReduce::min) on several threads.
    fn par_min(&self) -> Option<T>;
    /// [`SliceReduce::max`](crate::SliceReduce::max) on several threads.
    fn par_max(&self) -> Option<T>;
    /// [`SliceReduce::argmin`](crate::SliceReduce::argmin) on several threads.
    fn par_argmin(&self) -> Option<usize>;
    /// [`SliceReduce::argmax`](crate::SliceReduce::argmax) on several threads.
    fn par_argmax(&self) -> Option<usize>;
}

/// `par_` methods without arguments: the single-threaded one for short slices.
macro_rules! par_methods {
    ($($par:ident, $serial:ident -> $R:ty: |$x:ident| $parallel:expr;)*) => {
        $(
            fn $par(&self) -> $R {
                if self.len() <= PARALLEL_EXT_THRESHOLD {
                    return self.$serial();
                }
                let $x = self;
                $parallel
            }
        )*
    };
}

macro_rules! impl_par_slice_reduce {
    ($($T:ty),*) => {
        $(
            impl ParSliceReduce<$T> for [$T] {
                par_methods! {
                    par_sum, sum -> $T: |x| fold_sum::<$T, SumOp>(x);
                    par_asum, asum -> $T: |x| fold_sum::<$T, AsumOp>(x);
                    par_nrm2, nrm2 -> $T: |x| nrm2::<$T, Rayon>(x);
                    par_amax, amax -> $T: |x| Rayon::extreme::<GreaterOrNanLanes>(x);
                    par_min, min -> Option<$T>: |x| extreme::<$T, Least, Rayon>(x);
                    par_max, max -> Option<$T>: |x| extreme::<$T, Greatest, Rayon>(x);
                    par_argmin, argmin -> Option<usize>: |x| arg_extreme::<$T, Least, Rayon>(x);
                    par_argmax, argmax -> Option<usize>: |x| arg_extreme::<$T, Greatest, Rayon>(x);
                }

                fn par_dot(&self, rhs: &[$T]) -> $T {
                    assert_eq!(self.len(), rhs.len(), "length mismatch");
                    if self.len() <= PARALLEL_EXT_THRESHOLD {
                        return self.dot(rhs);
                    }
                    tree([self, rhs], &|x| <$T>::run(Fold::<_, DotOp, 2>::new(x)))
                }
            }
        )*
    };
}

impl_par_slice_reduce!(f32, f64);

/// The threads of rayon's pool.
struct Rayon;

impl<T: ReduceElement> Threads<T> for Rayon {
    fn fold<Op: FoldOp<1>>(x: &[T]) -> T {
        tree([x], &|x| T::run(Fold::<_, Op, 1>::new(x)))
    }

    fn extreme<Op: ExtremeOp>(x: &[T]) -> T {
        x.par_chunks(TASK_SIZE)
            .map(|x| T::run(Extreme::<_, Op>::new(x)))
            .reduce(|| T::from_f32(Op::START), Op::apply)
    }

    fn any<P: Predicate>(x: &[T], target: T) -> bool {
        x.par_chunks(TASK_SIZE)
            .any(|x| T::run(Find::<_, P>::new(x, target)).is_some())
    }

    fn chunk_extreme<Op: ExtremeOp>(x: &[T]) -> (usize, T) {
        x.par_chunks(PARALLEL_CHUNK_SIZE)
            .map(|x| T::run(Extreme::<_, Op>::new(x)))
            .enumerate()
            .reduce(
                || (0, T::from_f32(Op::START)),
                // Rayon keeps the order of the chunks, so `a` comes first: it
                // wins unless `b` is strictly better.
                |a, b| {
                    if Op::apply(b.1, a.1).ne(a.1) { b } else { a }
                },
            )
    }
}

/// The sum of the terms of `x`, with the accumulators of `sum`.
fn fold_sum<T: ReduceElement, Op: FoldOp<1>>(x: &[T]) -> T {
    tree([x], &|x| T::run_sum(Fold::<_, Op, 1>::new(x)))
}

/// `leaf` on the subtrees of `x` of up to [`TASK_SIZE`] elements, added up
/// along the tree. `leaf` calls a kernel; it is not inlined into one, so it can
/// be a closure.
fn tree<T: ReduceElement, const N: usize>(
    x: [&[T]; N],
    leaf: &(impl Fn([&[T]; N]) -> T + Sync),
) -> T {
    let n = x[0].len();
    if n <= TASK_SIZE {
        return leaf(x);
    }
    // The left subtree has the largest power of two below the number of chunks.
    let chunks = n.div_ceil(PARALLEL_CHUNK_SIZE);
    let left = chunks.next_power_of_two() / 2 * PARALLEL_CHUNK_SIZE;
    let (a, b) = rayon::join(
        || tree(x.map(|x| &x[..left]), leaf),
        || tree(x.map(|x| &x[left..]), leaf),
    );
    a + b
}
