//! The loops of the reductions, on every backend. Each is a [`Kernel`]: a type
//! that carries its arguments and runs on any register type.
//!
//! - [`Fold`]: adds up terms (`sum`, `asum`, `dot`, `nrm2`).
//! - [`Extreme`]: combines elements with an operation that may see an element
//!   twice, and in any order (`min`, `max`, `amax`).
//! - [`Find`]: the index of the first element that matches.
//!
//! # The order of additions
//!
//! A slice is cut into chunks of [`CHUNK_SIZE`] elements. Within a chunk,
//! `R` registers accumulate the terms in turn, which hides the latency of the
//! additions and keeps the rounding error small. They are combined in the tree of
//! [`lanes`](super::lanes), register `r` with register `r + R / 2` first, so
//! the result depends on `R · LANES` but not on `LANES` alone. The chunks'
//! sums are combined in a tree too: `m` chunks split at the largest power of
//! two below `m`, recursively. The parallel functions cut slices along
//! that same tree, hence the same bits.
//!
//! Accumulators start at `+0.0` and can never become `-0.0`, so combining
//! with one that received no term changes nothing. Short slices rely on it to
//! skip work.

use core::marker::PhantomData;

use super::lanes::{AddLanes, LaneOp, Reduce};
use crate::PARALLEL_CHUNK_SIZE as CHUNK_SIZE;
use crate::math::{Element, Float};
use crate::simd::SimdVector;

/// A loop over slices of `T`, with its arguments.
pub(super) trait Kernel<T> {
    /// The result.
    type Output;

    /// Runs the loop on registers of type `V`, `R` of them as accumulators.
    ///
    /// # Safety
    ///
    /// The CPU must support `V`'s ISA.
    unsafe fn run<V, const R: usize>(self) -> Self::Output
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>;
}

/// How the elements at one index of `N` slices add to an accumulator.
pub(super) trait FoldOp<const N: usize> {
    /// `acc` plus the term of `x`, lane-wise.
    fn step<V: Float>(acc: V, x: [V; N]) -> V;
}

/// The sum of the terms of `N` slices, in the order of the module docs.
pub(super) struct Fold<'a, T, Op, const N: usize> {
    x: [&'a [T]; N],
    op: PhantomData<Op>,
}

impl<'a, T, Op: FoldOp<N>, const N: usize> Fold<'a, T, Op, N> {
    /// # Panics
    ///
    /// If the slices have different lengths.
    #[inline(always)]
    pub(super) fn new(x: [&'a [T]; N]) -> Self {
        for y in x {
            assert_eq!(x[0].len(), y.len(), "length mismatch");
        }
        Self { x, op: PhantomData }
    }
}

impl<T, Op: FoldOp<N>, const N: usize> Kernel<T> for Fold<'_, T, Op, N> {
    type Output = T;

    #[inline(always)]
    unsafe fn run<V, const R: usize>(self) -> T
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
    {
        let n = self.x[0].len();
        let x = self.x.map(<[_]>::as_ptr);
        // SAFETY: the caller guarantees the ISA; the slices hold `n` elements.
        let first = unsafe { chunk::<V, Op, N, R>(x, n.min(CHUNK_SIZE)) };
        if n <= CHUNK_SIZE {
            return first;
        }
        // `pending[..depth]`: the sums of the complete subtrees so far, one per
        // set bit of the number of chunks done, largest first.
        let mut pending = [first; usize::BITS as usize];
        let mut depth = 1;
        for c in 1..n.div_ceil(CHUNK_SIZE) {
            let start = c * CHUNK_SIZE;
            // SAFETY: as above, for the elements from `start < n` on.
            let mut sum = unsafe {
                chunk::<V, Op, N, R>(x.map(|x| x.add(start)), (n - start).min(CHUNK_SIZE))
            };
            for _ in 0..c.trailing_ones() {
                depth -= 1;
                sum = pending[depth] + sum;
            }
            pending[depth] = sum;
            depth += 1;
        }
        let mut sum = pending[depth - 1];
        for &left in pending[..depth - 1].iter().rev() {
            sum = left + sum;
        }
        sum
    }
}

/// [`Fold`] on one chunk: `n` elements at each pointer of `x`.
///
/// # Safety
///
/// The CPU must support `V`'s ISA, and each pointer must be valid for `n`
/// reads.
#[inline(always)]
unsafe fn chunk<V, Op, const N: usize, const R: usize>(
    x: [*const V::Scalar; N],
    n: usize,
) -> V::Scalar
where
    V: SimdVector + Reduce<Elem = <V as SimdVector>::Scalar>,
    Op: FoldOp<N>,
{
    const { assert!(R.is_power_of_two()) };
    // SAFETY: the caller guarantees the ISA.
    let zero = unsafe { V::zero() };
    if n <= V::LANES {
        // One register is enough: the others would stay zero.
        // SAFETY: the caller guarantees the ISA and `n` elements.
        let x = x.map(|x| unsafe { load_up_to::<V>(x, n) });
        return Op::step(zero, x).reduce::<AddLanes>();
    }
    let mut acc = [zero; R];
    let mut i = 0;
    while n - i >= R * V::LANES {
        for (r, acc) in acc.iter_mut().enumerate() {
            // SAFETY: the caller guarantees the ISA, and `R · LANES` elements
            // are left from `i` on.
            *acc = Op::step(*acc, x.map(|x| unsafe { V::load(x.add(i + r * V::LANES)) }));
        }
        i += R * V::LANES;
    }
    for acc in &mut acc {
        if i >= n {
            break;
        }
        // SAFETY: the caller guarantees the ISA, and `n − i > 0` elements are
        // left from `i` on.
        *acc = Op::step(*acc, x.map(|x| unsafe { load_up_to::<V>(x.add(i), n - i) }));
        i += V::LANES;
    }
    let mut width = R;
    while width > 1 {
        width /= 2;
        for r in 0..width {
            acc[r] = acc[r] + acc[r + width];
        }
    }
    acc[0].reduce::<AddLanes>()
}

/// The first `min(n, LANES)` elements at `ptr`; the other lanes are zero.
///
/// # Safety
///
/// The CPU must support `V`'s ISA, and `ptr` must be valid for
/// `min(n, LANES)` reads.
#[inline(always)]
unsafe fn load_up_to<V: SimdVector>(ptr: *const V::Scalar, n: usize) -> V {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if n >= V::LANES {
            V::load(ptr)
        } else {
            V::load_partial(ptr, n)
        }
    }
}

/// How [`Extreme`] combines elements: an operation for which the order of the
/// elements, and seeing one twice, make no difference.
pub(super) trait ExtremeOp: LaneOp {
    /// The result for no element.
    const START: f32;

    /// What is combined for the element `x`: itself, by default.
    #[inline(always)]
    fn term<V: Float>(x: V) -> V {
        x
    }
}

/// The elements of a slice, and [`START`](ExtremeOp::START), combined with
/// `Op`.
pub(super) struct Extreme<'a, T, Op> {
    x: &'a [T],
    op: PhantomData<Op>,
}

impl<'a, T, Op: ExtremeOp> Extreme<'a, T, Op> {
    #[inline(always)]
    pub(super) fn new(x: &'a [T]) -> Self {
        Self { x, op: PhantomData }
    }
}

impl<T, Op: ExtremeOp> Kernel<T> for Extreme<'_, T, Op> {
    type Output = T;

    #[inline(always)]
    unsafe fn run<V, const R: usize>(self) -> T
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
    {
        const { assert!(R.is_power_of_two()) };
        let start = T::from_f32(Op::START);
        let (n, ptr) = (self.x.len(), self.x.as_ptr());
        if n < V::LANES {
            return self
                .x
                .iter()
                .fold(start, |acc, &x| Op::apply(Op::term(x), acc));
        }
        // SAFETY: the caller guarantees the ISA.
        let mut acc = [unsafe { V::splat(start) }; R];
        let mut i = 0;
        while n - i >= R * V::LANES {
            for (r, acc) in acc.iter_mut().enumerate() {
                // SAFETY: the caller guarantees the ISA, and `R · LANES`
                // elements are left from `i` on.
                let x = unsafe { V::load(ptr.add(i + r * V::LANES)) };
                *acc = Op::apply(Op::term(x), *acc);
            }
            i += R * V::LANES;
        }
        for acc in &mut acc {
            if i >= n {
                break;
            }
            // The last register overlaps the one before it instead of being
            // partial.
            // SAFETY: the caller guarantees the ISA; `LANES ≤ n`, so the
            // `LANES` elements from `min(i, n − LANES)` on are in the slice.
            let x = unsafe { V::load(ptr.add(i.min(n - V::LANES))) };
            *acc = Op::apply(Op::term(x), *acc);
            i += V::LANES;
        }
        let mut width = R;
        while width > 1 {
            width /= 2;
            for r in 0..width {
                acc[r] = Op::apply(acc[r], acc[r + width]);
            }
        }
        acc[0].reduce::<Op>()
    }
}

/// What [`Find`] looks for.
pub(super) trait Predicate {
    /// Whether each lane of `x` matches `target`.
    fn matches<V: Float>(x: V, target: V) -> V::Mask;
}

/// The index of the first element that matches `target`.
pub(super) struct Find<'a, T, P> {
    x: &'a [T],
    target: T,
    predicate: PhantomData<P>,
}

impl<'a, T, P: Predicate> Find<'a, T, P> {
    #[inline(always)]
    pub(super) fn new(x: &'a [T], target: T) -> Self {
        Self {
            x,
            target,
            predicate: PhantomData,
        }
    }
}

impl<T, P: Predicate> Kernel<T> for Find<'_, T, P> {
    type Output = Option<usize>;

    #[inline(always)]
    unsafe fn run<V, const R: usize>(self) -> Option<usize>
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
    {
        let Self { x, target, .. } = self;
        // SAFETY: the caller guarantees the ISA.
        let targets = unsafe { V::splat(target) };
        let mut i = 0;
        while x.len() - i >= V::LANES {
            // SAFETY: the caller guarantees the ISA, and `LANES` elements are
            // left from `i` on.
            let lanes = unsafe { V::load(x.as_ptr().add(i)) };
            if V::any(P::matches(lanes, targets)) {
                break;
            }
            i += V::LANES;
        }
        // The match is in the next `LANES` elements, or there is none.
        let rest = x[i..].iter();
        rest.take(V::LANES)
            .position(|&x| T::any(P::matches(x, target)))
            .map(|j| i + j)
    }
}
