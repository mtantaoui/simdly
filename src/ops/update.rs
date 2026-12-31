//! The element-wise operations of [`SliceExt`](super::SliceExt) that combine
//! several slices, or slices and scalars: `axpy`, `axpby`, `mul_add`,
//! `min_assign`, `max_assign`, `clamp_bounds_assign`, `select_assign` and
//! `outer`.
//!
//! All but the last two are a [`MapOp`], run by one loop, [`Map`];
//! `select_assign` also reads `bool`s and has its own, [`Select`]; `outer` runs
//! a [`Map`] per row, in [`Outer`]. All three are [`Kernel`]s, run on the
//! fastest backend as the reductions are.

use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::Compare;
use crate::math::{Element, Float};
use crate::reduce::{Kernel, LaneOp, MaxLanes, MinLanes, Reduce};
use crate::simd::SimdVector;

/// An element-wise operation on `N` slices and `K` scalars.
pub(crate) trait MapOp<const N: usize, const K: usize> {
    /// Applies the operation lane-wise; each `s` has the same value in every
    /// lane.
    fn apply<V: Float>(v: [V; N], s: [V; K]) -> V;
}

macro_rules! map_ops {
    ($($(#[$doc:meta])* $name:ident<$N:literal, $K:literal>: |$v:pat_param, $s:pat_param| $body:expr;)*) => {
        $(
            $(#[$doc])*
            pub(crate) struct $name;

            impl MapOp<$N, $K> for $name {
                #[inline(always)]
                fn apply<V: Float>($v: [V; $N], $s: [V; $K]) -> V {
                    $body
                }
            }
        )*
    };
}

map_ops! {
    /// `y + a·x`.
    AxpyOp<2, 1>: |[y, x], [a]| a.mul_add(x, y);
    /// `a·x + b·y`.
    AxpbyOp<2, 2>: |[y, x], [a, b]| a.mul_add(x, b * y);
    /// `x·b + c`.
    MulAddOp<3, 0>: |[x, b, c], []| x.mul_add(b, c);
    /// `a·x + b`.
    MulAddScalarOp<1, 2>: |[x], [a, b]| a.mul_add(x, b);
    /// The smaller of `x` and `y`: NaNs ignored, `-0 < +0`.
    MinOp<2, 0>: |[x, y], []| MinLanes::apply(x, y);
    /// The larger of `x` and `y`: NaNs ignored, `-0 < +0`.
    MaxOp<2, 0>: |[x, y], []| MaxLanes::apply(x, y);
    /// `x`, or `lo` if it is less, then `hi` if that is greater. Comparisons
    /// with NaN are false, so a NaN `x` stays and a NaN bound does nothing.
    ClampBoundsOp<3, 0>: |[x, lo, hi], []| hi.lesser(lo.greater(x));
    /// `a·x`, a row of an outer product.
    ScaleOp<1, 1>: |[x], [a]| a * x;
}

/// `dst[i] = Op([src[0][i], ..], s)`. Built by [`in_place`](Self::in_place) or
/// [`uninit`](Self::uninit), which make the pointers valid for `len` elements.
pub(super) struct Map<'a, T, Op, const N: usize, const K: usize> {
    len: usize,
    src: [*const T; N],
    s: [T; K],
    dst: *mut T,
    borrows: PhantomData<(&'a mut [T], Op)>,
}

impl<'a, T, Op: MapOp<N, K>, const N: usize, const K: usize> Map<'a, T, Op, N, K> {
    /// `x[i] = Op([x[i], rest[0][i], ..], s)`, with `N = M + 1`.
    ///
    /// # Panics
    ///
    /// If the slices have different lengths.
    #[inline(always)]
    pub(super) fn in_place<const M: usize>(x: &'a mut [T], rest: [&'a [T]; M], s: [T; K]) -> Self {
        const { assert!(M + 1 == N, "N must be M + 1") };
        let (len, dst) = (x.len(), x.as_mut_ptr());
        let mut src = [dst.cast_const(); N];
        for (p, r) in src[1..].iter_mut().zip(rest) {
            assert_eq!(len, r.len(), "length mismatch");
            *p = r.as_ptr();
        }
        Self {
            len,
            src,
            s,
            dst,
            borrows: PhantomData,
        }
    }

    /// `out[i] = Op([src[0][i], ..], s)`; running it initialises all of `out`.
    ///
    /// # Panics
    ///
    /// If the slices have different lengths.
    #[inline(always)]
    pub(super) fn uninit(src: [&'a [T]; N], s: [T; K], out: &'a mut [MaybeUninit<T>]) -> Self {
        for x in src {
            assert_eq!(out.len(), x.len(), "length mismatch");
        }
        Self {
            len: out.len(),
            src: src.map(<[_]>::as_ptr),
            s,
            dst: out.as_mut_ptr().cast(),
            borrows: PhantomData,
        }
    }
}

impl<T, Op: MapOp<N, K>, const N: usize, const K: usize> Kernel<T> for Map<'_, T, Op, N, K> {
    type Output = ();

    #[inline(always)]
    unsafe fn run<V, const R: usize>(self)
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
    {
        let Self {
            len, src, s, dst, ..
        } = self;
        // SAFETY: the caller guarantees the ISA.
        let s = s.map(|s| unsafe { V::splat(s) });
        let full = len - len % V::LANES;
        let mut i = 0;

        // As in the slice drivers: four registers per iteration where
        // `V::UNROLL` asks for it.
        let step = 4 * V::LANES;
        while V::UNROLL && i + step <= full {
            // SAFETY: the caller guarantees the ISA, and `i + 4 · LANES <= len`.
            // All is read before anything is written: `dst` may be `src[0]`.
            unsafe {
                let r0 = Op::apply(load(src, i), s);
                let r1 = Op::apply(load(src, i + V::LANES), s);
                let r2 = Op::apply(load(src, i + 2 * V::LANES), s);
                let r3 = Op::apply(load(src, i + 3 * V::LANES), s);
                r0.store(dst.add(i));
                r1.store(dst.add(i + V::LANES));
                r2.store(dst.add(i + 2 * V::LANES));
                r3.store(dst.add(i + 3 * V::LANES));
            }
            i += step;
        }
        while i < full {
            // SAFETY: the caller guarantees the ISA, and `i + LANES <= len`.
            unsafe { Op::apply(load::<V, N>(src, i), s).store(dst.add(i)) };
            i += V::LANES;
        }
        let tail = len - full;
        if tail > 0 {
            // SAFETY: the caller guarantees the ISA; `tail < LANES` elements
            // remain from `full`.
            unsafe {
                let v = src.map(|x| V::load_partial(x.add(full), tail));
                Op::apply(v, s).store_partial(dst.add(full), tail);
            }
        }
    }
}

/// One register from each slice, at `i`.
///
/// # Safety
///
/// The CPU must support `V`'s ISA, and each pointer must be valid for
/// `i + LANES` reads.
#[inline(always)]
unsafe fn load<V: SimdVector, const N: usize>(src: [*const V::Scalar; N], i: usize) -> [V; N] {
    // SAFETY: guaranteed by the caller.
    src.map(|x| unsafe { V::load(x.add(i)) })
}

/// `x[i] = if mask[i] { other[i] } else { x[i] }`.
pub(super) struct Select<'a, T> {
    x: &'a mut [T],
    mask: &'a [bool],
    other: &'a [T],
}

impl<'a, T> Select<'a, T> {
    /// # Panics
    ///
    /// If the slices have different lengths.
    #[inline(always)]
    pub(super) fn new(x: &'a mut [T], mask: &'a [bool], other: &'a [T]) -> Self {
        assert_eq!(x.len(), mask.len(), "length mismatch");
        assert_eq!(x.len(), other.len(), "length mismatch");
        Self { x, mask, other }
    }
}

/// The most lanes a register has.
const MAX_LANES: usize = 16;

impl<T> Kernel<T> for Select<'_, T> {
    type Output = ();

    #[inline(always)]
    unsafe fn run<V, const R: usize>(self)
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
    {
        const { assert!(V::LANES <= MAX_LANES) };
        let len = self.x.len();
        let (x, mask, other) = (self.x.as_mut_ptr(), self.mask.as_ptr(), self.other.as_ptr());
        let full = len - len % V::LANES;
        let mut i = 0;
        while i < full {
            // SAFETY: the caller guarantees the ISA; the slices hold `len`
            // elements, and `i + LANES <= len`.
            unsafe {
                let m = <V as Compare>::load_mask(mask.add(i));
                V::select(m, V::load(other.add(i)), V::load(x.add(i))).store(x.add(i));
            }
            i += V::LANES;
        }
        let tail = len - full;
        if tail > 0 {
            let mut last = [false; MAX_LANES];
            last[..tail].copy_from_slice(&self.mask[full..]);
            // SAFETY: the caller guarantees the ISA; `last` holds at least
            // `LANES` elements, and `tail < LANES` remain in the slices from
            // `full`.
            unsafe {
                let m = <V as Compare>::load_mask(last.as_ptr());
                V::select(
                    m,
                    V::load_partial(other.add(full), tail),
                    V::load_partial(x.add(full), tail),
                )
                .store_partial(x.add(full), tail);
            }
        }
    }
}

/// The elements from `start` on of the row-major outer product of `x` and `y`,
/// `x[i] * y[j]` at `i * y.len() + j`, into `out`; running it initialises all
/// of `out`. Any `start` gives the same elements, so a product can be cut
/// anywhere, rows included.
pub(super) struct Outer<'a, T> {
    x: &'a [T],
    y: &'a [T],
    start: usize,
    out: &'a mut [MaybeUninit<T>],
}

impl<'a, T> Outer<'a, T> {
    /// `start + out.len()` must be at most `x.len() * y.len()`; otherwise
    /// running it panics.
    #[inline(always)]
    pub(super) fn new(x: &'a [T], y: &'a [T], start: usize, out: &'a mut [MaybeUninit<T>]) -> Self {
        Self { x, y, start, out }
    }
}

impl<T> Kernel<T> for Outer<'_, T> {
    type Output = ();

    #[inline(always)]
    unsafe fn run<V, const R: usize>(self)
    where
        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
    {
        let Self { x, y, start, out } = self;
        if out.is_empty() {
            return;
        }
        let n = y.len();
        assert!(
            start + out.len() <= x.len() * n,
            "output longer than the outer product"
        );
        // Part of a row, then whole rows, then what is left.
        let (mut row, column) = (start / n, start % n);
        let head = if column == 0 {
            0
        } else {
            (n - column).min(out.len())
        };
        let (first, mut rest) = out.split_at_mut(head);
        if head > 0 {
            let map = Map::<_, ScaleOp, 1, 1>::uninit([&y[column..][..head]], [x[row]], first);
            // SAFETY: guaranteed by the caller.
            unsafe { map.run::<V, R>() };
            row += 1;
        }

        // A row's tail is stored as a whole register: the excess is in the next
        // rows, which are written later. The last rows, with no room for it,
        // are left out. Short rows are then much faster than with partial
        // stores.
        let full = n - n % V::LANES;
        let tail = n - full;
        let width = n.next_multiple_of(V::LANES);
        let rows = if rest.len() < width {
            0
        } else {
            (rest.len() - width) / n + 1
        };
        // SAFETY: the caller guarantees the ISA; `tail < LANES` elements of `y`
        // remain from `full`.
        let last = unsafe { V::load_partial(y.as_ptr().add(full), tail) };
        for (i, &a) in x[row..][..rows].iter().enumerate() {
            // SAFETY: the caller guarantees the ISA. `y` holds `full` elements,
            // and `rest` holds `width` from `i · n` on, as `i < rows`.
            unsafe {
                let out = rest.as_mut_ptr().add(i * n).cast::<T>();
                let a = V::splat(a);
                let mut j = 0;
                while j < full {
                    ScaleOp::apply([V::load(y.as_ptr().add(j))], [a]).store(out.add(j));
                    j += V::LANES;
                }
                if tail > 0 {
                    ScaleOp::apply([last], [a]).store(out.add(full));
                }
            }
        }

        rest = &mut rest[rows * n..];
        for (out, &a) in rest.chunks_mut(n).zip(&x[row + rows..]) {
            let map = Map::<_, ScaleOp, 1, 1>::uninit([&y[..out.len()]], [a], out);
            // SAFETY: guaranteed by the caller.
            unsafe { map.run::<V, R>() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::ReduceElement;
    use crate::testing::dd::{dd_add, dd_mul};
    use crate::testing::{TestFloat, assert_same};
    use std::vec::Vec;

    /// Elements past the end of each output, which must not change.
    const GUARD: usize = 17;

    /// `Map::in_place` on a copy of `x`, followed by [`GUARD`] elements.
    struct OnCopy<'a, T, Op, const M: usize, const K: usize> {
        x: &'a [T],
        rest: [&'a [T]; M],
        s: [T; K],
        op: PhantomData<Op>,
    }

    macro_rules! on_copy {
        ($($M:literal => $N:literal),*) => {
            $(
                impl<T: TestFloat, Op: MapOp<$N, K>, const K: usize> Kernel<T>
                    for OnCopy<'_, T, Op, $M, K>
                {
                    type Output = Vec<T>;

                    #[inline(always)]
                    unsafe fn run<V, const R: usize>(self) -> Vec<T>
                    where
                        V: SimdVector<Scalar = T> + Reduce<Elem = T>,
                        T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
                    {
                        guarded(self.x, |x| {
                            let map = Map::<_, Op, $N, K>::in_place(x, self.rest, self.s);
                            // SAFETY: guaranteed by the caller.
                            unsafe { map.run::<V, R>() }
                        })
                    }
                }
            )*
        };
    }

    on_copy!(0 => 1, 1 => 2, 2 => 3);

    /// `Select` on a copy of `x`, followed by [`GUARD`] elements.
    struct SelectOnCopy<'a, T>(&'a [T], &'a [bool], &'a [T]);

    impl<T: TestFloat> Kernel<T> for SelectOnCopy<'_, T> {
        type Output = Vec<T>;

        #[inline(always)]
        unsafe fn run<V, const R: usize>(self) -> Vec<T>
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
        {
            guarded(self.0, |x| {
                // SAFETY: guaranteed by the caller.
                unsafe { Select::new(x, self.1, self.2).run::<V, R>() }
            })
        }
    }

    /// `len` elements of `Outer` from `start` on, followed by [`GUARD`]
    /// elements.
    struct OuterToVec<'a, T> {
        x: &'a [T],
        y: &'a [T],
        start: usize,
        len: usize,
    }

    impl<T: TestFloat> Kernel<T> for OuterToVec<'_, T> {
        type Output = Vec<T>;

        #[inline(always)]
        unsafe fn run<V, const R: usize>(self) -> Vec<T>
        where
            V: SimdVector<Scalar = T> + Reduce<Elem = T>,
            T: Element + SimdVector<Scalar = T> + Float<Elem = T>,
        {
            let before = std::vec![T::from_f64(-7.25); self.len];
            guarded(&before, |out| {
                let out = crate::ops::as_uninit(out);
                // SAFETY: guaranteed by the caller.
                unsafe { Outer::new(self.x, self.y, self.start, out).run::<V, R>() }
            })
        }
    }

    fn guarded<T: TestFloat>(x: &[T], f: impl FnOnce(&mut [T])) -> Vec<T> {
        let guard = T::from_f64(42.5);
        let mut buf = x.to_vec();
        buf.resize(x.len() + GUARD, guard);
        f(&mut buf[..x.len()]);
        assert!(
            buf[x.len()..].iter().all(|x| *x == guard),
            "wrote past the end"
        );
        buf.truncate(x.len());
        buf
    }

    trait Real: ReduceElement + TestFloat {}
    impl<T: ReduceElement + TestFloat> Real for T {}

    /// Checks `Op` on every backend: `check(backend, index, result)`.
    fn on_every_backend<T, Op, const M: usize, const K: usize>(
        x: &[T],
        rest: [&[T]; M],
        s: [T; K],
        mut check: impl FnMut(&str, usize, T),
    ) where
        T: Real,
        for<'a> OnCopy<'a, T, Op, M, K>: Kernel<T, Output = Vec<T>>,
    {
        let results = T::run_every_backend(|| OnCopy::<T, Op, M, K> {
            x,
            rest,
            s,
            op: PhantomData,
        });
        for (backend, got) in results {
            assert_eq!(got.len(), x.len());
            for (i, got) in got.into_iter().enumerate() {
                check(backend, i, got);
            }
        }
    }

    /// Lengths around every register width and the unrolled step.
    fn lengths() -> impl Iterator<Item = usize> {
        (0..=70).chain([127, 128, 129])
    }

    /// Finite values of both signs within `2^±e`.
    fn random<T: TestFloat>(n: usize, e: i32, seed: u64) -> Vec<T> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let m = (state >> 12) as f64 / (1_u64 << 52) as f64 + 1.0;
                let e = (state % (2 * e as u64 + 1)) as i32 - e;
                let sign = if state & 0x800 == 0 { 1.0 } else { -1.0 };
                T::from_f64(sign * m * 2f64.powi(e))
            })
            .collect()
    }

    /// All pairs of special values, a signaling NaN among them, and enough of
    /// them for every lane.
    fn special_pairs<T: TestFloat>() -> (Vec<T>, Vec<T>) {
        let signaling = T::from_bits64(T::SPECIAL[2].bits() | 1);
        let values = T::SPECIAL
            .into_iter()
            .chain([signaling, T::from_f64(-2.5), T::from_f64(3.0)]);
        let values: Vec<T> = values.collect();
        let n = values.len();
        // 121 pairs, odd: three rounds put each pair in several lanes.
        (0..3 * n * n)
            .map(|i| (values[i % n], values[i / n % n]))
            .unzip()
    }

    /// `|got − (p·q + r·t)| ≤ ε·(|p·q| + |r·t|)`, to first order in ε.
    fn assert_near<T: TestFloat>(got: T, [p, q, r, t]: [T; 4], epsilon: f64, what: &str) {
        let [p, q, r, t] = [p, q, r, t].map(|x| (x.to_f64(), 0.0));
        let (pq, rt) = (dd_mul(p, q), dd_mul(r, t));
        let want = dd_add(pq, rt);
        let error = ((got.to_f64() - want.0) - want.1).abs();
        let bound = epsilon * (1.0 + epsilon) * (pq.0.abs() + rt.0.abs());
        assert!(
            error <= bound,
            "{what}: got {got:?}, error {error:e} > {bound:e}"
        );
    }

    fn check_fused<T: Real>(epsilon: f64) {
        let one = T::from_f64(1.0);
        for n in lengths() {
            let x = random::<T>(n, 12, n as u64 + 1);
            let b = random::<T>(n, 12, n as u64 + 2);
            let s = random::<T>(2, 3, n as u64 + 3);
            let [p, q] = [s[0], s[1]];
            // Random terms, then terms that cancel to the last bits.
            for cancel in [false, true] {
                let what = |op: &str, backend: &str, i: usize| {
                    std::format!("{op} {} {backend} n={n} i={i} cancel={cancel}", T::NAME)
                };
                let opposite = |f: &dyn Fn(usize) -> f64, seed| {
                    if cancel {
                        (0..n).map(|i| T::from_f64(-f(i))).collect()
                    } else {
                        random::<T>(n, 12, seed)
                    }
                };
                let f = |x: T| x.to_f64();

                let y: Vec<T> = opposite(&|i| f(p) * f(x[i]), 5);
                on_every_backend::<T, AxpyOp, 1, 1>(&y, [&x], [p], |backend, i, got| {
                    assert_near(
                        got,
                        [p, x[i], one, y[i]],
                        epsilon,
                        &what("axpy", backend, i),
                    );
                });
                let y: Vec<T> = opposite(&|i| f(p) * f(x[i]) / f(q), 6);
                on_every_backend::<T, AxpbyOp, 1, 2>(&y, [&x], [p, q], |backend, i, got| {
                    assert_near(got, [p, x[i], q, y[i]], epsilon, &what("axpby", backend, i));
                });
                let c: Vec<T> = opposite(&|i| f(x[i]) * f(b[i]), 7);
                on_every_backend::<T, MulAddOp, 2, 0>(&x, [&b, &c], [], |backend, i, got| {
                    let terms = [x[i], b[i], one, c[i]];
                    assert_near(got, terms, epsilon, &what("mul_add", backend, i));
                });
            }
            on_every_backend::<T, MulAddScalarOp, 0, 2>(&x, [], [p, q], |backend, i, got| {
                let what = std::format!("mul_add_scalar {} {backend} n={n} i={i}", T::NAME);
                assert_near(got, [p, x[i], one, q], epsilon, &what);
            });
        }
    }

    #[test]
    fn fused_operations_are_within_the_documented_bound() {
        check_fused::<f32>(f32::EPSILON.into());
        check_fused::<f64>(f64::EPSILON);
    }

    /// The exact operations against scalar models.
    fn check_exact<T: Real>(x: &[T], y: &[T], hi: &[T]) {
        let n = x.len();
        let same = |got: T, want: T, op: &str, backend: &str, i: usize| {
            let (x, y, hi) = (x[i], y[i], hi[i]);
            let what = std::format!("{op} {} {backend} n={n} i={i}: {x:?} {y:?} {hi:?}", T::NAME);
            assert_same(&[got], &[want], &what);
        };
        let nan = |x: T| TestFloat::is_nan(x);
        // `-0` before `+0`.
        let less = |x: T, y: T| {
            let (a, b) = (x.to_f64(), y.to_f64());
            a < b || (a == b && a.is_sign_negative() && !b.is_sign_negative())
        };
        on_every_backend::<T, MinOp, 1, 0>(x, [y], [], |backend, i, got| {
            let first = nan(y[i]) || less(x[i], y[i]);
            same(got, if first { x[i] } else { y[i] }, "min", backend, i);
        });
        on_every_backend::<T, MaxOp, 1, 0>(x, [y], [], |backend, i, got| {
            let first = nan(y[i]) || less(y[i], x[i]);
            same(got, if first { x[i] } else { y[i] }, "max", backend, i);
        });
        on_every_backend::<T, ClampBoundsOp, 2, 0>(x, [y, hi], [], |backend, i, got| {
            let f = |x: T| x.to_f64();
            let low = if f(x[i]) < f(y[i]) { y[i] } else { x[i] };
            let want = if f(low) > f(hi[i]) { hi[i] } else { low };
            same(got, want, "clamp_bounds", backend, i);
        });
        for period in [1, 2, 3, 7] {
            let mask: Vec<bool> = (0..n).map(|i| i % period == 0).collect();
            for mask in [&mask, &mask.iter().map(|m| !m).collect()] {
                let want: Vec<T> = (0..n).map(|i| if mask[i] { y[i] } else { x[i] }).collect();
                for (backend, got) in T::run_every_backend(|| SelectOnCopy(x, mask, y)) {
                    // Bits, NaNs' included: `select` moves values.
                    let bits = |x: &[T]| x.iter().map(|x| x.bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "select {} {backend} n={n}",
                        T::NAME
                    );
                }
            }
        }
    }

    fn check_exact_everywhere<T: Real>() {
        for n in lengths() {
            let [x, y, hi] = [1, 2, 3].map(|seed| random::<T>(n, 2, n as u64 * 3 + seed));
            check_exact(&x, &y, &hi);
        }
        let (x, y) = special_pairs::<T>();
        for hi in T::SPECIAL {
            check_exact(&x, &y, &std::vec![hi; x.len()]);
        }
        // The same pairs in tails.
        for n in 1..=16 {
            for (x, y) in x.chunks_exact(n).zip(y.chunks_exact(n)) {
                check_exact(x, y, &std::vec![T::from_f64(1.0); n]);
            }
        }
    }

    #[test]
    fn exact_operations_match_scalar_models_f32() {
        check_exact_everywhere::<f32>();
    }

    #[test]
    fn exact_operations_match_scalar_models_f64() {
        check_exact_everywhere::<f64>();
    }

    /// Every element of the outer product is the rounded product, on every
    /// backend, wherever the output starts and ends.
    fn check_outer<T: Real>(x: &[T], y: &[T]) {
        let want: Vec<T> = x
            .iter()
            .flat_map(|&x| y.iter().map(move |&y| x * y))
            .collect();
        let total = want.len();
        for (start, end) in [
            (0, total),
            (total / 3, total),
            (0, total - total / 5),
            (total / 2, total / 2 + total / 7),
            (total, total),
        ] {
            let kernel = || OuterToVec {
                x,
                y,
                start,
                len: end - start,
            };
            for (backend, got) in T::run_every_backend(kernel) {
                let (m, n) = (x.len(), y.len());
                let what = std::format!("outer {} {backend} {m}×{n} {start}..{end}", T::NAME);
                assert_same(&got, &want[start..end], &what);
            }
        }
    }

    fn check_outer_everywhere<T: Real>() {
        for n in lengths() {
            for m in [0, 1, 2, 5] {
                let (x, y) = (random::<T>(m, 12, 1 + n as u64), random::<T>(n, 12, 99));
                check_outer(&x, &y);
                check_outer(&y, &x);
            }
        }
        // Products of special values, `-0` among the results.
        let (x, y) = special_pairs::<T>();
        check_outer(&x[..15], &y);
    }

    #[test]
    fn outer_matches_the_plain_loop_f32() {
        check_outer_everywhere::<f32>();
    }

    #[test]
    fn outer_matches_the_plain_loop_f64() {
        check_outer_everywhere::<f64>();
    }
}
