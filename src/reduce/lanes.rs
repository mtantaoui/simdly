//! Lane-level reductions: the lanes of one register combined into a scalar.
//!
//! [`Reduce::reduce`] always combines in the same fixed tree: lane `i` with
//! lane `i + LANES / 2`, then the same on the half-width result, down to one
//! value. For four lanes, `(x0 + x2) + (x1 + x3)`. Applying the rule across
//! registers first and within the last one after gives one tree whatever the
//! register width, so a sum over a fixed number of lanes has the same bits on
//! every backend.
//!
//! The operations are types, not closures: see the slice drivers.

#![allow(
    dead_code,
    reason = "`MinLanes` and `MaxLanes` are for the element-wise `min_assign` and `max_assign`"
)]

use crate::math::Float;

/// A lane-wise operation that combines two partial results.
pub(crate) trait LaneOp {
    /// Applies the operation lane-wise.
    fn apply<V: Float>(a: V, b: V) -> V;
}

/// `a + b`.
pub(crate) struct AddLanes;

impl LaneOp for AddLanes {
    #[inline(always)]
    fn apply<V: Float>(a: V, b: V) -> V {
        a + b
    }
}

/// The smaller of `a` and `b`. A NaN is ignored unless both are NaN, and
/// `-0.0` is smaller than `+0.0`, so the order of the operands never shows
/// in the result (except in the payload of a NaN).
pub(crate) struct MinLanes;

impl LaneOp for MinLanes {
    #[inline(always)]
    fn apply<V: Float>(a: V, b: V) -> V {
        // Equal values only differ if they are zeros of opposite signs.
        let equal = V::select(a.is_sign_negative(), a, b);
        let unordered = V::select(b.ne(b), a, b);
        let not_less = V::select(a.eq(b), equal, unordered);
        V::select(a.lt(b), a, not_less)
    }
}

/// The larger of `a` and `b`, with the rules of [`MinLanes`].
pub(crate) struct MaxLanes;

impl LaneOp for MaxLanes {
    #[inline(always)]
    fn apply<V: Float>(a: V, b: V) -> V {
        let equal = V::select(a.is_sign_negative(), b, a);
        let unordered = V::select(b.ne(b), a, b);
        let not_greater = V::select(a.eq(b), equal, unordered);
        V::select(a.gt(b), a, not_greater)
    }
}

/// The smaller of `a` and `b`, or `b` if either is NaN; either zero if they are
/// zeros of opposite signs. Much cheaper than [`MinLanes`] on x86 and wasm.
pub(crate) struct LesserLanes;

impl LaneOp for LesserLanes {
    #[inline(always)]
    fn apply<V: Float>(a: V, b: V) -> V {
        a.lesser(b)
    }
}

/// The larger of `a` and `b`, with the rules of [`LesserLanes`].
pub(crate) struct GreaterLanes;

impl LaneOp for GreaterLanes {
    #[inline(always)]
    fn apply<V: Float>(a: V, b: V) -> V {
        a.greater(b)
    }
}

/// The larger of `a` and `b`, or NaN if either is NaN; either zero if they are
/// zeros of opposite signs.
pub(crate) struct GreaterOrNanLanes;

impl LaneOp for GreaterOrNanLanes {
    #[inline(always)]
    fn apply<V: Float>(a: V, b: V) -> V {
        // `greater` keeps `b` if it is NaN.
        V::select(a.ne(a), a, a.greater(b))
    }
}

/// A lane type whose lanes can be combined into one value.
pub(crate) trait Reduce: Float {
    /// All lanes combined with `Op`, in the tree of the module docs.
    fn reduce<Op: LaneOp>(self) -> Self::Elem;
}

macro_rules! reduce_scalar {
    ($($T:ty),*) => {
        $(
            impl Reduce for $T {
                #[inline(always)]
                fn reduce<Op: LaneOp>(self) -> $T {
                    self
                }
            }
        )*
    };
}

reduce_scalar!(f32, f64);

cfg_x86! {
    mod x86 {
        use core::arch::x86_64::{
            _mm_cvtsd_f64, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm_unpackhi_pd,
            _mm256_castpd_ps, _mm256_castpd256_pd128, _mm256_castps256_ps128,
            _mm256_extractf128_pd, _mm256_extractf128_ps, _mm512_castpd512_pd256,
            _mm512_castps_pd, _mm512_castps512_ps256, _mm512_extractf64x4_pd,
        };

        use super::{LaneOp, Reduce};
        use crate::simd::avx2::{f32x8::F32x8, f64x4::F64x4};
        use crate::simd::avx512::{f32x16::F32x16, f64x8::F64x8};
        use crate::simd::sse::{f32x4::F32x4, f64x2::F64x2};

        impl Reduce for F32x4 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f32 {
                let v = self.raw();
                // SAFETY: an F32x4 exists, so SSE4.1 is available.
                let pair = Op::apply(self, unsafe { F32x4::from_raw(_mm_movehl_ps(v, v)) });
                let v = pair.raw();
                // SAFETY: as above. Only lane 0 of the result is used.
                let one = Op::apply(pair, unsafe { F32x4::from_raw(_mm_shuffle_ps::<1>(v, v)) });
                // SAFETY: as above.
                unsafe { _mm_cvtss_f32(one.raw()) }
            }
        }

        impl Reduce for F64x2 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f64 {
                let v = self.raw();
                // SAFETY: an F64x2 exists, so SSE4.1 is available. Only lane 0
                // of the result is used.
                let one = Op::apply(self, unsafe { F64x2::from_raw(_mm_unpackhi_pd(v, v)) });
                // SAFETY: as above.
                unsafe { _mm_cvtsd_f64(one.raw()) }
            }
        }

        impl Reduce for F32x8 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f32 {
                let v = self.raw();
                // SAFETY: an F32x8 exists, so AVX2 is available, which implies
                // SSE4.1: the F32x4 halves may exist too.
                let (lo, hi) = unsafe {
                    (
                        F32x4::from_raw(_mm256_castps256_ps128(v)),
                        F32x4::from_raw(_mm256_extractf128_ps::<1>(v)),
                    )
                };
                Op::apply(lo, hi).reduce::<Op>()
            }
        }

        impl Reduce for F64x4 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f64 {
                let v = self.raw();
                // SAFETY: an F64x4 exists, so AVX2 is available, which implies
                // SSE4.1: the F64x2 halves may exist too.
                let (lo, hi) = unsafe {
                    (
                        F64x2::from_raw(_mm256_castpd256_pd128(v)),
                        F64x2::from_raw(_mm256_extractf128_pd::<1>(v)),
                    )
                };
                Op::apply(lo, hi).reduce::<Op>()
            }
        }

        impl Reduce for F32x16 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f32 {
                let v = self.raw();
                // SAFETY: an F32x16 exists, so AVX-512F is available, which
                // implies AVX2 and FMA: the F32x8 halves may exist too.
                let (lo, hi) = unsafe {
                    let hi = _mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v));
                    (
                        F32x8::from_raw(_mm512_castps512_ps256(v)),
                        F32x8::from_raw(_mm256_castpd_ps(hi)),
                    )
                };
                Op::apply(lo, hi).reduce::<Op>()
            }
        }

        impl Reduce for F64x8 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f64 {
                let v = self.raw();
                // SAFETY: an F64x8 exists, so AVX-512F is available, which
                // implies AVX2 and FMA: the F64x4 halves may exist too.
                let (lo, hi) = unsafe {
                    (
                        F64x4::from_raw(_mm512_castpd512_pd256(v)),
                        F64x4::from_raw(_mm512_extractf64x4_pd::<1>(v)),
                    )
                };
                Op::apply(lo, hi).reduce::<Op>()
            }
        }
    }
}

cfg_neon! {
    mod neon {
        use core::arch::aarch64::{vextq_f32, vextq_f64, vgetq_lane_f32, vgetq_lane_f64};

        use super::{LaneOp, Reduce};
        use crate::simd::neon::{f32x4::F32x4, f64x2::F64x2};

        impl Reduce for F32x4 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f32 {
                let v = self.raw();
                // SAFETY: NEON is enabled at compile time.
                let pair = Op::apply(self, unsafe { F32x4::from_raw(vextq_f32::<2>(v, v)) });
                let v = pair.raw();
                // SAFETY: as above. Only lane 0 of the result is used.
                let one = Op::apply(pair, unsafe { F32x4::from_raw(vextq_f32::<1>(v, v)) });
                // SAFETY: as above.
                unsafe { vgetq_lane_f32::<0>(one.raw()) }
            }
        }

        impl Reduce for F64x2 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f64 {
                let v = self.raw();
                // SAFETY: NEON is enabled at compile time. Only lane 0 of the
                // result is used.
                let one = Op::apply(self, unsafe { F64x2::from_raw(vextq_f64::<1>(v, v)) });
                // SAFETY: as above.
                unsafe { vgetq_lane_f64::<0>(one.raw()) }
            }
        }
    }
}

cfg_wasm! {
    mod wasm {
        use core::arch::wasm32::{
            f32x4_extract_lane, f64x2_extract_lane, i32x4_shuffle, i64x2_shuffle,
        };

        use super::{LaneOp, Reduce};
        use crate::simd::wasm::{f32x4::F32x4, f64x2::F64x2};

        impl Reduce for F32x4 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f32 {
                let v = self.raw();
                let high = i32x4_shuffle::<2, 3, 2, 3>(v, v);
                // SAFETY: `simd128` is enabled at compile time.
                let pair = Op::apply(self, unsafe { F32x4::from_raw(high) });
                let v = pair.raw();
                let high = i32x4_shuffle::<1, 1, 1, 1>(v, v);
                // SAFETY: as above. Only lane 0 of the result is used.
                let one = Op::apply(pair, unsafe { F32x4::from_raw(high) });
                f32x4_extract_lane::<0>(one.raw())
            }
        }

        impl Reduce for F64x2 {
            #[inline(always)]
            fn reduce<Op: LaneOp>(self) -> f64 {
                let v = self.raw();
                let high = i64x2_shuffle::<1, 1>(v, v);
                // SAFETY: `simd128` is enabled at compile time. Only lane 0
                // of the result is used.
                let one = Op::apply(self, unsafe { F64x2::from_raw(high) });
                f64x2_extract_lane::<0>(one.raw())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;
    use std::format;
    use std::vec::Vec;

    use super::*;
    use crate::simd::SimdVector;
    use crate::testing::{TestFloat, assert_same};

    /// Special values, and ordinary ones of both signs and many magnitudes.
    fn values<T: TestFloat>() -> Vec<T> {
        let ordinary = [-1.0, 0.1, -0.3, 1e-30, 3e7, -2.5e7, 1e30, -7.0, 2.0];
        T::SPECIAL
            .into_iter()
            .chain(ordinary.map(T::from_f64))
            .collect()
    }

    /// `-0.0 < +0.0`; any other equal values are the same float.
    fn order<T: TestFloat>(a: T, b: T) -> Ordering {
        let negative = |x: T| x.bits() & T::SIGN != 0;
        a.to_f64()
            .partial_cmp(&b.to_f64())
            .unwrap()
            .then(negative(b).cmp(&negative(a)))
    }

    /// The smallest or largest of `x` that is not NaN; NaN if there is none.
    fn extreme<T: TestFloat>(x: &[T], keep: Ordering) -> T {
        x.iter()
            .copied()
            .filter(|v| !v.is_nan())
            .reduce(|a, b| if order(b, a) == keep { b } else { a })
            .unwrap_or(T::from_f64(f64::NAN))
    }

    /// The documented tree, on a slice.
    fn tree_sum<T: TestFloat + core::ops::Add<Output = T>>(x: &[T]) -> T {
        if let [one] = x {
            return *one;
        }
        let (lo, hi) = x.split_at(x.len() / 2);
        let half: Vec<T> = lo.iter().zip(hi).map(|(&a, &b)| a + b).collect();
        tree_sum(&half)
    }

    /// Every check on the register type `V`, whose ISA must be available.
    fn check<V>(isa: &str)
    where
        V: Reduce + SimdVector<Scalar = <V as Float>::Elem>,
        V::Scalar: TestFloat + core::ops::Add<Output = V::Scalar>,
    {
        let name = format!("{} {isa}", <V::Scalar as TestFloat>::NAME);
        let load = |x: &[V::Scalar]| {
            assert_eq!(x.len(), V::LANES);
            // SAFETY: the caller checked the ISA; `x` holds `LANES` elements.
            unsafe { V::load(x.as_ptr()) }
        };
        let lanes = |v: V| {
            let mut out = std::vec![<V::Scalar as TestFloat>::from_f64(0.0); V::LANES];
            // SAFETY: `out` holds `LANES` elements.
            unsafe { v.store(out.as_mut_ptr()) };
            out
        };
        let check_reductions = |x: &[V::Scalar]| {
            let v = load(x);
            let what = |op| format!("{op} {name} {x:?}");
            assert_same(&[v.reduce::<AddLanes>()], &[tree_sum(x)], &what("add"));
            let min = extreme(x, Ordering::Less);
            assert_same(&[v.reduce::<MinLanes>()], &[min], &what("min"));
            let max = extreme(x, Ordering::Greater);
            assert_same(&[v.reduce::<MaxLanes>()], &[max], &what("max"));
        };

        // Every pair of values, in every lane.
        let values = values::<V::Scalar>();
        let n = values.len();
        for shift in 0..n {
            for start in 0..n {
                let a: Vec<_> = (0..V::LANES).map(|i| values[(start + i) % n]).collect();
                let b: Vec<_> = (0..V::LANES)
                    .map(|i| values[(start + i + shift) % n])
                    .collect();
                let want = |keep| -> Vec<_> {
                    a.iter()
                        .zip(&b)
                        .map(|(&a, &b)| extreme(&[a, b], keep))
                        .collect()
                };
                let (va, vb) = (load(&a), load(&b));
                let got = lanes(MinLanes::apply(va, vb));
                assert_same(&got, &want(Ordering::Less), &format!("min lanes {name}"));
                let got = lanes(MaxLanes::apply(va, vb));
                assert_same(&got, &want(Ordering::Greater), &format!("max lanes {name}"));
            }
        }

        // One value among copies of another, in every lane: each lane counts,
        // and NaNs and signed zeros are handled wherever they are.
        for &fill in &values {
            for &other in &values {
                for lane in 0..V::LANES {
                    let mut x = std::vec![fill; V::LANES];
                    x[lane] = other;
                    check_reductions(&x);
                }
            }
        }

        // Pseudo-random finite values, whose sum depends on the tree.
        let mut state = 1_u64;
        for _ in 0..1000 {
            let x: Vec<_> = (0..V::LANES)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let r = (state >> 40) as f64 / 2f64.powi(24) - 0.5;
                    TestFloat::from_f64(r * 2f64.powi((state >> 33) as i32 % 8))
                })
                .collect();
            check_reductions(&x);
        }
    }

    #[test]
    fn scalar_lanes() {
        check::<f32>("scalar");
        check::<f64>("scalar");
    }

    cfg_x86! {
        #[test]
        fn sse41_lanes() {
            use crate::simd::sse::{f32x4::F32x4, f64x2::F64x2};
            if crate::detect::has_sse41() {
                check::<F32x4>("sse41");
                check::<F64x2>("sse41");
            }
        }

        #[test]
        fn avx2_lanes() {
            use crate::simd::avx2::{f32x8::F32x8, f64x4::F64x4};
            if crate::detect::has_avx2_fma() {
                check::<F32x8>("avx2");
                check::<F64x4>("avx2");
            }
        }

        #[test]
        fn avx512_lanes() {
            use crate::simd::avx512::{f32x16::F32x16, f64x8::F64x8};
            if crate::detect::has_avx512f() {
                check::<F32x16>("avx512");
                check::<F64x8>("avx512");
            }
        }
    }

    cfg_neon! {
        #[test]
        fn neon_lanes() {
            use crate::simd::neon::{f32x4::F32x4, f64x2::F64x2};
            check::<F32x4>("neon");
            check::<F64x2>("neon");
        }
    }

    cfg_wasm! {
        #[test]
        fn wasm_lanes() {
            use crate::simd::wasm::{f32x4::F32x4, f64x2::F64x2};
            check::<F32x4>("wasm");
            check::<F64x2>("wasm");
        }
    }
}
