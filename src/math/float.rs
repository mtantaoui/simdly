//! [`Float`]: the operations the generic math kernels are written with, for
//! every lane type (`f32`, `f64` and the SIMD registers).
//!
//! A kernel such as `acos` is written once, generic over `V: Float`, and
//! compiles to each backend's instructions; the scalar backend runs the same
//! code one element at a time. Branches become [`select`](Float::select)s:
//! every case is computed and each lane keeps its own.

use core::ops::Neg;

use super::{Abs, Floor, Sqrt};
use crate::ops::{Arith, Compare};

/// A float, or a SIMD register of floats.
///
/// Methods taking `self` are safe: a register value proves the CPU supports
/// its ISA (see `SimdVector`).
pub(crate) trait Float: Arith + Neg<Output = Self> + Compare + Abs + Floor + Sqrt {
    /// The element type: `f32` or `f64`.
    type Elem: Element;

    /// `c` in every lane; `self` is only the proof of the ISA.
    fn constant(self, c: Self::Elem) -> Self;

    /// `self · b + c`: fused (one rounding) on AVX2, AVX-512 and NEON; two
    /// roundings on the scalar backend, as `core` has no fused multiply-add,
    /// and on SSE4.1 and wasm, which have none either.
    fn mul_add(self, b: Self, c: Self) -> Self;

    /// Lane-wise `if mask { a } else { b }`.
    fn select(mask: Self::Mask, a: Self, b: Self) -> Self;

    /// Lane-wise `if self < other { self } else { other }`: `other` where
    /// either is NaN, and for zeros of opposite signs. One instruction on x86
    /// and wasm.
    #[inline(always)]
    fn lesser(self, other: Self) -> Self {
        Self::select(self.lt(other), self, other)
    }

    /// Lane-wise `if self > other { self } else { other }`, as
    /// [`lesser`](Self::lesser).
    #[inline(always)]
    fn greater(self, other: Self) -> Self {
        Self::select(self.gt(other), self, other)
    }

    /// The bits of every lane, ANDed with `mask`.
    fn and_bits(self, mask: Bits<Self>) -> Self;

    /// The bits of `self` ANDed with those of `other`.
    fn bitand(self, other: Self) -> Self;

    /// The bits of `self` ORed with those of `other`.
    fn bitor(self, other: Self) -> Self;

    /// `c − self · b`, **exactly** whenever the result is a float, as for
    /// the remainder of a division (`c = num`, `b = den`, `self ≈ num/den`):
    /// a fused multiply-add where [`mul_add`](Self::mul_add) is fused,
    /// Dekker's exact product ([`dekker`]) on the scalar, SSE4.1 and wasm
    /// backends.
    fn residual(self, b: Self, c: Self) -> Self;

    /// Lanes whose sign bit is set: negative numbers, `-0.0` and `-NaN`.
    fn is_sign_negative(self) -> Self::Mask;

    /// `(m, e)` with `self = m · 2^e`, `m` in `[1, 2)` and `e` an integer
    /// (as a float), for positive normal `self`; other inputs give garbage.
    fn frexp(self) -> (Self, Self);

    /// `self · 2^n` for an integer `n` (as a float) such that `2^n` is a
    /// normal float.
    fn ldexp(self, n: Self) -> Self;

    /// Whether any lane of `mask` is set: decides whether a rare slow path
    /// runs at all.
    fn any(mask: Self::Mask) -> bool;

    /// `f` on every lane, through memory: the escape hatch for rare inputs
    /// a kernel cannot handle in registers. A plain function, not a
    /// closure, so it cannot capture registers.
    fn map_lanes(self, f: fn(Self::Elem) -> Self::Elem) -> Self;
}

/// `a + b` as `s + e` exactly (Knuth).
#[inline(always)]
pub(crate) fn two_sum<V: Float>(a: V, b: V) -> (V, V) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// An operation on `f64` lanes, applied by [`Widen::via_f64`]. A type, not a
/// closure: see the slice drivers.
pub(crate) trait WideFn {
    fn call<W: Float<Elem = f64>>(w: W) -> W;
}

/// A [`WideFn`] with `N` results, applied by [`Widen::via_f64_n`].
pub(crate) trait WideFnN<const N: usize> {
    fn call<W: Float<Elem = f64>>(w: W) -> [W; N];
}

/// A [`WideFn`] as a [`WideFnN`].
struct One<F>(core::marker::PhantomData<F>);

impl<F: WideFn> WideFnN<1> for One<F> {
    #[inline(always)]
    fn call<W: Float<Elem = f64>>(w: W) -> [W; 1] {
        [F::call(w)]
    }
}

/// An `f32` lane type whose kernels can run in `f64`.
pub(crate) trait Widen: Float<Elem = f32> {
    /// The results of `F` on the lanes widened to `f64` (two registers for a
    /// SIMD type), each rounded back to `f32`.
    fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [Self; N];

    /// [`via_f64_n`](Self::via_f64_n) for a single result.
    #[inline(always)]
    fn via_f64<F: WideFn>(self) -> Self {
        let [y] = self.via_f64_n::<One<F>, 1>();
        y
    }
}

impl Widen for f32 {
    #[inline(always)]
    fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [f32; N] {
        F::call(f64::from(self)).map(|y| y as f32)
    }
}

/// `f32` or `f64`.
pub(crate) trait Element: Copy {
    /// The bits: `u32` or `u64`.
    type Bits: Copy + core::ops::Not<Output = Self::Bits>;

    /// The sign bit.
    #[cfg(test)]
    const SIGN: Self::Bits;

    /// `x`, exactly: kernels write their small constants as `f32`.
    fn from_f32(x: f32) -> Self;

    /// `2^s + 1`, `s` half the significand width rounded up: multiplying by
    /// it splits a float into two halves whose products are exact (Dekker).
    const SPLIT: Self;

    /// The smallest positive normal value.
    const MIN_POSITIVE: Self;

    /// A power of two that brings the squares of numbers too large, or too
    /// small, for their squares to be normal floats back into range: see
    /// `nrm2`.
    const SCALE_DOWN: Self;
    /// `1 / SCALE_DOWN`.
    const SCALE_UP: Self;

    /// `1.5 · 2^FRAC`: `(v + R) − R` rounds `v` to an integer, for
    /// `|v| < 2^(FRAC−1)`.
    const ROUND: Self;
}

impl Element for f32 {
    type Bits = u32;
    #[cfg(test)]
    const SIGN: u32 = 1 << 31;
    const SPLIT: f32 = 4097.0; // 2^12 + 1
    const MIN_POSITIVE: f32 = f32::MIN_POSITIVE;
    const SCALE_DOWN: f32 = f32::from_bits((127 - 96) << 23); // 2^-96
    const SCALE_UP: f32 = f32::from_bits((127 + 96) << 23);
    const ROUND: f32 = 12_582_912.0; // 1.5 · 2^23

    #[inline(always)]
    fn from_f32(x: f32) -> f32 {
        x
    }
}

impl Element for f64 {
    type Bits = u64;
    #[cfg(test)]
    const SIGN: u64 = 1 << 63;
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    const MIN_POSITIVE: f64 = f64::MIN_POSITIVE;
    const SCALE_DOWN: f64 = f64::from_bits((1023 - 600) << 52); // 2^-600
    const SCALE_UP: f64 = f64::from_bits((1023 + 600) << 52);
    const ROUND: f64 = 6_755_399_441_055_744.0; // 1.5 · 2^52

    #[inline(always)]
    fn from_f32(x: f32) -> f64 {
        x.into()
    }
}

/// The bits of `V`'s elements.
pub(crate) type Bits<V> = <<V as Float>::Elem as Element>::Bits;

macro_rules! float_scalar {
    ($($T:ident: $Bits:ident, $FRAC:literal, $BIAS:literal),*) => {
        $(
            impl Float for $T {
                type Elem = $T;

                #[inline(always)]
                fn constant(self, c: $T) -> $T {
                    c
                }

                #[inline(always)]
                fn mul_add(self, b: $T, c: $T) -> $T {
                    self * b + c
                }

                #[inline(always)]
                fn select(mask: bool, a: $T, b: $T) -> $T {
                    if mask { a } else { b }
                }

                #[inline(always)]
                fn and_bits(self, mask: $Bits) -> $T {
                    $T::from_bits(self.to_bits() & mask)
                }

                #[inline(always)]
                fn bitand(self, other: $T) -> $T {
                    $T::from_bits(self.to_bits() & other.to_bits())
                }

                #[inline(always)]
                fn bitor(self, other: $T) -> $T {
                    $T::from_bits(self.to_bits() | other.to_bits())
                }

                #[inline(always)]
                fn residual(self, b: $T, c: $T) -> $T {
                    dekker(self, b, c)
                }

                #[inline(always)]
                fn is_sign_negative(self) -> bool {
                    $T::is_sign_negative(self)
                }

                #[inline(always)]
                fn frexp(self) -> ($T, $T) {
                    let bits = self.to_bits();
                    let m = $T::from_bits((bits & ((1 << $FRAC) - 1)) | ($BIAS << $FRAC));
                    (m, (bits >> $FRAC) as $T - $BIAS as $T)
                }

                /// Wrapping, like the SIMD versions: out-of-range `n` (whose
                /// result a kernel discards) must not panic.
                #[inline(always)]
                fn ldexp(self, n: $T) -> $T {
                    self * $T::from_bits(((n as i32).wrapping_add($BIAS) as $Bits) << $FRAC)
                }

                #[inline(always)]
                fn any(mask: bool) -> bool {
                    mask
                }

                #[inline(always)]
                fn map_lanes(self, f: fn($T) -> $T) -> $T {
                    f(self)
                }
            }
        )*
    };
}

/// [`Float::residual`] without a fused multiply-add: `c − a·b` with
/// `a · b = p + e` exactly (Dekker), from halves of each factor whose
/// products are exact. `c − p` is exact when the residual is small
/// (Sterbenz).
#[inline(always)]
fn dekker<V: Float>(a: V, b: V, c: V) -> V {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (c - p) - e
}

/// `v = hi + lo`, each with half of `v`'s significand bits.
#[inline(always)]
fn split<V: Float>(v: V) -> (V, V) {
    let t = v * v.constant(V::Elem::SPLIT);
    let hi = t - (t - v);
    (hi, v - hi)
}

float_scalar!(f32: u32, 23, 127, f64: u64, 52, 1023);

cfg_x86! {
    mod x86 {
        use core::arch::x86_64::{
            __m128i, _mm_and_si128, _mm256_min_ps, _mm256_max_ps, _mm256_min_pd, _mm256_max_pd, _mm512_min_ps, _mm512_max_ps, _mm512_min_pd, _mm512_max_pd, _mm_min_ps, _mm_max_ps, _mm_min_pd, _mm_max_pd, _mm_blendv_pd, _mm_blendv_ps, _mm_castpd_si128,
            _mm_castps_si128, _mm_castsi128_pd, _mm_castsi128_ps, _mm_cmpgt_epi32, _mm_cvtpd_ps,
            _mm_cvtps_pd, _mm_movehl_ps, _mm_movelh_ps, _mm_movemask_epi8, _mm_or_si128,
            _mm_set1_epi32, _mm_set1_epi64x, _mm_setzero_si128, _mm_shuffle_epi32, _mm_slli_epi32,
            _mm_slli_epi64, _mm_srai_epi32, _mm_srli_epi32, _mm_srli_epi64,
            __m256i, __mmask8, __mmask16, _mm256_and_si256, _mm256_blendv_pd, _mm256_blendv_ps,
            _mm256_castpd_si256, _mm256_castps_si256, _mm256_castsi256_pd, _mm256_castsi256_ps,
            _mm256_cmpgt_epi32, _mm256_cmpgt_epi64, _mm256_fmadd_pd, _mm256_fmadd_ps,
            _mm256_fnmadd_pd, _mm256_fnmadd_ps, _mm256_or_si256, _mm256_set1_epi32,
            _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_slli_epi32, _mm256_slli_epi64,
            _mm256_srli_epi32, _mm256_srli_epi64, _mm256_movemask_epi8, _mm512_and_si512, _mm512_castpd_si512, _mm512_castps_si512,
            _mm512_castsi512_pd, _mm512_castsi512_ps, _mm512_cmplt_epi32_mask,
            _mm512_cmplt_epi64_mask, _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fnmadd_pd,
            _mm512_fnmadd_ps, _mm512_mask_blend_pd, _mm512_mask_blend_ps, _mm512_or_si512,
            _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_slli_epi32,
            _mm512_slli_epi64, _mm512_srli_epi32, _mm512_srli_epi64, _mm256_castpd_ps,
            _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_castps_pd, _mm256_cvtpd_ps,
            _mm256_cvtps_pd, _mm256_extractf128_ps, _mm256_insertf128_ps, _mm512_castpd256_pd512,
            _mm512_castpd_ps, _mm512_castps512_ps256, _mm512_castps_pd, _mm512_cvtpd_ps,
            _mm512_cvtps_pd, _mm512_extractf64x4_pd, _mm512_insertf64x4,
        };

        use super::{Float, WideFnN, Widen};
        use crate::simd::SimdVector;
        use crate::simd::avx2::{f32x8::F32x8, f64x4::F64x4};
        use crate::simd::avx512::{f32x16::F32x16, f64x8::F64x8};
        use crate::simd::sse::{f32x4::F32x4, f64x2::F64x2};

        /// `impl Float` for an x86 register. `$and` takes and returns the raw
        /// register, so it can cast through the integer one.
        macro_rules! float_x86 {
            (@fused $V:ident ($fmadd:ident, $fnmadd:ident)) => {
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    // SAFETY: a register of this type exists, so its ISA is
                    // available; AVX2 registers also need FMA, which their
                    // constructors require.
                    unsafe { $V::from_raw($fmadd(self.raw(), b.raw(), c.raw())) }
                }

                #[inline(always)]
                fn residual(self, b: Self, c: Self) -> Self {
                    // SAFETY: as for `mul_add`.
                    unsafe { $V::from_raw($fnmadd(self.raw(), b.raw(), c.raw())) }
                }
            };
            // No FMA (SSE4.1): two roundings, and Dekker's exact product.
            (@unfused $V:ident) => {
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    self * b + c
                }

                #[inline(always)]
                fn residual(self, b: Self, c: Self) -> Self {
                    super::dekker(self, b, c)
                }
            };
            (
                $V:ident: $T:ident, $Bits:ident, $Mask:ty;
                fma: $fma:ident $(($fmadd:ident, $fnmadd:ident))?,
                select: |$m:ident, $a:ident, $b:ident| $select:expr,
                lesser: $min:ident, greater: $max:ident,
                and: |$v:ident, $bits:ident| $and:expr,
                sign: |$s:ident| $sign:expr,
                any: |$k:ident| $any:expr,
                bits: $FRAC:literal, $BIAS:literal, $I:ty, $toi:ident, $fromi:ident,
                    $set1:ident, $andi:ident, $or:ident, $srli:ident, $slli:ident $(,)?
            ) => {
                impl Float for $V {
                    type Elem = $T;

                    #[inline(always)]
                    fn constant(self, c: $T) -> Self {
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        unsafe { <$V as SimdVector>::splat(c) }
                    }

                    float_x86!(@$fma $V $(($fmadd, $fnmadd))?);

                    #[inline(always)]
                    fn select($m: $Mask, a: Self, b: Self) -> Self {
                        let ($a, $b) = (a.raw(), b.raw());
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        unsafe { $V::from_raw($select) }
                    }

                    /// `min` returns its second operand unless the first is
                    /// less.
                    #[inline(always)]
                    fn lesser(self, other: Self) -> Self {
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        unsafe { $V::from_raw($min(self.raw(), other.raw())) }
                    }

                    #[inline(always)]
                    fn greater(self, other: Self) -> Self {
                        // SAFETY: as for `lesser`.
                        unsafe { $V::from_raw($max(self.raw(), other.raw())) }
                    }

                    #[inline(always)]
                    fn and_bits(self, $bits: $Bits) -> Self {
                        let $v = self.raw();
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        unsafe { $V::from_raw($and) }
                    }

                    #[inline(always)]
                    fn bitand(self, other: Self) -> Self {
                        // SAFETY: a register of this type exists, so its ISA is available.
                        unsafe { $V::from_raw($fromi($andi($toi(self.raw()), $toi(other.raw())))) }
                    }

                    #[inline(always)]
                    fn bitor(self, other: Self) -> Self {
                        // SAFETY: a register of this type exists, so its ISA is available.
                        unsafe { $V::from_raw($fromi($or($toi(self.raw()), $toi(other.raw())))) }
                    }

                    #[inline(always)]
                    fn is_sign_negative(self) -> $Mask {
                        let $s = self.raw();
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        unsafe { $sign }
                    }

                    #[inline(always)]
                    fn frexp(self) -> (Self, Self) {
                        // `2^FRAC + E` has the biased exponent `E` in its
                        // fraction bits: subtracting `2^FRAC + BIAS` leaves `e`.
                        let magic = self.constant(((1_u64 << $FRAC) + $BIAS) as $T);
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        let (m, e) = unsafe {
                            let v = $toi(self.raw());
                            let m = $or(
                                $andi(v, $set1(((1_u64 << $FRAC) - 1) as $I)),
                                $set1((($BIAS as u64) << $FRAC) as $I),
                            );
                            let e = $or($srli::<$FRAC>(v), $set1(((($BIAS + $FRAC) as u64) << $FRAC) as $I));
                            ($V::from_raw($fromi(m)), $V::from_raw($fromi(e)))
                        };
                        (m, e - magic)
                    }

                    #[inline(always)]
                    fn ldexp(self, n: Self) -> Self {
                        // `n + BIAS` lands in the low fraction bits of
                        // `2^FRAC + BIAS + n`; shifting them into the exponent
                        // field (and the rest out) builds `2^n`.
                        let b = n + self.constant(((1_u64 << $FRAC) + $BIAS) as $T);
                        // SAFETY: a register of this type exists, so its ISA
                        // is available.
                        self * unsafe { $V::from_raw($fromi($slli::<$FRAC>($toi(b.raw())))) }
                    }

                    #[inline(always)]
                    #[allow(unused_unsafe, reason = "AVX-512 masks are plain integers")]
                    fn any($k: $Mask) -> bool {
                        // SAFETY: a mask of this type comes from a register
                        // of this type, so its ISA is available.
                        unsafe { $any }
                    }

                    #[inline(always)]
                    fn map_lanes(self, f: fn($T) -> $T) -> Self {
                        let mut lanes = [0.0; <$V as SimdVector>::LANES];
                        // SAFETY: a register of this type exists, so its ISA
                        // is available; `lanes` holds `LANES` elements.
                        unsafe { self.store(lanes.as_mut_ptr()) };
                        for v in &mut lanes {
                            *v = f(*v);
                        }
                        // SAFETY: as above.
                        unsafe { <$V as SimdVector>::load(lanes.as_ptr()) }
                    }
                }
            };
        }

        float_x86!(F32x8: f32, u32, __m256i;
            fma: fused(_mm256_fmadd_ps, _mm256_fnmadd_ps),
            select: |m, a, b| _mm256_blendv_ps(b, a, _mm256_castsi256_ps(m)),
            lesser: _mm256_min_ps, greater: _mm256_max_ps,
            and: |v, bits| _mm256_castsi256_ps(_mm256_and_si256(
                _mm256_castps_si256(v),
                _mm256_set1_epi32(bits as i32),
            )),
            sign: |v| _mm256_cmpgt_epi32(_mm256_setzero_si256(), _mm256_castps_si256(v)),
            any: |k| _mm256_movemask_epi8(k) != 0,
            bits: 23, 127, i32, _mm256_castps_si256, _mm256_castsi256_ps,
                _mm256_set1_epi32, _mm256_and_si256, _mm256_or_si256, _mm256_srli_epi32, _mm256_slli_epi32,
        );

        float_x86!(F64x4: f64, u64, __m256i;
            fma: fused(_mm256_fmadd_pd, _mm256_fnmadd_pd),
            select: |m, a, b| _mm256_blendv_pd(b, a, _mm256_castsi256_pd(m)),
            lesser: _mm256_min_pd, greater: _mm256_max_pd,
            and: |v, bits| _mm256_castsi256_pd(_mm256_and_si256(
                _mm256_castpd_si256(v),
                _mm256_set1_epi64x(bits as i64),
            )),
            sign: |v| _mm256_cmpgt_epi64(_mm256_setzero_si256(), _mm256_castpd_si256(v)),
            any: |k| _mm256_movemask_epi8(k) != 0,
            bits: 52, 1023, i64, _mm256_castpd_si256, _mm256_castsi256_pd,
                _mm256_set1_epi64x, _mm256_and_si256, _mm256_or_si256, _mm256_srli_epi64, _mm256_slli_epi64,
        );

        float_x86!(F32x16: f32, u32, __mmask16;
            fma: fused(_mm512_fmadd_ps, _mm512_fnmadd_ps),
            select: |m, a, b| _mm512_mask_blend_ps(m, b, a),
            lesser: _mm512_min_ps, greater: _mm512_max_ps,
            and: |v, bits| _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(v),
                _mm512_set1_epi32(bits as i32),
            )),
            sign: |v| _mm512_cmplt_epi32_mask(_mm512_castps_si512(v), _mm512_setzero_si512()),
            any: |k| k != 0,
            bits: 23, 127, i32, _mm512_castps_si512, _mm512_castsi512_ps,
                _mm512_set1_epi32, _mm512_and_si512, _mm512_or_si512, _mm512_srli_epi32, _mm512_slli_epi32,
        );

        float_x86!(F64x8: f64, u64, __mmask8;
            fma: fused(_mm512_fmadd_pd, _mm512_fnmadd_pd),
            select: |m, a, b| _mm512_mask_blend_pd(m, b, a),
            lesser: _mm512_min_pd, greater: _mm512_max_pd,
            and: |v, bits| _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(v),
                _mm512_set1_epi64(bits as i64),
            )),
            sign: |v| _mm512_cmplt_epi64_mask(_mm512_castpd_si512(v), _mm512_setzero_si512()),
            any: |k| k != 0,
            bits: 52, 1023, i64, _mm512_castpd_si512, _mm512_castsi512_pd,
                _mm512_set1_epi64, _mm512_and_si512, _mm512_or_si512, _mm512_srli_epi64, _mm512_slli_epi64,
        );

        float_x86!(F32x4: f32, u32, __m128i;
            fma: unfused,
            select: |m, a, b| _mm_blendv_ps(b, a, _mm_castsi128_ps(m)),
            lesser: _mm_min_ps, greater: _mm_max_ps,
            and: |v, bits| _mm_castsi128_ps(_mm_and_si128(
                _mm_castps_si128(v),
                _mm_set1_epi32(bits as i32),
            )),
            sign: |v| _mm_cmpgt_epi32(_mm_setzero_si128(), _mm_castps_si128(v)),
            any: |k| _mm_movemask_epi8(k) != 0,
            bits: 23, 127, i32, _mm_castps_si128, _mm_castsi128_ps,
                _mm_set1_epi32, _mm_and_si128, _mm_or_si128, _mm_srli_epi32, _mm_slli_epi32,
        );

        // `_mm_cmpgt_epi64` is SSE4.2: the sign of each 64-bit lane is its
        // high half's, spread by an arithmetic shift and copied to the low half.
        float_x86!(F64x2: f64, u64, __m128i;
            fma: unfused,
            select: |m, a, b| _mm_blendv_pd(b, a, _mm_castsi128_pd(m)),
            lesser: _mm_min_pd, greater: _mm_max_pd,
            and: |v, bits| _mm_castsi128_pd(_mm_and_si128(
                _mm_castpd_si128(v),
                _mm_set1_epi64x(bits as i64),
            )),
            sign: |v| _mm_shuffle_epi32::<0b11_11_01_01>(_mm_srai_epi32::<31>(_mm_castpd_si128(v))),
            any: |k| _mm_movemask_epi8(k) != 0,
            bits: 52, 1023, i64, _mm_castpd_si128, _mm_castsi128_pd,
                _mm_set1_epi64x, _mm_and_si128, _mm_or_si128, _mm_srli_epi64, _mm_slli_epi64,
        );

        impl Widen for F32x8 {
            #[inline(always)]
            fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [Self; N] {
                let mut out = [self; N];
                let v = self.raw();
                // SAFETY: an F32x8 exists, so AVX2 + FMA are available: the
                // F64x4 halves may exist too.
                unsafe {
                    let lo = F64x4::from_raw(_mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                    let hi = F64x4::from_raw(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
                    for ((out, lo), hi) in out.iter_mut().zip(F::call(lo)).zip(F::call(hi)) {
 let (lo, hi) = (lo.raw(), hi.raw());
*out = F32x8::from_raw(_mm256_insertf128_ps::<1>(
                        _mm256_castps128_ps256(_mm256_cvtpd_ps(lo)),
                        _mm256_cvtpd_ps(hi),
                    ));
}
                }
                out
            }
        }

        impl Widen for F32x4 {
            #[inline(always)]
            fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [Self; N] {
                let mut out = [self; N];
                let v = self.raw();
                // SAFETY: an F32x4 exists, so SSE4.1 is available: the F64x2
                // halves may exist too.
                unsafe {
                    let lo = F64x2::from_raw(_mm_cvtps_pd(v));
                    let hi = F64x2::from_raw(_mm_cvtps_pd(_mm_movehl_ps(v, v)));
                    for ((out, lo), hi) in out.iter_mut().zip(F::call(lo)).zip(F::call(hi)) {
 let (lo, hi) = (lo.raw(), hi.raw());
                    *out = F32x4::from_raw(_mm_movelh_ps(_mm_cvtpd_ps(lo), _mm_cvtpd_ps(hi)));
}
                }
                out
            }
        }

        impl Widen for F32x16 {
            #[inline(always)]
            fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [Self; N] {
                let mut out = [self; N];
                let v = self.raw();
                // SAFETY: an F32x16 exists, so AVX-512F is available: the
                // F64x8 halves may exist too. Every intrinsic is AVX-512F.
                unsafe {
                    let lo = F64x8::from_raw(_mm512_cvtps_pd(_mm512_castps512_ps256(v)));
                    let high = _mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v));
                    let hi = F64x8::from_raw(_mm512_cvtps_pd(_mm256_castpd_ps(high)));
                    for ((out, lo), hi) in out.iter_mut().zip(F::call(lo)).zip(F::call(hi)) {
 let (lo, hi) = (lo.raw(), hi.raw());
                    let lo = _mm256_castps_pd(_mm512_cvtpd_ps(lo));
                    let hi = _mm256_castps_pd(_mm512_cvtpd_ps(hi));
                    *out = F32x16::from_raw(_mm512_castpd_ps(_mm512_insertf64x4::<1>(
                        _mm512_castpd256_pd512(lo),
                        hi,
                    )));
}
                }
                out
            }
        }
    }
}

cfg_neon! {
    mod neon {
        use core::arch::aarch64::{
            uint32x4_t, uint64x2_t, vandq_u32, vandq_u64, vbslq_f32, vbslq_f64, vcltzq_s32,
            vcltzq_s64, vdupq_n_u32, vdupq_n_u64, vfmaq_f32, vfmaq_f64, vfmsq_f32, vfmsq_f64,
            vreinterpretq_f32_u32, vreinterpretq_f64_u64, vreinterpretq_s32_f32,
            vorrq_u32, vorrq_u64, vreinterpretq_s64_f64, vreinterpretq_u32_f32,
            vreinterpretq_u64_f64, vshlq_n_u32, vshlq_n_u64, vshrq_n_u32, vshrq_n_u64,
            vcvt_f32_f64, vcvt_f64_f32, vcvt_high_f32_f64, vcvt_high_f64_f32, vget_low_f32,
            vmaxvq_u32, vreinterpretq_u32_u64,
        };

        use super::{Float, WideFnN, Widen};
        use crate::simd::SimdVector;
        use crate::simd::neon::{f32x4::F32x4, f64x2::F64x2};

        /// `uint32x4_t` as itself, for `float_neon!`'s `any`.
        #[inline(always)]
        fn same_u32(m: uint32x4_t) -> uint32x4_t {
            m
        }

        impl Widen for F32x4 {
            #[inline(always)]
            fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [Self; N] {
                let mut out = [self; N];
                let v = self.raw();
                // SAFETY: NEON is enabled at compile time.
                unsafe {
                    let lo = F64x2::from_raw(vcvt_f64_f32(vget_low_f32(v)));
                    let hi = F64x2::from_raw(vcvt_high_f64_f32(v));
                    for ((out, lo), hi) in out.iter_mut().zip(F::call(lo)).zip(F::call(hi)) {
 let (lo, hi) = (lo.raw(), hi.raw());
                    *out = F32x4::from_raw(vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
}
                }
                out
            }
        }

        macro_rules! float_neon {
            ($($V:ident: $T:ident, $Bits:ident, $Mask:ty, $fma:ident, $fms:ident, $bsl:ident,
                $and:ident, $dup:ident, $to_bits:ident, $from_bits:ident,
                $cltz:ident, $to_signed:ident, $FRAC:literal, $BIAS:literal,
                $orr:ident, $shr:ident, $shl:ident, $to_u32:ident);* $(;)?) => {
                $(
                    impl Float for $V {
                        type Elem = $T;

                        #[inline(always)]
                        fn constant(self, c: $T) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { <$V as SimdVector>::splat(c) }
                        }

                        #[inline(always)]
                        fn mul_add(self, b: Self, c: Self) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $V::from_raw($fma(c.raw(), self.raw(), b.raw())) }
                        }

                        #[inline(always)]
                        fn select(mask: $Mask, a: Self, b: Self) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $V::from_raw($bsl(mask, a.raw(), b.raw())) }
                        }

                        #[inline(always)]
                        fn and_bits(self, mask: $Bits) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe {
                                $V::from_raw($from_bits($and($to_bits(self.raw()), $dup(mask))))
                            }
                        }

                        #[inline(always)]
                        fn bitand(self, other: Self) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $V::from_raw($from_bits($and($to_bits(self.raw()), $to_bits(other.raw())))) }
                        }

                        #[inline(always)]
                        fn bitor(self, other: Self) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $V::from_raw($from_bits($orr($to_bits(self.raw()), $to_bits(other.raw())))) }
                        }

                        #[inline(always)]
                        fn residual(self, b: Self, c: Self) -> Self {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $V::from_raw($fms(c.raw(), self.raw(), b.raw())) }
                        }

                        #[inline(always)]
                        fn is_sign_negative(self) -> $Mask {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $cltz($to_signed(self.raw())) }
                        }

                        /// As on x86: the exponent goes through the fraction
                        /// bits of `2^FRAC`.
                        #[inline(always)]
                        fn frexp(self) -> (Self, Self) {
                            let magic = self.constant(((1_u64 << $FRAC) + $BIAS) as $T);
                            // SAFETY: NEON is enabled at compile time.
                            let (m, e) = unsafe {
                                let v = $to_bits(self.raw());
                                let m = $orr(
                                    $and(v, $dup((1 << $FRAC) - 1)),
                                    $dup($BIAS << $FRAC),
                                );
                                let e = $orr($shr::<$FRAC>(v), $dup(($BIAS + $FRAC) << $FRAC));
                                ($V::from_raw($from_bits(m)), $V::from_raw($from_bits(e)))
                            };
                            (m, e - magic)
                        }

                        #[inline(always)]
                        fn ldexp(self, n: Self) -> Self {
                            let b = n + self.constant(((1_u64 << $FRAC) + $BIAS) as $T);
                            // SAFETY: NEON is enabled at compile time.
                            self * unsafe { $V::from_raw($from_bits($shl::<$FRAC>($to_bits(b.raw())))) }
                        }

                        #[inline(always)]
                        fn any(mask: $Mask) -> bool {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { vmaxvq_u32($to_u32(mask)) != 0 }
                        }

                        #[inline(always)]
                        fn map_lanes(self, f: fn($T) -> $T) -> Self {
                            let mut lanes = [0.0; <$V as SimdVector>::LANES];
                            // SAFETY: NEON is enabled at compile time; `lanes`
                            // holds `LANES` elements.
                            unsafe { self.store(lanes.as_mut_ptr()) };
                            for v in &mut lanes {
                                *v = f(*v);
                            }
                            // SAFETY: as above.
                            unsafe { <$V as SimdVector>::load(lanes.as_ptr()) }
                        }
                    }
                )*
            };
        }

        float_neon!(
            F32x4: f32, u32, uint32x4_t, vfmaq_f32, vfmsq_f32, vbslq_f32,
                vandq_u32, vdupq_n_u32, vreinterpretq_u32_f32, vreinterpretq_f32_u32,
                vcltzq_s32, vreinterpretq_s32_f32, 23, 127, vorrq_u32, vshrq_n_u32, vshlq_n_u32,
                same_u32;
            F64x2: f64, u64, uint64x2_t, vfmaq_f64, vfmsq_f64, vbslq_f64,
                vandq_u64, vdupq_n_u64, vreinterpretq_u64_f64, vreinterpretq_f64_u64,
                vcltzq_s64, vreinterpretq_s64_f64, 52, 1023, vorrq_u64, vshrq_n_u64, vshlq_n_u64,
                vreinterpretq_u32_u64;
        );
    }
}

cfg_wasm! {
    mod wasm {
        use core::arch::wasm32::{
            f32x4_demote_f64x2_zero, f32x4_pmax, f32x4_pmin, f64x2_pmax, f64x2_pmin, f64x2_promote_low_f32x4, i32x4_shr, i32x4_shuffle, i64x2_shr,
            u32x4_shl, u32x4_shr, u32x4_splat, u64x2_shl, u64x2_shr, u64x2_splat, v128, v128_and,
            v128_any_true, v128_bitselect, v128_or,
        };

        use super::{Float, WideFnN, Widen};
        use crate::simd::SimdVector;
        use crate::simd::wasm::{f32x4::F32x4, f64x2::F64x2};

        impl Widen for F32x4 {
            #[inline(always)]
            fn via_f64_n<F: WideFnN<N>, const N: usize>(self) -> [Self; N] {
                let mut out = [self; N];
                let v = self.raw();
                let lo = f64x2_promote_low_f32x4(v);
                let hi = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v, v));
                // SAFETY: `simd128` is enabled at compile time.
                unsafe {
                    let (lo, hi) = (F::call(F64x2::from_raw(lo)), F::call(F64x2::from_raw(hi)));
                    for ((out, lo), hi) in out.iter_mut().zip(lo).zip(hi) {
                    *out = F32x4::from_raw(i32x4_shuffle::<0, 1, 4, 5>(
                        f32x4_demote_f64x2_zero(lo.raw()),
                        f32x4_demote_f64x2_zero(hi.raw()),
                    ));
}
                }
                out
            }
        }

        /// `impl Float` for a wasm register. No fused multiply-add in
        /// `simd128` (the relaxed one may or may not fuse): two roundings,
        /// and Dekker's exact product, as on SSE4.1.
        macro_rules! float_wasm {
            ($($V:ident: $T:ident, $Bits:ident, $FRAC:literal, $BIAS:literal, $splat:ident,
                $shr:ident, $shl:ident, $sar:ident, $pmin:ident, $pmax:ident);* $(;)?) => {
                $(
                    impl Float for $V {
                        type Elem = $T;

                        #[inline(always)]
                        fn constant(self, c: $T) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { <$V as SimdVector>::splat(c) }
                        }

                        #[inline(always)]
                        fn mul_add(self, b: Self, c: Self) -> Self {
                            self * b + c
                        }

                        #[inline(always)]
                        fn select(mask: v128, a: Self, b: Self) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { $V::from_raw(v128_bitselect(a.raw(), b.raw(), mask)) }
                        }

                        /// `pmin(a, b)` is `if b < a { b } else { a }`.
                        #[inline(always)]
                        fn lesser(self, other: Self) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { $V::from_raw($pmin(other.raw(), self.raw())) }
                        }

                        /// `pmax(a, b)` is `if a < b { b } else { a }`.
                        #[inline(always)]
                        fn greater(self, other: Self) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { $V::from_raw($pmax(other.raw(), self.raw())) }
                        }

                        #[inline(always)]
                        fn and_bits(self, mask: $Bits) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { $V::from_raw(v128_and(self.raw(), $splat(mask))) }
                        }

                        #[inline(always)]
                        fn bitand(self, other: Self) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { $V::from_raw(v128_and(self.raw(), other.raw())) }
                        }

                        #[inline(always)]
                        fn bitor(self, other: Self) -> Self {
                            // SAFETY: `simd128` is enabled at compile time.
                            unsafe { $V::from_raw(v128_or(self.raw(), other.raw())) }
                        }

                        #[inline(always)]
                        fn residual(self, b: Self, c: Self) -> Self {
                            super::dekker(self, b, c)
                        }

                        /// The sign bit spread over the lane by an
                        /// arithmetic shift.
                        #[inline(always)]
                        fn is_sign_negative(self) -> v128 {
                            $sar(self.raw(), $Bits::BITS - 1)
                        }

                        /// As on x86: the exponent goes through the fraction
                        /// bits of `2^FRAC`.
                        #[inline(always)]
                        fn frexp(self) -> (Self, Self) {
                            let magic = self.constant(((1_u64 << $FRAC) + $BIAS) as $T);
                            let v = self.raw();
                            let m = v128_or(v128_and(v, $splat((1 << $FRAC) - 1)), $splat($BIAS << $FRAC));
                            let e = v128_or($shr(v, $FRAC), $splat(($BIAS + $FRAC) << $FRAC));
                            // SAFETY: `simd128` is enabled at compile time.
                            let (m, e) = unsafe { ($V::from_raw(m), $V::from_raw(e)) };
                            (m, e - magic)
                        }

                        #[inline(always)]
                        fn ldexp(self, n: Self) -> Self {
                            let b = n + self.constant(((1_u64 << $FRAC) + $BIAS) as $T);
                            // SAFETY: `simd128` is enabled at compile time.
                            self * unsafe { $V::from_raw($shl(b.raw(), $FRAC)) }
                        }

                        #[inline(always)]
                        fn any(mask: v128) -> bool {
                            v128_any_true(mask)
                        }

                        #[inline(always)]
                        fn map_lanes(self, f: fn($T) -> $T) -> Self {
                            let mut lanes = [0.0; <$V as SimdVector>::LANES];
                            // SAFETY: `simd128` is enabled at compile time;
                            // `lanes` holds `LANES` elements.
                            unsafe { self.store(lanes.as_mut_ptr()) };
                            for v in &mut lanes {
                                *v = f(*v);
                            }
                            // SAFETY: as above.
                            unsafe { <$V as SimdVector>::load(lanes.as_ptr()) }
                        }
                    }
                )*
            };
        }

        float_wasm!(
            F32x4: f32, u32, 23, 127, u32x4_splat, u32x4_shr, u32x4_shl, i32x4_shr,
                f32x4_pmin, f32x4_pmax;
            F64x2: f64, u64, 52, 1023, u64x2_splat, u64x2_shr, u64x2_shl, i64x2_shr,
                f64x2_pmin, f64x2_pmax;
        );
    }
}

#[cfg(test)]
mod tests {
    use super::Element;
    use crate::math::{Math, MathElement, UnaryOp};
    use crate::testing::{TestFloat, assert_same};
    use std::vec::Vec;

    /// `and_bits` clearing the sign: `|x|`, bit for bit.
    struct ClearSign;

    impl UnaryOp for ClearSign {
        fn apply<V: Math>(v: V) -> V {
            v.and_bits(!<V::Elem as Element>::SIGN)
        }
    }

    fn check<T: TestFloat + MathElement>() {
        let x: Vec<T> = (0..40)
            .map(|i| T::SPECIAL[i % 8])
            .chain((0..40).map(|i| T::from_f64(i as f64 - 20.5)))
            .collect();
        let want: Vec<T> = x
            .iter()
            .map(|v| T::from_bits64(v.bits() & !T::SIGN))
            .collect();
        for (backend, got) in T::every_backend::<ClearSign>(&x) {
            assert_same(&got, &want, &std::format!("and_bits {} {backend}", T::NAME));
        }
    }

    /// `frexp`'s mantissa, its exponent, and `ldexp(m, e)`.
    struct Mantissa;
    struct Exponent;
    struct Rebuild;

    impl UnaryOp for Mantissa {
        fn apply<V: Math>(v: V) -> V {
            v.abs().frexp().0
        }
    }

    impl UnaryOp for Exponent {
        fn apply<V: Math>(v: V) -> V {
            v.abs().frexp().1
        }
    }

    impl UnaryOp for Rebuild {
        fn apply<V: Math>(v: V) -> V {
            let (m, e) = v.abs().frexp();
            m.ldexp(e)
        }
    }

    /// Normal values of both signs over the whole exponent range.
    fn normals<T: TestFloat>() -> Vec<T> {
        let max = if T::NAME == "f32" { 127 } else { 1023 };
        (-max + 1..=max)
            .flat_map(|e| [1.0, 1.375, -1.999].map(|m| T::from_f64(m * 2f64.powi(e))))
            .collect()
    }

    fn check_frexp<T: TestFloat + MathElement>() {
        let x = normals::<T>();
        let (m, e): (Vec<T>, Vec<T>) = x
            .iter()
            .map(|v| {
                let (m, e) = libm_frexp(v.to_f64().abs());
                (T::from_f64(m), T::from_f64(e))
            })
            .unzip();
        let abs: Vec<T> = x.iter().map(|v| T::from_f64(v.to_f64().abs())).collect();
        for (backend, got) in T::every_backend::<Mantissa>(&x) {
            assert_same(&got, &m, &std::format!("frexp m {} {backend}", T::NAME));
        }
        for (backend, got) in T::every_backend::<Exponent>(&x) {
            assert_same(&got, &e, &std::format!("frexp e {} {backend}", T::NAME));
        }
        for (backend, got) in T::every_backend::<Rebuild>(&x) {
            assert_same(&got, &abs, &std::format!("ldexp {} {backend}", T::NAME));
        }
    }

    /// `v = m · 2^e`, `m` in `[1, 2)`, for positive normal `v`.
    fn libm_frexp(v: f64) -> (f64, f64) {
        let e = v.log2().floor();
        let e = if v / 2f64.powf(e) >= 2.0 {
            e + 1.0
        } else if v / 2f64.powf(e) < 1.0 {
            e - 1.0
        } else {
            e
        };
        (v / 2f64.powf(e), e)
    }

    #[test]
    fn frexp_and_ldexp_on_every_lane() {
        check_frexp::<f32>();
        check_frexp::<f64>();
    }

    #[test]
    fn and_bits_masks_every_lane() {
        check::<f32>();
        check::<f64>();
    }
}
