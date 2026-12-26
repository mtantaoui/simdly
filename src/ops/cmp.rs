//! Element-wise comparisons on `f32` and `f64` slices, producing `bool`s.
//!
//! Each comparison is a zero-sized type implementing [`CmpOp`], written once
//! for every lane type (`f32`, `f64` and the SIMD registers). Comparisons with
//! NaN are false, except `!=`, which is true, as with Rust's operators.
//!
//! SSE4.1, AVX2, NEON and wasm compare into all-ones / zero lanes and narrow
//! several registers' masks to one register of `bool` bytes, written with
//! one store: 32 elements per step on AVX2, 16 on SSE4.1, NEON and wasm. AVX-512 compares into a bit mask,
//! expands it to one 0/1 lane per element and narrows that to bytes in a
//! masked store, which also handles the tail.

use core::mem::MaybeUninit;

/// A lane type that can be compared: a float, or a SIMD register of floats.
pub(crate) trait Compare: Copy {
    /// `bool` for a float; for a register, all-ones or all-zero lanes.
    type Mask: Copy;

    fn lt(self, rhs: Self) -> Self::Mask;
    fn le(self, rhs: Self) -> Self::Mask;
    fn gt(self, rhs: Self) -> Self::Mask;
    fn ge(self, rhs: Self) -> Self::Mask;
    fn eq(self, rhs: Self) -> Self::Mask;
    fn ne(self, rhs: Self) -> Self::Mask;

    /// The mask whose lane `i` is set if `src[i]` is `true`.
    ///
    /// # Safety
    ///
    /// The CPU must support the type's ISA, and `src` must be valid for one read
    /// per lane.
    unsafe fn load_mask(src: *const bool) -> Self::Mask;
}

/// An element-wise comparison.
pub(crate) trait CmpOp {
    /// Applies the comparison lane-wise.
    fn apply<V: Compare>(a: V, b: V) -> V::Mask;
}

macro_rules! compare_float {
    ($($T:ty),*) => {
        $(
            impl Compare for $T {
                type Mask = bool;

                #[inline(always)]
                fn lt(self, rhs: Self) -> bool {
                    self < rhs
                }

                #[inline(always)]
                fn le(self, rhs: Self) -> bool {
                    self <= rhs
                }

                #[inline(always)]
                fn gt(self, rhs: Self) -> bool {
                    self > rhs
                }

                #[inline(always)]
                fn ge(self, rhs: Self) -> bool {
                    self >= rhs
                }

                #[inline(always)]
                fn eq(self, rhs: Self) -> bool {
                    self == rhs
                }

                #[inline(always)]
                fn ne(self, rhs: Self) -> bool {
                    self != rhs
                }

                #[inline(always)]
                unsafe fn load_mask(src: *const bool) -> bool {
                    // SAFETY: the caller guarantees `src` is valid for one read.
                    unsafe { src.read() }
                }
            }
        )*
    };
}

compare_float!(f32, f64);

macro_rules! cmp_op {
    ($($name:ident: $method:ident $op:tt),* $(,)?) => {
        $(
            #[doc = concat!("`a ", stringify!($op), " b`.")]
            pub(crate) struct $name;

            impl CmpOp for $name {
                #[inline(always)]
                fn apply<V: Compare>(a: V, b: V) -> V::Mask {
                    a.$method(b)
                }
            }
        )*
    };
}

cmp_op!(LtOp: lt <, LeOp: le <=, GtOp: gt >, GeOp: ge >=, EqOp: eq ==, NeOp: ne !=);

/// An element type with comparison kernels: `f32` or `f64`.
pub(crate) trait CmpElement: Compare<Mask = bool> {
    /// `out[i] = Op(a[i], b[i])`; on return all of `out` is initialised.
    ///
    /// # Panics
    ///
    /// If `a`, `b` and `out` do not all have the same length.
    fn cmp_uninit<Op: CmpOp>(a: &[Self], b: &[Self], out: &mut [MaybeUninit<bool>]);

    /// `out[i] = Op(a[i], b)`; on return all of `out` is initialised.
    ///
    /// # Panics
    ///
    /// If `a` and `out` have different lengths.
    fn cmp_scalar_uninit<Op: CmpOp>(a: &[Self], b: Self, out: &mut [MaybeUninit<bool>]);
}

macro_rules! cmp_element {
    ($($T:ty => $avx512:ident, $avx2:ident, $sse41:ident, $neon:ident, $wasm:ident);* $(;)?) => {
        $(
            impl CmpElement for $T {
                #[inline]
                fn cmp_uninit<Op: CmpOp>(a: &[Self], b: &[Self], out: &mut [MaybeUninit<bool>]) {
                    assert_eq!(a.len(), b.len(), "length mismatch");
                    assert_eq!(a.len(), out.len(), "length mismatch");
                    dispatch! {
                        avx512 => x86::avx512_cmp::<x86::$avx512, Op>(a, b, out),
                        avx2 => x86::avx2_cmp::<x86::$avx2, Op>(a, b, out),
                        sse41 => x86::sse41_cmp::<x86::$sse41, Op>(a, b, out),
                        neon => neon::cmp::<neon::$neon, Op>(a, b, out),
                        wasm => wasm::cmp::<wasm::$wasm, Op>(a, b, out),
                        scalar => scalar_cmp::<Op, Self>(a, b, out),
                    }
                }

                #[inline]
                fn cmp_scalar_uninit<Op: CmpOp>(a: &[Self], b: Self, out: &mut [MaybeUninit<bool>]) {
                    assert_eq!(a.len(), out.len(), "length mismatch");
                    dispatch! {
                        avx512 => x86::avx512_cmp_scalar::<x86::$avx512, Op>(a, b, out),
                        avx2 => x86::avx2_cmp_scalar::<x86::$avx2, Op>(a, b, out),
                        sse41 => x86::sse41_cmp_scalar::<x86::$sse41, Op>(a, b, out),
                        neon => neon::cmp_scalar::<neon::$neon, Op>(a, b, out),
                        wasm => wasm::cmp_scalar::<wasm::$wasm, Op>(a, b, out),
                        scalar => scalar_cmp_scalar::<Op, Self>(a, b, out),
                    }
                }
            }
        )*
    };
}

cmp_element!(f32 => F32x16, F32x8, F32x4, F32x4, F32x4; f64 => F64x8, F64x4, F64x2, F64x2, F64x2);

fn scalar_cmp<Op: CmpOp, T: Compare<Mask = bool>>(a: &[T], b: &[T], out: &mut [MaybeUninit<bool>]) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        o.write(Op::apply(x, y));
    }
}

fn scalar_cmp_scalar<Op: CmpOp, T: Compare<Mask = bool>>(
    a: &[T],
    b: T,
    out: &mut [MaybeUninit<bool>],
) {
    for (o, &x) in out.iter_mut().zip(a) {
        o.write(Op::apply(x, b));
    }
}

cfg_simd! {
    use crate::simd::SimdVector;

    /// A register whose comparison masks narrow to `bool` bytes: SSE4.1,
    /// AVX2, NEON and wasm, whose masks are all-ones / zero lanes.
    trait Pack: SimdVector + Compare {
        /// Elements per step: `STEP / LANES` registers, at most [`MAX_STEP`].
        const STEP: usize;

        /// A register of `STEP` bytes.
        type Bytes: Copy;

        /// Narrows the masks of `STEP / LANES` registers, `mask(0)`,
        /// `mask(1)`, ..., to `STEP` `bool` bytes (0 or 1), in order.
        ///
        /// # Safety
        ///
        /// The CPU must support the register's ISA.
        unsafe fn pack(mask: impl FnMut(usize) -> Self::Mask) -> Self::Bytes;

        /// Stores the `STEP` bytes.
        ///
        /// # Safety
        ///
        /// The CPU must support the register's ISA, and `dst` must be valid
        /// for `STEP` writes.
        unsafe fn store_bytes(bytes: Self::Bytes, dst: *mut u8);
    }

    /// The largest [`Pack::STEP`]: the tail buffer's size.
    const MAX_STEP: usize = 32;

    /// The right-hand side: a slice, or one value broadcast to every lane.
    trait Rhs<V: SimdVector>: Copy {
        /// # Safety
        ///
        /// The CPU must support `V`'s ISA, and `i + LANES` elements must be
        /// readable.
        unsafe fn get(self, i: usize) -> V;

        /// # Safety
        ///
        /// The CPU must support `V`'s ISA, `n < LANES`, and `i + n` elements
        /// must be readable.
        unsafe fn get_partial(self, i: usize, n: usize) -> V;
    }

    impl<V: SimdVector> Rhs<V> for &[V::Scalar] {
        #[inline(always)]
        unsafe fn get(self, i: usize) -> V {
            // SAFETY: guaranteed by the caller.
            unsafe { V::load(self.as_ptr().add(i)) }
        }

        #[inline(always)]
        unsafe fn get_partial(self, i: usize, n: usize) -> V {
            // SAFETY: guaranteed by the caller.
            unsafe { V::load_partial(self.as_ptr().add(i), n) }
        }
    }

    /// One value in every lane.
    #[derive(Clone, Copy)]
    struct Splat<V>(V);

    impl<V: SimdVector> Rhs<V> for Splat<V> {
        #[inline(always)]
        unsafe fn get(self, _: usize) -> V {
            self.0
        }

        #[inline(always)]
        unsafe fn get_partial(self, _: usize, _: usize) -> V {
            self.0
        }
    }

    /// `out[i] = Op(a[i], b[i])`, `STEP` elements per step.
    ///
    /// # Safety
    ///
    /// The CPU must support `V`'s ISA, `out` must have `a.len()` elements and
    /// `b` must be readable for `a.len()` elements.
    #[inline(always)]
    unsafe fn cmp_packed<V: Pack, Op: CmpOp, R: Rhs<V>>(
        a: &[V::Scalar],
        b: R,
        out: &mut [MaybeUninit<bool>],
    ) {
        const { assert!(V::STEP <= MAX_STEP) };
        let (len, x, dst) = (a.len(), a.as_ptr(), out.as_mut_ptr().cast::<u8>());
        let full = len - len % V::STEP;

        let mut i = 0;
        while i < full {
            // SAFETY: the caller guarantees the ISA and the lengths, and
            // `i + STEP <= len`.
            unsafe {
                let bools = V::pack(|k| {
                    let j = i + k * V::LANES;
                    Op::apply(V::load(x.add(j)), b.get(j))
                });
                V::store_bytes(bools, dst.add(i));
            }
            i += V::STEP;
        }

        let tail = len - full;
        if tail > 0 {
            let mut buf = [0_u8; MAX_STEP];
            // SAFETY: the caller guarantees the ISA and the lengths, and
            // `buf` holds `STEP` bytes. Each register reads only the lanes left
            // in `a` and `b`; registers past the end are zero, and their
            // results are not copied. `pack` produces only 0 and 1, which are
            // valid `bool`s.
            unsafe {
                let bools = V::pack(|k| {
                    let j = full + k * V::LANES;
                    let (va, vb) = match tail.saturating_sub(k * V::LANES) {
                        0 => (V::zero(), V::zero()),
                        n if n >= V::LANES => (V::load(x.add(j)), b.get(j)),
                        n => (V::load_partial(x.add(j), n), b.get_partial(j, n)),
                    };
                    Op::apply(va, vb)
                });
                V::store_bytes(bools, buf.as_mut_ptr());
                core::ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(full), tail);
            }
        }
    }
}

cfg_x86! {
    mod x86 {
        use core::arch::x86_64::{
            _mm_cvtepu8_epi32, _mm_cvtepu8_epi64, _mm_cvtsi32_si128, _mm_loadl_epi64,
            _mm_loadu_si128, _mm_setzero_si128, _mm_sub_epi32, _mm_sub_epi64,
            _mm256_cvtepu8_epi32, _mm256_cvtepu8_epi64, _mm256_setzero_si256, _mm256_sub_epi32,
            _mm256_sub_epi64, _mm512_cvtepu8_epi32, _mm512_cvtepu8_epi64,
            _mm512_test_epi32_mask, _mm512_test_epi64_mask,
            __m128i, _mm_and_si128, _mm_castsi128_ps, _mm_packs_epi16, _mm_packs_epi32,
            _mm_set1_epi8, _mm_shuffle_ps, _mm_storeu_si128, _mm_castpd_si128, _mm_castps_si128, _mm_cmpeq_pd, _mm_cmpeq_ps, _mm_cmpge_pd,
            _mm_cmpge_ps, _mm_cmpgt_pd, _mm_cmpgt_ps, _mm_cmple_pd, _mm_cmple_ps, _mm_cmplt_pd,
            _mm_cmplt_ps, _mm_cmpneq_pd, _mm_cmpneq_ps,
            __m256i, __mmask8, __mmask16, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ,
            _CMP_LT_OQ, _CMP_NEQ_UQ, _mm512_cmp_pd_mask, _mm512_cmp_ps_mask,
            _mm512_mask_cvtepi32_storeu_epi8, _mm512_mask_cvtepi64_storeu_epi8,
            _mm512_maskz_set1_epi32, _mm512_maskz_set1_epi64,
            _mm256_and_si256, _mm256_castpd_si256, _mm256_castps_si256, _mm256_cmp_pd,
            _mm256_cmp_ps, _mm256_packs_epi16, _mm256_packs_epi32,
            _mm256_permutevar8x32_epi32, _mm256_set1_epi8, _mm256_setr_epi8,
            _mm256_setr_epi32, _mm256_shuffle_epi8, _mm256_storeu_si256,
        };
        use core::mem::MaybeUninit;

        use super::{CmpOp, Compare, Pack, Rhs, Splat, cmp_packed};
        use crate::simd::SimdVector;
        pub(super) use crate::simd::avx2::{f32x8::F32x8, f64x4::F64x4};
        pub(super) use crate::simd::avx512::{f32x16::F32x16, f64x8::F64x8};
        pub(super) use crate::simd::sse::{f32x4::F32x4, f64x2::F64x2};

        /// `load_mask` for each register: widens the `bool` bytes, 0 or 1, to the
        /// lanes. Negated, 1 is all ones; AVX-512 tests the lanes instead.
        ///
        /// # Safety
        ///
        /// The CPU must support the instructions' ISA, and `src` must be valid
        /// for one byte per lane.
        macro_rules! load_masks {
            ($($name:ident -> $Mask:ty: |$src:ident| $body:expr;)*) => {
                $(
                    #[inline(always)]
                    unsafe fn $name($src: *const u8) -> $Mask {
                        // SAFETY: guaranteed by the caller.
                        unsafe { $body }
                    }
                )*
            };
        }

        load_masks! {
            mask32x4 -> __m128i: |src| {
                let bytes = _mm_cvtsi32_si128(src.cast::<i32>().read_unaligned());
                _mm_sub_epi32(_mm_setzero_si128(), _mm_cvtepu8_epi32(bytes))
            };
            mask64x2 -> __m128i: |src| {
                let bytes = _mm_cvtsi32_si128(src.cast::<u16>().read_unaligned().into());
                _mm_sub_epi64(_mm_setzero_si128(), _mm_cvtepu8_epi64(bytes))
            };
            mask32x8 -> __m256i: |src| {
                let lanes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(src.cast()));
                _mm256_sub_epi32(_mm256_setzero_si256(), lanes)
            };
            mask64x4 -> __m256i: |src| {
                let bytes = _mm_cvtsi32_si128(src.cast::<i32>().read_unaligned());
                _mm256_sub_epi64(_mm256_setzero_si256(), _mm256_cvtepu8_epi64(bytes))
            };
            mask32x16 -> __mmask16: |src| {
                let lanes = _mm512_cvtepu8_epi32(_mm_loadu_si128(src.cast()));
                _mm512_test_epi32_mask(lanes, lanes)
            };
            mask64x8 -> __mmask8: |src| {
                let lanes = _mm512_cvtepu8_epi64(_mm_loadl_epi64(src.cast()));
                _mm512_test_epi64_mask(lanes, lanes)
            };
        }

        /// `impl Compare` for a register: AVX2 compares into a vector of
        /// all-ones / zero lanes (cast to integers), AVX-512 into a bit mask.
        macro_rules! compare {
            ($V:ty, $load:ident, $cmp:ident, $cast:ident; $($method:ident: $pred:ident),* $(,)?) => {
                impl Compare for $V {
                    type Mask = __m256i;
                    $(
                        #[inline(always)]
                        fn $method(self, rhs: Self) -> __m256i {
                            // SAFETY: a register of this type exists, so its ISA
                            // is available.
                            unsafe { $cast($cmp::<{ $pred }>(self.raw(), rhs.raw())) }
                        }
                    )*

                    #[inline(always)]
                    unsafe fn load_mask(src: *const bool) -> __m256i {
                        // SAFETY: guaranteed by the caller.
                        unsafe { $load(src.cast()) }
                    }
                }
            };
            ($V:ty, $load:ident, $cmp:ident => $Mask:ty; $($method:ident: $pred:ident),* $(,)?) => {
                impl Compare for $V {
                    type Mask = $Mask;
                    $(
                        #[inline(always)]
                        fn $method(self, rhs: Self) -> $Mask {
                            // SAFETY: a register of this type exists, so its ISA
                            // is available.
                            unsafe { $cmp::<{ $pred }>(self.raw(), rhs.raw()) }
                        }
                    )*

                    #[inline(always)]
                    unsafe fn load_mask(src: *const bool) -> $Mask {
                        // SAFETY: guaranteed by the caller.
                        unsafe { $load(src.cast()) }
                    }
                }
            };
        }

        // Ordered (`_OQ`): false if either side is NaN; `!=` is unordered
        // (`_UQ`): true if either side is NaN. Quiet: NaN raises no flag.
        macro_rules! compare_all {
            ($([$($register:tt)*])*) => {
                $(
                    compare!(
                        $($register)*;
                        lt: _CMP_LT_OQ,
                        le: _CMP_LE_OQ,
                        gt: _CMP_GT_OQ,
                        ge: _CMP_GE_OQ,
                        eq: _CMP_EQ_OQ,
                        ne: _CMP_NEQ_UQ,
                    );
                )*
            };
        }

        compare_all!(
            [F32x8, mask32x8, _mm256_cmp_ps, _mm256_castps_si256]
            [F64x4, mask64x4, _mm256_cmp_pd, _mm256_castpd_si256]
            [F32x16, mask32x16, _mm512_cmp_ps_mask => __mmask16]
            [F64x8, mask64x8, _mm512_cmp_pd_mask => __mmask8]
        );

        /// `impl Compare` for an SSE register: one intrinsic per comparison.
        /// They match the AVX predicates above: ordered, except `!=`.
        macro_rules! compare_sse {
            ($($V:ty, $load:ident, $cast:ident: $lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident, $ne:ident);* $(;)?) => {
                $(
                    compare_sse!(@ $V, $load, $cast; lt: $lt, le: $le, gt: $gt, ge: $ge, eq: $eq, ne: $ne);
                )*
            };
            (@ $V:ty, $load:ident, $cast:ident; $($method:ident: $cmp:ident),*) => {
                impl Compare for $V {
                    type Mask = __m128i;
                    $(
                        #[inline(always)]
                        fn $method(self, rhs: Self) -> __m128i {
                            // SAFETY: a register of this type exists, so its ISA
                            // is available.
                            unsafe { $cast($cmp(self.raw(), rhs.raw())) }
                        }
                    )*

                    #[inline(always)]
                    unsafe fn load_mask(src: *const bool) -> __m128i {
                        // SAFETY: guaranteed by the caller.
                        unsafe { $load(src.cast()) }
                    }
                }
            };
        }

        compare_sse!(
            F32x4, mask32x4, _mm_castps_si128: _mm_cmplt_ps, _mm_cmple_ps, _mm_cmpgt_ps, _mm_cmpge_ps,
                _mm_cmpeq_ps, _mm_cmpneq_ps;
            F64x2, mask64x2, _mm_castpd_si128: _mm_cmplt_pd, _mm_cmple_pd, _mm_cmpgt_pd, _mm_cmpge_pd,
                _mm_cmpeq_pd, _mm_cmpneq_pd;
        );

        /// One 32-byte store of `bool`s per step.
        impl Pack for F32x8 {
            const STEP: usize = 32;
            type Bytes = __m256i;

            #[inline(always)]
            unsafe fn pack(mask: impl FnMut(usize) -> __m256i) -> __m256i {
                // SAFETY: the caller guarantees AVX2.
                unsafe { _mm256_and_si256(narrow(core::array::from_fn(mask)), _mm256_set1_epi8(1)) }
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: __m256i, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { _mm256_storeu_si256(dst.cast(), bytes) }
            }
        }

        impl Pack for F64x4 {
            const STEP: usize = 32;
            type Bytes = __m256i;

            #[inline(always)]
            unsafe fn pack(mut mask: impl FnMut(usize) -> __m256i) -> __m256i {
                // SAFETY: the caller guarantees AVX2.
                unsafe {
                    // A 64-bit lane mask is two equal 32-bit halves, so one
                    // pack narrows it to a 32-bit mask. Per 128-bit half, the
                    // result `j` holds elements 8j + [0 1 4 5] (low) and
                    // 8j + [2 3 6 7] (high).
                    let m = core::array::from_fn(|j| _mm256_packs_epi32(mask(2 * j), mask(2 * j + 1)));
                    // `narrow` keeps each register's lanes together, so byte
                    // group `j` is 8j + [0 1 4 5 2 3 6 7]: swap the middle pairs.
                    let order = _mm256_setr_epi8(
                        0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15,
                        0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15,
                    );
                    let p = _mm256_shuffle_epi8(narrow(m), order);
                    _mm256_and_si256(p, _mm256_set1_epi8(1))
                }
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: __m256i, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { _mm256_storeu_si256(dst.cast(), bytes) }
            }
        }

        /// One 16-byte store of `bool`s per step.
        impl Pack for F32x4 {
            const STEP: usize = 16;
            type Bytes = __m128i;

            #[inline(always)]
            unsafe fn pack(mask: impl FnMut(usize) -> __m128i) -> __m128i {
                // SAFETY: the caller guarantees SSE4.1.
                unsafe { narrow_sse(core::array::from_fn(mask)) }
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: __m128i, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { _mm_storeu_si128(dst.cast(), bytes) }
            }
        }

        impl Pack for F64x2 {
            const STEP: usize = 16;
            type Bytes = __m128i;

            #[inline(always)]
            unsafe fn pack(mut mask: impl FnMut(usize) -> __m128i) -> __m128i {
                // A 64-bit lane mask is two equal 32-bit halves: the even
                // halves of two registers make one register of 32-bit masks,
                // elements 4j .. 4j + 4 in order.
                let m = core::array::from_fn(|j| {
                    let (lo, hi) = (mask(2 * j), mask(2 * j + 1));
                    // SAFETY: the caller guarantees SSE4.1.
                    unsafe {
                        _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
                            _mm_castsi128_ps(lo),
                            _mm_castsi128_ps(hi),
                        ))
                    }
                });
                // SAFETY: the caller guarantees SSE4.1.
                unsafe { narrow_sse(m) }
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: __m128i, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { _mm_storeu_si128(dst.cast(), bytes) }
            }
        }

        /// Narrows four registers of 32-bit lane masks to 16 `bool` bytes, in
        /// order: signed saturation keeps -1 as -1 (i32 -> i16 -> i8), and
        /// 128-bit packs keep the order.
        ///
        /// # Safety
        ///
        /// The CPU must support SSE2.
        #[inline(always)]
        unsafe fn narrow_sse(m: [__m128i; 4]) -> __m128i {
            // SAFETY: the caller guarantees SSE2.
            unsafe {
                let p = _mm_packs_epi16(_mm_packs_epi32(m[0], m[1]), _mm_packs_epi32(m[2], m[3]));
                _mm_and_si128(p, _mm_set1_epi8(1))
            }
        }

        /// Narrows four registers of 32-bit lane masks to 32 bytes (0xFF or
        /// 0), in order.
        ///
        /// # Safety
        ///
        /// The CPU must support AVX2.
        #[inline(always)]
        unsafe fn narrow(m: [__m256i; 4]) -> __m256i {
            // SAFETY: the caller guarantees AVX2.
            unsafe {
                // Signed saturation keeps -1 as -1: i32 -> i16 -> i8.
                let p = _mm256_packs_epi16(
                    _mm256_packs_epi32(m[0], m[1]),
                    _mm256_packs_epi32(m[2], m[3]),
                );
                // The packs work per 128-bit half, so 4-byte groups come out as
                // m0[0..4] m1[0..4] m2[0..4] m3[0..4] | m0[4..8] m1[4..8] ...
                _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) fn avx2_cmp<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: &[V::Scalar],
            out: &mut [MaybeUninit<bool>],
        ) {
            // SAFETY: AVX2 + FMA are enabled in this function, `V` is an AVX2
            // register type, and the caller checked that all three slices have
            // the same length.
            unsafe { cmp_packed::<V, Op, _>(a, b, out) }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) fn avx2_cmp_scalar<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: V::Scalar,
            out: &mut [MaybeUninit<bool>],
        ) {
            // SAFETY: AVX2 + FMA are enabled in this function, `V` is an AVX2
            // register type, and the caller checked that `a` and `out` have
            // the same length.
            unsafe { cmp_packed::<V, Op, _>(a, Splat(V::splat(b)), out) }
        }

        /// An AVX-512 register whose comparison bit mask can be written as
        /// `bool` bytes.
        pub(super) trait Bools: SimdVector + Compare<Mask = Self::Bits> {
            /// `__mmask16` or `__mmask8`: one bit per lane.
            type Bits: Copy;

            /// Writes lane `i`'s bit of `mask` as a `bool` to `dst[i]`, for the
            /// first `n <= LANES` lanes; later bytes are not touched.
            ///
            /// # Safety
            ///
            /// The CPU must support AVX-512F, and `dst` must be valid for `n`
            /// writes.
            unsafe fn store_bools(mask: Self::Bits, dst: *mut u8, n: usize);
        }

        macro_rules! bools {
            ($($V:ty: $Bits:ty, $set1:ident, $store:ident);*) => {
                $(
                    impl Bools for $V {
                        type Bits = $Bits;

                        #[inline(always)]
                        unsafe fn store_bools(mask: $Bits, dst: *mut u8, n: usize) {
                            debug_assert!(n <= Self::LANES);
                            // Lanes to write: all of them, or the first `n`.
                            let first: $Bits = if n == Self::LANES { !0 } else { (1 << n) - 1 };
                            // SAFETY: the caller guarantees AVX-512F, and that
                            // `dst` is valid for the `n` bytes written; the
                            // masked store writes no others. Lanes are 0 or 1,
                            // valid `bool`s.
                            unsafe { $store(dst.cast(), first, $set1(mask, 1)) }
                        }
                    }
                )*
            };
        }

        bools!(
            F32x16: __mmask16, _mm512_maskz_set1_epi32, _mm512_mask_cvtepi32_storeu_epi8;
            F64x8: __mmask8, _mm512_maskz_set1_epi64, _mm512_mask_cvtepi64_storeu_epi8
        );

        #[target_feature(enable = "avx512f")]
        pub(super) fn avx512_cmp<V: Bools, Op: CmpOp>(
            a: &[V::Scalar],
            b: &[V::Scalar],
            out: &mut [MaybeUninit<bool>],
        ) {
            // SAFETY: AVX-512F is enabled in this function, `V` is an AVX-512
            // register type, and the caller checked that all three slices have
            // the same length.
            unsafe { cmp512::<V, Op, _>(a, b, out) }
        }

        #[target_feature(enable = "avx512f")]
        pub(super) fn avx512_cmp_scalar<V: Bools, Op: CmpOp>(
            a: &[V::Scalar],
            b: V::Scalar,
            out: &mut [MaybeUninit<bool>],
        ) {
            // SAFETY: AVX-512F is enabled in this function, `V` is an AVX-512
            // register type, and the caller checked that `a` and `out` have
            // the same length.
            unsafe { cmp512::<V, Op, _>(a, Splat(V::splat(b)), out) }
        }

        /// `out[i] = Op(a[i], b[i])`, one register per step.
        ///
        /// # Safety
        ///
        /// The CPU must support AVX-512F, `out` must have `a.len()` elements
        /// and `b` must be readable for `a.len()` elements.
        #[inline(always)]
        unsafe fn cmp512<V: Bools, Op: CmpOp, R: Rhs<V>>(
            a: &[V::Scalar],
            b: R,
            out: &mut [MaybeUninit<bool>],
        ) {
            let (len, x, dst) = (a.len(), a.as_ptr(), out.as_mut_ptr().cast::<u8>());
            let full = len - len % V::LANES;

            let mut i = 0;
            while i < full {
                // SAFETY: the caller guarantees AVX-512F and the lengths, and
                // `i + LANES <= len`.
                unsafe {
                    let mask = Op::apply(V::load(x.add(i)), b.get(i));
                    V::store_bools(mask, dst.add(i), V::LANES);
                }
                i += V::LANES;
            }

            let tail = len - full;
            if tail > 0 {
                // SAFETY: the caller guarantees AVX-512F and the lengths; the
                // loads read and the store writes only the `tail` lanes left.
                unsafe {
                    let mask = Op::apply(V::load_partial(x.add(full), tail), b.get_partial(full, tail));
                    V::store_bools(mask, dst.add(full), tail);
                }
            }
        }

        #[target_feature(enable = "sse4.1")]
        pub(super) fn sse41_cmp<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: &[V::Scalar],
            out: &mut [MaybeUninit<bool>],
        ) {
            // SAFETY: SSE4.1 is enabled in this function, `V` is an SSE
            // register type, and the caller checked that all three slices have
            // the same length.
            unsafe { cmp_packed::<V, Op, _>(a, b, out) }
        }

        #[target_feature(enable = "sse4.1")]
        pub(super) fn sse41_cmp_scalar<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: V::Scalar,
            out: &mut [MaybeUninit<bool>],
        ) {
            // SAFETY: SSE4.1 is enabled in this function, `V` is an SSE
            // register type, and the caller checked that `a` and `out` have
            // the same length.
            unsafe { cmp_packed::<V, Op, _>(a, Splat(V::splat(b)), out) }
        }
    }
}

cfg_neon! {
    mod neon {
        use core::arch::aarch64::{
            uint8x16_t, uint32x4_t, uint64x2_t, vandq_u8, vceqq_f32, vceqq_f64, vcgeq_f32,
            vcgeq_f64, vcgtq_f32, vcgtq_f64, vcleq_f32, vcleq_f64, vcltq_f32, vcltq_f64,
            vdupq_n_u8, vmvnq_u32, vreinterpretq_u8_u16, vreinterpretq_u16_u32,
            vreinterpretq_u32_u64, vreinterpretq_u64_u32, vst1q_u8, vuzp1q_u8, vuzp1q_u16,
            vuzp1q_u32, vcreate_u8, vget_low_u16, vget_low_u32, vmovl_u8, vmovl_u16, vmovl_u32,
            vtstq_u32, vtstq_u64,
        };
        use core::mem::MaybeUninit;

        use super::{CmpOp, Compare, Pack, Splat, cmp_packed};
        pub(super) use crate::simd::neon::{f32x4::F32x4, f64x2::F64x2};

        /// `impl Compare` for a register: all-ones / zero lanes. NEON's
        /// comparisons are ordered (false if either side is NaN); `!=` is
        /// the negation of `==`, so true if either side is NaN.
        macro_rules! compare {
            ($V:ty: $Mask:ty, $load:ident, $not:ident; $($method:ident: $cmp:ident),* $(,)?) => {
                impl Compare for $V {
                    type Mask = $Mask;
                    $(
                        #[inline(always)]
                        fn $method(self, rhs: Self) -> $Mask {
                            // SAFETY: NEON is enabled at compile time.
                            unsafe { $cmp(self.raw(), rhs.raw()) }
                        }
                    )*

                    #[inline(always)]
                    fn ne(self, rhs: Self) -> $Mask {
                        $not(self.eq(rhs))
                    }

                    #[inline(always)]
                    unsafe fn load_mask(src: *const bool) -> $Mask {
                        // SAFETY: guaranteed by the caller.
                        unsafe { $load(src.cast()) }
                    }
                }
            };
        }

        compare!(F32x4: uint32x4_t, mask32, not32;
            lt: vcltq_f32, le: vcleq_f32, gt: vcgtq_f32, ge: vcgeq_f32, eq: vceqq_f32);
        compare!(F64x2: uint64x2_t, mask64, not64;
            lt: vcltq_f64, le: vcleq_f64, gt: vcgtq_f64, ge: vcgeq_f64, eq: vceqq_f64);

        /// Widens four `bool` bytes to lanes, and sets those that are not 0.
        ///
        /// # Safety
        ///
        /// `src` must be valid for four reads.
        #[inline(always)]
        unsafe fn mask32(src: *const u8) -> uint32x4_t {
            // SAFETY: NEON is enabled at compile time; the caller guarantees
            // the read.
            unsafe {
                let bytes = vcreate_u8(src.cast::<u32>().read_unaligned().into());
                let lanes = vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
                vtstq_u32(lanes, lanes)
            }
        }

        /// [`mask32`] for two `bool` bytes.
        ///
        /// # Safety
        ///
        /// `src` must be valid for two reads.
        #[inline(always)]
        unsafe fn mask64(src: *const u8) -> uint64x2_t {
            // SAFETY: NEON is enabled at compile time; the caller guarantees
            // the read.
            unsafe {
                let bytes = vcreate_u8(src.cast::<u16>().read_unaligned().into());
                let lanes = vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
                let lanes = vmovl_u32(vget_low_u32(lanes));
                vtstq_u64(lanes, lanes)
            }
        }

        #[inline(always)]
        fn not32(m: uint32x4_t) -> uint32x4_t {
            // SAFETY: NEON is enabled at compile time.
            unsafe { vmvnq_u32(m) }
        }

        #[inline(always)]
        fn not64(m: uint64x2_t) -> uint64x2_t {
            // SAFETY: NEON is enabled at compile time.
            unsafe { vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(m))) }
        }

        /// Narrows four registers of 32-bit lane masks to 16 bytes (0xFF or
        /// 0), in order.
        #[inline(always)]
        fn narrow(m: [uint32x4_t; 4]) -> uint8x16_t {
            // SAFETY: NEON is enabled at compile time.
            unsafe {
                // `uzp1` keeps the even (low) half of every lane: for an
                // all-ones / zero lane, the same mask at half the width.
                let lo = vuzp1q_u16(vreinterpretq_u16_u32(m[0]), vreinterpretq_u16_u32(m[1]));
                let hi = vuzp1q_u16(vreinterpretq_u16_u32(m[2]), vreinterpretq_u16_u32(m[3]));
                vuzp1q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi))
            }
        }

        /// 0xFF / 0 bytes to `bool`s.
        #[inline(always)]
        fn to_bools(bytes: uint8x16_t) -> uint8x16_t {
            // SAFETY: NEON is enabled at compile time.
            unsafe { vandq_u8(bytes, vdupq_n_u8(1)) }
        }

        /// One 16-byte store of `bool`s per step.
        impl Pack for F32x4 {
            const STEP: usize = 16;
            type Bytes = uint8x16_t;

            #[inline(always)]
            unsafe fn pack(mask: impl FnMut(usize) -> uint32x4_t) -> uint8x16_t {
                to_bools(narrow(core::array::from_fn(mask)))
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: uint8x16_t, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { vst1q_u8(dst, bytes) }
            }
        }

        impl Pack for F64x2 {
            const STEP: usize = 16;
            type Bytes = uint8x16_t;

            #[inline(always)]
            unsafe fn pack(mut mask: impl FnMut(usize) -> uint64x2_t) -> uint8x16_t {
                // A 64-bit lane mask narrows to 32 bits like `narrow`'s first
                // step: register `j` holds elements 4j .. 4j + 4, in order.
                let m = core::array::from_fn(|j| {
                    let (lo, hi) = (mask(2 * j), mask(2 * j + 1));
                    // SAFETY: NEON is enabled at compile time.
                    unsafe { vuzp1q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi)) }
                });
                to_bools(narrow(m))
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: uint8x16_t, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { vst1q_u8(dst, bytes) }
            }
        }

        #[inline]
        pub(super) fn cmp<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: &[V::Scalar],
            out: &mut [MaybeUninit<bool>],
        ) {
            assert_eq!(a.len(), b.len(), "length mismatch");
            assert_eq!(a.len(), out.len(), "length mismatch");
            // SAFETY: NEON is enabled at compile time, `V` is a NEON register
            // type, and all three slices have the same length.
            unsafe { cmp_packed::<V, Op, _>(a, b, out) }
        }

        #[inline]
        pub(super) fn cmp_scalar<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: V::Scalar,
            out: &mut [MaybeUninit<bool>],
        ) {
            assert_eq!(a.len(), out.len(), "length mismatch");
            // SAFETY: NEON is enabled at compile time, `V` is a NEON register
            // type, and `a` and `out` have the same length.
            unsafe { cmp_packed::<V, Op, _>(a, Splat(V::splat(b)), out) }
        }
    }
}

cfg_wasm! {
    mod wasm {
        use core::arch::wasm32::{
            f32x4_eq, f32x4_ge, f32x4_gt, f32x4_le, f32x4_lt, f32x4_ne, f64x2_eq, f64x2_ge,
            f64x2_gt, f64x2_le, f64x2_lt, f64x2_ne, i8x16_narrow_i16x8, i16x8_narrow_i32x4,
            i32x4_shuffle, u8x16_splat, v128, v128_and, v128_store,
            i32x4_neg, i64x2_neg, u16x8_extend_low_u8x16, u16x8_splat, u32x4_extend_low_u16x8, u32x4_splat,
            u64x2_extend_low_u32x4,
        };
        use core::mem::MaybeUninit;

        use super::{CmpOp, Compare, Pack, Splat, cmp_packed};
        pub(super) use crate::simd::wasm::{f32x4::F32x4, f64x2::F64x2};

        /// `impl Compare` for a register: all-ones / zero lanes. Ordered
        /// (false if either side is NaN), except `!=`, which is true then.
        macro_rules! compare {
            ($V:ty, $load:ident; $($method:ident: $cmp:ident),* $(,)?) => {
                impl Compare for $V {
                    type Mask = v128;
                    $(
                        #[inline(always)]
                        fn $method(self, rhs: Self) -> v128 {
                            $cmp(self.raw(), rhs.raw())
                        }
                    )*

                    #[inline(always)]
                    unsafe fn load_mask(src: *const bool) -> v128 {
                        // SAFETY: guaranteed by the caller.
                        unsafe { $load(src.cast()) }
                    }
                }
            };
        }

        compare!(F32x4, mask32;
            lt: f32x4_lt, le: f32x4_le, gt: f32x4_gt, ge: f32x4_ge, eq: f32x4_eq, ne: f32x4_ne);
        compare!(F64x2, mask64;
            lt: f64x2_lt, le: f64x2_le, gt: f64x2_gt, ge: f64x2_ge, eq: f64x2_eq, ne: f64x2_ne);

        /// Widens four `bool` bytes, 0 or 1, to lanes; negated, 1 is all ones.
        ///
        /// # Safety
        ///
        /// `src` must be valid for four reads.
        #[inline(always)]
        unsafe fn mask32(src: *const u8) -> v128 {
            // SAFETY: guaranteed by the caller.
            let bytes = u32x4_splat(unsafe { src.cast::<u32>().read_unaligned() });
            i32x4_neg(u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(bytes)))
        }

        /// [`mask32`] for two `bool` bytes.
        ///
        /// # Safety
        ///
        /// `src` must be valid for two reads.
        #[inline(always)]
        unsafe fn mask64(src: *const u8) -> v128 {
            // SAFETY: guaranteed by the caller.
            let bytes = u16x8_splat(unsafe { src.cast::<u16>().read_unaligned() });
            let lanes = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(bytes));
            i64x2_neg(u64x2_extend_low_u32x4(lanes))
        }

        /// Narrows four registers of 32-bit lane masks to 16 `bool` bytes, in
        /// order: signed saturation keeps -1 as -1 (i32 -> i16 -> i8).
        #[inline(always)]
        fn narrow(m: [v128; 4]) -> v128 {
            let p = i8x16_narrow_i16x8(i16x8_narrow_i32x4(m[0], m[1]), i16x8_narrow_i32x4(m[2], m[3]));
            v128_and(p, u8x16_splat(1))
        }

        /// One 16-byte store of `bool`s per step.
        impl Pack for F32x4 {
            const STEP: usize = 16;
            type Bytes = v128;

            #[inline(always)]
            unsafe fn pack(mask: impl FnMut(usize) -> v128) -> v128 {
                narrow(core::array::from_fn(mask))
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: v128, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { v128_store(dst.cast(), bytes) }
            }
        }

        impl Pack for F64x2 {
            const STEP: usize = 16;
            type Bytes = v128;

            #[inline(always)]
            unsafe fn pack(mut mask: impl FnMut(usize) -> v128) -> v128 {
                // A 64-bit lane mask is two equal 32-bit halves: the even
                // halves of two registers make one register of 32-bit masks,
                // elements 4j .. 4j + 4 in order.
                narrow(core::array::from_fn(|j| {
                    let (lo, hi) = (mask(2 * j), mask(2 * j + 1));
                    i32x4_shuffle::<0, 2, 4, 6>(lo, hi)
                }))
            }

            #[inline(always)]
            unsafe fn store_bytes(bytes: v128, dst: *mut u8) {
                // SAFETY: guaranteed by the caller.
                unsafe { v128_store(dst.cast(), bytes) }
            }
        }

        #[inline]
        pub(super) fn cmp<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: &[V::Scalar],
            out: &mut [MaybeUninit<bool>],
        ) {
            assert_eq!(a.len(), b.len(), "length mismatch");
            assert_eq!(a.len(), out.len(), "length mismatch");
            // SAFETY: `simd128` is enabled at compile time, `V` is a wasm
            // register type, and all three slices have the same length.
            unsafe { cmp_packed::<V, Op, _>(a, b, out) }
        }

        #[inline]
        pub(super) fn cmp_scalar<V: Pack, Op: CmpOp>(
            a: &[V::Scalar],
            b: V::Scalar,
            out: &mut [MaybeUninit<bool>],
        ) {
            assert_eq!(a.len(), out.len(), "length mismatch");
            // SAFETY: `simd128` is enabled at compile time, `V` is a wasm
            // register type, and `a` and `out` have the same length.
            unsafe { cmp_packed::<V, Op, _>(a, Splat(V::splat(b)), out) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TestFloat;
    use std::vec::Vec;

    /// Covers empty, tail-only, one full step (16 or 32 elements), and
    /// several steps plus a tail.
    const MAX_LEN: usize = 100;

    /// Mixed values where `a[i] == b[i]` regularly, plus signed zeros,
    /// infinities, NaN and subnormals on either side.
    fn inputs<T: TestFloat>(len: usize) -> (Vec<T>, Vec<T>) {
        let a = (0..len).map(|i| match i % 9 {
            2 => T::SPECIAL[i % 8],
            _ => T::from_f64((i % 13) as f64 - 6.0),
        });
        let b = (0..len).map(|i| match i % 7 {
            3 => T::SPECIAL[(i / 7) % 8],
            _ => T::from_f64((i % 11) as f64 - 5.0),
        });
        (a.collect(), b.collect())
    }

    /// Runs `f` on an output of `len` elements inside a buffer of sentinels,
    /// checks every byte written is a valid `bool` and none past `len` was
    /// touched, then returns the result.
    fn run(len: usize, f: impl FnOnce(&mut [MaybeUninit<bool>])) -> Vec<bool> {
        const SENTINEL: u8 = 0xAA;
        let mut buf = std::vec![SENTINEL; len + 8];
        // SAFETY: `MaybeUninit<bool>` has the layout of `u8`, and `buf` holds
        // at least `len` bytes.
        let out = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(), len) };
        f(out);
        assert!(buf[..len].iter().all(|&b| b <= 1), "invalid bool byte");
        assert!(
            buf[len..].iter().all(|&b| b == SENTINEL),
            "wrote past {len}"
        );
        buf[..len].iter().map(|&b| b == 1).collect()
    }

    /// Runs the SIMD kernels directly, on every backend this CPU supports,
    /// whatever dispatch would pick: `(backend, result)` pairs.
    trait Simd: CmpElement {
        fn simd_cmp<Op: CmpOp>(a: &[Self], b: &[Self]) -> Vec<(&'static str, Vec<bool>)>;
        fn simd_cmp_scalar<Op: CmpOp>(a: &[Self], b: Self) -> Vec<(&'static str, Vec<bool>)>;
    }

    macro_rules! simd {
        ($($T:ty => $avx512:ident, $avx2:ident, $sse41:ident, $neon:ident, $wasm:ident);*) => {
            $(
                impl Simd for $T {
                    fn simd_cmp<Op: CmpOp>(a: &[Self], b: &[Self]) -> Vec<(&'static str, Vec<bool>)> {
                        #[allow(unused_mut, reason = "empty on some targets")]
                        let mut results = Vec::new();
                        cfg_x86!(if {
                            if crate::detect::has_sse41() {
                                // SAFETY: SSE4.1 checked just above.
                                let got = run(a.len(), |out| unsafe { x86::sse41_cmp::<x86::$sse41, Op>(a, b, out) });
                                results.push(("sse41", got));
                            }
                            if crate::detect::has_avx2_fma() {
                                // SAFETY: AVX2 + FMA checked just above.
                                let got = run(a.len(), |out| unsafe { x86::avx2_cmp::<x86::$avx2, Op>(a, b, out) });
                                results.push(("avx2", got));
                            }
                            if crate::detect::has_avx512f() {
                                // SAFETY: AVX-512F checked just above.
                                let got = run(a.len(), |out| unsafe { x86::avx512_cmp::<x86::$avx512, Op>(a, b, out) });
                                results.push(("avx512", got));
                            }
                        } else {});
                        cfg_neon!(if {
                            results.push(("neon", run(a.len(), |out| neon::cmp::<neon::$neon, Op>(a, b, out))));
                        } else {});
                        cfg_wasm!(if {
                            results.push(("wasm", run(a.len(), |out| wasm::cmp::<wasm::$wasm, Op>(a, b, out))));
                        } else {});
                        let _ = (a, b);
                        results
                    }

                    fn simd_cmp_scalar<Op: CmpOp>(a: &[Self], b: Self) -> Vec<(&'static str, Vec<bool>)> {
                        #[allow(unused_mut, reason = "empty on some targets")]
                        let mut results = Vec::new();
                        cfg_x86!(if {
                            if crate::detect::has_sse41() {
                                // SAFETY: SSE4.1 checked just above.
                                let got = run(a.len(), |out| unsafe { x86::sse41_cmp_scalar::<x86::$sse41, Op>(a, b, out) });
                                results.push(("sse41", got));
                            }
                            if crate::detect::has_avx2_fma() {
                                // SAFETY: AVX2 + FMA checked just above.
                                let got = run(a.len(), |out| unsafe { x86::avx2_cmp_scalar::<x86::$avx2, Op>(a, b, out) });
                                results.push(("avx2", got));
                            }
                            if crate::detect::has_avx512f() {
                                // SAFETY: AVX-512F checked just above.
                                let got = run(a.len(), |out| unsafe { x86::avx512_cmp_scalar::<x86::$avx512, Op>(a, b, out) });
                                results.push(("avx512", got));
                            }
                        } else {});
                        cfg_neon!(if {
                            results.push(("neon", run(a.len(), |out| neon::cmp_scalar::<neon::$neon, Op>(a, b, out))));
                        } else {});
                        cfg_wasm!(if {
                            results.push(("wasm", run(a.len(), |out| wasm::cmp_scalar::<wasm::$wasm, Op>(a, b, out))));
                        } else {});
                        let _ = (a, b);
                        results
                    }
                }
            )*
        };
    }

    simd!(f32 => F32x16, F32x8, F32x4, F32x4, F32x4; f64 => F64x8, F64x4, F64x2, F64x2, F64x2);

    fn check<Op: CmpOp, T: TestFloat + Simd>(name: &str) {
        let name = std::format!("{name} {}", T::NAME);
        for len in 0..=MAX_LEN {
            let (a, b) = inputs::<T>(len);
            let want: Vec<bool> = a.iter().zip(&b).map(|(&x, &y)| Op::apply(x, y)).collect();

            let got = run(len, |out| T::cmp_uninit::<Op>(&a, &b, out));
            assert_eq!(got, want, "{name}, len {len}");
            let got = run(len, |out| scalar_cmp::<Op, T>(&a, &b, out));
            assert_eq!(got, want, "{name} scalar, len {len}");
            for (backend, got) in T::simd_cmp::<Op>(&a, &b) {
                assert_eq!(got, want, "{name} {backend}, len {len}");
            }

            for &s in &T::SPECIAL {
                let want: Vec<bool> = a.iter().map(|&x| Op::apply(x, s)).collect();
                let got = run(len, |out| T::cmp_scalar_uninit::<Op>(&a, s, out));
                assert_eq!(got, want, "{name} vs {s:?}, len {len}");
                let got = run(len, |out| scalar_cmp_scalar::<Op, T>(&a, s, out));
                assert_eq!(got, want, "{name} scalar vs {s:?}, len {len}");
                for (backend, got) in T::simd_cmp_scalar::<Op>(&a, s) {
                    assert_eq!(got, want, "{name} {backend} vs {s:?}, len {len}");
                }
            }
        }
    }

    fn check_all<Op: CmpOp>(name: &str) {
        check::<Op, f32>(name);
        check::<Op, f64>(name);
    }

    #[test]
    fn lt_matches_scalar() {
        check_all::<LtOp>("lt");
    }

    #[test]
    fn le_matches_scalar() {
        check_all::<LeOp>("le");
    }

    #[test]
    fn gt_matches_scalar() {
        check_all::<GtOp>("gt");
    }

    #[test]
    fn ge_matches_scalar() {
        check_all::<GeOp>("ge");
    }

    #[test]
    fn eq_matches_scalar() {
        check_all::<EqOp>("eq");
    }

    #[test]
    fn ne_matches_scalar() {
        check_all::<NeOp>("ne");
    }

    /// NaN and signed-zero semantics, spelled out.
    #[test]
    fn nan_and_signed_zero() {
        let nan = f32::NAN;
        assert!(!LtOp::apply(nan, 1.0) && !GeOp::apply(nan, 1.0) && !EqOp::apply(nan, nan));
        assert!(NeOp::apply(nan, nan));
        assert!(EqOp::apply(0.0_f32, -0.0) && !LtOp::apply(-0.0_f32, 0.0));
        let nan = f64::NAN;
        assert!(!LtOp::apply(nan, 1.0) && !GeOp::apply(nan, 1.0) && !EqOp::apply(nan, nan));
        assert!(NeOp::apply(nan, nan));
        assert!(EqOp::apply(0.0_f64, -0.0) && !LtOp::apply(-0.0_f64, 0.0));
    }
}
