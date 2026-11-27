//! `f32` and `f64` as one-lane "registers", so register-generic code (the
//! matrix multiplication kernel) also serves the scalar backend.
//!
//! Every target supports these, so the `unsafe` constructors have no ISA
//! requirement; loads and stores only need valid pointers.

use super::SimdVector;

macro_rules! scalar_vector {
    ($($T:ty),*) => {
        $(
            impl SimdVector for $T {
                type Scalar = $T;
                const LANES: usize = 1;

                #[inline(always)]
                unsafe fn splat(x: $T) -> $T {
                    x
                }

                #[inline(always)]
                unsafe fn zero() -> $T {
                    0.0
                }

                #[inline(always)]
                unsafe fn load(ptr: *const $T) -> $T {
                    // SAFETY: the caller guarantees `ptr` is valid for one read.
                    unsafe { ptr.read_unaligned() }
                }

                /// `n < 1`: nothing is read.
                #[inline(always)]
                unsafe fn load_partial(_: *const $T, n: usize) -> $T {
                    debug_assert_eq!(n, 0);
                    0.0
                }

                #[inline(always)]
                unsafe fn store(self, ptr: *mut $T) {
                    // SAFETY: the caller guarantees `ptr` is valid for one write.
                    unsafe { ptr.write_unaligned(self) }
                }

                /// `n < 1`: nothing is written.
                #[inline(always)]
                unsafe fn store_partial(self, _: *mut $T, n: usize) {
                    debug_assert_eq!(n, 0);
                }
            }
        )*
    };
}

scalar_vector!(f32, f64);
