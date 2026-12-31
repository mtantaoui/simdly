//! # simdly
//!
//! Element-wise maths, reductions and matrix products on `f32` and `f64` slices with SIMD
//! instructions, and a documented worst-case error for every function.
//!
//! ## Example
//!
// The example needs `alloc` (`Vec` results); without it, it is not run.
#![cfg_attr(feature = "alloc", doc = "```")]
#![cfg_attr(not(feature = "alloc"), doc = "```ignore")]
//! use simdly::{SliceExt, SliceMath};
//!
//! let x = [0.0_f32, 0.5, 1.0, 2.0];
//!
//! let y = x.sin();                   // a new Vec<f32>
//! let z = x.add(&y);                 // element-wise x + sin(x)
//! let small = z.less_scalar(1.0);    // Vec<bool>
//! assert_eq!(small, [true, true, false, false]);
//!
//! let mut w = x;
//! w.exp_in_place();                  // in place: no allocation, no `alloc`
//! ```
//!
//! Arithmetic and comparisons are in [`SliceExt`], the math functions in
//! [`SliceMath`]. Each function returns a new `Vec` (with the `alloc`
//! feature, on by default) and has an in-place variant (`_assign` for
//! arithmetic, `_in_place` for math). Matrix products of row-major matrices
//! are in [`SliceMatMul`], and of transposed, strided or scaled ones in
//! [`matrix`] (both with `alloc`). Reductions to one value, such as sums
//! and minima, are in [`SliceReduce`].
//!
//! ## Functions
//!
//! | Category                     | Functions                                                                 |
//! |------------------------------|---------------------------------------------------------------------------|
//! | Arithmetic                   | `add` `sub` `mul` `div`, and with one value: `add_scalar` …               |
//! | Multiply-add                 | `axpy` `axpby` `mul_add` `mul_add_assign` `mul_add_scalar_assign`         |
//! | Element-wise minimum, …      | `min_assign` `max_assign` `clamp_bounds_assign` `select_assign`           |
//! | Comparisons                  | `less` `less_equal` `greater` `greater_equal` `equal` `not_equal`, `_scalar`, `_into` |
//! | Rounding and sign            | `abs` `ceil` `floor` `trunc` `round` `round_ties_even` `neg` `sign` `clamp` |
//! | Powers and roots             | `sqrt` `cbrt` `recip` `powf` `powf_scalar` `powi`                         |
//! | Norms                        | `hypot` `hypot3` `hypot4`                                                 |
//! | Exponential and logarithms   | `exp` `ln` `log1p`                                                        |
//! | Trigonometric                | `sin` `cos` `sin_cos_into` `tan` `asin` `acos` `atan` `atan2`             |
//! | Hyperbolic                   | `sinh` `cosh` `tanh` `asinh` `acosh` `atanh`                              |
//! | Remainders                   | `fmod` `remainder`, and with one divisor: `fmod_scalar` `remainder_scalar` |
//! | Special and activation       | `erf` `gelu` `sigmoid` `log_sigmoid` `softplus`                           |
//! | Reductions                   | `sum` `asum` `dot` `nrm2` `amax` `min` `max` `argmin` `argmax` ([`SliceReduce`]) |
//! | Matrix product               | `matmul` `matmul_into` `matmul_add_into` ([`SliceMatMul`])                 |
//! | Outer product                | `outer` `outer_into` ([`SliceExt`])                                        |
//! | Matrix product, any layout   | `gemm` `syrk_lower` ([`matrix`])                                           |
//!
//! Each function's page in [`SliceMath`] gives its error bound and special
//! values, as do [`SliceReduce`]'s; [`SliceMatMul`] and [`matrix`] give the
//! matrix products'.
//!
//! ## Backends
//!
//! | Architecture | ISA             | `f32` lanes | `f64` lanes |
//! |--------------|-----------------|-------------|-------------|
//! | `x86_64`     | SSE4.1          | 4           | 2           |
//! | `x86_64`     | AVX2 + FMA      | 8           | 4           |
//! | `x86_64`     | AVX-512         | 16          | 8           |
//! | `aarch64`    | NEON            | 4           | 2           |
//! | `wasm32`     | SIMD (`simd128`) | 4          | 2           |
//! | any          | scalar fallback | 1           | 1           |
//!
//! On `x86_64` the fastest backend the CPU supports is detected at runtime, so
//! no flags are needed. On `aarch64` NEON is always used. On `wasm32`, SIMD
//! is used when enabled at compile time (`-C target-feature=+simd128`; it is
//! not by default). [`backend()`] reports the one in use. Without `std`, only
//! backends enabled at compile time (`-C target-feature=+avx2,+fma`, or
//! `+sse4.1`) are used.
//!
//! ## Cargo features
//!
//! - `std` *(default)* — runtime CPU detection; implies `alloc`.
//! - `alloc` — `Vec`-returning slice APIs ([`SliceExt`]'s `add`, …),
//!   [`SliceMatMul`] and [`matrix`].
//! - `rayon` — [`ParSliceMath`], [`ParSliceExt`], [`ParSliceReduce`] and
//!   [`ParSliceMatMul`]: the math functions, arithmetic, comparisons,
//!   reductions and matrix products on several threads (`par_sin`, `par_add`,
//!   `par_sum`, `par_matmul`, …) for long slices and large matrices, and
//!   `par_gemm` and `par_syrk_lower` in [`matrix`]; implies `std`.
//!
//! Without default features the crate is `no_std`.
//!
// Without `rayon` the parallel traits are not compiled: their links above
// point to docs.rs, which documents every feature.
#![cfg_attr(
    not(feature = "rayon"),
    doc = "[`ParSliceMath`]: https://docs.rs/simdly/latest/simdly/trait.ParSliceMath.html",
    doc = "[`ParSliceExt`]: https://docs.rs/simdly/latest/simdly/trait.ParSliceExt.html",
    doc = "[`ParSliceReduce`]: https://docs.rs/simdly/latest/simdly/trait.ParSliceReduce.html",
    doc = "[`ParSliceMatMul`]: https://docs.rs/simdly/latest/simdly/trait.ParSliceMatMul.html"
)]
#![cfg_attr(
    not(feature = "alloc"),
    doc = "[`SliceMatMul`]: https://docs.rs/simdly/latest/simdly/trait.SliceMatMul.html",
    doc = "[`matrix`]: https://docs.rs/simdly/latest/simdly/matrix/index.html"
)]
#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

// Must come first: the backend-selection macros are textually scoped.
#[macro_use]
mod macros;

mod detect;
mod math;
#[cfg(feature = "alloc")]
mod matmul;
#[cfg(feature = "alloc")]
pub mod matrix;
mod ops;
mod reduce;

pub use detect::{Backend, backend};
pub use math::SliceMath;
#[cfg(feature = "rayon")]
pub use math::par::ParSliceMath;
#[cfg(feature = "alloc")]
pub use matmul::SliceMatMul;
#[cfg(feature = "rayon")]
pub use matmul::par::{PARALLEL_MATMUL_THRESHOLD, ParSliceMatMul};
pub use ops::SliceExt;
#[cfg(feature = "rayon")]
pub use ops::par::ParSliceExt;
pub use reduce::SliceReduce;
#[cfg(feature = "rayon")]
pub use reduce::par::ParSliceReduce;

/// Length above which [`ParSliceMath`] splits a slice across threads (1 MiB
/// of `f32`). Up to it, the `par_` functions run on the calling thread.
#[cfg(feature = "rayon")]
pub const PARALLEL_SIMD_THRESHOLD: usize = 262_144;

/// Length above which [`ParSliceExt`] splits a slice: twice
/// [`PARALLEL_SIMD_THRESHOLD`], as arithmetic and comparisons do less work
/// per element than the math functions.
#[cfg(feature = "rayon")]
pub(crate) const PARALLEL_EXT_THRESHOLD: usize = 2 * PARALLEL_SIMD_THRESHOLD;

/// Elements per rayon task (64 KiB of `f32`): a multiple of every register
/// width, so only the last chunk has a masked tail. Reductions cut slices the
/// same way on one thread, so changing it changes the results of `sum` and
/// `dot`.
pub(crate) const PARALLEL_CHUNK_SIZE: usize = 16_384;

mod simd;

#[cfg(test)]
mod testing;
