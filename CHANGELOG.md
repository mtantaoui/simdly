# Changelog

All notable changes to `simdly` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `SliceExt`, on every backend and without allocation unless noted:
  - multiply-add: `axpy`, `axpby`, `mul_add` (returns a `Vec`, with `alloc`),
    `mul_add_assign` and `mul_add_scalar_assign`, fused where the CPU can, with
    a documented error bound;
  - `min_assign` and `max_assign`, which ignore NaNs and order `-0 < +0`;
  - `clamp_bounds_assign`, with bounds for each element;
  - `select_assign`, which replaces the elements a mask selects;
  - the comparisons into a slice: `less_into`, `less_scalar_into`, …;
  - `outer` (returns a `Vec`, with `alloc`) and `outer_into`: the outer product
    of two vectors, with the same bits on every backend.
- `ParSliceExt`: their `par_` versions, with the same results bit for bit.
- `SliceMath::sin_cos_into`: `sin` and `cos` in one pass, into two slices, with
  the same bits as the two functions and 1.5–1.7× faster (AVX2); and
  `ParSliceMath::par_sin_cos_into`.
- `matrix` module (with `alloc`): matrix products on views, `MatRef` and
  `MatMut`, which can be transposed, strided, or blocks of larger matrices.
  - `gemm`: `C = α·A·B + β·C`;
  - `syrk_lower`: `C = α·Aᵀ·A + β·C` on the lower triangle, in about half the
    time of `gemm` for large matrices;
  - `par_gemm` and `par_syrk_lower` (`rayon` feature), with the same results
    bit for bit.

### Changed

- `SliceMatMul` is faster on small and medium products (AVX2): by 2–10 % from
  32 × 32 to 100 × 100, and by 5–30 % for most below. The results are the same.
- `ParSliceMatMul` runs matrix–vector products on several threads from half of
  `PARALLEL_MATMUL_THRESHOLD` on (a 1024 × 1024 matrix).

## [0.1.4] - 2026-12-26

### Added

- `SliceReduce`: reductions of `f32` and `f64` slices, without allocation, on
  every backend.
  - `sum`, `asum`, `dot` and `nrm2`, with documented error bounds. `sum` and
    `asum` give the same bits on every backend. `nrm2` does not overflow or
    underflow in between.
  - `min`, `max`, `argmin` and `argmax`, which ignore NaNs, and `amax`, the
    largest absolute value, which is NaN if any element is.
- `ParSliceReduce` (`rayon` feature): the same reductions on several threads
  (`par_sum`, …), bit-identical to the single-threaded ones.

## [0.1.3] - 2026-11-29

### Added

- `SliceMatMul`: matrix products of row-major `f32` and `f64` matrices in
  slices, `matmul` (returning a `Vec`), `matmul_into` (overwrites, never
  reads the output) and `matmul_add_into` (adds to it); needs `alloc`. Each
  element is within `k·ε·Σ|a·b|` of the exact sum, checked against a
  double-double reference on every backend. The BLIS algorithm written once
  over the register type, with an `MR × NR` register-tile kernel per
  backend (AVX2: 16 × 6 `f32`, 8 × 6 `f64`; AVX-512: 32 × 12, 16 × 12;
  NEON: 16 × 6, 8 × 6; SSE4.1 and wasm: 8 × 4, 4 × 4; scalar 4 × 4),
  packing into 64-byte-aligned blocks sized from the L2 and L3 caches
  (CPUID on `x86_64`, after the `gemm` crate's model; `kc` fixed at 512 so
  results do not depend on the caches), and shortcuts without packing for
  small products and for matrix–vector products. Single-threaded on a
  Core Ultra 7 155H (AVX2), within a few percent of faer 0.24 from 16³ to
  2048³ (about 133 `f32` / 64 `f64` GFLOP/s, 87 % of peak), 1.4–1.5×
  faster on matrix–vector products, 1.0× (`f32`) and 0.9× (`f64`) at 8³.
- `ParSliceMatMul` (`rayon` feature): `par_matmul`, `par_matmul_into`,
  `par_matmul_add_into`, above `PARALLEL_MATMUL_THRESHOLD` (128³
  multiply-adds), with the same results bit for bit as single-threaded.
  Each packed block of the right matrix is packed once and shared by the
  threads; one barrier per pass over `k`.
- `examples/matmul.rs`, `benches/matmul.rs` (against faer 0.24, a new
  dev-dependency), and a book page.

## [0.1.2] - 2026-11-15

### Added

- WebAssembly SIMD backend (`simd128`, 4 `f32` / 2 `f64` lanes): every math
  function, the arithmetic and the comparisons, used on `wasm32` when built
  with `-C target-feature=+simd128` (wasm has no runtime detection, and it
  is not enabled by default); `Backend::Wasm`. Same ≤ 1 ULP bounds, checked
  over every `f32` input under wasmtime. No fused multiply-add, as on
  SSE4.1. Under V8, 1.9× (`tanh`) to 5.9× (`exp`) faster than the plain
  `libm` loop on `f32`. CI runs the suite on `wasm32-wasip1` under
  wasmtime.
- SSE4.1 backend, for `x86_64` CPUs without AVX2 (4 `f32` / 2 `f64`
  lanes): every math function, the arithmetic and the comparisons, selected
  at run time after AVX-512 and AVX2 (or at compile time without `std`,
  e.g. `-C target-cpu=x86-64-v2`); `Backend::Sse41`. Same ≤ 1 ULP bounds,
  checked over every `f32` input. SSE has no fused multiply-add: `mul_add`
  rounds twice and exact products use Dekker's algorithm, as on the scalar
  backend. CI requires it on every `x86_64` job.
- `SliceMath::gelu` and `gelu_in_place`, `x·Φ(x) = (x/2)·(1 + erf(x/√2))`
  in one pass, ≤ 1 ULP on every backend, negative inputs included, where
  `1 + erf` cancels (measured 0.500 for `f32`, every input, and 0.838 for
  `f64`). fdlibm's `erf` rational functions regrouped in `x`, so that
  `x/√2` is never rounded, `erfc` through `e^(−x²/2)` with `x²` exact; for
  `f64` the last Horner steps compensated and everything after in two
  parts; `f32` runs in `f64`. `gelu(−∞) = −0`. `ParSliceMath::par_gelu` and
  `par_gelu_in_place`.
- `SliceExt` arithmetic with a scalar right operand: `add_scalar`,
  `sub_scalar`, `mul_scalar`, `div_scalar` (returning a `Vec`, with `alloc`)
  and their in-place `_scalar_assign` variants, bit for bit equal to the
  scalar loop; AVX-512, AVX2, NEON and scalar backends. `ParSliceExt` gets
  their `par_` versions.
- `SliceMath::log1p` and `log1p_in_place`, `ln(1 + x)` accurate where
  `1 + x` rounds, ≤ 1 ULP on every backend (measured 0.835 for `f32`, every
  input, and 0.844 for `f64`): fdlibm's approach on `ln`'s reduction and
  series, `1 + x` formed exactly. `ParSliceMath::par_log1p` and
  `par_log1p_in_place`.
- `SliceMath::fmod` (Rust's `%`, C's `fmod`: exact, the sign of `x`) and
  `remainder` (Python's and PyTorch's `%`, burn's: the sign of `y`), each
  element-wise and with one divisor (`_scalar`), `_in_place` and
  `ParSliceMath` `par_` variants: bit for bit `%` and burn's
  `remainder_float`, on every backend. `fmod` is exact long division in
  SIMD lanes, `p − 2` bits of the exponent gap per pass.
- `SliceMath::trunc`, `round` (halves away from zero) and `round_ties_even`
  (halves to even, burn's `round`), exact and bit for bit `std`'s on every
  `f32` and backend: one instruction on AVX2, AVX-512 and NEON, float
  arithmetic on the scalar backend.
- `SliceMath::neg`, `recip`, `sign` (`−1`, `0` or `1`, with `0` for `±0`
  and NaN, as burn's) and `clamp(min, max)` (as `f32::clamp`, panicking on
  `min > max` or a NaN bound once per slice), each with `_in_place` and
  `ParSliceMath` `par_` variants, like the roundings.
- `SliceMath::powf` (element-wise exponents), `powf_scalar` (one exponent)
  and `powi` (an `i32` exponent), with `_in_place` variants, ≤ 1 ULP on
  every backend, overflow and subnormal results included (measured 0.804
  for `f32` and 0.797 for `f64`, 30 million pairs each): `e^(y·ln x)` with
  `ln x` in two parts to about twice the precision, no tables; C99's
  special cases, as `f64::powf`. `powi` takes binary powering in two-part
  arithmetic for `|n| ≤ 8` and `n` exact past 2²⁴ otherwise, where
  `f32::powi` loses about `log₂|n|` ULPs. `ParSliceMath::par_powf`,
  `par_powf_scalar`, `par_powi` and their `_in_place` variants.
- `SliceMath::erf` and `erf_in_place`, the error function, ≤ 1 ULP on
  every backend, subnormal results included (measured 0.896 for `f32`,
  every input, and 0.867 for `f64`): fdlibm's rational approximations,
  `erfc`'s exponent formed exactly for one `exp_parts`, and below 0.40625
  `x·(2/√π)` exact with only the small term rounding. `ParSliceMath::par_erf`
  and `par_erf_in_place`. `libm` is a new dev-dependency, as `erf`'s scalar
  benchmark baseline and `f32` test reference.
- `SliceMath::tanh` and `tanh_in_place`, ≤ 1 ULP on every backend
  (measured 0.684 for `f32`, every input, and 0.689 for `f64`):
  `(E − 1/E)/(E + 1/E)` on `sinh` and `cosh`'s exponential parts, `sinh`'s
  series as the numerator below 0.5, one division and one correction step.
  `ParSliceMath::par_tanh` and `par_tanh_in_place`.
- `SliceMath::asinh`, `acosh` and their `_in_place` variants, ≤ 1 ULP on
  every backend (measured 0.846 and 0.841 for `f32`, every input, and
  0.858 and 0.851 for `f64`): `ln(1 + p)` with `p = t + (√(1 + t²) − 1)`
  and `t + √(t² + 2t)`, `t = x − 1`, formed to twice the precision; `ln(2t)`
  above 2²⁰ (`f32`) and 2⁴⁰ (`f64`), so `t²` never overflows.
  `ParSliceMath::par_asinh`, `par_acosh` and their `_in_place` variants.
- `SliceMath::atanh` and `atanh_in_place`, ≤ 1 ULP on every backend
  (measured 0.853 for `f32`, every input, and 0.845 for `f64`):
  `½·ln(1 + q)` with `q = 2t/(1 − t)` formed to twice the precision, then
  `log1p`'s reduction and series. `ParSliceMath::par_atanh` and
  `par_atanh_in_place`.
- `SliceMath::sinh`, `cosh` and their `_in_place` variants, ≤ 1 ULP on
  every backend (measured 0.711 for `f32`, every input, and 0.728 for
  `f64`): `(eᵃ ± e⁻ᵃ)/2` from `exp_parts`, the reciprocal corrected and the
  sum formed exactly, scaled last so results stay finite past `eˣ`'s
  overflow; `sinh` takes its Taylor series below 0.5.
  `ParSliceMath::par_sinh`, `par_cosh` and their `_in_place` variants.
- `SliceMath::softplus` and `softplus_in_place`, `ln(1 + eˣ)`, and
  `log_sigmoid` and `log_sigmoid_in_place`, `ln σ(x) = −softplus(−x)`, ≤ 1
  ULP on every backend, without overflow or cancellation (measured 0.867
  for `f32`, every input, and 0.838 for `f64`): `1 + eˣ = 2^K·w` with
  `eˣ` from `exp_parts` and `w` formed exactly, then `ln`'s reduction and
  series. `ParSliceMath::par_softplus`, `par_softplus_in_place`,
  `par_log_sigmoid` and `par_log_sigmoid_in_place`.
- `SliceMath::sigmoid` and `sigmoid_in_place`, the logistic function
  `1/(1 + e⁻ˣ)`, ≤ 1 ULP on every backend, subnormal results included
  (measured 0.782 for `f32`, every input, and 0.801 for `f64`): `e^−|x|`
  and `1 + e^−|x|` to a few extra bits, one division and one correction
  step. `ParSliceMath::par_sigmoid` and `par_sigmoid_in_place`.
- Internal: `exp_parts`, `eˣ` before scaling as a two-float sum, which `exp`
  shares (its results are unchanged).
- Slice drivers `binary_scalar_uninit` and `binary_scalar_in_place`: a binary
  operation with one register as its right operand.

## [0.1.1] - 2026-11-02

### Added

- `rayon` feature: `ParSliceMath`, every `SliceMath` function on several
  threads (`par_sin`, `par_hypot_in_place`, …). Slices longer than
  `PARALLEL_SIMD_THRESHOLD` (262 144 elements) are split into chunks of
  16 384 and run in rayon's pool, with the same results bit for bit;
  shorter ones run on the calling thread.
- `ParSliceExt` (feature `rayon`): every `SliceExt` operation on several
  threads (`par_add`, `par_mul_assign`, `par_less`, `par_equal_scalar`, …),
  from twice `PARALLEL_SIMD_THRESHOLD` (524 288 elements) on: they do less
  work per element than the math functions.

## [0.1.0] - 2026-10-30

First release.

### Added

- Crate scaffolding: backend selection macros, module layout for the
  register layer (`simd`), math functions (`math`) and arithmetic (`ops`).
- `SimdVector` register trait, the AVX2 `F32x8` and `F64x4`, the AVX-512
  `F32x16` and `F64x8` and the NEON `F32x4` and `F64x2` register types.
- Runtime backend detection on `x86_64` with `std`: no `RUSTFLAGS` needed.
- `dispatch!`: calls the fastest available backend.
- Slice drivers (`unary`, `binary` and their in-place variants): full
  registers plus one masked tail, generic over `SimdVector`.
- `simdly::backend()` and `Backend`: report the backend in use.
- `SliceExt` for `[f32]` and `[f64]`: element-wise `add`, `sub`, `mul`, `div` (returning
  a `Vec`, with `alloc`) and their in-place `_assign` variants; AVX-512,
  AVX2, NEON and scalar backends.
- `SliceExt` comparisons for `[f32]` and `[f64]`, like NumPy's: `less`, `less_equal`,
  `greater`, `greater_equal`, `equal`, `not_equal` and their `_scalar`
  variants, returning `Vec<bool>` (`alloc`); AVX-512, AVX2, NEON and scalar
  backends.
- `SliceMath` for `[f32]` and `[f64]`, starting with `abs` (returning a
  `Vec`, with `alloc`) and `abs_in_place`; AVX-512, AVX2, NEON and scalar
  backends.
- `SliceMath::acos` and `acos_in_place`, ≤ 1 ULP (musl's algorithm), on
  every backend: written once over a `Float` lane trait.
- `SliceMath::asin` and `asin_in_place`, ≤ 1 ULP, on every backend; one
  formula for `|x| ≥ 0.5`, more accurate than musl's `f64` one.
- `SliceMath::atan` and `atan_in_place`, ≤ 1 ULP, on every backend; musl's
  five reductions as one, `(p·a − q)/(p + q·a)`, with one division.
- `SliceMath::atan2` and `atan2_in_place`, ≤ 1 ULP on every backend, with
  C99's signed zeros and infinities: no rounded `y/x` (exact remainder) and
  `π − atan` folded into the constants. `Float::residual` (exact `c − a·b`)
  and `Float::is_sign_negative`.
- `SliceMath::cbrt` and `cbrt_in_place`, ≤ 1 ULP (0.667) on every backend:
  exact reduction with `Float::frexp` / `Float::ldexp`, a polynomial guess
  and musl's final step.
- `SliceMath::exp` and `exp_in_place`, ≤ 1 ULP (0.91 `f32`, 0.84 `f64`) on
  every backend, subnormal results included: fdlibm's algorithm with `f32`
  kept in `f32`, and `2^k` applied in two normal factors.
- `SliceMath::hypot(&y)` and `hypot_in_place`, ≤ 1 ULP on every backend
  without overflow or underflow in between: exact squares (as musl's `hypot`)
  and one Newton step on the square root.
- `SliceMath::hypot3(&y, &z)` and `hypot3_in_place`, √(x² + y² + z²)
  without overflow or underflow in between: 0.500 ULP for normal results
  (the squares summed exactly), 0.75 for subnormal ones.
- `SliceMath::hypot4(&y, &z, &w)` and `hypot4_in_place`, the same for four
  inputs: one kernel for `N` squares, and `N`-input slice drivers.
- `SliceMath::ln` and `ln_in_place`, ≤ 1 ULP (0.835 `f32`, 0.823 `f64`) on
  every backend, subnormal inputs included: fdlibm's algorithm, `f32` kept
  in `f32`.
- `SliceMath::cos` and `cos_in_place`, ≤ 1 ULP (0.501 `f32`, 0.730 `f64`)
  on every backend for every finite input: `sin`'s code with the quadrant
  shifted by one.
- `SliceMath::tan` and `tan_in_place`, ≤ 1 ULP (0.797 `f32`, 0.802 `f64`)
  on every backend for every finite input: musl's `k_tanf` / `k_tan`, one
  division per lane, only in registers that need it.
- `sin`, `cos`, `tan`: large arguments reduced in vector arithmetic,
  `f32` up to `f32::MAX` (`M·A mod 4`) and `f64` up to `2^33`
  (double-double); a faster scalar Payne–Hanek above. Faster than `std`
  in every argument range.
- `SliceMath::sin` and `sin_in_place`, ≤ 1 ULP (0.501 `f32`, 0.774 `f64`)
  on every backend for every finite input: musl's kernels and reduction,
  `f32` computed in `f64` (`Float::via_f64`), huge arguments reduced exactly
  (Payne–Hanek) only in registers that hold one (`Float::any`,
  `Float::map_lanes`).
- `SliceMath::ceil` and `ceil_in_place`, exact on every backend (one
  rounding instruction; `−⌊−x⌋` on scalar).
- `SliceMath::floor` and `floor_in_place`, exact on every backend (one
  rounding instruction; float arithmetic on scalar); `Float` now requires
  `Floor`.
- `SliceMath::sqrt` and `sqrt_in_place`, correctly rounded on every backend;
  without `std`, the scalar fallback computes it exactly with integers.

[Unreleased]: https://github.com/mtantaoui/simdly/compare/v0.1.4...HEAD
[0.1.4]: https://github.com/mtantaoui/simdly/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/mtantaoui/simdly/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/mtantaoui/simdly/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/mtantaoui/simdly/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mtantaoui/simdly/releases/tag/v0.1.0
