# simdly

[![Linux](https://github.com/mtantaoui/simdly/actions/workflows/linux.yml/badge.svg)](https://github.com/mtantaoui/simdly/actions/workflows/linux.yml)
[![macOS](https://github.com/mtantaoui/simdly/actions/workflows/macos.yml/badge.svg)](https://github.com/mtantaoui/simdly/actions/workflows/macos.yml)
[![Windows](https://github.com/mtantaoui/simdly/actions/workflows/windows.yml/badge.svg)](https://github.com/mtantaoui/simdly/actions/workflows/windows.yml)

SIMD implementations of mathematical functions, reductions and matrix
multiplication for Rust, with a documented worst-case error bound for every function.

simdly provides element-wise arithmetic, multiply-add (`axpy`, …), comparisons (like
NumPy's), selection by a mask, outer products, `abs`, `ceil`, `floor`, `trunc`, `round`, `round_ties_even`, `neg`, `recip`, `sign`, `clamp`, `fmod`, `remainder`, `sqrt`, `cbrt`, `exp`, `erf`, `gelu`, `ln`, `log1p`, `powf`, `powi`, `sigmoid`, `log_sigmoid`, `softplus`, `acos`, `asin`, `atan`, `atan2`, `hypot`, `hypot3`, `hypot4`, `sin`, `cos`, `sin_cos_into`, `tan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh` on `f32` and `f64` slices, reductions (`sum`, `dot`, norms, `min`, `argmin`, …) and matrix
products of row-major matrices, on every backend; see
[Supported operations](#supported-operations).

```rust
use simdly::SliceExt;

let a = vec![1.0_f32, 2.0, 3.0];
let b = vec![4.0_f32, 5.0, 6.0];
let c = a.add(&b);   // [5.0, 7.0, 9.0]
let m = a.less(&b);  // [true, true, true]

use simdly::SliceMath;

let d = a.sub(&b).abs();  // [3.0, 3.0, 3.0]
let e = a.sub_scalar(1.0); // [0.0, 1.0, 2.0]

use simdly::SliceReduce;

let s = a.sum();       // 6.0
let p = a.dot(&b);     // 32.0
let i = b.argmax();    // Some(2)

use simdly::SliceMatMul;

// A (1 × 3) · B (3 × 1), row-major.
let f = a.matmul(&b, 1, 3, 1); // [32.0]
```

## Supported operations

For `f32` and `f64`; ✅ marks a SIMD implementation. An operation without a SIMD
backend still works everywhere: it runs on the next one available (AVX2,
SSE4.1, then scalar).

| Operation                                      | AVX-512 | AVX2 | SSE4.1 | NEON | wasm | scalar |
|------------------------------------------------|---------|------|--------|------|------|--------|
| Arithmetic: `add` `sub` `mul` `div`, `_assign` | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| Arithmetic with a scalar: `add_scalar` … `div_scalar`, `_assign` | ✅ | ✅ | ✅     | ✅ | ✅   | ✅ |
| Comparisons: `less` … `not_equal`, `_scalar`, `_into` | ✅ | ✅ | ✅     | ✅   | ✅   | ✅     |
| Multiply-add: `axpy`, `axpby`, `mul_add`, `mul_add_assign`, `mul_add_scalar_assign` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Element-wise: `min_assign`, `max_assign`, `clamp_bounds_assign`, `select_assign` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Outer product: `outer`, `outer_into`           | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `abs`                                          | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `acos`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `asin`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `atan`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `atan2`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `cbrt`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `ceil`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `floor`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `trunc`, `round`, `round_ties_even`            | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `neg`, `recip`, `sign`, `clamp`                | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `fmod`, `remainder` (and `_scalar`)            | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `exp`                                          | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `erf`                                          | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `gelu`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `ln`                                           | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `log1p`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `powf`, `powf_scalar`, `powi`                  | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `sigmoid`                                      | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `log_sigmoid`                                  | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `softplus`                                     | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `sinh`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `cosh`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `tanh`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `asinh`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `acosh`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `atanh`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `hypot`                                        | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `hypot3`                                       | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `hypot4`                                       | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `sin`                                          | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `sin_cos_into`                                 | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `cos`                                          | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `tan`                                          | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| `sqrt`                                         | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| Sums: `sum`, `asum`, `dot`, `nrm2`             | ✅      | ✅   | ✅     | ✅   | ✅   | ✅     |
| Extremes: `min`, `max`, `amax`, `argmin`, `argmax` | ✅  | ✅   | ✅     | ✅   | ✅   | ✅     |
| Matrix product: `matmul`, `matmul_into`, `matmul_add_into` | ✅ | ✅ | ✅  | ✅   | ✅   | ✅     |
| `matrix`: `gemm`, `syrk_lower` (transposed, strided, scaled) | ✅ | ✅ | ✅ | ✅  | ✅   | ✅     |

The [book](book/) explains the maths behind each function and collects the
benchmarks (`mdbook serve book`).

## Supported targets

| Architecture | ISA             | `f32` lanes | `f64` lanes |
|--------------|-----------------|-------------|-------------|
| `x86_64`     | SSE4.1          | 4           | 2           |
| `x86_64`     | AVX2 + FMA      | 8           | 4           |
| `x86_64`     | AVX-512         | 16          | 8           |
| `aarch64`    | NEON            | 4           | 2           |
| `wasm32`     | SIMD (`simd128`) | 4          | 2           |
| any          | scalar fallback | 1           | 1           |

No flags are needed: on `x86_64` the fastest backend the CPU supports is
detected at runtime, and cross-compiling works as usual. On `aarch64` NEON is
always used. `simdly::backend()` reports the one in use.

WebAssembly has no runtime detection, and its SIMD is not enabled by
default: build with it (every major browser and runtime supports it), or
simdly runs its scalar fallback:

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
```

Without the `std` feature, runtime detection is unavailable and only
backends enabled at compile time are used, e.g. on `x86_64`:

```sh
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo build --release   # AVX2
RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release        # SSE4.1
```

## Cargo features

| Feature | Default | Enables                                         |
|---------|---------|-------------------------------------------------|
| `std`   | yes     | runtime CPU detection; implies `alloc`          |
| `alloc` | via `std` | `Vec`-returning slice APIs (`SliceExt::add`, …), matrix products (`SliceMatMul`, `matrix`) |
| `rayon` | no      | `ParSliceMath`, `ParSliceExt`, `ParSliceReduce`, `ParSliceMatMul`: `par_sin`, `par_add`, `par_sum`, `par_matmul`, … on several threads; implies `std` |

With `default-features = false` the crate is `no_std`.

With `rayon`, every math function, arithmetic operation, comparison and
reduction has a `par_` twin that splits long slices across rayon's threads (above
`PARALLEL_SIMD_THRESHOLD`, 262 144 elements, for math; twice that for
arithmetic, comparisons and reductions), with the same results bit for bit:

```rust
use simdly::{ParSliceExt, ParSliceMath};

let x: Vec<f32> = (0..4_000_000).map(|i| i as f32 * 1e-3).collect();
let s = x.par_sin();
let t = x.par_add(&s);
```

Matrix products have `par_matmul`, `par_matmul_into`, `par_matmul_add_into`,
`matrix::par_gemm` and `matrix::par_syrk_lower`, which share each packed block
of the right matrix between rayon's threads above `PARALLEL_MATMUL_THRESHOLD`
(128³ multiply-adds; half as many for matrix–vector products), again with the same results bit for bit.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.
