# Summary

[Introduction](./introduction.md)

# Design

- [How simdly works](./design.md)
- [Accuracy and ULPs](./accuracy.md)
- [Parallelism](./parallel.md)

# Functions

- [Arc cosine `acos`](./functions/acos.md)
- [Arc sine `asin`](./functions/asin.md)
- [Arc tangent `atan`](./functions/atan.md)
- [Two-argument arc tangent `atan2`](./functions/atan2.md)
- [Cube root `cbrt`](./functions/cbrt.md)
- [Ceiling `ceil`](./functions/ceil.md)
- [Cosine `cos`](./functions/cos.md)
- [Exponential `exp`](./functions/exp.md)
- [Error function `erf`](./functions/erf.md)
- [Activation `gelu`](./functions/gelu.md)
- [Powers `powf` and `powi`](./functions/pow.md)
- [Floor `floor`](./functions/floor.md)
- [Rounding, sign and clamping](./functions/rounding.md)
- [Remainders `fmod` and `remainder`](./functions/fmod.md)
- [Hypotenuse `hypot`](./functions/hypot.md)
- [Three-dimensional hypotenuse `hypot3`](./functions/hypot3.md)
- [Four-dimensional hypotenuse `hypot4`](./functions/hypot4.md)
- [Natural logarithm `ln`](./functions/ln.md)
- [Logarithm of one plus `log1p`](./functions/log1p.md)
- [Multiply-add, bounds and masks](./functions/updates.md)
- [Matrix product `matmul`](./functions/matmul.md)
- [Matrix products on views: `gemm` and `syrk_lower`](./functions/matrix.md)
- [Outer product `outer`](./functions/outer.md)
- [Reductions: sums, norms and extremes](./functions/reductions.md)
- [Logistic function `sigmoid`](./functions/sigmoid.md)
- [`softplus` and `log_sigmoid`](./functions/softplus.md)
- [Hyperbolic functions `sinh`, `cosh` and `tanh`](./functions/hyperbolic.md)
- [Inverse hyperbolic functions `asinh`, `acosh` and `atanh`](./functions/inverse-hyperbolic.md)
- [Sine `sin`](./functions/sin.md)
- [Tangent `tan`](./functions/tan.md)

# Benchmarks

- [Methodology](./benchmarks/README.md)
- [AVX2](./benchmarks/avx2.md)
- [AVX-512](./benchmarks/avx512.md)
- [SSE4.1](./benchmarks/sse41.md)
- [NEON](./benchmarks/neon.md)
- [wasm](./benchmarks/wasm.md)
