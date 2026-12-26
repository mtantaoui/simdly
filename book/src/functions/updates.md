# Multiply-add, bounds and masks

The operations of `SliceExt` that combine several slices, the building blocks of
optimizers and iterative solvers. All work in place, except `mul_add`, which
returns a `Vec`:

| Method                               | `self[i]` becomes                                  |
|--------------------------------------|----------------------------------------------------|
| `y.axpy(a, &x)`                      | `y + a·x`                                          |
| `y.axpby(a, &x, b)`                  | `a·x + b·y`                                        |
| `x.mul_add(&b, &c)`, `_assign`       | `x·b + c`                                          |
| `x.mul_add_scalar_assign(a, b)`      | `a·x + b`                                          |
| `x.min_assign(&y)`, `x.max_assign(&y)` | the smaller or larger of `x` and `y`             |
| `x.clamp_bounds_assign(&lo, &hi)`    | `x`, clamped to `[lo[i], hi[i]]`                   |
| `x.select_assign(&mask, &y)`         | `y` where `mask[i]`, else `x`                      |

The masks come from the comparisons, which can write into a slice too
(`less_into`, `equal_scalar_into`, …), so a loop of these methods never
allocates. Implementation:
[`src/ops/update.rs`](https://github.com/mtantaoui/simdly/blob/main/src/ops/update.rs).

## The error of a multiply-add

AVX2, AVX-512 and NEON compute \\(pq + r\\) with one rounding; SSE4.1, wasm
and the scalar backend round the product, then the sum. The last bits can
therefore differ between backends. On all of them, an element
\\(pq + rs\\) is within

\\[
\varepsilon \left( \lvert pq \rvert + \lvert rs \rvert \right)
\\]

of the exact value, to first order in \\(\varepsilon\\) (`T::EPSILON`) and
barring underflow: each product contributes at most half an
\\(\varepsilon\\) of itself, and the sum half an \\(\varepsilon\\) of the
total.

This is not a bound in ULPs of the result, and there is none. If the terms
cancel, as in \\(1.1 \cdot 1.1 - 1.21\\), what is left can be mostly the
rounding error of the product. The tests include such cases.

## Exact operations

The others round nothing and give the same values on every backend.

- **`min_assign`, `max_assign`** ignore a NaN, and order \\(-0 < +0\\), so
  swapping the operands gives the same result. The CPUs' minimum
  instructions promise neither: on x86 they return the second operand for a NaN
  and for two zeros. simdly takes the minimum in both orders and ORs the bits:
  the same number, or \\(-0\\) if either zero is. NaNs are then replaced.
  This costs a little: a plain loop with `f32::min`, which does not order the
  zeros, is about 10 % faster on AVX2.
- **`clamp_bounds_assign`** compares with the lower bound, then the upper one.
  A comparison with NaN is false, so NaN elements stay, and a NaN bound is no
  bound.
- **`select_assign`** widens the mask's bytes to the lanes, and moves whole
  elements, NaNs' payloads included.
