# Reductions: sums, norms and extremes

`SliceReduce` reduces a slice to one value, without allocating:

| Method             | Result                                    | Error                  | NaN elements | Same bits on every backend |
|--------------------|-------------------------------------------|------------------------|--------------|-----|
| `sum`              | \\(\sum x_i\\)                            | \\(d\,\varepsilon \sum \lvert x_i\rvert\\) | give NaN | yes |
| `asum`             | \\(\sum \lvert x_i\rvert\\)               | \\(d\,\varepsilon\\), relative | give NaN | yes |
| `dot`              | \\(\sum x_i y_i\\)                        | \\((d + 1)\,\varepsilon \sum \lvert x_i y_i\rvert\\) | give NaN | no |
| `nrm2`             | \\(\sqrt{\sum x_i^2}\\)                   | \\((d/2 + 2)\,\varepsilon\\), relative | give NaN, unless an element is infinite | no |
| `amax`             | \\(\max \lvert x_i\rvert\\)               | exact                  | give NaN     | yes |
| `min`, `max`       | the extreme element, or `None`            | exact                  | ignored      | yes |
| `argmin`, `argmax` | its index (the first one), or `None`      | exact                  | ignored      | yes |

\\(\varepsilon\\) is `T::EPSILON`, and \\(d\\) the number of additions an
element goes through ([below](#1-the-order-of-additions)). Every bound is
checked against a double-double reference on every backend. The `par_`
versions of `ParSliceReduce` give the same results as the single-threaded
ones, bit for bit. Implementation:
[`src/reduce`](https://github.com/mtantaoui/simdly/blob/main/src/reduce/mod.rs).

## 1. The order of additions

Floating-point addition is not associative, so the order of the additions
decides the last bits. Added one after the other, the elements go through up to
\\(n\\) roundings, and each addition waits for the one before. simdly adds in
this order instead:

1. The slice is cut into chunks of 16 384 elements.
2. In a chunk, element \\(i\\) goes to partial sum \\(i \bmod W\\).
3. Partial sum \\(i\\) is added to partial sum \\(i + W/2\\), and so on with
   half as many, down to one.
4. The chunks' sums are added in a tree: \\(m\\) chunks split at the largest
   power of two below \\(m\\), recursively.

An element goes through at most

\\[
d = \left\lceil \frac{\min(n, 16384)}{W} \right\rceil + \log_2 W + \left\lceil \log_2 \left\lceil \frac{n}{16384} \right\rceil \right\rceil
\\]

additions (and never more than \\(n\\)): 523 for a million `f64`, against a
million in a plain loop. `examples/reduce.rs` shows the difference.

## 2. The same bits everywhere

For `sum` and `asum`, \\(W\\) is fixed: 64 for `f32`, 32 for `f64`. AVX-512
holds the partial sums in 4 registers, AVX2 in 8, SSE4.1, NEON and wasm in 16,
and the scalar backend in 64 or 32 variables, but the additions are the same, and
IEEE 754 defines each one exactly. So are those of `par_sum`: its tasks are
subtrees of step 4.

`dot` and `nrm2` cannot promise that: AVX2, AVX-512 and NEON compute
\\(x_i y_i + s\\) with one rounding, the others with two. They use 8 registers on
every backend instead, enough to keep two multiply-add units busy.

## 3. `nrm2` without overflow

The squares overflow long before the norm does: \\((10^{200})^2\\) is infinite
in `f64`. They also underflow, and not always to zero: for
\\((3 \cdot 10^{-162}, 4 \cdot 10^{-162})\\), the sum of the squares is a
subnormal number with a few bits left, and its root is 0.6 % off.

`nrm2` first adds the squares as they are. The result \\(s\\) is good if

\\[
n \cdot \mathrm{MIN\\_POSITIVE} \le s < \infty
\\]

since the squares that underflow are then off by at most
\\(\varepsilon/2\\) of \\(s\\) in total. Otherwise it starts again with the
elements multiplied by a power of two, \\(2^{\pm 600}\\) in `f64` and
\\(2^{\pm 96}\\) in `f32`, which is exact, and divides the root by it. Only such
extreme slices, and all-zero ones, pay for two passes.

As for `hypot`, an infinite element gives \\(+\infty\\) even next to a NaN.

## 4. Extremes

The loops use the CPU's minimum instruction, which on x86 and wasm returns its
second operand if either is NaN. With the running minimum second, NaNs drop out.
Two questions are left, answered by a second pass only when they come up:

- the result is zero: is there a `-0.0`? It counts as smaller than `+0.0`;
- the minimum is \\(+\infty\\): is that an element, or were they all NaN?

`argmin` finds the minimum of each chunk, then looks for the first element
equal to the smallest one in the chunk it came from. `-0.0` and `+0.0` are equal
there, so the first zero wins.

`amax` is meant for tests such as `gradient.amax() < tolerance`, where ignoring a
NaN would report convergence. It checks every element for NaN, and is about 2.5
times slower than `max` for it.
