# Matrix products on views: `gemm` and `syrk_lower`

The module `simdly::matrix` has the general matrix product and the symmetric
one, with the scaling BLAS gives them:

\\[
\texttt{gemm:}\quad C \leftarrow \alpha\, A B + \beta\, C,
\qquad\qquad
\texttt{syrk\\_lower:}\quad C \leftarrow \alpha\, A^T A + \beta\, C
\ \text{ on and below the diagonal.}
\\]

[`SliceMatMul`](./matmul.md) multiplies whole row-major matrices. These
functions take *views* instead: a slice, a shape, and the distances between
rows and between columns.

```rust
use simdly::matrix::{MatMut, MatRef, gemm, syrk_lower};

// X: 3 observations (rows) of 2 variables.
let x = [1.0_f64, 2.0,
         3.0, 4.0,
         5.0, 6.0];
let x = MatRef::row_major(&x, 3, 2);

// The products of the variables, averaged: C = Xᵀ · X / 4.
let mut c = [0.0; 4];
gemm(0.25, x.t(), x, 0.0, MatMut::row_major(&mut c, 2, 2));
assert_eq!(c, [8.75, 11.0, 11.0, 14.0]);

// C is symmetric: compute half of it.
let mut c = [0.0; 4];
syrk_lower(0.25, x, 0.0, MatMut::row_major(&mut c, 2, 2));
assert_eq!(c, [8.75, 0.0, 11.0, 14.0]);
```

With the `rayon` feature, `par_gemm` and `par_syrk_lower` do the same on
several threads, with the same results bit for bit. Implementation:
[`src/matrix.rs`](https://github.com/mtantaoui/simdly/blob/main/src/matrix.rs)
and [`src/matmul/`](https://github.com/mtantaoui/simdly/blob/main/src/matmul/).

## 1. Views

Element \\((i, j)\\) of a view is at index \\(i \cdot rs + j \cdot cs\\) of its
slice, for a row stride \\(rs\\) and a column stride \\(cs\\):

| View                         | \\(rs\\)          | \\(cs\\)          |
|------------------------------|--------------------|--------------------|
| `row_major(data, rows, cols)` | `cols`            | 1                  |
| `col_major(data, rows, cols)` | 1                 | `rows`             |
| `a.t()`, the transpose       | \\(cs\\) of `a`   | \\(rs\\) of `a`   |
| `a.block(i, j, rows, cols)`  | \\(rs\\) of `a`   | \\(cs\\) of `a`   |

None of them copies anything. The bounds are checked once, when the view is
made: the last element must be inside the slice, and every other one then is.

A `MatMut` must also have distinct elements, or two threads could write the
same one. `MatMut::new` therefore asks that each row end before the next one
starts, \\(rs > (\text{cols} - 1) \cdot cs\\), or each column,
\\(cs > (\text{rows} - 1) \cdot rs\\), with no stride of 0. A `MatRef` may
repeat elements: a row stride of 0 gives a matrix whose rows are all the same.

## 2. Accuracy

Without overflow or underflow, each element is within

\\[
(k + 1) \cdot \varepsilon \cdot
\Bigl( \lvert \beta\, c_{ij} \rvert + \sum_p \lvert \alpha\, a_{ip}\, b_{pj} \rvert \Bigr)
\\]

of the exact value, \\(\varepsilon\\) being `f32::EPSILON` or `f64::EPSILON` and
\\(k\\) the number of terms. To see where it comes from, count the roundings a
term goes through, each of at most \\(\varepsilon / 2\\): one for the product
\\(\alpha\, b_{pj}\\), one for the product with \\(a_{ip}\\) (none if the
multiply-add is fused), at most \\(k - 1\\) for the sum, and one to add it to
\\(\beta\, c_{ij}\\): at most \\(k + 2 \le 2(k + 1)\\). The term
\\(\beta\, c_{ij}\\) goes through one for its own product and at most \\(k\\)
additions, as the matrix–vector shortcut adds each product straight to it.

The tests check the bound on every backend, for every combination of layouts of
the three matrices.

The values 0 are special, as in BLAS:

- \\(\beta = 0\\) does not read \\(C\\): a NaN already there does not survive;
- \\(\alpha = 0\\) does not read \\(A\\) and \\(B\\): a NaN there does not
  reach \\(C\\).

## 3. The algorithm

It is [`matmul`](./matmul.md)'s, which is `gemm` with \\(\alpha = 1\\) and
\\(\beta = 0\\) or 1. Packing already reads operands of any strides, so
transposed ones cost nothing more.

**The output.** The kernel writes contiguous columns. A column-major \\(C\\) is
written as it is, and a row-major one as \\(C^T = \alpha\, B^T A^T + \beta\, C^T\\).
For any other strides, each tile goes through a contiguous copy.

**\\(\alpha\\) and \\(\beta\\)** stay out of the kernel. \\(\alpha\\) multiplies
the panels of the right operand as they are packed, and \\(\beta\\) multiplies a
few columns of \\(C\\) right before their tiles are added, so that they are still
in cache. The first version applied both where a tile is stored. That took
enough registers from the kernel's loop, and enough branches from the store, to
slow down every product, `matmul`'s included, by up to a third.

**`syrk_lower`** runs the same loops and skips the tiles above the diagonal.
Those across it are computed whole, and only the part below is stored. Its
elements are therefore `gemm`'s, bit for bit.

## 4. Speed

Against [faer](https://github.com/sarah-quinones/faer-rs) 0.24 (`Par::Seq`), on
one performance core of a Core Ultra 7 155H (AVX2), for row-major
\\(n \times n\\) matrices, \\(\alpha = 0.5\\) and \\(\beta = 1\\)
(`cargo bench --bench matmul -- matrix`):

| Function | \\(n\\) | `f32` simdly | `f32` faer | `f64` simdly | `f64` faer |
|---|---:|---:|---:|---:|---:|
| `gemm`, `A · B` | 10 | 10.4 | 22.7 | 8.9 | 22.2 |
| `gemm`, `A · B` | 30 | 59.9 | 68.5 | 39.6 | 42.5 |
| `gemm`, `A · B` | 100 | 100.1 | 114.1 | 54.7 | 60.8 |
| `gemm`, `A · B` | 300 | 128.5 | 131.0 | 64.2 | 67.2 |
| `gemm`, `A · B` | 1000 | 132.2 | 129.5 | 65.3 | 64.5 |
| `gemm`, `Aᵀ · B` | 10 | 10.4 | 22.6 | 8.0 | 22.5 |
| `gemm`, `Aᵀ · B` | 30 | 59.5 | 67.6 | 38.4 | 42.8 |
| `gemm`, `Aᵀ · B` | 100 | 98.7 | 113.8 | 54.5 | 58.4 |
| `gemm`, `Aᵀ · B` | 300 | 127.7 | 128.3 | 62.6 | 54.6 |
| `gemm`, `Aᵀ · B` | 1000 | 132.9 | 102.2 | 65.3 | 49.6 |
| `gemm`, `A · Bᵀ` | 10 | 9.3 | 16.1 | 7.6 | 12.8 |
| `gemm`, `A · Bᵀ` | 30 | 52.9 | 62.5 | 35.5 | 39.6 |
| `gemm`, `A · Bᵀ` | 100 | 92.7 | 110.9 | 53.4 | 58.4 |
| `gemm`, `A · Bᵀ` | 300 | 124.5 | 131.6 | 63.1 | 66.6 |
| `gemm`, `A · Bᵀ` | 1000 | 131.2 | 128.6 | 65.8 | 64.9 |
| `syrk_lower` | 10 | 5.7 | 5.0 | 4.1 | 4.7 |
| `syrk_lower` | 30 | 31.8 | 41.9 | 23.0 | 28.9 |
| `syrk_lower` | 100 | 75.1 | 95.2 | 43.2 | 49.6 |
| `syrk_lower` | 300 | 110.2 | 117.2 | 59.6 | 51.5 |
| `syrk_lower` | 1000 | 125.6 | 102.9 | 63.7 | 49.2 |

GFLOP/s, counting for `syrk_lower` the operations of the triangle only.

- From \\(n = 300\\), both functions are within a few percent of faer or
  faster, up to 1.3× for \\(A^T B\\) and for `syrk_lower` at 1000.
- Small products are slower than faer's. With \\(\alpha \ne 1\\) they are
  packed, which costs about 0.1 µs at \\(n = 10\\). With \\(\alpha = 1\\), if the
  columns of \\(C^T\\) and \\(B^T\\) are contiguous (no transposed \\(B\\), for a
  row-major \\(C\\)), they run in place, at `matmul`'s speed.
- `syrk_lower` takes 52–58 % of `gemm`'s time from \\(n = 300\\), and about as
  long up to \\(n = 30\\), where most tiles cross the diagonal.
