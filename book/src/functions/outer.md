# Outer product `outer`

\\[
c_{ij} = x_i\, y_j, \qquad x \in \mathbb{R}^m,\ y \in \mathbb{R}^n
\\]

`SliceExt::outer` returns the \\(m \times n\\) matrix of all the products of an
element of `x` and one of `y`, which can have different lengths, row-major: element \\((i, j)\\) is at index
\\(i \cdot n + j\\).

```rust
use simdly::SliceExt;

let x = [1.0_f32, 2.0];
let y = [3.0_f32, 4.0, 5.0];
assert_eq!(x.outer(&y), [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]);
```

`outer_into` writes to an existing slice and needs no allocator. With the
`rayon` feature, `ParSliceExt` has `par_outer` and `par_outer_into`.
Implementation:
[`src/ops/update.rs`](https://github.com/mtantaoui/simdly/blob/main/src/ops/update.rs).

## Accuracy

Each element is a single product, rounded once: within 0.5 ULP, and the same
bits on every backend and with any number of threads. NaNs, infinities and
the sign of zeros are those of the plain loop.

`x.matmul(&y, m, 1, n)` computes the same matrix, but as sums that start from
\\(+0\\): a product equal to \\(-0\\) comes out as \\(+0\\).

## Implementation

Row \\(i\\) is `y` times \\(x_i\\), held in a register. The backend is chosen
once for the whole matrix, not once per row, so short rows stay cheap.
A row's last, partial register is written whole: the excess falls in the next
row, which is written afterwards. Only the last rows need partial stores.
On several threads, the output is cut into chunks of 16 384 elements that need
not be whole rows: a matrix of two long rows is shared as well as one of many
short rows.

## Adding to a matrix

The update \\(C \leftarrow \alpha\, x\, y^T + \beta\, C\\) is
[`gemm`](./matrix.md) with `x` as an \\(m \times 1\\) matrix and `y` as a
\\(1 \times n\\) one.
