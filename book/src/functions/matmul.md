# Matrix product `matmul`

\\[
C = A \cdot B, \qquad c_{ij} = \sum_{p=0}^{k-1} a_{ip}\, b_{pj},
\qquad A \in \mathbb{R}^{m \times k},\ B \in \mathbb{R}^{k \times n}
\\]

`SliceMatMul` multiplies row-major matrices stored in slices: element
\\((i, j)\\) of an \\(r \times c\\) matrix is at index \\(i \cdot c + j\\).

```rust
use simdly::SliceMatMul;

let a = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 × 3
let b = [7.0_f32, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3 × 2
assert_eq!(a.matmul(&b, 2, 3, 2), [58.0, 64.0, 139.0, 154.0]);
```

`matmul_into` overwrites an existing output (never reading it, so its
previous contents, NaNs included, do not matter) and `matmul_add_into` adds
to it. With the `rayon` feature, `ParSliceMatMul` has the same three on
several threads. For transposed, strided or scaled matrices, see
[`gemm`](./matrix.md). Implementation:
[`src/matmul/`](https://github.com/mtantaoui/simdly/blob/main/src/matmul/).

## 1. Accuracy

Each element is a sum of \\(k\\) products, accumulated with one (fused or
not) multiply-add per product. The classic bound for such a sum gives, for
every element,

\\[
\lvert \hat c_{ij} - c_{ij} \rvert \le k \cdot \varepsilon \cdot \sum_p \lvert a_{ip}\, b_{pj} \rvert,
\\]

\\(\varepsilon\\) being `f32::EPSILON` or `f64::EPSILON`. The tests check it,
with a little slack, against a double-double reference on every backend.

This is a bound relative to \\(\sum_p \lvert a_{ip} b_{pj} \rvert\\), not to
\\(\lvert c_{ij} \rvert\\): when the products cancel, the result can have no
correct digit at all, as with any floating-point sum. There is no ULP bound.

The sums are taken in another order than the plain triple loop (in passes of
512 terms, see below), and the multiply-adds are fused on AVX2, AVX-512 and
NEON, so results differ from the triple loop, and between backends, in the
last bits. On one backend, they do not depend on the CPU's cache sizes or
on the number of threads.

NaNs and infinities propagate as in the triple loop: an element of \\(C\\) is
NaN when its sum meets a NaN, \\(0 \cdot \infty\\) or \\(\infty - \infty\\).

## 2. The algorithm

The product is the BLIS algorithm (Goto and van de Geijn; Van Zee and van de
Geijn), written once over the register type: each backend only chooses a
register and a tile shape.

### Transposed, so the output is column-major

A row-major \\(C = A \cdot B\\) is computed as \\(C^T = B^T \cdot A^T\\): the
transpose of a row-major matrix is a column-major one, with nothing moved.
The kernel then always writes columns of \\(C^T\\), contiguous in memory, as
whole registers.

### The microkernel

The kernel computes an \\(MR \times NR\\) tile of the output in registers: \\(NR\\)
columns of \\(MV\\) registers, \\(MR = MV \cdot \text{LANES}\\). For each \\(p\\) it
loads a column of the left operand (\\(MV\\) registers), broadcasts \\(NR\\)
elements of a row of the right one, and does \\(MV \cdot NR\\) multiply-adds:

| Backend      | `f32` tile | `f64` tile | Accumulators   |
|--------------|------------|------------|----------------|
| AVX-512      | 32 × 12    | 16 × 12    | 24 of 32 `zmm` |
| AVX2 + FMA   | 16 × 6     | 8 × 6      | 12 of 16 `ymm` |
| SSE4.1, wasm | 8 × 4      | 4 × 4      | 8 of 16        |
| NEON         | 16 × 6     | 8 × 6      | 24 of 32       |
| scalar       | 4 × 4      | 4 × 4      | 16             |

On AVX2, each step of the loop is two loads, six broadcasts and twelve
`vfmadd231ps`, with no spill: the multiply-add units are the bottleneck, as
they should be.

### Packing and blocking

For large products, blocks of both operands are first copied ("packed")
into the order the kernel reads them, so its loads are contiguous whatever
the strides, and sized to stay in cache:

```text
for jc in 0..n step nc           pack a kc × nc block of B   (L3)
  for pc in 0..k step kc
    for ic in 0..m step mc       pack an mc × kc block of A  (L2)
      for jr in 0..nc step NR    one kc × NR micro-panel     (L1)
        for ir in 0..mc step MR  microkernel → MR × NR tile of C
```

- `kc` is fixed at 512. The analytical model of the `gemm` crate (after Low
  et al., *Analytical modeling is enough for high-performance BLIS*) gives
  512 to 1024 from the L1 cache; 512 measured as fast or faster. Fixing it
  also keeps the results independent of the cache sizes detected, which on
  CPUs with performance and efficiency cores depend on the core the first
  product runs on.
- `mc` and `nc` come from the L2 and L3 sizes (read with CPUID on `x86_64`)
  with the same model, `mc` capped at 128 rows, which measured fastest.
- Every block size is balanced: \\(k = 513\\) is two passes of 257, not 512
  and 1.

### Shortcuts

Packing costs a copy of both operands, which small products do not repay:

- Products whose output is at most 256 KiB (256 × 256 `f32`, 181 × 181
  `f64`) with \\(k \le 512\\) run the same kernel on the operands in place.
  With a single pass over \\(k\\), each element gets the same multiply-adds
  in the same order as with packing: the results are identical.
  Tiles shrink to fit tiny products: one register tall when the output has
  at most one register of rows, and two columns wide for the last strip
  when at most two columns remain, so that small products do not spend most
  of their multiply-adds on padding. Tiles of full height have a kernel of
  their own, without the test for a partial register at each step.
- \\(C = A \cdot x\\) (\\(n = 1\\)) is a dot product per row of \\(A\\), with
  a register of partial sums added up at the end.
- \\(y = x \cdot B\\) (\\(m = 1\\)) streams the rows of \\(B\\), four at a
  time, through a slice of \\(y\\) that stays in L1.

### Several threads

`ParSliceMatMul` runs the same loop nest, with the loops over blocks of
\(B\) on the calling thread. Each \(k_c \times n_c\) block of \(B\) is
packed once, its panels split among the threads, and then shared: rayon runs
one task per \(m_c\)-row block of \(A\) and chunk of the block's columns
(about four tasks per thread, so that rayon can balance unequal cores), each
packing its own rows of \(A\) and computing its tiles of \(C\). Tasks
share no element of \(C\); the only barrier is between passes over \(k\).
Each element gets the same multiply-adds as in the single-threaded product,
so the results are the same, bit for bit.

An earlier version cut \(C\) into tiles that each ran the whole
single-threaded product. Every tile then packed its own copy of the blocks
of \(B\) it needed; sharing one packed block is 10–45 % faster for large
products on many threads.

## 3. Speed

Against [faer](https://github.com/sarah-quinones/faer-rs) 0.24
(`Par::Seq`, on the same row-major data), on one performance core of a Core
Ultra 7 155H (AVX2, 4.8 GHz, peak 154 `f32` / 77 `f64` GFLOP/s),
`cargo bench --bench matmul`:

| Size              | `f32` simdly | `f32` faer | `f64` simdly | `f64` faer |
|-------------------|-------------:|-----------:|-------------:|-----------:|
| 8 × 8 × 8         | 35.4         | 29.7       | 25.9         | 26.4       |
| 16 × 16 × 16      | 83.3         | 72.8       | 46.8         | 42.2       |
| 32 × 32 × 32      | 116.4        | 81.2       | 58.9         | 49.2       |
| 64 × 64 × 64      | 128.5        | 116.3      | 64.2         | 57.8       |
| 128 × 128 × 128   | 128.9        | 123.7      | 66.2         | 64.7       |
| 256 × 256 × 256   | 128.6        | 133.2      | 63.7         | 65.5       |
| 512 × 512 × 512   | 132.6        | 135.7      | 64.1         | 64.8       |
| 1024³             | 133.3        | 134.2      | 64.2         | 64.4       |
| 2048³             | 130.8        | 131.5      | 62.9         | 64.2       |
| 2048 × 32 × 2048  | 118.2        | 107.8      | 57.0         | 53.0       |
| 2048 × 2048 × 1   | 29.9         | 22.9       | 9.2          | 6.1        |
| 1 × 2048 × 2048   | 28.7         | 21.8       | 8.9          | 5.8        |

GFLOP/s (\(2mnk\) per second), sizes \(m \times k \times n\). From 128³ up
simdly is within a few percent of faer, about 87 % of the core's peak for
large products, and faster on small ones, whose tiles are mostly of full
height, and on matrix–vector products. At 8³ `f64` the two are level: faer's
`nano-gemm` has a kernel for each small size.

On several threads (`cargo bench --bench matmul --features rayon --
parallel`, `Par::rayon(0)` for faer, the mean of two runs; parallel results
on this laptop vary by 10–20 % from run to run):

| Threads                  | Size | `f32` simdly | `f32` faer | `f64` simdly | `f64` faer |
|--------------------------|-----:|-------------:|-----------:|-------------:|-----------:|
| 22 (all, rayon's default)| 1024 | 464          | 356        | 223          | 216        |
|                          | 2048 | 515          | 587        | 268          | 247        |
|                          | 4096 | 491          | 554        | 268          | 273        |
| 14 (P- and E-cores, one thread each) | 1024 | 474 | 549   | 216          | 293        |
|                          | 2048 | 623          | 683        | 233          | 295        |
|                          | 4096 | 561          | 544        | 263          | 288        |

Both libraries are fastest without the cores' second hardware threads: on a
CPU with performance and efficiency cores, a rayon pool of one thread per
core (`RAYON_NUM_THREADS`) is usually best.
