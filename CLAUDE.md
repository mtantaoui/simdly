# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`simdly`: a `no_std` Rust crate of element-wise math on `f32`/`f64` slices with
SIMD backends (AVX-512, AVX2+FMA, SSE4.1, NEON, wasm `simd128`, scalar
fallback). Every function has a **documented worst-case ULP bound** that a test
enforces on every backend. Edition 2024, MSRV 1.89 (keep in sync with the
`msrv` job in `.github/workflows/linux.yml`).

## Commands

```sh
cargo fmt --all
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings
cargo test --all-features
cargo test --no-default-features                                       # no_std: scalar only on x86_64
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --no-default-features   # no_std with AVX2 compiled in

cargo test log1p                                      # tests whose name matches
cargo test --release -- --ignored exhaustive          # every f32 input, every backend (slow)
cargo test --release -- --ignored log1p_f32_exhaustive

RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo build --target thumbv7em-none-eabihf --no-default-features   # catches accidental std use
cargo publish --dry-run                               # catches files missing from Cargo.toml `include`

cargo run --example backend                           # prints the backend in use
taskset -c 2 cargo bench --bench matmul               # matmul vs faer, single-threaded (CPU 2 is a P-core here)
cargo bench --bench matmul --features rayon -- parallel
cargo bench --features rayon && python3 tools/bench_table.py   # book speed-up tables
python3 tools/matmul_table.py                         # book matmul tables (GFLOP/s vs faer)
tools/bench_all.sh                                    # every benchmark → bench-results/<host>-<date>.tar.gz
mdbook serve book
```

wasm (CI runs this under wasmtime; `criterion` doesn't build for wasm, so no `--all-targets`, and no `rayon`):

```sh
RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime \
  cargo test --target wasm32-wasip1 --release
```

NEON and wasm can be tested locally (qemu and wasmtime are installed):

```sh
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu" \
  cargo test --release --target aarch64-unknown-linux-gnu
RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER=~/.wasmtime/bin/wasmtime \
  cargo test --target wasm32-wasip1 --release
```

Tests run every backend the host CPU supports and **silently skip** the others.
Set `SIMDLY_REQUIRE_BACKENDS=sse41,avx2,avx512` (or `neon`, `wasm`, `scalar`)
to make a missing backend fail instead — CI does this per job, and AVX-512 is
tested in CI under Intel SDE. Code touching one ISA isn't verified locally
unless the host has it.

## Architecture

Layers, bottom to top:

1. **`src/macros.rs`** — `cfg_x86!` / `cfg_neon!` / `cfg_wasm!` / `cfg_simd!`
   and `dispatch!`. These and `src/detect.rs` are the *only* places that may
   write architecture or target-feature `cfg`s; everything else uses the
   macros. `mod macros` must stay first in `lib.rs` (textual macro scope).
   `dispatch!` tries AVX-512 → AVX2 → SSE4.1 → NEON → wasm → scalar, calling x86
   arms in `unsafe` after runtime detection (`std`) or compile-time features
   (no `std`).
2. **`src/simd/<isa>/`** — register types (`F32x8`, `F64x4`, …) implementing
   `SimdVector` (load/store, `_partial` for tails). Constructing a register is
   `unsafe` and proves the ISA is available, so methods on `self` are safe.
   `f32`/`f64` implement it too (`simd/scalar.rs`, one lane), so
   register-generic code also serves the scalar backend.
3. **`src/math/float.rs`** — `Float` trait: the vocabulary kernels are written
   in (`mul_add`, `select`, `frexp`, `ldexp`, `residual`, `map_lanes`, …),
   implemented for `f32`, `f64` and every register type. `mul_add` is fused
   on AVX2/AVX-512/NEON but rounds twice on scalar/SSE4.1/wasm, so results may
   differ by a rounding between backends — tests compare each backend to a
   precise reference, never to each other.
4. **`src/math/<fn>.rs`** — each algorithm written **once**, generic over
   `V: Float`, as a lane-level trait (`Log1p`, `Acos`, …). Branches become
   `select`s; rare slow paths go through `Float::any` + `map_lanes`. `f32`
   kernels sometimes run in `f64` via `Widen::via_f64`.
5. **`src/math/driver.rs`** — the chunk + masked-tail loops shared by all
   functions and backends (`unary`, `binary`, `nary`, `_uninit`, `_in_place`).
6. **`src/math/mod.rs`** — glue: the `Math` super-trait, zero-sized op types
   (`Log1pOp` implementing `UnaryOp` / `BinaryOp` / `NaryOp<N>`), the
   `math_element!` macro (per-element dispatch + `every_backend` for tests),
   per-ISA `#[target_feature]` wrappers in `mod x86` / `mod neon` / `mod wasm`,
   the public `SliceMath` trait, and `impl_slice_math!`.
7. **`src/ops/`** — `SliceExt` arithmetic (`arith.rs`) and comparisons
   (`cmp.rs`); also supplies the `Arith` / `Compare` traits `Float` builds on.
8. **`src/math/par.rs`, `src/ops/par.rs`** — `rayon` feature: `par_` twins
   that chunk by `PARALLEL_CHUNK_SIZE` (a multiple of every register width) so
   results are bit-identical to single-threaded.
9. **`src/matmul/`** — matrix products (`SliceMatMul`, `ParSliceMatMul`, and
   the public `matrix` module's `gemm` and `syrk_lower`, `src/matrix.rs`;
   needs `alloc`). One BLIS-style algorithm over `V: SimdVector + Float`;
   each backend only picks `(register, MV, NR)` in the tile table of
   `matmul/mod.rs` (`MR = MV · LANES`). `kernel.rs`: the `MR × NR`
   register-tile microkernel, reading packed panels or the operands in place
   (`Lhs`/`Rhs`), and the dot-product kernel. `pack.rs`, `blocking.rs` (`kc`
   fixed at 512 for reproducible rounding; `mc`, `nc` from L2/L3 via
   `detect::caches`, gemm-common's `kernel_params` model), `driver.rs` (the
   loop nest plus shortcuts: in place for small products, `n = 1` and
   `m = 1`). Row-major `C = A·B` is computed as `Cᵀ = Bᵀ·Aᵀ` so the
   destination is column-major whenever possible (`Product`). `update.rs`:
   α, β and the triangle to write. Keep them out of the microkernel and of the
   in-place path: anything more there spills its registers and slows every
   product by 10–30 %. `par.rs` cuts `C` into tiles run with
   `Strategy::Packed`, so `par_` results are bit-identical to serial ones.
   `benches/matmul.rs` compares against faer (pin to a P-core: `taskset`).

**Operations are types, never closures or `impl Fn`.** A closure is compiled
without the caller's `#[target_feature]`s; unless LLVM inlines it, every
intrinsic becomes a call (this once made `acos` 7× slower than scalar). Keep
drivers and kernels `#[inline(always)]` and pass ops as type parameters.

Public API is `SliceMath` / `SliceExt` / `SliceReduce` / `SliceMatMul` (+ the `Par` twins),
sealed, implemented for `[f32]` and `[f64]`. Each function has a `Vec`-returning
form (needs `alloc`) and an in-place form (`_in_place` for math, `_assign` for
arithmetic).

## Adding or changing a math function

A new function touches all of these:
`src/math/<fn>.rs` (kernel + tests), `src/math/mod.rs` (module, `Math` bound,
`<Fn>Op`, `SliceMath` method + docs with ULP bound and special values,
`impl_slice_math!`), `src/math/par.rs`, `src/lib.rs` function table,
`examples/math.rs`, `benches/math.rs`, `tools/bench_table.py` (`CATEGORIES`),
`README.md` status table and list, `book/src/functions/<fn>.md` +
`book/src/SUMMARY.md`, `CHANGELOG.md` (`[Unreleased]`).

Tests follow the pattern in `src/math/log1p.rs`, using `src/testing/`:
`assert_ulps` / `assert_ulps_dd` (sweep over `samples(...)` against a
double-double reference in `testing::dd`, so `f64` checks don't depend on the
platform libm), `assert_exact` for special values (bit-exact, any NaN matches),
and an `#[ignore]`d `<fn>_f32_exhaustive` over all 2^32 inputs. All of these
run on every available backend.

## Conventions

- Constants ported from musl / fdlibm are written verbatim as
  `f64::from_bits(0x...)`, citing the source file.
- Every `unsafe` block has a `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks`);
  `unsafe_op_in_unsafe_fn` is denied; `missing_docs` warns.
- Backend kernels are safe `#[target_feature]` functions called through `dispatch!`.
- `book/` and `tools/` are excluded from the published crate (`include` allow-list in `Cargo.toml`).
