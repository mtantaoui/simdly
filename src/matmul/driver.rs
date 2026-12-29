//! The loop nest around the microkernel (Goto & van de Geijn; BLIS's five
//! loops), generic over the register type and tile shape, and the shortcuts
//! for products too small or too thin to be worth packing.
//!
//! ```text
//! for jc in 0..n step nc           pack a kc × nc block of rhs   (L3)
//!   for pc in 0..k step kc
//!     for ic in 0..m step mc       pack an mc × kc block of lhs  (L2)
//!       for jr in 0..nc step NR    one kc × NR rhs micro-panel   (L1)
//!         for ir in 0..mc step MR  microkernel → MR × NR tile of dst
//! ```
//!
//! `dst` should be column-major (unit row stride): the kernel then writes a
//! tile's columns as whole registers; otherwise each tile goes through a copy.
//! The caller computes a row-major product transposed (`Cᵀ = Bᵀ · Aᵀ`).
//!
//! Everything here is `#[inline(always)]`, so the whole nest compiles into
//! the backend's `#[target_feature]` function.

use super::blocking::{Blocking, KC};
use super::kernel::{
    DOT_COLUMNS, InPlaceLhs, InPlaceRhs, PackedLhs, PackedRhs, dot_row, microkernel, store_columns,
    store_part,
};
use super::pack::{pack_lhs, pack_rhs};
use super::view::{MatMut, MatRef};
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::update::{Accum, Cover, Part, Update};
use super::{MatMulElement, Strategy};
use crate::math::Float;
use crate::simd::SimdVector;

/// Largest result, in bytes, of a product multiplied in place, without
/// packing: larger products reuse each packed panel enough times to repay
/// the copy. Measured on a Core Ultra 7 155H: in place is faster up to
/// 256 × 256 for `f32` and 160 × 160 for `f64`, slower from 192 × 192 `f64`.
const IN_PLACE_BYTES: usize = 256 * 1024;

/// Rows of the result a matrix–vector product (`n = 1`) works on per pass
/// over `k`: 16 KiB of `f32`, which stays in L1.
const GEMV_ROWS: usize = 4096;

/// `dst = α · lhs · rhs + β · dst`, on the part of `dst` that `update` keeps.
///
/// See [`Strategy`] for how.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
///
/// # Panics
///
/// If the shapes do not match.
#[inline(always)]
pub(super) unsafe fn gemm<V: SimdVector + Float, const MV: usize, const NR: usize>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    update: Update<V::Scalar>,
    strategy: Strategy,
) where
    V::Scalar: Float + MatMulElement,
{
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    assert!(
        lhs.rows == m && rhs.rows == k && rhs.cols == n,
        "shape mismatch"
    );
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        return update.without_product(dst);
    }

    let mr = MV * V::LANES;
    // In place only for `α = 1` and into whole, contiguous columns: handling
    // the rest there too takes registers from the kernel's loop, and up to a
    // third of its speed. Packing handles everything.
    let in_place = m * n * size_of::<V::Scalar>() <= IN_PLACE_BYTES
        && k <= KC
        && lhs.rs == 1
        && (dst.rs == 1 || m == 1)
        && update.alpha == MatMulElement::ONE
        && update.part == Part::All;
    let blocking = match strategy {
        Strategy::Packed(Some(blocking)) => blocking,
        // SAFETY: the caller guarantees the ISA.
        Strategy::Row => return unsafe { gemv_row::<V>(dst, lhs, rhs, update) },
        // SAFETY: the caller guarantees the ISA.
        Strategy::Column => return unsafe { gemv_column::<V>(dst, lhs, rhs, update) },
        Strategy::Packed(None) if in_place => {
            if update.scale.is_some() {
                dst.scale(update.scale, Part::All);
            }
            // A tile one register tall when that covers every row: the full
            // tile's other registers would be padding. Each element still
            // gets the same multiply-adds.
            // SAFETY: the caller guarantees the ISA.
            return unsafe {
                if m <= V::LANES {
                    gemm_in_place::<V, 1, NR>(dst, lhs, rhs, update.accum)
                } else {
                    gemm_in_place::<V, MV, NR>(dst, lhs, rhs, update.accum)
                }
            };
        }
        Strategy::Packed(None) => Blocking::new(m, n, k, mr, NR, size_of::<V::Scalar>()),
    };
    // SAFETY: the caller guarantees the ISA.
    unsafe { gemm_packed::<V, MV, NR>(dst, lhs, rhs, update, blocking) }
}

/// The packed loop nest (see the module docs). `m`, `n`, `k` are positive.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
unsafe fn gemm_packed<V: SimdVector + Float, const MV: usize, const NR: usize>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    update: Update<V::Scalar>,
    Blocking { mc, kc, nc }: Blocking,
) where
    V::Scalar: Float + MatMulElement,
{
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    let mr = MV * V::LANES;
    let mut lhs_pack = AlignedBuf::<V::Scalar>::new(mc.min(m).next_multiple_of(mr) * kc.min(k));
    let mut rhs_pack = AlignedBuf::<V::Scalar>::new(nc.min(n).next_multiple_of(NR) * kc.min(k));
    let (lhs_pack, rhs_pack) = (lhs_pack.as_mut_slice(), rhs_pack.as_mut_slice());

    for (jc, nb) in blocks(n, nc) {
        for (pc, kb) in blocks(k, kc) {
            // The first pass applies `β`; the later ones add.
            let update = if pc == 0 { update } else { update.then_add() };
            let packed = pack_rhs::<_, NR>(rhs_pack, rhs.block(pc, jc, kb, nb), update.alpha);
            // SAFETY: the caller guarantees the ISA.
            unsafe {
                multiply_packed::<V, MV, NR>(
                    dst.block(0, jc, m, nb),
                    lhs.block(0, pc, m, kb),
                    packed,
                    update.at(0, jc),
                    mc,
                    lhs_pack,
                );
            }
        }
    }
}

/// One pass of the nest over a packed block of the right operand:
/// `dst = lhs · B + β · dst`, with `lhs` `m × kb`, `B` the `kb × n` block
/// packed in `rhs_pack` (as [`pack_rhs`] returns it, already multiplied by
/// `α`), and `dst` `m × n`. `lhs` is packed `mc` rows at a time
/// into `lhs_pack`, which must hold `mc.min(m).next_multiple_of(MR) · kb`
/// elements; `kb` is positive.
///
/// The threads of a parallel product share one packed block, each running
/// this on its own rows and columns.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
pub(super) unsafe fn multiply_packed<V: SimdVector + Float, const MV: usize, const NR: usize>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs_pack: &[V::Scalar],
    update: Update<V::Scalar>,
    mc: usize,
    lhs_pack: &mut [MaybeUninit<V::Scalar>],
) where
    V::Scalar: Float + MatMulElement,
{
    let (m, n, kb) = (dst.rows, dst.cols, lhs.cols);
    let mr = MV * V::LANES;
    assert!(
        rhs_pack.len() >= n.next_multiple_of(NR) * kb,
        "packed block too short"
    );
    assert!(
        lhs_pack.len() >= mc.min(m).next_multiple_of(mr) * kb,
        "lhs pack too short"
    );
    // Decided here rather than for each tile, which would cost products with
    // a small `kb` a third of their speed.
    let whole = dst.rs == 1 && update.part == Part::All;
    for (ic, mb) in blocks(m, mc) {
        let update = update.at(ic, 0);
        if update.part.cover(mb, n) == Cover::None {
            continue;
        }
        // SAFETY: the caller guarantees the ISA; `lhs_pack` is long enough.
        unsafe { pack_lhs::<V, MV>(lhs_pack, lhs.block(ic, 0, mb, kb)) };
        let dst = dst.block(ic, 0, mb, n);
        // SAFETY: the caller guarantees the ISA. The panels of the left block
        // that cover its `mb` rows were just written, and `rhs_pack` holds
        // those that cover the `n` columns (checked above).
        unsafe {
            let (a, b) = (lhs_pack.as_ptr().cast(), rhs_pack.as_ptr());
            if whole {
                multiply_block::<V, MV, NR, true>(dst, a, b, kb, update);
            } else {
                multiply_block::<V, MV, NR, false>(dst, a, b, kb, update);
            }
        }
    }
}

/// The two inner loops of the nest, on packed panels: those of the left block
/// at `lhs`, `MR · kb` elements each, and of the right one at `rhs`,
/// `NR · kb` each. `WHOLE` promises a `dst` with a unit row stride, all of
/// which is updated.
///
/// # Safety
///
/// The CPU must support `V`'s ISA, and the panels must cover the rows and
/// columns of `dst`.
#[inline(always)]
unsafe fn multiply_block<
    V: SimdVector + Float,
    const MV: usize,
    const NR: usize,
    const WHOLE: bool,
>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: *const V::Scalar,
    rhs: *const V::Scalar,
    kb: usize,
    update: Update<V::Scalar>,
) where
    V::Scalar: Float + MatMulElement,
{
    debug_assert!(!WHOLE || (dst.rs == 1 && update.part == Part::All));
    let (mb, n, strides) = (dst.rows, dst.cols, (dst.rs, dst.cs));
    for (jr, cols) in blocks(n, NR) {
        if update.scale.is_some() {
            let part = update.at(0, jr).part;
            dst.block(0, jr, mb, cols).scale(update.scale, part);
        }
        for (ir, rows) in blocks(mb, MV * V::LANES) {
            let part = update.at(ir, jr).part;
            let cover = if WHOLE {
                Cover::All
            } else {
                part.cover(rows, cols)
            };
            if cover == Cover::None {
                continue;
            }
            // SAFETY: micro-panels `ir / MR` of the left block and `jr / NR`
            // of the right one exist (the caller's promise); the tile's corner
            // `(ir, jr)` and its `rows × cols` extent are inside `dst`.
            unsafe {
                let a = PackedLhs(lhs.add(ir * kb));
                let b = PackedRhs::<_, NR>(rhs.add(jr * kb));
                let corner = dst.ptr(ir, jr);
                // A kernel each: LLVM keeps in memory a tile that both use.
                if WHOLE || (cover == Cover::All && dst.rs == 1) {
                    let tile = microkernel::<V, MV, NR>(kb, a, b);
                    store_columns(tile, corner, strides.1, rows, cols, update.accum);
                } else {
                    let tile = microkernel::<V, MV, NR>(kb, a, b);
                    store_part(tile, corner, strides, (rows, cols), update.accum, part);
                }
            }
        }
    }
}

/// A product small enough that packing costs more than it saves: the same
/// tiles as [`gemm_packed`], read in place. With `k ≤ KC` there is a single
/// pass over `k`, so every element gets the same multiply-adds as in the
/// packed nest. `m`, `n`, `k` are positive, and `lhs` has a unit row stride.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
unsafe fn gemm_in_place<V: SimdVector + Float, const MV: usize, const NR: usize>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    accum: Accum,
) {
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    for (jr, cols) in blocks(n, NR) {
        let (dst, rhs) = (dst.block(0, jr, m, cols), rhs.block(0, jr, k, cols));
        // SAFETY: the caller guarantees the ISA.
        unsafe {
            // A narrow last strip gets a narrow tile: in a full one, most
            // columns would be padding. Tiny products are mostly such strips.
            if cols <= NARROW {
                strip_in_place::<V, MV, NARROW>(dst, lhs, rhs, accum);
            } else {
                strip_in_place::<V, MV, NR>(dst, lhs, rhs, accum);
            }
        }
    }
}

/// Columns of the narrow tile for the last strip of an in-place product.
const NARROW: usize = 2;

/// One strip of [`gemm_in_place`], for `rhs` of at most `NR` columns, in tiles of `MV` registers by `NR` columns.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
unsafe fn strip_in_place<V: SimdVector + Float, const MV: usize, const NR: usize>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    accum: Accum,
) {
    let (m, cols, k) = (dst.rows, dst.cols, lhs.cols);
    let b = InPlaceRhs::<_, NR>::new(rhs);
    for (ir, rows) in blocks(m, MV * V::LANES) {
        let lhs = lhs.block(ir, 0, rows, k);
        // SAFETY: the caller guarantees the ISA; the tile's corner and
        // `rows × cols` extent are inside `dst`, whose row stride is 1.
        unsafe {
            let corner = dst.ptr(ir, 0);
            if rows == MV * V::LANES {
                let a = InPlaceLhs::<_, true>::new(lhs);
                let tile = microkernel::<V, MV, NR>(k, a, b);
                store_columns(tile, corner, dst.cs, rows, cols, accum);
            } else {
                let a = InPlaceLhs::<_, false>::new(lhs);
                let tile = microkernel::<V, MV, NR>(k, a, b);
                store_columns(tile, corner, dst.cs, rows, cols, accum);
            }
        }
    }
}

/// A matrix–vector product, `n = 1`: `dst += lhs(·, p) · (α · rhs(p))` for
/// each `p`, streaming the columns of `lhs` through a slice of `dst` that stays in
/// L1. Each element is a chain of multiply-adds as in a tile, but one that
/// starts from `β · dst`. `m`, `k` are positive, and `lhs` has a unit row
/// stride.
///
/// # Panics
///
/// If `dst` does not have a unit row stride (it may have one row).
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
unsafe fn gemv_column<V: SimdVector + Float>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    update: Update<V::Scalar>,
) where
    V::Scalar: Float + MatMulElement,
{
    let (m, k) = (dst.rows, lhs.cols);
    assert!(dst.rs == 1 || m == 1, "dst needs a unit row stride");
    // Multiplied in registers: a broadcast from memory is cheaper than one
    // from a register.
    // SAFETY: the caller guarantees the ISA.
    let alpha = unsafe { V::splat(update.alpha) };
    for (i0, rows) in blocks(m, GEMV_ROWS) {
        // SAFETY: rows `i0 .. i0 + rows` of `dst`'s single column are inside
        // it, at unit stride, and nothing else refers to them.
        let out = unsafe { core::slice::from_raw_parts_mut(dst.ptr(i0, 0), rows) };
        if let Accum::Replace = update.accum {
            out.fill(Default::default());
        } else if let Some(beta) = update.scale {
            out.iter_mut().for_each(|y| *y = beta * *y);
        }
        // Four columns of `lhs` per pass over `out`, so each element of
        // `out` is loaded and stored once per four multiply-adds; then the
        // remaining columns one at a time.
        let mut p = 0;
        while p < k {
            // SAFETY: the caller guarantees the ISA; rows `i0 .. i0 + rows`
            // of the columns `p ..` used are inside `lhs` (unit row stride),
            // and their rows of `rhs` inside it.
            unsafe {
                if p + 4 <= k {
                    let mut columns = [(lhs.ptr(i0, p), V::zero()); 4];
                    for (c, (x, s)) in columns.iter_mut().enumerate() {
                        *x = lhs.ptr(i0, p + c);
                        *s = V::splat(*rhs.ptr(p + c, 0)) * alpha;
                    }
                    axpy::<V, 4>(out, columns);
                    p += 4;
                } else {
                    axpy::<V, 1>(out, [(lhs.ptr(i0, p), V::splat(*rhs.ptr(p, 0)) * alpha)]);
                    p += 1;
                }
            }
        }
    }
}

/// `out[i] += x₀[i] · s₀ + … + x_{N−1}[i] · s_{N−1}`, as `N` multiply-adds in
/// that order, for `columns = [(x₀, s₀), …]`.
///
/// # Safety
///
/// The CPU must support `V`'s ISA, and each `x` must be valid for
/// `out.len()` reads.
#[inline(always)]
unsafe fn axpy<V: SimdVector + Float, const N: usize>(
    out: &mut [V::Scalar],
    columns: [(*const V::Scalar, V); N],
) {
    let len = out.len();
    let out = out.as_mut_ptr();
    let mut i = 0;
    // SAFETY: elements `i .. i + LANES` (then the last `len − i`) of `out`
    // and of each column are inside them.
    unsafe {
        while i + V::LANES <= len {
            let d = out.add(i);
            let mut acc = V::load(d);
            for (x, s) in columns {
                acc = V::load(x.add(i)).mul_add(s, acc);
            }
            acc.store(d);
            i += V::LANES;
        }
        if i < len {
            let (d, left) = (out.add(i), len - i);
            let mut acc = V::load_partial(d, left);
            for (x, s) in columns {
                acc = V::load_partial(x.add(i), left).mul_add(s, acc);
            }
            acc.store_partial(d, left);
        }
    }
}

/// A vector–matrix product, `m = 1`: a dot product of the contiguous row
/// `lhs` with each contiguous column of `rhs`. `n`, `k` are positive.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
unsafe fn gemv_row<V: SimdVector + Float>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    update: Update<V::Scalar>,
) where
    V::Scalar: Float + MatMulElement,
{
    let (n, k) = (dst.cols, lhs.cols);
    // SAFETY: the row's `k` elements are contiguous (`cs == 1`) from `(0, 0)`.
    let a = unsafe { core::slice::from_raw_parts(lhs.ptr(0, 0), k) };
    for (j0, cols) in blocks(n, DOT_COLUMNS) {
        // SAFETY: the caller guarantees the ISA.
        let sums = unsafe { dot_row::<V>(a, rhs.block(0, j0, k, cols)) };
        for (j, &sum) in sums[..cols].iter().enumerate() {
            // SAFETY: `(0, j0 + j)` is inside `dst`.
            unsafe {
                let d = dst.ptr(0, j0 + j);
                let sum = update.alpha * sum;
                *d = match (update.accum, update.scale) {
                    (Accum::Replace, _) => sum,
                    (Accum::Add, None) => *d + sum,
                    (Accum::Add, Some(beta)) => beta * *d + sum,
                };
            }
        }
    }
}

/// `(start, len)` of the blocks of `step` that cover `0..total`, the last one
/// possibly shorter. Unlike `step_by`, it never divides: at small sizes the
/// divisions of a few nested `step_by` loops cost more than the arithmetic.
#[inline(always)]
pub(super) fn blocks(total: usize, step: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut start = 0;
    core::iter::from_fn(move || {
        let block = (start < total).then(|| (start, step.min(total - start)));
        start += step;
        block
    })
}

/// Uninitialised space for `len` elements, starting on a 64-byte boundary
/// so the kernel's loads from the packs never straddle two cache lines.
pub(super) struct AlignedBuf<T> {
    data: Vec<T>,
    start: usize,
    len: usize,
}

impl<T> AlignedBuf<T> {
    const ALIGN: usize = 64;

    pub(super) fn new(len: usize) -> Self {
        let data = Vec::<T>::with_capacity(len + Self::ALIGN / size_of::<T>());
        // `align_offset` may give up (`usize::MAX`); the buffer is then
        // merely unaligned.
        let start = data
            .as_ptr()
            .align_offset(Self::ALIGN)
            .min(Self::ALIGN / size_of::<T>());
        Self { data, start, len }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [MaybeUninit<T>] {
        &mut self.data.spare_capacity_mut()[self.start..self.start + self.len]
    }
}
