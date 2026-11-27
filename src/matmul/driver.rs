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
//! `dst` must be column-major (unit row stride): the kernel writes a tile's
//! columns as whole registers. A row-major product is computed transposed
//! (`Cᵀ = Bᵀ · Aᵀ`) by the caller.
//!
//! Everything here is `#[inline(always)]`, so the whole nest compiles into
//! the backend's `#[target_feature]` function.

use super::blocking::{Blocking, KC};
use super::kernel::{
    DOT_COLUMNS, InPlaceLhs, InPlaceRhs, PackedLhs, PackedRhs, dot_row, microkernel, store_tile,
};
use super::pack::{pack_lhs, pack_rhs};
use super::view::{MatMut, MatRef};
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::{Accum, Strategy};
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

/// `dst = lhs · rhs` (`Replace`) or `dst += lhs · rhs` (`Add`).
///
/// See [`Strategy`] for how.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
///
/// # Panics
///
/// If the shapes do not match, or `dst` does not have a unit row stride.
#[inline(always)]
pub(super) unsafe fn gemm<V: SimdVector + Float, const MV: usize, const NR: usize>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    accum: Accum,
    strategy: Strategy,
) where
    V::Scalar: Float + Default,
{
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    assert!(
        lhs.rows == m && rhs.rows == k && rhs.cols == n,
        "shape mismatch"
    );
    assert!(dst.rs == 1 || m <= 1, "dst must be column-major");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if let Accum::Replace = accum {
            dst.fill(Default::default());
        }
        return;
    }

    let mr = MV * V::LANES;
    let in_place = m * n * size_of::<V::Scalar>() <= IN_PLACE_BYTES && k <= KC && lhs.rs == 1;
    let blocking = match strategy {
        Strategy::Packed(Some(blocking)) => blocking,
        Strategy::Auto if m == 1 && lhs.cs == 1 && rhs.rs == 1 => {
            // SAFETY: the caller guarantees the ISA.
            return unsafe { gemv_row::<V>(dst, lhs, rhs, accum) };
        }
        Strategy::Auto if n == 1 && lhs.rs == 1 => {
            // SAFETY: the caller guarantees the ISA.
            return unsafe { gemv_column::<V>(dst, lhs, rhs, accum) };
        }
        Strategy::Auto | Strategy::Packed(None) if in_place => {
            // A tile one register tall when that covers every row: the full
            // tile's other registers would be padding. Each element still
            // gets the same multiply-adds.
            // SAFETY: the caller guarantees the ISA.
            return unsafe {
                if m <= V::LANES {
                    gemm_in_place::<V, 1, NR>(dst, lhs, rhs, accum)
                } else {
                    gemm_in_place::<V, MV, NR>(dst, lhs, rhs, accum)
                }
            };
        }
        Strategy::Auto | Strategy::Packed(None) => {
            Blocking::new(m, n, k, mr, NR, size_of::<V::Scalar>())
        }
    };
    // SAFETY: the caller guarantees the ISA.
    unsafe { gemm_packed::<V, MV, NR>(dst, lhs, rhs, accum, blocking) }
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
    accum: Accum,
    Blocking { mc, kc, nc }: Blocking,
) where
    V::Scalar: Default,
{
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    let mr = MV * V::LANES;
    let mut lhs_pack = AlignedBuf::<V::Scalar>::new(mc.min(m).next_multiple_of(mr) * kc.min(k));
    let mut rhs_pack = AlignedBuf::<V::Scalar>::new(nc.min(n).next_multiple_of(NR) * kc.min(k));
    let (lhs_pack, rhs_pack) = (lhs_pack.as_mut_slice(), rhs_pack.as_mut_slice());

    for (jc, nb) in blocks(n, nc) {
        for (pc, kb) in blocks(k, kc) {
            // The first pass writes or adds to `dst`; the later ones add.
            let accum = if pc == 0 { accum } else { Accum::Add };
            let packed = pack_rhs::<_, NR>(rhs_pack, rhs.block(pc, jc, kb, nb));
            // SAFETY: the caller guarantees the ISA.
            unsafe {
                multiply_packed::<V, MV, NR>(
                    dst.block(0, jc, m, nb),
                    lhs.block(0, pc, m, kb),
                    packed,
                    accum,
                    mc,
                    lhs_pack,
                );
            }
        }
    }
}

/// One pass of the nest over a packed block of the right operand:
/// `dst = lhs · B` or `dst += lhs · B`, with `lhs` `m × kb`, `B` the
/// `kb × n` block packed in `rhs_pack` (as [`pack_rhs`] returns it), and
/// `dst` `m × n` with a unit row stride. `lhs` is packed `mc` rows at a time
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
    accum: Accum,
    mc: usize,
    lhs_pack: &mut [MaybeUninit<V::Scalar>],
) where
    V::Scalar: Default,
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
    for (ic, mb) in blocks(m, mc) {
        // SAFETY: the caller guarantees the ISA; `lhs_pack` is long enough.
        unsafe { pack_lhs::<V, MV>(lhs_pack, lhs.block(ic, 0, mb, kb)) };
        for (jr, cols) in blocks(n, NR) {
            for (ir, rows) in blocks(mb, mr) {
                // SAFETY: micro-panel `ir / MR` of the left block and `jr /
                // NR` of the right one are inside the packs (`MR · kb` and
                // `NR · kb` elements long; the left one was written by the
                // packing just above); the tile's corner `(ic + ir, jr)`
                // and its `rows × cols` extent are inside `dst`, whose row
                // stride is 1.
                unsafe {
                    let tile = microkernel::<V, MV, NR>(
                        kb,
                        PackedLhs(lhs_pack.as_ptr().add(ir * kb).cast()),
                        PackedRhs::<_, NR>(rhs_pack.as_ptr().add(jr * kb)),
                    );
                    let corner = dst.ptr(ic + ir, jr);
                    store_tile::<V, MV, NR>(tile, corner, dst.cs, rows, cols, accum);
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

/// One strip of [`gemm_in_place`]: `dst (+)= lhs · rhs` for `rhs` of at most
/// `NR` columns, in tiles of `MV` registers by `NR` columns.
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
        let a = InPlaceLhs::new(lhs.block(ir, 0, rows, k));
        // SAFETY: the caller guarantees the ISA; the tile's corner and
        // `rows × cols` extent are inside `dst`, whose row stride is 1.
        unsafe {
            let tile = microkernel::<V, MV, NR>(k, a, b);
            store_tile::<V, MV, NR>(tile, dst.ptr(ir, 0), dst.cs, rows, cols, accum);
        }
    }
}

/// A matrix–vector product, `n = 1`: `dst += lhs(·, p) · rhs(p)` for each
/// `p`, streaming the columns of `lhs` through a slice of `dst` that stays in
/// L1. Each element is the same chain of multiply-adds as in a tile, from
/// zero (`Replace`) or from `dst` (`Add`). `m`, `k` are positive, and `lhs`
/// has a unit row stride.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
unsafe fn gemv_column<V: SimdVector + Float>(
    mut dst: MatMut<'_, V::Scalar>,
    lhs: MatRef<'_, V::Scalar>,
    rhs: MatRef<'_, V::Scalar>,
    accum: Accum,
) where
    V::Scalar: Default,
{
    let (m, k) = (dst.rows, lhs.cols);
    for (i0, rows) in blocks(m, GEMV_ROWS) {
        // SAFETY: rows `i0 .. i0 + rows` of `dst`'s single column are inside
        // it, at unit stride, and nothing else refers to them.
        let out = unsafe { core::slice::from_raw_parts_mut(dst.ptr(i0, 0), rows) };
        if let Accum::Replace = accum {
            out.fill(Default::default());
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
                        *s = V::splat(*rhs.ptr(p + c, 0));
                    }
                    axpy::<V, 4>(out, columns);
                    p += 4;
                } else {
                    axpy::<V, 1>(out, [(lhs.ptr(i0, p), V::splat(*rhs.ptr(p, 0)))]);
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
    accum: Accum,
) where
    V::Scalar: Float + Default,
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
                *d = match accum {
                    Accum::Replace => sum,
                    Accum::Add => *d + sum,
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
