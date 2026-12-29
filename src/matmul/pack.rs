//! Packing: copy a block of each operand into the order the kernel reads it,
//! so the kernel's loads are contiguous whatever the operands' strides.
//!
//! ```text
//! left block, mc × kc            packed: MR-tall micro-panels, one after the other;
//!  ┌───────────┐ rows 0..MR      within a panel, column p's MR elements are contiguous:
//!  ├───────────┤ rows MR..2MR      [a(0,0) … a(MR−1,0)] [a(0,1) … a(MR−1,1)] …
//!  └───────────┘ …
//!
//! right block, kc × nc           packed: NR-wide micro-panels; within a panel,
//!  ┌──┬──┬──┐                    row p's NR elements are contiguous:
//!  │  │  │  │ cols 0..NR, …        [b(0,0) … b(0,NR−1)] [b(1,0) … b(1,NR−1)] …
//!  └──┴──┴──┘
//! ```
//!
//! The last panel of each is padded with zeros to a full `MR` or `NR`, so the
//! kernel always computes a full tile; the padding's results are never
//! stored.
//!
//! The packing buffers start uninitialised: every element of the panels
//! written here, padding included, is written before the kernel reads it.

use core::mem::MaybeUninit;

use super::MatMulElement;
use super::driver::blocks;
use super::view::MatRef;
use crate::simd::SimdVector;

/// Packs `src` (`rows × kc`) into MR-tall micro-panels, `MR = MV · LANES`.
/// `dst` must hold at least `rows.next_multiple_of(MR) · kc` elements.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
pub(super) unsafe fn pack_lhs<V: SimdVector, const MV: usize>(
    dst: &mut [MaybeUninit<V::Scalar>],
    src: MatRef<'_, V::Scalar>,
) where
    V::Scalar: Default,
{
    let mr = MV * V::LANES;
    let kc = src.cols;
    debug_assert!(dst.len() >= src.rows.next_multiple_of(mr) * kc);
    for (i0, height) in blocks(src.rows, mr) {
        let panel = &mut dst[i0 * kc..(i0 + mr) * kc];
        if src.rs == 1 {
            // A column of the panel is `MV` registers of a column of `src`;
            // rows past `height` are zeros (`load_partial` zeroes the lanes
            // it does not read).
            for p in 0..kc {
                for v in 0..MV {
                    let row = v * V::LANES;
                    // SAFETY: the loads read rows `i0 + row ..` of column `p`
                    // only below `height`, inside `src` (unit row stride);
                    // the store is inside `panel`, `MR · kc` elements long.
                    unsafe {
                        let x = if row + V::LANES <= height {
                            V::load(src.ptr(i0 + row, p))
                        } else if row < height {
                            V::load_partial(src.ptr(i0 + row, p), height - row)
                        } else {
                            V::zero()
                        };
                        x.store(panel.as_mut_ptr().add(p * mr + row).cast());
                    }
                }
            }
        } else {
            for (p, column) in panel.chunks_exact_mut(mr).enumerate() {
                for (i, x) in column.iter_mut().enumerate() {
                    x.write(if i < height {
                        // SAFETY: `i < height` keeps the row inside `src`.
                        unsafe { *src.ptr(i0 + i, p) }
                    } else {
                        Default::default()
                    });
                }
            }
        }
    }
}

/// Packs `α · src` (`kc × cols`, `kc > 0`) into NR-wide micro-panels, at the
/// start of `dst`, which must hold at least `cols.next_multiple_of(NR) · kc`
/// elements; returns the packed panels.
#[inline(always)]
pub(super) fn pack_rhs<'a, T, const NR: usize>(
    dst: &'a mut [MaybeUninit<T>],
    src: MatRef<'_, T>,
    alpha: T,
) -> &'a [T]
where
    T: MatMulElement,
{
    let kc = src.rows;
    debug_assert!(dst.len() >= src.cols.next_multiple_of(NR) * kc);
    for (j0, width) in blocks(src.cols, NR) {
        let panel = &mut dst[j0 * kc..(j0 + NR) * kc];
        let (rows, _) = panel.as_chunks_mut::<NR>();
        if src.rs == 1 {
            if width < NR {
                // Zero the padding columns: whole fixed-size rows, as a
                // `memset` call per row would cost more than the packing.
                for row in rows.iter_mut() {
                    *row = [MaybeUninit::new(T::default()); NR];
                }
            }
            // Each column is contiguous in `src`: read it in order and
            // scatter it down the panel, `NR` apart (a transpose).
            for j in 0..width {
                // SAFETY: column `j0 + j` is inside `src`; it has `kc`
                // elements at unit stride.
                let column = unsafe { core::slice::from_raw_parts(src.ptr(0, j0 + j), kc) };
                for (row, &x) in rows.iter_mut().zip(column) {
                    row[j].write(x);
                }
            }
        } else {
            for (p, row) in rows.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    x.write(if j < width {
                        // SAFETY: `j < width` keeps the column inside `src`.
                        unsafe { *src.ptr(p, j0 + j) }
                    } else {
                        Default::default()
                    });
                }
            }
        }
        if alpha != T::ONE {
            for x in panel {
                // SAFETY: the panel was written just above, padding included.
                x.write(alpha * unsafe { x.assume_init() });
            }
        }
    }
    let len = src.cols.next_multiple_of(NR) * kc;
    // SAFETY: the loop above wrote every element of the `len` packed ones
    // (padding included), and `MaybeUninit<T>` has the layout of `T`.
    unsafe { &*(core::ptr::from_ref(&dst[..len]) as *const [T]) }
}
