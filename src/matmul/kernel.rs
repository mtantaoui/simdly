//! The microkernel: one `MR × NR` tile of the product, in registers.
//!
//! The tile is `NR` columns of `MV` registers (`MR = MV · LANES` rows). Each
//! step `p` of the sum loads column `p` of the left micro-panel (`MV`
//! registers), then, for each of the `NR` columns, broadcasts one element of
//! row `p` of the right micro-panel and multiply-adds:
//!
//! ```text
//! acc[j][v] += a[p][v] · b[p][j]        (MV · NR fused multiply-adds per step)
//! ```
//!
//! This is the only hot loop of the product. The shape is chosen per backend
//! (see the tile table in `mod.rs`) to keep every accumulator in a register.
//!
//! The micro-panels are read through [`Lhs`] and [`Rhs`]: from the packed
//! buffers ([`PackedLhs`], [`PackedRhs`]), or in place from the operands for
//! small products, which are not worth packing ([`InPlaceLhs`],
//! [`InPlaceRhs`]). Either way each element of the tile gets the same
//! multiply-adds in the same order, so the results are the same, bit for
//! bit.

use super::update::{Accum, Part};
use super::view::MatRef;
use crate::math::Float;
use crate::simd::SimdVector;

/// The left micro-panel, `MR × kc`: column `p` as `MV` registers.
pub(super) trait Lhs<V, const MV: usize>: Copy {
    /// # Safety
    ///
    /// The CPU must support `V`'s ISA, and `p < kc`.
    unsafe fn column(self, p: usize) -> [V; MV];
}

/// The right micro-panel, `kc × NR`: element `(p, j)`.
pub(super) trait Rhs<T>: Copy {
    /// # Safety
    ///
    /// `p < kc` and `j < NR`.
    unsafe fn get(self, p: usize, j: usize) -> T;
}

/// A packed left micro-panel: column `p` is the `MR` elements at `p · MR`.
#[derive(Clone, Copy)]
pub(super) struct PackedLhs<T>(pub(super) *const T);

impl<V: SimdVector, const MV: usize> Lhs<V, MV> for PackedLhs<V::Scalar> {
    #[inline(always)]
    unsafe fn column(self, p: usize) -> [V; MV] {
        let column = self.0.wrapping_add(p * MV * V::LANES);
        // SAFETY: the caller guarantees the ISA.
        let mut x = [unsafe { V::zero() }; MV];
        for (v, x) in x.iter_mut().enumerate() {
            // SAFETY: the panel holds `MR` elements per column.
            *x = unsafe { V::load(column.add(v * V::LANES)) };
        }
        x
    }
}

/// A packed right micro-panel: row `p` is the `NR` elements at `p · NR`.
#[derive(Clone, Copy)]
pub(super) struct PackedRhs<T, const NR: usize>(pub(super) *const T);

impl<T: Copy, const NR: usize> Rhs<T> for PackedRhs<T, NR> {
    #[inline(always)]
    unsafe fn get(self, p: usize, j: usize) -> T {
        // SAFETY: the panel holds `NR` elements per row.
        unsafe { *self.0.add(p * NR + j) }
    }
}

/// `rows ≤ MR` rows of the left operand, read in place: unit row stride,
/// columns `cs` apart. Rows past `rows` read as zeros.
///
/// `FULL` promises `rows = MR`: a kernel of its own for full tiles has no
/// branch on `rows` in its loop, and one register more.
#[derive(Clone, Copy)]
pub(super) struct InPlaceLhs<T, const FULL: bool> {
    ptr: *const T,
    rows: usize,
    cs: usize,
}

impl<T, const FULL: bool> InPlaceLhs<T, FULL> {
    /// # Panics
    ///
    /// If `m` does not have a unit row stride (it may have one row).
    #[inline(always)]
    pub(super) fn new(m: MatRef<'_, T>) -> Self {
        assert!(
            m.rs == 1 || m.rows <= 1,
            "in-place lhs needs a unit row stride"
        );
        let ptr = if m.rows == 0 || m.cols == 0 {
            core::ptr::null()
        } else {
            // SAFETY: `(0, 0)` is inside the non-empty `m`.
            unsafe { m.ptr(0, 0) }
        };
        Self {
            ptr,
            rows: m.rows,
            cs: m.cs,
        }
    }
}

impl<V: SimdVector, const MV: usize, const FULL: bool> Lhs<V, MV> for InPlaceLhs<V::Scalar, FULL> {
    #[inline(always)]
    unsafe fn column(self, p: usize) -> [V; MV] {
        debug_assert!(!FULL || self.rows == MV * V::LANES);
        let column = self.ptr.wrapping_add(p * self.cs);
        // SAFETY: the caller guarantees the ISA.
        let mut x = [unsafe { V::zero() }; MV];
        for (v, x) in x.iter_mut().enumerate() {
            let row = v * V::LANES;
            // SAFETY: only rows below `rows` are read (all `MR` if `FULL`),
            // and they are inside the operand (unit row stride).
            unsafe {
                if FULL || row + V::LANES <= self.rows {
                    *x = V::load(column.add(row));
                } else if row < self.rows {
                    *x = V::load_partial(column.add(row), self.rows - row);
                }
            }
        }
        x
    }
}

/// `cols ≤ NR` columns of the right operand, read in place with any strides.
/// Columns past `cols` repeat the last one: their results are never stored,
/// and repeating avoids a branch per element.
#[derive(Clone, Copy)]
pub(super) struct InPlaceRhs<T, const NR: usize> {
    columns: [*const T; NR],
    rs: usize,
}

impl<T, const NR: usize> InPlaceRhs<T, NR> {
    /// `m` must have between 1 and `NR` columns, and at least one row.
    #[inline(always)]
    pub(super) fn new(m: MatRef<'_, T>) -> Self {
        assert!(m.rows > 0 && (1..=NR).contains(&m.cols));
        let mut columns = [core::ptr::null(); NR];
        for (j, column) in columns.iter_mut().enumerate() {
            // SAFETY: `(0, min(j, cols − 1))` is inside `m`.
            *column = unsafe { m.ptr(0, j.min(m.cols - 1)) };
        }
        Self { columns, rs: m.rs }
    }
}

impl<T: Copy, const NR: usize> Rhs<T> for InPlaceRhs<T, NR> {
    #[inline(always)]
    unsafe fn get(self, p: usize, j: usize) -> T {
        // SAFETY: row `p < kc` of a column inside the operand.
        unsafe { *self.columns[j].add(p * self.rs) }
    }
}

/// `Σ_p a(·, p) · b(p, ·)` over `kc` steps.
///
/// # Safety
///
/// The CPU must support `V`'s ISA; `a` and `b` must hold `kc` steps.
#[inline(always)]
pub(super) unsafe fn microkernel<V, const MV: usize, const NR: usize>(
    kc: usize,
    a: impl Lhs<V, MV>,
    b: impl Rhs<V::Scalar>,
) -> [[V; MV]; NR]
where
    V: SimdVector + Float,
{
    // SAFETY: the caller guarantees the ISA.
    let zero = unsafe { V::zero() };
    let mut acc = [[zero; MV]; NR];
    for p in 0..kc {
        // SAFETY: `p < kc`, and the caller guarantees the ISA.
        let column = unsafe { a.column(p) };
        for (j, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `p < kc`, `j < NR`.
            let bj = unsafe { V::splat(b.get(p, j)) };
            for (acc, &x) in acc.iter_mut().zip(&column) {
                *acc = x.mul_add(bj, *acc);
            }
        }
    }
    acc
}

/// Writes the top-left `rows × cols` corner of a tile to the column-major
/// `dst` (unit row stride, columns `cs` apart): `dst = tile` or
/// `dst += tile`.
///
/// # Safety
///
/// `rows ≤ MV · LANES`, `cols ≤ NR`, and `dst` must be valid for reads and
/// writes of `rows` elements at each of `cols` columns.
#[inline(always)]
pub(super) unsafe fn store_columns<V: SimdVector + Float, const MV: usize, const NR: usize>(
    tile: [[V; MV]; NR],
    dst: *mut V::Scalar,
    cs: usize,
    rows: usize,
    cols: usize,
    accum: Accum,
) {
    for (j, column) in tile.iter().enumerate().take(cols) {
        for (v, &x) in column.iter().enumerate() {
            let row = v * V::LANES;
            if row >= rows {
                break;
            }
            // SAFETY: rows `row..` of column `j` are inside `dst`; the
            // partial forms touch only the `rows − row < LANES` valid ones.
            unsafe {
                let ptr = dst.add(j * cs + row);
                let left = rows - row;
                if left >= V::LANES {
                    match accum {
                        Accum::Replace => x.store(ptr),
                        Accum::Add => (V::load(ptr) + x).store(ptr),
                    }
                } else {
                    match accum {
                        Accum::Replace => x.store_partial(ptr, left),
                        Accum::Add => (V::load_partial(ptr, left) + x).store_partial(ptr, left),
                    }
                }
            }
        }
    }
}

/// [`store_columns`] for any row stride `rs`, on the elements that `part`,
/// relative to `dst`, keeps.
///
/// # Safety
///
/// As for [`store_columns`], for rows `rs` apart.
#[inline(always)]
pub(super) unsafe fn store_part<V: SimdVector + Float, const MV: usize, const NR: usize>(
    tile: [[V; MV]; NR],
    dst: *mut V::Scalar,
    (rs, cs): (usize, usize),
    (rows, cols): (usize, usize),
    accum: Accum,
    part: Part,
) {
    for (j, &column) in tile.iter().enumerate().take(cols) {
        let kept = part.rows_of(j, rows);
        if kept.is_empty() {
            continue;
        }
        // SAFETY: column `j` is inside `dst`, and `kept` inside `0..rows`;
        // `copy` holds `MR ≥ rows` scalars.
        unsafe {
            let dst = dst.add(j * cs);
            if rs == 1 && kept.start == 0 {
                store_columns([column], dst, cs, kept.end, 1, accum);
                continue;
            }
            // Update a contiguous copy of the elements, so that they get the
            // same operation.
            let mut copy = [V::zero(); MV];
            let copy = copy.as_mut_ptr().cast::<V::Scalar>();
            if let Accum::Add = accum {
                for i in kept.clone() {
                    *copy.add(i) = *dst.add(i * rs);
                }
            }
            store_columns([column], copy, 0, rows, 1, accum);
            for i in kept {
                *dst.add(i * rs) = *copy.add(i);
            }
        }
    }
}

/// Columns per [`dot_row`] pass: the left row is loaded once per pass.
pub(super) const DOT_COLUMNS: usize = 4;

/// `Σ_p a[p] · b(p, j)` for each of the `cols ≤ DOT_COLUMNS` contiguous columns
/// of `b` (unit row stride), `a` a contiguous row of `kc` elements: a dot
/// product per column, `LANES` partial sums added left to right at the end.
///
/// # Safety
///
/// The CPU must support `V`'s ISA.
#[inline(always)]
pub(super) unsafe fn dot_row<V: SimdVector + Float>(
    a: &[V::Scalar],
    b: MatRef<'_, V::Scalar>,
) -> [V::Scalar; DOT_COLUMNS]
where
    V::Scalar: Float + Default,
{
    let kc = a.len();
    debug_assert!(b.rows == kc && b.rs == 1 && (1..=DOT_COLUMNS).contains(&b.cols));
    // Columns past `cols` repeat the last one; their sums are discarded.
    let mut columns = [core::ptr::null(); DOT_COLUMNS];
    for (j, column) in columns.iter_mut().enumerate() {
        // SAFETY: `(0, min(j, cols − 1))` is inside `b`, which has `kc > 0`
        // rows (`kc = 0` never reaches here).
        *column = unsafe { b.ptr(0, j.min(b.cols - 1)) };
    }
    // SAFETY: the caller guarantees the ISA.
    let mut acc = [unsafe { V::zero() }; DOT_COLUMNS];
    let mut p = 0;
    while p < kc {
        let left = kc - p;
        // SAFETY: elements `p .. p + min(left, LANES)` of the row and of each
        // column are inside their operands.
        unsafe {
            let x = load_up_to::<V>(a.as_ptr().add(p), left);
            for (acc, column) in acc.iter_mut().zip(&columns) {
                *acc = x.mul_add(load_up_to(column.add(p), left), *acc);
            }
        }
        p += V::LANES;
    }
    let mut sums = [V::Scalar::default(); DOT_COLUMNS];
    for (sum, acc) in sums.iter_mut().zip(acc) {
        *sum = horizontal_sum(acc);
    }
    sums
}

/// The first `min(n, LANES)` elements at `ptr`; the other lanes are zero.
///
/// # Safety
///
/// The CPU must support `V`'s ISA, `n > 0`, and `ptr` must be valid for
/// `min(n, LANES)` reads.
#[inline(always)]
unsafe fn load_up_to<V: SimdVector>(ptr: *const V::Scalar, n: usize) -> V {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if n >= V::LANES {
            V::load(ptr)
        } else {
            V::load_partial(ptr, n)
        }
    }
}

/// The lanes of `x`, added left to right.
#[inline(always)]
fn horizontal_sum<V: SimdVector>(x: V) -> V::Scalar
where
    V::Scalar: Float + Default,
{
    const MAX_LANES: usize = 16;
    debug_assert!(V::LANES <= MAX_LANES);
    let mut lanes = [V::Scalar::default(); MAX_LANES];
    // SAFETY: `lanes` holds at least `LANES` elements.
    unsafe { x.store(lanes.as_mut_ptr()) };
    lanes[1..V::LANES].iter().fold(lanes[0], |sum, &x| sum + x)
}
