//! Strided matrix views: element `(i, j)` lives at `ptr + i·rs + j·cs`.
//!
//! A view is checked once, when it is made from a slice: every `(i, j)` with
//! `i < rows` and `j < cols` is then in bounds, and for a [`MatMut`] no two of
//! them are the same element; [`t`](MatRef::t) and [`block`](MatRef::block)
//! keep it so. The loop nest can therefore index with raw pointers and no
//! further checks.

use core::marker::PhantomData;

use super::update::Part;

/// Whether a `rows × cols` view with strides `rs`, `cs` fits in `len`
/// elements.
fn fits(len: usize, rows: usize, cols: usize, rs: usize, cs: usize) -> bool {
    if rows == 0 || cols == 0 {
        return true;
    }
    let last = (rows - 1)
        .checked_mul(rs)
        .and_then(|r| (cols - 1).checked_mul(cs).and_then(|c| r.checked_add(c)));
    last.is_some_and(|last| last < len)
}

/// Whether no two elements of a `rows × cols` view with strides `rs`, `cs`
/// that [`fits`] a slice are the same one.
///
/// Sufficient, not necessary: it asks that each row end before the next one
/// starts, or each column. That is every layout but interleaved ones, such as
/// `rs = 3`, `cs = 2` for a 2 × 3 matrix.
fn distinct(rows: usize, cols: usize, rs: usize, cs: usize) -> bool {
    match (rows, cols) {
        (0, _) | (_, 0) | (1, 1) => true,
        (1, _) => cs > 0,
        (_, 1) => rs > 0,
        // No overflow: the products are at most the last element's index.
        _ => cs > 0 && rs > 0 && (rs > (cols - 1) * cs || cs > (rows - 1) * rs),
    }
}

/// Whether a `rows × cols` block at `(i, j)` is inside a view of `of.0 × of.1`.
fn contains(of: (usize, usize), i: usize, j: usize, rows: usize, cols: usize) -> bool {
    i.checked_add(rows).is_some_and(|end| end <= of.0)
        && j.checked_add(cols).is_some_and(|end| end <= of.1)
}

/// A read-only matrix over a slice: element `(i, j)` is at index
/// `i · row_stride + j · col_stride`.
///
/// Row-major, column-major, transposed matrices and blocks of larger ones are
/// all such views; making one copies nothing.
///
/// ```
/// use simdly::matrix::MatRef;
///
/// // 2 × 3, row-major: [1 2 3; 4 5 6].
/// let a = MatRef::row_major(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
/// assert_eq!((a.t().rows(), a.t().cols()), (3, 2));
/// assert_eq!(a.get(1, 2), Some(&6.0));
/// assert_eq!(a.t().get(2, 1), Some(&6.0));
/// assert_eq!(a.block(0, 1, 2, 2).get(1, 0), Some(&5.0));
/// ```
#[derive(Debug)]
pub struct MatRef<'a, T> {
    ptr: *const T,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// Distance between rows `i` and `i + 1`, in elements.
    pub(crate) rs: usize,
    /// Distance between columns `j` and `j + 1`, in elements.
    pub(crate) cs: usize,
    _data: PhantomData<&'a [T]>,
}

// Not derived: that would require `T: Copy`.
impl<T> Clone for MatRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for MatRef<'_, T> {}

impl<'a, T> MatRef<'a, T> {
    /// The first elements of `data` as a `rows × cols` matrix, rows `rs`
    /// elements apart and columns `cs` apart. `data` may be longer than the
    /// matrix needs, and strides may be 0, which repeats a row or a column.
    ///
    /// # Panics
    ///
    /// If an element of the matrix would fall outside `data`.
    #[inline]
    pub fn new(data: &'a [T], rows: usize, cols: usize, rs: usize, cs: usize) -> Self {
        assert!(
            fits(data.len(), rows, cols, rs, cs),
            "matrix view out of bounds"
        );
        Self {
            ptr: data.as_ptr(),
            rows,
            cols,
            rs,
            cs,
            _data: PhantomData,
        }
    }

    /// `data` as a row-major `rows × cols` matrix: element `(i, j)` is at
    /// index `i · cols + j`.
    ///
    /// # Panics
    ///
    /// If `data` is shorter than `rows · cols`.
    #[inline]
    pub fn row_major(data: &'a [T], rows: usize, cols: usize) -> Self {
        Self::new(data, rows, cols, cols, 1)
    }

    /// `data` as a column-major `rows × cols` matrix: element `(i, j)` is at
    /// index `i + j · rows`.
    ///
    /// # Panics
    ///
    /// If `data` is shorter than `rows · cols`.
    #[inline]
    pub fn col_major(data: &'a [T], rows: usize, cols: usize) -> Self {
        Self::new(data, rows, cols, 1, rows)
    }

    /// Number of rows.
    #[inline]
    pub fn rows(self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(self) -> usize {
        self.cols
    }

    /// Element `(i, j)`, or `None` if it is outside the matrix.
    #[inline]
    pub fn get(self, i: usize, j: usize) -> Option<&'a T> {
        if i < self.rows && j < self.cols {
            // SAFETY: the element is inside the slice borrowed for `'a`.
            Some(unsafe { &*self.ptr(i, j) })
        } else {
            None
        }
    }

    /// The transpose: no data moves, the shape and strides swap.
    #[inline]
    pub fn t(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    /// The `rows × cols` block whose top-left element is `(i, j)`.
    ///
    /// # Panics
    ///
    /// If the block does not fit in `self`.
    #[inline]
    pub fn block(self, i: usize, j: usize, rows: usize, cols: usize) -> Self {
        assert!(
            contains((self.rows, self.cols), i, j, rows, cols),
            "block out of bounds"
        );
        // Wrapping: an empty block may start past the end of the slice.
        let offset = i
            .wrapping_mul(self.rs)
            .wrapping_add(j.wrapping_mul(self.cs));
        let ptr = self.ptr.wrapping_add(offset);
        Self {
            ptr,
            rows,
            cols,
            ..self
        }
    }

    /// Pointer to element `(i, j)`.
    ///
    /// # Safety
    ///
    /// `i < rows` and `j < cols`.
    #[inline(always)]
    pub(crate) unsafe fn ptr(self, i: usize, j: usize) -> *const T {
        debug_assert!(i < self.rows && j < self.cols);
        // SAFETY: the element is in bounds (see the module docs).
        unsafe { self.ptr.add(i * self.rs + j * self.cs) }
    }
}

/// A mutable matrix over a slice: a [`MatRef`] that can be written.
///
/// Not `Copy`, as it is the only access to its elements; to use one several
/// times, take a [`block`](Self::block) of all of it, which borrows it.
#[derive(Debug)]
pub struct MatMut<'a, T> {
    ptr: *mut T,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) rs: usize,
    pub(crate) cs: usize,
    _data: PhantomData<&'a mut [T]>,
}

impl<'a, T> MatMut<'a, T> {
    /// The first elements of `data` as a `rows × cols` matrix, rows `rs`
    /// elements apart and columns `cs` apart. `data` may be longer than the
    /// matrix needs; elements between its rows or columns are left alone.
    ///
    /// # Panics
    ///
    /// If an element of the matrix would fall outside `data`, or if the
    /// strides interleave its rows and its columns: each row must end before
    /// the next one starts (`rs > (cols − 1) · cs`), or each column
    /// (`cs > (rows − 1) · rs`), and no stride may be 0 along a dimension
    /// longer than 1. Two elements of the matrix could otherwise be the same
    /// one of `data`.
    #[inline]
    pub fn new(data: &'a mut [T], rows: usize, cols: usize, rs: usize, cs: usize) -> Self {
        assert!(
            fits(data.len(), rows, cols, rs, cs),
            "matrix view out of bounds"
        );
        assert!(
            distinct(rows, cols, rs, cs),
            "matrix strides overlap or interleave"
        );
        Self {
            ptr: data.as_mut_ptr(),
            rows,
            cols,
            rs,
            cs,
            _data: PhantomData,
        }
    }

    /// `data` as a row-major `rows × cols` matrix: element `(i, j)` is at
    /// index `i · cols + j`.
    ///
    /// # Panics
    ///
    /// If `data` is shorter than `rows · cols`.
    #[inline]
    pub fn row_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
        Self::new(data, rows, cols, cols, 1)
    }

    /// `data` as a column-major `rows × cols` matrix: element `(i, j)` is at
    /// index `i + j · rows`.
    ///
    /// # Panics
    ///
    /// If `data` is shorter than `rows · cols`.
    #[inline]
    pub fn col_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
        Self::new(data, rows, cols, 1, rows)
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The transpose: no data moves, the shape and strides swap.
    #[inline]
    pub fn t(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    /// Pointer to element `(i, j)`.
    ///
    /// # Safety
    ///
    /// `i < rows` and `j < cols`.
    #[inline(always)]
    pub(crate) unsafe fn ptr(&mut self, i: usize, j: usize) -> *mut T {
        debug_assert!(i < self.rows && j < self.cols);
        // SAFETY: the element is in bounds (see the module docs).
        unsafe { self.ptr.add(i * self.rs + j * self.cs) }
    }

    /// The `rows × cols` block whose top-left element is `(i, j)`, borrowed
    /// from `self`.
    ///
    /// # Panics
    ///
    /// If the block does not fit in `self`.
    #[inline]
    pub fn block(&mut self, i: usize, j: usize, rows: usize, cols: usize) -> MatMut<'_, T> {
        assert!(
            contains((self.rows, self.cols), i, j, rows, cols),
            "block out of bounds"
        );
        // Wrapping: an empty block may start past the end of the slice.
        let offset = i
            .wrapping_mul(self.rs)
            .wrapping_add(j.wrapping_mul(self.cs));
        let ptr = self.ptr.wrapping_add(offset);
        MatMut {
            ptr,
            rows,
            cols,
            rs: self.rs,
            cs: self.cs,
            _data: PhantomData,
        }
    }

    /// Splits off the first `rows` rows: `(rows 0..rows, the others)`.
    ///
    /// # Panics
    ///
    /// If `rows > self.rows`.
    #[cfg(feature = "rayon")]
    pub(crate) fn split_at_row(self, rows: usize) -> (Self, Self) {
        assert!(rows <= self.rows, "split out of bounds");
        // `wrapping_add`: an empty bottom part may start one past the end.
        let rest = self.ptr.wrapping_add(rows * self.rs);
        let rest = Self {
            ptr: rest,
            rows: self.rows - rows,
            ..self
        };
        // The two parts have no element in common (see `distinct`), so each
        // is the only access to its own.
        (Self { rows, ..self }, rest)
    }

    /// Splits off the first `cols` columns: `(columns 0..cols, the others)`.
    ///
    /// # Panics
    ///
    /// If `cols > self.cols`.
    #[cfg(feature = "rayon")]
    pub(crate) fn split_at_col(self, cols: usize) -> (Self, Self) {
        let (left, right) = self.t().split_at_row(cols);
        (left.t(), right.t())
    }

    /// `self = β · self` on the elements of `part`; zeros, without reading, if
    /// `beta` is `None`.
    #[inline(always)]
    pub(crate) fn scale(&mut self, beta: Option<T>, part: Part)
    where
        T: Copy + Default + core::ops::Mul<Output = T>,
    {
        if self.rs == 1 && self.rows > 0 && part == Part::All {
            for j in 0..self.cols {
                // SAFETY: column `j` is `rows` elements at unit stride, and
                // nothing else refers to them.
                let column = unsafe { core::slice::from_raw_parts_mut(self.ptr(0, j), self.rows) };
                match beta {
                    Some(beta) => column.iter_mut().for_each(|x| *x = beta * *x),
                    None => column.fill(T::default()),
                }
            }
            return;
        }
        for j in 0..self.cols {
            for i in part.rows_of(j, self.rows) {
                // SAFETY: `i < rows`, `j < cols`.
                unsafe {
                    let x = self.ptr(i, j);
                    *x = beta.map_or(T::default(), |beta| beta * *x);
                }
            }
        }
    }
}

// SAFETY: a view is a borrowed slice with a shape; it can cross threads
// whenever the slice reference can.
unsafe impl<T: Sync> Send for MatRef<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for MatRef<'_, T> {}
// SAFETY: a `MatMut` is the only access to its elements, like `&mut [T]`.
unsafe impl<T: Send> Send for MatMut<'_, T> {}
// SAFETY: as above; a shared `MatMut` gives no access to its elements.
unsafe impl<T: Sync> Sync for MatMut<'_, T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_and_block_address_the_right_elements() {
        // 2 × 3 row-major.
        let data = [0, 1, 2, 3, 4, 5];
        let a = MatRef::row_major(&data, 2, 3);
        let at = a.t();
        assert_eq!((at.rows, at.cols), (3, 2));
        // SAFETY: (2, 1) is inside the 3 × 2 transpose.
        assert_eq!(unsafe { *at.ptr(2, 1) }, 5);
        let b = a.block(1, 1, 1, 2);
        // SAFETY: (0, 1) is inside the 1 × 2 block.
        assert_eq!(unsafe { *b.ptr(0, 1) }, 5);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn rejects_views_past_the_slice() {
        MatRef::new(&[0.0_f32; 5], 2, 3, 3, 1);
    }

    #[test]
    fn empty_views_fit_anything() {
        MatRef::<f32>::new(&[], 0, 7, 7, 1);
        MatRef::<f32>::new(&[], 7, 0, 1, 7);
        MatMut::<f32>::new(&mut [], 7, 0, 0, 0);
        // Offsets that overflow, of blocks with no element.
        let huge = MatRef::<f32>::new(&[], usize::MAX, 0, usize::MAX, 1);
        huge.block(usize::MAX, 0, 0, 0);
    }

    #[test]
    fn get_checks_bounds() {
        let data = [0, 1, 2, 3, 4, 5];
        let a = MatRef::col_major(&data, 2, 3);
        assert_eq!(a.get(1, 2), Some(&5));
        assert_eq!(a.get(0, 1), Some(&2));
        assert_eq!((a.get(2, 0), a.get(0, 3)), (None, None));
    }

    /// `MatMut::new` accepts only strides under which every element is a
    /// different one, checked by listing the elements.
    #[test]
    fn mutable_views_do_not_alias() {
        let mut data = [0u8; 64];
        let mut accepted = 0;
        for (rows, cols) in [(1, 1), (1, 4), (4, 1), (2, 3), (3, 2), (4, 4)] {
            for rs in 0..=9 {
                for cs in 0..=9 {
                    if !distinct(rows, cols, rs, cs) {
                        continue;
                    }
                    accepted += 1;
                    let mut seen = [false; 64];
                    let mut m = MatMut::new(&mut data, rows, cols, rs, cs);
                    let base = m.ptr;
                    for i in 0..rows {
                        for j in 0..cols {
                            // SAFETY: inside the matrix.
                            let at = unsafe { m.ptr(i, j).offset_from(base) } as usize;
                            assert!(!seen[at], "{rows}×{cols}, strides {rs}, {cs}");
                            seen[at] = true;
                        }
                    }
                }
            }
        }
        assert!(accepted > 100, "{accepted}");
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn rejects_a_zero_row_stride() {
        MatMut::new(&mut [0.0_f32; 8], 2, 3, 0, 1);
    }

    #[test]
    #[should_panic(expected = "overlap")]
    fn rejects_overlapping_rows() {
        MatMut::new(&mut [0.0_f32; 8], 3, 3, 2, 1);
    }

    #[test]
    #[should_panic(expected = "block out of bounds")]
    fn rejects_a_block_whose_end_overflows() {
        MatRef::row_major(&[0.0_f32; 4], 2, 2).block(usize::MAX, 0, 2, 1);
    }

    #[test]
    #[should_panic(expected = "block out of bounds")]
    fn rejects_a_mutable_block_whose_end_overflows() {
        MatMut::row_major(&mut [0.0_f32; 4], 2, 2).block(0, usize::MAX, 1, 2);
    }
}
