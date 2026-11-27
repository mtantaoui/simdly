//! Strided matrix views: element `(i, j)` lives at `ptr + i·rs + j·cs`.
//!
//! A view is checked once, when it is made from a slice: every `(i, j)` with
//! `i < rows` and `j < cols` is then in bounds, and [`t`](MatRef::t) and
//! [`block`](MatRef::block) keep it so. The loop nest can therefore index
//! with raw pointers and no further checks.

use core::marker::PhantomData;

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

/// A read-only strided matrix.
pub(crate) struct MatRef<'a, T> {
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
    /// A view of `data` with the given shape and strides.
    ///
    /// # Panics
    ///
    /// If an element of the view would fall outside `data`.
    pub(crate) fn new(data: &'a [T], rows: usize, cols: usize, rs: usize, cs: usize) -> Self {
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

    /// `data` as a row-major `rows × cols` matrix.
    pub(crate) fn row_major(data: &'a [T], rows: usize, cols: usize) -> Self {
        Self::new(data, rows, cols, cols, 1)
    }

    /// The transpose: no data moves, the shape and strides swap.
    pub(crate) fn t(self) -> Self {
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
    pub(crate) fn block(self, i: usize, j: usize, rows: usize, cols: usize) -> Self {
        assert!(
            i + rows <= self.rows && j + cols <= self.cols,
            "block out of bounds"
        );
        // `wrapping_add`: an empty block may start one past the end.
        let ptr = self.ptr.wrapping_add(i * self.rs + j * self.cs);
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

/// A mutable strided matrix. Not `Copy`: it is the only access to its
/// elements.
pub(crate) struct MatMut<'a, T> {
    ptr: *mut T,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) rs: usize,
    pub(crate) cs: usize,
    _data: PhantomData<&'a mut [T]>,
}

impl<'a, T> MatMut<'a, T> {
    /// A view of `data` with the given shape and strides.
    ///
    /// The strides must not make two elements alias; the views made in this
    /// crate are row-major or column-major blocks.
    ///
    /// # Panics
    ///
    /// If an element of the view would fall outside `data`.
    pub(crate) fn new(data: &'a mut [T], rows: usize, cols: usize, rs: usize, cs: usize) -> Self {
        assert!(
            fits(data.len(), rows, cols, rs, cs),
            "matrix view out of bounds"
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

    /// `data` as a row-major `rows × cols` matrix.
    pub(crate) fn row_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
        Self::new(data, rows, cols, cols, 1)
    }

    /// The transpose.
    pub(crate) fn t(self) -> Self {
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
    pub(crate) fn block(&mut self, i: usize, j: usize, rows: usize, cols: usize) -> MatMut<'_, T> {
        assert!(
            i + rows <= self.rows && j + cols <= self.cols,
            "block out of bounds"
        );
        // `wrapping_add`: an empty block may start one past the end.
        let ptr = self.ptr.wrapping_add(i * self.rs + j * self.cs);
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
        // The two parts have no element in common (the views made in this
        // crate do not alias), so each is the only access to its own.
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

    /// Sets every element to `value`.
    pub(crate) fn fill(&mut self, value: T)
    where
        T: Copy,
    {
        for j in 0..self.cols {
            for i in 0..self.rows {
                // SAFETY: `i < rows`, `j < cols`.
                unsafe { self.ptr(i, j).write(value) };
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
    }
}
