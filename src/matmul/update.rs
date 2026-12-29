//! What a product does to its destination: [`Update`].

use super::view::MatMut;

/// `dst = α · lhs · rhs + β · dst`, on [part](Part) of `dst`.
///
/// `α` and `β` stay out of the kernel, which only stores or adds: in it, they
/// slow every product down, those with `α = 1` included. `α` multiplies `rhs`
/// as it is packed, and `β` multiplies a few columns of `dst` right before
/// their tiles are added.
#[derive(Clone, Copy, Debug)]
pub struct Update<T> {
    pub(crate) alpha: T,
    /// `β`, unless it is 0 or 1, which `accum` says.
    pub(crate) scale: Option<T>,
    pub(crate) accum: Accum,
    pub(crate) part: Part,
}

/// What the kernel does with a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    /// Store it: `β = 0`. `dst` is never read, so its NaNs do not matter.
    Replace,
    /// Add it to `dst`, already multiplied by `β`.
    Add,
}

/// The elements of the destination that are written.
///
/// A triangle is given by an offset `d`, so that a block of it is one too:
/// see [`Update::at`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Every element.
    All,
    /// The elements `(i, j)` with `i + d ≥ j`: for `d = 0`, those on and
    /// below the diagonal.
    Lower(isize),
    /// The elements `(i, j)` with `i + d ≤ j`: for `d = 0`, those on and
    /// above the diagonal.
    Upper(isize),
}

/// How much of a block [`Part`] keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cover {
    All,
    Some,
    None,
}

impl<T: super::MatMulElement> Update<T> {
    pub(crate) fn new(alpha: T, beta: T, part: Part) -> Self {
        let zero = beta == T::default();
        Self {
            alpha,
            scale: (!zero && beta != T::ONE).then_some(beta),
            accum: if zero { Accum::Replace } else { Accum::Add },
            part,
        }
    }
}

impl<T: super::MatMulElement> Update<T> {
    /// `dst = β · dst`, on the part to update: what is left to do when there
    /// is nothing to multiply.
    pub(crate) fn without_product(self, mut dst: MatMut<'_, T>) {
        if self.scale.is_some() || self.accum == Accum::Replace {
            dst.scale(self.scale, self.part);
        }
    }
}

impl<T> Update<T> {
    /// The update of the block of `dst` whose top-left element is `(i, j)`.
    #[inline(always)]
    pub(crate) fn at(self, i: usize, j: usize) -> Self {
        // Indices of existing elements fit an `isize`.
        let shift = |d: isize| d + i as isize - j as isize;
        let part = match self.part {
            Part::All => Part::All,
            Part::Lower(d) => Part::Lower(shift(d)),
            Part::Upper(d) => Part::Upper(shift(d)),
        };
        Self { part, ..self }
    }

    /// The update of the passes over `k` after the first, which add to it.
    #[inline(always)]
    pub(crate) fn then_add(self) -> Self {
        Self {
            scale: None,
            accum: Accum::Add,
            ..self
        }
    }
}

impl Part {
    /// Whether element `(i, j)` is written.
    #[inline(always)]
    pub(crate) fn keeps(self, i: usize, j: usize) -> bool {
        let below = i as isize - j as isize;
        match self {
            Part::All => true,
            Part::Lower(d) => below + d >= 0,
            Part::Upper(d) => below + d <= 0,
        }
    }

    /// The rows of column `j`, among the first `rows`, that are written.
    #[inline(always)]
    pub(crate) fn rows_of(self, j: usize, rows: usize) -> core::ops::Range<usize> {
        let j = j as isize;
        let clamp = |i: isize| i.max(0).min(rows as isize) as usize;
        match self {
            Part::All => 0..rows,
            Part::Lower(d) => clamp(j - d)..rows,
            Part::Upper(d) => 0..clamp(j - d + 1),
        }
    }

    /// How much of the first `rows × cols` elements is written; both are
    /// positive.
    #[inline(always)]
    pub(crate) fn cover(self, rows: usize, cols: usize) -> Cover {
        // The corners furthest above and below the diagonal.
        let corners = (self.keeps(0, cols - 1), self.keeps(rows - 1, 0));
        match (self, corners) {
            (Part::All, _) | (_, (true, true)) => Cover::All,
            (_, (false, false)) => Cover::None,
            _ => Cover::Some,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_agrees_with_keeps() {
        for d in -7..=7 {
            for part in [Part::All, Part::Lower(d), Part::Upper(d)] {
                for rows in 1..6 {
                    for cols in 1..6 {
                        let kept = (0..rows)
                            .flat_map(|i| (0..cols).map(move |j| (i, j)))
                            .filter(|&(i, j)| part.keeps(i, j))
                            .count();
                        for j in 0..cols {
                            let range = part.rows_of(j, rows);
                            assert!((0..rows).all(|i| range.contains(&i) == part.keeps(i, j)));
                        }
                        let want = match kept {
                            0 => Cover::None,
                            n if n == rows * cols => Cover::All,
                            _ => Cover::Some,
                        };
                        assert_eq!(part.cover(rows, cols), want, "{part:?} {rows}×{cols}");
                    }
                }
            }
        }
    }
}
