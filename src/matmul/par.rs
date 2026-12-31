//! [`ParSliceMatMul`]: [`SliceMatMul`](super::SliceMatMul) on several
//! threads.
//!
//! A product runs the packed loop nest with its two outer loops (over
//! blocks of `B`) on the calling thread. Each block of `B` is packed once,
//! by all threads, then shared: rayon runs one task per `mc`-row block of
//! `A` and chunk of the block's columns, each packing its rows of `A` and
//! computing its tiles of `C`. Tasks share no element of `C`; the only
//! barrier is between passes over `k`. Matrix–vector products, which do not
//! pack, are cut into tiles of `C` instead.
//!
//! Every element of `C` gets the multiply-adds the single-threaded product
//! gives it, in the same order: the same kernel, and `kc` depends on `k`
//! alone. The results are therefore the same, bit for bit.

use alloc::vec;
use alloc::vec::Vec;

use rayon::prelude::*;

use core::mem::MaybeUninit;

use super::blocking::Blocking;
use super::driver::{AlignedBuf, blocks};
use super::update::{Cover, Part, Update};
use super::view::{MatMut, MatRef};
use super::{MatMulElement, Product, Strategy, row_major};

/// The matrix products of [`SliceMatMul`](crate::SliceMatMul) on several
/// threads, for `[f32]` and `[f64]` (with the `rayon` feature).
///
/// Products of fewer than [`PARALLEL_MATMUL_THRESHOLD`] multiply-adds
/// (`m · k · n`), or half as many for a matrix–vector product, run on the
/// calling thread. The results are the same, bit
/// for bit, as `SliceMatMul`'s, and so are the panics.
///
/// ```
/// use simdly::ParSliceMatMul;
///
/// let n = 512;
/// let a = vec![1.0_f32; n * n];
/// let c = a.par_matmul(&a, n, n, n);
/// assert!(c.iter().all(|&x| x == n as f32));
/// ```
///
/// On CPUs with performance and efficiency cores, the efficiency cores and
/// the second thread of each core can slow a product down; a rayon pool of
/// one thread per performance core is usually fastest.
pub trait ParSliceMatMul<T>: crate::ops::sealed::Sealed {
    /// [`SliceMatMul::matmul`](crate::SliceMatMul::matmul) on several threads.
    fn par_matmul(&self, rhs: &[T], m: usize, k: usize, n: usize) -> Vec<T>;

    /// [`SliceMatMul::matmul_into`](crate::SliceMatMul::matmul_into) on
    /// several threads.
    fn par_matmul_into(&self, rhs: &[T], out: &mut [T], m: usize, k: usize, n: usize);

    /// [`SliceMatMul::matmul_add_into`](crate::SliceMatMul::matmul_add_into)
    /// on several threads.
    fn par_matmul_add_into(&self, rhs: &[T], out: &mut [T], m: usize, k: usize, n: usize);
}

/// `m · k · n` above which [`ParSliceMatMul`] splits a product across
/// threads: a 128 × 128 by 128 × 128 product. Below it, starting threads
/// costs more than it saves. Matrix–vector products are split from half of it:
/// each multiply-add takes longer, as it reads a new element of the matrix.
pub const PARALLEL_MATMUL_THRESHOLD: usize = 128 * 128 * 128;

/// The tiles of a matrix–vector product are multiples of this many elements
/// long, a multiple of every register's width.
const TILE_MULTIPLE: usize = 96;

/// Tasks per thread: enough for rayon to balance unequal cores.
const TASKS_PER_THREAD: usize = 4;

impl<T: MatMulElement> Product<'_, T> {
    /// Runs it on several threads if it is large enough.
    pub(crate) fn par_run(self) {
        let (m, n, k) = (self.dst.rows, self.dst.cols, self.lhs.cols);
        let work = m.saturating_mul(k).saturating_mul(n);
        let work = match self.update.part {
            Part::All => work,
            Part::Lower(_) | Part::Upper(_) => work / 2,
        };
        let threshold = match self.strategy {
            Strategy::Row | Strategy::Column => PARALLEL_MATMUL_THRESHOLD / 2,
            Strategy::Packed(_) => PARALLEL_MATMUL_THRESHOLD,
        };
        let threads = rayon::current_num_threads();
        if threads == 1 || work <= threshold {
            return self.run();
        }
        let tasks = threads * TASKS_PER_THREAD;
        match self.strategy {
            Strategy::Row | Strategy::Column => {
                let tile = (m.max(n).div_ceil(tasks)).next_multiple_of(TILE_MULTIPLE);
                par_vector(self, tile);
            }
            Strategy::Packed(blocking) => {
                let (mr, nr) = T::tile();
                let blocking =
                    blocking.unwrap_or_else(|| Blocking::new(m, n, k, mr, nr, size_of::<T>()));
                par_packed(self.dst, self.lhs, self.rhs, self.update, blocking, tasks);
            }
        }
    }
}

/// The packed loop nest on several threads (see the module docs), in about
/// `tasks` tasks per pass over `k`.
fn par_packed<T>(
    mut dst: MatMut<'_, T>,
    lhs: MatRef<'_, T>,
    rhs: MatRef<'_, T>,
    update: Update<T>,
    Blocking { mc, kc, nc }: Blocking,
    tasks: usize,
) where
    T: MatMulElement,
{
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    if m == 0 || n == 0 || k == 0 {
        // Nothing to pack: the single-threaded code handles it.
        return T::gemm(dst, lhs, rhs, update, Strategy::Packed(None));
    }
    let (_, nr) = T::tile();
    let mut rhs_pack = AlignedBuf::<T>::new(nc.min(n).next_multiple_of(nr) * kc.min(k));

    for (jc, nb) in blocks(n, nc) {
        for (pc, kb) in blocks(k, kc) {
            // The first pass applies `β`; the later ones add.
            let update = if pc == 0 { update } else { update.then_add() };
            let packed = pack_shared(
                rhs_pack.as_mut_slice(),
                rhs.block(pc, jc, kb, nb),
                update.alpha,
                nr,
                tasks,
            );

            // Tasks: `mc` rows by a chunk of columns, as few chunks as give
            // `tasks` tasks (each chunk packs the rows of `lhs` again).
            let row_blocks = m.div_ceil(mc);
            let chunks = tasks.div_ceil(row_blocks).min(nb.div_ceil(nr));
            let chunk = nb.div_ceil(chunks).next_multiple_of(nr);
            let mut work = Vec::new();
            let mut columns = dst.block(0, jc, m, nb);
            for (j0, cols) in blocks(nb, chunk) {
                let (mut strip, right) = columns.split_at_col(cols);
                columns = right;
                for (i0, rows) in blocks(m, mc) {
                    let (tile, below) = strip.split_at_row(rows);
                    strip = below;
                    let update = update.at(i0, jc + j0);
                    if update.part.cover(rows, cols) != Cover::None {
                        work.push((i0, j0, tile, update));
                    }
                }
            }
            work.into_par_iter().for_each(|(i0, j0, tile, update)| {
                let (rows, cols) = (tile.rows, tile.cols);
                // Panels `j0 / NR ..` of the packed block (`j0` is a multiple
                // of `NR`).
                let panels = &packed[j0 * kb..(j0 + cols.next_multiple_of(nr)) * kb];
                T::multiply_packed(tile, lhs.block(i0, pc, rows, kb), panels, update, mc);
            });
        }
    }
}

/// Packs `α ·` the `kb × nb` block `src` into `NR`-wide panels at the start of
/// `dst`, the panels split among about `tasks` rayon tasks; returns them.
fn pack_shared<'a, T>(
    dst: &'a mut [MaybeUninit<T>],
    src: MatRef<'_, T>,
    alpha: T,
    nr: usize,
    tasks: usize,
) -> &'a [T]
where
    T: MatMulElement,
{
    let (kb, nb) = (src.rows, src.cols);
    let len = nb.next_multiple_of(nr) * kb;
    let width = nb.div_ceil(nr).div_ceil(tasks.max(1)) * nr;
    dst[..len]
        .par_chunks_mut(width * kb)
        .enumerate()
        .for_each(|(t, chunk)| {
            let j0 = t * width;
            T::pack_rhs(chunk, src.block(0, j0, kb, width.min(nb - j0)), alpha);
        });
    // SAFETY: the chunks cover the `len` elements, and each `pack_rhs`
    // wrote all of its chunk: the panels of `width.min(nb − j0)` columns,
    // padding included, are exactly the chunk's length (`j0` is a multiple
    // of `NR`). `MaybeUninit<T>` has the layout of `T`.
    unsafe { &*(core::ptr::from_ref(&dst[..len]) as *const [T]) }
}

/// A matrix–vector product, which does not pack, as tiles of `tile` elements
/// of the vector `dst`, one rayon task each. All use the strategy of the whole
/// product, so each element gets the same operations.
fn par_vector<T: MatMulElement>(product: Product<'_, T>, tile: usize) {
    let Product {
        dst,
        lhs,
        rhs,
        update,
        strategy,
    } = product;
    let k = lhs.cols;
    let mut tiles = Vec::new();
    let mut rest = dst;
    if let Strategy::Row = strategy {
        for (j0, cols) in blocks(rest.cols, tile) {
            let (left, right) = rest.split_at_col(cols);
            rest = right;
            tiles.push((left, lhs, rhs.block(0, j0, k, cols)));
        }
    } else {
        for (i0, rows) in blocks(rest.rows, tile) {
            let (top, below) = rest.split_at_row(rows);
            rest = below;
            tiles.push((top, lhs.block(i0, 0, rows, k), rhs));
        }
    }
    tiles
        .into_par_iter()
        .for_each(|(dst, lhs, rhs)| T::gemm(dst, lhs, rhs, update, strategy));
}

macro_rules! par_matmul {
    ($($T:ty),*) => {
        $(
            impl ParSliceMatMul<$T> for [$T] {
                fn par_matmul(&self, rhs: &[$T], m: usize, k: usize, n: usize) -> Vec<$T> {
                    let mut out = vec![0.0; m.checked_mul(n).expect("matrix size overflows usize")];
                    self.par_matmul_into(rhs, &mut out, m, k, n);
                    out
                }

                fn par_matmul_into(&self, rhs: &[$T], out: &mut [$T], m: usize, k: usize, n: usize) {
                    if let Some(product) = row_major(self, rhs, 0.0, out, (m, k, n)) {
                        product.par_run();
                    }
                }

                fn par_matmul_add_into(&self, rhs: &[$T], out: &mut [$T], m: usize, k: usize, n: usize) {
                    if let Some(product) = row_major(self, rhs, 1.0, out, (m, k, n)) {
                        product.par_run();
                    }
                }
            }
        )*
    };
}

par_matmul!(f32, f64);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SliceMatMul;
    use crate::testing::assert_same;

    fn random(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    /// Small tiles of matrix–vector products give the single-threaded results
    /// bit for bit, both ways round.
    fn tiles_match_serial<T>(convert: fn(f64) -> T)
    where
        T: MatMulElement + crate::testing::TestFloat,
    {
        let mut seed = 1;
        for (m, k, n) in [(1, 37, 50), (50, 37, 1), (1, 5, 130), (97, 70, 1)] {
            for tile in [1, 7, 16, 96] {
                for (alpha, beta) in [(1.0, 0.0), (1.0, 1.0), (0.3, -0.7)] {
                    seed += 1;
                    let a: Vec<T> = random(m * k, seed).into_iter().map(convert).collect();
                    let b: Vec<T> = random(k * n, !seed).into_iter().map(convert).collect();
                    let c0: Vec<T> = random(m * n, seed ^ 7).into_iter().map(convert).collect();
                    // Row-major, then column-major operands.
                    for column_major in [false, true] {
                        let view = |x, rows, cols| {
                            if column_major {
                                MatRef::col_major(x, rows, cols)
                            } else {
                                MatRef::row_major(x, rows, cols)
                            }
                        };
                        let mut results = [c0.clone(), c0.clone()];
                        for (parallel, c) in [false, true].into_iter().zip(&mut results) {
                            let product = Product::gemm(
                                convert(alpha),
                                view(&a, m, k),
                                view(&b, k, n),
                                convert(beta),
                                MatMut::row_major(c, m, n),
                            )
                            .unwrap();
                            assert!(!matches!(product.strategy, Strategy::Packed(_)));
                            if parallel {
                                par_vector(product, tile);
                            } else {
                                product.run();
                            }
                        }
                        let what = std::format!("{m}×{k}×{n} tiles {tile} {alpha} {beta}");
                        assert_same(&results[1], &results[0], &what);
                    }
                }
            }
        }
    }

    #[test]
    fn tiles_match_serial_f32() {
        tiles_match_serial::<f32>(|x| x as f32);
    }

    #[test]
    fn tiles_match_serial_f64() {
        tiles_match_serial::<f64>(|x| x);
    }

    /// The shared-packing nest with small blocks and any number of tasks
    /// gives the single-threaded nest's results with the same blocks, bit
    /// for bit.
    fn packed_matches_serial<T>(convert: fn(f64) -> T)
    where
        T: MatMulElement + crate::testing::TestFloat,
    {
        let blockings = [
            Blocking {
                mc: 32,
                kc: 7,
                nc: 24,
            },
            Blocking {
                mc: 5,
                kc: 64,
                nc: 12,
            },
            Blocking {
                mc: 128,
                kc: 512,
                nc: 4096,
            },
        ];
        let mut seed = 100;
        for (m, k, n) in [
            (2, 2, 2),
            (23, 40, 41),
            (97, 70, 61),
            (64, 30, 200),
            (130, 9, 3),
        ] {
            for blocking in blockings {
                for tasks in [1, 3, 50] {
                    seed += 1;
                    let a: Vec<T> = random(m * k, seed).into_iter().map(convert).collect();
                    let b: Vec<T> = random(k * n, !seed).into_iter().map(convert).collect();
                    let c0: Vec<T> = random(m * n, seed ^ 7).into_iter().map(convert).collect();
                    let (av, bv) = (MatRef::row_major(&a, m, k), MatRef::row_major(&b, k, n));
                    let updates = [
                        (1.0, 0.0, Part::All),
                        (1.0, 1.0, Part::Lower(0)),
                        (0.3, -0.7, Part::Upper(0)),
                    ];
                    for (alpha, beta, part) in updates {
                        let update = Update::new(convert(alpha), convert(beta), part);
                        let mut serial = c0.clone();
                        let dst = MatMut::row_major(&mut serial, m, n).t();
                        T::gemm(
                            dst,
                            bv.t(),
                            av.t(),
                            update,
                            Strategy::Packed(Some(blocking)),
                        );
                        let mut parallel = c0.clone();
                        let dst = MatMut::row_major(&mut parallel, m, n).t();
                        par_packed(dst, bv.t(), av.t(), update, blocking, tasks);
                        let what = std::format!("{m}×{k}×{n} {blocking:?} {tasks} tasks {part:?}");
                        assert_same(&parallel, &serial, &what);
                    }
                }
            }
        }
    }

    #[test]
    fn packed_matches_serial_f32() {
        packed_matches_serial::<f32>(|x| x as f32);
    }

    #[test]
    fn packed_matches_serial_f64() {
        packed_matches_serial::<f64>(|x| x);
    }

    #[test]
    fn large_product_matches_serial() {
        let (m, k, n) = (300, 200, 500);
        let a: Vec<f32> = random(m * k, 1).into_iter().map(|x| x as f32).collect();
        let b: Vec<f32> = random(k * n, 2).into_iter().map(|x| x as f32).collect();
        assert_same(
            &a.par_matmul(&b, m, k, n),
            &a.matmul(&b, m, k, n),
            "par_matmul",
        );
        // k > 512: several passes over `k`, with the barrier between them.
        let (m, k, n) = (130, 1100, 170);
        let a: Vec<f64> = random(m * k, 3);
        let b: Vec<f64> = random(k * n, 4);
        let mut c = random(m * n, 5);
        let mut want = c.clone();
        a.par_matmul_add_into(&b, &mut c, m, k, n);
        a.matmul_add_into(&b, &mut want, m, k, n);
        assert_same(&c, &want, "par_matmul_add_into");
        // Matrix–vector, through the tiles.
        let (m, k) = (3000, 900);
        let a: Vec<f32> = random(m * k, 6).into_iter().map(|x| x as f32).collect();
        let x: Vec<f32> = random(k, 7).into_iter().map(|x| x as f32).collect();
        assert_same(
            &a.par_matmul(&x, m, k, 1),
            &a.matmul(&x, m, k, 1),
            "par gemv",
        );
    }

    /// The public functions, above the threshold.
    #[test]
    fn par_gemm_and_syrk_match_serial() {
        use crate::matrix::{gemm, par_gemm, par_syrk_lower, syrk_lower};
        let (k, n) = (150, 210);
        let a = random(k * n, 8);
        let a = MatRef::col_major(&a, k, n);
        let c0 = random(n * n, 9);
        let (mut serial, mut parallel) = (c0.clone(), c0.clone());
        gemm(0.3, a.t(), a, 1.5, MatMut::row_major(&mut serial, n, n));
        par_gemm(0.3, a.t(), a, 1.5, MatMut::row_major(&mut parallel, n, n));
        assert_same(&parallel, &serial, "par_gemm");
        let (mut serial, mut parallel) = (c0.clone(), c0.clone());
        syrk_lower(0.3, a, 1.5, MatMut::row_major(&mut serial, n, n));
        par_syrk_lower(0.3, a, 1.5, MatMut::row_major(&mut parallel, n, n));
        assert_same(&parallel, &serial, "par_syrk_lower");
    }

    /// Matrix–vector products on both sides of their own threshold.
    #[test]
    fn par_matrix_vector_matches_serial() {
        let below = (PARALLEL_MATMUL_THRESHOLD / 2).isqrt();
        for n in [below, below + 1] {
            let (a, x) = (random(n * n, 10), random(n, 11));
            let what = std::format!("{n}×{n}");
            assert_same(&a.par_matmul(&x, n, n, 1), &a.matmul(&x, n, n, 1), &what);
            assert_same(&x.par_matmul(&a, 1, n, n), &x.matmul(&a, 1, n, n), &what);
        }
    }

    #[test]
    #[should_panic(expected = "length is not m · n")]
    fn rejects_a_short_output() {
        [1.0_f32; 6].par_matmul_into(&[1.0; 6], &mut [0.0; 3], 2, 3, 2);
    }
}
