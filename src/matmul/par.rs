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
use super::view::{MatMut, MatRef};
use super::{Accum, MatMulElement, Strategy, check_shapes, row_major};

/// The matrix products of [`SliceMatMul`](crate::SliceMatMul) on several
/// threads, for `[f32]` and `[f64]` (with the `rayon` feature).
///
/// Products of fewer than [`PARALLEL_MATMUL_THRESHOLD`] multiply-adds
/// (`m · k · n`) run on the calling thread. The results are the same, bit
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
/// costs more than it saves.
pub const PARALLEL_MATMUL_THRESHOLD: usize = 128 * 128 * 128;

/// Tile sides of a matrix–vector product are multiples of this many
/// elements, a multiple of every kernel's `MR` and `NR`.
const TILE_MULTIPLE: usize = 96;

/// Tasks per thread: enough for rayon to balance unequal cores.
const TASKS_PER_THREAD: usize = 4;

/// The row-major product `out = a · b` (or `out += a · b`) on several
/// threads.
fn par_row_major<T>(a: &[T], b: &[T], out: &mut [T], m: usize, k: usize, n: usize, accum: Accum)
where
    T: MatMulElement + Send + Sync,
{
    check_shapes(a.len(), b.len(), out.len(), m, k, n);
    let threads = rayon::current_num_threads();
    if threads == 1 || m.saturating_mul(k).saturating_mul(n) <= PARALLEL_MATMUL_THRESHOLD {
        return row_major(a, b, out, m, k, n, accum);
    }
    let tasks = threads * TASKS_PER_THREAD;
    if m == 1 || n == 1 {
        let tile = tile_shape(m, n, tasks);
        return par_tiles(a, b, out, (m, k, n), accum, tile);
    }
    // As in `row_major`: `outᵀ = bᵀ · aᵀ`, `n × m`, column-major.
    let (a, b) = (MatRef::row_major(a, m, k), MatRef::row_major(b, k, n));
    let out = MatMut::row_major(out, m, n);
    let (mr, nr) = T::tile();
    let blocking = Blocking::new(n, m, k, mr, nr, size_of::<T>());
    par_packed(out.t(), b.t(), a.t(), accum, blocking, tasks);
}

/// The packed loop nest on several threads (see the module docs): `dst =
/// lhs · rhs` or `dst += lhs · rhs`, `dst` with a unit row stride, in about
/// `tasks` tasks per pass over `k`.
fn par_packed<T>(
    mut dst: MatMut<'_, T>,
    lhs: MatRef<'_, T>,
    rhs: MatRef<'_, T>,
    accum: Accum,
    Blocking { mc, kc, nc }: Blocking,
    tasks: usize,
) where
    T: MatMulElement + Send + Sync,
{
    let (m, n, k) = (dst.rows, dst.cols, lhs.cols);
    if m == 0 || n == 0 || k == 0 {
        // Nothing to pack: the single-threaded code handles it.
        return T::gemm(dst, lhs, rhs, accum, Strategy::Packed(None));
    }
    let (_, nr) = T::tile();
    let mut rhs_pack = AlignedBuf::<T>::new(nc.min(n).next_multiple_of(nr) * kc.min(k));

    for (jc, nb) in blocks(n, nc) {
        for (pc, kb) in blocks(k, kc) {
            // The first pass writes or adds to `dst`; the later ones add.
            let accum = if pc == 0 { accum } else { Accum::Add };
            let packed = pack_shared(
                rhs_pack.as_mut_slice(),
                rhs.block(pc, jc, kb, nb),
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
                    work.push((i0, j0, tile));
                }
            }
            work.into_par_iter().for_each(|(i0, j0, tile)| {
                let (rows, cols) = (tile.rows, tile.cols);
                // Panels `j0 / NR ..` of the packed block (`j0` is a multiple
                // of `NR`).
                let panels = &packed[j0 * kb..(j0 + cols.next_multiple_of(nr)) * kb];
                T::multiply_packed(tile, lhs.block(i0, pc, rows, kb), panels, accum, mc);
            });
        }
    }
}

/// Packs the `kb × nb` block `src` into `NR`-wide panels at the start of
/// `dst`, the panels split among about `tasks` rayon tasks; returns them.
fn pack_shared<'a, T>(
    dst: &'a mut [MaybeUninit<T>],
    src: MatRef<'_, T>,
    nr: usize,
    tasks: usize,
) -> &'a [T]
where
    T: MatMulElement + Send + Sync,
{
    let (kb, nb) = (src.rows, src.cols);
    let len = nb.next_multiple_of(nr) * kb;
    let width = nb.div_ceil(nr).div_ceil(tasks.max(1)) * nr;
    dst[..len]
        .par_chunks_mut(width * kb)
        .enumerate()
        .for_each(|(t, chunk)| {
            let j0 = t * width;
            T::pack_rhs(chunk, src.block(0, j0, kb, width.min(nb - j0)));
        });
    // SAFETY: the chunks cover the `len` elements, and each `pack_rhs`
    // wrote all of its chunk: the panels of `width.min(nb − j0)` columns,
    // padding included, are exactly the chunk's length (`j0` is a multiple
    // of `NR`). `MaybeUninit<T>` has the layout of `T`.
    unsafe { &*(core::ptr::from_ref(&dst[..len]) as *const [T]) }
}

/// Tile sides for about `tiles` tiles of an `m × n` result.
///
/// Each tile packs its own blocks of both operands, so `R × C` tiles pack
/// `B` `R` times and `A` `C` times: `R·k·n + C·m·k` elements. For a given
/// number of tiles that is least with square tiles, of side `√(m·n/tiles)`.
/// A side longer than the result is a single row (or column) of tiles.
fn tile_shape(m: usize, n: usize, tiles: usize) -> (usize, usize) {
    let round = |len: usize| {
        let len = (len + TILE_MULTIPLE / 2) / TILE_MULTIPLE * TILE_MULTIPLE;
        len.max(TILE_MULTIPLE)
    };
    let tiles = tiles.max(1);
    let side = round((m.saturating_mul(n) / tiles).isqrt());
    let (rows, cols) = if side >= m {
        (m, round(n.div_ceil(tiles)))
    } else if side >= n {
        (round(m.div_ceil(tiles)), n)
    } else {
        (side, side)
    };
    (rows.clamp(1, m.max(1)), cols.clamp(1, n.max(1)))
}

/// The product, as tiles of `tile_rows × tile_cols` elements of `out`, one
/// rayon task each, which runs the single-threaded code: for matrix–vector
/// products, which do not pack.
fn par_tiles<T>(
    a: &[T],
    b: &[T],
    out: &mut [T],
    (m, k, n): (usize, usize, usize),
    accum: Accum,
    (tile_rows, tile_cols): (usize, usize),
) where
    T: MatMulElement + Send + Sync,
{
    let a = MatRef::row_major(a, m, k);
    let b = MatRef::row_major(b, k, n);
    // The single-threaded product uses `Auto`. For a matrix–vector product,
    // every tile is one too and takes the same shortcut; otherwise a thin
    // tile must not, as the shortcuts sum in another order.
    let strategy = if m == 1 || n == 1 {
        Strategy::Auto
    } else {
        Strategy::Packed(None)
    };

    let mut tiles = Vec::new();
    let mut rest = MatMut::row_major(out, m, n);
    for (i0, rows) in blocks(m, tile_rows) {
        let (mut row, below) = rest.split_at_row(rows);
        rest = below;
        for (j0, cols) in blocks(n, tile_cols) {
            let (tile, right) = row.split_at_col(cols);
            row = right;
            tiles.push((i0, j0, tile));
        }
    }
    tiles.into_par_iter().for_each(|(i0, j0, tile)| {
        let (rows, cols) = (tile.rows, tile.cols);
        let a = a.block(i0, 0, rows, k);
        let b = b.block(0, j0, k, cols);
        T::gemm(tile.t(), b.t(), a.t(), accum, strategy);
    });
}

macro_rules! par_matmul {
    ($($T:ty),*) => {
        $(
            impl ParSliceMatMul<$T> for [$T] {
                fn par_matmul(&self, rhs: &[$T], m: usize, k: usize, n: usize) -> Vec<$T> {
                    let mut out = vec![0.0; m.checked_mul(n).expect("matrix size overflows usize")];
                    par_row_major(self, rhs, &mut out, m, k, n, Accum::Replace);
                    out
                }

                fn par_matmul_into(&self, rhs: &[$T], out: &mut [$T], m: usize, k: usize, n: usize) {
                    par_row_major(self, rhs, out, m, k, n, Accum::Replace);
                }

                fn par_matmul_add_into(&self, rhs: &[$T], out: &mut [$T], m: usize, k: usize, n: usize) {
                    par_row_major(self, rhs, out, m, k, n, Accum::Add);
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

    /// Small tiles on small products: every tile shape, thin ones
    /// included, gives the single-threaded results bit for bit.
    fn tiles_match_serial<T>(convert: fn(f64) -> T)
    where
        T: MatMulElement + Send + Sync + crate::testing::TestFloat,
        [T]: SliceMatMul<T>,
    {
        let mut seed = 1;
        for (m, k, n) in [
            (1, 37, 50),
            (50, 37, 1),
            (23, 600, 41),
            (97, 70, 61),
            (40, 9, 130),
        ] {
            for tile in [(1, 1), (5, 7), (96, 96), (16, 1)] {
                seed += 1;
                let a: Vec<T> = random(m * k, seed).into_iter().map(convert).collect();
                let b: Vec<T> = random(k * n, !seed).into_iter().map(convert).collect();
                let c0: Vec<T> = random(m * n, seed ^ 7).into_iter().map(convert).collect();
                for accum in [Accum::Replace, Accum::Add] {
                    let mut serial = c0.clone();
                    let mut parallel = c0.clone();
                    row_major(&a, &b, &mut serial, m, k, n, accum);
                    par_tiles(&a, &b, &mut parallel, (m, k, n), accum, tile);
                    let what = std::format!("{m}×{k}×{n} tiles {tile:?} {accum:?}");
                    assert_same(&parallel, &serial, &what);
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
        T: MatMulElement + Send + Sync + crate::testing::TestFloat,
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
                    for accum in [Accum::Replace, Accum::Add] {
                        let (av, bv) = (MatRef::row_major(&a, m, k), MatRef::row_major(&b, k, n));
                        let mut serial = c0.clone();
                        let dst = MatMut::row_major(&mut serial, m, n).t();
                        T::gemm(dst, bv.t(), av.t(), accum, Strategy::Packed(Some(blocking)));
                        let mut parallel = c0.clone();
                        let dst = MatMut::row_major(&mut parallel, m, n).t();
                        par_packed(dst, bv.t(), av.t(), accum, blocking, tasks);
                        let what = std::format!("{m}×{k}×{n} {blocking:?} {tasks} tasks {accum:?}");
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

    #[test]
    fn tiles_are_square_unless_the_result_is_thin() {
        // 2048² in 88 tiles: sides √(2048²/88) ≈ 218, rounded to 192.
        assert_eq!(tile_shape(2048, 2048, 88), (192, 192));
        // Thin results: one row (or column) of tiles.
        assert_eq!(tile_shape(8, 5000, 64), (8, 96));
        assert_eq!(tile_shape(5000, 8, 64), (96, 8));
        assert_eq!(tile_shape(1, 1, 1), (1, 1));
        for (m, n, tiles) in [(1000, 1000, 64), (300, 20000, 88), (97, 97, 4)] {
            let (r, c) = tile_shape(m, n, tiles);
            assert!(r > 0 && c > 0, "{m}×{n}: {r}×{c}");
        }
    }

    #[test]
    #[should_panic(expected = "length is not m · n")]
    fn rejects_a_short_output() {
        [1.0_f32; 6].par_matmul_into(&[1.0; 6], &mut [0.0; 3], 2, 3, 2);
    }
}
