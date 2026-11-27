//! Cache blocking: how much of each operand the loop nest works on at once.
//!
//! - `kc`: the depth of one pass. A packed `kc × NR` micro-panel of the right
//!   operand stays in L1 while the kernel streams `MR × kc` micro-panels of
//!   the left one.
//! - `mc`: rows of the left operand packed per block, `mc × kc` in L2.
//! - `nc`: columns of the right operand packed per block, `kc × nc` in L3.
//!
//! Every block size is *balanced*: a dimension is cut into equal blocks
//! rather than full blocks plus a small remainder (`k = 513` is two passes
//! of 257, not 512 + 1).
//!
//! `kc` decides where the sums are rounded between passes, so it is a
//! constant, [`KC`]: results then depend only on the backend, never on the
//! cache sizes detected (which, on hybrid CPUs, depend on the core the first
//! product ran on), on `m`, `n` or the thread count. The largest `mc` and
//! `nc` come from the L2 and L3 sizes, with the model of the `gemm` crate
//! (`gemm-common/src/cache.rs`, `kernel_params`), after Low et al.,
//! *Analytical modeling is enough for high-performance BLIS* (TOMS 2016):
//! see [`Blocking::max`].

use crate::detect::{Caches, caches};

/// Block sizes for one product. All are positive; `mc` is a multiple of the
/// kernel's `MR` and `nc` of its `NR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Blocking {
    pub(crate) mc: usize,
    pub(crate) kc: usize,
    pub(crate) nc: usize,
}

/// The largest `kc`. `gemm`'s L1 model gives 512 to 1024 on current x86
/// CPUs; 512 measured as fast or faster (f64 at n = 2048: 62 against 57
/// GFLOP/s on a Core Ultra 7 155H P-core). A product with `k ≤ KC` makes a
/// single pass over `k`.
pub(crate) const KC: usize = 512;

/// The largest `mc`, in rows: below what the L2 model allows on current
/// CPUs, but measured fastest for both `f32` (8 micro-panels of 16 rows)
/// and `f64` (16 of 8). `gemm` likewise caps `mc`, at 8 micro-panels.
const MC_ROWS: usize = 128;

impl Blocking {
    /// Block sizes for an `m × k` by `k × n` product of `size`-byte
    /// elements with an `mr × nr` kernel, on this CPU's caches.
    pub(crate) fn new(m: usize, n: usize, k: usize, mr: usize, nr: usize, size: usize) -> Self {
        let max = Self::max(mr, nr, size, caches());
        Self {
            mc: balanced(m, max.mc, mr),
            kc: balanced(k, max.kc, 1),
            nc: balanced(n, max.nc, nr),
        }
    }

    /// The largest block sizes for the caches `[_, l2, l3]`:
    ///
    /// - `kc`: [`KC`].
    /// - `mc`: the `mc × kc` left block takes the L2 ways that the `kc × NR`
    ///   right micro-panel leaves, minus one; at most [`MC_ROWS`].
    /// - `nc`: the `kc × nc` right block takes all but one L3 way.
    pub(crate) fn max(mr: usize, nr: usize, size: usize, [_, l2, l3]: Caches) -> Self {
        let kc = KC;

        let l2_ways = l2.ways.max(2);
        let l2_way = (l2.bytes / l2_ways).max(1);
        let rhs_l2_ways = (nr * kc * size).div_ceil(l2_way);
        let lhs_l2_ways = l2_ways.saturating_sub(1 + rhs_l2_ways).max(1);
        let mc = (lhs_l2_ways * l2_way / (size * kc)).min(MC_ROWS);
        let mc = (mc / mr).max(1) * mr;

        let nc = if l3.bytes == 0 {
            // No L3: blocks the size of a large L2.
            1024
        } else {
            let l3_ways = l3.ways.max(2);
            (l3_ways - 1) * (l3.bytes / l3_ways) / (size * kc)
        };
        let nc = (nc / nr).max(1) * nr;

        Self { mc, kc, nc }
    }
}

/// The size of the equal blocks that cut `len` into as few blocks of at most
/// `max` (rounded down to a multiple of `multiple`) as possible, rounded up to
/// a multiple of `multiple`. Never zero.
#[inline(always)]
fn balanced(len: usize, max: usize, multiple: usize) -> usize {
    let max = (max / multiple).max(1) * multiple;
    if len <= max {
        // One block: no division by a run-time value.
        return len.next_multiple_of(multiple).max(multiple);
    }
    let blocks = len.div_ceil(max).max(1);
    len.div_ceil(blocks)
        .next_multiple_of(multiple)
        .max(multiple)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::Cache;

    const fn cache(kib: usize, ways: usize) -> Cache {
        Cache {
            bytes: kib * 1024,
            ways,
            line: 64,
        }
    }

    /// Core Ultra 7 155H: 2 MiB 16-way L2, 24 MiB 12-way L3.
    #[test]
    fn model_on_a_known_cpu() {
        let caches = [cache(48, 12), cache(2048, 16), cache(24 * 1024, 12)];
        // f32, 16 × 6: the L2 allows 14/16 of 2 MiB / (4 · 512) = 896 rows,
        // capped at 128; nc = 11/12 of 24 MiB / (4 · 512), rounded to 6.
        assert_eq!(
            Blocking::max(16, 6, 4, caches),
            Blocking {
                mc: 128,
                kc: 512,
                nc: 11262
            }
        );
        // f64, 8 × 6.
        assert_eq!(
            Blocking::max(8, 6, 8, caches),
            Blocking {
                mc: 128,
                kc: 512,
                nc: 5628
            }
        );
        // A 256 KiB 4-way L2 limits mc: 2/4 · 256 KiB / (8 · 512) = 32 rows.
        let small = [cache(32, 8), cache(256, 4), cache(8 * 1024, 16)];
        assert_eq!(Blocking::max(8, 6, 8, small).mc, 32);
    }

    #[test]
    fn model_gives_usable_blocks_for_any_caches() {
        let tiny = [cache(1, 1), cache(1, 1), cache(0, 0)];
        let huge = [cache(1024, 64), cache(1 << 20, 32), cache(1 << 22, 32)];
        for caches in [tiny, huge, crate::detect::caches()] {
            for (mr, nr, size) in [(16, 6, 4), (8, 6, 8), (4, 4, 4), (32, 12, 4)] {
                let b = Blocking::max(mr, nr, size, caches);
                assert!(b.kc >= KC, "{caches:?}: {b:?}");
                assert!(b.mc > 0 && b.mc.is_multiple_of(mr), "{caches:?}: {b:?}");
                assert!(b.nc > 0 && b.nc.is_multiple_of(nr), "{caches:?}: {b:?}");
            }
        }
    }

    #[test]
    fn blocks_are_balanced() {
        assert_eq!(balanced(513, 512, 1), 257);
        assert_eq!(balanced(512, 512, 1), 512);
        assert_eq!(balanced(1024, 512, 1), 512);
        assert_eq!(balanced(10, 512, 1), 10);
    }

    #[test]
    fn blocks_respect_the_multiple_and_the_maximum() {
        for len in 0..2000 {
            for (max, multiple) in [(128, 16), (128, 6), (4096, 6), (512, 1), (5, 8)] {
                let b = balanced(len, max, multiple);
                assert!(b > 0 && b.is_multiple_of(multiple), "len {len}: {b}");
                assert!(b <= max.max(multiple), "len {len}: {b} > {max}");
                // The blocks cover `len` in as few as the maximum allows.
                let capped = (max / multiple).max(1) * multiple;
                assert_eq!(len.div_ceil(b), len.div_ceil(capped), "len {len}: {b}");
            }
        }
    }
}
