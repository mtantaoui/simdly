//! CPU feature detection for backend selection.
//!
//! With the `std` feature, x86_64 features are detected at runtime (and cached
//! by `std`); features enabled at compile time fold to `true`, so the check
//! disappears. Without `std`, only compile-time target features count.

use core::fmt;

/// A SIMD backend, or the scalar fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// Portable scalar code, available everywhere.
    Scalar,
    /// `x86_64` SSE4.1, for CPUs without AVX2.
    Sse41,
    /// `x86_64` AVX2 + FMA.
    Avx2,
    /// `x86_64` AVX-512F.
    Avx512,
    /// `aarch64` NEON.
    Neon,
    /// WebAssembly SIMD (`simd128`), when enabled at compile time.
    Wasm,
}

impl Backend {
    /// Lower-case name, e.g. `"avx2"`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse41 => "sse41",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
            Self::Wasm => "wasm",
        }
    }

    /// Whether this backend can run on this CPU.
    #[inline(always)]
    pub fn is_available(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Sse41 => cfg_x86!(if { has_sse41() } else { false }),
            Self::Avx2 => cfg_x86!(if { has_avx2_fma() } else { false }),
            Self::Avx512 => cfg_x86!(if { has_avx512f() } else { false }),
            Self::Neon => cfg_neon!(if { true } else { false }),
            Self::Wasm => cfg_wasm!(if { true } else { false }),
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The backend simdly uses on this CPU: the fastest available one.
///
/// ```
/// println!("simdly runs on {}", simdly::backend());
/// ```
pub fn backend() -> Backend {
    dispatch! {
        avx512 => Backend::Avx512,
        avx2 => Backend::Avx2,
        sse41 => Backend::Sse41,
        neon => Backend::Neon,
        wasm => Backend::Wasm,
        scalar => Backend::Scalar,
    }
}

cfg_x86! {
    /// AVX2 and FMA, required by the AVX2 backend.
    #[inline(always)]
    pub(crate) fn has_avx2_fma() -> bool {
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(all(target_feature = "avx2", target_feature = "fma"))
        }
    }

    /// SSE4.1, required by the SSE4.1 backend.
    #[inline(always)]
    pub(crate) fn has_sse41() -> bool {
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!("sse4.1")
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = "sse4.1")
        }
    }

    /// AVX-512F, required by the AVX-512 backend.
    #[inline(always)]
    pub(crate) fn has_avx512f() -> bool {
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!("avx512f")
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = "avx512f")
        }
    }
}

/// One level of data cache, as one core sees it.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cache {
    /// Total size.
    pub(crate) bytes: usize,
    /// Associativity: lines per set.
    pub(crate) ways: usize,
    /// Line size.
    pub(crate) line: usize,
}

/// The L1, L2 and L3 data caches (an absent L3 has `bytes == 0`).
#[cfg(feature = "alloc")]
pub(crate) type Caches = [Cache; 3];

#[cfg(feature = "alloc")]
const fn cache(kib: usize, ways: usize) -> Cache {
    Cache {
        bytes: kib * 1024,
        ways,
        line: 64,
    }
}

/// Caches assumed when they cannot be read: common sizes for the
/// architecture (from `gemm-common`'s `cache.rs`).
#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
const DEFAULT_CACHES: Caches = [cache(32, 8), cache(256, 8), cache(2048, 8)];
#[cfg(all(feature = "alloc", target_arch = "aarch64", target_vendor = "apple"))]
const DEFAULT_CACHES: Caches = [cache(128, 8), cache(4096, 16), cache(0, 1)];
#[cfg(all(
    feature = "alloc",
    not(target_arch = "x86_64"),
    not(all(target_arch = "aarch64", target_vendor = "apple"))
))]
const DEFAULT_CACHES: Caches = [cache(32, 8), cache(512, 8), cache(1024, 8)];

/// This CPU's data caches, detected once (CPUID on `x86_64`, the defaults
/// elsewhere) and remembered.
#[cfg(feature = "alloc")]
pub(crate) fn caches() -> Caches {
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[allow(
        clippy::declare_interior_mutable_const,
        reason = "only used to initialise the array"
    )]
    const ZERO: AtomicUsize = AtomicUsize::new(0);
    // `bytes`, `ways`, `line` of each level; valid once `READY` is set.
    static SLOTS: [AtomicUsize; 9] = [ZERO; 9];
    static READY: AtomicBool = AtomicBool::new(false);

    if READY.load(Ordering::Acquire) {
        let get = |i: usize| SLOTS[i].load(Ordering::Relaxed);
        return core::array::from_fn(|l| Cache {
            bytes: get(3 * l),
            ways: get(3 * l + 1),
            line: get(3 * l + 2),
        });
    }
    // Racing threads compute the same values, so storing twice is harmless.
    let caches = cfg_x86!(if { cpuid_caches().unwrap_or(DEFAULT_CACHES) } else { DEFAULT_CACHES });
    for (l, c) in caches.iter().enumerate() {
        SLOTS[3 * l].store(c.bytes, Ordering::Relaxed);
        SLOTS[3 * l + 1].store(c.ways, Ordering::Relaxed);
        SLOTS[3 * l + 2].store(c.line, Ordering::Relaxed);
    }
    READY.store(true, Ordering::Release);
    caches
}

/// The data caches from CPUID: leaf 4 (Intel), else leaf `0x8000_001D` (AMD),
/// which share a format. `None` if neither describes an L1 and an L2.
///
/// On hybrid CPUs the answer is the current core's; this is fine for the
/// block sizes, which only need to be about right.
#[cfg(all(
    feature = "alloc",
    target_arch = "x86_64",
    target_feature = "sse2",
    not(target_env = "sgx")
))]
fn cpuid_caches() -> Option<Caches> {
    #[allow(unused_unsafe, reason = "`__cpuid_count` is safe on newer Rust")]
    // SAFETY: every `x86_64` CPU has CPUID (outside SGX enclaves).
    let cpuid = |leaf, sub| unsafe { core::arch::x86_64::__cpuid_count(leaf, sub) };
    let read = |leaf: u32| -> Option<Caches> {
        let mut found = [None; 3];
        for sub in 0..16 {
            let r = cpuid(leaf, sub);
            match r.eax & 0x1f {
                0 => break,    // no more caches
                2 => continue, // instruction cache
                _ => {}
            }
            let level = ((r.eax >> 5) & 0x7) as usize;
            let line = (r.ebx & 0xfff) as usize + 1;
            let partitions = ((r.ebx >> 12) & 0x3ff) as usize + 1;
            let ways = ((r.ebx >> 22) & 0x3ff) as usize + 1;
            let sets = r.ecx as usize + 1;
            if let Some(slot) = level.checked_sub(1).and_then(|l| found.get_mut(l)) {
                *slot = Some(Cache {
                    bytes: ways * partitions * line * sets,
                    ways,
                    line,
                });
            }
        }
        Some([found[0]?, found[1]?, found[2].unwrap_or(cache(0, 1))])
    };
    let max_leaf = cpuid(0, 0).eax;
    let max_extended = cpuid(0x8000_0000, 0).eax;
    (if max_leaf >= 4 { read(4) } else { None }).or_else(|| {
        if max_extended >= 0x8000_001D {
            read(0x8000_001D)
        } else {
            None
        }
    })
}

#[cfg(all(
    feature = "alloc",
    target_arch = "x86_64",
    target_feature = "sse2",
    target_env = "sgx"
))]
fn cpuid_caches() -> Option<Caches> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "alloc")]
    fn caches_are_plausible() {
        let [l1, l2, l3] = caches();
        std::println!("caches: {l1:?} {l2:?} {l3:?}");
        assert!(l1.bytes >= 4096 && l2.bytes > l1.bytes);
        assert!(l1.ways > 0 && l2.ways > 0 && l3.ways > 0);
        assert!(l1.line >= 16 && l2.line >= 16);
        assert_eq!(caches(), [l1, l2, l3], "the remembered value differs");
    }

    #[test]
    fn selected_backend_is_available() {
        assert!(backend().is_available());
    }

    cfg_x86! {
        #[target_feature(enable = "avx512f")]
        fn on_avx512() -> Backend {
            Backend::Avx512
        }

        #[target_feature(enable = "avx2,fma")]
        fn on_avx2() -> Backend {
            Backend::Avx2
        }

        #[target_feature(enable = "sse4.1")]
        fn on_sse41() -> Backend {
            Backend::Sse41
        }
    }

    cfg_neon! {
        fn on_neon() -> Backend {
            Backend::Neon
        }
    }

    cfg_wasm! {
        fn on_wasm() -> Backend {
            Backend::Wasm
        }
    }

    #[test]
    fn dispatch_calls_the_selected_backend() {
        let got = dispatch! {
            avx512 => on_avx512(),
            avx2 => on_avx2(),
            sse41 => on_sse41(),
            neon => on_neon(),
            wasm => on_wasm(),
            scalar => Backend::Scalar,
        };
        assert_eq!(got, backend());
    }

    #[test]
    fn dispatch_skips_missing_arms() {
        let got = dispatch! {
            avx2 => on_avx2(),
            scalar => Backend::Scalar,
        };
        let want = if Backend::Avx2.is_available() {
            Backend::Avx2
        } else {
            Backend::Scalar
        };
        assert_eq!(got, want);
    }

    /// CI lists the backends each job must exercise, e.g. `avx2,avx512`, so
    /// that backend tests cannot pass by silently skipping.
    #[test]
    fn required_backends_are_available() {
        let Ok(required) = std::env::var("SIMDLY_REQUIRE_BACKENDS") else {
            return;
        };
        for name in required.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let backend = match name {
                "scalar" => Backend::Scalar,
                "sse41" => Backend::Sse41,
                "avx2" => Backend::Avx2,
                "avx512" => Backend::Avx512,
                "neon" => Backend::Neon,
                "wasm" => Backend::Wasm,
                _ => panic!("unknown backend {name:?} in SIMDLY_REQUIRE_BACKENDS"),
            };
            assert!(
                backend.is_available(),
                "required backend {name} is not available"
            );
        }
    }
}
