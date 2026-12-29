#!/usr/bin/env bash
# Runs every benchmark and collects what the book's benchmark pages need.
#
#     tools/bench_all.sh            # CORE=2 by default: the core matmul is pinned to
#     CORE=0 tools/bench_all.sh
#
# Writes bench-results/<host>-<date>/ and a .tar.gz of it:
#   machine.txt      CPU, threads, OS, Rust, simdly version, backend
#   elementwise.md   tools/bench_table.py: speed-ups over the scalar loop
#   matmul.md        tools/matmul_table.py: GFLOP/s against faer
#   *.log            criterion's output
#   criterion/       criterion's raw results
#
# Takes about an hour and a half. Close editors, browsers and builds first,
# and keep the machine on mains power.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
OUT=bench-results/$(hostname -s)-$(date +%Y-%m-%d)
mkdir -p "$OUT"
threads=$(nproc)
cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)

{
    echo "CPU      $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
    echo "Threads  $threads ($cores cores)"
    echo "OS       $(. /etc/os-release && echo "$PRETTY_NAME"), Linux $(uname -r)"
    echo "Rust     $(rustc -V)"
    echo "simdly   $(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1) ($(git describe --always --dirty))"
    echo "Pinned   CPU $CORE for single-threaded matmul"
    flags=$(grep -m1 -o 'avx512[a-z0-9_]*' /proc/cpuinfo | sort -u | tr '\n' ' ' || true)
    echo "AVX-512  ${flags:-none}"
    echo
    cargo run -q --release --example backend
} | tee "$OUT/machine.txt"

rm -rf target/criterion

echo "== element-wise (about 45 minutes)"
cargo bench --features rayon --bench arithmetic --bench comparison --bench math --bench reduce --bench dispatch \
    2>&1 | tee "$OUT/elementwise.log"

echo "== matmul, one thread on CPU $CORE (about 15 minutes)"
taskset -c "$CORE" cargo bench --bench matmul -- "square|shapes|matrix" 2>&1 | tee "$OUT/matmul-seq.log"

echo "== matmul, rayon's default pool: $threads threads (about 10 minutes)"
cargo bench --features rayon --bench matmul -- parallel 2>&1 | tee "$OUT/matmul-par.log"

python3 tools/bench_table.py > "$OUT/elementwise.md"
python3 tools/matmul_table.py > "$OUT/matmul.md"
cp -r target/criterion "$OUT/criterion"

if [ "$cores" -lt "$threads" ]; then
    echo "== matmul, one thread per core: $cores threads (about 10 minutes)"
    RAYON_NUM_THREADS=$cores cargo bench --features rayon --bench matmul -- parallel \
        2>&1 | tee "$OUT/matmul-par-cores.log"
    {
        echo "## RAYON_NUM_THREADS=$cores"
        echo
        python3 tools/matmul_table.py | sed -n '/^### Square, every thread/,$p'
    } >> "$OUT/matmul.md"
    mkdir -p "$OUT/criterion-cores"
    cp -r target/criterion/parallel "$OUT/criterion-cores/"
fi

tar -czf "$OUT.tar.gz" -C bench-results "$(basename "$OUT")"
echo "== done: $OUT.tar.gz"
