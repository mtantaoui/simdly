#!/usr/bin/env python3
"""Matrix-product tables for the book, from criterion's results.

    taskset -c 2 cargo bench --bench matmul -- "square|shapes|matrix"
    cargo bench --bench matmul --features rayon -- parallel
    python3 tools/matmul_table.py [target/criterion]

Then `matrix`'s: `gemm` and `syrk_lower`, with one row per function and size.

Prints one Markdown table per group of `benches/matmul.rs` (`square`,
`shapes`, `parallel`): simdly's and faer's GFLOP/s (2·m·n·k per second, from
criterion's mean time) for `f32` and `f64`, and simdly / faer. Groups with no
result are left out.
"""

import json
import sys
from pathlib import Path

GROUPS = {"square": "Square, one thread", "shapes": "Other shapes, one thread", "parallel": "Square, every thread"}
TYPES = ["f32", "f64"]


def results(root: Path, group: str) -> dict:
    """{(size, type, library): GFLOP/s} for one group."""
    out = {}
    for bench in (root / group).glob("*/*/new/benchmark.json"):
        meta = json.loads(bench.read_text())
        library, ty = meta["function_id"].split("/")
        mean_ns = json.loads((bench.parent / "estimates.json").read_text())["mean"]["point_estimate"]
        out[(meta["value_str"], ty, library)] = meta["throughput"]["Elements"] / mean_ns
    return out


def size_key(size: str) -> tuple:
    dims = [int(d) for d in size.split("x")]
    return (len(dims), dims[0] ** 3 if len(dims) == 1 else dims[0] * dims[1] * dims[2], dims)


def label(size: str) -> str:
    return f"{size}³" if "x" not in size else size.replace("x", " × ")


def matrix(root: Path) -> None:
    """The table of group `matrix`, whose functions are named `<op>-<library>`."""
    r = results(root, "matrix")
    if not r:
        return
    print("### gemm and syrk_lower, one thread\n")
    print("| Function | n | `f32` simdly | `f32` faer | ratio | `f64` simdly | `f64` faer | ratio |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    names = {"gemm": "`gemm`, `A · B`", "gemm-at": "`gemm`, `Aᵀ · B`", "gemm-bt": "`gemm`, `A · Bᵀ`", "syrk": "`syrk_lower`"}
    for op, name in names.items():
        for size in sorted({s for s, _, _ in r}, key=int):
            cells = []
            for ty in TYPES:
                s, f = r.get((size, ty, f"{op}-simdly")), r.get((size, ty, f"{op}-faer"))
                cells += [f"{s:.1f}" if s else "–", f"{f:.1f}" if f else "–", f"{s / f:.2f}" if s and f else "–"]
            print(f"| {name} | {size} | {' | '.join(cells)} |")
    print()


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
    for group, title in GROUPS.items():
        r = results(root, group)
        if not r:
            continue
        print(f"### {title}\n")
        print("| Size | `f32` simdly | `f32` faer | ratio | `f64` simdly | `f64` faer | ratio |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for size in sorted({s for s, _, _ in r}, key=size_key):
            cells = []
            for ty in TYPES:
                s, f = r.get((size, ty, "simdly")), r.get((size, ty, "faer"))
                cells += [f"{s:.1f}" if s else "–", f"{f:.1f}" if f else "–", f"{s / f:.2f}" if s and f else "–"]
            print(f"| {label(size)} | {' | '.join(cells)} |")
        print()
    matrix(root)


if __name__ == "__main__":
    main()
