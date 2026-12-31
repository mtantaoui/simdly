#!/usr/bin/env python3
"""Speed-up tables for the book, from criterion's results.

    cargo bench --features rayon
    python3 tools/bench_table.py [target/criterion]

Prints one Markdown table per category: simdly's speed-up over the plain
scalar loop (criterion's mean time, scalar / simdly) for every operation,
element type and length benchmarked. Then, from the same groups' `par` and
`rayon` results (`--features rayon`), two more tables per category: the
`par_` functions' speed-up over simdly on one thread, and over the rayon
loop with `std`. Missing results print as "–"; rows with no result at all
(`f64` for the operations benchmarked in `f32` only) are left out.
"""

import json
import sys
from pathlib import Path

CATEGORIES = {
    "Arithmetic": ["add", "sub", "mul", "div", "add_assign", "sub_assign", "mul_assign", "div_assign", "sub_scalar", "sub_scalar_assign", "div_scalar", "axpy", "axpby", "min_assign", "clamp_bounds_assign", "select_assign", "outer_into"],
    "Comparisons": ["less", "less_into", "less_scalar", "equal", "equal_scalar"],
    "Reductions": ["sum", "asum", "dot", "nrm2", "amax", "min", "max", "argmin", "argmax"],
    "Math": ["abs", "abs_in_place", "sqrt", "sqrt_in_place", "acos", "acosh", "asin", "asinh", "atan", "atan_in_place", "atan2", "atanh", "cbrt", "cbrt_in_place", "ceil", "ceil_in_place", "cos", "cos_in_place", "cosh", "erf", "exp", "gelu", "floor", "floor_in_place", "fmod", "remainder", "trunc", "round", "round_ties_even", "neg", "recip", "sign", "clamp", "hypot", "hypot3", "hypot4", "ln", "log1p", "log_sigmoid", "powf", "powf_scalar", "powi", "sigmoid", "sin", "sin_in_place", "sin_cos_into", "sinh", "softplus", "tan", "tan_in_place", "tanh"],
}
TYPES = ["f32", "f64"]
LENS = [64, 4_096, 262_144, 4_194_304]


def mean_ns(root: Path, group: str, impl: str, ty: str, n: int | str) -> float | None:
    path = root / group / f"{impl}_{ty}" / str(n) / "new" / "estimates.json"
    try:
        return json.loads(path.read_text())["mean"]["point_estimate"]
    except (OSError, KeyError, ValueError):
        return None


def cell(root: Path, group: str, ty: str, n: int | str, fast: str = "simdly", slow: str = "scalar") -> str:
    a = mean_ns(root, group, fast, ty, n)
    b = mean_ns(root, group, slow, ty, n)
    return f"{b / a:.2f}×" if a and b else "–"


def length(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def table(title: str, columns: list[str], groups: list[str], cells) -> None:
    print(f"### {title}\n")
    print(f"| Operation | Type | {' | '.join(columns)} |")
    print("|---|---|" + "---:|" * len(columns))
    for group in groups:
        for ty in TYPES:
            row = cells(group, ty)
            if any(c != "–" for c in row):
                print(f"| `{group}` | `{ty}` | {' | '.join(row)} |")
    print()


def outer_shapes(root: Path) -> None:
    shapes = ["4096x1", "1365x3", "585x7", "512x8", "132x31", "31x132", "3x1365"]
    row = [cell(root, "outer_shapes", "f32", s) for s in shapes]
    if any(c != "–" for c in row):
        print("### Outer products of vectors of different lengths\n")
        print(f"| Operation | Type | {' | '.join(s.replace('x', ' × ') for s in shapes)} |")
        print("|---|---|" + "---:|" * len(shapes))
        print(f"| `outer_into` | `f32` | {' | '.join(row)} |\n")


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
    for title, groups in CATEGORIES.items():
        table(title, [length(n) for n in LENS], groups,
              lambda g, ty: [cell(root, g, ty, n) for n in LENS])
    outer_shapes(root)
    for title, groups in CATEGORIES.items():
        for slow, over in (("simdly", "one thread"), ("rayon", "rayon with `std`")):
            table(f"{title}, parallel over {over}", [length(n) for n in LENS], groups,
                  lambda g, ty: [cell(root, g, ty, n, "par", slow) for n in LENS])


if __name__ == "__main__":
    main()
