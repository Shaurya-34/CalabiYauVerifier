"""Milestone 3, part 2: is there provably no zero near the stored point?

For the rows where damped least squares settled at |F| > 0, the box
stored_k +- delta * max(1, |stored_k|) is bisected.

Verdicts use depth limit 12. A second, supplementary run goes to depth 28 (at
most MAX_BOXES boxes) to see whether "undecided" only means "too shallow". A
run stopped by MAX_BOXES reports only what it had excluded by then.

Run from the repository root, after least_squares:
    python -m verifier.m3_exclusion
"""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import flint
import pandas as pd

from . import WORKERS
from . import equations as eq
from .krawczyk import DEPTH_LIMIT, exclude
from .model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset

DELTAS = ("1e-3", "1e-2", "1e-1")  # the headline is 1e-2
DEEP_LIMIT = 28
MAX_BOXES = 100_000  # more than the 8191 that depth 12 can produce


def box(stored, delta):
    """Exact rational ends of the box of relative radius delta."""
    lo, hi = [], []
    for v in stored:
        centre = Fraction(v)
        radius = Fraction(delta) * max(1, abs(centre))
        for ends, end in ((lo, centre - radius), (hi, centre + radius)):
            ends.append(flint.fmpq(end.numerator, end.denominator))
    return lo, hi


def rule_out(stored, fluxes, delta, depth_limit=DEPTH_LIMIT):
    lo, hi = box(stored, delta)
    result = exclude(
        lambda v: eq.F_susy(v, fluxes, "arb"),
        lambda v: eq.J_susy(v, fluxes, "arb"),
        lambda v: eq.J_susy(v, fluxes, "float"),
        lo,
        hi,
        depth_limit=depth_limit,
        max_boxes=MAX_BOXES,
    )
    full = result["excluded"] == 1
    return {
        "verdict": "ruled out" if full else "root found" if result["root_found"] else "undecided",
        "excluded_fraction": float(int(result["excluded"].p) / int(result["excluded"].q)),
        "boxes": result["boxes"],
    }


def _task(item):
    row, delta, depth_limit, stored, fluxes = item
    return {"row": row, "delta": delta, "depth_limit": depth_limit,
            **rule_out(stored, fluxes, delta, depth_limit)}


def main():
    data = load_dataset()
    squares = pd.read_parquet(RESULTS / "least_squares.parquet")
    work = [
        (int(row), delta, depth, [float(data[c][row]) for c in X_NAMES],
         [int(data[c][row]) for c in FLUX_NAMES])
        for row in squares.row[squares.end == "stationary"]
        for delta in DELTAS
        for depth in (DEPTH_LIMIT, DEEP_LIMIT)
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        out = pd.DataFrame(pool.map(_task, work))
    out.to_parquet(RESULTS / "m3_exclusion.parquet", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
