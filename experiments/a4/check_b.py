"""A4, Check B: can one exclusion proof rule out a block of flux choices?

The 5 random-group rows that milestone 3 ruled out, on the same moduli box, with
one flux component widened to an interval.

    python -m experiments.a4.check_b
Writes results/a4/check_b.csv and check_b.txt.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import flint
import numpy as np
import pandas as pd

from verifier import WORKERS
from verifier import equations as eq
from verifier.krawczyk import exclude
from verifier.m3_exclusion import VERDICT_DEPTH, box
from verifier.model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset

DELTA = "1e-2"
WIDTHS = (0, 1, 2, 4)  # 0 is milestone 3 again, for reference
MAX_BOXES = 1_000_000
SEED = 33


def exclude_flux_block(stored, fluxes, component, half_width, max_boxes=MAX_BOXES):
    """The exclusion proof on the box around `stored`, with fluxes[component]
    replaced by the interval fluxes[component] +- half_width."""
    lo, hi = box(stored, DELTA)
    block = [int(v) for v in fluxes]
    with flint.ctx.workprec(eq.ARB_BITS):
        value = block[component]
        block[component] = flint.arb(value - half_width).union(flint.arb(value + half_width))
    result = exclude(
        lambda x: eq.F_susy(x, block, "arb"),
        lambda x: eq.J_susy(x, block, "arb"),
        lambda x: eq.J_susy(x, fluxes, "float"),  # only steers the bisection
        lo, hi, depth_limit=VERDICT_DEPTH, max_boxes=max_boxes)
    excluded = result["excluded"]
    return {"proved_empty": bool(excluded == 1),
            "excluded_fraction": int(excluded.p) / int(excluded.q),
            "boxes": result["boxes"], "zero_found": result["root_found"]}


def _task(item):
    row, component, width, stored, fluxes = item
    began = time.perf_counter()
    result = exclude_flux_block(stored, fluxes, component, width)
    return {"row": row, "flux": FLUX_NAMES[component], "value": fluxes[component],
            "half_width": width, **result, "seconds": time.perf_counter() - began}


def main():
    verdicts = pd.read_csv(RESULTS / "m3_verdicts.csv")
    rows = sorted(verdicts.row[(verdicts.group == "random")
                               & (verdicts[f"verdict_{DELTA}"] == "ruled out within delta")])
    assert len(rows) == 5, rows
    data = load_dataset()
    components = np.random.default_rng(SEED).integers(0, 6, len(rows))
    work = [(int(row), int(k), width, [float(data[c][row]) for c in X_NAMES],
             [int(data[c][row]) for c in FLUX_NAMES])
            for width in WIDTHS for row, k in zip(rows, components)]
    out = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for record in pool.map(_task, work):
            out.append(record)
            print(record, flush=True)
    out = pd.DataFrame(out).sort_values(["row", "half_width"])
    (RESULTS / "a4").mkdir(exist_ok=True)
    out.to_csv(RESULTS / "a4" / "check_b.csv", index=False, lineterminator="\n")

    show = out.assign(result=np.where(out.proved_empty, "proved empty", "undecided"),
                      excluded=(100 * out.excluded_fraction).map("{:.4g}%".format),
                      seconds=out.seconds.map("{:.0f}".format))
    lines = ["A4, Check B: one exclusion proof for a block of fluxes", "=" * 54, "",
             "Moduli box: relative radius 1e-2 around the stored point (milestone 3), depth",
             f"{VERDICT_DEPTH}, at most {MAX_BOXES:,} boxes. One flux component per row (seed {SEED})",
             "replaced by value +- half_width. Width 0 is the milestone 3 case.", "",
             show[["row", "flux", "value", "half_width", "result", "excluded", "boxes",
                   "zero_found", "seconds"]].to_string(index=False), "",
             "Proved empty, by half width: " + ", ".join(
                 f"+-{w}: {int(out[out.half_width == w].proved_empty.sum())} of 5"
                 for w in WIDTHS)]
    text = "\n".join(lines) + "\n"
    (RESULTS / "a4" / "check_b.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
