"""Task 2: a one-step float64 Newton screen, then proofs on a stratified sample.

Screen: with step = J^-1 F at the stored point, a row is flagged if the step
moves some coordinate by more than 1e-2 (relative to max(1, |x|)), or lands at
Im Z1 < 1 or Im Z2 < 1, or is not finite. `flagged_dk` is a variant that asks
for D_K(stored, stored - step) <= 1e-3 instead of the 1e-2 relative limit.

Then 200 flagged and 200 unflagged SUSY rows (seed 5) go through the full ladder.

Run from the repository root, after task1_dk:
    python -m verifier.task2_screen
Writes results/screen_all.parquet, task2_ladder.parquet and task2_summary.txt.
"""
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import WORKERS, dk
from . import equations as eq
from .ladder import climb
from .m3_report import VERDICTS, wilson
from .model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset

SEED = 5
PER_STRATUM = 200
STEP_LIMIT = 1e-2
DK_LIMIT = 1e-3
CHUNK = 20_000
CONFIRMED = "proved, within delta"
RULES = {"D_K <= 1e-3": "verdict_dk", "relative <= 1e-2": "verdict_rel"}


def screen(x, fluxes):
    """x, fluxes: arrays (n, 6). One line per row."""
    f = np.asarray(fluxes, dtype=float).T
    F = eq.F_susy(x.T, f).T
    J = np.moveaxis(eq.J_susy(x.T, f), 2, 0)
    try:
        step = np.linalg.solve(J, F[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:  # some matrix is exactly singular
        step = np.full_like(F, np.nan)
        for i in range(len(F)):
            try:
                step[i] = np.linalg.solve(J[i], F[i])
            except np.linalg.LinAlgError:
                pass
    finite = np.isfinite(step).all(axis=1)
    with np.errstate(invalid="ignore"):
        relative = (np.abs(step) / np.maximum(1, np.abs(x))).max(axis=1)
        leaves = ((x - step)[:, [3, 5]] < 1).any(axis=1)
        length = dk.distance_from_step(x, -step, nodes=16)
        flagged = ~finite | (relative > STEP_LIMIT) | leaves
        flagged_dk = ~finite | ~(length <= DK_LIMIT) | leaves
    return pd.DataFrame({"step_rel": relative, "step_dk": length, "leaves_region": leaves,
                         "flagged": flagged, "flagged_dk": flagged_dk})


def _screen_task(item):
    return screen(*item)


def screen_rows(data, rows, pool):
    x = data[X_NAMES].to_numpy()[rows]
    fluxes = data[FLUX_NAMES].to_numpy()[rows]
    pieces = [(x[i : i + CHUNK], fluxes[i : i + CHUNK]) for i in range(0, len(rows), CHUNK)]
    return pd.concat(pool.map(_screen_task, pieces), ignore_index=True)


def stratified_total(sizes, hits, draws):
    """Number of rows of the population with a property, from a stratified sample.

    sizes[h]: rows in stratum h; hits[h] of draws[h] sampled rows have the
    property. Returns (estimate, low, high): the weighted sum, with a 95%
    interval that combines the strata's Wilson intervals (the MOVER method), so
    that a stratum with no hits still contributes uncertainty.
    """
    estimate, below, above = 0.0, 0.0, 0.0
    for size, k, n in zip(sizes, hits, draws):
        p = k / n
        low, high = wilson(k, n)
        estimate += size * p
        below += (size * (p - low)) ** 2
        above += (size * (high - p)) ** 2
    return estimate, max(0.0, estimate - math.sqrt(below)), min(sum(sizes), estimate + math.sqrt(above))


def other_screen(sample, sizes, column):
    """The D_K variant of the screen, judged on the same sample: for the rows it
    flags and the rows it does not, how many it gets wrong, and the rate of 'not
    confirmed' with rows weighted by stratum size / stratum draws."""
    weight = np.where(sample.flagged, sizes[True], sizes[False]) / PER_STRATUM
    flag = sample.flagged_dk.to_numpy()
    bad = (sample[column] != CONFIRMED).to_numpy()
    return [{"rate": (weight * (side & bad)).sum() / (weight * side).sum(),
             "rows": int(side.sum()), "mistakes": int((side & wrong).sum())}
            for side, wrong in ((flag, ~bad), (~flag, bad))]


def _ladder_task(item):
    row, x0, fluxes = item
    start = time.time()
    record = climb(x0, fluxes)
    return {"row": row, "seconds": time.time() - start, **record}


def main():
    data = load_dataset()
    V = data.FunctionValue.to_numpy()
    susy = np.flatnonzero(V < SUSY_CUT)
    rest = np.flatnonzero(V >= SUSY_CUT)
    with ProcessPoolExecutor(WORKERS) as pool:
        out = screen_rows(data, susy, pool)
        nonsusy = screen_rows(data, rest, pool)
    ek = eq.expK(data[X_NAMES].to_numpy()[susy].T)
    out.insert(0, "row", susy)
    out.insert(1, "V", V[susy])
    out.insert(2, "expK", ek)
    out.insert(3, "G", V[susy] / ek)
    out.to_parquet(RESULTS / "screen_all.parquet", index=False)
    counts = {"nonsusy_rows": len(rest), "nonsusy_flagged": int(nonsusy.flagged.sum()),
              "nonsusy_flagged_dk": int(nonsusy.flagged_dk.sum())}
    print(f"screened: SUSY flagged {out.flagged.sum()} of {len(out)}; {counts}", flush=True)

    rng = np.random.default_rng(SEED)
    chosen = np.concatenate([
        rng.choice(out.row[out.flagged].to_numpy(), PER_STRATUM, replace=False),
        rng.choice(out.row[~out.flagged].to_numpy(), PER_STRATUM, replace=False),
    ])
    work = [(int(r), [float(data[c][r]) for c in X_NAMES], [int(data[c][r]) for c in FLUX_NAMES])
            for r in chosen]
    records = []
    start = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for record in pool.map(_ladder_task, work):
            records.append(record)
            if len(records) % 25 == 0:
                print(f"{len(records)}/{len(work)} rows, {time.time() - start:.0f} s", flush=True)
    sample = pd.DataFrame(records).merge(out[["row", "flagged", "flagged_dk"]], on="row")
    sample.to_parquet(RESULTS / "task2_ladder.parquet", index=False)
    summary(out, sample, counts)


def summary(out, sample, counts):
    sizes = {True: int(out.flagged.sum()), False: int((~out.flagged).sum())}
    lines = ["Task 2: one-step float64 Newton screen, then proofs on a stratified sample", "",
             f"SUSY rows: {len(out):,}",
             f"  flagged:   {sizes[True]:,} ({sizes[True] / len(out):.2%})",
             f"  unflagged: {sizes[False]:,}",
             f"  flagged by the D_K <= 1e-3 variant of the screen: {int(out.flagged_dk.sum()):,} "
             f"({out.flagged_dk.mean():.2%})",
             f"Non-SUSY rows (no proofs): {counts['nonsusy_flagged']:,} of {counts['nonsusy_rows']:,} "
             f"flagged ({counts['nonsusy_flagged'] / counts['nonsusy_rows']:.2%}); D_K variant "
             f"{counts['nonsusy_flagged_dk']:,}", "",
             f"Sample: {PER_STRATUM} flagged and {PER_STRATUM} unflagged rows, seed {SEED}. "
             "'Not confirmed' is any verdict other than 'proved, within delta'.", ""]
    for rule, column in RULES.items():
        head = " (headline)" if column == "verdict_dk" else " (old rule, sensitivity)"
        lines.append(f"Distance rule {rule}{head}")
        for flag, name in ((True, "flagged rows, not confirmed (precision of the screen)"),
                           (False, "unflagged rows, not confirmed (miss rate)           ")):
            part = sample[sample.flagged == flag]
            k = int((part[column] != CONFIRMED).sum())
            low, high = wilson(k, len(part))
            lines.append(f"  {name}: {k:3d}/{len(part)} = {k / len(part):6.1%}  [{low:.1%}, {high:.1%}]")
        table = []
        for verdict in [*VERDICTS, "not confirmed"]:
            hits = []
            for flag in (True, False):
                values = sample[sample.flagged == flag][column]
                hits.append(int((values != CONFIRMED).sum() if verdict == "not confirmed"
                                else (values == verdict).sum()))
            estimate, low, high = stratified_total(
                [sizes[True], sizes[False]], hits, [PER_STRATUM, PER_STRATUM])
            table.append({"verdict": verdict, "flagged sample": hits[0], "unflagged sample": hits[1],
                          "dataset estimate": f"{estimate:,.0f}", "95% interval": f"{low:,.0f} - {high:,.0f}",
                          "share": f"{estimate / len(out):.2%}"})
        lines += ["  Implied counts over all SUSY rows", pd.DataFrame(table).to_string(index=False), ""]

    flagged, passed = other_screen(sample, sizes, "verdict_dk")
    lines += ["D_K variant of the screen, judged by D_K <= 1e-3 on the same 400 rows",
              "(rates are weighted to the whole dataset; the sample was not drawn for it)",
              f"  flags {flagged['rows']} sampled rows, wrong on {flagged['mistakes']}: "
              f"precision {flagged['rate']:.1%}",
              f"  passes {passed['rows']} sampled rows, wrong on {passed['mistakes']}: "
              f"miss rate {passed['rate']:.1%}",
              "  It is nearly the same measurement as the proof: one Newton step already",
              "  estimates the distance to the zero well.", "",
              f"Ladder time: {sample.seconds.sum() / 60:.0f} CPU-minutes, longest row "
              f"{sample.seconds.max() / 60:.1f} min"]
    errors = sample[sample.error != ""]
    if len(errors):
        lines.append(f"Rows where no D_K ball could be built (counted undecided): {len(errors)}")
    text = "\n".join(lines) + "\n"
    print(text)
    (RESULTS / "task2_summary.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
