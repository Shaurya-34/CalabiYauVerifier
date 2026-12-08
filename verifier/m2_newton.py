"""Milestone 2: polish stored SUSY points with 50-digit Newton.

Run from the repository root, after susy_diagnostics:
    python -m verifier.m2_newton
"""
import time

import mpmath as mp
import numpy as np
import pandas as pd

from . import equations as eq
from .model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset
from .newton import condition_number, newton
from .susy_diagnostics import SUSPECT_F2, SUSPECT_G

SEED = 1
N_RANDOM = 1000
POSITIVE = (1, 3, 5)  # taui, Z1i, Z2i
GRAD_LIMIT = 0.1  # the scan's acceptance threshold on |dV/dx_i|


def sample_rows(stored):
    """The groups; a row may be in several.

    suspect:   F2 > 1
    suspect_G: F2 > 1 or G > 1, so it contains suspect
    """
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(RESULTS / "susy_diagnostics.parquet")
    groups = {
        "random": rng.choice(np.flatnonzero(stored < SUSY_CUT), N_RANDOM, replace=False),
        "suspect": d.row[d.F2 > SUSPECT_F2].to_numpy(),
        "suspect_G": d.row[(d.F2 > SUSPECT_F2) | (d.G > SUSPECT_G)].to_numpy(),
    }
    return pd.DataFrame(
        {
            "row": np.concatenate(list(groups.values())),
            "group": [name for name, rows in groups.items() for _ in rows],
        }
    )


def polish(x0, fluxes):
    """Newton from the stored point, plus what is recorded about the end point."""
    result = newton(
        lambda x: eq.F_susy(x, fluxes, "mpmath"),
        lambda x: eq.J_susy(x, fluxes, "mpmath"),
        x0,
        positive=POSITIVE,
    )
    with mp.workdps(eq.MP_DPS):
        moved = max(abs(a - b) / max(1, abs(b)) for a, b in zip(result.x, map(mp.mpf, x0)))
        cond = condition_number(eq.J_susy(result.x, fluxes, "mpmath"))
        record = {
            "status": result.status,
            "steps": result.steps,
            "final_F": float(result.residual),
            **{f"{name}_final": float(v) for name, v in zip(X_NAMES, result.x)},
            "point_50_digits": ";".join(mp.nstr(v, eq.MP_DPS) for v in result.x),
            "distance_moved": float(moved),
            "cond_J": float(cond),
            "Z_imag_ge_1": bool(result.x[3] >= 1 and result.x[5] >= 1),
        }
    gradient = eq.grad_V(x0, fluxes)
    record["max_abs_grad"] = float(np.max(np.abs(gradient)))  # nan stays nan
    record["grad_huge_or_nonfinite"] = bool(
        not np.isfinite(gradient).all() or record["max_abs_grad"] > GRAD_LIMIT
    )
    return record


def main():
    data = load_dataset()
    rows = sample_rows(data.FunctionValue.to_numpy())
    RESULTS.mkdir(exist_ok=True)
    rows.to_csv(RESULTS / "m2_rows.csv", index=False)

    records = {}
    start = time.time()
    unique = rows.row.unique()
    for count, row in enumerate(unique, 1):
        x0 = [float(data[c][row]) for c in X_NAMES]
        fluxes = [int(data[c][row]) for c in FLUX_NAMES]
        records[row] = polish(x0, fluxes)
        if count % 100 == 0:
            print(f"{count}/{len(unique)} rows, {time.time() - start:.0f} s", flush=True)

    out = rows.join(pd.DataFrame.from_dict(records, orient="index"), on="row")
    out.to_parquet(RESULTS / "m2_newton.parquet", index=False)
    summarise(out)


def summarise(out):
    print("\ncounts by status")
    print(pd.crosstab(out.status, out.group, margins=True).to_string())
    for name, group in out.groupby("group"):
        done = group[group.status == "converged"]
        print(f"\n{name}: {len(done)} converged of {len(group)}")
        if len(done):
            quantiles = done.distance_moved.quantile([0, 0.1, 0.5, 0.9, 0.99, 1])
            print("  distance moved, quantiles:")
            print("  " + "  ".join(f"q{q:g}={v:.3g}" for q, v in quantiles.items()))
            print(f"  moved more than 1e-3: {(done.distance_moved > 1e-3).sum()}")
            print(f"  steps: median {done.steps.median():g}, max {done.steps.max()}")
            print(f"  cond(J): median {done.cond_J.median():.3g}, max {done.cond_J.max():.3g}")
            print(f"  final Z1i, Z2i both >= 1: {done.Z_imag_ge_1.sum()}")
        print(f"  gradient huge or non-finite at stored point: {group.grad_huge_or_nonfinite.sum()}")


if __name__ == "__main__":
    main()
