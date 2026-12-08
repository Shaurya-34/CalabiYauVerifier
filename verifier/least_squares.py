"""Where do the rows Newton failed on end up under damped least squares?

Levenberg-Marquardt on |F_susy|^2 from the stored point, 50 digits. This is a
local search: it labels a row, it proves nothing. No randomness.

Run from the repository root, after m2_newton:
    python -m verifier.least_squares
"""
from concurrent.futures import ProcessPoolExecutor

import mpmath as mp
import pandas as pd

from . import WORKERS
from . import equations as eq
from .model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset

MAX_ITERATIONS = 400
ZERO = "1e-15"  # |F| below this: a zero
STATIONARY = "1e-9"  # |J^T F| <= this * |J| |F|: |F| is stationary
RUNAWAY = 1e5  # some |coordinate| above this: running off
POSITIVE = (1, 3, 5)  # steps must keep taui, Z1i, Z2i positive


def descend(x0, fluxes):
    """end is one of: zero found / stationary / runaway / creeping / stuck."""
    with mp.workdps(eq.MP_DPS):
        x = mp.matrix([mp.mpf(v) for v in x0])
        start = x.copy()
        f = mp.matrix(eq.F_susy(list(x), fluxes, "mpmath"))
        damping = mp.mpf("1e-3")
        end = "creeping"
        for iteration in range(MAX_ITERATIONS):
            J = mp.matrix(eq.J_susy(list(x), fluxes, "mpmath"))
            gradient = J.T * f
            if mp.norm(f) < mp.mpf(ZERO):
                end = "zero found"
                break
            if mp.norm(gradient) <= mp.mpf(STATIONARY) * mp.mnorm(J, "f") * mp.norm(f):
                end = "stationary"
                break
            if max(abs(v) for v in x) > RUNAWAY:
                end = "runaway"
                break
            D = mp.diag([sum(J[k, j] * J[k, j] for k in range(6)) for j in range(6)])
            step = mp.lu_solve(J.T * J + damping * D, -gradient)
            new = x + step
            if all(new[i] > 0 for i in POSITIVE):
                new_f = mp.matrix(eq.F_susy(list(new), fluxes, "mpmath"))
                if mp.norm(new_f) < mp.norm(f):
                    x, f, damping = new, new_f, damping / 3
                    continue
            damping *= 4
            if damping > mp.mpf("1e30"):
                end = "stuck"
                break
        return {
            "end": end,
            "iterations": iteration,
            "final_F": float(mp.norm(f)),
            **{f"{name}_final": float(x[k]) for k, name in enumerate(X_NAMES)},
            "distance_moved": float(
                max(abs(x[k] - start[k]) / max(1, abs(start[k])) for k in range(6))
            ),
        }


def _task(item):
    row, x0, fluxes = item
    return {"row": row, **descend(x0, fluxes)}


def main():
    data = load_dataset()
    newton = pd.read_parquet(RESULTS / "m2_newton.parquet")
    failed = newton[newton.status != "converged"]
    items = [
        (int(row), [float(data[c][row]) for c in X_NAMES], [int(data[c][row]) for c in FLUX_NAMES])
        for row in failed.row.unique()
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        out = pd.DataFrame(pool.map(_task, items))
    out.to_parquet(RESULTS / "least_squares.parquet", index=False)

    joined = failed[["row", "group", "status"]].merge(out, on="row")
    print(pd.crosstab(joined.end, joined.group, margins=True).to_string())
    print("\nmedians by end")
    print(out.groupby("end")[["final_F", "taui_final", "Z1i_final", "Z2i_final", "distance_moved"]]
          .median().to_string())
    print("\nstationary rows")
    print(joined[joined.end == "stationary"][
        ["row", "group", "final_F", "taui_final", "Z1i_final", "Z2i_final", "distance_moved"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
