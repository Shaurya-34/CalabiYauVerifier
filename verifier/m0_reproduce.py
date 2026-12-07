"""Milestone 0: rebuild V and compare with the stored FunctionValue.

Run from the repository root:  python -m verifier.m0_reproduce
Exit code 1 means the gate failed.
"""
import sys

import mpmath as mp
import numpy as np
import pandas as pd
import sympy as sp

from .model import FLUXES, RESULTS, SUSY_CUT, X, build_V, load_dataset, load_expressions

SEED = 0
GATE = 1e-6


def sample_rows(stored):
    rng = np.random.default_rng(SEED)
    susy = rng.choice(np.flatnonzero(stored < SUSY_CUT), 10, replace=False)
    other = rng.choice(np.flatnonzero(stored >= SUSY_CUT), 10, replace=False)
    return np.concatenate([susy, other])


def main():
    data = load_dataset()
    V = build_V(load_expressions())
    symbols = X + FLUXES
    names = [s.name for s in symbols]
    f_float = sp.lambdify(symbols, V, [{"zeta": lambda _: 1.2020569031595942}, "numpy"])
    f_mp = sp.lambdify(symbols, V, "mpmath")

    records = []
    for row in sample_rows(data.FunctionValue.to_numpy()):
        values = data.loc[row, names]
        args = [float(v) for v in values]
        stored = float(data.FunctionValue[row])
        # The scan records abs(V) (utils/optimization_worker.py, objective()).
        v_float = float(np.abs(f_float(*map(np.float64, args))))
        with mp.workdps(50):
            v_mp = abs(f_mp(*map(mp.mpf, args)))
            diff_float = abs(v_float - stored) / abs(stored)
            diff_mp = float(abs(v_mp - stored) / abs(stored))
            records.append(
                {
                    "row": int(row),
                    "stored_V": repr(stored),
                    "V_float64": repr(v_float),
                    "V_mpmath": mp.nstr(v_mp, 50),
                    "relative_difference": f"{max(diff_float, diff_mp):.3e}",
                }
            )

    out = pd.DataFrame(records)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "m0_reproduce.csv", index=False)

    worst = out.relative_difference.astype(float).max()
    print(out.assign(V_mpmath=out.V_mpmath.str[:20]).to_string(index=False))
    passed = worst < GATE
    print(f"\nlargest relative difference: {worst:.3e}  gate {GATE:g}: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
