"""Part A: why do some SUSY rows have a large unweighted |F_susy|^2?

    V = e^K * G,   G = 4 taui^2 |D_tau W|^2 + (D_Z W)^+ K^{-1} (D_Z W)

so a small V can come from a small e^K, or from a small metric-weighted norm G,
and G can be small while |F|^2 is not if the inverse metric is small.

Run from the repository root:  python -m verifier.susy_diagnostics
"""
import numpy as np
import pandas as pd

from . import equations as eq
from .model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset

SUSPECT_F2 = 1.0
SUSPECT_G = 1.0
ROW_IN_FULL = 2910


def diagnostics(data):
    susy = data[data.FunctionValue < SUSY_CUT]
    x = susy[X_NAMES].to_numpy().T
    fluxes = susy[FLUX_NAMES].to_numpy(dtype=float).T
    F = eq.F_susy(x, fluxes)
    ek = eq.expK(x)
    return pd.DataFrame(
        {
            "row": susy.index.to_numpy(),
            "V": susy.FunctionValue.to_numpy(),
            "F2": (F * F).sum(axis=0),
            "DtauW2": (F[:2] * F[:2]).sum(axis=0),
            "expK": ek,
            "G": susy.FunctionValue.to_numpy() / ek,
            "taui": x[1],
            "Z1i": x[3],
            "Z2i": x[5],
            "max_abs_coord": np.abs(x).max(axis=0),
        }
    )


def quantile_table(d):
    groups = {
        "rest": d[d.F2 <= SUSPECT_F2],
        "F2>1": d[d.F2 > SUSPECT_F2],
        "F2>100": d[d.F2 > 100],
    }
    columns = ["expK", "G", "F2", "taui", "Z1i", "Z2i", "max_abs_coord"]
    rows = {
        (column, name): group[column].quantile([0, 0.1, 0.5, 0.9, 1]).to_numpy()
        for column in columns
        for name, group in groups.items()
    }
    table = pd.DataFrame(rows, index=["min", "q10", "median", "q90", "max"]).T
    sizes = {name: len(group) for name, group in groups.items()}
    return table, sizes


def main():
    data = load_dataset()
    d = diagnostics(data)
    RESULTS.mkdir(exist_ok=True)
    d.to_parquet(RESULTS / "susy_diagnostics.parquet", index=False)

    table, sizes = quantile_table(d)
    print(f"SUSY rows: {len(d)}   group sizes: {sizes}\n")
    print(table.to_string(float_format=lambda v: f"{v:.3g}"))

    rest, suspect = d[d.F2 <= SUSPECT_F2], d[d.F2 > SUSPECT_F2]
    typical_ek = rest.expK.median()
    print("\nHypothesis test on the F2>1 rows")
    print(f"  median e^K of the rest: {typical_ek:.3g}")
    print(f"  suspect rows with e^K below the rest's 10% quantile: "
          f"{(suspect.expK < rest.expK.quantile(0.1)).sum()} of {len(suspect)}")
    print(f"  suspect rows still below the SUSY cut if e^K were the rest's median: "
          f"{(typical_ek * suspect.G < SUSY_CUT).sum()} of {len(suspect)}")
    print(f"  suspect rows with 4 taui^2 < 0.01: {(4 * suspect.taui**2 < 0.01).sum()}"
          f"   (rest: {(4 * rest.taui**2 < 0.01).mean():.2%})")
    print(f"  suspect rows where |D_tau W|^2 is over 90% of |F|^2: "
          f"{(suspect.DtauW2 > 0.9 * suspect.F2).sum()}")
    print("\nRows by G")
    for t in (0.1, SUSPECT_G, 100):
        print(f"  G > {t:g}: {(d.G > t).sum()}   of which F2 <= 1: "
              f"{((d.G > t) & (d.F2 <= SUSPECT_F2)).sum()}")
    print(f"  F2 > 1 or G > 1: {((d.F2 > SUSPECT_F2) | (d.G > SUSPECT_G)).sum()}")
    print("\n  the F2>100 rows:")
    print(d[d.F2 > 100].sort_values("F2").to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    i = ROW_IN_FULL
    x = [float(data[c][i]) for c in X_NAMES]
    fluxes = [int(data[c][i]) for c in FLUX_NAMES]
    ek = float(eq.expK(x))
    F = eq.F_susy(x, fluxes)
    G = data.FunctionValue[i] / ek
    G_tau = 4 * x[1] ** 2 * (F[0] ** 2 + F[1] ** 2)
    print(f"\nRow {i}")
    print(f"  FunctionValue = {float(data.FunctionValue[i])!r}")
    for name, value in zip(X_NAMES, x):
        print(f"  {name:5s} = {value!r}")
    print("  fluxes " + "  ".join(f"{n}={v}" for n, v in zip(FLUX_NAMES, fluxes)))
    for name, value in zip(["D_tau W", "D_Z1 W", "D_Z2 W"], F.reshape(3, 2)):
        print(f"  {name:7s} = {value[0]:+.6g} {value[1]:+.6g} i")
    print(f"  |F|^2 = {np.dot(F, F):.6g}")
    print(f"  e^K = {ek:.6g}")
    print(f"  G = V/e^K = {G:.6g}  (tau part {G_tau:.6g}, Z part {G - G_tau:.6g})")
    print(f"  4 taui^2 = {4 * x[1] ** 2:.6g}")
    print("  float64 grad V = " + np.array2string(eq.grad_V(x, fluxes), precision=3))


if __name__ == "__main__":
    main()
