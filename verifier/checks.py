"""Whole-dataset and cross-back-end checks (formerly one-off commands).

Run from the repository root, after susy_diagnostics and m2_newton:
    python -m verifier.checks
The output is also written to results/checks.txt.
"""
from concurrent.futures import ProcessPoolExecutor

import flint
import mpmath as mp
import numpy as np
import pandas as pd
import sympy as sp

from . import WORKERS
from . import equations as eq
from .model import (FLUX_NAMES, FLUXES, RESULTS, SUSY_CUT, X, X_NAMES, load_dataset,
                    load_expressions)

SEED = 5  # the random rational point of the symbolic checks
CHUNK = 100_000
GRAD_LIMIT = 0.1
EXTREME_ROWS = (2910, 23542)  # largest |F| among SUSY rows; largest |coordinate|
AGREE = 1e-9  # float64 against mpmath, relative

_lines = []


def say(text=""):
    print(text, flush=True)
    _lines.append(str(text))


def all_rows(data):
    x = data[X_NAMES].to_numpy().T
    fluxes = data[FLUX_NAMES].to_numpy(dtype=float).T
    stored = data.FunctionValue.to_numpy()
    V, grad = [], []
    for lo in range(0, len(data), CHUNK):
        part = (x[:, lo : lo + CHUNK], fluxes[:, lo : lo + CHUNK])
        V.append(eq._evaluate("V", *part, "float")[0])
        grad.append(np.abs(eq.grad_V(*part)).max(axis=0))
    V, grad = np.concatenate(V), np.concatenate(grad)
    relative = np.abs(np.abs(V) - stored) / stored
    say(f"All {len(data)} rows, float64 V against FunctionValue")
    say(f"  non-finite {(~np.isfinite(V)).sum()}, relative difference > 1e-6: "
        f"{(relative > 1e-6).sum()}, largest {relative.max():.3e}")
    say(f"  Re V < 0: {(V.real < 0).sum()}, largest |Im V / Re V| {np.abs(V.imag / V.real).max():.3e}")
    say("All rows, float64 gradient")
    say(f"  non-finite {(~np.isfinite(grad)).sum()}, some |dV/dx_i| > {GRAD_LIMIT}: "
        f"{(grad > GRAD_LIMIT).sum()}, largest {np.nanmax(grad):.8f}")
    say("All rows, domain")
    say(f"  Z1i < 1 or Z2i < 1: {((x[3] < 1) | (x[5] < 1)).sum()}")
    say(f"  largest |coordinate| > 1e3: {(np.abs(x).max(axis=0) > 1e3).sum()}, "
        f"> 1e6: {(np.abs(x).max(axis=0) > 1e6).sum()}")


def symbolic():
    """The conjugate files are conjugates, and K^{Z Zbar} is the inverse of
    d d-bar K, with K = log(EK)."""
    ex = load_expressions()
    rng = np.random.default_rng(SEED)
    values = {v: sp.Rational(int(rng.integers(1, 50)), 17) for v in X}
    values.update({f: int(rng.integers(-9, 9)) for f in FLUXES})
    pairs = [(ex["DtauW"], ex["DtaubW"]), *zip(ex["DZW"], ex["DZbW"])]
    worst = max(abs(sp.N(sp.conjugate(a.subs(values)) - b.subs(values), 40)) for a, b in pairs)
    K = sp.log(ex["EK"])
    metric = sp.Matrix([[sp.diff(K, a, b) / 4 for b in (X[3], X[5])] for a in (X[3], X[5])])
    product = (metric * ex["KZZb"]).subs(values).evalf(40)
    error = max(abs(v) for v in product - sp.eye(2))
    say("Symbolic checks at one random rational point")
    say(f"  |conj(DW) - DbW| {float(worst):.1e}, KZZb symmetric {ex['KZZb'][0, 1] == ex['KZZb'][1, 0]}, "
        f"KZZb real {not ex['KZZb'].has(sp.I)}, |metric * KZZb - 1| {float(error):.1e}")


def g_two_ways(data):
    """G = V/e^K against the sum assembled from F and the inverse metric."""
    d = pd.read_parquet(RESULTS / "susy_diagnostics.parquet")
    rows = d.row.to_numpy()
    x = data[X_NAMES].to_numpy()[rows].T
    fluxes = data[FLUX_NAMES].to_numpy(dtype=float)[rows].T
    F = eq.F_susy(x, fluxes)
    inverse = eq._evaluate("KZZb", x, np.zeros_like(fluxes), "float").real
    dz = F[2::2] + 1j * F[3::2]
    G = 4 * x[1] * x[1] * (F[0] * F[0] + F[1] * F[1])
    for i in range(2):
        for j in range(2):
            G = G + (np.conj(dz[i]) * inverse[2 * i + j] * dz[j]).real
    relative = np.abs(G - d.G.to_numpy()) / d.G.to_numpy()
    say("G on the SUSY rows: V/e^K against 4 taui^2 |D_tau W|^2 + DbW K^-1 DW")
    say(f"  relative difference: median {np.median(relative):.1e}, largest {relative.max():.1e}")


def extreme_rows(data):
    say("Extreme rows at 50 and 150 digits")
    for row in EXTREME_ROWS:
        x = [float(data[c][row]) for c in X_NAMES]
        fluxes = [int(data[c][row]) for c in FLUX_NAMES]
        for digits in (50, 150):
            eq.MP_DPS = digits
            V = eq.V(x, fluxes, "mpmath")
            F = eq.F_susy(x, fluxes, "mpmath")
            say(f"  row {row} at {digits}: V {mp.nstr(V, 12)}, |F| {mp.nstr(mp.norm(F), 12)}")
        eq.MP_DPS = 50


def newton_points(data):
    out = pd.read_parquet(RESULTS / "m2_newton.parquet")
    done = out[out.status == "converged"].drop_duplicates("row")
    eq.MP_DPS = 100
    worst = 0
    for row, point in zip(done.row, done.point_50_digits):
        fluxes = [int(data[c][row]) for c in FLUX_NAMES]
        with mp.workdps(100):
            x = [mp.mpf(s) for s in point.split(";")]
            worst = max(worst, mp.norm(eq.F_susy(x, fluxes, "mpmath")))
    eq.MP_DPS = 50
    say(f"Saved Newton points re-evaluated at 100 digits: {len(done)} rows, "
        f"largest |F| {mp.nstr(worst, 3)}")

    random = out[(out.group == "random") & (out.status == "converged")]
    d = pd.read_parquet(RESULTS / "susy_diagnostics.parquet").set_index("row")
    ranks = [np.corrcoef(random.distance_moved.rank(), d.loc[random.row, c].rank())[0, 1]
             for c in ("F2", "G")]
    say(f"Random converged rows, rank correlation of distance moved with F2 {ranks[0]:.2f}, "
        f"with G {ranks[1]:.2f}")


def _mid(ball):
    man, exp = ball.mid().man_exp()
    return mp.ldexp(int(man), int(exp))


def _rad(ball):
    man, exp = ball.rad().man_exp()
    return mp.ldexp(int(man), int(exp))


def compare_backends(item):
    """float64, mpmath (50 digits) and arb (200 bits) at one stored point."""
    row, x, fluxes, stored = item
    with mp.workdps(60):
        V = {b: eq.V(x, fluxes, b) for b in ("float", "mpmath", "arb")}
        F = {b: eq.F_susy(x, fluxes, b) for b in ("float", "mpmath", "arb")}
        exact = [*F["mpmath"], V["mpmath"]]
        balls = [*F["arb"], V["arb"]]
        norm = mp.norm(F["mpmath"])
        float_F = mp.norm([mp.mpf(float(a)) - b for a, b in zip(F["float"], F["mpmath"])]) / norm
        float_V = abs(mp.mpf(float(V["float"])) - V["mpmath"]) / V["mpmath"]
        # mpmath at 50 digits carries its own rounding error, hence the 1e-30.
        outside = any(
            abs(e - _mid(b)) > _rad(b) + mp.mpf("1e-30") * max(norm, abs(e))
            for e, b in zip(exact, balls)
        )
        with flint.ctx.workprec(200):
            arb_below = V["arb"] < flint.arb(SUSY_CUT)
            arb_above = V["arb"] > flint.arb(SUSY_CUT)
        below = {
            "stored": stored < SUSY_CUT,
            "float": float(V["float"]) < SUSY_CUT,
            "mpmath": V["mpmath"] < mp.mpf(SUSY_CUT),
            "arb": True if arb_below else False if arb_above else None,
        }
        return {
            "row": row,
            "float_error_F": float(float_F),
            "float_error_V": float(float_V),
            "mpmath_outside_arb": bool(outside),
            "cut_disagrees": len(set(below.values())) > 1,
        }


def backends(data):
    rows = pd.read_csv(RESULTS / "m2_rows.csv").row.unique()
    items = [
        (int(r), [float(data[c][r]) for c in X_NAMES], [int(data[c][r]) for c in FLUX_NAMES],
         float(data.FunctionValue[r]))
        for r in rows
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        out = pd.DataFrame(pool.map(compare_backends, items, chunksize=10))
    out.to_csv(RESULTS / "backend_agreement.csv", index=False)
    bad = out[(out.float_error_F > AGREE) | (out.float_error_V > AGREE)
              | out.mpmath_outside_arb | out.cut_disagrees]
    say(f"float64 / mpmath / arb at the stored points of {len(out)} group rows")
    say(f"  largest float64 relative error: F {out.float_error_F.max():.1e}, "
        f"V {out.float_error_V.max():.1e}")
    say(f"  mpmath outside the arb ball: {out.mpmath_outside_arb.sum()}, "
        f"side of the SUSY cut disagrees: {out.cut_disagrees.sum()}")
    say(f"  rows with any disagreement (float64 error > {AGREE:g}): {len(bad)}")
    if len(bad):
        say(bad.to_string(index=False))


def main():
    data = load_dataset()
    all_rows(data)
    symbolic()
    g_two_ways(data)
    extreme_rows(data)
    newton_points(data)
    backends(data)
    (RESULTS / "checks.txt").write_text("\n".join(_lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
