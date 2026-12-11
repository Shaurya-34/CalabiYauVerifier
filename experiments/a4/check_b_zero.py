"""A4, Check B follow-up (not pre-registered): why does widening the flux fail?

The interval proof must rule out every REAL flux in the interval, not only the
integers. Look for a zero at a non-integer flux inside the moduli box (floating
point, flux within +-1), and prove any that is found with Krawczyk.

    python -m experiments.a4.check_b_zero
Writes results/a4/check_b_zero.txt.
"""
import flint
import numpy as np
from scipy.optimize import least_squares

from verifier import equations as eq
from verifier.krawczyk import judge, operator
from verifier.m3_exclusion import box
from verifier.model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset

from .check_b import DELTA, SEED

ROWS = (574022, 609702, 997229, 1073763, 1289412)
RADIUS = "1e-7"  # of the proof box


def nearest_to_zero(lo, hi, flux, unit, rng):
    """Smallest |F| found over moduli in [lo, hi] and flux + t * unit, |t| <= 1."""
    best = None
    for _ in range(5):
        z0 = np.append(rng.uniform(lo, hi), rng.uniform(-1, 1))
        run = least_squares(
            lambda z: eq.F_susy(z[:6], flux + z[6] * unit), z0,
            jac=lambda z: np.column_stack([eq.J_susy(z[:6], flux + z[6] * unit),
                                           eq.F_susy(z[:6], unit)]),
            bounds=(np.append(lo, -1), np.append(hi, 1)), x_scale=np.append(hi - lo, 0.01),
            xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=200)
        if best is None or run.cost < best.cost:
            best = run
    x, t = best.x[:6], best.x[6]
    return x, t, float(np.linalg.norm(eq.F_susy(x, flux + t * unit)))


def proved_inside(x, flux, lo, hi):
    """Krawczyk: exactly one zero in a small box around x, itself inside [lo, hi]."""
    with flint.ctx.workprec(eq.ARB_BITS):
        balls = [flint.arb(float(v)) for v in flux]
        c = [flint.arb(float(v)) for v in x]
        X = [m + flint.arb(0, 1) * flint.arb(RADIUS) for m in c]
        Y = flint.arb_mat([[flint.arb(float(v)) for v in row]
                           for row in np.linalg.inv(eq.J_susy(x, flux))])
        K = operator(lambda v: eq.F_susy(v, balls, "arb"),
                     lambda v: eq.J_susy(v, balls, "arb"), c, X, Y)
        inside = all(b > flint.arb(float(a)) and b < flint.arb(float(z))
                     for b, a, z in zip(X, lo, hi))
        return judge(K, X) == "proved" and inside


def main():
    data = load_dataset()
    components = np.random.default_rng(SEED).integers(0, 6, len(ROWS))
    rng = np.random.default_rng(0)
    lines = ["Why (not pre-registered): the interval covers every real flux in it, not only",
             "integers. Search for a zero at a non-integer flux inside the same moduli box,",
             "flux within +-1:", ""]
    for row, k in zip(ROWS, components):
        stored = [float(data[c][row]) for c in X_NAMES]
        flux = np.array([float(data[c][row]) for c in FLUX_NAMES])
        lo, hi = (np.array([int(v.p) / int(v.q) for v in end]) for end in box(stored, DELTA))
        unit = np.eye(6)[k]
        x, t, size = nearest_to_zero(lo, hi, flux, unit, rng)
        what = f"smallest |F| found {size:.1e}, no zero found (not a proof of none)"
        if size < 1e-8:
            proved = proved_inside(x, flux + t * unit, lo, hi)
            what = (f"zero at {FLUX_NAMES[k]} = {int(flux[k])} {t:+.6f}, "
                    + ("PROVED to exist: no interval proof can succeed here" if proved
                       else "found numerically, not proved"))
        lines.append(f"  row {row:7d}: {what}")
    lines += ["",
              "The proof as run also splits only the moduli, never the flux interval, so the",
              "spread it causes in F does not shrink however small the moduli boxes get."]
    text = "\n".join(lines) + "\n"
    (RESULTS / "a4" / "check_b_zero.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
