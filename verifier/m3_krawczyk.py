"""Milestone 3: Krawczyk existence proofs at the Newton points.

Run from the repository root, after m2_newton and least_squares:
    python -m verifier.m3_krawczyk
"""
from concurrent.futures import ProcessPoolExecutor

import flint
import mpmath as mp
import pandas as pd

from . import WORKERS
from . import equations as eq
from .krawczyk import prove
from .m2_newton import POSITIVE
from .model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset
from .newton import newton


def region_failures(X, bits):
    """Side conditions on the whole box X, so also at the zero inside it.
    The Z metric is positive definite exactly when its inverse is."""
    with flint.ctx.workprec(bits):
        (a, b), (_, d) = eq.inverse_metric_Z(X, bits)
        conditions = [  # name, quantity, strict
            ("taui>0", X[1], True),
            ("Z1i>=1", X[3] - 1, False),
            ("Z2i>=1", X[5] - 1, False),
            ("K_tau>0", 1 / (4 * X[1] * X[1]), True),
            ("Z metric minor 1 > 0", a, True),
            ("Z metric determinant > 0", a * d - b * b, True),
        ]
        failures = []
        for name, q, strict in conditions:
            if (q > 0) if strict else (q >= 0):
                continue
            violated = (q <= 0) if strict else (q < 0)
            failures.append(f"{name} {'violated' if violated else 'not decided'}")
        return failures


def distance_bounds(X, stored, bits):
    """Bounds on max_k |zero_k - stored_k| / max(1, |stored_k|), zero in X."""
    with flint.ctx.workprec(bits):
        lower, upper = [], []
        for x, s in zip(X, stored):
            gap = x - flint.arb(s)
            lower.append(float(gap.abs_lower()) / max(1.0, abs(s)))
            upper.append(float(gap.abs_upper()) / max(1.0, abs(s)))
        return max(lower), max(upper)


def verify(centre, fluxes, stored):
    """Proof, side conditions and distance for one zero.

    centre: the 50-digit point (mpf list); stored: the dataset's floats.
    verdict: "proved" / "out of region" / "undecided".
    """
    result = prove(
        lambda v, bits: eq.F_susy(v, fluxes, "arb", bits),
        lambda v, bits: eq.J_susy(v, fluxes, "arb", bits),
        centre,
        eq.J_susy(centre, fluxes, "mpmath"),
    )
    record = {
        "verdict": result["verdict"],
        "radius": result.get("radius"),
        "bits": result.get("bits"),
        "max_bits": result["max_bits"],
        "failed_conditions": "",
        "distance_lower": None,
        "distance_upper": None,
        "arb_F_at_centre": None,
    }
    if result["verdict"] != "proved":
        return record
    bits = result["bits"]
    failures = region_failures(result["X"], bits)
    if failures:
        record["verdict"] = "out of region"
        record["failed_conditions"] = "; ".join(failures)
    record["distance_lower"], record["distance_upper"] = distance_bounds(result["X"], stored, bits)
    with flint.ctx.workprec(bits):
        F = eq.F_susy(result["c"], fluxes, "arb", bits)
        record["arb_F_at_centre"] = float(sum(f.abs_upper() * f.abs_upper() for f in F).sqrt())
    return record


def _task(item):
    row, source, point, fluxes, stored = item
    with mp.workdps(eq.MP_DPS):
        centre = [mp.mpf(v) for v in point]
    if source == "least squares":  # Newton failed from the stored point; polish
        polished = newton(
            lambda x: eq.F_susy(x, fluxes, "mpmath"),
            lambda x: eq.J_susy(x, fluxes, "mpmath"),
            centre,
            positive=POSITIVE,
        )
        assert polished.status == "converged", (row, polished.status)
        centre = polished.x
    return {"row": row, "centre_from": source, **verify(centre, fluxes, stored)}


def items(data):
    """Every converged row, plus rows where least squares found a zero."""
    out = pd.read_parquet(RESULTS / "m2_newton.parquet")
    done = out[out.status == "converged"].drop_duplicates("row")
    found = pd.read_parquet(RESULTS / "least_squares.parquet")
    found = found[found.end == "zero found"]
    points = [(r, "newton", p.split(";")) for r, p in zip(done.row, done.point_50_digits)]
    points += [
        (r.row, "least squares", [float(getattr(r, f"{n}_final")) for n in X_NAMES])
        for r in found.itertuples()
    ]
    return [
        (int(row), source, point, [int(data[c][row]) for c in FLUX_NAMES],
         [float(data[c][row]) for c in X_NAMES])
        for row, source, point in points
    ]


def main():
    work = items(load_dataset())
    with ProcessPoolExecutor(WORKERS) as pool:
        out = pd.DataFrame(pool.map(_task, work, chunksize=5))
    out.to_parquet(RESULTS / "m3_krawczyk.parquet", index=False)
    print(f"{len(out)} zeros checked")
    print(out.verdict.value_counts().to_string())
    print("\nradius x bits of the proofs")
    proved = out[out.verdict != "undecided"]
    print(pd.crosstab(proved.radius, proved.bits.astype(int), margins=True).to_string())
    print("\nfailed side conditions")
    print(out[out.failed_conditions != ""][["row", "failed_conditions"]].to_string(index=False))
    print("\nundecided")
    print(out[out.verdict == "undecided"][["row", "max_bits"]].to_string(index=False))
    print(f"\nlargest arb bound on |F(centre)|: {proved.arb_F_at_centre.max():.3e}")
    print(out[out.centre_from == "least squares"].T.to_string())


if __name__ == "__main__":
    main()
