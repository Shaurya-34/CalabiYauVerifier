"""The full verification ladder for one stored point, as one function.

Newton (50 digits) -> Krawczyk existence and side conditions. If Newton fails:
damped least squares; a zero it finds is proved the same way; where it is
stationary at |F| > 0, exclusion at depth 28 (D_K ball at 1e-3, and optionally
the relative box at 1e-2).

These are the steps of milestones 2-3, with nothing new except the D_K ball.
"""
import mpmath as mp
import numpy as np

from . import dk
from . import equations as eq
from .least_squares import descend
from .m2_newton import POSITIVE
from .m3_exclusion import rule_out
from .m3_krawczyk import verify
from .newton import newton
from .task1_dk import HEADLINE, exclude_ball, verdict

REL = "1e-2"


def _newton(x0, fluxes):
    return newton(
        lambda x: eq.F_susy(x, fluxes, "mpmath"),
        lambda x: eq.J_susy(x, fluxes, "mpmath"),
        x0,
        positive=POSITIVE,
    )


def climb(x0, fluxes, relative_box=True):
    """x0: six floats. Returns a flat record; see verdicts below.

    verdict_dk uses D_K <= 1e-3. verdict_rel uses relative distance <= 1e-2 and
    is filled only if relative_box (its exclusion proof is slow).
    """
    record = {"newton": None, "least_squares": "", "proof": "", "D_K": np.nan,
              "rel_distance": np.nan, "root": "", "excluded_dk": False, "excluded_rel": False,
              "error": ""}
    found = _newton(x0, fluxes)
    record["newton"] = found.status
    end = None
    if found.status != "converged":
        search = descend(x0, fluxes)
        end = record["least_squares"] = search["end"]
        if end == "zero found":
            found = _newton([search[f"{n}_final"] for n in
                             ("taur", "taui", "Z1r", "Z1i", "Z2r", "Z2i")], fluxes)
    if found.status == "converged":
        proof = verify(found.x, fluxes, x0)
        record["proof"] = proof["verdict"]
        if proof["verdict"] in ("proved", "out of region"):
            record["rel_distance"] = proof["distance_upper"]
            with mp.workdps(eq.MP_DPS):
                record["root"] = ";".join(mp.nstr(v, eq.MP_DPS) for v in found.x)
            record["D_K"] = dk.distance(x0, found.x)
    elif end == "stationary":
        try:
            record["excluded_dk"] = exclude_ball(x0, fluxes, HEADLINE)["ruled_out"]
        except ValueError as problem:  # no valid ball: stays undecided
            record["error"] = str(problem)
        if relative_box:
            record["excluded_rel"] = rule_out(x0, fluxes, REL)["verdict"] == "ruled out"

    proof = record["proof"] if record["proof"] in ("proved", "out of region") else None
    record["verdict_dk"] = verdict(proof, record["D_K"], end, record["excluded_dk"], HEADLINE)
    if relative_box:
        distance = record["rel_distance"]
        record["verdict_rel"] = verdict(proof, distance, end, record["excluded_rel"], REL)
    return record
