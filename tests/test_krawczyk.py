from fractions import Fraction

import flint
import mpmath as mp
import numpy as np
import pytest

from verifier import equations as eq
from verifier.krawczyk import excludes_zero, exclude, exact, judge, operator, prove
from verifier.m3_krawczyk import region_failures, verify
from verifier.model import FLUX_NAMES, X_NAMES, load_dataset
from verifier.newton import newton

# First SUSY row of results/m1_test_rows.csv; its zero is proved.
SUSY_ROW = 106798


# --- toy systems -----------------------------------------------------------
# 1D: x^2 - 2 = 0.  2D (ASSUMPTION about the lesson): x^2 + y^2 = 4, x = y.
# Both have their positive zero at sqrt(2) in every coordinate.

TOYS = {
    1: (lambda v: [v[0] * v[0] - 2], lambda v: [[2 * v[0]]]),
    2: (lambda v: [v[0] * v[0] + v[1] * v[1] - 4, v[0] - v[1]],
        lambda v: [[2 * v[0], 2 * v[1]], [flint.arb(1), flint.arb(-1)]]),
}


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize(
    "lo, hi, expected",
    [("1.404", "1.424", "proved"), ("1.15", "1.25", "ruled out"), ("-1", "2", "undecided")],
)
def test_toy(n, lo, hi, expected):
    F, J = TOYS[n]
    with flint.ctx.workprec(200):
        X = [flint.arb(lo).union(flint.arb(hi))] * n
        c = [x.mid() for x in X]
        jacobian = np.array([[float(v) for v in row] for row in J(c)])
        Y = flint.arb_mat([[flint.arb(float(v)) for v in row] for row in np.linalg.inv(jacobian)])
        assert judge(operator(F, J, c, X, Y), X) == expected


def test_subdivision_toys():
    F, J = TOYS[2]

    def run(lo, hi):
        return exclude(F, J, lambda v: [[2 * v[0], 2 * v[1]], [1, -1]],
                       [flint.fmpq(*lo)] * 2, [flint.fmpq(*hi)] * 2)

    assert run((1, 1), (6, 5))["excluded"] == 1  # [1, 1.2]: no zero
    with_zero = run((1, 1), (2, 1))
    assert with_zero["excluded"] < 1 and with_zero["root_found"]


# --- the flux equations ----------------------------------------------------


@pytest.fixture(scope="module")
def row():
    data = load_dataset()
    stored = [float(data[c][SUSY_ROW]) for c in X_NAMES]
    fluxes = [int(data[c][SUSY_ROW]) for c in FLUX_NAMES]
    return stored, fluxes


def _polish(start, fluxes):
    return newton(
        lambda x: eq.F_susy(x, fluxes, "mpmath"),
        lambda x: eq.J_susy(x, fluxes, "mpmath"),
        start,
        positive=(1, 3, 5),
    )


@pytest.fixture(scope="module")
def root(row):
    stored, fluxes = row
    result = _polish(stored, fluxes)
    assert result.status == "converged"
    return result.x


def _prove(centre, fluxes, radii):
    return prove(
        lambda v, bits: eq.F_susy(v, fluxes, "arb", bits),
        lambda v, bits: eq.J_susy(v, fluxes, "arb", bits),
        centre,
        eq.J_susy(centre, fluxes, "mpmath"),
        radii,
    )


def test_box_evaluation_encloses_points(row):
    """The proofs rest on this: F and J of a box contain F and J at every point
    of the box (a back-end that dropped the radius would still 'prove' things)."""
    stored, fluxes = row
    rng = np.random.default_rng(3)
    with flint.ctx.workprec(200):
        X = [flint.arb(v) + flint.arb(0, 1) * flint.arb("1e-3") for v in stored]
        F_box, J_box = eq.F_susy(X, fluxes, "arb"), eq.J_susy(X, fluxes, "arb")
        for _ in range(20):
            point = [float(v + 0.999e-3 * u) for v, u in zip(stored, rng.uniform(-1, 1, 6))]
            F, J = eq.F_susy(point, fluxes, "arb"), eq.J_susy(point, fluxes, "arb")
            assert all(b.contains(v) for b, v in zip(F_box, F))
            assert all(b.contains(v) for bs, vs in zip(J_box, J) for b, v in zip(bs, vs))
        assert not excludes_zero(F_box)  # the box holds a zero


def test_exact_conversion():
    with mp.workdps(50):
        for v in (mp.mpf(0), -mp.sqrt(2) / 1024, mp.pi * 10**13):
            man, exp = exact(v).man_exp()
            assert mp.ldexp(int(man), int(exp)) == v
            assert exact(v).rad() == 0


def test_mpf_is_refused_by_the_arb_backend(row):
    with pytest.raises(TypeError):
        eq.F_susy([mp.mpf(1)] * 6, row[1], "arb")


def test_susy_row_is_proved(row, root):
    stored, fluxes = row
    record = verify(root, fluxes, stored)
    assert record["verdict"] == "proved" and record["radius"] == "1e-30"
    assert record["distance_upper"] < 1e-2


def test_region_conditions():
    with flint.ctx.workprec(200):
        inside = [flint.arb(v) for v in (0.1, 1.0, 0.2, 2.0, 0.3, 3.0)]
        assert region_failures(inside, 200) == []
        below = inside[:3] + [flint.arb("0.9")] + inside[4:]
        assert "Z1i>=1 violated" in region_failures(below, 200)
        straddles = inside[:3] + [flint.arb(1) + flint.arb(0, 1) * flint.arb("1e-8")] + inside[4:]
        assert region_failures(straddles, 200) == ["Z1i>=1 not decided"]


def test_shifted_root_is_not_proved(row, root):
    """Negative control: 1e-2 (relative) away from a proved zero."""
    _, fluxes = row
    with mp.workdps(eq.MP_DPS):
        shifted = [v + mp.mpf("1e-2") * max(1, abs(v)) for v in root]
    assert _prove(shifted, fluxes, ("1e-12",))["verdict"] == "undecided"


@pytest.mark.parametrize("flux", range(6))
def test_tampered_flux(row, root, flux):
    """Change one flux by +1. Neither the old zero nor anything found from the
    stored point within 1e-2 of it may be proved."""
    stored, fluxes = row
    tampered = fluxes.copy()
    tampered[flux] += 1
    assert _prove(root, tampered, ("1e-30", "1e-12", "1e-8"))["verdict"] == "undecided"
    result = _polish(stored, tampered)
    if result.status == "converged":
        record = verify(result.x, tampered, stored)
        assert not (record["verdict"] == "proved" and record["distance_upper"] <= 1e-2)


def test_verdicts_do_not_depend_on_the_order():
    """Includes a row that is out of region (646292) and the one whose zero was
    found by least squares (21705)."""
    from verifier.m3_exclusion import rule_out
    from verifier.m3_krawczyk import _task, items

    work = items(load_dataset())
    chosen = [w for w in work if w[0] in (646292, 21705)]
    assert len(chosen) == 2
    chosen += work[:3] + work[-3:]
    forward = [_task(w) for w in chosen]
    backward = [_task(w) for w in reversed(chosen)]
    assert forward == backward[::-1]

    data = load_dataset()
    boxes = [([float(data[c][r]) for c in X_NAMES], [int(data[c][r]) for c in FLUX_NAMES])
             for r in (997229, 574022)]
    first = [rule_out(x, f, "1e-3") for x, f in boxes]
    second = [rule_out(x, f, "1e-3") for x, f in reversed(boxes)]
    assert first == second[::-1]
