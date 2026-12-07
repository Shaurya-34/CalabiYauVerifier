import flint
import mpmath as mp
import numpy as np
import pandas as pd
import pytest

from verifier import equations as eq
from verifier.model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset

SEED = 1
FUNCTIONS = [eq.V, eq.F_susy, eq.J_susy]


@pytest.fixture(scope="module")
def data():
    return load_dataset()


def _rows(data, indices):
    return [
        (int(i), [float(data[c][i]) for c in X_NAMES], [int(data[c][i]) for c in FLUX_NAMES])
        for i in indices
    ]


@pytest.fixture(scope="module")
def sampled(data):
    """20 random rows, and 10 random SUSY rows; indices saved to results/."""
    rng = np.random.default_rng(SEED)
    random = rng.choice(len(data), 20, replace=False)
    susy = rng.choice(np.flatnonzero(data.FunctionValue < SUSY_CUT), 10, replace=False)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(
        {"set": ["random"] * 20 + ["susy"] * 10, "row": np.concatenate([random, susy])}
    ).to_csv(RESULTS / "m1_test_rows.csv", index=False)
    return {"random": _rows(data, random), "susy": _rows(data, susy)}


def _flat(value):
    if isinstance(value, np.ndarray):
        return list(value.ravel())
    if isinstance(value, list):
        return [v for item in value for v in _flat(item)]
    return [value]


def _exact(ball_part):
    """An exact arb number (midpoint or radius) as an mpf."""
    man, exp = ball_part.man_exp()
    return mp.ldexp(int(man), int(exp))


@pytest.mark.parametrize("function", FUNCTIONS)
def test_float_matches_mpmath(sampled, function):
    for row, x, fluxes in sampled["random"]:
        approx = _flat(function(x, fluxes, "float"))
        exact = _flat(function(x, fluxes, "mpmath"))
        assert len(approx) == len(exact)
        for k, (a, e) in enumerate(zip(approx, exact)):
            assert abs(float(a) - e) <= 1e-9 * abs(e), (row, k, a, mp.nstr(e, 20))


@pytest.mark.parametrize("function", FUNCTIONS)
def test_arb_ball_contains_mpmath(sampled, function, monkeypatch):
    # A 200-bit ball is narrower than the rounding error of a 50-digit (169-bit)
    # value, so the reference point is computed at 100 digits.
    monkeypatch.setattr(eq, "MP_DPS", 100)
    for row, x, fluxes in sampled["random"]:
        balls = _flat(function(x, fluxes, "arb"))
        points = _flat(function(x, fluxes, "mpmath"))
        assert len(balls) == len(points)
        for k, (ball, point) in enumerate(zip(balls, points)):
            assert isinstance(ball, flint.arb) and ball.is_finite(), (row, k, ball)
            with mp.workdps(100):
                assert abs(point - _exact(ball.mid())) <= _exact(ball.rad()), (row, k, ball)
                # and the ball is tight enough to be informative
                assert _exact(ball.rad()) <= mp.mpf("1e-20") * max(1, abs(point)), (row, k, ball)


def test_jacobian_matches_finite_differences(sampled):
    for row, x, fluxes in sampled["random"]:
        J = eq.J_susy(x, fluxes, "mpmath")
        with mp.workdps(eq.MP_DPS):
            for j in range(6):
                h = mp.mpf("1e-20") * max(1, abs(mp.mpf(x[j])))
                plus, minus = [mp.mpf(v) for v in x], [mp.mpf(v) for v in x]
                plus[j] += h
                minus[j] -= h
                Fp = eq.F_susy(plus, fluxes, "mpmath")
                Fm = eq.F_susy(minus, fluxes, "mpmath")
                for i in range(6):
                    fd = (Fp[i] - Fm[i]) / (2 * h)
                    assert abs(fd - J[i][j]) <= 1e-8 * abs(J[i][j]), (row, i, j)


def test_V_reproduces_stored_values(data, sampled):
    for row, x, fluxes in sampled["random"] + sampled["susy"]:
        stored = data.FunctionValue[row]
        assert abs(eq.V(x, fluxes) - stored) <= 1e-6 * stored, row


def test_susy_rows_are_small(sampled):
    """Sanity check only. The bound on |F|^2 is empirical: F is not weighted by
    e^K or the metric, and some rows with V below the cut have much larger |F|."""
    for row, x, fluxes in sampled["susy"]:
        F = eq.F_susy(x, fluxes)
        assert eq.V(x, fluxes) < SUSY_CUT, row
        assert np.dot(F, F) < 1.0, (row, np.dot(F, F))
