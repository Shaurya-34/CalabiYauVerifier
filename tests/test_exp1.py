"""Experiment 1: sampling, counting, both optimisers, matching, the loophole."""
import numpy as np
import pandas as pd
import pytest

from experiments.exp1 import arms
from verifier import equations as eq
from verifier.model import FLUX_NAMES, RESULTS, load_dataset

ROW = 934028  # a row with a proved zero


def known_root():
    data = load_dataset()
    found = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    root = np.array([float(v) for v in found.point_50_digits[ROW].split(";")])
    return root, [int(data[c][ROW]) for c in FLUX_NAMES]


def test_flux_set_and_sample():
    # size of the enumerated set, by convolving the counts of each square
    total = np.array([1])
    for values in [range(17), range(-16, 17), range(-16, 17)] * 2:
        total = np.convolve(total, np.bincount([v * v for v in values]))
    assert total[:277].sum() == 30_770_178
    f = arms.sample_fluxes(5000)
    assert (f[:, [0, 3]] >= 0).all() and (np.abs(f) <= 16).all()
    assert ((f * f).sum(axis=1) <= 276).all()
    assert np.array_equal(f[:100], arms.sample_fluxes(100))


def test_fast_evaluation_matches_the_verifier():
    root, fluxes = known_root()
    x = root * 1.03
    assert arms.value_V(x.tolist(), fluxes) == pytest.approx(float(eq.V(x, fluxes)), rel=1e-12)
    F = eq.F_susy(x, fluxes)
    assert arms.value_F2(x.tolist(), fluxes) == pytest.approx(float(F @ F), rel=1e-12)
    np.testing.assert_allclose(arms.gradient_V(x.tolist(), fluxes), eq.grad_V(x, fluxes), rtol=1e-12)
    expected = 2 * eq.J_susy(x, fluxes).T @ F
    g = arms.gradient_F2(x.tolist(), fluxes)
    np.testing.assert_allclose(g, expected, rtol=1e-10)
    assert g.flags.c_contiguous


def test_evaluation_counter_is_exact():
    calls = {"value": 0, "gradient": 0}

    def value(x):
        calls["value"] += 1
        return float(sum((v - 1) ** 2 for v in x))

    def gradient(x):
        calls["gradient"] += 1
        return np.array([2 * (v - 1) for v in x])

    objective = arms.Objective(value, gradient)
    run = arms.slsqp(objective, np.full(6, 3.0))
    assert (run["n_value"], run["n_gradient"]) == (calls["value"], calls["gradient"])
    assert objective.count == sum(calls.values()) > 0
    np.testing.assert_allclose(run["x"], 1, atol=1e-4)

    # a cap stops the run after exactly that many calls of either kind
    calls.update(value=0, gradient=0)
    run = arms.slsqp(arms.Objective(value, gradient, cap=3), np.full(6, 3.0))
    assert run["capped"] and sum(calls.values()) == 3 == run["n_value"] + run["n_gradient"]

    # CMA-ES stops at its budget, in the middle of a generation of 9
    calls.update(value=0)
    objective = arms.Objective(value)
    out = arms.cma_es(objective, np.full(6, 3.0), seed=1, budgets=[10, 100])
    assert [o["n_value"] for o in out] == [10, 100]
    assert objective.n_value == calls["value"] == 100


@pytest.mark.parametrize("which", ["V", "F"])
def test_slsqp_reaches_a_susy_root(which):
    root, fluxes = known_root()
    run = arms.slsqp(arms.Objective.for_arm(which, fluxes), root * 1.01)
    assert arms.value_F2(run["x"].tolist(), fluxes) < 1e-3
    np.testing.assert_allclose(run["x"], root, rtol=1e-2)


@pytest.mark.parametrize("which", ["V", "F"])
def test_cma_es_reaches_a_susy_root(which):
    root, fluxes = known_root()
    # small initial spread: the test is that it converges onto this root
    out = arms.cma_es(arms.Objective.for_arm(which, fluxes), root * 1.01, seed=1,
                      budgets=[20_000], stds=[0.02] * 6)
    x = out[0]["x"]
    assert arms.value_F2(x.tolist(), fluxes) < 1e-3
    np.testing.assert_allclose(x, root, rtol=1e-2)


def test_cma_es_respects_only_the_lower_bounds():
    # the minimum is at -5 in every coordinate: real parts may go there, the
    # imaginary parts must stop at the bound
    objective = arms.Objective(lambda x: float(sum((v + 5) ** 2 for v in x)))
    x = arms.cma_es(objective, np.ones(6), seed=1, budgets=[5000])[0]["x"]
    np.testing.assert_allclose(x[[0, 2, 4]], -5, atol=1e-3)
    assert (x[[1, 3, 5]] >= arms.LOWER).all() and (x[[1, 3, 5]] < 1e-2).all()


def test_quantile_matching_gives_equal_accept_rates():
    rng = np.random.default_rng(0)
    G = rng.lognormal(0, 4, 50_000)
    V = G * rng.lognormal(-9, 3, 50_000)
    F2 = G * rng.lognormal(0, 2, 50_000)
    inside = rng.random(50_000) < 0.7
    for t in arms.THRESHOLDS:
        tau = arms.matched_threshold(V, F2, inside, t)
        assert (inside & (F2 < tau)).sum() == (inside & (V < t)).sum() > 0
    assert arms.matched_threshold(V, F2, inside, 0.0) == 0.0


def test_loophole_label():
    root, fluxes = known_root()
    far = np.array([0.5, 40.0, 0.3, 60.0, -0.2, 80.0])  # far out: e^K tiny
    near = np.array([0.5, 1.0, 0.3, 1.2, -0.2, 1.3])
    points = np.array([far, near, root])
    F = eq.F_susy(points.T, np.array([fluxes] * 3).T)
    labels = arms.is_loophole(eq.expK(points.T), (F * F).sum(axis=0))
    assert labels.tolist() == [True, False, False]
    assert arms.in_region(points).tolist()[:2] == [True, True]


def test_baseline_ranges_and_nesting():
    x = arms.baseline_points(3, 10_000)
    assert (np.abs(x[:, [0, 2, 4]]) <= 2).all()
    assert (x[:, [3, 5]] >= 1).all() and (x[:, [3, 5]] <= 1e6).all()
    assert (x[:, 1] >= 1e-3).all() and (x[:, 1] <= 1e4).all()
    assert np.array_equal(x[:100], arms.baseline_points(3, 100))
