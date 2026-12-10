"""Both Task 3 objectives on a SUSY point whose position is known exactly.

The point is the proved zero of dataset row 934028. Both runs start 1% away
(D_K about 0.013). "Reach" means: accepted, ends within D_K <= 1e-3 of the zero,
and Newton from the end point lands on that zero.
"""
import numpy as np
import pandas as pd
import pytest

from verifier import dk
from verifier.ladder import _newton
from verifier.model import FLUX_NAMES, RESULTS, SUSY_CUT, load_dataset
from verifier.task3_two_objectives import FUNCTIONS, optimise, value_V

ROW = 934028


@pytest.fixture(scope="module")
def known():
    data = load_dataset()
    found = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    root = np.array([float(v) for v in found.point_50_digits[ROW].split(";")])
    return root, [int(data[c][ROW]) for c in FLUX_NAMES]


@pytest.mark.parametrize("which", ["A", "B"])
def test_objective_vanishes_at_the_root(known, which):
    root, fluxes = known
    value, gradient = FUNCTIONS[which]
    assert value(root, fluxes) < 1e-20
    assert np.abs(gradient(root, fluxes)).max() < 1e-8


@pytest.mark.parametrize("which", ["A", "B"])
def test_objective_reaches_the_known_root(known, which):
    root, fluxes = known
    start = root * (1 + 1e-2 * np.array([1, -1, 1, 1, -1, 1]))
    assert dk.distance(root, start) > 1e-2
    run = optimise(which, start, fluxes)
    assert run["accepted"]
    assert dk.distance(root, run["x"]) < 1e-3
    assert value_V(run["x"], fluxes) < SUSY_CUT
    polished = _newton(list(run["x"]), fluxes)
    assert polished.status == "converged"
    assert max(abs(float(a) - b) for a, b in zip(polished.x, root)) < 1e-12


def test_a_strided_gradient_is_handled(monkeypatch):
    """SciPy 1.17 misreads a gradient that is a view with gaps."""
    target = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    monkeypatch.setitem(FUNCTIONS, "A", (
        lambda x, fluxes: float(((x - target) ** 2).sum()),
        lambda x, fluxes: (2 * (x - target) + 0j).real,
    ))
    run = optimise("A", np.ones(6), None)
    assert np.abs(run["x"] - target).max() < 1e-3
