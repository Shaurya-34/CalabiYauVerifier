import mpmath as mp
import pytest

from verifier import equations as eq
from verifier.model import FLUX_NAMES, X_NAMES, load_dataset
from verifier.newton import newton

# First SUSY row of results/m1_test_rows.csv, where milestone 1 found a small F.
SUSY_ROW = 106798


def test_toy_system():
    """x^2 + y^2 = 1, x = y."""
    result = newton(
        lambda p: [p[0] ** 2 + p[1] ** 2 - 1, p[0] - p[1]],
        lambda p: [[2 * p[0], 2 * p[1]], [1, -1]],
        [1.0, 0.5],
    )
    assert result.status == "converged"
    with mp.workdps(eq.MP_DPS):
        for value in result.x:
            assert abs(value - mp.sqrt(2) / 2) < mp.mpf("1e-40")


@pytest.mark.parametrize(
    "F, J, x0, positive, status",
    [
        # no real root: the first step from near the minimum is enormous
        (lambda p: [p[0] ** 2 + 1], lambda p: [[2 * p[0]]], [1e-6], (), "diverged"),
        (lambda p: [p[0] ** 2 + 1], lambda p: [[2 * p[0]]], [0.0], (), "singular"),
        (lambda p: [p[0] + 1], lambda p: [[1]], [1.0], (0,), "left region"),
        (lambda p: [mp.exp(p[0])], lambda p: [[mp.exp(p[0])]], [0.0], (), "max steps"),
    ],
)
def test_failure_statuses(F, J, x0, positive, status):
    assert newton(F, J, x0, positive).status == status


def test_susy_row_converges_quadratically():
    data = load_dataset()
    x0 = [float(data[c][SUSY_ROW]) for c in X_NAMES]
    fluxes = [int(data[c][SUSY_ROW]) for c in FLUX_NAMES]
    result = newton(
        lambda x: eq.F_susy(x, fluxes, "mpmath"),
        lambda x: eq.J_susy(x, fluxes, "mpmath"),
        x0,
        positive=(1, 3, 5),
    )
    assert result.status == "converged"
    assert result.steps <= 8

    # Order of convergence from three consecutive residuals above the rounding
    # floor: log(e2/e1) / log(e1/e0) tends to 2 and does not depend on C.
    errors = [e for e in result.history if e > mp.mpf("1e-40")]
    assert len(errors) >= 3
    e0, e1, e2 = errors[-3:]
    assert mp.log(e2 / e1) / mp.log(e1 / e0) > 1.8, result.history
