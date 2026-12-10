"""The Z4 duplicate removal on toy sets with known answers, and the polisher."""
import numpy as np
import pandas as pd
import pytest

from verifier import dedup
from verifier.model import FLUX_NAMES, RESULTS, load_dataset
from verifier.polish import polish

FLUX = [3, 1, -2, 1, 4, 2]  # (m, n)
POINT = np.array([0.3, 1.5, 0.2, 1.4, -0.1, 1.7])


def grouped(points, fluxes):
    representative, rotated = dedup.canonical_frame(fluxes)
    return dedup.group(dedup.to_frame(points, rotated), dedup.orbit_ids(representative),
                       V=np.arange(len(points), dtype=float))


def shifted(delta):
    """POINT with Re tau moved by delta (D_K = about 0.47 delta)."""
    return POINT + [delta, 0, 0, 0, 0, 0]


def test_toy_grouping():
    image = POINT.copy()
    tau = -1 / complex(POINT[0], POINT[1])
    image[:2] = tau.real, tau.imag
    points = [POINT, shifted(1e-4), shifted(0.1), image, POINT, POINT]
    fluxes = [FLUX, FLUX, FLUX,
              [-1, -4, -2, 3, 1, -2],  # (-n, m), with tau -> -1/tau
              [-v for v in FLUX],  # (-m, -n), tau unchanged
              [3, 1, -2, 1, 4, 3]]  # another orbit
    label, _ = grouped(points, fluxes)
    assert label.tolist() == [0, 0, 2, 0, 0, 5]


def test_a_group_needs_every_pair_within_the_limit():
    # neighbours are 0.8e-3 apart, the two ends 1.6e-3
    label, (i, j, _) = grouped([shifted(0), shifted(1.7e-3), shifted(3.4e-3)], [FLUX] * 3)
    assert label.tolist() == [0, 0, 2]
    assert dedup.linked_count(3, i, j) == 1


@pytest.mark.parametrize("row", [934028, 757603, 10201])
def test_polishing_a_proved_root_leaves_it_there(row):
    data = load_dataset()
    found = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    root = np.array([[float(v) for v in found.point_50_digits[row].split(";")]])
    fluxes = np.array([[data[c][row] for c in FLUX_NAMES]])
    out = polish(root, fluxes)
    assert out["status"][0] == "converged"
    assert np.abs(out["x"] - root).max() < 1e-12
    # and from a point 1e-4 away it comes back
    back = polish(root * (1 + 1e-4), fluxes)
    assert back["status"][0] == "converged"
    assert np.abs(back["x"] - root).max() < 1e-10
