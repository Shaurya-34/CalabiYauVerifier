import numpy as np
import pytest

from experiments.a4v2 import posthoc
from verifier import dedup
from verifier import equations as eq
from verifier.model import RESULTS

FLUX = [1, 4, -2, 2, 8, -12]
POINT = np.array([-1.014, 0.424, 0.5, 1.5, -0.7, 1.8])


def test_z4_images_leave_v_unchanged():
    images = posthoc.z4_images(FLUX, POINT)
    values = [eq.V(point, flux) for _, flux, point in images]
    assert len({tuple(flux) for _, flux, _ in images}) == 4
    np.testing.assert_allclose(values, values[0], rtol=1e-8)


def test_nearest_published_sees_a_rotated_copy():
    _, flux, point = posthoc.z4_images(FLUX, POINT)[1]
    far = point + [0, 0, 0.3, 0, 0, 0]
    d, row, image = posthoc.nearest_published(
        FLUX, POINT, np.array([flux, flux]), np.array([far, point]), np.array([far, point]))
    assert (row, image) == (1, "(-n,m)") and d < 1e-12


def test_merges_only_within_the_limit():
    far = POINT + [0, 0, 0.3, 0, 0, 0]
    assert posthoc.merges(POINT, 0.0, np.array([far, POINT]), np.array([1e-5, 1e-5]))
    assert not posthoc.merges(POINT, 0.0, np.array([far]), np.array([1e-5]))
    assert not posthoc.merges(POINT, 0.0, np.empty((0, 6)), np.empty(0))


def test_side_conditions_reject_each_violation():
    point = ";".join(str(v) for v in POINT)
    assert not posthoc.side_conditions(FLUX, point)["passes_b"]  # V is large here
    assert posthoc.side_conditions([17, 0, 0, 0, 0, 0], point)["tadpole"] > 276


def test_chapman():
    assert posthoc.chapman(10, 10, 10) == (10.0, 10.0, 10.0)
    total, low, high = posthoc.chapman(158, 147, 140)
    assert total == pytest.approx(159 * 148 / 141 - 1)
    assert low == 165 and high == pytest.approx(167.9, abs=0.05)


def test_overcount_and_the_task5_baseline():
    value, low, high = posthoc.overcount([83_789, 81_727, 88_046])
    assert value == pytest.approx(0.2401, abs=5e-5)
    assert low == pytest.approx(1 - 88_046 / 110_259) and low < value < high
    summary = (RESULTS / "task5_summary.txt").read_text(encoding="utf-8")
    assert f"{posthoc.STORED_RULE:,}" in summary
    assert f"{posthoc.ROWS - posthoc.ROWS_KEPT:,} rows" in summary


def test_images_are_one_orbit_for_the_dedup_rule():
    fluxes = np.array([flux for _, flux, _ in posthoc.z4_images(FLUX, POINT)])
    representatives, _ = dedup.canonical_frame(fluxes)
    assert (representatives == representatives[0]).all()
