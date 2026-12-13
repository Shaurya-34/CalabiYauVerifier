import numpy as np
import pytest

from experiments.a4v2 import dedup_gap
from verifier import dedup
from verifier.model import FLUX_NAMES, SUSY_CUT, X_NAMES, load_dataset

FLUX = np.array([1, 4, -2, 2, 8, -12])


@pytest.fixture(scope="module")
def data():
    return load_dataset()


def test_relation():
    m, n = FLUX[:3], FLUX[3:]
    assert dedup_gap.relation(FLUX, FLUX) == "same flux"
    assert dedup_gap.relation(FLUX, -FLUX) == "negated"
    assert dedup_gap.relation(FLUX, np.r_[-n, m]) == "rotated"
    assert dedup_gap.relation(FLUX, np.r_[n, -m]) == "rotated"
    with pytest.raises(ValueError):
        dedup_gap.relation(FLUX, FLUX + 1)


def test_a_row_and_its_rotated_image_are_one_root(data):
    susy = np.flatnonzero(data.FunctionValue.to_numpy() < SUSY_CUT)
    row, flux, x = None, None, None
    for row in susy[::5000]:
        first = dedup_gap.proof_input(data, row)
        verdict, _, apart = dedup_gap.examine((first, first))
        if verdict == "same":
            break
    assert verdict == "same" and apart == 0
    flux = data[FLUX_NAMES].to_numpy()[row]
    x = data[X_NAMES].to_numpy()[row]
    turned_flux = np.r_[-flux[3:], flux[:3]]
    turned_x = dedup.to_frame(x[None], np.array([True]))[0]
    representative, rotated = dedup.canonical_frame(turned_flux[None])
    image = (int(row), turned_x.tolist(), turned_flux.tolist(),
             representative[0].tolist(), bool(rotated[0]))
    assert dedup_gap.examine((first, image))[0] == "same"


def test_two_rows_of_different_roots(data):
    """Two SUSY rows of one flux that are far apart have different roots."""
    susy = data[data.FunctionValue < SUSY_CUT]
    sizes = susy.groupby(FLUX_NAMES).size()
    for flux in sizes[sizes > 1].index[:40]:
        rows = susy[(susy[FLUX_NAMES] == list(flux)).all(axis=1)].index[:2]
        verdict, _, apart = dedup_gap.examine(
            tuple(dedup_gap.proof_input(data, r) for r in rows))
        if verdict == "different":
            assert apart > 1e-3
            return
    pytest.fail("no pair of different roots found")


def test_gap_pairs(data):
    pairs = dedup_gap.gap_pairs(data)
    assert len(pairs) == dedup_gap.GAP == 16_982
    assert (pairs.D_K_stored <= dedup.LIMIT).all()
    assert pairs.row_a.is_unique and not pairs.row_a.isin(pairs.row_b).any()


def test_overcount():
    corrected = dedup_gap.CORRECTED[0]
    assert dedup_gap.overcount(1.0, corrected) == pytest.approx(1 - corrected / 127_241)
    assert dedup_gap.overcount(0.0, corrected) == pytest.approx(
        1 - (corrected + 16_982) / 127_241)
    value, low, high = dedup_gap.overcount_interval(0.9, 0.8, 0.95)
    assert low < value < high
