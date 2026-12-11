"""A4: multistart, Z4 reduction and matching."""
import math

import mpmath as mp
import numpy as np
import pandas as pd
import pytest

from experiments.a4 import vacua
from verifier import equations as eq
from verifier.model import FLUX_NAMES, RESULTS, load_dataset

ROW = 934028  # a row with a proved zero


def known_root():
    data = load_dataset()
    found = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    root = np.array([float(v) for v in found.point_50_digits[ROW].split(";")])
    return root, [int(data[c][ROW]) for c in FLUX_NAMES]


def z4_image(fluxes, x):
    """(m, n) -> (-n, m) with tau -> -1/tau."""
    tau = -1 / complex(x[0], x[1])
    return ([-v for v in fluxes[3:]] + list(fluxes[:3]),
            np.array([tau.real, tau.imag, *x[2:]]))


def test_multistart_finds_both_roots_of_a_toy_system():
    # circle x^2 + y^2 = 4 and the line x = y
    starts = np.random.default_rng(0).uniform(-3, 3, (40, 2))
    with mp.workdps(eq.MP_DPS):
        found, ends = vacua.multistart(
            lambda v: [v[0] ** 2 + v[1] ** 2 - 4, v[0] - v[1]],
            lambda v: [[2 * v[0], 2 * v[1]], [mp.mpf(1), mp.mpf(-1)]],
            starts,
        )
    roots = vacua.distinct_roots(found)
    assert sorted(float(r["x"][0]) for r in roots) == pytest.approx(
        [-math.sqrt(2), math.sqrt(2)])
    assert sum(r["hits"] for r in roots) == len(found) <= sum(ends.values()) == 40


def test_symmetry_reduction_merges_a_root_and_its_z4_image():
    root, fluxes = known_root()
    image_flux, image = z4_image(fluxes, root)
    assert np.linalg.norm(eq.F_susy(image, image_flux)) < 1e-9
    a, b = vacua.z4_frame(fluxes, root), vacua.z4_frame(image_flux, image)
    assert a[0] == b[0]
    np.testing.assert_allclose(a[1], b[1], rtol=1e-12)


def published(entries):
    """[(row, flux, point)] as the table `match` reads; all SUSY and polished."""
    frames = [vacua.z4_frame(f, p) for _, f, p in entries]
    return {"row": np.array([r for r, _, _ in entries]),
            "flux": np.array([f for _, f, _ in entries]).reshape(-1, 6),
            "frame_flux": np.array([f for f, _ in frames]).reshape(-1, 6),
            "frame_point": np.array([p for _, p in frames]).reshape(-1, 6),
            "susy": np.ones(len(entries), bool), "unpolished": np.zeros(len(entries), bool)}


def test_matching_flags_a_removed_row_as_missed():
    root, fluxes = known_root()
    elsewhere = root + [0, 0, 0.7, 0.9, 0, 0]
    full = published([(1, fluxes, root), (2, fluxes, elsewhere)])
    listed = vacua.match(fluxes, root, full)
    assert vacua.classify(listed, True) == "listed" and listed["row_same"] == 1
    removed = vacua.match(fluxes, root, published([(2, fluxes, elsewhere)]))
    assert vacua.classify(removed, True) == "missed"
    # the same vacuum listed under its Z4 image is not a miss
    image_flux, image = z4_image(fluxes, root)
    only_image = vacua.match(fluxes, root, published([(3, image_flux, image)]))
    assert vacua.classify(only_image, True) == "symmetry image"
    # a row at D_K of a few 1e-3 does not list it, but keeps it from being "missed"
    shifted = root + [0.005 * root[1], 0, 0, 0, 0, 0]
    near = vacua.match(fluxes, root, published([(4, fluxes, shifted)]))
    assert 1e-3 < near["D_K_same"] <= 1e-2
    assert vacua.classify(near, True) == "ambiguous"


def test_proved_root_passes_the_hessian_cut():
    root, fluxes = known_root()
    assert vacua.hessian_cut(root, fluxes)[0]
