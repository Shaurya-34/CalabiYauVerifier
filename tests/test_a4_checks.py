"""A4, Stage 2: exclusion with a flux given as an interval."""
from experiments.a4.check_b import exclude_flux_block
from verifier import equations as eq
from verifier.krawczyk import exclude
from verifier.m3_exclusion import VERDICT_DEPTH, box
from verifier.model import FLUX_NAMES, X_NAMES, load_dataset


def test_interval_flux_of_width_zero_matches_the_point_flux():
    data = load_dataset()
    row = 997229  # ruled out in milestone 3
    stored = [float(data[c][row]) for c in X_NAMES]
    fluxes = [int(data[c][row]) for c in FLUX_NAMES]
    lo, hi = box(stored, "1e-2")
    point = exclude(lambda v: eq.F_susy(v, fluxes, "arb"), lambda v: eq.J_susy(v, fluxes, "arb"),
                    lambda v: eq.J_susy(v, fluxes, "float"), lo, hi,
                    depth_limit=VERDICT_DEPTH, max_boxes=None)
    block = exclude_flux_block(stored, fluxes, 2, 0, max_boxes=None)
    assert block["proved_empty"] and point["excluded"] == 1
    assert block["boxes"] == point["boxes"]
    # the same budget excludes less once the flux is a wide interval
    assert exclude_flux_block(stored, fluxes, 2, 4, max_boxes=300)["excluded_fraction"] < 1
