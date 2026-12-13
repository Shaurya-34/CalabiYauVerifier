"""A4 version 2: the flux sampler, orbit weights and the scaled estimate."""
import numpy as np
import pandas as pd
import pytest

from experiments.a4v2 import run
from verifier.model import FLUX_NAMES, load_dataset


def enumeration_counts():
    """Number of tuples of the scan's enumeration for each (m1, n1)."""
    one = np.bincount(np.arange(-16, 17) ** 2)
    four = one
    for _ in range(3):
        four = np.convolve(four, one)
    up_to = np.cumsum(four)
    return {(a, b): int(up_to[run.MAX_SUMSQ - a * a - b * b])
            for a in range(17) for b in range(17) if a * a + b * b <= run.MAX_SUMSQ}


def test_enumeration_size_and_orbit_weights():
    counts = enumeration_counts()
    assert sum(counts.values()) == run.TUPLES
    orbits = sum(n * run.orbit_weight([[a, 1, 0, b, 0, 0]])[0] for (a, b), n in counts.items())
    orbits += 1 - 0.25  # the all-zero tuple is an orbit by itself
    assert orbits == 27_330_992  # the paper's number of Z4 orbits


def test_sampler_follows_the_rule_and_covers_tuples_absent_from_the_dataset():
    sample = run.sample_fluxes(3000)
    assert len(np.unique(sample, axis=0)) == 3000
    assert (sample[:, [0, 3]] >= 0).all() and (np.abs(sample) <= 16).all()
    assert ((sample ** 2).sum(axis=1) <= run.MAX_SUMSQ).all()
    np.testing.assert_array_equal(sample, run.sample_fluxes(3000))
    in_dataset = {tuple(f) for f in load_dataset()[FLUX_NAMES].to_numpy().tolist()}
    absent = sum(tuple(f) not in in_dataset for f in sample.tolist())
    assert absent > 0.9 * len(sample)  # about 96% of all tuples have no published row
    assert absent < len(sample)
    # uniform: the share with m1 = 0 is the enumeration's, within 5 standard errors
    share = sum(n for (a, _), n in enumeration_counts().items() if a == 0) / run.TUPLES
    error = (share * (1 - share) / len(sample)) ** 0.5
    assert abs((sample[:, 0] == 0).mean() - share) < 5 * error


def test_scaled_estimate():
    vac = pd.DataFrame({"flux_index": [0, 0, 3], "status": ["missed", "missed", "listed"]})
    weight = np.array([0.5, 1, 1, 1])
    value, low, high = run.estimate(vac, ["missed"], weight, 4)
    assert value == pytest.approx(run.TUPLES / 4)  # two misses of weight 1/2
    assert 0 < low < value < high
    nothing = run.estimate(vac, ["ambiguous"], weight, 50_000)
    assert nothing[0] == 0 and nothing[2] == pytest.approx(2364, abs=1)
