import numpy as np

from verifier.task2_screen import stratified_total


def test_a_full_census_is_exact():
    estimate, low, high = stratified_total([50, 950], [40, 19], [50, 950])
    assert estimate == 59
    assert low < 59 < high


def test_recovers_the_known_answer_on_synthetic_data():
    rng = np.random.default_rng(11)
    sizes = [5_000, 120_000]
    strata = [rng.random(sizes[0]) < 0.7, rng.random(sizes[1]) < 0.03]
    truth = sum(s.sum() for s in strata)
    estimates, covered = [], 0
    for _ in range(500):
        hits = [int(rng.choice(s, 200, replace=False).sum()) for s in strata]
        estimate, low, high = stratified_total(sizes, hits, [200, 200])
        estimates.append(estimate)
        covered += low <= truth <= high
    assert abs(np.mean(estimates) / truth - 1) < 0.02
    assert covered / 500 > 0.9


def test_a_stratum_without_hits_still_has_uncertainty():
    estimate, low, high = stratified_total([100, 10_000], [10, 0], [200, 200])
    assert estimate == 5
    assert high > 100
