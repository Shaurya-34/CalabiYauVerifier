import numpy as np

from verifier.analysis.failure import auc, best_rules, fit_logistic


def test_auc_by_hand():
    assert auc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert auc([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert auc([1, 1, 1, 1], [False, True, False, True]) == 0.5  # ties count half


def test_auc_of_a_shuffled_outcome_is_one_half():
    """Same sizes as the real problem: 41 positives in 1,000 rows."""
    rng = np.random.default_rng(0)
    score = rng.normal(size=1000)
    outcome = np.arange(1000) < 41
    draws = [auc(score, rng.permutation(outcome)) for _ in range(500)]
    assert abs(np.mean(draws) - 0.5) < 0.01
    assert 0.03 < np.std(draws) < 0.06  # theory: about 0.046


def test_best_rules_on_a_separable_feature():
    values = np.arange(10.0)
    best, wide = best_rules(values, values >= 7, "high")
    assert best["flagged"] == best["caught"] == 3 and wide["precision"] == 1.0


def test_logistic_finds_the_informative_feature():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(2000, 2))
    y = (rng.random(2000) < 1 / (1 + np.exp(-2 * Z[:, 0]))).astype(float)
    w = fit_logistic(Z, y)
    assert 1.6 < w[1] < 2.4 and abs(w[2]) < 0.2
