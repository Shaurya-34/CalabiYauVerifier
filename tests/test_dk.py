import numpy as np

from verifier import dk
from verifier.model import X_NAMES, load_dataset

ROWS = (16024, 35026, 997229)


def points():
    data = load_dataset()
    return [[float(data[c][r]) for c in X_NAMES] for r in ROWS]


def test_zero_at_identical_points():
    for x in points():
        assert dk.distance(x, x) == 0.0


def test_symmetric():
    rng = np.random.default_rng(9)
    for x in points():
        other = [v * (1 + 0.05 * rng.uniform(-1, 1)) for v in x]
        d = dk.distance(x, other)
        assert d > 0
        assert abs(dk.distance(other, x) - d) < 1e-10 * d


def test_small_steps_agree_with_the_metric_at_the_point():
    for x in points():
        step = 1e-7 * np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
        g = dk._inverse_metric(np.array(x)[:, None])[:, 0]
        K = np.linalg.inv(g.reshape(2, 2))
        re, im = step[[2, 4]], step[[3, 5]]
        local = np.sqrt((step[0] ** 2 + step[1] ** 2) / (2 * x[1] ** 2)
                        + 2 * (re @ K @ re + im @ K @ im))
        assert abs(dk.distance_from_step(x, step)[0] / local - 1) < 1e-4


def test_quadrature_has_converged():
    for x in points():
        other = [v * 1.03 for v in x]
        assert abs(dk.distance(x, other, 64) / dk.distance(x, other, 256) - 1) < 1e-10


def test_ball_contains_every_point_within_delta():
    rng = np.random.default_rng(10)
    delta = 1e-2
    for x in points():
        lo, hi, outside = dk.ball(x, delta)
        low_end, high_end = (np.array([int(v.p) / int(v.q) for v in ends]) for ends in (lo, hi))
        for _ in range(100):
            # a random direction, followed out to D_K = delta
            step = rng.uniform(-1, 1, 6) * (high_end - low_end)
            low, high = 0.0, 1.0
            for _ in range(40):
                mid = (low + high) / 2
                d = dk.distance_from_step(x, mid * step, 16)[0]
                low, high = (mid, high) if d <= delta else (low, mid)
            edge = np.array(x) + low * step
            assert np.all(edge >= low_end) and np.all(edge <= high_end)
            point = [dk._fmpq(v) for v in edge]
            assert not outside(point, point)
        assert outside(hi, hi)  # the corner of the box is not in the ball
