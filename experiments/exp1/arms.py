"""The pieces of Experiment 1, as fixed in PREREG.md: flux sampling, the two
objectives with exact evaluation counts, SLSQP, CMA-ES, the baseline sampler,
the acceptance tests and the loophole label.
"""
import math
import time
import warnings

import cma
import numpy as np
from scipy.optimize import minimize

from verifier import equations as eq

SEEDS = {"flux": 10, "proof": 11, "bootstrap": 12, "start": 13, "cma": 14, "baseline": 15}
LEVELS = (100, 1_000, 10_000, 100_000)
THRESHOLDS = (1e-3, 1e-4, 10**-4.5, 1e-5, 1e-6)
HUGE = 1e200
LOWER = 1e-5  # bound on the imaginary parts
IMAGINARY = (1, 3, 5)
RESTART_CAP = 100
CMA_STDS = (1.0, 0.5, 1.0, 0.5, 1.0, 0.5)
GRAD_LIMIT = 0.1  # the scan's acceptance (Stage 2 only)
LOOPHOLE_EXPK = 7.312835751982189e-4
ZETA3 = 1.2020569031595942853997381615


def sample_fluxes(n, seed=SEEDS["flux"]):
    """The first n tuples (m1, m2, m3, n1, n2, n3) of the stream: uniform over
    the scan's enumerated set, by rejection from its box."""
    rng = np.random.default_rng(seed)
    out = np.empty((0, 6), dtype=np.int64)
    while len(out) < n:
        draw = rng.integers([0, -16, -16, 0, -16, -16], 17, size=(10_000, 6))
        out = np.concatenate([out, draw[(draw * draw).sum(axis=1) <= 276]])
    return out[:n]


def start_points(index, n):
    """The first n SLSQP start points of flux choice `index`."""
    u = np.random.default_rng([SEEDS["start"], index]).random((n, 6))
    low = np.array([-2, 0.1, -2, 0.1, -2, 0.1])
    return low + u * (2 - low)


# --- the objectives, on plain Python floats (several times faster than the numpy
# wrapper in verifier/equations.py, same generated code) ---

def _call(name, x, fluxes):
    return eq._function(name)(*x, *fluxes, 1j, math.pi, ZETA3, 1.0)


def value_V(x, fluxes):
    try:
        a = abs(_call("V", x, fluxes)[0])
    except ArithmeticError:
        return HUGE
    return a if math.isfinite(a) else HUGE


def gradient_V(x, fluxes):
    try:
        g = np.array([v.real for v in _call("dV", x, fluxes)], dtype=float)
    except ArithmeticError:
        return np.zeros(6)
    return g if np.isfinite(g).all() else np.zeros(6)


def value_F2(x, fluxes):
    try:
        a = sum(z.real * z.real + z.imag * z.imag for z in _call("DW", x, fluxes))
    except ArithmeticError:
        return HUGE
    return a if math.isfinite(a) else HUGE


def gradient_F2(x, fluxes):
    try:
        F = np.array(_call("DW", x, fluxes))
        J = np.array(_call("dDW", x, fluxes)).reshape(3, 6)
    except ArithmeticError:
        return np.zeros(6)
    with np.errstate(all="ignore"):
        # a copy, not .real alone: SciPy 1.17's SLSQP ignores strides
        g = np.ascontiguousarray(2 * (F.conj() @ J).real)
    return g if np.isfinite(g).all() else np.zeros(6)


FUNCTIONS = {"V": (value_V, gradient_V), "F": (value_F2, gradient_F2)}


class OutOfBudget(Exception):
    pass


class Objective:
    """A value and gradient with exact counts of their calls. With `cap`, the
    call after the cap raises OutOfBudget. best_x is the lowest-valued point
    evaluated that satisfies the bounds."""

    def __init__(self, value, gradient=None, cap=None):
        self.value, self.gradient, self.cap = value, gradient, cap
        self.n_value = self.n_gradient = 0
        self.best, self.best_x = math.inf, None

    @classmethod
    def for_arm(cls, which, fluxes, cap=None):
        value, gradient = FUNCTIONS[which]
        fluxes = [int(v) for v in fluxes]
        return cls(lambda x: value(x, fluxes), lambda x: gradient(x, fluxes), cap)

    @property
    def count(self):
        return self.n_value + self.n_gradient

    def _spend(self):
        if self.cap is not None and self.count >= self.cap:
            raise OutOfBudget

    def f(self, x):
        self._spend()
        self.n_value += 1
        x = np.asarray(x, dtype=float).tolist()
        v = self.value(x)
        if v < self.best and all(x[k] >= LOWER for k in IMAGINARY):
            self.best, self.best_x = v, np.array(x)
        return v

    def g(self, x):
        self._spend()
        self.n_gradient += 1
        return self.gradient(np.asarray(x, dtype=float).tolist())


def slsqp(objective, x0):
    """One restart with the scan's settings. A capped run ends at the best point
    it evaluated."""
    constraints = [{"type": "ineq", "fun": lambda x, k=k: x[k] - LOWER} for k in IMAGINARY]
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            result = minimize(objective.f, x0, jac=objective.g, method="SLSQP",
                              constraints=constraints, tol=1e-5)
        x, success, capped = np.asarray(result.x, dtype=float), bool(result.success), False
    except OutOfBudget:
        x = objective.best_x if objective.best_x is not None else np.asarray(x0, dtype=float)
        success, capped = False, True
    return {"x": x, "success": success, "capped": capped,
            "n_value": objective.n_value, "n_gradient": objective.n_gradient}


def cma_es(objective, x0, seed, budgets, stds=CMA_STDS):
    """One CMA-ES run (default population and stopping rules, no box). For each
    budget in ascending `budgets`, the best point among the first `budget`
    evaluations."""
    lower = [None, LOWER, None, LOWER, None, LOWER]
    began = time.perf_counter()
    es = cma.CMAEvolutionStrategy(list(x0), 1.0, {
        "bounds": [lower, None], "CMA_stds": list(stds), "seed": int(seed),
        "verbose": -9, "verb_log": 0, "verb_disp": 0})
    pending, out = list(budgets), []
    last = pending[-1]

    def record(budget):
        x = objective.best_x if objective.best_x is not None else np.asarray(x0, dtype=float)
        out.append({"budget": budget, "x": x.copy(), "n_value": objective.n_value,
                    "seconds": time.perf_counter() - began})

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        while objective.n_value < last and not es.stop():
            candidates, values = es.ask(), []
            for c in candidates:
                if objective.n_value == last:
                    break
                values.append(objective.f(c))
                if pending and objective.n_value == pending[0]:
                    record(pending.pop(0))
            if len(values) == len(candidates):
                es.tell(candidates, values)
    for budget in pending:  # the run stopped by its own rules before the cap
        record(budget)
    return out


def baseline_points(index, n):
    """The first n baseline points of flux choice `index`."""
    u = np.random.default_rng([SEEDS["baseline"], index]).random((n, 6))
    x = 4 * u - 2
    x[:, 1] = 10 ** (7 * u[:, 1] - 3)  # Im tau in [1e-3, 1e4]
    x[:, 3] = 10 ** (6 * u[:, 3])  # Im Z in [1, 1e6]
    x[:, 5] = 10 ** (6 * u[:, 5])
    return x


def in_region(x):
    """Im tau > 0 and Im Z >= 1, for points (..., 6)."""
    x = np.asarray(x)
    return (x[..., 1] > 0) & (x[..., 3] >= 1) & (x[..., 5] >= 1)


def matched_threshold(V, F2, inside, t):
    """The |F|^2 threshold that accepts as many of the pooled endpoints as
    V < t does (midway between the k-th and the next smallest |F|^2)."""
    k = int((inside & (V < t)).sum())
    values = np.sort(F2[inside])
    if k == 0:
        return 0.0
    if k == len(values):
        return math.inf
    return float((values[k - 1] + values[k]) / 2)


def is_loophole(expK, F2):
    """V small only because e^K is tiny, while D_iW is not zero."""
    return (np.asarray(expK) < LOOPHOLE_EXPK) & (np.asarray(F2) > 1)
