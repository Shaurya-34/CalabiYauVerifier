"""Newton's method in mpmath for a square system F(x) = 0."""
from dataclasses import dataclass

import mpmath as mp

from .equations import MP_DPS

MAX_STEPS = 50
TOLERANCE = "1e-40"
DIVERGED_FACTOR = 1e3


@dataclass
class Result:
    status: str  # converged / diverged / singular / left region / max steps
    x: list  # last accepted point
    history: list  # |F| at the start point and after every accepted step

    @property
    def steps(self):
        return len(self.history) - 1

    @property
    def residual(self):
        return self.history[-1]


def newton(F, J, x0, positive=()):
    """Undamped Newton from x0.

    F(x) returns n numbers, J(x) an n x n list of lists. A step that is longer
    than DIVERGED_FACTOR * max(1, |x0_i|) in any coordinate ends the run as
    "diverged"; one that makes a coordinate listed in `positive` non-positive is
    not taken and ends it as "left region".
    """
    with mp.workdps(MP_DPS):
        tolerance = mp.mpf(TOLERANCE)
        x = [mp.mpf(v) for v in x0]
        scale = [max(1, abs(v)) for v in x]
        f = F(x)
        history = [mp.norm(f)]
        while True:
            if history[-1] < tolerance:
                return Result("converged", x, history)
            if len(history) > MAX_STEPS:
                return Result("max steps", x, history)
            try:
                step = mp.lu_solve(mp.matrix(J(x)), -mp.matrix(f))
            except ZeroDivisionError:  # mpmath: "matrix is numerically singular"
                return Result("singular", x, history)
            new = [xi + step[i] for i, xi in enumerate(x)]
            if any(abs(step[i]) > DIVERGED_FACTOR * s for i, s in enumerate(scale)):
                return Result("diverged", x, history)
            if any(new[i] <= 0 for i in positive):
                return Result("left region", x, history)
            x = new
            f = F(x)
            history.append(mp.norm(f))


def condition_number(matrix):
    """2-norm condition number, from the singular values."""
    with mp.workdps(MP_DPS):
        sigma = mp.svd_r(mp.matrix(matrix), compute_uv=False)
        values = [sigma[i] for i in range(len(sigma))]
        return max(values) / min(values) if min(values) > 0 else mp.inf
