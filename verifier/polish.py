"""float64 Newton on F_susy = 0 from many stored points at once."""
import numpy as np

from . import equations as eq

MAX_STEPS = 20
TOLERANCE = 1e-12
DIVERGED_FACTOR = 1e3  # as in verifier/newton.py
POSITIVE = [1, 3, 5]  # taui, Z1i, Z2i


def _solve(J, F):
    try:
        return np.linalg.solve(J, F[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:  # some matrix is exactly singular
        step = np.full_like(F, np.nan)
        for k in range(len(F)):
            try:
                step[k] = np.linalg.solve(J[k], F[k])
            except np.linalg.LinAlgError:
                pass
        return step


def polish(x0, fluxes):
    """x0, fluxes: arrays (n, 6).

    Returns a dict of arrays: x (the last accepted point), status ("converged",
    "max steps", "diverged", "left region", "singular"), steps, F (final |F|)
    and last_step (relative size of the last step computed).
    """
    x = np.array(x0, dtype=float)
    f = np.asarray(fluxes, dtype=float)
    n = len(x)
    scale = np.maximum(1, np.abs(x))
    status = np.full(n, "max steps", dtype=object)
    steps = np.zeros(n, dtype=int)
    norm = np.full(n, np.nan)
    last = np.full(n, np.nan)
    active = np.arange(n)
    with np.errstate(all="ignore"):
        for iteration in range(MAX_STEPS + 1):
            F = eq.F_susy(x[active].T, f[active].T).T
            norm[active] = np.linalg.norm(F, axis=1)
            done = norm[active] < TOLERANCE
            status[active[done]] = "converged"
            active, F = active[~done], F[~done]
            if not len(active) or iteration == MAX_STEPS:
                break
            J = np.moveaxis(eq.J_susy(x[active].T, f[active].T), 2, 0)
            step = _solve(J, F)
            new = x[active] - step
            last[active] = (np.abs(step) / np.maximum(1, np.abs(x[active]))).max(axis=1)
            singular = ~np.isfinite(step).all(axis=1)
            diverged = ~singular & (np.abs(step) > DIVERGED_FACTOR * scale[active]).any(axis=1)
            left = ~singular & ~diverged & (new[:, POSITIVE] <= 0).any(axis=1)
            for mask, name in ((singular, "singular"), (diverged, "diverged"), (left, "left region")):
                status[active[mask]] = name
            go = ~(singular | diverged | left)
            x[active[go]] = new[go]
            steps[active[go]] += 1
            active = active[go]
    return {"x": x, "status": status.astype(str), "steps": steps, "F": norm, "last_step": last}
