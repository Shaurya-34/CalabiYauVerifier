"""A4: multistart root finding, Z4 reduction, matching and rule-outs.
The rules are those of PREREG.md."""
import mpmath as mp
import numpy as np

from verifier import dedup, dk
from verifier import equations as eq
from verifier.newton import newton

STARTS = 2000
SAME_ROOT = "1e-20"  # relative coordinate agreement of two Newton results
LISTED, NEAR, UNPOLISHED_NEAR = 1e-3, 1e-2, 0.1  # D_K limits


def flux_sample(all_fluxes, n=100, seed=30):
    """n of the distinct flux tuples (lexicographic order), without replacement."""
    distinct = np.unique(all_fluxes, axis=0)
    return distinct[np.random.default_rng(seed).choice(len(distinct), n, replace=False)]


def start_points(index, n=STARTS):
    """Uniform in the scan's start region."""
    u = np.random.default_rng([31, index]).random((n, 6))
    low = np.array([-2, 0.1, -2, 0.1, -2, 0.1])
    return low + u * (2 - low)


def multistart(F, J, starts, positive=()):
    """Newton from every start: [(position of the start, root)] for those that
    converge, and a count of how the runs ended."""
    found, ends = [], {}
    for k, x0 in enumerate(starts):
        run = newton(F, J, [float(v) for v in x0], positive=positive)
        ends[run.status] = ends.get(run.status, 0) + 1
        if run.status == "converged":
            found.append((k, run.x))
    return found, ends


def distinct_roots(found):
    """Merge [(start, root)] into [{"x", "first", "hits"}], in order of first start."""
    roots = []
    with mp.workdps(eq.MP_DPS):
        limit = mp.mpf(SAME_ROOT)
        for k, x in sorted(found, key=lambda item: item[0]):
            for root in roots:
                if all(abs(a - b) <= limit * max(1, abs(b)) for a, b in zip(x, root["x"])):
                    root["hits"] += 1
                    break
            else:
                roots.append({"x": x, "first": k, "hits": 1})
    return roots


def z4_frame(fluxes, x):
    """The vacuum in its Z4 orbit's representative frame: (flux, point)."""
    flux, rotated = dedup.canonical_frame(np.array([fluxes]))
    point = dedup.to_frame(np.array([x], dtype=float), rotated)[0]
    return tuple(int(v) for v in flux[0]), point


def distance(a, b):
    """D_K from point a to each row of b; inf outside the metric's domain."""
    b = np.atleast_2d(b)
    d = dk.distance_from_step(np.broadcast_to(a, b.shape), b - a, nodes=dedup.NODES)
    return np.where(np.isfinite(d), d, np.inf)


def match(fluxes, x, rows):
    """How close the published rows of this vacuum's Z4 orbit come to it.

    rows: dict of arrays over published rows: row, flux (n, 6), frame_flux
    (n, 6), frame_point (n, 6), susy, unpolished. Returns the nearest SUSY row
    with the same flux, and the nearest SUSY, non-SUSY and unpolished rows of the
    whole orbit (row number -1 if there is none).
    """
    frame_flux, frame_point = z4_frame(fluxes, x)
    d = np.full(len(rows["row"]), np.inf)
    orbit = (rows["frame_flux"] == np.array(frame_flux)).all(axis=1)
    if orbit.any():
        d[orbit] = distance(frame_point, rows["frame_point"][orbit])
    same = (rows["flux"] == np.array(fluxes)).all(axis=1)

    def nearest(mask):
        if not np.isfinite(d[mask]).any():
            return np.inf, -1
        i = np.flatnonzero(mask)[np.argmin(d[mask])]
        return float(d[i]), int(rows["row"][i])

    out = {}
    out["D_K_same"], out["row_same"] = nearest(orbit & same & rows["susy"])
    out["D_K_symmetry"], out["row_symmetry"] = nearest(orbit & rows["susy"])
    out["D_K_nonsusy"], out["row_nonsusy"] = nearest(orbit & ~rows["susy"])
    out["D_K_unpolished"], _ = nearest(orbit & rows["susy"] & rows["unpolished"])
    return out


def classify(found, hessian_ok):
    """PREREG sections 5 and 6."""
    if found["D_K_same"] <= LISTED:
        return "listed"
    if found["D_K_symmetry"] <= LISTED:
        return "symmetry image"
    if not hessian_ok:
        return "fails Hessian cut"
    if (found["D_K_symmetry"] <= NEAR or found["D_K_nonsusy"] <= NEAR
            or found["D_K_unpolished"] <= UNPOLISHED_NEAR):
        return "ambiguous"
    return "missed"


def hessian_cut(x, fluxes):
    """The paper's Hessian cut at x, with a central-difference Hessian of V:
    (passes, smallest eigenvalue, allowance)."""
    x = np.asarray(x, dtype=float)
    imaginary = np.arange(6) % 2 == 1
    h = 1e-6 * np.where(imaginary, np.minimum(np.abs(x), 1), np.maximum(np.abs(x), 1))
    H = np.empty((6, 6))
    for j in range(6):
        step = np.zeros(6)
        step[j] = h[j]
        H[:, j] = (eq.grad_V(x + step, fluxes) - eq.grad_V(x - step, fluxes)) / (2 * h[j])
    eigenvalues = np.linalg.eigvalsh((H + H.T) / 2)
    allowance = 1e-10 + 1e-5 * np.abs(eigenvalues).max()
    return bool(eigenvalues[0] >= -allowance), float(eigenvalues[0]), float(allowance)
