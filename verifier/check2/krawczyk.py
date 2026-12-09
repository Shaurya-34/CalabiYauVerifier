"""Krawczyk existence test and bisection exclusion on mpmath intervals.

    K(X) = c - Y F(c) + (I - Y J(X)) (X - c),   c in X, Y any real matrix.

Every zero of F in X lies in K(X); K(X) strictly inside X proves one zero.
F and J are functions of lists of intervals. An unbounded interval (division by
an interval containing 0 gives [-inf, inf]) never proves anything.
"""
import time
from fractions import Fraction

import mpmath as mp
import numpy as np
from mpmath import iv

EXISTENCE_BITS = 256
EXCLUSION_BITS = 100


def lower(v):
    return mp.make_mpf(v._mpi_[0])


def upper(v):
    return mp.make_mpf(v._mpi_[1])


def finite(v):
    return mp.isfinite(lower(v)) and mp.isfinite(upper(v))


def middle(v):
    with mp.workprec(2 * EXISTENCE_BITS):
        return (lower(v) + upper(v)) / 2


def excludes_zero(values):
    return any(finite(v) and (lower(v) > 0 or upper(v) < 0) for v in values)


def strictly_inside(K, X):
    return all(finite(k) and lower(k) > lower(x) and upper(k) < upper(x) for k, x in zip(K, X))


def disjoint(K, X):
    return any(finite(k) and (upper(k) < lower(x) or lower(k) > upper(x)) for k, x in zip(K, X))


def dot(row, column):
    total = iv.mpf(0)
    for a, b in zip(row, column):
        total += a * b
    return total


def operator(c, Fc, JX, X, Y):
    """K(X) and the matrix I - Y J(X). c: point intervals; Y: point intervals."""
    n = len(c)
    offset = [x - m for x, m in zip(X, c)]
    columns = [[JX[i][j] for i in range(n)] for j in range(n)]
    defect = [[(1 if k == j else 0) - dot(Y[k], columns[j]) for j in range(n)] for k in range(n)]
    K = [c[k] - dot(Y[k], Fc) + dot(defect[k], offset) for k in range(n)]
    return K, defect


def prove(F, J, centre, radius="1e-30"):
    """Existence at relative radius `radius` around `centre` (mpf list).

    Returns (proved, X)."""
    iv.prec = EXISTENCE_BITS
    n = len(centre)
    with mp.workprec(EXISTENCE_BITS):
        c = [iv.mpf(v) for v in centre]
        at_centre = J(c)
        inverse = mp.inverse(mp.matrix([[middle(v) for v in row] for row in at_centre]))
        Y = [[iv.mpf(inverse[i, j]) for j in range(n)] for i in range(n)]
        X = [m + iv.mpf([-1, 1]) * (iv.mpf(radius) * iv.mpf(max(1, abs(v))))
             for m, v in zip(c, centre)]
    K, _ = operator(c, F(c), J(X), X, Y)
    return strictly_inside(K, X), X


def start_box(stored, delta):
    """Ends (mpf pairs) of a box containing stored_k +- delta * max(1, |stored_k|)."""
    iv.prec = EXCLUSION_BITS
    ends = []
    for s in stored:
        radius = iv.mpf(delta) * iv.mpf(max(1.0, abs(s)))
        ends.append((lower(iv.mpf(s) - radius), upper(iv.mpf(s) + radius)))
    return ends


def _examine(F, J, ends, initial_widths):
    """("out", None), ("root", None) or ("split", coordinate)."""
    X = [iv.mpf([a, b]) for a, b in ends]
    if excludes_zero(F(X)):
        return "out", None
    widths = np.array([float(upper(x) - lower(x)) for x in X])
    widest = int(np.argmax(widths / initial_widths))
    JX = J(X)
    if not all(finite(v) for row in JX for v in row):
        return "split", widest
    c = [iv.mpf(middle(x)) for x in X]
    Fc = F(c)
    offset = [x - m for x, m in zip(X, c)]
    if excludes_zero([f + dot(row, offset) for f, row in zip(Fc, JX)]):  # mean value form
        return "out", None
    try:
        inverse = np.linalg.inv(np.array([[float(middle(v)) for v in row] for row in JX]))
    except np.linalg.LinAlgError:
        return "split", widest
    if not np.isfinite(inverse).all():
        return "split", widest
    Y = [[iv.mpf(float(v)) for v in row] for row in inverse]
    K, defect = operator(c, Fc, JX, X, Y)
    if disjoint(K, X):
        return "out", None
    if strictly_inside(K, X):
        return "root", None

    # Split for the component of K(X) that is closest to missing X: what keeps
    # it from missing is its own radius plus sum_j |defect_kj| radius_j.
    radii = widths / 2
    E = np.array([[float(max(abs(lower(v)), abs(upper(v)))) for v in row] for row in defect])
    shift = np.array([abs(float(middle(dot(Y[k], Fc)))) for k in range(len(X))])
    with np.errstate(all="ignore"):
        k = int(np.nanargmax(shift / (radii + E @ radii)))
        score = E[k] * radii
        score[k] += radii[k]
    if not np.isfinite(score).all():
        return "split", widest
    return "split", int(np.argmax(score))


def exclude(F, J, ends, depth_limit=28, seconds=7200):
    """Bisect the box, depth first, trying to show it holds no zero.

    Returns excluded (Fraction of the volume), boxes, root_found, timed_out.
    """
    iv.prec = EXCLUSION_BITS
    started = time.monotonic()
    initial = np.array([float(b - a) for a, b in ends])
    excluded, boxes, root_found, timed_out = Fraction(0), 0, False, False
    stack = [(list(ends), 0)]
    while stack:
        if time.monotonic() - started > seconds:
            timed_out = True
            break
        box, depth = stack.pop()
        boxes += 1
        outcome, j = _examine(F, J, box, initial)
        if outcome == "out":
            excluded += Fraction(1, 2**depth)
        elif outcome == "root":
            root_found = True
        elif depth < depth_limit:
            a, b = box[j]
            with mp.workprec(4 * EXCLUSION_BITS):  # the halves meet exactly
                m = (a + b) / 2
            for half in ((a, m), (m, b)):
                stack.append((box[:j] + [half] + box[j + 1 :], depth + 1))
    return {"excluded": excluded, "boxes": boxes, "root_found": root_found,
            "timed_out": timed_out}
