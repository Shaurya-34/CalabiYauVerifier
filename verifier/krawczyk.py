"""Krawczyk's operator in arb ball arithmetic: existence and exclusion proofs.

For a C^1 function F: R^n -> R^n, a box X, a point c of X and ANY matrix Y,

    K(X) = c - Y F(c) + (I - Y J(X)) (X - c)

contains every zero of F that lies in X. Hence
    K(X) disjoint from X        -> X holds no zero;
    K(X) inside the interior of X -> X holds exactly one zero.
A non-finite ball (for example a box that touches a pole) never proves anything.

Everything here takes F and J as functions of lists of balls, so the same code
runs on the toy systems of the tests and on the flux equations.
"""
import flint
import mpmath as mp
import numpy as np

from .equations import MP_DPS

RADII = ("1e-30", "1e-20", "1e-12", "1e-8")  # relative to max(1, |c_k|)
START_BITS = 200
MAX_BITS = 1600
DEPTH_LIMIT = 12


def exact(v):
    """An mpf as an arb of radius zero."""
    sign, man, exp, _ = v._mpf_
    return flint.arb((-int(man) if sign else int(man), int(exp)))


def _column(values):
    return flint.arb_mat([[v] for v in values])


def operator(F, J, c, X, Y):
    """K(X) as a list of balls. c: exact balls; X: balls; Y: arb_mat."""
    n = len(c)
    identity = flint.arb_mat(n, n)
    for k in range(n):
        identity[k, k] = 1
    offset = _column([x - m for x, m in zip(X, c)])
    K = _column(c) - Y * _column(F(c)) + (identity - Y * flint.arb_mat(J(X))) * offset
    return [K[k, 0] for k in range(n)]


def judge(K, X):
    """"proved" / "ruled out" / "undecided"."""
    if all(k.is_finite() and x.contains_interior(k) for k, x in zip(K, X)):
        return "proved"
    if any(k.is_finite() and not k.overlaps(x) for k, x in zip(K, X)):
        return "ruled out"
    return "undecided"


def excludes_zero(values):
    """True if some component of an enclosure of F cannot be zero."""
    return any(v.is_finite() and not v.contains(0) for v in values)


def prove(F, J, centre, jacobian, radii=RADII):
    """Look for an existence proof around `centre`, smallest box first.

    F(v, bits), J(v, bits): on balls. centre: mpf list. jacobian: J at the
    centre in mpmath; its inverse is the (exact, approximate) matrix Y.

    Returns a dict with verdict "proved"/"undecided", and for a proof the
    radius, the bits, and the box X. Bits start at START_BITS and double while
    the radius is undecided and some ball of K(X) is wider than r/10.
    """
    with mp.workdps(MP_DPS):
        try:
            inverse = mp.inverse(mp.matrix(jacobian))
        except ZeroDivisionError:  # mpmath: "matrix is numerically singular"
            return {"verdict": "undecided", "max_bits": 0}
        scale = [max(mp.mpf(1), abs(v)) for v in centre]
    n = len(centre)
    most = 0
    for radius in radii:
        bits = START_BITS
        while True:
            most = max(most, bits)
            with flint.ctx.workprec(bits):
                c = [exact(v) for v in centre]
                Y = flint.arb_mat([[exact(inverse[i, j]) for j in range(n)] for i in range(n)])
                rho = [flint.arb(radius) * exact(s) for s in scale]
                X = [m + flint.arb(0, 1) * r for m, r in zip(c, rho)]
                K = operator(lambda v: F(v, bits), lambda v: J(v, bits), c, X, Y)
                if judge(K, X) == "proved":
                    return {"verdict": "proved", "radius": radius, "bits": bits,
                            "max_bits": most, "X": X, "c": c}
                wide = any(not k.is_finite() or 2 * k.rad() > r / 10 for k, r in zip(K, rho))
            if not wide or bits >= MAX_BITS:
                break
            bits *= 2
    return {"verdict": "undecided", "max_bits": most}


def _box_verdict(F, J, J_float, X):
    if excludes_zero(F(X)):
        return "ruled out"
    JX = J(X)
    if not all(v.is_finite() for row in JX for v in row):
        return "undecided"
    c = [x.mid() for x in X]
    # mean value form F(c) + J(X)(X - c), a second enclosure of F on X
    spread = flint.arb_mat(JX) * _column([x - m for x, m in zip(X, c)])
    if excludes_zero([f + spread[i, 0] for i, f in enumerate(F(c))]):
        return "ruled out"
    try:
        inverse = np.linalg.inv(J_float([float(m) for m in c]))
    except np.linalg.LinAlgError:
        return "undecided"
    if not np.isfinite(inverse).all():
        return "undecided"
    Y = flint.arb_mat([[flint.arb(float(v)) for v in row] for row in inverse])
    return judge(operator(F, J, c, X, Y), X)


def _split_coordinate(jacobian, width, initial):
    """The coordinate contributing most to the width of F, each component of F
    weighted equally; the relatively widest one if that cannot be computed."""
    with np.errstate(all="ignore"):
        part = np.abs(jacobian) * width
        score = (part / part.sum(axis=1, keepdims=True)).sum(axis=0)
    if not np.isfinite(score).all():
        score = width / initial
    return int(np.argmax(score))


def exclude(F, J, J_float, lo, hi, depth_limit=DEPTH_LIMIT, max_boxes=None, bits=START_BITS,
            outside=None):
    """Bisect the box [lo, hi] (exact fmpq ends) trying to show it has no zero.

    F, J act on balls; J_float on floats (only steers Y and the bisection).
    If only part of the box matters, outside(low, high) says that a sub-box lies
    wholly outside that part; such a sub-box counts as excluded.
    Returns excluded (fraction of the volume), boxes (number examined) and
    root_found (some sub-box was PROVED to hold a zero). Stopping at max_boxes
    leaves the rest of the volume undecided.
    """
    initial = np.array([float(h) - float(l) for l, h in zip(lo, hi)])
    excluded, boxes, root_found = flint.fmpq(0), 0, False
    stack = [(list(lo), list(hi), 0)]
    with flint.ctx.workprec(bits):
        while stack and boxes != max_boxes:
            low, high, depth = stack.pop()
            boxes += 1
            if outside is not None and outside(low, high):
                excluded += flint.fmpq(1, 2**depth)
                continue
            X = [flint.arb(l).union(flint.arb(h)) for l, h in zip(low, high)]
            verdict = _box_verdict(F, J, J_float, X)
            if verdict == "ruled out":
                excluded += flint.fmpq(1, 2**depth)
            elif verdict == "proved":
                root_found = True
            elif depth < depth_limit:
                width = np.array([float(h) - float(l) for l, h in zip(low, high)])
                j = _split_coordinate(J_float([float(x.mid()) for x in X]), width, initial)
                middle = (low[j] + high[j]) / 2
                stack.append((low, high[:j] + [middle] + high[j + 1 :], depth + 1))
                stack.append((low[:j] + [middle] + low[j + 1 :], high, depth + 1))
    return {"excluded": excluded, "boxes": boxes, "root_found": root_found}
