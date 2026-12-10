"""The source paper's Kahler distance D_K.

arXiv 2610.30273, Section 4.1, Eqs. (44) and (45), with M_Pl = 1:

    ds^2 = 2 K_{tau taubar} dtau dtaubar + 2 sum_ij K_{i jbar} dZ^i dZbar^j     (44)

    d_tau(a,b) = sqrt(2) arsinh( |tau_a - tau_b| / (2 sqrt(Im tau_a Im tau_b)) )
    L_CS(a,b)  = int_0^1 dt [ 2 sum_ij K_{i jbar}(Z(t)) DZ_i DZbar_j ]^{1/2},
                 Z(t) = Z_a + t DZ,  DZ = Z_b - Z_a
    D_K(a,b)   = sqrt( d_tau^2 + L_CS^2 )                                       (45)

So D_K is NOT a local approximation: the tau part is the exact geodesic
distance, and the Z part is integrated along the straight line in Z. The paper
notes that this line need not be the shortest path, so D_K is an upper bound on
the geodesic distance. The paper keeps one solution per group of solutions with
pairwise D_K <= 1e-3.

Assumption: K_{i jbar} is the inverse of the matrix in the KZZb file, the metric
of the scan's own potential (no instanton terms).
"""
from fractions import Fraction

import flint
import mpmath as mp
import numpy as np

from . import equations as eq

NODES = 64  # Gauss-Legendre points on the path
SAFETIES = (1.1, 1.25, 1.5, 2.0)  # widening of the Z part of ball(), smallest first


def _inverse_metric(x):
    """K^{i jbar} in float64 at points x (6, ...): the four entries a, b, c, d."""
    return eq._evaluate("KZZb", x, [0] * 6, "float").real


def distance_from_step(a, step, nodes=NODES):
    """D_K between a and a + step, for arrays of shape (n, 6) in float64.

    nan where a point of the path is outside the domain (Im tau <= 0, or the
    metric not positive)."""
    a, step = np.atleast_2d(a).astype(float), np.atleast_2d(step).astype(float)
    t, weight = np.polynomial.legendre.leggauss(nodes)
    t, weight = (t + 1) / 2, weight / 2
    path = a[:, :, None] + step[:, :, None] * t  # (n, 6, nodes)
    g11, g12, g21, g22 = _inverse_metric(np.moveaxis(path, 1, 0))
    with np.errstate(all="ignore"):
        det = g11 * g22 - g12 * g21
        square = 0.0
        for u, v in ((step[:, 2], step[:, 4]), (step[:, 3], step[:, 5])):  # Re, Im
            u, v = u[:, None], v[:, None]
            square = square + (g22 * u * u - (g12 + g21) * u * v + g11 * v * v) / det
        positive = ((det > 0) & (g11 > 0)).all(axis=1)
        length = (np.sqrt(2 * square) * weight).sum(axis=1)
        ya, yb = a[:, 1], a[:, 1] + step[:, 1]
        chord = np.hypot(step[:, 0], step[:, 1])
        d_tau = np.sqrt(2) * np.arcsinh(chord / (2 * np.sqrt(ya * yb)))
        d = np.hypot(d_tau, length)
    return np.where(positive & (ya > 0) & (yb > 0), d, np.nan)


def distance(a, b, nodes=NODES):
    """D_K between two points; coordinates may be floats, mpf or decimal strings.
    The difference b - a is taken at 50 digits before rounding."""
    with mp.workdps(eq.MP_DPS):
        a = [mp.mpf(v) for v in a]
        step = [float(mp.mpf(v) - u) for u, v in zip(a, b)]
        a = [float(v) for v in a]
    return float(distance_from_step(a, step, nodes)[0])


def _fmpq(value):
    f = Fraction(float(value))
    return flint.fmpq(f.numerator, f.denominator)


def ball(point, delta):
    """A region that contains every b with D_K(point, b) <= delta, for proving
    that no zero lies within delta.

    Returns (lo, hi, outside): exact rational ends of a coordinate box that
    contains the region, and a test that is True when a sub-box lies wholly
    outside it.

    tau: d_tau <= delta is exactly the Euclidean disc with centre
    (x, y cosh r) and radius y sinh r, where r = sqrt(2) delta.
    Z: with K the metric at the point, L_CS <= delta implies
    2 (Dx^T K Dx + Dy^T K Dy) <= (s delta)^2 for any s with K(Z) >= K / s^2 inside
    that ellipsoid, because a straight line leaving it is then longer than delta.
    The first s in SAFETIES for which this is proved in ball arithmetic is used
    (ValueError if none).
    """
    for safety in SAFETIES:
        region = _ball(point, delta, safety)
        if region is not None:
            return region
    raise ValueError("the metric varies too much over the ball for this delta")


def _ball(point, delta, safety):
    point = [float(v) for v in point]
    y = point[1]
    r = np.sqrt(2) * float(delta)
    g = _inverse_metric(np.array(point)[:, None])[:, 0]
    slack = 1 + 1e-9  # covers rounding of the float widths
    w1 = safety * float(delta) * np.sqrt(g[0] / 2) * slack
    w2 = safety * float(delta) * np.sqrt(g[3] / 2) * slack
    half = y * np.sinh(r) * slack
    ends = [(point[0] - half, point[0] + half), (y * np.exp(-r) / slack, y * np.exp(r) * slack)]
    ends += [(point[k] - w, point[k] + w) for k, w in ((2, w1), (3, w1), (4, w2), (5, w2))]
    lo, hi = ([_fmpq(e[i]) for e in ends] for i in (0, 1))

    with flint.ctx.workprec(eq.ARB_BITS):
        centre = [flint.arb(v) for v in point]
        (a, b), (_, d) = eq.inverse_metric_Z(centre)
        det = a * d - b * b
        s2 = flint.arb(safety) * flint.arb(safety)
        limit = s2 * flint.arb(float(delta)) * flint.arb(float(delta))

    def form_lower(u, v):
        """A lower bound of (u, v) K (u, v)^T over balls u, v."""
        t, v_low = (u - (b / d) * v).abs_lower(), v.abs_lower()
        return (d / det) * t * t + v_low * v_low / d

    def metric_holds(y1, y2, depth=0):
        """s^2 G(point) - G is positive definite on the part of the Im-box
        y1 x y2 that meets the ellipsoid."""
        u, v = y1[0].union(y1[1]), y2[0].union(y2[1])
        if 2 * form_lower(u - centre[3], v - centre[5]) > limit:
            return True
        X = [centre[0], centre[1], centre[2], u, centre[4], v]
        (A, B), (_, D) = eq.inverse_metric_Z(X)
        m11, m12, m22 = s2 * a - A, s2 * b - B, s2 * d - D
        if m11 > 0 and m11 * m22 - m12 * m12 > 0:
            return True
        if depth == 8:
            return False
        m1, m2 = ((y1[0] + y1[1]) / 2).mid(), ((y2[0] + y2[1]) / 2).mid()
        return all(metric_holds(p, q, depth + 1)
                   for p in ((y1[0], m1), (m1, y1[1])) for q in ((y2[0], m2), (m2, y2[1])))

    with flint.ctx.workprec(eq.ARB_BITS):
        if not metric_holds(tuple(flint.arb(v) for v in (lo[3], hi[3])),
                            tuple(flint.arb(v) for v in (lo[5], hi[5]))):
            return None

    def outside(low, high):
        with flint.ctx.workprec(eq.ARB_BITS):
            X = [flint.arb(p).union(flint.arb(q)) for p, q in zip(low, high)]
            z = 2 * (form_lower(X[2] - centre[2], X[4] - centre[4])
                     + form_lower(X[3] - centre[3], X[5] - centre[5]))
            if z > limit:
                return True
            radius = flint.arb(float(delta)) * flint.arb(2).sqrt()
            across = (X[0] - centre[0]).abs_lower()
            up = (X[1] - centre[1] * radius.cosh()).abs_lower()
            disc = centre[1] * radius.sinh()
            return bool(across * across + up * up > disc * disc)

    return lo, hi, outside
