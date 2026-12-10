"""The paper's duplicate removal (arXiv 2610.30273, Section 4.1).

    "Within each Z4 flux orbit, we group solutions so that every pair in a group
    satisfies D_K <= 1e-3 and keep the single solution in each group."

Z4 (Eqs. 20-22): (m, n) -> (-n, m) or (n, -m) with tau -> -1/tau, and
(m, n) -> (-m, -n) with tau unchanged. Z1 and Z2 do not change.

Their repository has no deduplication code, and the paper leaves three things
open. Assumed here:
  - the orbit's representative flux is the lexicographically smallest of the
    four (the rule their analysis/flux_statistics.py uses to count orbits);
  - every point's tau is mapped to the representative's frame before D_K;
  - groups are built greedily in order of increasing V: a point joins the first
    group whose members are all within the limit, else it starts a new one.
"""
import numpy as np

from . import dk

LIMIT = 1e-3
CHUNK = 50_000
NODES = 16


def canonical_frame(fluxes):
    """fluxes (n, 6) -> (representative fluxes, rotated). `rotated` marks the
    rows whose point needs tau -> -1/tau to move to the representative."""
    fluxes = np.asarray(fluxes, dtype=np.int64)
    m, n = fluxes[:, :3], fluxes[:, 3:]
    best = fluxes.copy()
    rotated = np.zeros(len(fluxes), dtype=bool)
    rows = np.arange(len(fluxes))
    for candidate, turns in ((np.column_stack([-n, m]), True), (-fluxes, False),
                             (np.column_stack([n, -m]), True)):
        different = candidate != best
        first = np.argmax(different, axis=1)
        smaller = different.any(axis=1) & (candidate[rows, first] < best[rows, first])
        best[smaller] = candidate[smaller]
        rotated[smaller] = turns
    return best, rotated


def to_frame(points, rotated):
    """Apply tau -> -1/tau to the marked rows of points (n, 6)."""
    out = np.array(points, dtype=float)
    x, y = out[rotated, 0], out[rotated, 1]
    size = x * x + y * y
    out[rotated, 0], out[rotated, 1] = -x / size, y / size
    return out


def orbit_ids(representatives):
    return np.unique(representatives, axis=0, return_inverse=True)[1].reshape(-1)


def same_orbit_pairs(orbit):
    """All index pairs (i < j) of rows that share an orbit."""
    order = np.argsort(orbit, kind="stable")
    sizes = np.bincount(orbit)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    first, second = [], []
    for size in np.unique(sizes[sizes > 1]):
        members = order[starts[sizes == size][:, None] + np.arange(size)]
        a, b = np.triu_indices(size, 1)
        first.append(members[:, a].ravel())
        second.append(members[:, b].ravel())
    if not first:
        return np.empty(0, int), np.empty(0, int)
    i, j = np.concatenate(first), np.concatenate(second)
    return np.minimum(i, j), np.maximum(i, j)


def distances(points, i, j):
    """D_K between points[i] and points[j]; nan outside the metric's domain."""
    out = np.empty(len(i))
    for k in range(0, len(i), CHUNK):
        a, b = points[i[k : k + CHUNK]], points[j[k : k + CHUNK]]
        out[k : k + CHUNK] = dk.distance_from_step(a, b - a, nodes=NODES)
    return out


def group(points, orbit, V, limit=LIMIT):
    """Group the points (already in their representative frames).

    Returns (label, close): label[k] is the index of the member kept for row k's
    group (the one with the lowest V); close is (i, j, D_K) for every pair of the
    same orbit within the limit.
    """
    i, j = same_orbit_pairs(orbit)
    d = distances(points, i, j) if len(i) else np.empty(0)
    near = d <= limit
    i, j, d = i[near], j[near], d[near]
    neighbours = {}
    for a, b in zip(i.tolist(), j.tolist()):
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    label = np.arange(len(points))
    groups = {}  # orbit -> list of (kept member, set of members)
    for k in sorted(neighbours, key=lambda k: (V[k], k)):
        found = groups.setdefault(orbit[k], [])
        for kept, members in found:
            if members <= neighbours[k]:
                members.add(k)
                label[k] = kept
                break
        else:
            found.append((k, {k}))
    return label, (i, j, d)


def linked_count(n, i, j):
    """Number of groups if one close pair is enough to join (single linkage)."""
    parent = list(range(n))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    joins = 0
    for a, b in zip(i.tolist(), j.tolist()):
        a, b = root(a), root(b)
        if a != b:
            parent[a] = b
            joins += 1
    return n - joins
