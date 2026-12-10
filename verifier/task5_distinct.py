"""Task 5: does imprecise positioning inflate the count of distinct vacua?

Polish every SUSY row with float64 Newton, then apply the paper's duplicate
removal (verifier/dedup.py) to the stored points and to the polished points.

Run from the repository root:
    python -m verifier.task5_distinct
"""
import time
from concurrent.futures import ProcessPoolExecutor

import mpmath as mp
import numpy as np
import pandas as pd

from . import WORKERS, dedup, dk
from . import equations as eq
from .krawczyk import prove
from .ladder import _newton
from .model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset
from .polish import TOLERANCE, polish

CHUNK = 20_000
SAME = 1e-8  # polished points this close in D_K are the same root
FLOOR = 1e-10  # a last step this small: stopped by float64 rounding
HULL = "1e-7"  # radius of a box that holds both of two overlapping proof boxes
FAR = 1e-2  # a polishing move this large is reported separately
PAPER = {"rows": 1_296_633, "orbits": 1_147_948, "susy": 127_241}


def polish_all(x, fluxes):
    parts = [polish(x[k : k + CHUNK], fluxes[k : k + CHUNK]) for k in range(0, len(x), CHUNK)]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def moved(a, b):
    """D_K from each row of a to the same row of b."""
    out = [dk.distance_from_step(a[k : k + CHUNK], b[k : k + CHUNK] - a[k : k + CHUNK],
                                 nodes=dedup.NODES) for k in range(0, len(a), CHUNK)]
    return np.concatenate(out)


def pairs_split_by(together, apart):
    """Index pairs that share a label in `together` but not in `apart`."""
    i, j = dedup.same_orbit_pairs(np.unique(together, return_inverse=True)[1])
    keep = apart[i] != apart[j]
    return i[keep], j[keep]


def _prove_row(item):
    """The milestone 3 proof for one row, carried to the representative's frame."""
    row, stored, fluxes, representative, rotated = item
    found = _newton(stored, fluxes)
    if found.status != "converged":
        return row, None
    with mp.workdps(eq.MP_DPS):
        centre = list(found.x)
        if rotated:
            tau = -1 / mp.mpc(centre[0], centre[1])
            centre[0], centre[1] = tau.real, tau.imag
    result = _prove(centre, representative)
    if result["verdict"] != "proved":
        return row, None
    with mp.workdps(eq.MP_DPS):
        return row, ([mp.nstr(v, eq.MP_DPS) for v in centre], result["radius"])


def _prove(centre, fluxes, **options):
    return prove(
        lambda v, bits: eq.F_susy(v, fluxes, "arb", bits),
        lambda v, bits: eq.J_susy(v, fluxes, "arb", bits),
        centre,
        eq.J_susy(centre, fluxes, "mpmath"),
        **options,
    )


def same_root(a, b, fluxes):
    """a, b: (centre, radius) of two uniqueness boxes for the same equations.

    "different" if the boxes are disjoint; "same" if one larger box holding both
    is proved to contain exactly one zero; otherwise "undecided".
    """
    with mp.workdps(eq.MP_DPS):
        ca, cb = ([mp.mpf(v) for v in box[0]] for box in (a, b))
        ra, rb = mp.mpf(a[1]), mp.mpf(b[1])
        for u, v in zip(ca, cb):
            if abs(u - v) > ra * max(1, abs(u)) + rb * max(1, abs(v)):
                return "different"
    return "same" if _prove(ca, fluxes, radii=(HULL,))["verdict"] == "proved" else "undecided"


def main():
    start = time.time()
    data = load_dataset()
    X = data[X_NAMES].to_numpy(float)
    F = data[FLUX_NAMES].to_numpy(np.int64)
    V = data.FunctionValue.to_numpy()
    representative, rotated = dedup.canonical_frame(F)
    orbit = dedup.orbit_ids(representative)
    framed = dedup.to_frame(X, rotated)
    n_orbits = int(orbit.max()) + 1

    # 1. reproduction: the stored dataset is the paper's output, so nothing may merge
    i, j = dedup.same_orbit_pairs(orbit)
    d = dedup.distances(framed, i, j)
    label_all = dedup.group(framed, orbit, V)[0]
    kept_all = len(np.unique(label_all))
    same_flux = (F[i] == F[j]).all(axis=1)
    turned = rotated[i] != rotated[j]
    kinds = {"same flux": same_flux, "flux negated (tau unchanged)": ~same_flux & ~turned,
             "flux rotated (tau -> -1/tau)": turned}
    print(f"all rows: {len(data):,} -> {kept_all:,}; {n_orbits:,} orbits", flush=True)

    # 2. polish the SUSY rows
    susy = np.flatnonzero(V < SUSY_CUT)
    assert len(susy) == PAPER["susy"]
    clock = time.time()
    p = polish_all(X[susy], F[susy])
    polish_seconds = time.time() - clock
    ok = p["status"] == "converged"
    floor = ~ok & (p["last_step"] < FLOOR)
    new = np.where(ok[:, None], p["x"], X[susy])
    pd.DataFrame({
        "row": susy, "status": np.where(ok, p["status"], "unpolished"),
        "newton_end": p["status"], "steps": p["steps"], "F_final": p["F"],
        "last_step": p["last_step"], **{n: new[:, k] for k, n in enumerate(X_NAMES)},
    }).to_parquet(RESULTS / "task5_polish.parquet", index=False)
    print(f"polished: {ok.sum():,} of {len(susy):,} in {polish_seconds:.0f} s", flush=True)

    # 3. the same dedup before and after
    orbit_s, V_s = orbit[susy], V[susy]
    old_framed = framed[susy]
    new_framed = dedup.to_frame(new, rotated[susy])
    before, (bi, bj, _) = dedup.group(old_framed, orbit_s, V_s)
    after, (ci, cj, _) = dedup.group(new_framed, orbit_s, V_s)
    n_before, n_after = len(np.unique(before)), len(np.unique(after))
    n_linked_before = dedup.linked_count(len(susy), bi, bj)
    n_linked = dedup.linked_count(len(susy), ci, cj)
    movement = moved(old_framed, new_framed)

    def count_using(mask):
        """Distinct count if exactly the rows in `mask` take their polished point."""
        points = np.where(mask[:, None], p["x"], X[susy])
        return len(np.unique(dedup.group(dedup.to_frame(points, rotated[susy]), orbit_s, V_s)[0]))

    n_floor = count_using(ok | floor)
    n_near = count_using(ok & (movement <= FAR))
    only_unpolished = int((~pd.Series(ok).groupby(after).any()).sum())

    a, b = pairs_split_by(after, before)  # became one
    c, e = pairs_split_by(before, after)  # became separate
    apart_stored = dedup.distances(old_framed, a, b)
    apart_polished = dedup.distances(new_framed, a, b)
    pairs = pd.DataFrame({
        "row_a": susy[a], "row_b": susy[b], "D_K_stored": apart_stored,
        "D_K_polished": apart_polished, "moved_a": movement[a], "moved_b": movement[b],
        "both_polished": ok[a] & ok[b],
    })
    for k, name in enumerate(FLUX_NAMES):
        pairs[f"rep_{name}"] = representative[susy[a], k]
    pairs = pairs.sort_values(["row_a", "row_b"]).reset_index(drop=True)
    pairs.to_parquet(RESULTS / "task5_merged_pairs.parquet", index=False)

    sizes = pd.Series(after).value_counts()
    merged_groups = int((pd.DataFrame({"after": after, "before": before})
                         .groupby("after").before.nunique() > 1).sum())

    per_orbit = (pd.DataFrame({"orbit": orbit_s, "row": susy, "before": before, "after": after})
                 .groupby("orbit")
                 .agg(first_row=("row", "min"), rows=("row", "size"),
                      distinct_before=("before", "nunique"), distinct_after=("after", "nunique"))
                 .reset_index(drop=True))
    for k, name in enumerate(FLUX_NAMES):
        per_orbit[f"rep_{name}"] = representative[per_orbit.first_row, k]
    per_orbit.to_parquet(RESULTS / "task5_orbits.parquet", index=False)
    print(f"distinct SUSY: {n_before:,} -> {n_after:,}", flush=True)

    # 4. proofs for every merged pair that involves one of the 1,000 random rows
    rows_file = pd.read_csv(RESULTS / "m2_rows.csv")
    random_rows = set(rows_file.row[rows_file.group == "random"])
    check = pairs[pairs.row_a.isin(random_rows) | pairs.row_b.isin(random_rows)].copy()
    both_random = int((check.row_a.isin(random_rows) & check.row_b.isin(random_rows)).sum())
    # examples across the range: one root, stored more than the limit apart
    beyond = pairs[(pairs.D_K_polished < SAME) & pairs.both_polished
                   & (pairs.D_K_stored > dedup.LIMIT)].sort_values(["D_K_stored", "row_a"])
    examples = beyond.iloc[np.unique(np.linspace(0, len(beyond) - 1, 6).astype(int))].copy()
    needed = sorted(set(check.row_a) | set(check.row_b)
                    | set(examples.row_a) | set(examples.row_b))
    work =[(int(r), X[r].tolist(), F[r].tolist(), representative[r].tolist(), bool(rotated[r]))
            for r in needed]
    with ProcessPoolExecutor(WORKERS) as pool:
        boxes = dict(pool.map(_prove_row, work))
    for table in (check, examples):
        verdicts = []
        for pair in table.itertuples():
            one, two = boxes[pair.row_a], boxes[pair.row_b]
            if one is None or two is None:
                verdicts.append("a row has no proof")
            else:
                verdicts.append(same_root(one, two, representative[pair.row_a].tolist()))
        table["proof"] = verdicts
    check.to_csv(RESULTS / "task5_proof_check.csv", index=False)

    # report
    lines = ["Task 5: does imprecise positioning inflate the count of distinct vacua?",
             "=" * 71, ""]
    add = lines.append
    headline = PAPER["susy"]
    add("YES. THE COUNT OF DISTINCT SUSY VACUA CHANGES.")
    add("")
    add(f"  the paper's SUSY solutions                        {headline:8,}")
    add(f"  their duplicate rule applied again, stored points {n_before:8,}"
        f"  ({n_before / headline - 1:+.1%})")
    add(f"  the same rule after polishing the points          {n_after:8,}"
        f"  ({n_after / headline - 1:+.1%})")
    add("")
    add(f"  Polishing alone removes {n_before - n_after:,} ({1 - n_after / n_before:.1%} of"
        f" {n_before:,}). Compared with the paper's")
    add(f"  {headline:,}, there are {headline - n_after:,} fewer.")
    add(f"  Caveat: {(~ok).sum():,} rows could not be polished and keep their stored point;")
    add(f"  {only_unpolished:,} of the {n_after:,} vacua consist only of such rows.")
    add("  Only SUSY rows were polished, so nothing is claimed about the non-SUSY")
    add("  count or about the SUSY fraction.")
    add("")
    add("Method (assumptions marked in verifier/dedup.py): their repository has no")
    add("code for the Z4 deduplication, so it is rebuilt from Section 4.1: within")
    add("each Z4 flux orbit, groups with every pair at D_K <= 1e-3, one kept per group.")
    add("")
    add("Reproduction on the stored points (all rows): NOT EXACT")
    add(f"  rows {len(data):,} -> kept {kept_all:,}   (paper: {PAPER['rows']:,})")
    add(f"  Z4 orbits {n_orbits:,}   (paper: {PAPER['orbits']:,})")
    add(f"  pairs sharing an orbit: {len(i):,}; at D_K <= 1e-3: {(d <= dedup.LIMIT).sum():,};"
        f" outside the metric's domain: {np.isnan(d).sum():,}")
    for name, mask in kinds.items():
        near = d[mask][np.isfinite(d[mask])]
        smallest = f"{near.min():.6g}" if len(near) else "-"
        add(f"    {name:30s} {mask.sum():8,} pairs, smallest D_K {smallest},"
            f" in [1e-3, 2e-3): {((near >= 1e-3) & (near < 2e-3)).sum():,}")
    add(f"  The difference is {len(data) - kept_all:,} rows ({1 - kept_all / len(data):.1%})."
        " Their limit and metric do match ours:")
    add(f"  the number of pairs jumps exactly at 1e-3, from"
        f" {((d >= 9.5e-4) & (d < 1e-3)).sum():,} in [0.95e-3, 1e-3) to"
        f" {((d >= 1e-3) & (d < 1.05e-3)).sum():,} in [1e-3, 1.05e-3).")
    add("  Likely cause (cannot be checked, the removed rows are not published): when")
    add("  every pair in a group must be within 1e-3, the rows kept from two")
    add("  neighbouring groups can still be closer than 1e-3 to each other.")
    add("")
    add(f"Polishing the {len(susy):,} SUSY rows (stop at |F| < {TOLERANCE:g})")
    add(f"  polished {ok.sum():,} ({ok.mean():.2%}), unpolished {(~ok).sum():,}")
    for name, count in pd.Series(p["status"][~ok]).value_counts().items():
        add(f"    {name}: {count:,}")
    add(f"  unpolished only because of float64 rounding (last step < {FLOOR:g}): {floor.sum():,}")
    add("  D_K moved by the polished rows: " + ", ".join(
        f"{q:.0%} below {np.nanquantile(movement[ok], q):.2g}" for q in (0.5, 0.9, 0.99)))
    outside = ok & ((new[:, 3] < 1) | (new[:, 5] < 1))
    add(f"  polished to a point with Im Z1 or Im Z2 < 1: {outside.sum():,}")
    add("")
    add("Distinct SUSY vacua")
    add(f"  stored points    {n_before:,}")
    add(f"  polished points  {n_after:,}")
    add(f"  change           {n_after - n_before:+,} ({(n_after - n_before) / n_before:+.2%})")
    add("  Other choices:")
    add(f"    one close pair is enough to join a group (single linkage):"
        f" stored {n_linked_before:,}, polished {n_linked:,}")
    add(f"    rounding-limited rows also count as polished: polished {n_floor:,}")
    add(f"    rows that would move more than D_K = {FAR:g} keep their stored point:"
        f" polished {n_near:,}")
    add(f"  groups formed by merging: {merged_groups:,}; largest has {sizes.max()} rows")
    add(f"  pairs of rows that were separate and are now one: {len(pairs):,}")
    add(f"  pairs of rows that were one and are now separate: {len(c):,}")
    same = pairs.D_K_polished < SAME
    add(f"  of the merged pairs: same root (polished D_K < {SAME:g}) {same.sum():,};"
        f" merely closer than 1e-3 {(~same).sum():,}")
    add(f"  merged pairs involving an unpolished row: {(~pairs.both_polished).sum():,}")
    far = (pairs.moved_a > FAR) | (pairs.moved_b > FAR)
    add(f"  merged pairs where a row moved more than D_K = {FAR:g}: {far.sum():,}")
    add("")
    add("Per Z4 orbit (orbits with at least one SUSY row)")
    add(f"  orbits {len(per_orbit):,}; orbits whose count drops: "
        f"{(per_orbit.distinct_after < per_orbit.distinct_before).sum():,}")
    table = pd.DataFrame({
        "orbits before": per_orbit.distinct_before.value_counts(),
        "orbits after": per_orbit.distinct_after.value_counts(),
    }).fillna(0).astype(int).sort_index()
    table.index.name = "vacua in orbit"
    add(table.to_string())
    add("  (every orbit: results/task5_orbits.parquet)")
    add("")
    add("Examples: the same root, stored more than 1e-3 apart")
    add(examples[["row_a", "row_b", "D_K_stored", "D_K_polished", "proof"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    add(f"  such pairs: {len(beyond):,} of the {len(pairs):,} merged pairs; stored distance of"
        f" all merged pairs: median {pairs.D_K_stored.median():.3g},"
        f" largest {pairs.D_K_stored.max():.3g}")
    add("")
    add("Proof check (merged pairs involving one of the 1,000 random rows)")
    add(f"  pairs checked: {len(check):,} (both rows among the 1,000: {both_random:,})")
    for name, count in check.proof.value_counts().items():
        add(f"    {name}: {count:,}")
    merged_random = len(set(check.row_a) & random_rows | set(check.row_b) & random_rows)
    add(f"  random rows with a merge partner: {merged_random} of 1,000")
    add("")
    add(f"Run time {time.time() - start:.0f} s (polishing {polish_seconds:.0f} s).")
    text = "\n".join(lines) + "\n"
    (RESULTS / "task5_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
