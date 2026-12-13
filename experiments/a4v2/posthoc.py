"""A4 version 2, POST-HOC checks. Nothing here was pre-registered.

    python -m experiments.a4v2.posthoc

Reads the Stage 2 results, checks each miss again, adds a capture-recapture
estimate and the net overcount, and writes posthoc.txt and posthoc_checks.csv
in results/a4v2/.
"""
import mpmath as mp
import numpy as np
import pandas as pd

from experiments.a4 import pilot, vacua
from verifier import dedup
from verifier import equations as eq
from verifier.m2_newton import POSITIVE
from verifier.model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset
from verifier.newton import newton

from . import run

STORED_RULE = 110_259  # Task 5: the paper's rule applied again to the stored points
ROWS, ROWS_KEPT = 1_296_633, 1_276_727  # the same rule on all rows (Task 5)
NORMAL_95 = 1.959964


def z4_images(fluxes, x):
    """The four Z4 images of a solution: [(name, flux, point)]."""
    f = np.asarray(fluxes, dtype=np.int64)
    m, n = f[:3], f[3:]
    x = np.asarray(x, dtype=float)
    turned = dedup.to_frame(x[None], np.array([True]))[0]  # tau -> -1/tau
    return [("identity", f, x), ("(-n,m)", np.r_[-n, m], turned),
            ("(-m,-n)", -f, x), ("(n,-m)", np.r_[n, -m], turned)]


def nearest_published(fluxes, x, flux_column, stored, polished):
    """The published row (SUSY or not) closest in D_K to any Z4 image, among the
    rows with that image's flux: (D_K, row, image name). Each row counts with
    its stored or its polished point, whichever is closer."""
    best = (np.inf, -1, "")
    for name, flux, point in z4_images(fluxes, x):
        rows = np.flatnonzero((flux_column == flux).all(axis=1))
        if not len(rows):
            continue
        d = np.minimum(vacua.distance(point, stored[rows]),
                       vacua.distance(point, polished[rows]))
        k = int(np.argmin(d))
        if d[k] < best[0]:
            best = (float(d[k]), int(rows[k]), name)
    return best


def side_conditions(fluxes, point_text):
    """Tadpole (sum of squares of the fluxes), Im Z >= 1 and V below the cut."""
    with mp.workdps(eq.MP_DPS):
        x = [mp.mpf(v) for v in point_text.split(";")]
        v = eq.V(x, fluxes, "mpmath")
        tadpole = sum(f * f for f in fluxes)
        passes = bool(tadpole <= run.MAX_SUMSQ and x[3] >= 1 and x[5] >= 1 and v < SUSY_CUT)
        return {"tadpole": tadpole, "Z1i": float(x[3]), "Z2i": float(x[5]),
                "V": float(v), "passes_b": passes}


def merges(point, v, others, others_v):
    """Does the Task 5 rule put this vacuum in a group with any of `others`?
    All points are in their orbit's representative frame."""
    points = np.vstack([point, others])
    label, _ = dedup.group(points, np.zeros(len(points), int), np.r_[v, others_v])
    return int((label == label[0]).sum()) > 1


def chapman(n1, n2, m):
    """Chapman's form of Lincoln-Petersen: (estimate, low, high). The normal 95%
    interval is cut off below at the number of distinct objects seen."""
    total = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    variance = ((n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m)
                / ((m + 1) ** 2 * (m + 2)))
    half = NORMAL_95 * variance ** 0.5
    return total, max(total - half, n1 + n2 - m), total + half


def overcount(corrected, baseline=STORED_RULE):
    """1 - corrected / baseline for (estimate, low, high) of the corrected count,
    returned in the same order (so low and high swap)."""
    value, low, high = corrected
    return 1 - value / baseline, 1 - high / baseline, 1 - low / baseline


def check_misses(examples, data):
    flux_column = data[FLUX_NAMES].to_numpy()
    stored = data[X_NAMES].to_numpy()
    V = data.FunctionValue.to_numpy()
    polish = pd.read_parquet(RESULTS / "task5_polish.parquet")
    polished = stored.copy()
    polished[polish.row.to_numpy()] = polish[X_NAMES].to_numpy()
    frame_flux, rotated = dedup.canonical_frame(flux_column)

    out = []
    for r in examples.itertuples():
        fluxes = [int(getattr(r, f)) for f in FLUX_NAMES]
        x = np.array([float(v) for v in r.point_50_digits.split(";")])
        # (a) no published row within D_K 1e-3 of any image
        d, row, image = nearest_published(fluxes, x, flux_column, stored, polished)
        # (b)
        side = side_conditions(fluxes, r.point_50_digits)
        # (c) does not merge with a published SUSY row of its orbit
        rep, framed = vacua.z4_frame(fluxes, x)
        orbit = np.flatnonzero((frame_flux == np.array(rep)).all(axis=1) & (V < SUSY_CUT))
        same = int((flux_column[orbit] == np.array(fluxes)).all(axis=1).sum())
        merged = merges(framed, side["V"], dedup.to_frame(polished[orbit], rotated[orbit]),
                        V[orbit])
        # extra: does Newton from the nearest published row reach this vacuum?
        reaches = ""
        if row >= 0:
            flux, point = next((f, p) for name, f, p in z4_images(fluxes, x) if name == image)
            flux = [int(v) for v in flux]
            end = newton(lambda y: eq.F_susy(y, flux, "mpmath"),
                         lambda y: eq.J_susy(y, flux, "mpmath"),
                         [float(v) for v in stored[row]], positive=POSITIVE)
            hit = end.status == "converged" and np.allclose(
                [float(v) for v in end.x], point, rtol=1e-8, atol=1e-8)
            reaches = "yes" if hit else "no"
        passes_a, passes_c = d > vacua.LISTED, not merged
        out.append({"flux_index": r.flux_index, "first_start": r.first_start,
                    **dict(zip(FLUX_NAMES, fluxes)), "empty_flux": bool(r.empty_flux),
                    "nearest_row": row, "nearest_image": image, "nearest_D_K": d,
                    "nearest_row_V": float(V[row]) if row >= 0 else np.nan,
                    "newton_from_nearest_reaches_it": reaches,
                    "susy_rows_in_orbit": len(orbit), "susy_rows_same_flux": same,
                    **side, "passes_a": passes_a, "passes_c": passes_c,
                    "survives": passes_a and side["passes_b"] and passes_c})
    return pd.DataFrame(out)


def main():
    out = run.OUT
    data = load_dataset()
    roots = pd.read_parquet(out / "roots.parquet")
    per_flux = pd.read_parquet(out / "fluxes.parquet")
    examples = pd.read_csv(out / "miss_examples.csv")
    vac = roots[~roots.status.isin(run.NOT_A_VACUUM)].copy()
    key = ["flux_index", "first_start"]
    assert set(map(tuple, examples[key].to_numpy().tolist())) == set(map(
        tuple, vac[vac.status == "missed"][key].to_numpy().tolist())), \
        "miss_examples.csv does not hold every miss"

    checks = check_misses(examples, data)
    checks.to_csv(out / "posthoc_checks.csv", index=False, lineterminator="\n")

    # a miss that fails (a) or (c) is a published vacuum; one that fails (b) is none
    for r in checks[~checks.survives].itertuples():
        here = (vac.flux_index == r.flux_index) & (vac.first_start == r.first_start)
        if r.passes_b:
            vac.loc[here, "status"] = "listed"
        else:
            vac = vac[~here]

    n = len(per_flux)
    weight = per_flux.orbit_weight.to_numpy()
    at_empty, at_listed = vac[vac.empty_flux], vac[~vac.empty_flux]
    missed_empty = int((at_empty.status == "missed").sum())
    missed_listed = int((at_listed.status == "missed").sum())
    primary = run.estimate(vac, ["missed"], weight, n)
    corrected = [run.DEDUPLICATED + v for v in primary]

    # capture-recapture: published = polished, in the region; ours = proved vacua
    groups = pilot.published_vacua(pilot.published(data, run.sample_fluxes()), roots)
    reachable = groups[~groups.unpolished & ~groups.below_cut]
    n1, n2, m = len(reachable), len(vac), int(reachable.found.sum())
    assert m == int(vac.status.isin(["listed", "symmetry image"]).sum())
    total = chapman(n1, n2, m)
    lacking = [v - n1 for v in total]  # vacua at these fluxes that are not published
    scaled = [primary[0] * v / (n2 - m) for v in lacking]

    late_share = (vac.first_start >= run.LATE).mean()
    lower_bound = late_share > 0.05 or m / n1 < 0.95
    below = primary[2] < run.MATERIAL
    if below and not lower_bound:
        verdict = "the scan's recall is high; misses don't change the count materially."
    else:
        verdict = (f"corrected net count {corrected[0]:,.0f} distinct SUSY vacua"
                   f" (95% interval {corrected[1]:,.0f} to {corrected[2]:,.0f})"
                   + (", a LOWER BOUND." if lower_bound else "."))

    def triple(values):
        return f"{values[0]:,.0f}  (95% interval {values[1]:,.0f} to {values[2]:,.0f})"

    def percent(values):
        return (f"{100 * values[0]:.1f}%  (95% interval {100 * values[1]:.1f}%"
                f" to {100 * values[2]:.1f}%)")

    table = checks.assign(
        flux=checks[FLUX_NAMES].astype(str).agg(",".join, axis=1),
        where=np.where(checks.empty_flux, "empty", "has rows"),
        nearest_D_K=checks.nearest_D_K.map(lambda v: f"{v:.4g}" if np.isfinite(v) else "no row"),
        a=checks.passes_a, b=checks.passes_b, c=checks.passes_c,
    )[["flux", "where", "tadpole", "nearest_D_K", "a", "b", "c", "survives"]]

    lines = [
        "A4 version 2: POST-HOC checks (NOT pre-registered)", "=" * 50, "",
        "Everything in this file was chosen after seeing the Stage 2 results. The",
        "pre-registered results are in report.txt and are unchanged.", "",
        "1. POST-HOC: the misses checked again", "-" * 38,
        "  (a) no published row within D_K 1e-3 of any of the four Z4 images",
        "      (stored or polished point, SUSY or not)",
        "  (b) tadpole (sum of squares) <= 276, Im Z1 and Im Z2 >= 1, V < 10^-4.5",
        "  (c) does not join a published SUSY row of its orbit under the Task 5 rule", "",
        table.to_string(index=False), "",
        f"  misses that survive: {int(checks.survives.sum())} of {len(checks)}",
        f"  published SUSY rows at the same flux: {checks.susy_rows_same_flux.tolist()}", "",
        "  Extra, changes no count: Newton started at the nearest published row",
        f"  reaches the missed vacuum for {int((checks.newton_from_nearest_reaches_it == 'yes').sum())}"
        f" of the {int((checks.nearest_row >= 0).sum())} misses that have such a row.",
        f"  In {int(((checks.newton_from_nearest_reaches_it == 'yes') & (checks.nearest_row_V >= SUSY_CUT)).sum())}"
        " of these the row is published as non-SUSY (V above the cut): the scan",
        "  probably got close and stopped early. They are still not in the SUSY list.", "",
        "  POST-HOC recomputation with the survivors:",
        f"  (a) missed at empty fluxes: {run.fraction(missed_empty, len(vac))} of all proved vacua",
        f"  (b) missed at fluxes with rows: {run.fraction(missed_listed, len(at_listed))}",
        f"  (c) implied misses, dataset-wide: {triple(primary)}",
        f"  (d) published {run.PUBLISHED:,} -> deduplicated {run.DEDUPLICATED:,} -> net"
        f" {triple(corrected)}",
        f"  verdict: {verdict}",
        f"  (95% upper bound of (c) {primary[2]:,.0f}, threshold {run.MATERIAL:,.0f})", "",
        "2. POST-HOC: capture-recapture (Lincoln-Petersen, Chapman)", "-" * 58,
        f"  published n1 = {n1}, ours n2 = {n2}, overlap m = {m}",
        f"  vacua at the sampled fluxes: {total[0]:.1f}  (95% interval {total[1]:.1f} to"
        f" {total[2]:.1f})",
        f"  not in the published list:   {lacking[0]:.1f}  ({lacking[1]:.1f} to {lacking[2]:.1f});"
        f" observed: {n2 - m}",
        f"  dataset-wide, scaled from (c): {scaled[0]:,.0f} ({scaled[1]:,.0f} to {scaled[2]:,.0f}),"
        f" net count {run.DEDUPLICATED + scaled[0]:,.0f}",
        "  The interval covers only the search's incompleteness, not the sampling of",
        "  fluxes, which (c)'s interval covers and which is much wider.",
        "  It assumes the two searches find vacua independently. They probably do not:",
        "  both are multistart searches, so both favour vacua with large basins. That",
        "  inflates the overlap, so this likely UNDERESTIMATES.", "",
        "3. POST-HOC: net overcount, 1 - corrected / 110,259", "-" * 51,
        f"  {percent(overcount(corrected))}",
        "  The corrected count is a lower bound, so this overcount is an upper bound.",
        f"  With the capture-recapture figure: {100 * (1 - (run.DEDUPLICATED + scaled[0]) / STORED_RULE):.1f}%", "",
        f"  Note on the dedup gap. Applying the paper's rule again to its {ROWS:,} rows",
        f"  keeps {ROWS_KEPT:,}, so our rebuild merges {ROWS - ROWS_KEPT:,} rows that the paper kept",
        f"  (on the SUSY rows alone: {run.PUBLISHED:,} - {STORED_RULE:,} = {run.PUBLISHED - STORED_RULE:,}). Their code for this",
        "  step is not published and the cause is not confirmed. 110,259 is the baseline",
        "  because it applies one rule to stored and polished points. Against the",
        f"  published {run.PUBLISHED:,} the figure would be {percent(overcount(corrected, run.PUBLISHED))},",
        "  which includes that unexplained part. After polishing, the grouping choice",
        "  does not matter: single linkage also gives 79,789.",
    ]
    text = "\n".join(lines) + "\n"
    (out / "posthoc.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
