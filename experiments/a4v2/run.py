"""A4 version 2: do vacua exist where the scan published nothing? (PREREG.md)

    python -m experiments.a4v2.run search    # hours; resumes where it stopped
    python -m experiments.a4v2.run report

The search, proofs, matching and rule-outs are version 1's (experiments/a4).
search writes results/a4v2/batches/ (not committed); report writes report.txt,
roots.parquet, fluxes.parquet and miss_examples.csv.
"""
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.a4 import pilot, vacua
from verifier import WORKERS, dedup
from verifier.m3_report import wilson
from verifier.model import FLUX_NAMES, RESULTS, load_dataset

OUT = RESULTS / "a4v2"
N, STARTS, BATCH = 50_000, 300, 500
SAMPLE_SEED, START_SEED = 40, 41
MAX_SUMSQ = 276
TUPLES = 30_770_178  # in the scan's enumeration
LOWEST = np.array([0, -16, -16, 0, -16, -16])  # order m1 m2 m3 n1 n2 n3
PUBLISHED, DEDUPLICATED = 127_241, 79_789
MATERIAL = 0.05 * DEDUPLICATED
LATE = 225  # start positions from here on are starts 226-300
STATUSES = ("listed", "symmetry image", "fails Hessian cut", "ambiguous", "missed")
NOT_A_VACUUM = ("outside region", "same vacuum as another root")


def sample_fluxes(n=N, seed=SAMPLE_SEED):
    """n distinct tuples, uniform over the scan's enumeration."""
    rng = np.random.default_rng(seed)
    chosen = np.empty((0, 6), dtype=np.int64)
    while len(chosen) < n:
        draw = rng.integers(LOWEST, 17, size=(200_000, 6))
        chosen = np.concatenate([chosen, draw[(draw * draw).sum(axis=1) <= MAX_SUMSQ]])
        first = np.unique(chosen, axis=0, return_index=True)[1]
        chosen = chosen[np.sort(first)]
    return chosen[:n]


def orbit_weight(fluxes):
    """1 / (number of enumerated tuples in the tuple's Z4 orbit)."""
    fluxes = np.asarray(fluxes)
    zeros = (fluxes[:, 0] == 0).astype(int) + (fluxes[:, 3] == 0).astype(int)
    weight = np.array([1.0, 0.5, 0.25])[zeros]
    weight[(fluxes == 0).all(axis=1)] = 1.0
    return weight


def start_points(index, n=STARTS):
    """Uniform in the scan's start region."""
    u = np.random.default_rng([START_SEED, index]).random((n, 6))
    low = np.array([-2, 0.1, -2, 0.1, -2, 0.1])
    return low + u * (2 - low)


def search_flux(item):
    """All starts of one flux, then a proof for each distinct root."""
    index, flux = item
    began = time.perf_counter()
    _, found, ends, _ = pilot._search((index, flux, 0, start_points(index)))
    roots = vacua.distinct_roots(found)
    records = [pilot.prove_root((index, flux, r)) for r in roots]
    stats = {"flux_index": index, **dict(zip(FLUX_NAMES, flux)),
             **{key.replace(" ", "_"): ends.get(key, 0) for key in
                ("converged", "diverged", "left region", "singular", "max steps")},
             "distinct_roots": len(roots),
             "unproved": sum(not r["proved"] for r in records),
             "seconds": time.perf_counter() - began}
    return stats, records


def search(sample, out):
    batches = out / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    (batches / ".gitignore").write_text("*\n")
    began = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        for number, first in enumerate(range(0, len(sample), BATCH)):
            done = batches / f"{number:04d}.fluxes.parquet"
            if done.exists():
                continue
            batch_began = time.perf_counter()
            items = [(i, [int(v) for v in sample[i]])
                     for i in range(first, min(first + BATCH, len(sample)))]
            results = list(pool.map(search_flux, items, chunksize=2))
            records = [r for _, rs in results for r in rs]
            columns = ["flux_index", "first_start", "hits", "point_50_digits", "proved",
                       "proof_radius", "proof_bits", "side_conditions", "seconds"]
            pd.DataFrame(records, columns=columns).to_parquet(
                batches / f"{number:04d}.roots.parquet", index=False)
            stats = pd.DataFrame([s for s, _ in results])
            stats["batch"] = number
            stats["batch_wall_seconds"] = time.perf_counter() - batch_began
            part = batches / f"{number:04d}.part"
            stats.to_parquet(part, index=False)
            part.replace(done)  # written last: marks the batch as complete
            print(f"batch {number + 1}/{-(-len(sample) // BATCH)}: {first + len(items)} fluxes,"
                  f" {(time.perf_counter() - began) / 60:.1f} min", flush=True)
    print("search done")


def load_search(sample, out):
    batches = out / "batches"
    stats = pd.concat([pd.read_parquet(p) for p in sorted(batches.glob("*.fluxes.parquet"))])
    stats = stats.sort_values("flux_index").reset_index(drop=True)
    assert len(stats) == len(sample) and (stats[FLUX_NAMES].to_numpy() == sample).all(), \
        "the search is not complete"
    parts = [pd.read_parquet(p) for p in sorted(batches.glob("*.roots.parquet"))]
    return stats, pd.concat([p for p in parts if len(p)], ignore_index=True)


def estimate(vac, statuses, weight, n):
    """PREREG section 5: (estimate, low, high) of the dataset-wide number."""
    per_flux = vac[vac.status.isin(statuses)].groupby("flux_index").size()
    hit = len(per_flux)
    total = float((per_flux.to_numpy() * weight[per_flux.index.to_numpy()]).sum())
    each = total / hit if hit else 1.0
    low, high = wilson(hit, n)
    return total / n * TUPLES, max(low, 0.0) * each * TUPLES, high * each * TUPLES


def fraction(k, total):
    if not total:
        return f"{k} of 0"
    low, high = wilson(k, total)
    return (f"{k} of {total} = {100 * k / total:.1f}%  "
            f"(95% Wilson {100 * max(low, 0):.1f}% to {100 * high:.1f}%)")


def report(sample, out):
    n = len(sample)
    stats, searched = load_search(sample, out)
    table = pilot.published(load_dataset(), sample)
    proved = searched[searched.proved.astype(bool)]
    roots = pd.concat([pilot.examine(g.reset_index(drop=True), sample, table)
                       for _, g in proved.groupby("flux_index")], ignore_index=True)

    weight = orbit_weight(sample)
    frames = [tuple(f) for f in dedup.canonical_frame(sample)[0].tolist()]
    susy_orbits = {tuple(f) for f in table["frame_flux"][table["susy"]].tolist()}
    susy_tuples = {tuple(f) for f in table["flux"][table["susy"]].tolist()}
    any_orbits = {tuple(f) for f in table["frame_flux"].tolist()}
    empty = np.array([f not in susy_orbits for f in frames])

    roots["symmetry_class"] = roots.groupby(["flux_index", "symmetry_class"]).ngroup()
    roots["empty_flux"] = empty[roots.flux_index]
    roots["orbit_weight"] = weight[roots.flux_index]
    roots.to_parquet(out / "roots.parquet", index=False)
    vac = roots[~roots.status.isin(NOT_A_VACUUM)]
    missed = vac[vac.status == "missed"]
    at_empty, at_listed = vac[vac.empty_flux], vac[~vac.empty_flux]
    missed_empty = int((at_empty.status == "missed").sum())
    missed_listed = int((at_listed.status == "missed").sum())

    # published vacua at these fluxes: calibration and the search's own recall
    groups = pilot.published_vacua(table, roots)
    published_count = np.array([Counter(groups.rep).get(f, 0) for f in frames])
    calibration = TUPLES / n * float((weight * published_count).sum())
    reachable = groups[~groups.unpolished & ~groups.below_cut]
    found = int(reachable.found.sum())
    recall = found / len(reachable) if len(reachable) else float("nan")

    late = int((vac.first_start >= LATE).sum())
    late_share = late / len(vac) if len(vac) else 0.0
    lower_bound = late_share > 0.05 or not recall >= 0.95

    primary = estimate(vac, ["missed"], weight, n)
    unweighted = estimate(vac, ["missed"], np.ones(n), n)
    generous = estimate(vac, ["missed", "ambiguous"], weight, n)
    below = primary[2] < MATERIAL
    corrected = [DEDUPLICATED + v for v in primary]
    if below and not lower_bound:
        verdict = "the scan's recall is high; misses don't change the count materially."
    else:
        verdict = (f"corrected net count {corrected[0]:,.0f} distinct SUSY vacua"
                   f" (95% interval {corrected[1]:,.0f} to {corrected[2]:,.0f})"
                   + (", a LOWER BOUND." if lower_bound else "."))

    per_flux = stats.assign(
        orbit_weight=weight, empty_flux=empty, published_vacua=published_count,
        proved_vacua=np.bincount(vac.flux_index, minlength=n),
        missed=np.bincount(missed.flux_index, minlength=n))
    per_flux.to_parquet(out / "fluxes.parquet", index=False)

    examples = missed.sort_values(["flux_index", "first_start"])
    if len(examples) > 10:  # spread over the sample
        examples = examples.iloc[np.unique(np.linspace(0, len(examples) - 1, 10).round()
                                           .astype(int))]
    examples.to_csv(out / "miss_examples.csv", index=False, lineterminator="\n")

    def triple(values):
        return f"{values[0]:,.0f}  (95% interval {values[1]:,.0f} to {values[2]:,.0f})"

    lines = ["A4 version 2: vacua at fluxes where the scan published nothing",
             "=" * 62, "", f"VERDICT: {verdict}", "",
             "1. Sample", "-" * 9,
             f"  {n:,} tuples, uniform over the scan's {TUPLES:,} (seed {SAMPLE_SEED});"
             f" {STARTS} starts each (seed {START_SEED})",
             f"  with a published SUSY row under the tuple itself: {int(sum(tuple(f) in susy_tuples for f in sample.tolist()))}",
             f"  with a published SUSY row anywhere in its Z4 orbit: {int((~empty).sum())}",
             f"  with any published row in its orbit (SUSY or not): {sum(f in any_orbits for f in frames)}",
             f"  empty (no published SUSY row in the orbit): {int(empty.sum()):,}", ""]

    counts = pd.DataFrame({
        "empty fluxes": at_empty.status.value_counts(),
        "fluxes with rows": at_listed.status.value_counts(),
    }).reindex(STATUSES).fillna(0).astype(int)
    lines += ["2. Proved vacua", "-" * 15,
              f"  {len(vac)} proved SUSY vacua in the scan's filter region, at"
              f" {vac.flux_index.nunique()} of the fluxes", "",
              counts.to_string(), "",
              "3. Outcomes (a) and (b)", "-" * 23,
              "  (a) missed at empty fluxes, as a fraction of all proved vacua:",
              f"      {fraction(missed_empty, len(vac))}",
              f"      ambiguous at empty fluxes: {int((at_empty.status == 'ambiguous').sum())}",
              "  (b) missed at fluxes with published rows, as a fraction of the vacua there:",
              f"      {fraction(missed_listed, len(at_listed))}", "",
              "4. (c) Implied number of missed SUSY vacua, dataset-wide", "-" * 56,
              f"  counted once per Z4 orbit (pre-registered):  {triple(primary)}",
              f"  per tuple, unweighted:                       {triple(unweighted)}",
              f"  with ambiguous vacua counted as misses:      {triple(generous)}",
              f"  threshold for 'material': {MATERIAL:,.0f} (5% of {DEDUPLICATED:,})", "",
              "5. (d) Net count of distinct SUSY vacua", "-" * 39,
              f"  published rows                    {PUBLISHED:>9,}",
              f"  deduplicated (Task 5)             {DEDUPLICATED:>9,}",
              f"  plus estimated misses             {primary[0]:>9,.0f}"
              f"   (95% interval {primary[1]:,.0f} to {primary[2]:,.0f})",
              f"  net count                         {corrected[0]:>9,.0f}"
              f"   (95% interval {corrected[1]:,.0f} to {corrected[2]:,.0f})", "",
              "6. Check against the published list", "-" * 35,
              f"  published vacua at the sampled fluxes (after Task 5's merging): {len(groups)}",
              f"  scaled the same way as (c): {calibration:,.0f}  (should be near {DEDUPLICATED:,})",
              f"  found by the {STARTS} starts, of those polished and inside the region:"
              f" {fraction(found, len(reachable))}", ""]

    bins = [0, 50, 100, 150, 200, LATE, STARTS]
    spread = np.histogram(vac.first_start, bins=bins)[0]
    lines += ["7. Saturation", "-" * 13,
              "  start at which each proved vacuum was first found (all in roots.parquet):",
              *[f"    starts {a + 1:3d}-{b:3d}: {k}" for a, b, k in zip(bins, bins[1:], spread)],
              f"  first found in starts {LATE + 1}-{STARTS}: {late} of {len(vac)} = {100 * late_share:.1f}%"
              f"   (flag above 5%)",
              f"  search recall of published vacua: {100 * recall:.1f}%   (flag below 95%)",
              ("  VERDICT: counts of vacua and misses are LOWER BOUNDS." if lower_bound else
               "  VERDICT: not flagged. Multistart still never proves completeness."), ""]

    seconds = stats.seconds
    wall = stats.groupby("batch").batch_wall_seconds.first().sum()
    unproved = int(stats.unproved.sum())
    lines += ["8. Roots and run time", "-" * 21,
              f"  Newton runs {n * STARTS:,}; converged {int(stats.converged.sum()):,},"
              f" left region {int(stats.left_region.sum()):,}, diverged {int(stats.diverged.sum()):,},",
              f"  singular {int(stats.singular.sum()):,}, out of steps {int(stats.max_steps.sum()):,}",
              f"  distinct roots {int(stats.distinct_roots.sum()):,}; proved {len(roots):,};"
              f" proved but outside the region {int((roots.status == 'outside region').sum()):,}",
              f"  not proved, so not counted: {unproved:,} roots at"
              f" {int((stats.unproved > 0).sum()):,} fluxes",
              f"  run time {wall / 3600:.1f} h on {WORKERS} workers; CPU per flux: median"
              f" {seconds.median():.1f} s, max {seconds.max():.0f} s", "",
              "9. Verdict", "-" * 10,
              f"  95% upper bound of (c): {primary[2]:,.0f}, "
              f"{'below' if below else 'NOT below'} the threshold {MATERIAL:,.0f}.",
              f"  {verdict}"]
    if (generous[2] < MATERIAL) != below:
        lines.append("  Counting the ambiguous vacua as misses would change this: their upper"
                     f" bound is {generous[2]:,.0f}.")
    lines += ["", "10. Deviations from PREREG.md", "-" * 29, "  none", "",
              "  Notes, not deviations: the search was interrupted and resumed from completed",
              "  batches (same seeds; an unfinished batch was recomputed). Times in section 8",
              "  are wall-clock and include the machine sleeping: the 16 fluxes over 300 s are",
              "  all in batches 13 and 25 (numbered from 0)."]
    text = "\n".join(lines) + "\n"
    (out / "report.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    {"search": search, "report": report}[sys.argv[1]](sample_fluxes(), OUT)
