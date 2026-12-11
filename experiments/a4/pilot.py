"""A4, Stage 3: the pre-registered pilot (PREREG.md).

    python -m experiments.a4.pilot search    # Newton from every start, then proofs
    python -m experiments.a4.pilot report    # matching, rule-outs, outputs

search writes results/a4/search.parquet and search_fluxes.csv; report writes
roots.parquet, per_flux.csv, miss_examples.csv and report.txt.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import flint
import mpmath as mp
import numpy as np
import pandas as pd

from verifier import WORKERS, dedup
from verifier import equations as eq
from verifier.krawczyk import prove
from verifier.m2_newton import POSITIVE
from verifier.m3_krawczyk import region_failures
from verifier.m3_report import wilson
from verifier.model import FLUX_NAMES, RESULTS, ROOT, SUSY_CUT, X_NAMES, load_dataset

from . import vacua

OUT = RESULTS / "a4"
CHUNK = 100  # starts per task
LATE = 1500  # starts from this position on are "the last 500"
LOWER_BOUND = 0.05
KILL_FRACTION = 0.10
BOOTSTRAP, BOOTSTRAP_SEED = 2000, 32
HOLDS = "all hold"


def sampled_fluxes(data):
    return vacua.flux_sample(data[FLUX_NAMES].to_numpy())


# ---------------------------------------------------------------- search

def _search(item):
    index, fluxes, first, starts = item
    began = time.perf_counter()
    found, ends = vacua.multistart(
        lambda x: eq.F_susy(x, fluxes, "mpmath"),
        lambda x: eq.J_susy(x, fluxes, "mpmath"),
        starts, positive=POSITIVE)
    return index, [(first + k, x) for k, x in found], ends, time.perf_counter() - began


def prove_root(item):
    """Krawczyk proof and side conditions for one distinct root."""
    index, fluxes, root = item
    began = time.perf_counter()
    centre = root["x"]
    with mp.workdps(eq.MP_DPS):
        result = prove(
            lambda v, bits: eq.F_susy(v, fluxes, "arb", bits),
            lambda v, bits: eq.J_susy(v, fluxes, "arb", bits),
            centre, eq.J_susy(centre, fluxes, "mpmath"))
        point = ";".join(mp.nstr(v, 50) for v in centre)
    record = {"flux_index": index, "first_start": root["first"], "hits": root["hits"],
              "point_50_digits": point, "proved": result["verdict"] == "proved",
              "proof_radius": result.get("radius"), "proof_bits": result.get("bits"),
              "side_conditions": ""}
    if record["proved"]:
        failures = region_failures(result["X"], result["bits"])
        with flint.ctx.workprec(result["bits"]):
            if not result["X"][1] >= flint.arb("1e-5"):
                failures.append("taui>=1e-5 violated or not decided")
        record["side_conditions"] = "; ".join(failures) or HOLDS
    record["seconds"] = time.perf_counter() - began
    return record


def search():
    sample = sampled_fluxes(load_dataset())
    fluxes = [[int(v) for v in f] for f in sample]
    work = []
    for i, f in enumerate(fluxes):
        starts = vacua.start_points(i)
        work += [(i, f, k, starts[k : k + CHUNK]) for k in range(0, len(starts), CHUNK)]
    found = [[] for _ in fluxes]
    ends = [{} for _ in fluxes]
    seconds = np.zeros(len(fluxes))
    began = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        for done, (i, part, part_ends, took) in enumerate(pool.map(_search, work), 1):
            found[i] += part
            seconds[i] += took
            for key, n in part_ends.items():
                ends[i][key] = ends[i].get(key, 0) + n
            if done % 100 == 0:
                print(f"newton {done}/{len(work)} chunks, "
                      f"{(time.perf_counter() - began) / 60:.1f} min", flush=True)
        roots = [vacua.distinct_roots(f) for f in found]
        proofs = [(i, fluxes[i], r) for i in range(len(fluxes)) for r in roots[i]]
        print(f"{len(proofs)} distinct roots to prove", flush=True)
        records = []
        for done, record in enumerate(pool.map(prove_root, proofs), 1):
            records.append(record)
            if done % 200 == 0:
                print(f"proved {done}/{len(proofs)}", flush=True)
    wall = time.perf_counter() - began
    records = pd.DataFrame(records)
    OUT.mkdir(exist_ok=True)
    records.to_parquet(OUT / "search.parquet", index=False)
    proof_seconds = records.groupby("flux_index").seconds.sum()
    pd.DataFrame([
        {"flux_index": i, **dict(zip(FLUX_NAMES, f)),
         "converged": ends[i].get("converged", 0), "diverged": ends[i].get("diverged", 0),
         "left_region": ends[i].get("left region", 0), "singular": ends[i].get("singular", 0),
         "max_steps": ends[i].get("max steps", 0), "distinct_roots": len(roots[i]),
         "newton_seconds": seconds[i], "proof_seconds": proof_seconds.get(i, 0.0),
         "wall_seconds_whole_run": wall}
        for i, f in enumerate(fluxes)
    ]).to_csv(OUT / "search_fluxes.csv", index=False, lineterminator="\n")
    print(f"search done in {wall / 60:.1f} min")


# ---------------------------------------------------------------- report

def published(data, sample):
    """The published rows of the sampled fluxes' Z4 orbits, SUSY rows polished."""
    fluxes = data[FLUX_NAMES].to_numpy()
    frame_flux, rotated = dedup.canonical_frame(fluxes)
    wanted = {tuple(f) for f in dedup.canonical_frame(sample)[0].tolist()}
    keep = np.flatnonzero(np.fromiter(
        (tuple(f) in wanted for f in frame_flux.tolist()), bool, len(fluxes)))
    stored = data[X_NAMES].to_numpy()[keep]
    V = data.FunctionValue.to_numpy()[keep]
    susy = V < SUSY_CUT
    polish = pd.read_parquet(RESULTS / "task5_polish.parquet").set_index("row")
    points = stored.copy()
    points[susy] = polish.loc[keep[susy], X_NAMES].to_numpy()
    unpolished = np.zeros(len(keep), bool)
    unpolished[susy] = polish.loc[keep[susy], "status"].to_numpy() != "converged"
    return {"row": keep, "flux": fluxes[keep], "frame_flux": frame_flux[keep],
            "frame_point": dedup.to_frame(points, rotated[keep]), "susy": susy,
            "unpolished": unpolished, "V": V, "stored": stored, "point": points}


def two_digits(x):
    """The key of the scan's own within-flux duplicate removal."""
    return tuple(f"{v:.1e}" for v in x)


def examine(proved, sample, table):
    """One record per proved root: match, rule-outs, symmetry class, status."""
    classes = {}  # representative flux -> [(framed point, class id)]
    count = 0
    out = []
    for r in proved.itertuples():
        flux = [int(v) for v in sample[r.flux_index]]
        x = np.array([float(v) for v in r.point_50_digits.split(";")])
        rep, framed = vacua.z4_frame(flux, x)
        seen = classes.setdefault(rep, [])
        for point, label in seen:
            if np.all(np.abs(framed - point) <= 1e-8 * np.maximum(1, np.abs(point))):
                symmetry_class, first = label, False
                break
        else:
            symmetry_class, first = count, True
            seen.append((framed, count))
            count += 1
        found = vacua.match(flux, x, table)
        in_region = r.side_conditions == HOLDS
        record = {"flux_index": r.flux_index, **dict(zip(FLUX_NAMES, flux)),
                  **dict(zip(X_NAMES, x)), "point_50_digits": r.point_50_digits,
                  "proof_radius": r.proof_radius, "proof_bits": int(r.proof_bits),
                  "side_conditions": r.side_conditions, "first_start": r.first_start,
                  "hits": r.hits, "symmetry_class": symmetry_class,
                  "in_start_box": bool(
                      all(abs(x[k]) <= 2 for k in (0, 2, 4)) and 0.1 <= x[1] <= 2
                      and 1 <= x[3] <= 2 and 1 <= x[5] <= 2),
                  **found}
        if not in_region:
            status, hessian = "outside region", (None, np.nan, np.nan)
        else:
            hessian = vacua.hessian_cut(x, flux)
            status = vacua.classify(found, hessian[0]) if first else "same vacuum as another root"
        record["hessian_pass"], record["hessian_min_eigenvalue"] = hessian[0], hessian[1]
        record["hessian_allowance"] = hessian[2]
        same_flux = (table["flux"] == np.array(flux)).all(axis=1)
        record["rounds_like_a_listed_row"] = two_digits(x) in {
            two_digits(p) for p in table["stored"][same_flux]}
        record["matched_row"] = (found["row_same"] if status == "listed"
                                 else found["row_symmetry"] if status == "symmetry image" else -1)
        record["D_K_matched"] = (found["D_K_same"] if status == "listed"
                                 else found["D_K_symmetry"] if status == "symmetry image"
                                 else np.nan)
        record["status"] = status
        out.append(record)
    return pd.DataFrame(out)


def published_vacua(table, roots):
    """The published SUSY vacua of these orbits, merged as in Task 5, and which
    of them the search found."""
    index = np.flatnonzero(table["susy"])
    orbit = dedup.orbit_ids(table["frame_flux"][index])
    label, _ = dedup.group(table["frame_point"][index], orbit, table["V"][index])
    hit_any = np.zeros(len(index), bool)
    hit_counted = np.zeros(len(index), bool)
    for r in roots.itertuples():
        flux = [getattr(r, f) for f in FLUX_NAMES]
        rep, framed = vacua.z4_frame(flux, [getattr(r, n) for n in X_NAMES])
        here = np.flatnonzero((table["frame_flux"][index] == np.array(rep)).all(axis=1))
        if len(here):
            near = here[vacua.distance(framed, table["frame_point"][index][here]) <= vacua.LISTED]
            hit_any[near] = True
            if r.status != "outside region":
                hit_counted[near] = True
    groups = []
    for kept in np.unique(label):
        members = label == kept
        k = index[kept]
        point = table["point"][k]
        groups.append({
            "rep": tuple(table["frame_flux"][k].tolist()), "rows": int(members.sum()),
            "found": bool(hit_counted[members].any()),
            "found_outside": bool(hit_any[members].any() and not hit_counted[members].any()),
            "unpolished": bool(table["unpolished"][index[members]].all()),
            "below_cut": bool(point[3] < 1 or point[5] < 1),
        })
    return pd.DataFrame(groups, columns=["rep", "rows", "found", "found_outside",
                                         "unpolished", "below_cut"])


def fraction_lines(name, vac, n_flux):
    """Missed fraction with both intervals, over the vacua in `vac`."""
    total = np.bincount(vac.flux_index, minlength=n_flux)
    missed = np.bincount(vac.flux_index[vac.status == "missed"], minlength=n_flux)
    n, k = int(total.sum()), int(missed.sum())
    if n == 0:
        return [f"  {name}: no vacua"], float("nan")
    draw = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n_flux, (BOOTSTRAP, n_flux))
    denominators = total[draw].sum(axis=1)
    ratios = missed[draw].sum(axis=1)[denominators > 0] / denominators[denominators > 0]
    low, high = wilson(k, n)
    b_low, b_high = np.percentile(ratios, [2.5, 97.5])
    return [f"  {name}: {k} missed of {n} proved vacua = {100 * k / n:.1f}%",
            f"      95% Wilson            [{100 * low:.1f}%, {100 * high:.1f}%]",
            f"      95% bootstrap (flux)  [{100 * b_low:.1f}%, {100 * b_high:.1f}%]"], k / n


def report():
    data = load_dataset()
    sample = sampled_fluxes(data)
    n_flux = len(sample)
    table = published(data, sample)
    searched = pd.read_parquet(OUT / "search.parquet")
    per_run = pd.read_csv(OUT / "search_fluxes.csv")
    assert (per_run[FLUX_NAMES].to_numpy() == sample).all()
    roots = examine(searched[searched.proved].reset_index(drop=True), sample, table)
    roots.to_parquet(OUT / "roots.parquet", index=False)

    vac = roots[~roots.status.isin(["outside region", "same vacuum as another root"])]
    apparent = vac[vac.status != "listed"]
    missed = vac[vac.status == "missed"]
    groups = published_vacua(table, roots)
    reps = [tuple(f) for f in dedup.canonical_frame(sample)[0].tolist()]
    task5 = pd.read_parquet(RESULTS / "task5_orbits.parquet")
    wanted = set(reps)
    task5 = task5[np.array([tuple(f) in wanted for f in
                            task5[[f"rep_{f}" for f in FLUX_NAMES]].to_numpy().tolist()])]

    # ---- per flux
    rows, used = [], set()
    for i, rep in enumerate(reps):
        here = vac[vac.flux_index == i]
        mine = (groups[np.array([g == rep for g in groups.rep], dtype=bool)]
                if rep not in used else groups.iloc[:0])
        used.add(rep)
        counts = here.status.value_counts()
        rows.append({
            "flux_index": i, **dict(zip(FLUX_NAMES, sample[i].tolist())),
            "published_susy_rows": int(mine.rows.sum()), "published_distinct": len(mine),
            "proved_vacua": len(here), "listed": int(counts.get("listed", 0)),
            "symmetry_image": int(counts.get("symmetry image", 0)),
            "fails_hessian": int(counts.get("fails Hessian cut", 0)),
            "ambiguous": int(counts.get("ambiguous", 0)), "missed": int(counts.get("missed", 0)),
            "distinct_plus_missed": len(mine) + int(counts.get("missed", 0)),
            "new_in_last_500": int((here.first_start >= LATE).sum()),
            "newton_seconds": per_run.newton_seconds[i], "proof_seconds": per_run.proof_seconds[i],
        })
    per_flux = pd.DataFrame(rows)
    per_flux.to_csv(OUT / "per_flux.csv", index=False, lineterminator="\n")

    # ---- examples: 10 misses from flux choices spread over the sample
    with_miss = np.sort(missed.flux_index.unique())
    spread = np.unique(np.linspace(0, len(with_miss) - 1, min(10, len(with_miss))).round())
    picked = missed[missed.flux_index.isin(with_miss[spread.astype(int)])]
    picked = picked.sort_values(["flux_index", "first_start"])
    examples = picked.groupby("flux_index").head(1)
    if len(examples) < 10:  # fewer than 10 flux choices have a miss
        extra = missed.drop(examples.index).sort_values(["first_start"])
        examples = pd.concat([examples, extra.head(10 - len(examples))])
    examples.to_csv(OUT / "miss_examples.csv", index=False, lineterminator="\n")

    # ---- report
    n = len(vac)
    main_lines, fraction = fraction_lines("all vacua in the scan's filter region", vac, n_flux)
    box_lines, _ = fraction_lines("restricted to the start box", vac[vac.in_start_box], n_flux)
    status = vac.status.value_counts()
    ambiguous = vac[vac.status == "ambiguous"]
    share_ambiguous = len(ambiguous) / len(apparent) if len(apparent) else 0.0
    beyond = int((vac.D_K_symmetry > vacua.NEAR).sum())
    late = int((vac.first_start >= LATE).sum())
    lower_bound = n > 0 and late / n > LOWER_BOUND
    kill_small = not fraction >= KILL_FRACTION
    kill_murky = share_ambiguous > 0.5

    def pct(k, total):
        return f"{100 * k / total:.1f}%" if total else "-"

    lines = ["A4: what the scan misses. Pilot report", "=" * 38, "",
             f"{n_flux} flux choices from the dataset (seed 30), {vacua.STARTS:,} Newton starts each.",
             "A vacuum here is a root of D_iW = 0 proved to exist and be unique in its box,",
             "inside the scan's filter region.", "",
             "1. Missed fraction", "-" * 18, *main_lines, *box_lines, "",
             f"  apparent misses (not listed under the same flux): {len(apparent)} of {n}"
             f" = {pct(len(apparent), n)}",
             f"  matching at 1e-2 instead (no SUSY row of the orbit within 1e-2): {beyond} of {n}"
             f" = {pct(beyond, n)}", "",
             "2. Rule-outs, applied in this order", "-" * 35,
             f"  proved vacua                                      {n:6d}",
             f"  listed (same flux, D_K <= 1e-3)                   {int(status.get('listed', 0)):6d}",
             f"  apparent misses                                   {len(apparent):6d}",
             f"    symmetry image of a listed row                  {int(status.get('symmetry image', 0)):6d}",
             f"    fails the Hessian cut                           {int(status.get('fails Hessian cut', 0)):6d}",
             f"    ambiguous                                       {len(ambiguous):6d}",
             f"      a SUSY row at 1e-3 < D_K <= 1e-2              {int((ambiguous.D_K_symmetry <= vacua.NEAR).sum()):6d}",
             f"      a non-SUSY row within 1e-2                    {int((ambiguous.D_K_nonsusy <= vacua.NEAR).sum()):6d}",
             f"      an unpolished SUSY row within 0.1             {int((ambiguous.D_K_unpolished <= vacua.UNPOLISHED_NEAR).sum()):6d}",
             "      (a vacuum can be in more than one of these three)",
             f"    missed                                          {len(missed):6d}", ""]
    if len(missed):
        lines += [f"  Every missed vacuum is inside the filter region by construction;"
                  f" {int(missed.in_start_box.sum())} of {len(missed)} are also",
                  "  inside the start box. Its V and gradient are zero, so it passes the scan's",
                  f"  gradient and V filters; all pass the Hessian cut. Not pre-registered:"
                  f" {int(missed.rounds_like_a_listed_row.sum())} round to the",
                  "  same 2 significant digits as a listed row of the same flux (the scan's own",
                  "  duplicate rule).", ""]
    else:
        lines += ["  No vacuum is missed, so there is nothing to rule out further and",
                  "  miss_examples.csv has only its header line.", ""]

    per = per_flux.missed.value_counts().sort_index()
    lines += ["3. Misses per flux choice", "-" * 25,
              "  missed vacua : flux choices",
              *[f"  {k:12d} : {v}" for k, v in per.items()],
              f"  flux choices with at least one proved vacuum: {int((per_flux.proved_vacua > 0).sum())};"
              f" with at least one miss: {len(with_miss)}", ""]

    singles = int((vac.hits == 1).sum())
    lines += ["4. Saturation", "-" * 13,
              f"  vacua first found by starts 1,501-2,000: {late} of {n} = {pct(late, n)}",
              f"  flux choices with at least one such: {int((per_flux.new_in_last_500 > 0).sum())}",
              f"  (not pre-registered) vacua hit by exactly one start of 2,000: {singles}",
              f"  Rule: more than {100 * LOWER_BOUND:.0f}% means lower bound.",
              ("  VERDICT: the counts of vacua and misses are LOWER BOUNDS." if lower_bound else
               "  VERDICT: below the threshold. The counts are not flagged as lower bounds, but"
               " multistart\n  never proves completeness."), ""]

    lost = groups[~groups.found]
    lines += ["5. Check on the search: published vacua at these fluxes", "-" * 55,
              f"  published SUSY rows in these Z4 orbits: {int(groups.rows.sum())}; distinct after"
              f" merging: {len(groups)}",
              f"  (Task 5's own table for the same orbits: {int(task5.distinct_after.sum())})",
              f"  found by the search as a proved vacuum: {int(groups.found.sum())} of {len(groups)}"
              f" = {pct(int(groups.found.sum()), len(groups))}",
              f"  not found: {len(lost)}",
              f"    matched only by a proved root outside the region: {int(lost.found_outside.sum())}",
              f"    of the others, never polished: {int((lost.unpolished & ~lost.found_outside).sum())}",
              f"    of the others, point below the cut Im Z >= 1: "
              f"{int((lost.below_cut & ~lost.unpolished & ~lost.found_outside).sum())}",
              f"    polished, in the region, and still not found: "
              f"{int((~lost.below_cut & ~lost.unpolished & ~lost.found_outside).sum())}", ""]

    total = per_flux.sum(numeric_only=True)
    busy = per_flux[(per_flux.published_susy_rows > 0) | (per_flux.proved_vacua > 0)]
    columns = ["flux_index", "published_susy_rows", "published_distinct", "proved_vacua",
               "listed", "ambiguous", "missed", "distinct_plus_missed"]
    lines += ["6. Net count on the sampled fluxes (with Task 5's merging)", "-" * 58,
              "                                      total   per flux",
              *[f"  {label:34s} {int(total[c]):7d}   {total[c] / n_flux:8.2f}" for label, c in (
                  ("published SUSY rows", "published_susy_rows"),
                  ("distinct published (after Task 5)", "published_distinct"),
                  ("missed vacua", "missed"),
                  ("distinct published + missed", "distinct_plus_missed"))],
              "",
              f"  Flux by flux (the {len(busy)} with anything; all 100 in per_flux.csv):", "",
              busy[columns].rename(columns={
                  "flux_index": "flux", "published_susy_rows": "rows",
                  "published_distinct": "distinct", "proved_vacua": "proved",
                  "distinct_plus_missed": "distinct+missed"}).to_string(index=False), ""]

    outside = roots[roots.status == "outside region"]
    unproved = int((~searched.proved).sum())
    lines += ["7. Roots", "-" * 8,
              f"  Newton runs: {n_flux * vacua.STARTS:,}; converged {int(per_run.converged.sum()):,},"
              f" left region {int(per_run.left_region.sum()):,}, diverged {int(per_run.diverged.sum()):,},",
              f"  singular {int(per_run.singular.sum()):,}, out of steps {int(per_run.max_steps.sum()):,}",
              f"  distinct roots: {len(searched):,}; proved {len(roots):,}; not proved {unproved:,}"
              " (not counted)",
              f"  proved but outside the region: {len(outside):,}",
              f"  two proved roots that are one vacuum by Z4:"
              f" {int((roots.status == 'same vacuum as another root').sum())}",
              "  proof box of a root: point_50_digits +- proof_radius * max(1, |coordinate|)", ""]

    seconds = per_run.newton_seconds + per_run.proof_seconds
    lines += ["8. Run time", "-" * 11,
              f"  whole search: {per_run.wall_seconds_whole_run[0] / 60:.1f} min on {WORKERS} workers",
              f"  CPU time per flux: median {seconds.median():.0f} s, mean {seconds.mean():.0f} s,"
              f" max {seconds.max():.0f} s  (each flux: per_flux.csv)", "",
              "9. Stage 2 checks", "-" * 17, "",
              (OUT / "check_a.txt").read_text(encoding="utf-8"),
              (OUT / "check_b.txt").read_text(encoding="utf-8"),
              (OUT / "check_b_zero.txt").read_text(encoding="utf-8"),
              "10. Kill criterion", "-" * 18,
              f"  missed fraction under 10%:           {'YES' if kill_small else 'no'}"
              f" ({100 * fraction:.1f}%)",
              f"  most apparent misses are ambiguous:  {'YES' if kill_murky else 'no'}"
              f" ({len(ambiguous)} of {len(apparent)} = {pct(len(ambiguous), len(apparent))})",
              f"  KILL CRITERION {'TRIGGERED' if kill_small or kill_murky else 'NOT triggered'}.", "",
              "  How much this can tell:",
              f"  - It rests on {n} vacua. The 95% Wilson interval reaches"
              f" {100 * wilson(len(missed), n)[1]:.0f}%, so the pilot does not",
              "    show that the true fraction is under 10%. With no misses, that needs at",
              "    least 35 vacua, about 600 flux choices at this rate.",
              "  - The sample holds only fluxes with at least one published solution (about",
              "    4% of the flux orbits scanned). A vacuum at a flux where the scan reported",
              "    nothing at all cannot show up here.", "",
              (ROOT / "experiments" / "a4" / "deviations.txt").read_text(encoding="utf-8")]
    text = "\n".join(lines).rstrip() + "\n"
    (OUT / "report.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    {"search": search, "report": report}[sys.argv[1]]()
