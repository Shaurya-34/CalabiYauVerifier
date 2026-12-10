"""Experiment 1, Stage 2: the power check, then the cost of every arm.

Run from the repository root:
    python -m experiments.exp1.pilot
Writes results/exp1/pilot_endpoints.parquet, pilot_fluxes.csv,
pilot_timing.csv and pilot_report.txt.
"""
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from verifier import WORKERS
from verifier import equations as eq
from verifier.ladder import _newton
from verifier.m3_report import wilson
from verifier.model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES
from verifier.task2_screen import screen
from verifier.task3_two_objectives import _rounded

from . import arms

OUT = RESULTS / "exp1"
FLUXES = 2000
STARTS = 10
TIMED = 64  # flux choices used for timing
NEWTON_TIMED = 100
LOOSE = max(arms.THRESHOLDS)
DATASET = {"tuples": 30_770_178, "susy": 82_224, "loophole": 64}  # PREREG.md


def _warm_up():
    """Build the expressions before anything is timed (seconds per process)."""
    for name in ("V", "dV", "DW", "dDW"):
        eq._function(name)


def _pool():
    return ProcessPoolExecutor(WORKERS, initializer=_warm_up)


def _pilot_task(item):
    """The scan's setup on one flux choice."""
    index, fluxes = item
    f = [int(v) for v in fluxes]
    began = time.perf_counter()
    records, seen = [], set()
    for k, x0 in enumerate(arms.start_points(index, STARTS)):
        run = arms.slsqp(arms.Objective.for_arm("V", f), x0)
        x = run.pop("x")
        point = x.tolist()
        V = arms.value_V(point, f)
        accepted = bool(run["success"]
                        and (np.abs(arms.gradient_V(point, f)) <= arms.GRAD_LIMIT).all())
        duplicate = False
        if accepted:
            key = _rounded([V, *x])
            duplicate = key in seen
            seen.add(key)
        with np.errstate(all="ignore"):
            expK = float(eq.expK(x))
        records.append({"flux": index, "start": k, **dict(zip(FLUX_NAMES, f)),
                        **dict(zip(X_NAMES, point)), "V": V, "F2": arms.value_F2(point, f),
                        "expK": expK, "accepted": accepted, "duplicate": duplicate, **run})
    return records, {"flux": index, **dict(zip(FLUX_NAMES, f)),
                     "seconds": time.perf_counter() - began}


def _timing_task(item):
    """Run time and evaluations of every arm on one flux choice. No outcomes."""
    index, fluxes = item
    out = {"flux": index}
    starts = arms.start_points(index, arms.LEVELS[2] // arms.RESTART_CAP)
    for which in ("V", "F"):
        began, used, capped = time.perf_counter(), 0, 0
        for k, x0 in enumerate(starts):
            run = arms.slsqp(arms.Objective.for_arm(which, fluxes, arms.RESTART_CAP), x0)
            used += run["n_value"] + run["n_gradient"]
            capped += run["capped"]
            budget = (k + 1) * arms.RESTART_CAP
            if budget in arms.LEVELS:
                out[f"slsqp {which} seconds {budget}"] = time.perf_counter() - began
                out[f"slsqp {which} evals {budget}"] = used
        out[f"slsqp {which} capped"] = capped / len(starts)
        seed = np.random.default_rng([arms.SEEDS["cma"], index]).integers(1, 2**31)
        for r in arms.cma_es(arms.Objective.for_arm(which, fluxes), starts[0], seed, arms.LEVELS):
            out[f"cma {which} seconds {r['budget']}"] = r["seconds"]
            out[f"cma {which} evals {r['budget']}"] = r["n_value"]

    began = time.perf_counter()
    x = arms.baseline_points(index, arms.LEVELS[-1])
    passed, keep = 0, []
    for k in range(0, len(x), 20_000):
        part = x[k : k + 20_000]
        with np.errstate(all="ignore"):
            V = eq.V(part.T, [int(v) for v in fluxes])
            eq.F_susy(part.T, [int(v) for v in fluxes])
        hit = arms.in_region(part) & (V < LOOSE)
        passed += int(hit.sum())
        keep += part[hit][:2].tolist()
    out["baseline seconds 100000"] = time.perf_counter() - began
    out["baseline pass share"] = passed / len(x)
    return out, [(point, [int(v) for v in fluxes]) for point in keep[:2]]


def _newton_task(item):
    point, fluxes = item
    began = time.perf_counter()
    _newton(point, fluxes)
    return time.perf_counter() - began


def share(k, n):
    low, high = wilson(k, n)
    return f"{k:5d} of {n}  {k / n:7.2%}  [{low:.2%}, {high:.2%}]"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fluxes = arms.sample_fluxes(FLUXES)
    work = [(i, fluxes[i].tolist()) for i in range(FLUXES)]

    began = time.time()
    endpoints, per_flux = [], []
    with _pool() as pool:
        for records, flux in pool.map(_pilot_task, work, chunksize=4):
            endpoints += records
            per_flux.append(flux)
    elapsed = time.time() - began
    e = pd.DataFrame(endpoints)
    inside = arms.in_region(e[X_NAMES].to_numpy())
    e["susy"] = e.accepted & ~e.duplicate & inside & (e.V < SUSY_CUT)
    e["loophole"] = e.susy & arms.is_loophole(e.expK, e.F2)
    e["flagged"] = False
    if e.susy.any():
        s = screen(e.loc[e.susy, X_NAMES].to_numpy(), e.loc[e.susy, FLUX_NAMES].to_numpy())
        e.loc[e.susy, "flagged"] = s.flagged.to_numpy()
    e["passes_screen"] = e.susy & ~e.flagged
    e.to_parquet(OUT / "pilot_endpoints.parquet", index=False)

    table = pd.DataFrame(per_flux).set_index("flux")
    grouped = e.groupby("flux")
    table["scan_accepted"] = grouped.apply(lambda g: bool((g.accepted & ~g.duplicate).any()),
                                           include_groups=False)
    for name in ("susy", "loophole", "flagged", "passes_screen"):
        table[name] = grouped[name].any()
    table.reset_index().to_csv(OUT / "pilot_fluxes.csv", index=False, lineterminator="\n")
    print(f"power check done in {elapsed:.0f} s", flush=True)

    # what Stage 3's V test (no solver condition) would accept, by level
    e["v_pass"] = inside & (e.V < SUSY_CUT)
    stage3 = {100: int(e[e.start == 0].groupby("flux").v_pass.any().sum()),
              1000: int(e.groupby("flux").v_pass.any().sum())}
    loose_per_restart = float((inside & (e.V < LOOSE)).mean())

    with _pool() as pool:
        timed = list(pool.map(_timing_task, work[:TIMED]))
    timing = pd.DataFrame([t for t, _ in timed])
    timing.to_csv(OUT / "pilot_timing.csv", index=False, lineterminator="\n")
    optimiser_points = e[inside & (e.V < LOOSE)]
    optimiser_points = optimiser_points.sample(min(NEWTON_TIMED, len(optimiser_points)),
                                               random_state=0)
    newton_items = [(r[X_NAMES].tolist(), [int(v) for v in r[FLUX_NAMES]])
                    for _, r in optimiser_points.iterrows()]
    baseline_items = [item for _, items in timed for item in items][:NEWTON_TIMED]
    with _pool() as pool:
        newton_optimiser = list(pool.map(_newton_task, newton_items))
        newton_baseline = list(pool.map(_newton_task, baseline_items))

    n = FLUXES
    lines = ["Experiment 1, Stage 2: power check", "=" * 34, "",
             f"{n:,} flux choices drawn uniformly (seed 10), the scan's setup: SLSQP on |V|,",
             "10 starts, scan acceptance. Definitions in experiments/exp1/PREREG.md.", "",
             "Flux choices with at least one ... (95% Wilson interval)"]
    for name, column in (("scan-accepted endpoint", "scan_accepted"),
                         ("accepted SUSY endpoint", "susy"),
                         ("loophole endpoint", "loophole"),
                         ("screen-flagged SUSY endpoint", "flagged"),
                         ("SUSY endpoint passing the screen", "passes_screen")):
        lines.append(f"  {name:34s} {share(int(table[column].sum()), n)}")
    lines += ["",
              f"Endpoints: {len(e):,} runs, {int((e.accepted & ~e.duplicate).sum()):,} scan-accepted,"
              f" {int(e.susy.sum())} SUSY, {int(e.loophole.sum())} loophole,"
              f" {int(e.flagged.sum())} flagged.",
              f"Wall-clock per flux choice: {table.seconds.mean():.2f} s on one worker"
              f" (median {table.seconds.median():.2f}); {elapsed / n:.3f} s with {WORKERS} workers"
              f" ({elapsed:.0f} s in total).",
              f"Evaluations per uncapped restart: median {(e.n_value + e.n_gradient).median():.0f},"
              f" {((e.n_value + e.n_gradient) > arms.RESTART_CAP).mean():.1%} above Stage 3's cap"
              f" of {arms.RESTART_CAP}.", "",
              "The existing dataset, for comparison (the scan itself, all flux tuples):",
              f"  tuples with a SUSY row      {DATASET['susy'] / DATASET['tuples']:.4%}",
              f"  tuples with a loophole row  {DATASET['loophole'] / DATASET['tuples']:.5%}", "",
              "Flux choices with an endpoint passing Stage 3's V test at 10^-4.5",
              f"  S = 1e2  {share(stage3[100], n)}",
              f"  S = 1e3  {share(stage3[1000], n)}  (uncapped restarts)", "",
              f"Cost per flux choice, one worker, mean of {TIMED} flux choices (seconds)"]
    cost = pd.DataFrame(index=[f"S = {s:.0e}" for s in arms.LEVELS])
    used = pd.DataFrame(index=cost.index)
    for optimiser in ("slsqp", "cma"):
        for which in ("V", "F"):
            seconds, evals = [], []
            for level in arms.LEVELS:
                if optimiser == "slsqp" and level == arms.LEVELS[-1]:  # not run: 10 x 1e4
                    seconds.append(10 * seconds[-1])
                    evals.append(10 * evals[-1])
                else:
                    seconds.append(timing[f"{optimiser} {which} seconds {level}"].mean())
                    evals.append(timing[f"{optimiser} {which} evals {level}"].mean())
            cost[f"{optimiser} {which}"] = seconds
            used[f"{optimiser} {which}"] = evals
    cost["baseline"] = [timing["baseline seconds 100000"].mean() * s / 1e5 for s in arms.LEVELS]
    lines += [cost.to_string(float_format=lambda v: f"{v:.3g}"),
              "  (SLSQP at 1e5 is 10 x the measured 1e4)", "",
              "Evaluations actually used per flux choice (mean)",
              used.to_string(float_format=lambda v: f"{v:,.0f}"),
              f"  SLSQP restarts stopped by the cap: V {timing['slsqp V capped'].mean():.1%},"
              f" F {timing['slsqp F capped'].mean():.1%}", ""]
    pass_share = timing["baseline pass share"].mean()
    newton_s = float(np.mean(newton_optimiser))
    lines += ["Ground truth (50-digit Newton on every accepted endpoint)",
              f"  {newton_s:.2f} s per endpoint ({len(newton_optimiser)} timed);"
              f" {loose_per_restart:.3%} of restarts pass the loosest V test",
              f"  baseline: {pass_share:.2%} of {TIMED * arms.LEVELS[-1]:,} random points pass the"
              " loosest V test", ""]
    lines += sizing(cost, stage3, int(table.loophole.sum()), loose_per_restart * newton_s)
    cma_used = used[["cma V", "cma F"]].iloc[-1]
    lines += ["Problems found in the pre-registered design (PREREG.md is left unchanged)",
              "1. The SLSQP curve is flat by construction. S only adds restarts, each",
              "   restart is an independent copy of the same 100-evaluation run, and every",
              "   endpoint counts, so the expected false-pass rate is the same at every S.",
              "   The primary statistic would come out near 0 whatever the truth is.",
              "   Proposed change: at strength S each flux choice gives ONE endpoint per",
              "   arm, the lowest-objective one with Im Z >= 1 among its S / 100 restarts.",
              f"2. One CMA-ES run stops by its own rules, after {cma_used['cma V']:,.0f} (V) and"
              f" {cma_used['cma F']:,.0f} (F) evaluations",
              "   on average, so its curve cannot change much above S = 1e4.",
              "   Proposed change: restart it until S is used, keep the best point.",
              "3. The baseline accepts nothing, so it has no false-pass rate to plot.",
              "   Proposed change: report it as 0 accepted, without a band.",
              f"4. The 100-evaluation cap stops {timing['slsqp V capped'].mean():.0%} of V restarts"
              f" and {timing['slsqp F capped'].mean():.0%} of F restarts before",
              "   they finish. It is kept as registered, but it handicaps the F arm more.", ""]
    text = "\n".join(lines) + "\n"
    (OUT / "pilot_report.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def sizing(cost, stage3, loophole_found, newton_per_restart):
    """Run time per strength level, the N the registered rule asks for, and what
    reduced designs can detect."""
    # all arms for one flux choice, run up to a level (levels are nested), plus
    # Newton on the endpoints of the two SLSQP arms
    restarts = np.array(arms.LEVELS) / arms.RESTART_CAP
    seconds = cost.sum(axis=1) + 2 * restarts * newton_per_restart
    # the same if CMA-ES is restarted until it has used the whole budget
    cma_columns = cost[["cma V", "cma F"]]
    full = (seconds - cma_columns.sum(axis=1)
            + cma_columns.iloc[1].sum() / arms.LEVELS[1] * np.array(arms.LEVELS))
    p_data = DATASET["loophole"] / DATASET["tuples"]
    needed = math.ceil(30 / p_data)
    at_least = math.ceil(30 / wilson(loophole_found, FLUXES)[1])
    hours = pd.DataFrame({f"N = {N:,}": N * seconds / WORKERS / 3600
                          for N in (20_000, 100_000)})

    def detectable(N, levels):
        """Slope difference per decade found with 80% power (rough: flux choices
        with an accepted endpoint as independent trials at a false-pass rate of
        25%, no help from pairing or nesting)."""
        x = np.log10(levels)
        weight = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
        count = N * np.array([stage3[100 if s == 100 else 1000] / FLUXES for s in levels])
        return 2.8 * math.sqrt(2 * (weight**2 * 0.25 * 0.75 / count).sum())

    lines = ["Sizing", "------",
             "N for 30 expected flux choices with a loophole endpoint:",
             f"  pilot: {loophole_found} found in {FLUXES:,}, so only N >= {at_least:,} can be said",
             f"  dataset rate ({DATASET['loophole']} in {DATASET['tuples']:,}):  N = {needed:,}",
             f"  at that N, all arms up to S = 1e3 alone would take"
             f" {needed * seconds.iloc[1] / WORKERS / 3600:,.0f} hours.",
             "  The target cannot be met with uniform sampling.", "",
             f"Hours for all arms with {WORKERS} workers, running up to each level",
             hours.to_string(float_format=lambda v: f"{v:.1f}"), "",
             "Reduced designs",
             "  design                    hours  hours with  flux choices with     expected loophole  smallest slope",
             "                                    change 2   an accepted endpoint  flux choices       gap detectable"]
    for name, N, top in (("A: N = 100,000, S <= 1e4", 100_000, 2),
                         ("B: N = 20,000, S <= 1e5 ", 20_000, 3),
                         ("C: N = 20,000, S <= 1e4 ", 20_000, 2)):
        levels = arms.LEVELS[: top + 1]
        lines.append(f"  {name}  {N * seconds.iloc[top] / WORKERS / 3600:5.1f}"
                     f"  {N * full.iloc[top] / WORKERS / 3600:7.1f}"
                     f"      about {N * stage3[1000] / FLUXES:4.0f}            "
                     f"{N * p_data:.2f}               "
                     f"{100 * detectable(N, levels):.0f} points per decade")
    lines.append("")
    return lines


if __name__ == "__main__":
    main()
