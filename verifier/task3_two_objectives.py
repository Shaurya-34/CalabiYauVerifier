"""Task 3: does minimising |V| land in loophole points more often than
minimising the unweighted F-terms?

The loophole: V = e^K G can be small because e^K is tiny while D_iW is not zero.
Both objectives get the same 50 flux tuples, the same start points and the same
optimiser settings; only the function minimised differs.
    A: |V|, as the scan.
    B: |F_susy|^2.
The optimiser setup is copied from utils/optimization_worker.py (nothing is
imported from there): 10 starts, real parts uniform in [-2, 2], imaginary parts
in [0.1, 2], SLSQP with tol=1e-5, imaginary parts >= 1e-5, accepted if the
solver reports success and every gradient component is at most 0.1, and
duplicates within a flux dropped after rounding to 2 significant digits.

Run from the repository root, after task1_dk:
    python -m verifier.task3_two_objectives
Writes results/twoobj_fluxes.csv, task3_runs.parquet, task3_ladder.parquet and
task3_summary.txt.
"""
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import WORKERS
from . import equations as eq
from .ladder import climb
from .m3_report import wilson
from .model import FLUX_NAMES, RESULTS, SUSY_CUT, X_NAMES, load_dataset

FLUX_SEED, START_SEED, BOOTSTRAP_SEED = 6, 7, 8
TUPLES = {"confirmed": 20, "loophole": 15, "uniform": 15}
STARTS = 10
HUGE = 1e200
GRAD_LIMIT = 0.1
BOOTSTRAPS = 2000
OBJECTIVES = {"A": "|V|", "B": "|F|^2"}
CONFIRMED = "proved, within delta"


def value_V(x, fluxes):
    return float(eq.V(x, fluxes))


def gradient_V(x, fluxes):
    return eq.grad_V(x, fluxes)


def value_F2(x, fluxes):
    F = eq.F_susy(x, fluxes)
    return float(F @ F)


def gradient_F2(x, fluxes):
    return 2 * eq.J_susy(x, fluxes).T @ eq.F_susy(x, fluxes)


FUNCTIONS = {"A": (value_V, gradient_V), "B": (value_F2, gradient_F2)}


def optimise(which, x0, fluxes):
    """One SLSQP run of objective "A" or "B". accepted: the scan's rule, except
    that a non-finite objective or gradient is never accepted."""
    value, gradient = FUNCTIONS[which]

    def objective(p):
        a = value(np.asarray(p, dtype=float), fluxes)
        return a if np.isfinite(a) else HUGE

    def jacobian(p):  # the scan returns zeros if any component is not finite
        # Contiguous on purpose: SciPy 1.17's SLSQP ignores strides, and
        # eq.grad_V returns a strided view (the real part of a complex array).
        g = np.ascontiguousarray(gradient(np.asarray(p, dtype=float), fluxes), dtype=float)
        return g if np.all(np.isfinite(g)) else np.zeros(6)

    constraints = [{"type": "ineq", "fun": lambda x, k=k: x[k] - 1e-5} for k in (1, 3, 5)]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        result = minimize(objective, x0, jac=jacobian, method="SLSQP",
                          constraints=constraints, tol=1e-5)
        x = np.asarray(result.x, dtype=float)
        g = np.asarray(gradient(x, fluxes), dtype=float)
        finite = bool(np.isfinite(g).all() and np.isfinite(value(x, fluxes)))
    accepted = bool(result.success and finite and np.all(np.abs(g) <= GRAD_LIMIT))
    return {"success": bool(result.success), "finite": finite, "accepted": accepted, "x": x}


def start_points(rng):
    x0 = np.empty((STARTS, 6))
    x0[:, ::2] = rng.uniform(-2, 2, (STARTS, 3))
    x0[:, 1::2] = rng.uniform(0.1, 2, (STARTS, 3))
    return x0


def _rounded(values, digits=2):
    """The scan's duplicate key: round to 2 significant digits."""
    values = np.asarray(values, dtype=float)
    out = values.copy()
    mask = (values != 0) & np.isfinite(values)
    factor = 10.0 ** (digits - 1 - np.floor(np.log10(np.abs(values[mask]))))
    out[mask] = np.round(values[mask] * factor) / factor
    return tuple(out.tolist())


def choose_fluxes(data):
    """20 tuples with a confirmed SUSY row, 15 with a loophole (F2 > 1) row, 15
    uniform over the dataset's distinct tuples; no tuple twice."""
    verdicts = pd.read_csv(RESULTS / "task1_verdicts.csv")
    flux = data[FLUX_NAMES].to_numpy()
    confirmed = verdicts.row[(verdicts.group == "random")
                             & (verdicts["verdict_dk_1e-3"] == CONFIRMED)]
    pools = {
        "confirmed": np.unique(flux[confirmed.to_numpy()], axis=0),
        "loophole": np.unique(flux[verdicts.row[verdicts.group == "suspect"].to_numpy()], axis=0),
        "uniform": np.unique(flux, axis=0),
    }
    rng = np.random.default_rng(FLUX_SEED)
    taken, records = set(), []
    for source, wanted in TUPLES.items():
        found = 0
        for i in rng.permutation(len(pools[source])):
            key = tuple(int(v) for v in pools[source][i])
            if key not in taken:
                taken.add(key)
                records.append({"tuple": len(records), "source": source,
                                **dict(zip(FLUX_NAMES, key))})
                found += 1
                if found == wanted:
                    break
    return pd.DataFrame(records)


def _tuple_task(item):
    index, fluxes, starts = item
    records = []
    for which in OBJECTIVES:
        seen = set()
        for k, x0 in enumerate(starts):
            began = time.perf_counter()
            run = optimise(which, x0, fluxes)
            seconds = time.perf_counter() - began
            x = run.pop("x")
            with np.errstate(all="ignore"):
                V, F2, ek = value_V(x, fluxes), value_F2(x, fluxes), float(eq.expK(x))
            duplicate = False
            if run["accepted"]:
                key = _rounded([V, *x])
                duplicate = key in seen
                seen.add(key)
            records.append({"tuple": index, "start": k, "objective": which, "seconds": seconds,
                            **run, "duplicate": duplicate, "V": V, "F2": F2, "expK": ek,
                            **dict(zip(X_NAMES, x))})
    return records


def _ladder_task(item):
    key, x0, fluxes = item
    began = time.perf_counter()
    record = climb(x0, fluxes, relative_box=False)
    return {**dict(zip(("tuple", "start", "objective"), key)),
            "ladder_seconds": time.perf_counter() - began, **record}


def expK_percentile(data, q=0.10):
    x = data[X_NAMES].to_numpy()
    values = np.concatenate([eq.expK(x[i : i + 100_000].T) for i in range(0, len(x), 100_000)])
    return float(np.quantile(values, q))


def main():
    data = load_dataset()
    tuples = choose_fluxes(data)
    tuples.to_csv(RESULTS / "twoobj_fluxes.csv", index=False, lineterminator="\n")
    rng = np.random.default_rng(START_SEED)
    work = [(int(t["tuple"]), [int(t[c]) for c in FLUX_NAMES], start_points(rng))
            for _, t in tuples.iterrows()]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = pd.DataFrame([r for records in pool.map(_tuple_task, work) for r in records])
    runs["lcs"] = (runs.Z1i >= 1) & (runs.Z2i >= 1)
    runs["endpoint"] = runs.accepted & ~runs.duplicate
    runs["susy_accepted"] = runs.endpoint & runs.lcs & (runs.V < SUSY_CUT)
    runs.to_parquet(RESULTS / "task3_runs.parquet", index=False)
    print(runs.groupby("objective")[["success", "accepted", "endpoint", "susy_accepted"]].sum(),
          flush=True)

    fluxes_of = {index: fluxes for index, fluxes, _ in work}
    items = [((int(r.tuple_), int(r.start), r.objective),
              [float(getattr(r, c)) for c in X_NAMES], fluxes_of[int(r.tuple_)])
             for r in runs[runs.susy_accepted].rename(columns={"tuple": "tuple_"}).itertuples()]
    records, began = [], time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for record in pool.map(_ladder_task, items):
            records.append(record)
            if len(records) % 50 == 0:
                print(f"{len(records)}/{len(items)} endpoints, {time.time() - began:.0f} s", flush=True)
    ladder = pd.DataFrame(records)
    ladder.to_parquet(RESULTS / "task3_ladder.parquet", index=False)
    summary(runs, ladder, expK_percentile(data))


def difference_interval(counts_a, counts_b):
    """A minus B in the pooled fraction hits/total, bootstrapping flux tuples.

    counts_x: array (tuples, 2) of (hits, total) for objective x."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    def gap(index):
        a, b = counts_a[index].sum(axis=0), counts_b[index].sum(axis=0)
        return a[0] / a[1] - b[0] / b[1] if a[1] and b[1] else np.nan

    n = len(counts_a)
    draws = np.array([gap(rng.integers(0, n, n)) for _ in range(BOOTSTRAPS)])
    low, high = np.nanquantile(draws, [0.025, 0.975])
    return gap(np.arange(n)), low, high


def summary(runs, ladder, cut):
    table = runs.merge(ladder, on=["tuple", "start", "objective"], how="left",
                       suffixes=("", "_ladder"))
    accepted = table[table.susy_accepted].copy()
    accepted["loophole"] = (accepted.expK < cut) & (accepted.F2 > 1)
    accepted["not confirmed"] = accepted.verdict_dk != CONFIRMED

    def share(k, n):
        if not n:
            return "-"
        low, high = wilson(k, n)
        return f"{k:4d}  {k / n:6.1%}  [{low:.1%}, {high:.1%}]"

    columns = {}
    for which, name in OBJECTIVES.items():
        r, a = runs[runs.objective == which], accepted[accepted.objective == which]
        n = len(a)
        v = a.verdict_dk
        columns[f"{which}: {name}"] = {
            "runs": f"{len(r):4d}",
            "solver success": f"{int(r.success.sum()):4d}",
            "endpoints (accepted, deduplicated)": f"{int(r.endpoint.sum()):4d}",
            "  of which Im Z >= 1": f"{int((r.endpoint & r.lcs).sum()):4d}",
            "SUSY-accepted (Im Z >= 1, V < 10^-4.5)": f"{n:4d}",
            "of the SUSY-accepted:": "",
            "  confirmed (D_K <= 1e-3)": share(int((v == CONFIRMED).sum()), n),
            "  proved, moved": share(int((v == "proved, moved").sum()), n),
            "  out of region": share(int((v == "out of region").sum()), n),
            "  runaway": share(int((v == "runaway").sum()), n),
            "  ruled out within 1e-3": share(int((v == "ruled out within delta").sum()), n),
            "  undecided": share(int((v == "undecided").sum()), n),
            "  loophole (e^K < p10 and |F|^2 > 1)": share(int(a.loophole.sum()), n),
            "median |F|^2": f"{a.F2.median():.3g}" if n else "-",
            "optimiser time, s": f"{r.seconds.sum():.0f}",
            "ladder time, s": f"{a.ladder_seconds.sum():.0f}" if n else "-",
        }
    lines = ["Task 3: does the V objective drive the optimiser into the loophole?", "",
             "Same 50 flux tuples (seed 6), same 10 start points each (seed 7), same SLSQP",
             "settings; only the minimised function differs. Wilson intervals treat endpoints",
             "as independent, which they are not quite: use the bootstrap lines for the",
             "comparison.", "",
             f"e^K 10th percentile over the whole dataset: {cut:.3g}", "",
             pd.DataFrame(columns).to_string(), ""]

    def counts(column, which, subset):
        a = subset[subset.objective == which]
        g = a.groupby("tuple")[column].agg(["sum", "count"])
        return g.reindex(range(len(runs["tuple"].unique())), fill_value=0).to_numpy(dtype=float)

    source = pd.read_csv(RESULTS / "twoobj_fluxes.csv").set_index("tuple").source
    subsets = {
        "All 50 flux tuples": list(source.index),
        "Without the 15 tuples chosen for having a loophole row (those favour finding it)":
            list(source.index[source != "loophole"]),
    }
    for title, ids in subsets.items():
        lines.append(title)
        for column in ("not confirmed", "loophole"):
            gap, low, high = difference_interval(counts(column, "A", accepted)[ids],
                                                 counts(column, "B", accepted)[ids])
            verdict = ("A is higher" if low > 0 else "B is higher" if high < 0
                       else "no difference detected")
            lines.append(f"  fraction of SUSY-accepted endpoints {column}, A minus B: {gap:+.1%}  "
                         f"[{low:+.1%}, {high:+.1%}] -> {verdict}")
    lines += ["", "By how the flux tuple was chosen (SUSY-accepted / confirmed / loophole)"]
    for name in TUPLES:
        part = accepted[accepted["tuple"].map(source) == name]
        cells = []
        for which in OBJECTIVES:
            a = part[part.objective == which]
            cells.append(f"{which} {len(a)} / {int((a.verdict_dk == CONFIRMED).sum())} / "
                         f"{int(a.loophole.sum())}")
        lines.append(f"  {name:10s} " + "    ".join(cells))
    text = "\n".join(lines) + "\n"
    print(text)
    (RESULTS / "task3_summary.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
