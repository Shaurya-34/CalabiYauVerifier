"""Re-prove 20 verdicts of the random group with the second implementation.

Run from the repository root, after m3_report:
    python -m verifier.check2.run
Writes results/check2_rows.csv, check2_verdicts.csv and check2_timings.csv.
Exit code 1 means some verdict disagrees with the first implementation.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from mpmath import iv

from .. import WORKERS
from . import krawczyk as kr
from .model import FLUX_NAMES, X_NAMES, load

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SEED = 2
DELTA = "1e-2"
KINDS = {  # verdict at delta = 1e-2 -> how many rows (None: all)
    "proved, within delta": 8,
    "ruled out within delta": None,
    "out of region": None,
    "proved, moved": 2,
}
BUDGET_SECONDS = 7200  # per row, for the 1e-2 box


def choose_rows():
    """The fixed rule: random-group rows by first-implementation verdict, in row
    order; where only some are wanted, drawn with one generator (seed 2)."""
    verdicts = pd.read_csv(RESULTS / "m3_verdicts.csv", keep_default_na=False)
    verdicts = verdicts[verdicts.group == "random"].sort_values("row")
    rng = np.random.default_rng(SEED)
    chosen = []
    for kind, count in KINDS.items():
        part = verdicts[verdicts[f"verdict_{DELTA}"] == kind]
        if count is not None:
            part = part.iloc[np.sort(rng.choice(len(part), count, replace=False))]
        chosen.append(part[["row", f"verdict_{DELTA}", f"reason_{DELTA}", "verdict_1e-3"]])
    out = pd.concat(chosen, ignore_index=True)
    out.columns = ["row", "verdict_first", "reason_first", "narrow_first"]  # narrow: at 1e-3
    return out


def load_rows(rows):
    """row -> (stored point, fluxes) straight from the dataset files."""
    folder = ROOT / "ext" / "FluxVacuaSearch" / "data" / "selected_solutions"
    data = pd.concat([pd.read_parquet(folder / f"part-0000{i}.parquet") for i in (0, 1)],
                     ignore_index=True)
    return {
        int(r): ([float(data[c][r]) for c in X_NAMES], [int(data[c][r]) for c in FLUX_NAMES])
        for r in rows
    }


def side_conditions(model, X):
    """Failed conditions on the box X, each "violated" or "not decided"."""
    iv.prec = kr.EXISTENCE_BITS
    g_tt, g11, g12, g22 = model.metric(X)
    checks = [  # name, quantity that must be > 0 (strict) or >= 0
        ("taui>0", X[1], True),
        ("Z1i>=1", X[3] - 1, False),
        ("Z2i>=1", X[5] - 1, False),
        ("g_tau>0", g_tt, True),
        ("Z metric minor 1 > 0", g11, True),
        ("Z metric determinant > 0", g11 * g22 - g12 * g12, True),
    ]
    failed = []
    for name, q, strict in checks:
        low, high = kr.lower(q), kr.upper(q)
        if kr.finite(q) and (low > 0 if strict else low >= 0):
            continue
        violated = kr.finite(q) and (high <= 0 if strict else high < 0)
        failed.append(f"{name} {'violated' if violated else 'not decided'}")
    return failed


def distance(X, stored):
    """Bounds on max_k |zero_k - stored_k| / max(1, |stored_k|), zero in X."""
    iv.prec = kr.EXISTENCE_BITS
    low, high = [], []
    for x, s in zip(X, stored):
        gap = x - iv.mpf(s)
        a, b = kr.lower(gap), kr.upper(gap)
        scale = max(1.0, abs(s))
        low.append((0 if a <= 0 <= b else min(abs(a), abs(b))) / scale)
        high.append(max(abs(a), abs(b)) / scale)
    return max(low), max(high)


def check_zero(centre, stored, fluxes):
    """Existence, side conditions and distance verdict for one 50-digit root."""
    model = load()
    started = time.perf_counter()
    proved, X = kr.prove(lambda v: model.F(v, fluxes), lambda v: model.J(v, fluxes), centre)
    record = {"proved": proved, "reason": "", "distance": np.nan,
              "seconds_existence": time.perf_counter() - started}
    if not proved:
        return {**record, "verdict": "undecided", "reason": "no existence proof"}
    started = time.perf_counter()
    failed = side_conditions(model, X)
    record["seconds_conditions"] = time.perf_counter() - started
    low, high = distance(X, stored)
    record["distance"] = float(high)
    if failed:
        return {**record, "verdict": "out of region", "reason": "; ".join(failed)}
    if high <= mp.mpf(DELTA):
        return {**record, "verdict": "proved, within delta"}
    if low > mp.mpf(DELTA):
        return {**record, "verdict": "proved, moved"}
    return {**record, "verdict": "undecided", "reason": "distance straddles delta"}


def check_box(stored, fluxes, delta, seconds=BUDGET_SECONDS):
    """Exclusion of the box of relative radius delta around the stored point."""
    model = load()
    started = time.perf_counter()
    result = kr.exclude(lambda v: model.F(v, fluxes), lambda v: model.J(v, fluxes),
                        kr.start_box(stored, delta), seconds=seconds)
    full = result["excluded"] == 1
    return {
        "verdict": "ruled out" if full else "root found" if result["root_found"] else "undecided",
        "excluded_fraction": float(result["excluded"]),
        "boxes": result["boxes"],
        "timed_out": result["timed_out"],
        "seconds": time.perf_counter() - started,
    }


def _task(item):
    kind, row, delta, arguments = item
    outcome = check_zero(*arguments) if kind == "zero" else check_box(*arguments, delta)
    print(f"row {row} {kind} {delta or ''}: {outcome['verdict']}", flush=True)
    return outcome


def main():
    rows = choose_rows()
    rows.to_csv(RESULTS / "check2_rows.csv", index=False, lineterminator="\n")
    data = load_rows(rows.row)
    newton = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")

    work = []
    for r in rows.itertuples():
        stored, fluxes = data[r.row]
        if r.verdict_first == "ruled out within delta":
            work += [("box", r.row, d, (stored, fluxes)) for d in (DELTA, "1e-3")]
        else:
            with mp.workprec(kr.EXISTENCE_BITS):
                centre = [mp.mpf(s) for s in newton.point_50_digits[r.row].split(";")]
            work.append(("zero", r.row, None, (centre, stored, fluxes)))
    work.sort(key=lambda item: item[2] != DELTA)  # long jobs first
    with ProcessPoolExecutor(WORKERS) as pool:
        done = {(row, delta): outcome
                for (_, row, delta, _), outcome in zip(work, pool.map(_task, work))}

    verdicts, timings = [], []
    for r in rows.itertuples():
        record = {"row": r.row, "verdict_first": r.verdict_first, "reason_first": r.reason_first}
        if r.verdict_first == "ruled out within delta":
            wide, narrow = done[(r.row, DELTA)], done[(r.row, "1e-3")]
            full = wide["verdict"] == "ruled out"
            record["verdict_check2"] = "ruled out within delta" if full else "undecided"
            record["reason_check2"] = "" if full else f"1e-2 box {wide['verdict']}"
            for label, outcome in (("1e-3", narrow), ("1e-2", wide)):
                record[f"excluded_{label}"] = outcome["excluded_fraction"]
                record[f"boxes_{label}"] = outcome["boxes"]
                timings.append({"row": r.row, "check": f"exclusion {label}",
                                "seconds": round(outcome["seconds"], 3)})
            # The first implementation also ruled out the 1e-3 box.
            agree = full and narrow["verdict"] == "ruled out" and r.narrow_first == r.verdict_first
        else:
            outcome = done[(r.row, None)]
            record["verdict_check2"] = outcome["verdict"]
            record["reason_check2"] = outcome["reason"]
            record["distance_check2"] = outcome["distance"]
            for check in ("existence", "conditions"):
                if f"seconds_{check}" in outcome:
                    timings.append({"row": r.row, "check": check,
                                    "seconds": round(outcome[f"seconds_{check}"], 3)})
            agree = (outcome["verdict"], outcome["reason"]) == (r.verdict_first, r.reason_first)
        record["agree"] = agree
        verdicts.append(record)

    out = pd.DataFrame(verdicts)
    first = pd.read_csv(RESULTS / "m3_verdicts.csv").drop_duplicates("row").set_index("row")
    out.insert(out.columns.get_loc("distance_check2"), "distance_first",
               first.distance_upper.reindex(out.row).to_numpy())
    out.to_csv(RESULTS / "check2_verdicts.csv", index=False, lineterminator="\n")
    pd.DataFrame(timings).to_csv(RESULTS / "check2_timings.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 250)
    print("\n" + out.to_string(index=False))
    print("\nseconds per check")
    print(pd.DataFrame(timings).groupby("check").seconds.agg(["count", "median", "max"]).to_string())
    print(f"\nagree: {int(out.agree.sum())} of {len(out)}")
    return 0 if out.agree.all() else 1


if __name__ == "__main__":
    sys.exit(main())
