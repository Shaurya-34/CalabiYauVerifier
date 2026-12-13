"""POST-HOC check of the dedup gap. Nothing here was pre-registered.

    python -m experiments.a4v2.dedup_gap

Task 5's rebuilt rule, on the stored points of the 127,241 SUSY rows, removes
16,982 rows that the paper kept. A sample of 200 of these merges is polished and
checked with Krawczyk: do the two rows stand for one root or two?

[assumption] A "merge" is (removed row, the row its group keeps), one per
removed row.

Writes dedup_gap.csv and dedup_gap.txt in results/a4v2/.
"""
from concurrent.futures import ProcessPoolExecutor

import mpmath as mp
import numpy as np
import pandas as pd

from verifier import WORKERS, dedup
from verifier import equations as eq
from verifier.m3_report import wilson
from verifier.model import FLUX_NAMES, SUSY_CUT, X_NAMES, load_dataset
from verifier.task5_distinct import _prove_row, same_root

from . import posthoc, run

SAMPLE, SEED = 200, 50
CORRECTED = [83_789, 81_727, 88_046]  # A4 v2: net count, 95% low and high
GAP = run.PUBLISHED - posthoc.STORED_RULE  # 16,982
RELATIONS = ("same flux", "negated", "rotated")
VERDICTS = ("same", "different", "undecided")


def relation(a, b):
    """How two fluxes of one Z4 orbit are related."""
    a, b = np.asarray(a), np.asarray(b)
    m, n = a[:3], a[3:]
    if np.array_equal(a, b):
        return "same flux"
    if np.array_equal(b, -a):
        return "negated"  # (-m, -n), tau unchanged
    if np.array_equal(b, np.r_[-n, m]) or np.array_equal(b, np.r_[n, -m]):
        return "rotated"  # tau -> -1/tau
    raise ValueError("the fluxes are not in one Z4 orbit")


def gap_pairs(data):
    """All merges on the SUSY rows, and whether each pair is isolated: neither
    row has any other row of the whole dataset within D_K 1e-3."""
    X = data[X_NAMES].to_numpy(float)
    V = data.FunctionValue.to_numpy()
    representative, rotated = dedup.canonical_frame(data[FLUX_NAMES].to_numpy())
    orbit = dedup.orbit_ids(representative)
    framed = dedup.to_frame(X, rotated)

    susy = np.flatnonzero(V < SUSY_CUT)
    label = dedup.group(framed[susy], orbit[susy], V[susy])[0]
    removed = np.flatnonzero(label != np.arange(len(susy)))
    a, b = susy[removed], susy[label[removed]]

    i, j = dedup.same_orbit_pairs(orbit)
    near = dedup.distances(framed, i, j) <= dedup.LIMIT
    degree = np.bincount(np.r_[i[near], j[near]], minlength=len(data))
    pairs = pd.DataFrame({"row_a": a, "row_b": b,
                          "D_K_stored": dedup.distances(framed, a, b),
                          "isolated": (degree[a] == 1) & (degree[b] == 1)})
    flux = data[FLUX_NAMES].to_numpy()
    pairs["relation"] = [relation(flux[p], flux[q]) for p, q in zip(a, b)]
    return pairs


def proof_input(data, row):
    """What Task 5's prover needs for one row."""
    flux = data[FLUX_NAMES].to_numpy()[row]
    representative, rotated = dedup.canonical_frame(flux[None])
    return (int(row), data[X_NAMES].to_numpy(float)[row].tolist(), flux.tolist(),
            representative[0].tolist(), bool(rotated[0]))


def examine(item):
    """Polish and prove both rows: (verdict, note, D_K between the two roots)."""
    one_input, two_input = item
    (_, one), (_, two) = _prove_row(one_input), _prove_row(two_input)
    if one is None or two is None:
        missing = int(one is None) + int(two is None)
        return "undecided", f"{missing} of 2 rows without a proof", np.nan
    fluxes = one_input[3]
    verdict = same_root(one, two, fluxes)
    with mp.workdps(eq.MP_DPS):
        a, b = (np.array([float(mp.mpf(v)) for v in box[0]]) for box in (one, two))
    apart = dedup.distances(np.array([a, b]), np.array([0]), np.array([1]))[0]
    note = "both proved, boxes overlap" if verdict == "undecided" else ""
    return verdict, note, float(apart)


def overcount(share_same, corrected, gap=GAP, published=run.PUBLISHED):
    """1 - (distinct vacua) / published, when a share `share_same` of the gap
    merges are real duplicates. `corrected` counts every gap pair as one vacuum,
    so the ones that are not duplicates are added back."""
    return 1 - (corrected + (1 - share_same) * gap) / published


def overcount_interval(share, share_low, share_high):
    """(estimate, low, high), pairing the ends of both uncertainties."""
    value, low, high = CORRECTED
    return (overcount(share, value), overcount(share_low, high),
            overcount(share_high, low))


def main():
    data = load_dataset()
    pairs = gap_pairs(data)
    assert len(pairs) == GAP, len(pairs)
    chosen = np.sort(np.random.default_rng(SEED).choice(len(pairs), SAMPLE, replace=False))
    sample = pairs.iloc[chosen].reset_index(drop=True)
    work = [(proof_input(data, p.row_a), proof_input(data, p.row_b)) for p in sample.itertuples()]
    with ProcessPoolExecutor(WORKERS) as pool:
        verdicts = list(pool.map(examine, work))
    sample["verdict"], sample["note"], sample["D_K_roots"] = zip(*verdicts)
    flux = data[FLUX_NAMES].to_numpy()
    for side in ("a", "b"):
        for k, name in enumerate(FLUX_NAMES):
            sample[f"{name}_{side}"] = flux[sample[f"row_{side}"], k]
    sample.to_csv(run.OUT / "dedup_gap.csv", index=False, lineterminator="\n")

    n = len(sample)
    counts = sample.verdict.value_counts().reindex(VERDICTS).fillna(0).astype(int)
    same = int(counts["same"])
    low, high = wilson(same, n)
    duplicates = overcount_interval(same / n, low, high)
    upper_low, upper_high = wilson(same + int(counts["undecided"]), n)
    generous = overcount_interval((same + counts["undecided"]) / n, upper_low, upper_high)
    paper = overcount_interval(0.0, 0.0, 0.0)

    def percent(values):
        return (f"{100 * values[0]:.1f}%  (95% interval {100 * values[1]:.1f}%"
                f" to {100 * values[2]:.1f}%)")

    def breakdown(frame):
        bins = [0, 1e-4, 3e-4, 6e-4, 1e-3]
        names = ["< 1e-4", "1e-4 to 3e-4", "3e-4 to 6e-4", "6e-4 to 1e-3"]
        cut = pd.cut(frame.D_K_stored, bins=bins, labels=names, include_lowest=True)
        return (pd.crosstab(cut, frame.relation, margins=True, margins_name="total",
                            dropna=False)
                .reindex(columns=[*RELATIONS, "total"], fill_value=0)
                .rename_axis(index="D_K stored", columns=None).to_string())

    proved = sample[sample.D_K_roots.notna()]
    lines = [
        "A4 version 2: POST-HOC check of the dedup gap (NOT pre-registered)", "=" * 66, "",
        f"The rebuilt rule merges {GAP:,} SUSY rows (stored points) that the paper kept.",
        f"Random sample of {SAMPLE} of these merges (seed {SEED}); each row polished in",
        "50 digits and proved with Krawczyk in the orbit's representative frame.",
        "[assumption] a merge is (removed row, the row its group keeps).", "",
        "1. POST-HOC: one root or two?", "-" * 29,
        *[f"  {name:10s} {run.fraction(int(counts[name]), n)}" for name in VERDICTS],
        *[f"    undecided because {note}: {k}" for note, k in
          sample[sample.verdict == "undecided"].note.value_counts().items()],
        "",
        "  by flux relation:",
        pd.crosstab(sample.relation, sample.verdict).reindex(
            index=list(RELATIONS), columns=list(VERDICTS), fill_value=0)
        .rename_axis(index=None, columns=None).to_string(), "",
        f"  D_K between the two proved roots (in double precision): median"
        f" {proved.D_K_roots.median():.2g}, largest {proved.D_K_roots.max():.2g}", "",
        "2. POST-HOC: net overcount, 1 - distinct / 127,241", "-" * 50,
        "  distinct = net count of A4 v2 (83,789, which counts each gap pair once)",
        f"             + (share of gap pairs that are not duplicates) x {GAP:,}", "",
        "  (i)  'same' merges are real duplicates:",
        f"         {percent(duplicates)}",
        "       undecided pairs counted as duplicates too:",
        f"         {percent(generous)}",
        "  (ii) only the paper's rule counts (no gap merge is a duplicate):",
        f"         {percent(paper)}",
        "  The interval of (i) pairs the ends of the Wilson interval of the share with",
        "  those of the net count. The net count is a lower bound (A4 v2), so each",
        "  overcount is an upper bound. The earlier 24.0% is 1 - 83,789 / 110,259:",
        "  the same gap merges left out of the baseline instead.", "",
        "3. POST-HOC: what the paper's rule does differently", "-" * 51,
        f"  All {GAP:,} merges, by stored D_K and flux relation:", "",
        breakdown(pairs), "",
        f"  The {SAMPLE} sampled:", "", breakdown(sample), "",
        "  Isolated pairs (neither row has another row of the dataset within 1e-3):",
        f"    {int(pairs.isolated.sum()):,} of {len(pairs):,} = {100 * pairs.isolated.mean():.1f}%",
        "  If their distance and comparisons are like ours, any grouping that leaves no",
        "  two mergeable groups apart must merge an isolated pair, so grouping order",
        "  does not explain these. Most merges join rows of one flux, so the Z4 step",
        "  does not explain them either. The cause is not identified.",
    ]
    text = "\n".join(lines) + "\n"
    (run.OUT / "dedup_gap.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
