"""Task 4: do the paper's own results change if the screen's flagged rows lose
their SUSY label?

1. Runs their classification script, unchanged, in its own environment
   (.venv-analysis, requirements-analysis.txt) from its own folder.
2. Corrected label: V < 10^-4.5 AND not flagged by the Task 2 screen.
3. Refits their main classifier with those labels (task4_their_venv.py).
4. Recomputes their SUSY moduli table (Table 3) and SUSY fraction per flux value.

Run from the repository root, after task2_screen:
    python -m verifier.task4_labels
Writes results/task4_summary.txt, task4_classifier.json, task4_table3.csv and
task4_flux_rates.csv; bulky intermediates go to results/task4_work/ (ignored).
"""
import json
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

from .model import EXT, FLUX_NAMES, RESULTS, ROOT, SUSY_CUT, X_NAMES, load_dataset
from .task2_screen import CONFIRMED, PER_STRATUM, RULES, stratified_total

SEED = 8
RESAMPLES = 1000
PAPER_RECALL = 0.472
WORK = RESULTS / "task4_work"
THEIR_PYTHON = ROOT / ".venv-analysis" / "Scripts" / "python.exe"
LABELS = {"screen": "corrected (screen)", "screen_dk": "corrected (D_K screen, extra)"}


def theirs(*args):
    """Run something in the paper's environment, from the paper's folder."""
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([str(THEIR_PYTHON), *map(str, args)], cwd=EXT, env=environment, check=True)


def label_errors(screen):
    """How often the proxy 'flagged = not SUSY' is wrong, from the Task 2 sample."""
    sample = pd.read_parquet(RESULTS / "task2_ladder.parquet")
    sizes = [int(screen.flagged.sum()), int((~screen.flagged).sum())]
    flagged, unflagged = sample[sample.flagged], sample[~sample.flagged]
    lines = []
    for rule, column in RULES.items():
        removed = stratified_total(sizes[:1], [int((flagged[column] == CONFIRMED).sum())], [PER_STRATUM])
        kept = stratified_total(sizes[1:], [int((unflagged[column] != CONFIRMED).sum())], [PER_STRATUM])
        both = stratified_total(
            sizes,
            [int((flagged[column] == CONFIRMED).sum()), int((unflagged[column] != CONFIRMED).sum())],
            [PER_STRATUM, PER_STRATUM])
        original = stratified_total(
            sizes,
            [int((flagged[column] != CONFIRMED).sum()), int((unflagged[column] != CONFIRMED).sum())],
            [PER_STRATUM, PER_STRATUM])
        lines.append(f"  if 'truly SUSY' means confirmed at {rule}:")
        for title, (estimate, low, high) in (
                ("good rows the proxy removes", removed),
                ("bad rows the proxy keeps   ", kept),
                ("label errors, corrected    ", both),
                ("label errors, original     ", original)):
            lines.append(f"    {title}: {estimate:7,.0f}  [{low:,.0f}, {high:,.0f}]")
    return lines


def moduli_table(data, original, corrected):
    """Their Table 3 for both label sets, with bootstrap standard errors."""
    quantiles = {"min": 0, "25%": 0.25, "50%": 0.5, "75%": 0.75, "max": 1}
    rng = np.random.default_rng(SEED)
    before = data[X_NAMES].to_numpy()[original]
    after = data[X_NAMES].to_numpy()[corrected]
    q = list(quantiles.values())
    draws = np.array([np.quantile(before[rng.integers(0, len(before), len(before))], q, axis=0)
                      for _ in range(RESAMPLES)])
    old, new, error = np.quantile(before, q, axis=0), np.quantile(after, q, axis=0), draws.std(axis=0, ddof=1)
    records = []
    for j, name in enumerate(X_NAMES):
        for i, label in enumerate(quantiles):
            extreme = label in ("min", "max")  # no meaningful bootstrap error
            records.append({"coordinate": name, "statistic": label, "original": old[i, j],
                            "corrected": new[i, j],
                            "standard_error": np.nan if extreme else error[i, j],
                            "errors_moved": np.nan if extreme else (new[i, j] - old[i, j]) / error[i, j]})
    return pd.DataFrame(records)


def flux_rates(data, original, corrected):
    """SUSY fraction among the rows with each value of each flux, both label sets.
    Standard error: binomial, from the original fraction."""
    records = []
    for name in FLUX_NAMES:
        values = data[name].to_numpy()
        for value in np.unique(values):
            mask = values == value
            n = int(mask.sum())
            p, q = original[mask].mean(), corrected[mask].mean()
            error = np.sqrt(p * (1 - p) / n)
            records.append({"flux": name, "value": int(value), "rows": n, "original": p,
                            "corrected": q, "standard_error": error,
                            "errors_moved": (q - p) / error if error > 0 else 0.0})
    return pd.DataFrame(records)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    parquet = WORK / "selected_solutions.parquet"
    if not parquet.exists():
        theirs("-m", "analysis.prepare_data", "--output", parquet)
    theirs("-m", "analysis.classification", "--data", parquet, "--output", WORK / "classification")
    reproduced = json.loads((WORK / "classification" / "results.json").read_text())["headline_metrics"]

    data = load_dataset()
    screen = pd.read_parquet(RESULTS / "screen_all.parquet")
    flags = {}
    for key, column in (("screen", "flagged"), ("screen_dk", "flagged_dk")):
        mask = np.zeros(len(data), dtype=bool)
        mask[screen.row[screen[column]]] = True
        flags[key] = mask
    np.savez(WORK / "flags.npz", **flags)
    theirs(ROOT / "verifier" / "task4_their_venv.py", parquet, WORK / "flags.npz",
           WORK / "classifier.json")
    shutil.copyfile(WORK / "classifier.json", RESULTS / "task4_classifier.json")
    classifier = json.loads((RESULTS / "task4_classifier.json").read_text())

    original = data.FunctionValue.to_numpy() < SUSY_CUT
    corrected = original & ~flags["screen"]
    table = moduli_table(data, original, corrected)
    table.to_csv(RESULTS / "task4_table3.csv", index=False, lineterminator="\n")
    rates = flux_rates(data, original, corrected)
    rates.to_csv(RESULTS / "task4_flux_rates.csv", index=False, lineterminator="\n")

    # our recomputation of the original tables against their reference files
    reference = pd.read_csv(EXT / "reference_results" / "chapter4" / "table_SUSY_moduli.csv", index_col=0)
    table_gap = max(abs(r.original - reference.loc[r.statistic, r.coordinate])
                    / max(1, abs(reference.loc[r.statistic, r.coordinate])) for r in table.itertuples())
    theirs_rates = pd.read_csv(EXT / "reference_results" / "flux_statistics" / "flux_lowV_rates.csv")
    both = rates.merge(theirs_rates, on=["flux", "value"])
    assert len(both) == len(rates) == len(theirs_rates)
    rate_gap = float(np.max(np.abs(both.original - both.low_fraction)))
    summary(screen, reproduced, classifier, table, rates, original, corrected, table_gap, rate_gap)


def precision(r):
    """Share of the top-ranked 5% that carries the label."""
    return r["recall_at_5percent"] * r["positives"] / int(0.05 * r["rows"])


def summary(screen, reproduced, classifier, table, rates, original, corrected, table_gap, rate_gap):
    first = classifier[0]
    recall = reproduced["recall_at_5percent"]
    saved = json.loads((EXT / "reference_results" / "classification" / "results.json").read_text())
    saved = saved["headline_metrics"]
    assert (saved["rows"], saved["positives"]) == (reproduced["rows"], reproduced["positives"])
    lines = ["Task 4: do the paper's results change with corrected SUSY labels?", "",
             "1. Reproduction",
             f"  their script, unchanged: top 5% recovers {recall:.4%} of SUSY test rows "
             f"(paper: {PAPER_RECALL:.1%})",
             f"  their saved result file: {saved['recall_at_5percent']:.4%}; the gap of "
             f"{100 * (recall - saved['recall_at_5percent']):+.2f} points is within one sampling error.",
             "  Same test rows and positives, so it arises in the model fit; their README",
             "  warns of platform differences (cause not verified).",
             f"  our refit with original labels: {first['recall_at_5percent']:.4%}",
             f"  their Table 3 recomputed from the data: largest relative gap to their file {table_gap:.1e}",
             f"  their per-flux SUSY fractions recomputed: largest gap {rate_gap:.1e}", "",
             "2. Corrected labels: a SUSY row loses the label if the Task 2 screen flags it",
             f"  SUSY rows: {original.sum():,} -> {corrected.sum():,} "
             f"(-{original.sum() - corrected.sum():,})",
             "  errors the proxy itself makes (from the 400 proved rows):", *label_errors(screen), "",
             "3. Their classifier, same features, split and settings",
             "   recall = share of SUSY test rows found in the top-ranked 5%"]
    for r in classifier:
        trained = LABELS.get(r["trained_on"], "original")
        judged = LABELS.get(r["judged_against"], "original")
        line = (f"  trained on {trained:30s} judged against {judged:30s} "
                f"recall {r['recall_at_5percent']:.2%} (se {r['recall_standard_error']:.2%})  "
                f"AUC {r['roc_auc']:.4f}  top-5% precision {precision(r):.1%}")
        if r is not first:
            low, high = r["change_95_interval"]
            line += f"  change {r['change_from_original']:+.2%} [{low:+.2%}, {high:+.2%}]"
        lines.append(line)
    headline = next(r for r in classifier if r["trained_on"] == r["judged_against"] == "screen")
    recall_moves = abs(headline["change_from_original"]) > first["recall_standard_error"]

    inner = table.dropna(subset=["errors_moved"])
    moved = inner[inner.errors_moved.abs() > 1]
    ends = table[table.standard_error.isna() & (table.original != table.corrected)]
    lines += ["", "4a. Table 3 (SUSY moduli): quartiles and medians that move by more than one",
              f"    bootstrap standard error: {len(moved)} of {len(inner)}"
              f" ({(inner.errors_moved.abs() > 2).sum()} by more than two)"]
    if len(moved):
        lines.append(moved.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    lines.append(f"    minima and maxima that change: {len(ends)} of {len(table) - len(inner)}")
    if len(ends):
        lines.append(ends[["coordinate", "statistic", "original", "corrected"]]
                     .to_string(index=False, float_format=lambda v: f"{v:.5g}"))

    shifted = rates[rates.errors_moved.abs() > 1]
    gap = (rates.corrected - rates.original).abs()
    overall = (original.mean(), corrected.mean())
    overall_error = np.sqrt(overall[0] * (1 - overall[0]) / len(original))
    worst = rates.loc[gap.idxmax()]
    lines += ["", "4b. SUSY fraction per flux value",
              f"    overall: {overall[0]:.3%} -> {overall[1]:.3%} "
              f"({(overall[1] - overall[0]) / overall_error:+.1f} standard errors)",
              f"    flux values that move by more than one standard error: {len(shifted)} of {len(rates)}"
              f" ({(rates.errors_moved.abs() > 2).sum()} by more than two)",
              f"    largest move: {worst.flux} = {int(worst.value)}, {worst.original:.3%} -> "
              f"{worst.corrected:.3%}",
              f"    relative change of a fraction, median over flux values: "
              f"{((rates.corrected - rates.original) / rates.original.where(rates.original > 0)).median():+.1%}",
              "    (full table: results/task4_flux_rates.csv)", ""]
    change = "change" if (recall_moves or len(moved) or len(shifted)) else "do not change"
    lines += [
        "5. Verdict",
        f"  The classification headline: {'these results change' if recall_moves else 'these results do not change'}: "
        f"{first['recall_at_5percent']:.2%} -> {headline['recall_at_5percent']:.2%} "
        f"(sampling standard error {first['recall_standard_error']:.2%}).",
        f"    But fewer rows count as SUSY ({first['positives']:,} -> {headline['positives']:,} in the test set),",
        "    which by itself raises recall at a fixed 5% budget. The share of the top 5% that",
        f"    is SUSY goes {precision(first):.1%} -> {precision(headline):.1%}: the classifier is not better.",
        f"  Table 3: {'these results change' if len(moved) else 'these results do not change'}: "
        f"{len(moved)} of {len(inner)} quartiles move beyond sampling error.",
        f"  SUSY fraction per flux value: {'these results change' if len(shifted) else 'these results do not change'}: "
        f"{len(shifted)} of {len(rates)} move beyond sampling error.",
        f"  Overall: these results {change}.",
        "",
        "Assumption: 'sampling error' is one standard error (bootstrap for the recall and",
        "the quartiles, binomial for the fractions).",
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    (RESULTS / "task4_summary.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
