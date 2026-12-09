"""Can a cheap check at the stored point predict which rows are not confirmed?

Random group (1,000 rows). Outcome A: the verdict at delta = 1e-2 is not
"proved, within delta". Outcome B: "ruled out within delta" (described only).

Run from the repository root, after m3_report:
    python -m verifier.analysis.failure
Writes results/failure_features.csv, failure_report.txt and failure_figure.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import pandas as pd

from .. import equations as eq
from ..model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset

BOOTSTRAP_SEED, BOOTSTRAPS = 3, 2000
CV_SEED, FOLDS, REPEATS = 4, 5, 20
L2 = 1.0  # penalty 0.5 * L2 * |w|^2 on the summed log-loss; intercept free
DELTA = 1e-2

FEATURES = {
    "log10_V": "log10 V",
    "log10_expK": "log10 e^K",
    "log10_G": "log10 G",
    "log10_F2": "log10 |F|^2",
    "taui": "Im tau",
    "lcs_margin": "min(Im Z1, Im Z2) - 1",
    "log10_max_coord": "log10 largest |coordinate|",
    "log10_cond_J": "log10 cond(J)",
    "grad_norm": "|grad V|",
    "flux_size": "flux size",
}
# Not among the ten features: both use J^-1 F at the stored point.
EXTRAS = {"bound": "|F| * ||J^-1||", "newton_step": "one Newton step, relative"}


def table():
    """One line per random row: features, extras, verdict, distance moved."""
    data = load_dataset()
    verdicts = pd.read_csv(RESULTS / "m3_verdicts.csv", keep_default_na=False)
    verdicts = verdicts[verdicts.group == "random"]
    rows = verdicts.row.to_numpy()
    x = data[X_NAMES].to_numpy()[rows]
    fluxes = data[FLUX_NAMES].to_numpy()[rows]
    V = data.FunctionValue.to_numpy()[rows]
    float_fluxes = fluxes.T.astype(float)
    F = eq.F_susy(x.T, float_fluxes).T
    J = np.moveaxis(eq.J_susy(x.T, float_fluxes), 2, 0)
    sigma = np.linalg.svd(J, compute_uv=False)
    step = np.linalg.solve(J, F[:, :, None])[:, :, 0]
    ek = eq.expK(x.T)
    out = pd.DataFrame(
        {
            "row": rows,
            "verdict": verdicts["verdict_1e-2"].to_numpy(),
            "log10_V": np.log10(V),
            "log10_expK": np.log10(ek),
            "log10_G": np.log10(V / ek),
            "log10_F2": np.log10((F * F).sum(axis=1)),
            "taui": x[:, 1],
            "lcs_margin": np.minimum(x[:, 3], x[:, 5]) - 1,
            "log10_max_coord": np.log10(np.abs(x).max(axis=1)),
            "log10_cond_J": np.log10(sigma[:, 0] / sigma[:, -1]),
            "grad_norm": np.linalg.norm(eq.grad_V(x.T, float_fluxes), axis=0),
            "flux_size": (fluxes * fluxes).sum(axis=1),
            "bound": np.linalg.norm(F, axis=1) / sigma[:, -1],
            "newton_step": (np.abs(step) / np.maximum(1, np.abs(x))).max(axis=1),
            # x - J^-1 F has Im Z1 or Im Z2 below 1
            "step_leaves_region": ((x - step)[:, [3, 5]] < 1).any(axis=1),
        }
    )
    out["not_confirmed"] = out.verdict != "proved, within delta"

    # actual distance to the proved zero, in the 2-norm of the bound
    newton = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    proved = out.verdict.isin(["proved, within delta", "proved, moved"]).to_numpy()
    distance = np.full(len(out), np.nan)
    with mp.workdps(50):
        for i in np.flatnonzero(proved):
            root = newton.point_50_digits[rows[i]].split(";")
            distance[i] = float(mp.norm([mp.mpf(r) - mp.mpf(float(v)) for r, v in zip(root, x[i])]))
    out["distance_moved"] = distance
    return out


def auc(score, outcome):
    """Probability that a positive scores above a negative; ties count half."""
    ranks = pd.Series(score).rank().to_numpy()
    outcome = np.asarray(outcome, dtype=bool)
    positives = outcome.sum()
    negatives = len(outcome) - positives
    return (ranks[outcome].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def spearman(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def auc_table(d, names, outcome):
    """AUC of each column, oriented so that it is at least 0.5 on the full data,
    with a percentile bootstrap interval (the orientation is kept fixed)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, len(d), (BOOTSTRAPS, len(d)))
    records = []
    for name in names:
        values = d[name].to_numpy(dtype=float)
        sign = 1 if auc(values, outcome) >= 0.5 else -1
        score = sign * values
        draws = [auc(score[s], outcome[s]) for s in samples if 0 < outcome[s].sum() < len(s)]
        low, high = np.quantile(draws, [0.025, 0.975])
        records.append({"feature": name, "fails_when": "high" if sign > 0 else "low",
                        "auc": auc(score, outcome), "low": low, "high": high})
    return pd.DataFrame(records).sort_values("auc", ascending=False, ignore_index=True)


def rule(values, outcome, fails_when, threshold):
    """What flagging `values >= threshold` (or <=) does."""
    flagged = values >= threshold if fails_when == "high" else values <= threshold
    caught = int((flagged & outcome).sum())
    return {
        "rule": f"{'>=' if fails_when == 'high' else '<='} {threshold:.4g}",
        "flagged": int(flagged.sum()),
        "caught": caught,
        "precision": caught / flagged.sum() if flagged.any() else 0.0,
        "recall": caught / outcome.sum(),
    }


def best_rules(values, outcome, fails_when):
    """The threshold with the best F1, and the one that flags fewest rows while
    still catching at least 80% of the positives. Both chosen in-sample."""
    rules = [rule(values, outcome, fails_when, t) for t in np.unique(values)]

    def f1(r):
        total = r["precision"] + r["recall"]
        return 2 * r["precision"] * r["recall"] / total if total else 0.0

    best = max(rules, key=lambda r: (f1(r), r["recall"], -r["flagged"]))
    wide = min((r for r in rules if r["recall"] >= 0.8), key=lambda r: (r["flagged"], -r["recall"]))
    return {**best, "f1": f1(best)}, {**wide, "f1": f1(wide)}


def fit_logistic(Z, y, l2=L2):
    """Weights (intercept first) of L2-penalised logistic regression, by Newton."""
    A = np.column_stack([np.ones(len(Z)), Z])
    penalty = np.diag([0.0] + [l2] * Z.shape[1])
    w = np.zeros(A.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -35, 35)))
        step = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + penalty,
                               A.T @ (p - y) + penalty @ w)
        w -= step
        if np.abs(step).max() < 1e-10:
            return w
    raise RuntimeError("logistic regression did not converge")


def cross_validate(features, outcome, single):
    """Per repeat, the mean test-fold AUC of the model and of one fixed score."""
    rng = np.random.default_rng(CV_SEED)
    model, alone = [], []
    for _ in range(REPEATS):
        fold = np.empty(len(outcome), dtype=int)
        for value in (False, True):  # stratified
            members = rng.permutation(np.flatnonzero(outcome == value))
            fold[members] = np.arange(len(members)) % FOLDS
        scores = []
        for k in range(FOLDS):
            train, test = fold != k, fold == k
            mean, spread = features[train].mean(axis=0), features[train].std(axis=0)
            w = fit_logistic((features[train] - mean) / spread, outcome[train].astype(float))
            predicted = (features[test] - mean) / spread @ w[1:]
            scores.append((auc(predicted, outcome[test]), auc(single[test], outcome[test])))
        a, b = np.mean(scores, axis=0)
        model.append(a)
        alone.append(b)
    return np.array(model), np.array(alone)


def figure(aucs, d, path):
    ink, muted, blue = "#191919", "#666666", "#257de0"
    colours = {"proved, within delta": ("#00a888", "o", 9), "proved, moved": ("#6a4ce2", "D", 28)}
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
                         "text.color": ink, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#cccccc"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

    y = np.arange(len(aucs))[::-1]
    left.hlines(y, aucs.low, aucs.high, color=blue, linewidth=2)
    left.plot(aucs.auc, y, "o", color=blue, markersize=7)
    for value, high, height in zip(aucs.auc, aucs.high, y):
        left.annotate(f"{value:.2f}", (high, height), (5, 0), textcoords="offset points",
                      va="center", color=muted, fontsize=9)
    left.axvline(0.5, color=muted, linewidth=1, linestyle=(0, (3, 3)))
    left.set_yticks(y, [f"{FEATURES[f]}  ({w})" for f, w in zip(aucs.feature, aucs.fails_when)])
    left.set_xlim(min(0.35, aucs.low.min() - 0.02), 1.06)
    left.set_xlabel("ROC AUC for 'not confirmed' (95% bootstrap); dashed line = chance")
    left.set_title("(a) Single features; (high/low) = side that fails", loc="left", fontsize=11)

    proved = d[d.verdict.isin(list(colours))]
    for verdict, (colour, marker, size) in colours.items():
        part = proved[proved.verdict == verdict]
        right.scatter(part.bound, part.distance_moved, s=size, marker=marker, color=colour,
                      linewidths=0, alpha=0.75, label=f"{verdict} ({len(part)})")
    span = np.array([proved[["bound", "distance_moved"]].min().min() / 2,
                     proved[["bound", "distance_moved"]].max().max() * 2])
    right.plot(span, span, color=muted, linewidth=1, label="distance = bound")
    right.plot(span, 10 * span, color=muted, linewidth=1, linestyle=(0, (3, 3)),
               label="distance = 10 x bound")
    right.set(xscale="log", yscale="log", xlim=span, ylim=span,
              xlabel="|F(stored)| * ||J(stored)^-1||", ylabel="distance moved (2-norm)")
    right.set_title("(b) Distance to the proved zero against the bound", loc="left", fontsize=11)
    right.legend(frameon=False, loc="upper left", fontsize=9)

    for axes in (left, right):
        axes.spines[["top", "right"]].set_visible(False)
    left.grid(axis="x", color="#eeeeee")
    right.grid(color="#eeeeee")
    for axes in (left, right):
        axes.set_axisbelow(True)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(fig)


def main():
    d = table()
    d.to_csv(RESULTS / "failure_features.csv", index=False, lineterminator="\n")
    outcome = d.not_confirmed.to_numpy()
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    number = lambda v: f"{v:.3f}"
    say(f"{len(d)} random rows, not confirmed: {outcome.sum()}")
    say(d.verdict[outcome].value_counts().to_string())

    aucs = auc_table(d, FEATURES, outcome)
    say("\n1. ROC AUC per feature (fails_when: the side of the feature that fails)")
    say(aucs.to_string(index=False, float_format=number))

    say("\n2. Best thresholds, chosen in-sample")
    rules = {"best F1": [], "at least 80% recall": []}
    for f, w in zip(aucs.feature, aucs.fails_when):
        best, wide = best_rules(d[f].to_numpy(), outcome, w)
        rules["best F1"].append({"feature": f, **best})
        rules["at least 80% recall"].append({"feature": f, **wide})
    for title, records in rules.items():
        say(f"\n  {title}")
        say(pd.DataFrame(records).to_string(index=False, float_format=number))

    say("\n  Extra, outside the ten features")
    extra = auc_table(d, EXTRAS, outcome)
    say(extra.to_string(index=False, float_format=number))
    records = []
    for f, w in zip(extra.feature, extra.fails_when):
        values = d[f].to_numpy()
        best, wide = best_rules(values, outcome, w)
        records += [{"feature": f, "chosen": "best F1", **best},
                    {"feature": f, "chosen": "80% recall", **wide}]
    records.append({"feature": "newton_step", "chosen": "delta (not tuned)",
                    **rule(d.newton_step.to_numpy(), outcome, "high", DELTA)})
    say(pd.DataFrame(records).to_string(index=False, float_format=number))

    flagged = (d.newton_step >= DELTA) | d.step_leaves_region
    say("\n  Not tuned: newton_step >= delta, or the step ends below Im Z = 1")
    say(f"  flagged {flagged.sum()}, caught {(flagged & outcome).sum()} of {outcome.sum()}, "
        f"false alarms {(flagged & ~outcome).sum()}")
    say(pd.crosstab([d.verdict], [(d.newton_step >= DELTA).rename("step >= delta"),
                                  d.step_leaves_region.rename("leaves region")]).to_string())

    top = aucs.iloc[0]
    sign = 1 if top.fails_when == "high" else -1
    model, alone = cross_validate(d[list(FEATURES)].to_numpy(dtype=float), outcome,
                                  sign * d[top.feature].to_numpy())
    say(f"\n3. Logistic regression (exploratory), {FOLDS}-fold CV x {REPEATS}, L2 = {L2:g}")
    say(f"  model AUC       {model.mean():.3f} (sd over repeats {model.std():.3f})")
    say(f"  {top.feature} alone  {alone.mean():.3f} (sd {alone.std():.3f}), same folds")
    say(f"  difference      {(model - alone).mean():+.3f}; model ahead in "
        f"{(model > alone).sum()} of {REPEATS} repeats")
    everything = d[list(FEATURES)].to_numpy(dtype=float)
    w = fit_logistic((everything - everything.mean(axis=0)) / everything.std(axis=0),
                     outcome.astype(float))
    say("  weights on all rows (standardised features)")
    say(pd.Series(w[1:], index=list(FEATURES)).sort_values(key=abs, ascending=False)
        .to_string(float_format=number))

    proved = d.dropna(subset=["distance_moved"])
    ratio = proved.distance_moved / proved.bound
    say(f"\n4. Conditioning check on {len(proved)} proved rows (2-norm distance)")
    say(f"  Spearman correlation of distance moved with the bound: "
        f"{spearman(proved.distance_moved, proved.bound):.3f}")
    say(f"  distance <= bound: {(ratio <= 1).mean():.1%}")
    say(f"  distance <= 10 x bound: {(ratio <= 10).mean():.1%}")
    say(f"  distance within a factor 10 of the bound: {((ratio >= 0.1) & (ratio <= 10)).mean():.1%}")
    say("  distance / bound, quantiles 0, .1, .5, .9, 1: "
        + ", ".join(f"{v:.3g}" for v in ratio.quantile([0, 0.1, 0.5, 0.9, 1])))

    say("\nOutcome B: the rows ruled out within delta (value, and percentile among the 1,000)")
    ruled = d[d.verdict == "ruled out within delta"]
    ranks = d[[*FEATURES, *EXTRAS]].rank(pct=True)
    for f in [*FEATURES, *EXTRAS]:
        cells = [f"{v:9.3g} ({p:4.0%})" for v, p in zip(ruled[f], ranks.loc[ruled.index, f])]
        say(f"  {f:16s} " + "  ".join(cells))
    say("  row              " + "  ".join(f"{r:16d}" for r in ruled.row))

    figure(aucs, d, RESULTS / "failure_figure.png")
    (RESULTS / "failure_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
