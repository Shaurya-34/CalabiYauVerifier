"""Final verdict per row and group, from the saved results.

Run from the repository root, after m3_krawczyk and m3_exclusion:
    python -m verifier.m3_report
Writes results/m3_verdicts.csv and results/m3_report.txt.
"""
import math

import pandas as pd

from .krawczyk import DEPTH_LIMIT
from .m3_exclusion import DELTAS, VERDICT_DEPTH
from .model import RESULTS

VERDICTS = ["proved, within delta", "proved, moved", "out of region",
            "ruled out within delta", "runaway", "undecided"]
HEADLINE = "1e-2"
Z95 = 1.959963984540054


def wilson(k, n):
    """95% Wilson score interval for a proportion k/n."""
    p = k / n
    denominator = 1 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2 * n)) / denominator
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def verdict(row, delta, proofs, squares, exclusions):
    """(verdict, reason) of one row at one delta."""
    if row in proofs.index:
        p = proofs.loc[row]
        if p.verdict == "out of region":
            return "out of region", p.failed_conditions
        if p.verdict == "proved":
            if p.distance_upper <= float(delta):
                return "proved, within delta", ""
            if p.distance_lower > float(delta):
                return "proved, moved", ""
            return "undecided", "distance straddles delta"
        return "undecided", "no existence proof"
    end = squares.end[row]
    if end == "stationary":
        e = exclusions.loc[(row, delta, VERDICT_DEPTH)]
        if e.verdict == "ruled out":
            return "ruled out within delta", ""
        return "undecided", f"exclusion {e.verdict}, {e.excluded_fraction:.1%} of the box excluded"
    if end == "runaway":
        return "runaway", ""
    return "undecided", f"least squares {end}"


def main():
    rows = pd.read_csv(RESULTS / "m2_rows.csv")
    newton = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    proofs = pd.read_parquet(RESULTS / "m3_krawczyk.parquet").set_index("row")
    squares = pd.read_parquet(RESULTS / "least_squares.parquet").set_index("row")
    exclusions = pd.read_parquet(RESULTS / "m3_exclusion.parquet")
    exclusions = exclusions.set_index(["row", "delta", "depth_limit"]).sort_index()

    out = rows.copy()
    out["newton_status"] = newton.status[out.row].to_numpy()
    for delta in DELTAS:
        pairs = [verdict(r, delta, proofs, squares, exclusions) for r in out.row]
        out[f"verdict_{delta}"] = [v for v, _ in pairs]
        out[f"reason_{delta}"] = [reason for _, reason in pairs]
    for column in ("radius", "bits", "distance_upper"):
        out[column] = proofs[column].reindex(out.row).to_numpy()
    out.to_csv(RESULTS / "m3_verdicts.csv", index=False, lineterminator="\n")

    lines = []
    groups = list(dict.fromkeys(rows.group))
    sizes = {g: int((out.group == g).sum()) for g in groups}

    def table(column):
        counts = pd.crosstab(out[column], out.group)
        return counts.reindex(index=VERDICTS, columns=groups, fill_value=0)

    headline = table(f"verdict_{HEADLINE}")
    headline["random 95% Wilson"] = [
        "{:.2%} - {:.2%}".format(*wilson(k, sizes["random"])) for k in headline["random"]
    ]
    headline.loc["total"] = [*(sizes[g] for g in groups), ""]
    lines += [f"Final verdicts at delta = {HEADLINE}", headline.to_string(), ""]

    sensitivity = pd.concat({f"delta {d}": table(f"verdict_{d}") for d in DELTAS}, axis=1)
    lines += ["Delta sensitivity", sensitivity.to_string(), ""]

    reasons = out[out[f"reason_{HEADLINE}"] != ""]
    reasons = reasons.assign(
        reason=reasons[f"reason_{HEADLINE}"].str.replace(r", [\d.]+% of the box excluded", "", regex=True)
    )
    lines += [f"Reasons at delta = {HEADLINE}",
              pd.crosstab([reasons[f"verdict_{HEADLINE}"], reasons.reason], reasons.group).to_string(), ""]

    found = out[out.radius.notna()]
    lines += ["Existence proofs: radius and bits",
              pd.crosstab([found.radius, found.bits.astype(int)], found.group).to_string(), ""]

    e = exclusions.reset_index()
    for depth, title in ((VERDICT_DEPTH, "used for verdicts"), (DEPTH_LIMIT, "for comparison")):
        part = e[e.depth_limit == depth]
        lines += [f"Exclusion at depth limit {depth} ({title}): excluded fraction",
                  part.pivot(index="row", columns="delta", values="excluded_fraction")[list(DELTAS)]
                  .to_string(float_format=lambda v: f"{v:.4f}"),
                  f"verdicts: {part.verdict.value_counts().to_dict()}", ""]

    text = "\n".join(lines)
    print(text)
    (RESULTS / "m3_report.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
