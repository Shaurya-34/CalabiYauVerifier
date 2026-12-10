"""Task 1: the milestone 3 verdicts with distances in the paper's metric D_K.

For every proved row, D_K between the stored point and the proved zero (see
verifier/dk.py for the definition). For the rows without a zero where least
squares is stationary, the exclusion proof is redone on the D_K ball.

Run from the repository root, after m3_report:
    python -m verifier.task1_dk
"""
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import pandas as pd

from . import WORKERS, dk
from . import equations as eq
from .m2_newton import POSITIVE
from .m3_report import VERDICTS, wilson
from .model import FLUX_NAMES, RESULTS, X_NAMES, load_dataset
from .newton import newton

HEADLINE, SENSITIVITY = "1e-3", "1e-2"
DEPTH = 28
MAX_BOXES = 1_000_000
PROVED = ("proved", "out of region")


def exclude_ball(stored, fluxes, delta, max_boxes=MAX_BOXES):
    """Try to prove that F has no zero within D_K <= delta of the stored point."""
    from .krawczyk import exclude

    lo, hi, outside = dk.ball(stored, float(delta))
    result = exclude(
        lambda v: eq.F_susy(v, fluxes, "arb"),
        lambda v: eq.J_susy(v, fluxes, "arb"),
        lambda v: eq.J_susy(v, fluxes, "float"),
        lo, hi, depth_limit=DEPTH, max_boxes=max_boxes, outside=outside,
    )
    excluded = int(result["excluded"].p) / int(result["excluded"].q)
    return {"ruled_out": result["excluded"] == 1, "excluded_fraction": excluded,
            "boxes": result["boxes"], "root_found": result["root_found"]}


def _exclusion_task(item):
    row, delta, stored, fluxes = item
    return {"row": row, "delta": delta, **exclude_ball(stored, fluxes, delta)}


def verdict(proof, d_k, end, ruled_out, delta):
    """The milestone 3 categories with the D_K distance rule."""
    if proof == "out of region":
        return "out of region"
    if proof == "proved":
        return "proved, within delta" if d_k <= float(delta) else "proved, moved"
    if end == "stationary" and ruled_out:
        return "ruled out within delta"
    if end == "runaway":
        return "runaway"
    return "undecided"


def roots(data, rows):
    """The 50-digit zeros of the proved rows, as lists of decimal strings."""
    found = pd.read_parquet(RESULTS / "m2_newton.parquet").drop_duplicates("row").set_index("row")
    squares = pd.read_parquet(RESULTS / "least_squares.parquet").set_index("row")
    out = {}
    for row in rows:
        if found.status[row] == "converged":
            out[row] = found.point_50_digits[row].split(";")
            continue
        fluxes = [int(data[c][row]) for c in FLUX_NAMES]  # polished as in m3_krawczyk
        polished = newton(
            lambda x: eq.F_susy(x, fluxes, "mpmath"),
            lambda x: eq.J_susy(x, fluxes, "mpmath"),
            [float(squares.loc[row, f"{n}_final"]) for n in X_NAMES],
            positive=POSITIVE,
        )
        assert polished.status == "converged"
        with mp.workdps(eq.MP_DPS):
            out[row] = [mp.nstr(v, eq.MP_DPS) for v in polished.x]
    return out


def figure(d, path):
    ink, muted = "#191919", "#666666"
    styles = [("random", "#00a888", "o", 9), ("suspect_G only", "#257de0", "s", 12),
              ("suspect", "#6a4ce2", "D", 20)]
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
                         "text.color": ink, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#cccccc"})
    fig, axes = plt.subplots(figsize=(7.6, 6.4))
    suspect = set(d.row[d.group == "suspect"])
    sets = {"random": d[d.group == "random"],
            "suspect": d[d.group == "suspect"],
            "suspect_G only": d[(d.group == "suspect_G") & ~d.row.isin(suspect)]}
    for name, colour, marker, size in styles:
        part = sets[name].dropna(subset=["D_K"])
        axes.scatter(part.rel_distance, part.D_K, s=size, marker=marker, color=colour,
                     linewidths=0, alpha=0.7, label=f"{name} ({len(part)})")
    both = d.dropna(subset=["D_K"])
    span = np.array([both.rel_distance.min() / 2, both.rel_distance.max() * 2])
    axes.plot(span, span, color=muted, linewidth=1, label="D_K = relative distance")
    axes.axhline(float(HEADLINE), color=ink, linewidth=1, linestyle=(0, (4, 3)))
    axes.axvline(1e-2, color=ink, linewidth=1, linestyle=(0, (1, 2)))
    axes.set(xscale="log", yscale="log",
             xlabel="relative-coordinate distance (old rule: 1e-2, dotted)",
             ylabel="D_K (new rule: 1e-3, dashed)")
    axes.set_title("Stored point to proved zero: D_K against relative distance",
                   loc="left", fontsize=11)
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#eeeeee")
    axes.set_axisbelow(True)
    axes.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(fig)


def main():
    data = load_dataset()
    old = pd.read_csv(RESULTS / "m3_verdicts.csv", keep_default_na=False)
    proofs = pd.read_parquet(RESULTS / "m3_krawczyk.parquet").set_index("row")
    squares = pd.read_parquet(RESULTS / "least_squares.parquet").set_index("row")
    unique = [int(r) for r in old.row.unique()]
    stored = {r: [float(data[c][r]) for c in X_NAMES] for r in unique}
    proved = [r for r in unique if r in proofs.index and proofs.verdict[r] in PROVED]
    zero = roots(data, proved)
    d_k = {r: dk.distance(stored[r], zero[r]) for r in proved}

    stationary = [r for r in unique if r not in proofs.index and squares.end[r] == "stationary"]
    work = [(r, delta, stored[r], [int(data[c][r]) for c in FLUX_NAMES])
            for r in stationary for delta in (HEADLINE, SENSITIVITY)]
    with ProcessPoolExecutor(WORKERS) as pool:
        exclusions = pd.DataFrame(pool.map(_exclusion_task, work))
    exclusions.to_parquet(RESULTS / "task1_exclusion.parquet", index=False)
    ruled = {(e.row, e.delta): e.ruled_out for e in exclusions.itertuples()}

    out = old[["row", "group"]].copy()
    out["D_K"] = [d_k.get(r, np.nan) for r in out.row]
    out["rel_distance"] = [proofs.distance_upper[r] if r in d_k else np.nan for r in out.row]
    for delta in (HEADLINE, SENSITIVITY):
        out[f"verdict_dk_{delta}"] = [
            verdict(proofs.verdict[r] if r in proofs.index else None, d_k.get(r, np.nan),
                    None if r in proofs.index else squares.end[r], ruled.get((r, delta), False), delta)
            for r in out.row
        ]
    out["verdict_rel_1e-2"] = old["verdict_1e-2"]
    out.to_csv(RESULTS / "task1_verdicts.csv", index=False, lineterminator="\n")
    figure(out, RESULTS / "dk_vs_rel.png")
    summary(out, exclusions)


def summary(out, exclusions):
    groups = ["random", "suspect", "suspect_G"]
    sizes = {g: int((out.group == g).sum()) for g in groups}
    columns = {f"D_K <= {HEADLINE} (headline)": f"verdict_dk_{HEADLINE}",
               f"D_K <= {SENSITIVITY}": f"verdict_dk_{SENSITIVITY}",
               "relative <= 1e-2 (old)": "verdict_rel_1e-2"}
    lines = ["Task 1: distances in the paper's metric D_K (arXiv 2610.30273, Eqs. 44-45)",
             "",
             "D_K is not a local approximation: the tau part is the exact geodesic",
             "distance and the Z part is the metric length integrated along the straight",
             "line from the stored point to the zero (64-point Gauss-Legendre). It is an",
             "upper bound on the geodesic distance.", ""]
    for group in groups:
        part = out[out.group == group]
        table = pd.DataFrame(index=VERDICTS)
        for title, column in columns.items():
            counts = part[column].value_counts().reindex(VERDICTS, fill_value=0)
            table[title] = [
                f"{k:4d}  [{lo:6.2%}, {hi:6.2%}]" if group == "random" else f"{k:4d}"
                for k, (lo, hi) in ((k, wilson(k, sizes[group])) for k in counts)
            ]
        note = ", with 95% Wilson intervals" if group == "random" else ""
        lines += [f"Verdicts, {group} ({sizes[group]} rows){note}", table.to_string(), ""]

    lines.append("Rows that change category compared with the 1% relative-coordinate rule")
    for delta in (HEADLINE, SENSITIVITY):
        for group in groups:
            part = out[out.group == group]
            changed = part[part[f"verdict_dk_{delta}"] != part["verdict_rel_1e-2"]]
            lines.append(f"  D_K <= {delta}, {group}: {len(changed)} of {len(part)}")
            moves = changed.groupby(["verdict_rel_1e-2", f"verdict_dk_{delta}"]).size()
            lines += [f"      {a} -> {b}: {k}" for (a, b), k in moves.items()]
    lines.append("")

    random = out[(out.group == "random") & out.D_K.notna()]
    ratio = random.D_K / random.rel_distance
    lines += ["D_K / relative distance, random proved rows, quantiles 0, .1, .5, .9, 1: "
              + ", ".join(f"{v:.3g}" for v in ratio.quantile([0, 0.1, 0.5, 0.9, 1])), "",
              "Exclusion on the D_K ball (depth 28)",
              exclusions[["row", "delta", "ruled_out", "excluded_fraction", "boxes"]]
              .to_string(index=False), ""]
    confirmed = (out[out.group == "random"][f"verdict_dk_{HEADLINE}"] == "proved, within delta").mean()
    lines += [f"Confirmed fraction of the random 1,000 at D_K <= {HEADLINE}: {confirmed:.1%} "
              f"({'below' if confirmed < 0.8 else 'not below'} the 80% stop line)."]
    if confirmed < 0.8:
        lines.append("The task text asked to stop here in that case; you then chose to run all four.")
    text = "\n".join(lines) + "\n"
    print(text)
    (RESULTS / "task1_summary.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
