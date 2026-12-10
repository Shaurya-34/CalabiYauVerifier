"""Their main classifier with their labels and with corrected labels.

Runs inside the paper's environment (.venv-analysis) with the root of their
repository as the working directory; it imports their analysis.classification
for the features, parameters and metrics, so only the labels differ. The split
is the one their code makes from the ORIGINAL labels, kept for every label set.

    python task4_their_venv.py DATA.parquet FLAGS.npz OUT.json

FLAGS.npz: one boolean array over all rows per correction; True means the row
loses its SUSY label.
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from analysis import classification as paper  # noqa: E402  (sets their thread limits)

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SEED = 8
RESAMPLES = 1000
FLUX = ["m1", "m2", "m3", "n1", "n2", "n3"]


def recall(labels, order, weight):
    """Share of the positives among the top 5% of rows, rows counted by weight."""
    w = weight[order]
    hits = np.cumsum(w * labels[order])
    seen = np.cumsum(w)
    last = np.searchsorted(seen, np.floor(0.05 * seen[-1]), side="right") - 1
    return hits[last] / hits[-1]


def main(data, flags_path, out):
    frame = pq.ParquetFile(data).read(columns=FLUX + ["FunctionValue"]).to_pandas()
    raw = frame[FLUX].to_numpy(dtype=np.int32)
    potential = frame.FunctionValue.to_numpy(dtype=np.float64)
    m, n = raw[:, :3], raw[:, 3:]
    invariants = np.column_stack(  # as in their main()
        [m[:, a] * n[:, b] - m[:, b] * n[:, a] for a, b in ((0, 1), (0, 2), (1, 2))]
        + [m[:, a] * m[:, b] + n[:, a] * n[:, b]
           for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))])
    names = ["omega12", "omega13", "omega23", "G11", "G12", "G13", "G22", "G23", "G33"]
    original = (potential < paper.THRESHOLD).astype(np.int8)
    train, test = train_test_split(np.arange(len(original), dtype=np.int64), test_size=.25,
                                   stratify=original, random_state=0)
    features, _ = paper.feature_sets(raw.astype(np.float32), invariants.astype(np.float32),
                                     names)["invariants"]
    flags = np.load(flags_path)
    labels = {"original": original}
    for name in flags.files:
        labels[name] = (original.astype(bool) & ~flags[name]).astype(np.int8)

    scores = {}
    for name, y in labels.items():
        model = xgb.XGBClassifier(n_estimators=400, **paper.PARAMS)
        model.fit(features[train], y[train])
        scores[name] = model.predict_proba(features[test])[:, 1]
        print(f"fitted with {name} labels", flush=True)

    # (labels trained on, labels judged against)
    pairs = [("original", "original")]
    for name in flags.files:
        pairs += [(name, name), ("original", name)]
    results = []
    for trained, judged in pairs:
        y = labels[judged][test]
        results.append({"trained_on": trained, "judged_against": judged,
                        "train_positives": int(labels[trained][train].sum()),
                        **paper.metrics(y, scores[trained])})

    rng = np.random.default_rng(SEED)
    orders = {name: np.argsort(-p, kind="stable") for name, p in scores.items()}
    size = len(test)
    draws = np.empty((RESAMPLES, len(pairs)))
    for i in range(RESAMPLES):
        weight = np.bincount(rng.integers(0, size, size), minlength=size).astype(float)
        draws[i] = [recall(labels[j][test].astype(float), orders[t], weight) for t, j in pairs]
    for k, row in enumerate(results):
        row["recall_standard_error"] = float(draws[:, k].std(ddof=1))
        change = draws[:, k] - draws[:, 0]
        row["change_from_original"] = row["recall_at_5percent"] - results[0]["recall_at_5percent"]
        row["change_95_interval"] = [float(v) for v in np.quantile(change, [0.025, 0.975])]
    with open(out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:])
