"""Compare the predictions with the scored test candidates, frame by frame.

Writes outputs/04_test_metrics.csv: precision, recall, F1 and predicted / scored time,
overall with 95% bootstrap intervals over candidates, and per treatment.
"""
import numpy as np
import pandas as pd

from troph.events import either_view, find_events
from troph.pipeline import predictions
from troph.settings import load_paths
from troph.training import load_candidates

METRICS = ["precision", "recall", "f1", "time_ratio"]
COUNTS = ["agree", "predicted", "scored"]


def count_frames(candidates, tables):
    """Frames predicted, scored and both, per candidate.

    FERAL leaves a few frames at the end of a clip unpredicted. They count as no trophallaxis.
    """
    rows = []
    for row in candidates.itertuples():
        table = tables[row.sequence]
        pair = table[(table["id1"] == row.bee1) & (table["id2"] == row.bee2)].set_index("frame")["predicted_label"]
        labels = pair.reindex(range(row.start_frame, row.end_frame + 1), fill_value=0).to_numpy()
        predicted = np.zeros(len(labels), dtype=bool)
        for start, length in find_events(labels):
            predicted[start : start + length] = True
        rows.append((row.group, (predicted & row.troph).sum(), predicted.sum(), row.troph.sum()))
    return pd.DataFrame(rows, columns=["treatment", *COUNTS])


def metrics(counts):
    agree, predicted, scored = counts
    return [agree / predicted, agree / scored, 2 * agree / (predicted + scored), predicted / scored]


def main():
    paths = load_paths()
    candidates = load_candidates()
    test = candidates[candidates["set"] == "test"]
    tables = {s: either_view(table) for _, s, table in predictions(paths) if s in set(test["sequence"])}
    counts = count_frames(test, tables)

    values = counts[COUNTS].to_numpy()
    picks = np.random.default_rng(0).integers(0, len(values), (1000, len(values)))
    low, high = np.percentile([metrics(values[pick].sum(axis=0)) for pick in picks], [2.5, 97.5], axis=0)
    rows = [("all", *row) for row in zip(METRICS, metrics(values.sum(axis=0)), low, high, strict=True)]
    for treatment, total in counts.groupby("treatment")[COUNTS].sum().iterrows():
        rows += [(treatment, *row, np.nan, np.nan) for row in zip(METRICS, metrics(total), strict=True)]
    result = pd.DataFrame(rows, columns=["treatment", "metric", "value", "ci_low", "ci_high"]).round(4)
    result.to_csv(paths.outputs / "04_test_metrics.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
