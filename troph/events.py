"""The event rule: combine the two clips of a pair and find the events."""
import numpy as np

from .settings import MIN_EVENT_FRAMES

CONTACT = ["id1", "id2", "interaction_id"]


def find_events(labels):
    """``(start, length)`` of each run of at least MIN_EVENT_FRAMES ones in *labels*."""
    ones = np.concatenate(([False], np.asarray(labels) == 1, [False]))
    edges = np.flatnonzero(ones[1:] != ones[:-1])
    return [(int(start), int(end - start)) for start, end in zip(edges[0::2], edges[1::2], strict=True)
            if end - start >= MIN_EVENT_FRAMES]


def either_view(predictions):
    """One row per pair and frame: trophallaxis if the clip of either bee is labelled so.

    Rows with ``perspective == 1`` come from the clip of the higher-numbered bee, with the
    two ids swapped. ``prob_1`` becomes the higher of the two clips' probabilities.
    """
    if predictions.empty:
        return predictions
    keys = [*CONTACT, "frame"]
    first = predictions[predictions["perspective"] == 0]
    second = predictions[predictions["perspective"] == 1].rename(columns={"id1": "id2", "id2": "id1"})
    both = first.merge(second[[*keys, "prob_1", "predicted_label"]], on=keys, how="outer",
                       suffixes=("", "_other"), validate="one_to_one")
    if both[["prob_1", "prob_1_other"]].isna().any(axis=None):
        raise ValueError("the two clips of a pair do not cover the same frames")
    both["predicted_label"] = both[["predicted_label", "predicted_label_other"]].eq(1).any(axis=1).astype(int)
    both["prob_1"] = both[["prob_1", "prob_1_other"]].max(axis=1)
    return both.drop(columns=["prob_1_other", "predicted_label_other"])
