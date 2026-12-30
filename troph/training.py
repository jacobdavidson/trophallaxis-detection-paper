"""The scored candidates and the inputs of the classifier's training."""
import json

import numpy as np
import pandas as pd

from . import settings as S
from .pipeline import detect


def load_candidates():
    """The scored candidates, each with ``troph``: one boolean per frame, true inside a scored bout."""
    candidates = pd.read_csv(S.ROOT / "annotations/candidates.csv")
    bouts = pd.read_csv(S.ROOT / "annotations/scored_bouts.csv")
    labels, used = [], 0
    for row in candidates.itertuples():
        frames = np.arange(row.start_frame, row.end_frame + 1)
        inside = bouts[(bouts["sequence"] == row.sequence) & (bouts["bee1"] == row.bee1) & (bouts["bee2"] == row.bee2)
                       & (bouts["start_frame"] >= row.start_frame) & (bouts["end_frame"] <= row.end_frame)]
        labels.append(np.any([(frames >= b.start_frame) & (frames <= b.end_frame) for b in inside.itertuples()], axis=0)
                      if len(inside) else np.zeros(len(frames), dtype=bool))
        used += len(inside)
    if used != len(bouts):
        raise ValueError(f"{len(bouts) - used} scored bouts lie in no candidate")
    return candidates.assign(troph=labels)


def training_inputs(paths, *, run=True):
    """FERAL's configuration and labels: both clips of every scored candidate, cut if missing and *run*."""
    crops = {name: found["steps"]["crops"] for name, found in detect(paths, last="crops", run=run).items()}
    labels, splits = {}, {"train": [], "val": [], "test": []}
    for row in load_candidates().itertuples():
        step = crops["detect_1280x720" if row.sequence in S.LOW_RESOLUTION else "detect"]
        for bee in (row.bee1, row.bee2):
            clip = (f"features/{step['storage']}/{step['run_id']}/{row.sequence}_pair_{row.bee1}_{row.bee2}_"
                    f"{row.start_frame}--{row.end_frame}_id_{bee}.mp4")
            if not (paths.dataset / clip).exists():
                raise SystemExit(f"missing clip of a scored candidate: {clip}")
            labels[clip] = row.troph.astype(int).tolist()
            splits[row.set].append(clip)
    config = json.loads((S.ROOT / "settings/feral_training.json").read_text())
    config["data"]["prefix"] = str(paths.dataset)
    return config, {
        "class_names": {str(value): name for value, name in S.CLASS_NAMES.items()},
        "is_multilabel": False,
        "labels": labels,
        "splits": {name: sorted(clips) for name, clips in splits.items()},
    }
