"""Run the recipes with Mosaic and read the classifier's predictions."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from mosaic.core.dataset import open_dataset
from mosaic.core.pipeline.graph import plan_pipeline
from mosaic.core.pipeline.graph.model import Recipe
from mosaic.core.pipeline.graph.run import run_pipeline
from mosaic.core.pipeline.index import feature_rows
from mosaic.core.pipeline.parallelism import ParallelSettings
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.scope import Scope

from . import settings as S

RECORD = "02_detection.json"
HEAD_KEYPOINT = ["poseX0", "poseY0"]


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def has_pose(path):
    """Whether a converted trial has pose keypoints, which the clips need."""
    return set(HEAD_KEYPOINT) <= set(pq.read_schema(path).names)


def trials(ds, name):
    """The ``(group, sequence)`` of every converted trial with pose that recipe *name* applies to."""
    return sorted({(str(row.group), str(row.sequence)) for row in tracks_rows(ds).itertuples()
                   if (row.sequence in S.LOW_RESOLUTION) == (name == "detect_1280x720")
                   and has_pose(ds.resolve_path(row.abs_path))})


def run_steps(ds, recipe, entries=None, *, run=True, workers=1):
    """``{step: {"run_id", "storage"}}`` of *recipe*, computing the missing steps if *run*."""
    recipe = Recipe.model_validate(recipe)
    scope = Scope(entries=entries) if entries else None

    def plan():
        found = plan_pipeline(ds, recipe, scope=scope, ignore_unavailable=True)
        if found.problems:
            raise SystemExit(f"Mosaic cannot run this recipe: {found.problems}")
        return found.steps, [step.step_id for step in found.steps if step.status != "complete"]

    steps, missing = plan()
    if missing and run:
        run_pipeline(ds, recipe, scope=scope, owner="troph",
                     parallel=ParallelSettings(workers=workers, mode="process") if workers > 1 else None)
        steps, missing = plan()
    if missing:
        raise SystemExit(f"steps not complete: {missing}")
    return {step.step_id: {"run_id": step.run_id, "storage": step.storage_name} for step in steps}


def detect(paths, *, last="feral", run=True):
    """The trials and steps of each recipe, up to *last*: ``{recipe: {"trials", "steps"}}``."""
    ds = open_dataset(paths.manifest)
    passes = {}
    for name in S.RECIPES:
        if entries := trials(ds, name):
            print(f"{name}: {len(entries)} trials", flush=True)
            steps = run_steps(ds, S.recipe(name, last), entries, run=run)
            passes[name] = {"trials": entries, "steps": steps}
    return passes


def predictions(paths):
    """Yield ``(group, sequence, table)`` for every trial of the detection recorded by 02_infer.py."""
    ds = open_dataset(paths.manifest)
    for found in json.loads((paths.outputs / RECORD).read_text())["passes"].values():
        feral = found["steps"]["feral"]
        rows = feature_rows(ds, feral["storage"], run_id=feral["run_id"])
        files = {(str(r.group), str(r.sequence)): r.abs_path for r in rows.itertuples()}
        for group, sequence in found["trials"]:
            yield group, sequence, pd.read_parquet(ds.resolve_path(files[group, sequence]))
