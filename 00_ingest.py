"""Create the Mosaic dataset, convert the TRex tracks to pixels and check them.

Reads ``<trial>_fish<N>.npz`` (newer TRex versions: ``_id<N>``) from ``tracks_source`` and ``<trial>.mp4`` from
``videos_source``. The trial name up to its first ``_`` is its treatment group. Saves the
trials of each recipe as a Mosaic selection with the recipe's name.
"""
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mosaic.core.dataset import new_dataset_manifest, open_dataset
from mosaic.core.manifest import MediaScanSource, TracksScanSource
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.selections import SelectionExists, save_selection

from troph import settings as S
from troph.pipeline import HEAD_KEYPOINT, has_pose, run_steps, trials

HEAD = ["X#head", "Y#head"]
MARGIN_PX = 50  # tracked positions may lie slightly outside the frame
MIN_MEDIAN_X_PX = 50  # below this the positions are in cm (the dish spans 5-20 cm)
MAX_HEAD_DISTANCE_PX = 100  # from the head position, which centres the clips, to the head keypoint


def declare(ds, source):
    """Add *source* to the dataset, or confirm that it already lists the same files."""
    current = {s.id: s for s in getattr(ds.manifest.sources, source.kind)}.get(source.id)
    if current is None:
        ds.add_scan_source(source)
    elif (current.path, tuple(current.files)) != (source.path, tuple(source.files)):
        raise SystemExit(f"The dataset was made from other {source.kind} files. Use a new dataset folder.")


def table_problems(sequence, path):
    """``(cm_per_pixel, problems)`` of one trial's table."""
    needed = [*HEAD, *HEAD_KEYPOINT, "ANGLE", "cm_per_pixel"]
    absent = sorted(set(needed) - set(pq.read_schema(path).names))
    if absent:
        return None, [f"no columns {absent}"]
    table = pq.read_table(path, columns=needed).to_pandas()
    problems = []
    head = table[HEAD].to_numpy(float)
    if not np.nanmedian(head[:, 0]) >= MIN_MEDIAN_X_PX:
        return None, ["head positions are missing or in cm, not px"]
    low, high = np.nanmin(head, axis=0), np.nanmax(head, axis=0)
    if (low < -MARGIN_PX).any() or (high > np.array(S.PAPER["frame_size_px"]) + MARGIN_PX).any():
        problems.append(f"head positions span {low.round()} to {high.round()} px, outside the frame")
    distance = np.nanmedian(np.hypot(*(head - table[HEAD_KEYPOINT].to_numpy(float)).T))
    if distance > MAX_HEAD_DISTANCE_PX:
        problems.append(f"head position {distance:.0f} px from the head keypoint")
    scales = table["cm_per_pixel"].dropna().unique()
    if len(scales) != 1:
        return None, [*problems, f"{len(scales)} values of cm_per_pixel"]
    smallest, largest = S.PAPER["cm_per_pixel_range"]
    exempt = sequence in S.LOW_RESOLUTION or sequence in S.PAPER["cm_per_pixel_exceptions"]
    if not exempt and not smallest <= scales[0] <= largest:
        problems.append(f"cm_per_pixel {scales[0]:.5f} outside {smallest}-{largest}")
    return float(scales[0]), problems


def check_tracks(ds, run_id):
    """``{sequence: cm_per_pixel}`` of the trials with pose keypoints; exits listing every problem."""
    scales, problems = {}, []
    rows = tracks_rows(ds)
    for row in rows[rows["run_id"] == run_id].itertuples():
        path = ds.resolve_path(row.abs_path)
        if has_pose(path):
            scales[row.sequence], found = table_problems(row.sequence, path)
            problems += [f"{row.sequence}: {problem}" for problem in found]
    if problems:
        raise SystemExit("Problems in the tracks:\n  " + "\n  ".join(problems))
    if not scales:
        raise SystemExit("No trial has pose keypoints, which the clips need.")
    return scales


def main():
    paths = S.load_paths()
    tracks = {}
    for path in sorted(paths.tracks_source.glob("*.npz")):
        if match := re.fullmatch(r"(.+)_(?:fish|id)\d+", path.stem):
            tracks.setdefault(match[1], []).append(path.name)
    videos = {path.stem: path.name for path in paths.videos_source.iterdir() if path.suffix.lower() == ".mp4"}
    unusable = [s for s in tracks if s not in videos or not re.match(S.PAPER["group_pattern"], s)]
    if unusable or not tracks:
        raise SystemExit(f"No tracks found, or trials without a video or a group: {unusable}")
    print(f"{len(tracks)} trials", flush=True)

    if not paths.manifest.exists():
        new_dataset_manifest(paths.dataset.name, paths.dataset)
    ds = open_dataset(paths.manifest)
    declare(ds, TracksScanSource(
        id="trex-npz", path=str(paths.tracks_source), src_format="trex_npz",
        files=tuple(name for names in tracks.values() for name in names), group_pattern=S.PAPER["group_pattern"]))
    declare(ds, MediaScanSource(
        id="videos", path=str(paths.videos_source), files=tuple(videos[s] for s in sorted(tracks))))
    ds = open_dataset(paths.manifest)
    ds.scan_tracks()
    ds.scan_media()
    convert = run_steps(ds, S.recipe(last="convert"), workers=4)["convert"]["run_id"]
    # The videos take their group from the converted tracks, so they are indexed again.
    ds = open_dataset(paths.manifest)
    ds.scan_media()
    media = pd.read_csv(ds.get_root(ds.resolve_media_root()) / "index.csv", dtype={"sequence": str})
    unindexed = set(tracks) - set(media.loc[media["group"].notna(), "sequence"])
    if unindexed:
        raise SystemExit(f"Videos not indexed (is ffprobe on PATH?): {sorted(unindexed)}")

    scales = pd.Series(check_tracks(ds, convert), name="cm_per_pixel").rename_axis("sequence")
    paths.outputs.mkdir(parents=True, exist_ok=True)
    scales.to_csv(paths.outputs / "00_cm_per_pixel.csv")
    for name in S.RECIPES:
        if entries := trials(ds, name):
            try:
                save_selection(ds, name, entries, note=f"Trials of recipes/{name}.recipe.json")
            except SelectionExists:
                pass  # from an earlier run on the same files
    print(f"{len(scales)} trials converted and checked")
    if skipped := sorted(set(tracks) - set(scales.index)):
        print("skipped, no pose keypoints:", skipped)


if __name__ == "__main__":
    main()
