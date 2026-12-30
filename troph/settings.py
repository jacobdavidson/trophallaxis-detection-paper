"""The paper's settings, the Mosaic recipes and your folders."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = json.loads((ROOT / "settings/paper.json").read_text())
FPS = PAPER["fps"]
MIN_EVENT_FRAMES = PAPER["min_event_frames"]
LOW_RESOLUTION = PAPER["low_resolution_sequences"]
RECIPES = ("detect", "detect_1280x720")
CLASS_NAMES = {0: "other", 1: "troph"}


@dataclass
class Paths:
    """The folders and files of paths.yaml."""

    dataset: Path
    outputs: Path
    tracks_source: Path | None = None
    videos_source: Path | None = None
    treatment: Path | None = None

    @property
    def manifest(self):
        return self.dataset / "dataset.yaml"

    @property
    def model(self):
        return (self.dataset / CLASSIFIER["model_dir"]).resolve()


def load_paths():
    """Read paths.yaml, or the file named by TROPH_PATHS. Relative paths start at its folder."""
    file = Path(os.environ.get("TROPH_PATHS", ROOT / "paths.yaml")).expanduser().resolve()
    values = yaml.safe_load(file.read_text())
    return Paths(**{k: (file.parent / Path(v).expanduser()).resolve() for k, v in values.items() if v})


def recipe(name="detect", last="feral"):
    """The Mosaic recipe in recipes/<name>.recipe.json, up to the step *last*."""
    recipe = json.loads((ROOT / f"recipes/{name}.recipe.json").read_text())
    names = [step["id"] for step in recipe["steps"]]
    return {**recipe, "steps": recipe["steps"][: names.index(last) + 1]}


CLASSIFIER = recipe()["steps"][-1]["params"]
