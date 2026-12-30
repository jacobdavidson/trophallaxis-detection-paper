"""Check a dataset that holds the paper's clips, classifier and predictions. Needs no GPU.

Compares the training inputs, the weights, the Mosaic run IDs and every exported table
with settings/reference.json. Computes no pipeline step and leaves the dataset as it is.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from troph.pipeline import RECORD, file_sha256
from troph.settings import RECIPES, ROOT, load_paths, recipe
from troph.training import training_inputs

REFERENCE = json.loads((ROOT / "settings/reference.json").read_text())


# The only parameters that differ between the two recipes.
SCALED = {"pairs": {"px_scale"}, "crops": {"crop_size", "center_offset_px", "clahe_tile_px"}}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(label, actual, expected):
    if actual != expected:
        raise SystemExit(f"MISMATCH {label}: {actual} (expected {expected})")
    print("matched", label, flush=True)


def main():
    paths = load_paths()
    if paths.treatment is None:
        raise SystemExit("Set treatment in paths.yaml: the exported tables use it.")
    differ = {}
    for step, small in zip(*(recipe(name)["steps"] for name in RECIPES), strict=True):
        if names := {name for name, value in step["params"].items() if small["params"][name] != value}:
            differ[step["id"]] = names
    check("parameters that differ between the recipes", differ, SCALED)
    config, labels = training_inputs(paths, run=False)
    del config["data"]["prefix"]
    check("training configuration", digest(config), REFERENCE["training_config_sha256"])
    check("training labels", digest(labels), REFERENCE["labels_sha256"])

    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out / "paths.yaml").write_text(yaml.safe_dump(
            {"dataset": str(paths.dataset), "outputs": folder, "treatment": str(paths.treatment)}))
        for command in (["02_infer.py", "--check"], ["03_export.py"], ["04_evaluate.py"]):
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                           env={**os.environ, "TROPH_PATHS": str(out / "paths.yaml")})
        record = json.loads((out / RECORD).read_text())
        # The released file holds the same weights as the one written by the training,
        # without the path of the training data.
        check("classifier weights", record["weights_sha256"] in REFERENCE["weights_sha256"].values(), True)
        for name, expected in REFERENCE["passes"].items():
            found = record["passes"][name]
            check(f"{name} run IDs", {k: v["run_id"] for k, v in found["steps"].items()}, expected["run_ids"])
            check(f"{name} trials", digest(found["trials"]), expected["entries_sha256"])
        for name, expected in REFERENCE["tables"].items():
            check(name, file_sha256(out / name), expected)
    print("Everything matches the paper.")


if __name__ == "__main__":
    main()
