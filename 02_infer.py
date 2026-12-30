"""Run the recipes: find the candidate contacts, cut their clips and classify every frame."""
import argparse
import json

from troph.pipeline import RECORD, detect, file_sha256
from troph.settings import load_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compute nothing; stop if a step is missing.")
    args = parser.parse_args()
    paths = load_paths()
    record = paths.outputs / RECORD
    # Mosaic identifies a classifier by its folder, so it would keep the old predictions
    # if the weights in that folder were replaced.
    weights = file_sha256(paths.model / "model_best.pt")
    if record.exists() and json.loads(record.read_text())["weights_sha256"] != weights:
        raise SystemExit(f"{record} was made with other weights. Give each classifier its own model_dir "
                         "in the recipes and its own outputs folder.")
    paths.outputs.mkdir(parents=True, exist_ok=True)
    passes = detect(paths, run=not args.check)
    record.write_text(json.dumps({"weights_sha256": weights, "passes": passes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
