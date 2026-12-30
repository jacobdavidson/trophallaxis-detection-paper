"""Train the classifier on the scored training candidates.

Cuts the clips of every trial first (02_infer.py classifies the same clips). FERAL then
trains for a fixed number of epochs without a validation set. The classifier is the
exponential moving average of the weights after the last epoch, saved as
``model_best.pt`` in the ``model_dir`` of the recipes. An interrupted run resumes.

This is not a Mosaic recipe because Mosaic's own training step, without a validation
set, keeps the last epoch's weights and not their moving average.
"""
import json
import shutil

import pandas as pd
from mosaic.behavior.feature_library.feral_feature import FeralFeature, train_feral

from troph import settings as S
from troph.training import training_inputs


def main():
    paths = S.load_paths()
    if paths.model.exists() and any(paths.model.iterdir()):
        raise SystemExit(f"{paths.model} already holds a classifier")
    config, labels = training_inputs(paths)
    print("clips:", {name: len(clips) for name, clips in labels["splits"].items()})
    fit = paths.outputs / "01_train"
    fit.mkdir(parents=True, exist_ok=True)
    for name, value in {"config.json": config, "feral_labels.json": labels}.items():
        if (fit / name).exists() and json.loads((fit / name).read_text()) != value:
            raise SystemExit(f"{fit} holds a training run with another {name}; use another outputs folder")
        (fit / name).write_text(json.dumps(value) + "\n")

    classes = sorted(S.CLASS_NAMES)
    splits = {name: labels["splits"][name] for name in ("train", "test")}
    _, _, epochs = train_feral(config, {**labels, "splits": splits}, class_values=classes,
                               run_root=fit, progress_callback=None)
    pd.DataFrame(epochs).to_csv(fit / "summary.csv", index=False)
    (fit / "feral_config.json").write_text(json.dumps({
        "cfg": config, "class_values": classes, "class_names": labels["class_names"], "is_multilabel": False,
        "inference_autocast": S.CLASSIFIER["inference_autocast"], "version": FeralFeature.version,
    }, indent=2) + "\n")
    paths.model.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "feral_labels.json", "feral_config.json", "summary.csv"):
        shutil.copyfile(fit / name, paths.model / name)
    shutil.copyfile(fit / "model_ema.pt", paths.model / "model_best.pt")
    print("classifier:", paths.model)


if __name__ == "__main__":
    main()
