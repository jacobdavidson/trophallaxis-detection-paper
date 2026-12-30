# Trophallaxis detection in honeybee videos

Detects trophallaxis between pairs of bees in top-view videos. A filter on the tracks selects candidate contacts, and a video classifier ([FERAL](https://github.com/Skovorp/feral)) labels every frame of each candidate. This repository trains the classifier, applies it to all trials, exports the events and evaluates them. The steps run with [Mosaic](https://github.com/EcodylicScience/mosaic).

The method builds on an earlier project in the BioroboticsLab, [trophollaxis_behavior_detection](https://github.com/BioroboticsLab/trophollaxis_behavior_detection), which first combined a filter on the tracks with FERAL to detect trophallaxis in these recordings. This is a new implementation, using more training data and using Mosaic to drive the different steps.

![A video of two bees next to the clips centred on each of them, with a label that appears while trophallaxis is detected](images/detection.gif)

## Method

1. **Candidate contacts** (step `pairs` of the recipe). A point 15 px (0.2 cm) in front of each head must lie within 40 px (0.55 cm) of the other bee's, with the bees facing each other to within 80°. Gaps under 0.5 s are bridged, and contacts of at least 5 s are kept, with 10 frames added at each end.
2. **Clips** (`crop_smooth`, `crops`). Each candidate gives two clips, one per bee: 80 × 80 px (1.1 cm), centred 22 px in front of the head and rotated to the bee's heading. Head position and heading are smoothed first (11-frame median, then a 25-frame Savitzky-Golay filter). Clips are greyscale with CLAHE.
3. **Classifier** (`settings/feral_training.json`). FERAL with a V-JEPA 2 ViT-L backbone, trained for 10 epochs on 198 scored candidates. The final weights are the exponential moving average.
4. **Events**. A frame is trophallaxis if the classifier detects it in the clip of either bee. An event is at least 50 consecutive such frames (1 s) within one candidate, counted once per pair.

![The steps for one candidate: the pair in the dish, the clips of both bees at six moments, and a timeline of the detected and scored trophallaxis](images/detection.png)

*One test candidate (OCI_18, bees 1 and 2). It is an example where the classifier closely matches the scoring; the table below gives the overall performance.*

In the paper's 116 trials this gives 2,465 events from 3,990 candidates. On 105 test candidates from 14 trials not used for training:

| | Value | 95% interval |
| --- | --- | --- |
| Precision | 0.86 | 0.76–0.93 |
| Recall | 0.76 | 0.65–0.85 |
| F1 | 0.81 | 0.72–0.87 |
| Predicted / scored time | 0.89 | 0.77–1.00 |

F1 ranges from 0.46 (OLE) to 0.96 (OCIO4) across treatments, but each treatment has only 15 test candidates, so these differences are uncertain. The test labels were made by correcting the predictions of an earlier classifier, so they may be biased towards it.

## Scored candidates

`annotations/candidates.csv` lists the 303 scored candidates, with first and last frame (inclusive). `annotations/scored_bouts.csv` lists the trophallaxis bouts scored in them. All other frames of a candidate were scored as no trophallaxis.

The `reason` column says how a candidate was chosen:

| Reason | Set | Candidates | |
| --- | --- | --- | --- |
| `first_round` | train | 111 | From four hex trials |
| `random` | train | 28 | 4 per treatment |
| `uncertain` | train | 42 | 6 per treatment, where the first classifier was least certain |
| `classifiers_disagreed` | train | 17 | From three OLEOCI trials where two versions of the first classifier disagreed |
| `random` | test | 105 | 15 per treatment, from two trials each |

## Setup

You need the videos, the tracks from [TRex](https://trex.run), the table of scent treatments and, to skip training, the [classifier weights](https://huggingface.co/jacobdavidson/trophallaxis-feral-vjepa2). The archive locations of the other files are pending.

There is one track file per bee, such as `OCI_6_fish0.npz` for bee 0 of trial OCI_6. The TRex version used here calls every tracked animal `fish`. Newer versions write `id0` in place of `fish0`, and `00_ingest.py` reads both.

Use Python 3.13, `ffprobe` on PATH, and a CUDA GPU for training and detection:

```sh
python -m pip install -r requirements.txt
python -m pip uninstall -y opencv-python
python -m pip install --no-deps --force-reinstall opencv-python-headless==5.1.0.95
```

The last two lines replace the OpenCV build that FERAL installs with the one used for the paper. Decoder and OpenCV versions can change the clips slightly. The pinned versions are those of the paper's detection run.

Copy `paths.example.yaml` to `paths.yaml` and set your folders, outside this repository.

To use the paper's classifier, download it into the folder named by `model_dir` in the two recipes, which is relative to the dataset folder (`DATASET`):

```sh
hf download jacobdavidson/trophallaxis-feral-vjepa2 model_best.pt config.json \
  --local-dir DATASET/../troph_px_training/models/feral/steady_round2_ema
```

If you train your own classifier, give it its own `model_dir` and `outputs` folder: Mosaic identifies a classifier by its folder, so new weights in the same folder would keep the old predictions. `verify.py` needs the original `model_dir`. FERAL downloads its V-JEPA 2 backbone from Hugging Face.

## Run

```sh
python 00_ingest.py     # convert and check the tracks
python 01_train.py      # train the classifier (skip to use the published weights)
python 02_infer.py      # find the contacts, cut the clips and classify them
python 03_export.py     # write the event tables
python 04_evaluate.py   # compare with the scored test candidates
```

Finished steps are not computed again. The exported tables are described in [TABLES.md](TABLES.md).

`python verify.py` checks a dataset that already holds the paper's clips, weights and predictions. It compares the training inputs, the weights, the Mosaic run IDs and every exported table with `settings/reference.json`, and needs no GPU. Training again gives slightly different weights, so its predictions will differ slightly too.

## The Mosaic recipes

`recipes/detect.recipe.json` is the whole detection in one file, from the TRex tracks to a label for every frame. `recipes/detect_1280x720.recipe.json` is the same for the three trials recorded at 1280 × 720 instead of 1920 × 1080 (OLE_1, OLE_2 and hex_2). A bee is smaller in pixels there, so four values are scaled by 0.68.

| Step | Does |
| --- | --- |
| `convert` | TRex files to tracks in pixels |
| `smooth` | Smooths the tracks for finding contacts |
| `pairs` | Finds the candidate contacts |
| `crop_smooth` | Smooths head position and heading for the clips |
| `crops` | Cuts one clip per bee and candidate |
| `feral` | Labels every frame of each clip |

`02_infer.py` runs both recipes. Mosaic's own commands do the same (`@detect` is the list of trials that `00_ingest.py` saves):

```sh
mosaic pipeline show -r @recipes/detect.recipe.json    # the steps and what each one reads
mosaic pipeline plan -m DATASET/dataset.yaml -r @recipes/detect.recipe.json --entry @detect    # what is done, what is missing
mosaic pipeline run -m DATASET/dataset.yaml -r @recipes/detect.recipe.json --entry @detect
```

Mosaic names each step's output with a run ID made from its parameters and the run IDs of the steps it reads. The same IDs therefore mean the same method, and a changed parameter gives new IDs from that step on while the earlier steps are reused. The IDs of the paper are in `settings/reference.json`.

Two parts are not in the recipes. Training is in `01_train.py`, because Mosaic's own training step, without a validation set, keeps the last epoch's weights and not their moving average. The events are found in `03_export.py`, from the recipes' output.

## Files

| File | Contents |
| --- | --- |
| `annotations/` | The scored candidates and the bouts scored in them |
| `recipes/` | The two Mosaic recipes, with every parameter of the detection |
| `settings/paper.json` | Details of the recordings, and the shortest event |
| `settings/feral_training.json` | FERAL's training configuration |
| `troph/settings.py` | Reads the settings, the recipes and `paths.yaml` |
| `troph/pipeline.py` | Runs the recipes, reads the predictions |
| `troph/training.py` | Turns the scored candidates into training labels |
| `troph/events.py` | The event rule: combines the two clips and finds the events |

## Use with your own recordings

The classifier has only been tested on the recordings of this paper: honeybees in a dish, seen from above, at 50 frames per second and about 0.0132 cm per pixel. Score some of your own clips before you rely on it.

1. Track the bees with TRex, with pose keypoints. Name the videos `<group>_<trial>.mp4` and the tracks `<group>_<trial>_id<N>.npz`. For other tracking software, see below.
2. In `settings/paper.json`, set the frame size, the frame rate, the shortest event in frames and the `cm_per_pixel` range, and empty the lists `low_resolution_sequences` and `cm_per_pixel_exceptions`.
3. In `recipes/detect.recipe.json`, change what depends on your recordings:

| Step | Parameters | Change if |
| --- | --- | --- |
| `pairs` | `px_scale` | A bee has another size in pixels. It multiplies `shift_dist` and `max_dist` |
| `crops` | `crop_size`, `center_offset_px`, `clahe_tile_px` | The same. The recipe for 1280 × 720 shows an example |
| `pairs` | `min_run_frames`, `morphological_structure_size`, `frame_padding` | The frame rate is not 50 |
| `smooth`, `crop_smooth` | `savgol_window`, `median_window` | The frame rate is not 50 |
| `crops` | `pose`, `heading_points` | Your keypoints differ. Keypoint 0 must be the head |
| `feral` | `model_dir` | You use another classifier |

4. Run `00_ingest.py`, `02_infer.py` and `03_export.py`. After changing a parameter, run `02_infer.py` again. Only the steps that depend on it are computed again.

**Other tracking software.** This paper used TRex, but Mosaic also converts tracks from DeepLabCut, SLEAP, idtracker.ai, Ultralytics (YOLO), NWB files and others. `00_ingest.py` only reads TRex files, so create the dataset and declare your files with Mosaic's own commands. In the recipe, set `source_format` in `convert`, and replace the columns that only TRex provides: `X#head` and `Y#head` (head position) and `ANGLE` (heading). The clips need body keypoints, so tracks with positions alone are not enough. We have only tested the method with TRex.

To train on your own clips, replace the two files in `annotations/`, give the recipe a new `model_dir` and run `01_train.py`.

## Citation

If you use this code, please cite the paper (link to follow).

## License

MIT. See [LICENSE](LICENSE). The classifier weights are also MIT; they are a fine-tuned version of Meta's V-JEPA 2, whose notice is in the model repository. Mosaic, which runs the steps, is AGPL-3.0 and is installed separately.
