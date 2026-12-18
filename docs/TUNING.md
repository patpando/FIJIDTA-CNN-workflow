# Parameter tuning (`ebmn tune`)

Choose FIJIDTAcc and CNN settings on part of your images, then check them on images that played no
part in the choice. This is what a reviewer means by *k-fold cross-validation with random search on
80% of the data, results reported on the held-out 20%*. It also answers the plainer question "are the
default settings good enough for my images?".

## What it scores against

The ground truth is **your own judgement**, not FIJIDTAcc's output:

| Stage | Ground truth | Score (default first) |
|---|---|---|
| `fijidtacc` | your Good/Bad call for each EB you marked | balanced accuracy of FIJIDTAcc's G vs not-G; also kappa, precision and recall of G |
| `detect` | your marks (every EB in the image marked) | F1 of detections within `--match-px` of a mark (one to one); also precision, recall |

Scoring FIJIDTAcc against FIJIDTAcc would be circular: the settings that made the output always win.
The golden test's `expected.csv` locks FIJIDTAcc's numbers so they cannot change by accident; it is
not ground truth. Without your Good/Bad calls `ebmn tune fijidtacc` reports **robustness** instead:
how much the share of Good EBs and each EB's area move across the search space.

Your Good/Bad calls usually come from FIJIDTAcc tables you checked by hand (post-processing: the EB
stacks where you changed G to B or back). Those calls were made while looking at FIJIDTAcc's default
selections, which can pull a little towards the defaults; say so in the methods.

## How it works

1. **Split by image.** 20% of the images, per group (strain, condition), are locked away as the
   test set in `split.csv`. Every later run in the same output folder reuses that file. Splitting by
   image keeps EBs from one field of view out of both sides.
2. **Random search.** Trial 0 is the settings you start from. The others are drawn at random from
   the search space. The default FIJIDTAcc space spans the macro's own sweep values (lines 88-110 of
   `20250511_FIJIDTAccV1A.ijm`).
3. **k-fold cross-validation** on the other 80%. The images are dealt into k folds (5 by default),
   balanced across groups, and each trial is scored on each fold. FIJIDTAcc and the CNN thresholds are
   not fitted to data, so the folds measure how much a score changes from one set of images to
   another. That spread is what says whether one setting is really better.
4. **Pick** the best mean score. If your starting settings are within one standard error of it, the
   report says to keep them (the one-standard-error rule).
5. **Test.** Starting and best settings are scored on the locked images, with a 95% bootstrap
   interval over images for the difference. `test_log.csv` counts each look at the test set. Report
   the first look. If you change the search after looking, the test set is no longer untouched.

## What can be tuned

FIJIDTAcc (`fijidtacc:` in a config, all in microns unless noted):

| Setting | Macro name | Default | Default search range |
|---|---|---|---|
| `line_width_um` | lineWidth_um | 0.85 | 0.17-1.53 |
| `min_circle_radius_um` | minCirc_um | 0.5 | 0.34-2 |
| `z_search_um` | zVol_um | 9 | 1, 3, 5, 7, 9, 11 |
| `box_um` | boxmicrons | 8.5 | 6-11 |
| `min_circularity` | circularity | 0.5 | 0.3-0.8 |
| `watershed_bias` | Wbias | 0.25 | 0-0.4 |
| `gaussian_sigma` (pixels) | gaussianSigma | 0 | 0, 0.5, 1 |
| `threshold_method` | threshSweep / thresholdMethod | DTA | DTA or one of ImageJ's 13 methods |

The last three are constants in the macro (not in its dialog), so only the Python engine can change
them. Fiji refuses a config that changes them. ImageJ's auto threshold methods are ported in
`ebmn/autothreshold.py` and give the same thresholds as ImageJ 1.54f (`tests/test_autothreshold.py`).
The Gaussian blur is close to ImageJ's but not bit-identical. The saturation value (4095) is fixed by
the camera, so it is not tuned.

CNN detection (`detect:`): `threshold` 0.3-0.98 and `nms_iou` 0.05-0.6. The network runs once per
image and the thresholds are applied to its window scores. Training settings (learning rate,
epochs) are not searched yet: each trial would mean training k models.

Use your own space with `--space space.yaml`, in the same form:

```yaml
fijidtacc:
  line_width_um: {uniform: [0.5, 1.2]}
  z_search_um: {choice: [5, 7, 9]}
  threshold_method: {choice: [DTA, Otsu, Li]}
```

## Run it

```
# from FIJIDTAcc tables you corrected by hand (Quality = your call), and the images they came from
ebmn tune fijidtacc --tables results/*.csv --images data/ -o tune_fijidtacc --trials 200 --jobs 8

# or from a labels CSV: image_path, x, y, slice, quality (G/B), group (default: the image's folder)
ebmn tune fijidtacc --labels labels.csv -o tune_fijidtacc

# CNN thresholds against your marks
ebmn tune detect --labels marks.csv -w weights/my_cnn.pth -o tune_detect
```

The output folder has `report.md` (tables and a methods paragraph), `best_config.yaml` (a preset:
`ebmn measure data/ out/ -c tune_fijidtacc/best_config.yaml`), and the per-EB and per-fold CSVs
behind them. `--no-test` cross-validates without opening the test images.

Time: the Python engine measures about 10 EBs a second on one core. 200 trials over 300 EBs is
about 1.5 hours on one core, or 12 minutes with `--jobs 8`.
