# CLAUDE.md: context for AI assistants working in this repo

## What this is
A framework for measuring **extranuclear DNA bodies**: chromatin extrusion bodies (EBs) in
*Tetrahymena thermophila*, micronuclei (MN) in mammalian cells, and other such bodies. They are
structurally similar, so they are one object type. Settings are three independent choices in
`configs/`: **body type** (`bodies/eb.yaml`, `mn.yaml`, `other.yaml`), **objective**
(`objectives/40x.yaml`, `63x.yaml`: magnification only; NA, immersion and pixel size are never
guessed, they come from the file or the user) and **microscope**
(`microscopes/widefield.yaml`, `confocal.yaml`: PSF model, detector range), layered on
`base.yaml` by `ebmn/config.py`. Presets such as `tetrahymena_eb_40x.yaml` just name the three.
This is Patrick Pando's thesis work (WWU, Lee lab).

Pipeline: **detect** (CNN1 patch classifier) → **review** points → **measure** (FIJIDTAcc
macro) → **segment** (U-Net trained on FIJIDTAcc masks) → **stats**.

## Layout
- `fiji/20250511_FIJIDTAccV1A.ijm`: FIJIDTAcc exactly as released in
  [patpando/FIJIDTA](https://github.com/patpando/FIJIDTA) (commit ed20c1d). **Never edit it**;
  a test checks its hash. FIJIDTA itself is the published method and stays untouched.
- `fiji/20250511_FIJIDTAccV1A_headless.ijm`: the same macro plus a headless mode. With a
  `key=value;...` argument it skips the dialogs (`ebmn/fiji_bridge.py`); without one it behaves
  like the original. It also carries reviewed fixes that leave the golden numbers unchanged
  (`fiji/HEADLESS_FIXES.md`).
- `ebmn/fijidtacc.py`: FIJIDTAcc's **Python engine** (default; Fiji stays selectable with
  `fijidtacc: engine: fiji`, `ebmn measure --engine fiji` or the app's *Measure with*). Follows the
  headless macro function by function on the ImageJ routines ported in `ebmn/ijport.py` (line
  profiles, Create Selection outlines, perimeters, EDM/MaximumFinder Watershed), so the golden table
  is identical. Quirks it reproduces on purpose are in `fiji/PYTHON_ENGINE.md` (macro `^` is XOR,
  split pieces' RECTANGLE perimeters, `d2s(x, 0)` rounds half up). `ijport` works on whole arrays where it can; keep the order of
  additions and the float32 / float64 steps, or the last digit changes (a test compares with the point-by-point loop). It gets a copy
  of the DAPI channel alone (`fiji_bridge.measured_copy`), Fiji the whole stack. FIJIDTAcc's EB image stacks
  (`smallImgs/`, `bigImgs/`) still come only from Fiji.
- `docs/MACRO_VS_PYTHON.md`: each macro step next to its Python code, and the per-EB comparison of both
  engines from `scripts/compare_engines.py` (values and selection pixels). `docs/PROTOCOL.md`: the lab
  protocol for users; keep it in step with the README when the app changes. `docs/APP_GUIDE.md`: picture guide to every
  button; pictures by `scripts/make_guide_pictures.py` (made-up stacks, numbers drawn on the real widgets). When buttons
  change, run it again and keep the numbered lists in the same order.
- `fiji/FIJIMacroCoordResults2Overlay.ijm`: puts CSV points on images as overlays for review.
- `ebmn/io.py`: the **one CSV format** (`ebmn-points v1`) every stage reads and writes, plus
  readers for older formats (CNN inference CSV, `TestMake.csv`, FIJIDTAcc results table).
- `ebmn/preprocess.py`, `ebmn/detect_cnn.py`: CNN1 ported from `CNN1EBClassifier.ipynb`.
- `ebmn/overlay.py`: read/write Fiji point overlays in TIFFs (how "premarked" images are made).
- `ebmn/ui/`: napari dock widget (`widget.py`), Qt-free layer conversions (`convert.py`), the loading window (`loading.py`: `Loading`, `loading.step`, `@loading.while_`; draws without taking input) and draggable cell-outline
  points (`outline.py`: handles on the full outline, `cells.Outline`, so their number never changes the cell; the Cells
  layer follows; saved via `cells.polygon`). Hover help: `hover.py` (`TIPS`, `hover(window)`); a test fails when a control
  has none. Every shortcut needs a button that names its key and a place in the tab's *Keys* line. 2D layers over the
  image use `blending=outline.ON_TOP`, else napari can hide them behind the stack.
  napari puts pixel centres on integers, ImageJ at +0.5; slices are 0-based in napari.
  Only `convert.py` handles that.
- `ebmn/train.py`: human-in-the-loop training. Training set = points CSV + `image_path` + `label`
  (1 = reviewed EB, FIJIDTAcc-good when measured; 0 = CNN suggestion the user deleted). Patches are
  cut as inference sees them (50 px windows of the preprocessed max projection).
- `ebmn/stack.py`: reads only the DAPI channel (ImageJ TIFF pages `z*C + c`, or OME-Zarr), lazily
  with dask for big stacks; `to_ome_zarr`. All image reading goes through it.
- `ebmn/workspace.py`: the one output layout (`<workspace>/images/<image id>/marks.csv`, results,
  `manifest.csv`, `training/`, `models/`). Raw images are read in place and never written to.
- `ebmn/groups.py`: groups and nested groups of images (`WT/replicate 1`) in `groups.yaml`, and
  `compare()` (per-group stats + every EB with its group). UI: `ebmn/ui/compare.py` window.
- `ebmn/batch.py`: CNN and FIJIDTAcc over many images (FIJIDTAcc in chunks, one Fiji start per
  chunk; the results table is split by its `Label` column, the premarked copy's file stem).
- `ebmn/channels.py`: channel roles (DIC = transmitted, autofluorescence), colorblind-friendly default
  colors (DAPI cyan) and look-only autofluorescence subtraction (auto factor: glow of the cells without MACs above the
  empty slide, signal / autofluorescence). Never applied to what FIJIDTAcc measures.
- `ebmn/explain.py`: look-only pictures from the user's own results: EB gallery and per-EB "how it was
  measured" GIFs. Redraws FIJIDTAcc's selection from its `EB Threshold`, `Slice` and centre (exact area
  without Watershed, checked by `tests/golden/test_explain_golden.py`); `dta_lines` is FIJIDTAcc's
  DerivativeThresh. It sets matplotlib's Agg backend, so the UI imports it lazily.
- `ebmn/cells.py`: which cell each EB is in. Cells outlined on stretched DAPI (mean projection, background
  removed, log; cutoff `threshold_frac` 0.8 between background and Otsu), split by a watershed seeded at the
  macronuclei (a mating pair = 2 cells); `assign` (mark -> cell, µm to edge), `cell_table` (EBs marked / good
  per cell, flags). Saved per image as `cells.tif` + `cells.csv`; `groups.compare_cells` gives EBs per cell
  by group. Users fix outlines on the napari *Cells* labels layer. Look-only: never touches FIJIDTAcc.
- `ebmn/cell_edge.py`: `cells: outline: whole` (the app's pick when there is a DIC channel; config default stays `dapi`).
  `snap` = closed cheapest path round each cell along the dark line of the sharpest DIC slice; crowded cells (> half the
  outline against others) = `soft_ovals`, one per MAC. `ovals` then makes each a clean oval (neck watershed, spikes off, corners cut at the dark line; border pieces
  = own cell); `stacked` = the cell a leftover textured bit (`tails`) most likely belongs to (cells with a dark line towards it only touch it) + MAC at a border (`overlapping`); a bit with no dark line to its cell is that cell's own end (`own_tips`). Last, `grain` (DIC signal/noise): `grainy_cells` draws a cell 1.5x grainier than its neighbours whole, `without_gaps` takes empty slide out. Set on 3 + 12 lab images by eye: re-check if you change them.
- `ebmn/whole.py`: MAC and MIC outlines with FIJIDTAcc's unchanged engine (other box, planes without spots / without the
  MAC's glow) and `whole_cells.csv` (one row per cell). Reads the saved cells and EB results, never changes them;
  `stacked`, `dividing` (long MAC + MIC each end = 1 cell) and `area_ok` columns. `macs.tif` then also gives the MAC count in `cells.csv` when cells are saved.
- `ebmn/masks.py`, `ebmn/idmodel.py`: ID models, one small U-Net per object, built one at a time (`masks.TARGETS`:
  `cell` ready; `mac`, `mic`, `eb` named with where their masks will come from, `ready=False`). `pick` chooses images over
  strains and dates (a strain's day is never in both train and test), `mark_done` = every outline of the image is right (tick box
  on the review's Cells tab), `export` writes image + black and white mask + labels at 0.5 µm/px in `training/cell/`. Inputs: DIC (sharpest slice, texture;
  `channels.dic_channel`, blank if none) and DAPI (stretched, max). The model
  gives cell area + centrality -> watershed; used as `cells: outline: model`. Input always via `masks.model_input`.
- `ebmn/review.py`: hand review stored beside FIJIDTAcc's tables (never changes them): per EB quality G/B/S (S = saturated, never good, "All good" leaves it to the reviewer),
  MIC check, selection (ok / threshold / redrawn); per cell keep, outline, MAC/MIC counts. `review/ebs.csv`,
  `cells.csv` (counts as `macs`/`mics`), append-only `audit_log.csv` (reviewer, time, old -> new; "All good" (edge cells -> exclude, EBs untouched) =
  `accept_ebs`/`accept_cells`, edits = field `edit`); `results/reviewed_*.csv` are slim (`slim_results`/`slim_cells`); `make_sample` (random, even over
  group strata, capped per image, seeded); `export_labels` = `ebmn tune --labels` answer key. A fixed selection can move: `slice`/`center_x`/`center_y` in
  `ebs.csv`. Reviews are keyed by mark / cell number: `ws.save_results` and `ws.save_cells` call `follow_marks` /
  `follow_cells` when numbers change (`relabel=False, follow=False` for edits that keep them). Unsaved outlines:
  `widget.keep_outlines` before anything that replaces the Cells layer. `moved_row` applies the moved selection,
  tables get `Final Slice`/`Final Center X/Y`. `selection_check` (tiny, far slice,
  off the mark, smaller than the spot, `two_bodies` = one vs two Gaussian spots, same EB twice = overlap with another good
  mark, one slice passed; look-only; settings `CHECK`, set on the 1,947 thesis EBs) + `ebmn review checks`; `counts` = per image / per group tallies. MICs marked slice by slice: `mic_points`/`save_mic_points`
  (`review/mic_points.csv`, sets the cell's `mics`/`mitotic`), window `CellSlicesDialog` (also look-only: per-channel levels, zoom/pan, intensity read-out, line profile `review_pictures.profile_plot`); MIC-like spots at an EB mark
  (not counted by `cells.nuclei`) are offered as "EB or MIC?". Count boxes ignore a stray mouse wheel (`CountBox`). Pictures in
  `ebmn/review_pictures.py` (PIL; EB rows are drawn when scrolled to, `_draw_visible`; "All good" confirms only EBs in `_seen`), window in `ebmn/ui/review.py`. `cells.nuclei` counts MACs and MICs
  (MIC = brightest DoG spot on the MAC edge vs the MAC's texture) and flags EBs over a MAC (never excluded).
- `ebmn/eb_stacks.py`: after each measurement (batch and single, raw only) every EB's box over all slices and
  channels + FIJIDTAcc's selection mask (the Python engine's `measure_box` again: same selection as the table, also
  for Fiji tables) + the 50 µm view, in `images/<id>/eb_stacks/` (one ImageJ hyperstack per image, zlib). The review
  reads EB rows from them (`stack.CropStack`, `explain.stack_box`); `stack.PlaneReader` reads big stacks slice by
  slice with the file kept open. Cell tools (`cells.split/merge/grow/shrink/polygon/delete`) keep cell numbers
  (`save_cells(relabel=False)`) so reviews stay attached. Mitotic MICs: `cells._mitotic` (whole cell) +
  MIC-check-flagged marks; `micronuclei` = all, `mitotic_mics` = not the MAC's own spot.
- `ebmn/mixed.py` + `ebmn/mixed_model.R`: statistics a reviewer asked for. Gamma(log) GLMM
  `measure ~ group + (1 | cell)` (optionally image, imaging date) in R via glmmTMB, Dunnett vs the
  control with emmeans `trt.vs.ctrl`; EBs per cell as nbinom2 GLMM; DHARMa-style simulated-residual
  checks written out in the R script (only glmmTMB + emmeans needed). Each EB's cell = `cells.tif` at
  `User X/Y`; cell id = `image_id:cell`. Also reads old results spreadsheets (header row found under
  notes, group from Label). Imaging date (`batch_of`) = the file name's 8 digits, the folder's only if it has none; typos: `dates.csv` in the
  workspace (`fixed_dates`), never by renaming images. R is optional: `RNotAvailable` explains the install; R tests skip without it.
- `ebmn/stats.py`: statistics after review: `reviewed_inputs` (review applied to results and cells), Welch t-test
  + Mann-Whitney U per EB / per cell mean / EBs per cell with Holm, the mixed model via `mixed.from_workspace`
  (which also uses the review by default), the strain-bins-to-plot GIF, `report.md`. Compare window *All stats +
  animation*, `ebmn stats ws --classic`. Methods for researchers: `docs/METHODS.md`.
- `ebmn/psf.py`: PSF (calculated widefield model or measured bead) and Richardson-Lucy deconvolution.
  Deconvolved DAPI is always an *extra* variant (`results_deconvolved.csv`); raw stays the default
  and is what the golden test locks.
- `ebmn/tune.py`: `ebmn tune`, random search + grouped k-fold CV on 80% of images, locked 20% test set
  (`split.csv`, looks counted in `test_log.csv`). Ground truth is the user's Good/Bad calls (FIJIDTAcc) or
  marks (CNN), never FIJIDTAcc's own output (circular). `docs/TUNING.md`.
- `fijidtacc: saturation_check` (`box` = the macro's rule and default; `selection` = only saturated pixels in the EB's
  selection, holes included): app *Saturated pixels in*, `ebmn measure --saturation`; Python engine only. Only the G/B/S call
  can change; the table then gets a `Saturation check` column. Thesis and paper stay on `box`.
- `fijidtacc: min_pixels`: smallest selection that can be Good (`bodies/eb.yaml` 9, else 2 = the macro's default); app *Smallest EB*
  (saved per body type), `ebmn measure --min-pixels`. The macro gets `minAreaPixels = min_pixels - 1.5` (`fijidtacc.macro_min_area`):
  the limit sits half a pixel lower, else rounding rejects exact 9-pixel EBs at some pixel sizes. `whole.py` keeps MACs / MICs at 2.
- `ebmn/autothreshold.py`: ImageJ 1.54f AutoThresholder methods (for `threshold_method`, the macro's
  commented-out `threshSweep`), checked against ij.jar. `watershed_bias`, `gaussian_sigma`, `threshold_method`
  are macro constants: Python engine only, defaults = macro, so golden is unchanged.
- `configs/`: all parameters (see above). Sizes are in **microns** so they carry across
  magnifications; never put a body size in an objective file or vice versa.
- `tests/golden/`: golden test that locks FIJIDTAcc output.

## Rules
1. **Never change FIJIDTAcc's numeric behaviour without a golden test.** Add code, don't edit the
   algorithm. The golden test runs both engines (Python always, Fiji when `FIJI_EXE` is set); a
   change to the macro must be mirrored in `ebmn/fijidtacc.py` in the same PR. `tests/test_fiji_bridge.py::test_headless_changes_only_listed_lines` checks that every
   original code line is still in the headless copy, except the fixes listed in `CHANGED_LINES`. If results must change, regenerate the golden
   `expected.csv` in the same PR and explain why.
2. Coordinates are pixels with ImageJ's top-left origin. `slice` and `channel` are **1-based**
   like ImageJ. Convert at the edges (numpy is 0-based).
3. Preprocessing must match what the weights were trained on. The original notebook weights use
   `scaling: legacy` (uint16 / 65535, so 12-bit images look nearly black; checked pixel-for-pixel
   against the notebook). Models from `ebmn train` use `scaling: percentile` and store their
   preprocessing in the checkpoint (`ebmn` key); always run them through `detect_cnn.settings_for`.
4. Never commit `.pth` weights or microscopy images to git. Weights go to GitHub Releases or
   Hugging Face. Golden-test stacks go in a GitHub Release and are listed with hashes in
   `tests/golden/cases/*/case.yaml`.
5. No hard-coded paths (the notebooks had `C:\Users\Patrick\...`); everything goes through configs or CLI args.
6. Keep notebooks thin: they import `ebmn` rather than defining the pipeline.

## Commands
```
pip install -e ".[dev]"
pytest                                  # unit tests
python scripts/fetch_golden_data.py && pytest tests/golden   # Python engine; FIJI_EXE=... adds Fiji
ebmn detect images/ -w weights/x.pth -o points.csv --overlay-csv overlay.csv
ebmn measure images/ results/                         # Python engine
ebmn measure images/ results/ --engine fiji --fiji /path/to/ImageJ-linux64
ebmn convert old.csv points.csv
ebmn train training/training_set.csv -o weights/my_cnn.pth
ebmn tune fijidtacc --tables results/*.csv --images data/ -o tune_out --jobs 8
ebmn ui [stack.tif]                     # napari app; tests need a display (xvfb-run on Linux)
ebmn to-zarr data/ zarr/                # optional one-time OME-Zarr copy (pip install -e ".[bigdata]")
ebmn cells data/ -w ebmn_output         # outline cells, EBs per cell
ebmn cells data/ -w ebmn_output --outline whole   # DIC edge + MACs, MICs, EBs per cell (--measure-only: keep outlines)
ebmn review sample|labels|tables|summary|checks -w ebmn_output   # review sample, tune answer key
ebmn stats ebmn_output                  # mixed model + Dunnett (needs R: glmmTMB, emmeans)
ebmn stats ebmn_output --classic        # + t-test, Mann-Whitney U, animation (results/stats/)
ebmn model pick|status|done|export|train|test -w ebmn_output   # cell model from corrected outlines
ebmn package ebmn_output                # zip a workspace (no raw images, no .pth)
ebmn deconvolve data/ decon/ --na 1.3 --immersion oil && ebmn measure decon/ out/ --deconvolved
```
