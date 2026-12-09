# FIJIDTA-CNN-workflow

<img width="1224" height="854" alt="image" src="https://github.com/user-attachments/assets/ff06313f-65d5-4998-b4b2-203cf1859e40" />

The full workflow around [FIJIDTAcc](https://github.com/patpando/FIJIDTA) for **extranuclear DNA
bodies**: *Tetrahymena* chromatin extrusion bodies (EBs) and mammalian micronuclei (MN).

**detect** (CNN patch classifier) → **review** points in Fiji → **measure** (FIJIDTAcc) →
**segment** (U-Net) → **stats**, all exchanging one CSV format. A napari UI is next.

FIJIDTAcc itself stays in [patpando/FIJIDTA](https://github.com/patpando/FIJIDTA); this repo keeps
an unchanged copy plus a headless copy that Python can run.

## The app (napari)

```
pip install -e ".[ui]"
ebmn ui path/to/stack.tif        # or open napari and pick Plugins > EB / MN workflow
```

0. **Settings**: choose the **Body type** (EB, MN, or *Other* for any other extranuclear DNA
   body), the **Objective** (40x or 63x; recorded with the outputs) and the **Microscope**
   (widefield or confocal: sets the PSF model and detector range). They are independent, so MN at 40x on a confocal works as
   well as EBs at 63x. Add your own as YAML files in `configs/bodies`, `configs/objectives` or
   `configs/microscopes`; on the command line use `-c mn/63x/confocal`.
0. **Image info** shows what is known about the open image: **Pixel size** and **Z step** read
   from the file ("known: 0.1705 µm (from the file)"), or "unknown: set" when the file has none.
   Click *set* (or *change*) to enter it; a value you set for an image without one is used for
   the other such images in the same output folder too. FIJIDTAcc measures in µm, so it won't run
   until the pixel size is known. **Objective NA** and **Immersion** are yours to set (from the
   objective barrel); nothing is guessed from the magnification. Only deconvolution uses them.
0. **Data folder**: pick the folder with your stacks (subfolders included). It can be a local
   folder, a mapped network drive, or a SharePoint/Teams library synced with OneDrive. The stacks
   are read where they are and never changed. Outputs go to **Save outputs in** (default
   `ebmn_output` inside the data folder). Click an image in the list, or use **Previous / Next**:
   your marks are saved when you switch, and come back when you return.
1. **Open** a DAPI stack. Existing Fiji point marks load as the *EB marks* layer.
2. **Find candidates** with the CNN, set the minimum confidence, **Accept shown**.
3. **Review**: add or delete marks on each EB's slice (napari's point tools: **2** add, **3** select,
   **Delete** remove). **Ctrl+Z** undoes a mark edit, **Ctrl+Y** / **Ctrl+Shift+Z** redoes it. The
   *View* box has a slice slider that is always visible, a 2D/3D switch and **Reset view** (back to
   2D, normal axes, whole image, brightest slice).
4. **Measure with FIJIDTAcc**: runs the macro on your marks (set the Fiji launcher once) and
   draws each EB as a circle of its measured area, green = good, red = bad, yellow = saturated.
   Click a table row to jump to that EB.
5. **Save premarked TIFF** (opens in Fiji/FIJIDTAcc as usual) or **export** marks and results CSVs.
6. **Add this image to the training set**: EBs FIJIDTAcc rated good become "EB" examples, CNN
   suggestions you deleted become "not an EB" examples.
7. **Train CNN on the training set**: trains a new model (a minute or two on a laptop CPU),
   checks it on a held-out image, and selects it for step 2. Repeat: every reviewed image makes
   the next suggestions better.

Command line: `ebmn train training/training_set.csv -o weights/my_cnn.pth`.

### Groups: strains, conditions, working sets

Put images into **groups**, and groups into groups: `WT`, `WT/replicate 1`, `Knockouts/N2KO/day 2`.
In the *Groups* box, select images in the list (Ctrl/Shift-click for several), type or pick a
group and click **Add selected images**. **Compare groups…** opens a separate window:

- the tree on the left shows groups, subgroups and their images; buttons make, rename/move and
  delete groups (images are never deleted, only taken out of a group);
- tick groups to put them on the compare list (kept with the output folder);
- the table shows one row per ticked group, from the FIJIDTAcc results saved so far: images,
  EBs measured, % good, EBs per image, and n / mean / SD / SEM / median of the chosen measure
  (area, mean intensity, integrated density or circularity) for good or all EBs, raw or
  deconvolved, plus a two-sided Mann-Whitney U p-value against the reference group (WT when
  there is one; **Make selected group the reference** to change it);
- **Export CSV** writes that table and a second one with every EB and its group, ready for other
  statistics (e.g. per-image means or the MannWhitU-Wilcoxon scripts).

A group includes its subgroups, so ticking `WT` pools all its replicates. Groups are saved in
`groups.yaml` in the output folder.

**Group by file name** (in the Compare window) does this for hundreds of images at once. Pick a
ready-made rule, e.g. *Strain / set* (`20210424_Twi8KO_set1_pos_5` → `Twi8KO/set1`) or *Strain*
(`20230627_N2KO_11` → `N2KO`), or write a regular expression and a group name such as `{1}/{2}`.
**Preview** shows the groups and how many images each gets; **Apply** makes them and keeps the
rule, so images added later are grouped the same way.

### Hundreds of images

- **Several folders, one project**: **Add another folder…** takes images from a second folder
  (another SharePoint library, a USB disk) into the same outputs and groups. Their names start
  with that folder's name, so a group can mix images from different folders.
- **Filter** the image list by part of a name, a status or a group (`N2KO set2 measured`).
  Previous / Next and batch steps use only the images shown.
- **Batch**: choose *Selected images* (Ctrl/Shift-click) or *All images shown*, then **Find
  candidates** (CNN on each image; review them one by one afterwards) or **Measure reviewed**
  (FIJIDTAcc on every image with saved marks, 20 images per Fiji run). The blue bar counts images;
  **Cancel** keeps everything finished before it. Images without marks or without a known pixel
  size are skipped and counted in the status line.
- Checked with 400 images, 5 strains and about 2000 EBs: the list, the filter and the Compare
  window respond instantly; re-reading all results takes about half a second.

## Big data: SharePoint, network drives, OME-Zarr

- **Only the DAPI channel is read.** Set the channel once (2 for the Lee lab stacks); the app reads
  just those planes, so a 4-channel stack costs a quarter of the disk traffic and memory (about
  10x faster than reading the whole TIFF on the lab stacks). If one DAPI channel is bigger than
  1 GB it is read slice by slice as you scroll.
- **SharePoint / OneDrive**: in SharePoint, click *Sync* (or *Add shortcut to My files*), then pick
  that folder in File Explorer as the data folder. OneDrive downloads each file the first time it
  is opened; right-click the folder > *Always keep on this device* to fetch a whole batch up front.
  No SharePoint login inside the app is needed.
- **OME-Zarr (optional, for big batches)**: a one-time copy into a chunked format that reads one
  channel or one slice without touching the rest; good on slow network drives.

  ```
  pip install -e ".[bigdata]"
  ebmn to-zarr "S:/LeeLab/2023 imaging" "D:/zarr/2023 imaging"    # keeps the subfolders
  ```
  Pixels, calibration and Fiji point marks are kept exactly. Open the Zarr folder as the data folder; FIJIDTAcc
  still runs on a temporary TIFF made from it.

## Point spread function: deconvolution (optional)

Widefield DAPI blurs each point about 3x more in z than in x/y. The app can deconvolve the DAPI
channel and keep it **next to** the raw data. Raw stays the default, so FIJIDTAcc's published
numbers don't change; you choose per image which data the CNN and FIJIDTAcc use and compare both.

1. Under *Image info*, set the objective's **NA** and **immersion** (from the objective barrel),
   and check that pixel size and z step are known; in *PSF / deconvolution* check the emission
   wavelength (461 nm for DAPI). Or pick a **Bead PSF**: a z-stack of one
   sub-resolution fluorescent bead taken with the same objective, pixel size and z step (best).
2. **Deconvolve DAPI** (Richardson-Lucy, 20 iterations, about 15 s for a 200 MB stack). Raw shows on
   the left, deconvolved on the right, with your marks on both.
3. Tick **Use for CNN + measuring** to run steps 2 and 4 on the deconvolved data. Results go to
   `results_deconvolved.csv`; the status line and `results/summary.csv` show raw and deconvolved
   side by side. Saturation (S) is judged on raw data only, because deconvolution raises peaks.

Command line: `ebmn deconvolve data/ decon/ --na 1.3 --immersion oil`, then
`ebmn measure decon/ results/ --deconvolved`.

## Where outputs are saved

Everything the app makes goes into one workspace folder, one subfolder per image. Raw stacks are
never copied into it.

```
ebmn_output/
  ebmn_workspace.yaml          data folder, settings, DAPI channel, NA, pixel size for images without one
  groups.yaml                  your groups and subgroups, and which are ticked for comparing
  manifest.csv                 every image: status (new / candidates / reviewed / measured / in_training), counts
  images/<subfolder>__<image>/
    marks.csv                  your reviewed marks (ebmn-points v1)
    image_info.json            pixel size / z step you set for this image (only if you did)
    marks_rois.zip             the same marks for Fiji's ROI Manager
    candidates.csv             the CNN's last suggestions and which weights made them
    results.csv                FIJIDTAcc table
    fijidtacc/                 everything FIJIDTAcc wrote, plus its log
  results/all_results.csv      all FIJIDTAcc rows with an image_id column (for stats)
  results/summary.csv          per image: measured, good/bad/saturated, mean area and intensity
  results/compare_*.csv        group comparisons you exported
  results/fijidtacc_runs/      FIJIDTAcc's logs (and EB images, if kept) from batch measuring
  training/training_set.csv    what "Add to training set" collected
  models/ebmn_cnn_<date>.pth   CNNs trained here, each with a .json card (images, epochs, checks)
  exports/                     zips from "Package outputs"
```

By default only small files are written: marks, ROIs, candidates, result tables and logs. Two
switches in the *Saving* box add the big ones: **Keep deconvolved stacks** (otherwise the
deconvolution is kept in memory and redone if you reopen the image) and **Keep FIJIDTAcc's EB
images** (the per-EB TIFFs FIJIDTAcc makes; needed later for U-Net training).

Long steps (deconvolution, CNN, FIJIDTAcc, training) show a blue bar at the top of the panel with
progress, elapsed time and **Cancel**. Cancel stops the step (and Fiji) and saves nothing from it.

**Package outputs (.zip)** (or `ebmn package ebmn_output`) zips the workspace for sharing or the
thesis archive: no raw stacks, and no `.pth` unless you add `--weights`.


## Quick start (command line)

```
pip install -e ".[dev]"
# put your .pth weights in weights/ (see weights/README.md)
ebmn detect path/to/tifs -o points.csv --overlay-csv overlay.csv   # CNN candidates
#   review overlay.csv with fiji/FIJIMacroCoordResults2Overlay.ijm, which saves premarked TIFFs
ebmn measure path/to/premarked out/ --fiji /path/to/ImageJ-win64.exe  # FIJIDTAcc, no dialogs
ebmn convert out/<table>.csv results_points.csv                      # back to the shared format
```

## Layout

| path | what |
|---|---|
| `fiji/` | FIJIDTAcc (original + headless copy), CSV → overlay review macro |
| `ebmn/io.py` | shared points/results CSV format (`ebmn-points v1`) and readers for older CSVs |
| `ebmn/preprocess.py`, `ebmn/detect_cnn.py` | CNN1 inference, ported from `CNN1EBClassifier.ipynb` |
| `ebmn/fiji_bridge.py` | runs FIJIDTAcc headless from Python |
| `ebmn/stack.py` | DAPI-only and lazy reading of TIFF / OME-Zarr stacks, `ebmn to-zarr` |
| `ebmn/psf.py` | calculated or bead-measured PSF, Richardson-Lucy deconvolution |
| `ebmn/workspace.py` | the output folder layout, manifest, results summary, packaging |
| `configs/` | per organism/magnification settings, in microns |
| `tests/golden/` | golden test locking FIJIDTAcc results on real stacks |

See [CLAUDE.md](CLAUDE.md) for the rules AI assistants (Claude, Copilot) follow in this repo.
