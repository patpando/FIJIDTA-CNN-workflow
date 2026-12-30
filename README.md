# FIJIDTA-CNN-workflow

<img width="1224" height="854" alt="The app: DAPI stack with EB marks and the workflow panel" src="https://github.com/user-attachments/assets/ff06313f-65d5-4998-b4b2-203cf1859e40" />

An app and Python package for finding and measuring **extranuclear DNA bodies** in DAPI
z-stacks: *Tetrahymena* chromatin extrusion bodies (EBs), mammalian micronuclei (MN) and other
such bodies. A CNN suggests where they are, you correct the marks, and
[FIJIDTAcc](https://github.com/patpando/FIJIDTA) measures them exactly as the published macro does.

**detect** (CNN) → **review** (you) → **measure** (FIJIDTAcc) → **compare** (groups and strains) →
*segment* (U-Net, next) — all exchanging one CSV format.

FIJIDTAcc itself stays in [patpando/FIJIDTA](https://github.com/patpando/FIJIDTA); this repo keeps
an unchanged copy, plus a copy that Python can run in Fiji without dialogs, a step-by-step
**Python engine** that gives the same results without Fiji
([side by side with the macro](docs/MACRO_VS_PYTHON.md)), and a golden test that checks both
engines' numbers never change.

**Picture guide** (what every button does and how to use it): [docs/APP_GUIDE.md](docs/APP_GUIDE.md).
**Lab protocol** (step by step, for new users): [docs/PROTOCOL.md](docs/PROTOCOL.md).

[![The app with its parts numbered; the picture guide explains each one](docs/images/guide/01_window.png)](docs/APP_GUIDE.md)

**Contents:** [Install](#install-once) · [Start a session](#start-a-session) ·
[Analyze an image](#analyze-each-image) · [Train the CNN](#train-the-cnn) ·
[Groups](#groups-strains-conditions-working-sets) · [Hundreds of images](#hundreds-of-images) ·
[Learn: how it works (animations)](#learn-how-it-works) ·
[Outputs](#where-outputs-are-saved) · [Tips](#tips) · [Troubleshooting](#troubleshooting) ·
[Command line](#command-line) · [For developers](#for-developers) ·
[Picture guide](docs/APP_GUIDE.md) · [Lab protocol](docs/PROTOCOL.md) · [Python engine vs macro](docs/MACRO_VS_PYTHON.md)

Every part of the app explains itself: **hover** over a setting or button for a short tip, or
click its **ⓘ** for a longer explanation, with an animation for pixel size, numerical aperture
and the CNN.

## Install (once)

You need Windows 10/11, macOS or Linux, 8 GB RAM and about 5 GB of disk. You don't need a
GitHub account or any Python knowledge: every command is copy and paste.

1. **Download the app.** On this page click the green **Code** button → **Download ZIP**. Unzip it
   somewhere permanent, e.g. `Documents\FIJIDTA-CNN-workflow` (not in Downloads).
2. **Install Python (Miniforge)** from [conda-forge.org/download](https://conda-forge.org/download/)
   with the default options.
3. **Open the Miniforge Prompt** (Windows: Start menu → *Miniforge Prompt*; Mac/Linux: Terminal).
4. **Create the app's environment** (answer `y` if asked):
   ```
   conda create -n ebmn python=3.12
   conda activate ebmn
   ```
5. **Install the app.** Type `cd ` and drag the unzipped folder onto the window, press Enter, then
   (about 2 GB download, 5 to 15 minutes):
   ```
   pip install -e ".[ui,bigdata]"
   ```
6. **Fiji (optional).** The app measures with FIJIDTAcc's Python engine by default, so Fiji is not
   needed. To also run the macro itself (to double-check, or to keep FIJIDTAcc's EB image stacks
   for U-Net training), install **[Fiji](https://fiji.sc)** and note its launcher: `ImageJ-win64.exe` or
   `fiji-windows-x64.exe` on Windows, `Fiji.app/Contents/MacOS/ImageJ-macosx` on Mac. Optional,
   to fill it in automatically: `conda env config vars set FIJI_EXE="C:\Fiji.app\fiji-windows-x64.exe"`.
7. **R for the mixed model (optional).** Only for *Run mixed model* / `ebmn stats` (see
   [Statistics](#statistics-mixed-model-cells-as-random-effect)). In the same prompt (5 to 10 minutes):
   `conda install -c conda-forge r-base r-glmmtmb r-emmeans`. R installed another way works too, with
   `install.packages(c("glmmTMB", "emmeans"))` in R.
8. **CNN weights (optional).** Put the `.pth` file you got from Patrick in the `weights` folder.
   Without one you can still mark by hand, measure, and train your own.
9. **Check it works:** `ebmn ui` shows a small *Loading* window (napari takes a while to load, longer on the first start), then opens napari with the *EB / MN workflow* panel on the right.

**Updating:** download the ZIP again and unzip it over the old folder (keep `weights`), then
`conda activate ebmn`, `cd` into the folder and run `pip install -e ".[ui,bigdata]"` again. Your
output folders are separate, so updating never touches results.

## Start a session

1. **Make your images reachable.** Any folder works: local, USB, a mapped network drive, or
   SharePoint/Teams (open the library in a browser → **Sync**; for a big batch right-click the
   folder → **Always keep on this device**).
2. **Open the app:** in the Miniforge Prompt, `conda activate ebmn` then `ebmn ui`.
3. **Settings** (top of the panel):
   - **Body type** (EB, MN, or *Other* for any other extranuclear DNA body), **Objective** (40x
     or 63x) and **Microscope** (widefield or confocal). They are independent: MN at 40x on a
     confocal works as well as EBs at 63x. Add your own as YAML files in `configs/bodies`,
     `configs/objectives` or `configs/microscopes`.
   - **DAPI channel** (2 for Lee lab stacks; only this channel is loaded) and **CNN weights**.
   - **Smallest EB:** outlines with fewer pixels are rated Bad: 9 pixels (3 × 3) for EBs, 2 (the macro's own minimum)
     for other bodies. Used the next time you measure.
   - **Measure with:** *Python* (default: FIJIDTAcc rewritten in Python, same table, seconds
     instead of minutes) or *Fiji* (runs the macro in Fiji; then set the **Fiji launcher**). See
     [FIJIDTAcc in Python](fiji/PYTHON_ENGINE.md).
   - **Saturated pixels in:** *EB box* (default, FIJIDTAcc's rule: any saturated pixel in the box makes
     the EB S) or *EB's selection only* (Python engine). Used the next time you measure.
4. **Image info** shows what is known about the open image: **Pixel size** and **Z step** from the
   file ("known: 0.1705 µm (from the file)"), or "unknown: set" when the file has none; click
   *set* to enter it. **Objective NA** and **Immersion** come from the objective barrel (e.g.
   "40x/1.30 Oil"); nothing is guessed from the magnification. FIJIDTAcc needs the pixel size;
   only deconvolution needs NA. See [Learn](#learn-how-it-works).
5. **Data folder:** pick the folder with your stacks (subfolders included). The originals are read
   where they are and never changed. Outputs go to **Save outputs in** (default `ebmn_output`
   inside the data folder; pick your own Documents to keep them private).

## Analyze each image

The symbol in front of each image shows its progress: ○ new, ◔ CNN run, ◑ marks reviewed,
● measured, ★ in the training set.

1. **Open** the image (click it in the list). DAPI opens on its brightest slice; existing marks
   (a premarked TIFF or an earlier session) show as cyan circles on the *EB marks* layer.
2. **Find candidates (CNN).** Raise or lower **Min confidence** until the suggestions look right,
   then **Accept shown**.
3. **Review.** With the *EB marks* layer selected: move to the slice where an EB is sharpest
   (Slice slider in the *View* box), press **2** and click to add, press **3**, click a wrong mark
   and press **Delete**. **Ctrl+Z** / **Ctrl+Y** undo and redo; **Reset view** gets you back from 3D.
4. **Measure with FIJIDTAcc.** With the Python engine (the default) this takes a few seconds; with
   *Measure with: Fiji*, Fiji runs in the background (about a minute). Each EB is drawn at
   its measured size: green = good, red = bad, yellow = saturated. Click a table row to jump to it.
   While it runs, a preview window plays the algorithm on your first mark. Afterwards the
   **EB gallery** shows every EB of the image, largest first, with FIJIDTAcc's outline and area;
   select a row and click **Explain selected EB** for an animation of how that EB was measured
   (your mark and the first circle, the 8 derivative lines, the threshold as a plane through its
   intensity, every slice's selection, the slice that is kept, the result). These are drawn from your own stack with FIJIDTAcc's numbers and saved in
   `images/<image>/explain/`; switch them on or off under *Saving*. Before measuring, **EB
   gallery** shows every mark on its slice for review. The box next to it adds context (20 or 50 µm
   around each EB, FIJIDTAcc's EB box dashed).
5. **Next ▶.** Marks are saved automatically when you switch, and come back when you return.

**Other channels and colors.** **Load other channels** (in *View*) adds every other channel as its
own colored layer (stays on for the next images); DAPI is still what is analysed. **Color (LUT)**
sets a lookup table for any image layer: gray, fire, HiLo (saturated in red), ice, inferno,
magma, green, magenta and more. Colors are remembered per channel; until you pick one, each channel
uses colorblind-friendly defaults: DAPI cyan, DIC black and white, the others red, magenta or
yellow. **Channels…** says what each channel is (for example 1 DIC, 2 DAPI, 4 autofluorescence),
its color, and whether it goes in the merge, so you can merge only the channels you need. It can
also show the other channels minus an autofluorescence channel (factor fitted on the cells
automatically, or set by you); that is for looking only, FIJIDTAcc always measures the raw DAPI. Names, colors and
choices are kept for the whole output folder. **Channels side by side** saves a picture of the
current slice with every channel next to each other plus the merge, marks circled
(`images/<image>/channels_slice<n>.png`). *Image info* shows each image's size, slices, depth
and channels; images in one folder can differ (one golden stack has 3 channels, the others 4).

**EB figure** (next to EB gallery) makes a paper-style panel: one column per EB (Ctrl/Shift-select
rows in the table, or the first 4 good EBs), a row per channel (black and white or in its color),
then the merge, each with an enlarged inset; one display range per channel for every column.
**Explain selected EB** now also shows the real z-stack around the EB in 3D.

**EBs in all channels** (row under EB gallery) shows every measured EB in every channel on the EB's own
slice, with FIJIDTAcc's outline, so channels can be compared EB by EB. Pick a channel under **check**
(channel 3 by default in Lee lab stacks, α-pH3S10): an EB whose mean inside the outline is at least
1.5× the box around it (**signal ≥**) is listed in red in the table and the picture, because a DAPI body
with an α-pH3S10 signal is a mitotic micronucleus, not an EB.

**Mitotic MIC check when measuring** (on by default, under the check row): in Tetrahymena DAPI alone
can't tell an EB from a micronucleus in mitosis, so after every measurement (one image or **Measure all
marked**) each EB is checked in that channel on its own slice, and an EB with a signal becomes a **bad
selection (B)**. FIJIDTAcc's measurement is not changed: its own verdict stays in the column
`FIJIDTAcc Quality` and the reason in `MIC check` (e.g. `MIC: ch3 ×5.8`); only `Quality` becomes B, so
the good count, mean area, gallery, Compare groups (column `mitotic_MIC`) and CNN training leave these
out. Changing the channel or ratio, or turning the check off, redoes it from FIJIDTAcc's verdicts. Turn it
off for stacks without such a stain. Numbers per channel: `images/<image>/channel_check.csv`.
`scripts/make_thesis_video.py STACK.tif RESULTS.csv --mark 1 --explainers <Learn GIFs>` builds a
short MP4 (needs ffmpeg) that walks through one EB, from the channels to FIJIDTAcc's numbers.

A blue bar at the top shows progress of long steps, with **Cancel**. **Save premarked TIFF**
gives a file FIJIDTAcc opens as usual; `marks_rois.zip` in the output folder loads into Fiji's
ROI Manager.

## Cells: EBs per cell

Statistics need EBs **per cell**: one cell can hold several EBs, many hold none, and each cell is one
observation. The *Cells (EBs per cell)* box outlines the cells and counts the EBs in each:

1. **Find cells** outlines the cells on the DAPI channel stretched until the faint glow of the
   cytoplasm shows (uneven background removed, log scale; the layer *Cells: DAPI stretched* shows
   it). The cutoff sits 80% of the way from the background to Otsu's threshold, so dim cells are not
   cut short. Touching cells are split at their macronuclei, one per cell: each cell of a mating pair
   counts on its own. *Outline on* can instead use another channel (autofluorescence, or DIC by its
   texture); on the lab's images DAPI gave the best outlines.
2. **Fix** them on the *Cells* layer (outlines only, so the EBs stay visible): the brush paints the
   selected cell number, the bucket recolours a whole cell (e.g. to merge two), 0 erases, a new
   number makes a new cell. Each cell shows `cell: n EB`; ⚑ marks a flagged cell.
3. **Save cells + count EBs** saves the outlines (`cells.tif`) and one row per cell (`cells.csv`):
   size, macronuclei (MACs), micronuclei (MICs), EBs marked, EBs over a MAC and, once measured, EBs
   FIJIDTAcc rated good. Saving marks or
   measuring again recounts them; the outlines stay. `marks_cells.csv` lists each mark with its cell
   and distance to the cell's edge (closer than 1.5 µm: `near cell edge`, check which cell it is in).

**Whole cells.** When the image has a DIC channel, *Outline on* starts at **Whole cells (DIC edge, one per MAC)**
(`ebmn/cell_edge.py`): the DAPI outlines are pulled onto the dark edge in the sharpest DIC slice, and space
between cells stays empty. In a crowd, where cells have no edge of their
own, every MAC gets one soft oval and the ovals are squashed against each other. Those borders are estimates (`crowded`
in the table): check them. Every cell ends as a clean oval: spikes, empty corners and pieces of a neighbour are cut off at
the dark line. Last comes signal against noise: cells are about ten times grainier in the DIC than empty slide, so empty
slide is taken out of the outlines, and a cell much grainier than the ones it is squeezed between is drawn whole. It was
tried on 39 images and checked by eye only.

In the table, `stacked` marks cells lying on or under another (a bit of cell shows beside it that no outline holds, with no dark line between them, or a MAC lies right at the border;
cells that hide each other without such a sign are not noticed). `dividing` is `yes` for one long MAC with a MIC towards
each end, counted as one cell, and `maybe` for the long MAC alone. Use the areas of cells with `area_ok`: whole (not cut
by the image edge), not stacked, one MAC.

**Measure cells, MACs, MICs and EBs in batch** (`ebmn/whole.py`) gives `results/whole_cells.csv`: one row per cell with
its size, its MAC and MICs (outlined by FIJIDTA's unchanged engine, slice by slice) and its EBs from your FIJIDTAcc
results. It uses the outlines as you saved them and never changes them or the EB results, so correct first and run it
again. Outlines are in `images/<id>/macs.tif` and `mics.tif`, and are drawn on the image and in the review window.
Command line: `ebmn cells "<data folder>" -w "<output folder>" --outline whole` (find and measure), or
`--measure-only` (saved outlines kept).

**Find cells in batch** does step 1 and 3 for the selected images (images whose cells were saved,
maybe fixed by hand, are kept). Flagged cells (cut by the image edge, no or 2+ macronuclei, more than
1.6× or less than 0.5× the image's median cell) are listed but left out of the statistics. In
**Compare groups** each group gets its cells, EBs per cell (mean, SEM, median; good EBs, or marks
for images not measured yet), % of cells with an EB and a Mann-Whitney p against the reference, all
cells included, also those with no EB. **Export CSV** adds `compare_cells.csv`: every cell with its
group and count. Settings (in µm) are under `cells:` in `configs/base.yaml`; command line:
`ebmn cells "<data folder>" -w "<output folder>"`.

**MACs and MICs.** Each cell's macronuclei (DAPI blobs over 30 µm²) and micronuclei are counted too
(`nuclei.csv`, one row each). In DAPI the MIC is a small round spot on the MAC's edge, brighter than
the MAC around it: it is found as the MAC's brightest spot (a difference of Gaussians), counted when it
stands 1.35× above the MAC's own texture. Only that one is counted: a second spot (a dividing MIC)
is not guessed at, you set the count in the review. On the lab's 40x
images it picked the MIC on all 30 MACs looked at. EBs can lie over a MAC: such an EB is flagged
(`over MAC` in `marks_cells.csv`, `ebs_over_mac` per cell), never left out, and a spot at an EB mark is
not counted as a MIC. The counts are estimates: check and correct them in the review.

## Review EBs and cells by hand

**Review EBs and cells…** (Groups box) opens a window for checking FIJIDTAcc's EBs and the cells,
saved with your name and the time. FIJIDTAcc's tables are never changed: the reviews sit beside them.

- **EBs**, one row each: the measured slice with FIJIDTAcc's outline (dotted square = its box), the
  slices it searched (the 9 µm `z_search_um`; the measured one framed, your mark's slice labelled), and
  the MIC channel (ch3) at the same spot with the outline and its ratio. Three separate reviews:
  **Quality** G / B / S = saturated (keys G, B, S; S is never good and counted apart from bad; the frame moves to the EB below, never to the next page by itself; ✕ clears a call), **MIC check** MIC / not MIC (keys M, N) and
  **Selection** OK (key O) or **Fix…**. The Fix window shows twice FIJIDTAcc's box on any slice (slider), with
  its own black / white sliders (**Fit to the EB** sets them from the EB, not the bright MAC beside it) and a plot
  of the intensity at the centre on every slice. Outline the EB with a **Threshold** (FIJIDTAcc's rules; a click
  moves the centre), a **Circle** (press on the middle, drag to the edge) or **Points** clicked around it, or paint
  it in the viewer. The selection is measured where you put it: its own slice and a box re-centred on it, so the
  reviewed tables get `Final Area`, `Final Slice`, `Final Center X/Y` beside FIJIDTAcc's `Area`, `Slice`,
  `Center X/Y`. Every row shows area, threshold and slice; **Selection looks wrong** (orange) flags a selection
  that is tiny (< 0.25 µm²), measured 3 or more slices from the mark, more than 1.5 µm off the mark, much smaller
  than the spot at the mark (a faint EB measured as a speck), peanut-shaped (maybe two bodies, such as an EB and the
  MIC beside it), on the same spot as another good EB (one EB counted twice), or good on only one slice (often a
  blurred one). `ebmn review checks -w ws` counts these over the
  whole workspace (`results/selection_checks.csv`; they then also show in `reviewed_results.csv` as
  `Selection check`). The flag never changes a call. *hide FIJIDTAcc's call* judges blind.
- **Cells**, one row each: the outline, MAC, MIC and EB marks on DAPI and DIC (and any other channel
  you tick). EBs over a MAC are named in the row (flagged, not left out). Keep or exclude the cell, **Fix in viewer** / **Save fixed outline**, and
  correct the MAC and MIC counts (the mouse wheel never changes them: type or use the arrows; a changed count is orange;
  0 MACs is flagged, since every cell has one, and left out of **All good**). **Find MICs slice by slice…** steps
  through the cell's z slices in DAPI and channel 3; click each MIC where it shows (also one hidden behind the MAC in
  the max projection, or a MIC-like spot on an EB mark, flagged **EB or MIC?**) and the MIC / mitotic counts follow
  (`review/mic_points.csv`). The same window is for looking at the signal: DAPI beside any other channel, black and
  white levels per channel, the wheel zooms at the pointer, a right drag moves, the pointer reads both intensities, and
  *Look only: line profile* plots the intensity along a line you drag (looking never changes a review). Cells with 0 MICs are flagged and left out of **All good** too.
- **✓ All good** (EBs: those of this image you have scrolled to, then it shows the rest; cells: this image) confirms every automatic call not reviewed yet, in
  one click (a second click while the next page opens does nothing): EB call + selection OK (+ the MIC check where it flagged one); unflagged cells kept with
  their outline OK; cells touching the image edge excluded (not whole cells: out of EBs per cell, their EBs
  still count). Other flagged cells and saturated EBs (S) are left for you, and it says so. The cells' button also
  says when EBs of the image have no call yet and offers to go to them; each change is logged as "All good".
- **Cell tools**: **Split in 2** (midway between the cell's two MACs, through a MAC that is two touching
  ones, or across the middle; orange on cells flagged *large* or *2+ macronuclei*), **Merge** with a
  neighbour, **Grow** / **Shrink** 1 µm, **Drag points…** (points around the outline: drag them and the cell follows, then **Save outline**; buttons **Drag (D)**,
  **Add (I)** and **Remove (X)**, and a box for how many points: a few for an oval, more for a squeezed cell, the shape stays),
  **Redraw…** (polygon in the viewer, then **Save outline**) and
  **Delete**. Saved and recounted at once, logged, cell numbers kept. After a split or merge, keep / exclude and
  counts set by hand are cleared, since it is another cell. Outline changes not saved yet are asked about
  (save, discard, cancel) before another button or image would drop them.
- **Reviews stay with their EB and cell** when marks or cells are renumbered (`Review.follow_marks`,
  `follow_cells`); a deleted mark's or cell's review is dropped and stays in the audit log. An EB marked twice says
  **Duplicate of EB 1**, and calling it G asks first.
- **The tabs follow each other**: click an EB and the Cells tab opens at its cell (**Its cell ▸**); click a
  cell and the EBs tab opens at its EBs (**Its EBs ▸**, dashed frames).
- **Saved EB stacks**: measuring saves `images/<id>/eb_stacks/` (`ebmn/eb_stacks.py`): every EB's
  8.5 µm box over all slices and channels with FIJIDTAcc's own selection mask and outline (one ImageJ
  hyperstack per image, EBs as frames), the 50 µm view, and an index. EB rows are drawn from these small
  files, not the big stack; **Saved stack…** opens one EB in its own viewer. Images measured before get a
  **Save EB stacks** button. `eb_stacks: {save: false}` in the config turns it off.
- **Mitotic MICs**: MICs are also looked for away from the MAC (a dividing MIC's daughters move apart,
  so a cell can have 3-4), and EB marks the MIC check flagged count as MICs. `micronuclei` counts all,
  `mitotic_mics` those that are not the MAC's own spot.
- **Channels shown** (top of the window): tick the channels to show beside DAPI and pick each one's
  colour (DIC and the MIC channel by default). EB rows show them at the measured slice; cell rows show
  DIC's sharpest slice and the max projection of fluorescence channels. Each tab lists its keyboard shortcuts at the top (every one also has a button), hovering over any
  button or box says what it does, and there is a colour key:
  yellow circle = MIC, yellow dashed = MAC, red cross = mitotic MIC (flagged by the MIC check, or you
  said MIC), blue cross = EB.
- **One image per page**, with all its EBs. Pictures load as you scroll. **Next not reviewed** finds the next EB without a call. Each page starts with the image's name, group and an **overview**: the whole
  image zoomed out with every EB numbered and coloured by its call (G green, B red, S yellow), the cells
  (numbered), MACs and MICs, and the counts (EBs G / B / S, cells counted, good EBs per cell).
- **Markers…** changes the colour, shape (circle, cross, x, square, diamond, dot; line or dashed for
  outlines), size and line width of every marker; the keys follow, and the choice is saved.
- **Make sample…** draws a random review sample (300 EBs by default) spread evenly over the groups the
  images are in (strain / replicate), at most 10 per image, with a saved seed. Reviewing a fair sample
  gives an answer key for tuning and an error rate to report, without reviewing every EB.
- **Export answer key (ebmn tune)** writes `review/labels.csv` for `ebmn tune fijidtacc --labels`.
  **Save reviewed tables** writes `results/reviewed_results.csv` (one row per EB: `Reviewed Quality`,
  `Final Area`, `reviewed`, no per-slice columns) and `results/reviewed_cells.csv` (one row per cell:
  final MAC / MIC counts, good EBs by the reviewed calls, `counted`, `reviewed`), plus the counts per image and
  per group (`results/review_counts_images.csv`, `review_counts_groups.csv`): cells found, counted and excluded
  (and why), EBs G / B / S, calls changed, selections fixed and flagged, MACs, MICs and mitotic MICs. Who reviewed what and
  when stays in `review/ebs.csv`, `review/cells.csv` and the audit log. The status line says how often FIJIDTAcc agreed with you (and Cohen's kappa).
- Every change goes into `review/audit_log.csv` (time, reviewer, what, old → new), so a paper can say
  how many calls were changed by hand.
- **A missed EB** (a spot with no blue cross): **Add missed EB here…** on its cell (or **Add missed EB…**
  above the image) opens the viewer with the marks layer in add mode; click the EB, then **Measure added
  EBs**. The image is measured again with the new marks last, so every earlier mark keeps its number and
  its review; the new EBs are logged as "added in review" and counted in their cells.

Command line: `ebmn review sample|labels|tables|summary -w "<output folder>"`.

## Statistics: mixed model, cells as random effect

The Mann-Whitney p in *Compare groups* treats every EB as independent and tests each strain on its
own. Neither holds: EBs from one cell are alike, and testing many strains against one control inflates
false positives. **Run mixed model** (in *Compare groups*, under the table) fits what a reviewer
asked for:

- **EB measure** (the chosen one: area, mean intensity, ...): a Gamma GLMM with log link,
  `measure ~ strain + (1 | cell)` (R: glmmTMB), then **Dunnett's test** of every ticked group against
  the reference (first) group (R: emmeans `trt.vs.ctrl`). Results are ratios of means
  (KO / control) with 95% confidence intervals and Dunnett-adjusted p-values.
- **Random effects:** *cell* (as suggested), *image and cell*, *imaging date and cell*, or
  *imaging date, image and cell*
  (date = the 8 digits at the start of the file name, not of its folder; for a typo in a file name, list the
  image and the right date in `dates.csv` in the output folder, columns `image,date`). The report also fits the other choices and a
  lognormal model and shows whether the conclusions hold under each.
- **EBs per cell** (cells with none count too): a negative binomial (or Poisson, by AIC) GLMM with the
  image (and the date, when a date choice is picked) as random effects, Dunnett against the reference.
- **Checks:** simulated quantile residuals (uniformity, dispersion, outliers; the DHARMa idea),
  normality of the cell effects and convergence, as a table and `diagnostics.png` (opened after
  the run).

It needs cells outlined in the images (see [Cells](#cells-ebs-per-cell)): each EB's cell is looked up
at its mark. EBs in no cell are left out and counted in the report. Everything goes to
`results/mixed_model/<measure>_<data>/`: `report.md` (results, checks, other models and a methods
paragraph for a paper), `summary.csv`, `dunnett.csv`, `group_means.csv`, `model_comparison.csv`,
`dunnett_all_models.csv`, `diagnostics.csv/.png`, `cells_dunnett.csv`, and the input tables
`ebs.csv` / `cells.csv` (rerun by hand with `Rscript ebmn/mixed_model.R <that folder>`).

**Older results** (a FIJIDTAcc table or an Excel summary with notes above the table): the header row
with *Label, Mark, Quality* is found wherever it is, the strain is read from each Label (2nd part of
the name, `--group-pattern` to change it), and the cell comes from a *Cell* column, or from a
workspace whose images have cells outlined (matched by name, with or without `_marked`):

```
ebmn stats "<output folder>"                                     # ticked groups, reference = control
ebmn stats "<output folder>" --groups SB210 N2KO Twi8KO --random batch_cell
ebmn stats old_results.xlsx --control SB210 -w "<output folder>"   # cells from the workspace
ebmn stats old_results.xlsx --control SB210                       # the sheet has a Cell column
```

**All stats + animation** (next to *Run mixed model*, or **Statistics…** in the review window) runs
the mixed model plus a Welch t-test and Mann-Whitney U against the reference (per EB, per cell mean and
EBs per cell; Holm-corrected), on the *reviewed* calls (your G/B/S, fixed areas, cells kept or excluded;
the mixed model uses them too, `--not-reviewed` to skip). It plays an animation: every Good EB starts in
a bin per strain, drops to its value, and the median, box and p-values appear. Everything goes to
`results/stats/<measure>_raw/` (`report.md`, `classic_tests.csv`, the GIFs, and `graphs/`: strip plots
and per-strain histograms as 300 dpi PNG + SVG; **Save graphs…** copies them anywhere). What every mark and test
means: [docs/METHODS.md](docs/METHODS.md).

```
ebmn stats "<output folder>" --classic                           # mixed model + t-test + MWU + animation
```

## Train the CNN

Every reviewed image can teach the CNN. **5. Add this image to the training set**: EBs FIJIDTAcc
rated good become "EB" examples, CNN suggestions you deleted become "not an EB" examples. After
3 or more images, **6. Train CNN** (30 epochs, a few minutes on a laptop): the new model is
checked on an image it did not train on and selected for step 2. Repeat every 3 to 5 images.
Command line: `ebmn train training/training_set.csv -o weights/my_cnn.pth`.

## Cell model: learn from your corrected outlines

`ebmn model` trains a small U-Net on the cell outlines you fixed in the review window. Cells come
first; macronuclei, micronuclei and EBs will follow the same steps, one model each.

```
ebmn model pick   -w "<output folder>" -n 30   # images to correct, over strains and dates; 1 in 5 set aside for testing
ebmn model status -w "<output folder>"         # what is finished
ebmn model export -w "<output folder>"         # black and white masks + example pictures (training/cell/)
ebmn model train  -w "<output folder>"         # models/cell_unet_<date>.pth
ebmn model test   -w "<output folder>"         # model vs automatic outlines, on the images set aside
```

Between *pick* and *export*, fix the picked images in **Review EBs and cells…** (*cell model images*) and
tick **All outlines right: use for the cell model** on each. Then choose *Trained cell model* under
**Outline on** in the *Cells* box. Step by step: [protocol, Part E](docs/PROTOCOL.md#part-e-teach-a-cell-model-from-your-corrected-outlines).
`--unchecked` makes a trial run on outlines you have not finished; its report says so.

## Tune the settings (optional)

Are the default settings right for your images? `ebmn tune` tries many settings (random search) on
80% of your images with 5-fold cross-validation and reports the best and the defaults on the
held-out 20%. It scores against your own Good/Bad calls (FIJIDTAcc) or your marks (CNN), never
against FIJIDTAcc's own output. The result is a preset you can measure with. See
[docs/TUNING.md](docs/TUNING.md).

## Groups: strains, conditions, working sets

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
  there is one; **Make selected group the reference** to change it). That p pools EBs and is not
  corrected for many strains: for a paper use **Run mixed model** (see
  [Statistics](#statistics-mixed-model-cells-as-random-effect));
- **Export CSV** writes that table and a second one with every EB and its group, ready for other
  statistics (e.g. per-image means or the MannWhitU-Wilcoxon scripts).

A group includes its subgroups, so ticking `WT` pools all its replicates. Groups are saved in
`groups.yaml` in the output folder.

**Group by file name** (in the Compare window) does this for hundreds of images at once. Pick a
ready-made rule, e.g. *Strain / set* (`20210424_Twi8KO_set1_pos_5` → `Twi8KO/set1`) or *Strain*
(`20230627_N2KO_11` → `N2KO`), or write a regular expression and a group name such as `{1}/{2}`.
**Preview** shows the groups and how many images each gets; **Apply** makes them and keeps the
rule, so images added later are grouped the same way.

**EBs by group.** In *Compare groups*, **EB gallery by group** puts the ticked groups (strains)
one under another: a small picture of each image with its EBs circled (A, B, C…), then up to 16 EB
tiles per group, tagged with the image letter and mark, either evenly across the size range or the
largest, all on one intensity scale. Saved as `results/eb_gallery_groups.png`.

## Hundreds of images

- **Several folders, one project**: **Add another folder…** takes images from a second folder
  (another SharePoint library, a USB disk) into the same outputs and groups. Their names start
  with that folder's name, so a group can mix images from different folders.
- **Filter** the image list by part of a name, a status or a group (`N2KO set2 measured`).
  Previous / Next and batch steps use only the images shown.
- **Batch**: choose *Selected images* (Ctrl/Shift-click) or *All images shown*, then **Find
  candidates** (CNN on each image; review them one by one afterwards) or **Measure all marked**
  (FIJIDTAcc on every image with marks: your edits in the app, else the premarked TIFF's own marks). The blue bar counts images;
  **Cancel** keeps everything finished before it. Images without marks or without a known pixel
  size are skipped and counted in the status line.
- Checked with 400 images, 5 strains and about 2000 EBs: the list, the filter and the Compare
  window respond instantly; re-reading all results takes about half a second.


## Learn: how it works

Twenty-four short animations, in reading order. The same ones are in the app: **Learn: how it works**
at the top of the panel, or the ⓘ next to each setting. They are drawn from formulas, synthetic
images and the app's own code (PSF, Richardson-Lucy, the CNN) by `scripts/make_explainers.py`
and the other GIF scripts in `scripts/`;
captions live in `ebmn/ui/help.py` (`LEARN`).

<table>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/fluorescence.gif" width="400" alt="Fluorescence and DAPI"><br><b>1. Fluorescence and DAPI.</b> DAPI sits in AT-rich DNA, absorbs UV (~358 nm) and emits blue (~461 nm); a dichroic mirror and filters send only that blue light to the camera, so DNA glows on a dark background.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/dyes_antibodies.gif" width="400" alt="DAPI vs antibody staining"><br><b>2. DAPI vs antibody staining.</b> DAPI is a small dye that binds to DNA itself, making it a great indicator for the amount and location of the DNA. An antibody stain finds one target (e.g. pH3S10 on mitotic chromosomes): the primary antibody binds it, and secondary antibodies carrying fluorophores bind the primary and amplify the signal. Both intensities are in a.u.; only DAPI's follows the amount of DNA.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/magnification.gif" width="400" alt="Magnification and NA"><br><b>3. Magnification and NA: pixel size and sharpness.</b> Magnification decides how big each pixel is (camera pixel ÷ magnification, e.g. 6.5 µm ÷ 40 = 0.16 µm); NA decides how sharp the picture is. Both are printed on the objective.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/pixel_size.gif" width="400" alt="Pixel size and area"><br><b>4. Pixel size and area.</b> Area is counted in pixels and converted with the pixel size squared, so a wrong pixel size scales every area.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/numerical_aperture.gif" width="400" alt="Numerical aperture"><br><b>5. Numerical aperture.</b> A wider front lens collects light at steeper angles (higher NA), so the blur spot is smaller (0.61·λ/NA). Oil lets NA go above 1.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/slices.gif" width="400" alt="Slices (z-stack)"><br><b>6. Slices (z-stack).</b> A stack is many focal planes. FIJIDTAcc finds each EB's brightest slice and measures there.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/zstack_3d.gif" width="400" alt="Z-stack in 3D"><br><b>7. Z-stack in 3D.</b> FIJIDTAcc measures every slice within 9 µm of your mark and keeps the one with the highest mean intensity of a good selection. In 3D the EB looks ~3x taller than wide: that is the PSF.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/psf.gif" width="400" alt="PSF and deconvolution"><br><b>8. PSF and deconvolution.</b> Each point blurs in an hourglass shape above and below focus. Deconvolution puts light back where it came from; it is an extra copy, raw stays the default.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/widefield_confocal.gif" width="400" alt="Widefield vs confocal"><br><b>9. Widefield vs confocal.</b> Widefield lights the whole depth and the camera takes all the light, so every slice carries haze from above and below. A confocal focuses a laser to a point and puts a pinhole before the detector: out-of-focus light is blocked, so each slice is an optical section. Same made-up z-stack through both.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/threshold_3d.gif" width="400" alt="Thresholding in 3D"><br><b>10. Thresholding in 3D.</b> The EB box as an intensity mountain: everything above the threshold plane is the EB, so a lower threshold gives a bigger area.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/dta.gif" width="400" alt="How FIJIDTAcc picks the threshold"><br><b>11. How FIJIDTAcc picks the threshold.</b> Derivative threshold analysis: 8 lines from the centre, 4.25 µm long and 0.85 µm wide; on each, the intensity where it drops fastest; their mean is the EB's threshold.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/circle_measurement.gif" width="400" alt="Hand, threshold or algorithm"><br><b>12. Hand, threshold or algorithm.</b> One made-up circle whose real size is known (the ground truth). Every hand tracing and every threshold cutoff gives another area, and about 2,000 cutoffs are possible in this picture. An algorithm picks the cutoff by the same rule every time. Pixel size changes the answers too, so compare only areas measured with one algorithm and one pixel size. The hand tracings are simulated.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/watershed_3d.gif" width="400" alt="Watershed in 3D"><br><b>13. Watershed in 3D.</b> When an EB touches a MIC or MAC, one threshold merges them. Watershed treats the mask as a landscape and cuts at the narrow neck, so the EB is measured alone.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/circularity.gif" width="400" alt="Circularity"><br><b>14. Circularity.</b> 4π·area/perimeter²: 1 for a circle, lower for elongated, star-shaped, granulated or merged objects. FIJIDTAcc's default minimum is 0.5 and Watershed splits EBs from touching nuclei.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/filters.gif" width="400" alt="Filters the CNN sees"><br><b>15. Filters the CNN sees.</b> Background subtraction (top-hat or difference of Gaussians), CLAHE and a light blur make EBs stand out before the CNN looks.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/cnn.gif" width="400" alt="CNN1: finding EBs"><br><b>16. CNN1: finding EBs.</b> A 50 px window slides over the image; the CNN scores each position, and the peaks become suggestions.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/training.gif" width="400" alt="Training on your review"><br><b>17. Training on your review.</b> Kept marks are label 1, deleted suggestions label 0. Each epoch the loss drops and accuracy rises; then the new model scores whole images.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/cnn_forward.gif" width="400" alt="One learning step, part 1: the guess"><br><b>18. One learning step, part 1: the guess.</b> A CNN small enough to show every number looks at one made-up patch: filters, ReLU, pooling and weights give a guess, and the loss says how wrong it is.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/cnn_backprop.gif" width="400" alt="One learning step, part 2: backpropagation"><br><b>19. One learning step, part 2: backpropagation.</b> The mistake travels back through the same layers, and every weight gets a nudge up or down. Repeated on many patches, the guesses become right. The last picture compares this small CNN with CNN1 and CNN2.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/pipeline.gif" width="400" alt="CNN1 to FIJIDTAcc to CNN2"><br><b>20. CNN1 to FIJIDTAcc to CNN2.</b> CNN1 finds EBs, FIJIDTAcc measures them, the mitotic MIC check turns dividing micronuclei into bad selections, and the good EBs' boxes and masks teach CNN2 to draw the masks.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/unet.gif" width="400" alt="CNN2 (U-Net) as dots"><br><b>21. CNN2 (U-Net) as dots.</b> Every dot is a pixel or neuron: weighted sums with ReLU going down and back up, then a sigmoid gives each pixel a probability of being EB.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/sample_size.gif" width="400" alt="Comparing strains: why many EBs"><br><b>22. Comparing strains: why many EBs.</b> Two strains whose EBs differ a little, as box-and-whisker plots. With few EBs neither the Mann-Whitney U test (EBs) nor the Wilcoxon signed-rank test (paired replicates), both two-sided, can tell them apart; with many EBs from several replicates they can. Then the same EBs as histograms, flat and in 3D.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/eb_grouping.gif" width="400" alt="Which EBs belong together"><br><b>23. Which EBs belong together.</b> Every EB sits in a cell, on an image, in a set, on an imaging day. EBs that share these are alike, so they are not independent samples. In this made-up example some days made everything look bigger (strongly, on purpose), and counting every EB as independent finds a strain difference that is not there; the mixed model (day, image and cell as random effects) gets both strains right.</td>
<td width="50%" valign="top"><img src="ebmn/ui/explainers/mic_check.gif" width="400" alt="Mitotic micronucleus check"><br><b>24. Mitotic micronucleus check.</b> Three DAPI spots outside the macronucleus look alike: one EB and a micronucleus dividing in two. α-pH3S10 lights up both halves, so they become bad selections and only the EB counts.</td>
</tr>
</table>

Thesis figures from the [FIJIDTA README](https://github.com/patpando/FIJIDTA), Appendix A:

<img width="400" alt="Appendix A Figure 1 from the FIJIDTA README: light path, numerical aperture and Airy disks" src="https://github.com/user-attachments/assets/4f2b460f-ad0e-4e8e-ba03-3bae61908a0e" /> <img width="400" alt="Appendix A Figure 2 from the FIJIDTA README: a circle captured on a grid of 0.17 µm pixels" src="https://github.com/user-attachments/assets/3bec9233-4a7f-43c9-b1f9-9715488d1aac" />

*Figure 1: light path of a widefield fluorescence microscope, NA, Airy disks for low and high NA,
and the Rayleigh criterion. Figure 2: a circle of radius 1.02 µm (area 3.27 µm²) captured on
0.17 µm pixels measures 3.58 µm².*

A few numbers worth knowing:

- **NA** = n · sin θ, printed on the objective ("40x/1.30 Oil"). Resolution ≈ 0.61 · λ / NA, about
  0.22 µm for DAPI (λ ≈ 461 nm) at NA 1.3.
- **Pixel size** = camera pixel / magnification, e.g. 6.5 µm / 40 = 0.16 µm. Read it from the
  file or set it under Image info; it is never guessed.
- **PSF**: on a widefield the blur is about 3× longer in z than wide. Deconvolution is an optional
  extra copy; raw stays what FIJIDTAcc measures by default.
- **Circularity** = 4π · area / perimeter². FIJIDTAcc's default minimum for a good EB is 0.5.
- **CNN1** scores 50 × 50 px windows every 5 px of the filtered max projection and keeps one point
  per EB (non-maximum suppression). **CNN2** (U-Net, next stage) learns EB masks from FIJIDTAcc's
  `smallStack` boxes and `_BW` masks (**Show EB boxes, stacks and masks** in the app).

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
  dates.csv                    optional, made by you: right imaging date of images whose file name has a typo
  manifest.csv                 every image: status (new / candidates / reviewed / measured / in_training), counts
  images/<subfolder>__<image>/
    marks.csv                  your reviewed marks (ebmn-points v1)
    image_info.json            pixel size / z step you set for this image (only if you did)
    marks_rois.zip             the same marks for Fiji's ROI Manager
    candidates.csv             the CNN's last suggestions and which weights made them
    results.csv                FIJIDTAcc table
    fijidtacc/                 everything FIJIDTAcc wrote, plus its log
    cells.tif, cells.csv       cell outlines (label image) and one row per cell: EBs marked / good
    marks_cells.csv            every mark with its cell, distance to the cell's edge, over a MAC or not
    nuclei.csv                 every macronucleus and micronucleus found
    review_selections.npz      EB outlines you redrew in the review
  review/                      your reviews: ebs.csv, cells.csv, audit_log.csv, sample.csv, labels.csv
  results/all_results.csv      all FIJIDTAcc rows with an image_id column (for stats)
  results/summary.csv          per image: measured, good/bad/saturated, mean area and intensity
  results/all_cells.csv        every image's cells (EBs per cell, cells with none)
  results/reviewed_*.csv       results and cells with your review (Save reviewed tables)
  results/compare_*.csv        group comparisons you exported
  results/mixed_model/         mixed-model reports (report.md, Dunnett tables, diagnostics.png)
  results/fijidtacc_runs/      FIJIDTAcc's logs (and EB images, if kept) from batch measuring
  training/training_set.csv    what "Add to training set" collected
  training/cell/               cell model: picked images (images.csv), masks, examples, test reports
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
thesis archive: no raw stacks, and no `.pth` unless you add `--weights` (cell outlines, `cells.tif`,
are included: they are small and may hold your fixes).

## Tips

- **File structure:** one data folder per project, one subfolder per strain, files named
  `date_strain_set_pos` (`20210424_Twi8KO_set1_pos_5.tif`, `_` only between parts) so *Compare
  groups* can sort them. Keep only stacks in the data folder (every TIFF there is listed; keep the
  original or its premarked copy, not both), don't rename or move images once started (outputs are
  filed by path), and keep one output folder per project. The full list is in the
  [lab protocol](docs/PROTOCOL.md#file-structure).
- **Small screen:** the panel scrolls; drag its left edge to widen it. Use the Slice slider in
  *View* if napari's own slider is hidden.
- **Mark each EB on its sharpest slice.** FIJIDTAcc searches around the mark, but the right slice
  gives the most reliable result.
- **Train early and often:** after every 3 to 5 reviewed images.
- **Deconvolution:** use the real NA; a wrong NA gives wrong sharpening. If the result looks
  grainy, lower *Iterations* to about 10. Don't denoise the data FIJIDTAcc measures: raw stays
  the reference.
- **Back up** with **Package outputs (.zip)** at the end of a session, especially before updating.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ebmn` is not recognized | Run `conda activate ebmn` first, in the Miniforge Prompt |
| Image looks black or shows the wrong stain | Set **DAPI channel** to the right number |
| Panel cut off or slice slider missing | Scroll the panel; use the *View* box; **Reset view** |
| First open of a SharePoint image is slow | OneDrive is downloading it: **Always keep on this device** |
| "Pixel size is unknown" | Click *set* next to Pixel size under *Image info* |
| "Set the Fiji launcher first" | Pick the Fiji launcher under Settings, or set **Measure with** to *Python* |
| "FIJIDTAcc wrote no table" | Check that Fiji opens on its own and the DAPI channel is right; the message includes Fiji's output |
| "R was not found" / "missing the packages" | `conda install -c conda-forge r-base r-glmmtmb r-emmeans`, or set `stats: rscript:` in the config |
| "Set the objective NA" | Set *Objective NA* under *Image info*, or pick a Bead PSF |
| CNN finds nothing | The original notebook weights miss EBs on 12-bit images; review a few images by hand and train your own |
| Slow network drive with hundreds of stacks | One-time fast copy: `ebmn to-zarr "<data>" "<new folder>"` |

For anything else, open an [issue](https://github.com/patpando/FIJIDTA-CNN-workflow/issues) with a
screenshot of the panel.

## Command line

```
conda activate ebmn
ebmn ui [stack.tif]                                            # the app
ebmn detect "<folder>" -o points.csv --workspace "<folder>/ebmn_output"   # CNN candidates
ebmn measure "<premarked folder>" out/                         # FIJIDTAcc (Python engine)
ebmn measure "<premarked folder>" out/ --saturation selection  # S only for saturated pixels in the EB itself
ebmn measure "<premarked folder>" out/ --min-pixels 4          # smallest EB (default 9 pixels)
ebmn measure "<premarked folder>" out/ --engine fiji --fiji "<Fiji launcher>"  # the macro in Fiji
ebmn cells "<data folder>" -w "<output folder>"                # outline cells, EBs per cell
ebmn review sample -w "<output folder>" -n 300                # random review sample over groups
ebmn review labels -w "<output folder>"                        # answer key for ebmn tune --labels
ebmn stats "<output folder>"                                   # mixed model, Dunnett vs reference (needs R)
ebmn stats old_results.xlsx --control SB210 -w "<output folder>"   # same for an older results table
ebmn train "<output folder>/training/training_set.csv" -o my_cnn.pth
ebmn tune fijidtacc --tables results/*.csv --images data/ -o tune_out   # settings vs your G/B calls
ebmn package "<output folder>"                                 # zip, no raw images or .pth
ebmn to-zarr "<data folder>" "<new folder>"                    # fast copy for big batches
ebmn deconvolve data/ decon/ --na 1.3 --immersion oil && ebmn measure decon/ out/ --deconvolved
ebmn convert old.csv points.csv                                # older CSVs to the shared format
```

Settings on the command line: `-c tetrahymena_eb_40x` (a preset) or `-c mn/63x/confocal`
(body/objective/microscope).

## For developers

| path | what |
|---|---|
| `fiji/` | FIJIDTAcc (original + headless copy), CSV → overlay review macro |
| `ebmn/io.py` | shared points/results CSV format (`ebmn-points v1`) and readers for older CSVs |
| `ebmn/preprocess.py`, `ebmn/detect_cnn.py` | CNN1 inference, ported from `CNN1EBClassifier.ipynb` |
| `ebmn/train.py` | human-in-the-loop training |
| `ebmn/masks.py`, `ebmn/idmodel.py` | cell model: training images and masks from corrected outlines, U-Net, test |
| `ebmn/fijidtacc.py`, `ebmn/ijport.py` | FIJIDTAcc's Python engine and the ImageJ routines it needs ([notes](fiji/PYTHON_ENGINE.md), [side by side](docs/MACRO_VS_PYTHON.md)) |
| `scripts/compare_engines.py` | measures with both engines and compares every EB (values and selection pixels) |
| `docs/APP_GUIDE.md` | picture guide: every part of the app, numbered (`scripts/make_guide_pictures.py`) |
| `docs/PROTOCOL.md` | the lab protocol |
| `ebmn/fiji_bridge.py`, `ebmn/batch.py` | runs FIJIDTAcc (Python or Fiji), one image or hundreds |
| `ebmn/stack.py` | DAPI-only and lazy reading of TIFF / OME-Zarr stacks, `ebmn to-zarr` |
| `ebmn/psf.py` | calculated or bead-measured PSF, Richardson-Lucy deconvolution |
| `ebmn/workspace.py`, `ebmn/groups.py` | output folder layout, manifest, results, groups and comparisons |
| `ebmn/mixed.py`, `ebmn/mixed_model.R` | mixed model (Gamma GLMM, cell random effect, Dunnett), old results tables |
| `ebmn/ui/` | napari panel, Compare window, help texts and explainer animations |
| `configs/` | body types, objectives, microscopes; sizes in microns |
| `scripts/make_explainers.py` | regenerates the explainer GIFs |
| `tests/golden/` | golden test locking FIJIDTAcc results on real stacks |

```
pip install -e ".[dev]"
pytest                                                   # unit tests (napari tests need a display: xvfb-run)
python scripts/fetch_golden_data.py && pytest tests/golden    # Python engine; add FIJI_EXE=... for Fiji too
```

See [CLAUDE.md](CLAUDE.md) for the rules AI assistants (Claude, Copilot) follow in this repo.
