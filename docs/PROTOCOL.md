# FIJIDTA-CNN workflow: lab protocol

Patrick Pando, Lee lab (WWU). Updated 2026-12-15. This is the repository copy of the lab protocol;
it is updated together with the app. What each button does, with pictures: [APP_GUIDE.md](APP_GUIDE.md).

## What this is and what you need

The app finds, measures and counts extranuclear DNA bodies (Tetrahymena extrusion bodies and
micronuclei) in DAPI z-stacks. A CNN suggests where they are, you correct the marks, and FIJIDTAcc
measures them exactly as the published macro does. Setup takes about 30 minutes once; after that,
each image takes a few minutes.

| You need | Details |
| --- | --- |
| A computer | Windows 10/11, macOS or Linux; 8 GB RAM or more; about 5 GB free disk |
| Fiji (optional) | Free from [fiji.sc](https://fiji.sc). Only needed to run FIJIDTAcc in Fiji instead of the app's Python engine, or to keep FIJIDTAcc's EB image stacks for U-Net training |
| Your images | Multichannel z-stack TIFFs (ImageJ/Fiji hyperstacks), or OME-Zarr; DAPI is channel 2 in Lee lab stacks |
| CNN weights (optional) | A `.pth` file from Patrick, or train your own in the app (Part D) |
| Internet | Only for the one-time install |

You do not need a GitHub account, and you do not need to know Python: every command below is copy
and paste.

## Part A: install once

1. **Download the app from GitHub.** Go to
   [github.com/patpando/FIJIDTA-CNN-workflow](https://github.com/patpando/FIJIDTA-CNN-workflow),
   click the green **Code** button, then **Download ZIP**. Unzip it somewhere permanent, for example
   `Documents\FIJIDTA-CNN-workflow`. Do not leave it in Downloads.
2. **Install Python (Miniforge).** Download the installer for your system from
   [conda-forge.org/download](https://conda-forge.org/download/) and run it with the default options.
3. **Open the Miniforge Prompt.** On Windows: Start menu, type *Miniforge Prompt*. On Mac/Linux:
   open Terminal.
4. **Create the app's environment.** Paste these lines one at a time and press Enter after each
   (answer `y` if asked):
   ```
   conda create -n ebmn python=3.12
   conda activate ebmn
   ```
5. **Install the app.** Go into the unzipped folder (type `cd `, then drag the folder onto the
   prompt window to paste its path), then install. The install downloads about 2 GB and takes 5 to
   15 minutes:
   ```
   cd "C:\Users\<you>\Documents\FIJIDTA-CNN-workflow"
   pip install -e ".[ui,bigdata]"
   ```
6. **Install Fiji (optional).** Download it from [fiji.sc](https://fiji.sc) and unzip it (for
   example to `C:\Fiji.app`). Note where its launcher is: `ImageJ-win64.exe` or
   `fiji-windows-x64.exe` on Windows, `Fiji.app/Contents/MacOS/ImageJ-macosx` on Mac. You will
   point the app at this file once. Skip this step if you measure with the Python engine (the
   default) and don't need FIJIDTAcc's EB image stacks.
7. **Install R (optional, for the mixed model).** In the same prompt:
   `conda install -c conda-forge r-base r-glmmtmb r-emmeans` (5 to 10 minutes). Only needed for
   **Run mixed model** (statistics for a paper). An R installed from cran.r-project.org also works,
   even when it is not on the PATH: the app looks in `C:\Program Files\R\R-*\bin` (found R 4.4.1 there
   on the lab PC). In that R run `install.packages(c("glmmTMB", "emmeans"))`; they go into your user
   library (`R_LIBS_USER`) without admin rights. Other packages R suggests (such as doBy, which may fail
   to build) are not needed.
8. **Add CNN weights (optional).** Copy the `.pth` file you got from Patrick into the `weights`
   folder inside the app folder. Without weights you can still mark by hand, measure, and train your
   own CNN.
9. **Check it works.** In the prompt, type `ebmn ui`. A napari window opens with the
   *EB / MN workflow* panel on the right.

## Part B: start a session

1. **Make your images reachable.** Any folder works: local, USB, mapped network drive, or
   SharePoint. For SharePoint or Teams, open the library in a browser and click **Sync** (or
   **Add shortcut to My files**); it then shows up in File Explorer under your organization's
   name. For a big batch, right-click the folder and choose **Always keep on this device** so the
   files download once, up front.
2. **Open the app.** Open the Miniforge Prompt and type:
   ```
   conda activate ebmn
   ebmn ui
   ```
3. **Check the settings** (top of the panel).
   - **Body type, Objective, Microscope:** three separate choices. Body type is EB, MN or Other
     (any other extranuclear DNA body); Objective is 40x or 63x; Microscope is widefield or
     confocal. Mix them freely, for example MN at 40x on a confocal. The output folder remembers
     them.
   - **DAPI channel:** 2 for Lee lab stacks. Only this channel is loaded, which keeps big stacks
     fast.
   - **Smallest EB:** the fewest pixels an outline needs to be Good, 9 (3 × 3) for EBs and 2 for other bodies. At 40x even a
     single point of DAPI should blur over about 4 pixels (an estimate), so an outline of 2 or 3 pixels is too small to trust. In the test
     on the thesis images 9 pixels lost none of the 1,769 Good EBs, and empty spots called Good fell from 27% to 9% (220
     spots) and from 32% to 14% (1,000 new spots), so you still have to mark the EBs yourself. The smallest Good EB
     there is exactly 9 pixels: lower the number if yours are smaller. It counts pixels, as the macro does; at another
     pixel size, look at the µm² shown beside it (9 pixels are 0.26 µm² at 0.17 µm per pixel, 0.10 µm² at 0.108). It
     applies from the next time you measure; use one number for all images you compare. The number used is written in
     each image's `fiji_log.txt`. MACs and MICs are not affected.
   - **CNN weights:** the `.pth` file to use.
   - **Measure with:** *Python* (the default) runs FIJIDTAcc rewritten in Python: the same steps
     and the same results as the macro, in a few seconds per image and without starting Fiji.
     *Fiji* runs the macro itself in Fiji. Both give the same table; use Fiji to double-check, or
     when you keep FIJIDTAcc's EB image stacks (these come only from Fiji).
   - **Saturated pixels in:** *EB box* (the default, and FIJIDTAcc's own rule) rates an EB S when any
     pixel in its 8.5 µm box is at the camera's maximum, because such pixels can affect the EB's
     intensity profile. *EB's selection only* looks only inside the EB's outline, so a saturated MAC
     beside the EB doesn't count. Only the G/B/S call can change, never an area or intensity. It is
     used the next time you measure (Python engine only), and those results get a *Saturation check*
     column. Keep one choice for all images you compare.
   - **Fiji launcher:** click **…** and pick the Fiji launcher from step 6 (only needed to measure
     with Fiji). To fill it in automatically every time, run this once in the prompt with your own
     path, then reopen the prompt:
     `conda env config vars set FIJI_EXE="C:\Fiji.app\fiji-windows-x64.exe"`
   - **PSF / deconvolution (optional):** enter the objective's NA and immersion once, read off the
     objective barrel (for example "40x/1.30 Oil" means NA 1.30, oil). The app remembers them for
     this output folder.
   - **Saving:** leave both boxes unticked unless you need the big files (see Part D).
4. **Pick the data folder.** Under **Data**, click **…** next to *Data folder* and choose the
   folder with your stacks. Every stack in it (and its subfolders) appears in the list. Your
   original files are never changed.
5. **Check where outputs go.** *Save outputs in* defaults to an `ebmn_output` folder inside the
   data folder. On a shared SharePoint folder this means the whole lab sees the results; pick a
   folder in your own Documents if you would rather keep them private.

## Part C: analyze each image

Work down the image list. The circle in front of each name shows how far it got: ○ new, ◔ CNN
run, ◑ marks reviewed, ● measured, ★ in the training set.

1. **Open the image.** Click it in the list. The DAPI channel opens on its brightest slice. Marks
   already saved in a premarked TIFF, or from an earlier session, show as cyan circles on the
   *EB marks* layer.

   ![The app with an image open: DAPI on the left, marks as cyan circles, the image list at the bottom of the panel](images/01_app_marks.png)

2. **Get suggestions.** Click **2. Find candidates (CNN)**. Suggestions appear coloured by
   confidence. Raise or lower **Min confidence** until the shown ones look right, then click
   **Accept shown**. Skip this step if you have no weights.
3. **Review the marks.** Make sure the *EB marks* layer is selected in the layer list, then fix
   every mark:
   - Move to the slice where an EB is sharpest with the Slice slider in the View box (or the one
     under the image).
   - Press **2** and click on an EB to add a mark.
   - Press **3**, click a wrong mark, and press **Delete** to remove it.
   - Scroll to zoom; drag to pan when neither tool is active. Ctrl+Z undoes a mark edit and Ctrl+Y
     redoes it. After looking around in 3D view, click Reset view to get back to the flat view on
     the brightest slice.
4. **Measure.** Click **4. Measure with FIJIDTAcc**. With the Python engine this takes a few
   seconds; with Measure with: Fiji, Fiji runs in the background for about a minute. It measures
   the deconvolved data if *Use for CNN + measuring* is ticked, otherwise the raw data. Each EB is
   then drawn at its measured size: green = good, red = bad, yellow = saturated. The table lists
   area, circularity and slice; click a row to jump to that EB.

   ![After measuring: the results table with each EB's quality, area, circularity and slice](images/02_app_measured.png)

5. **Teach the CNN (optional).** When you are happy with the marks, click
   **5. Add this image to the training set**. EBs that FIJIDTAcc rated good become examples of
   EBs; suggestions you deleted become examples of what is not an EB.
6. **Go to the next image** with **Next ▶**. Your marks are saved automatically when you switch,
   and come back if you return to the image.

While a step runs (deconvolution, CNN, FIJIDTAcc or training), a blue bar at the top of the panel
shows progress and elapsed time. Click **Cancel** there to stop it; nothing from a cancelled step
is saved.

**Optional, deconvolution:** in *PSF / deconvolution*, enter the objective's NA and immersion, then
click **Deconvolve DAPI**. The deconvolved copy appears to the right of the raw image. Tick
**Use for CNN + measuring** to analyse it; raw stays the default and both results are kept. Large
files (deconvolved stacks, FIJIDTAcc's per-EB images) are only saved if you tick them in the
*Saving* box.

**Check how an EB was measured:** after measuring, select an EB in the results table and click
**Explain selected EB**. You get an animation made from your own EB, in the order FIJIDTAcc works:
DTA pass 1 from your click on your slice (the first circle), the box re-centring on the brightest
pixel (HIP) in that circle, DTA pass 2 from the HIP and the quality checks (shown on one slice as the
example), the same in every slice with its area and mean, and then the slice that is kept. The slices
stacked in 3D and the result come last. The numbers are FIJIDTAcc's own. **EB figure** makes a publication-style panel (DAPI, other channel,
merge, with insets) in black and white or colour.

![Explain selected EB: how FIJIDTAcc measured one EB, step by step](images/06_explain_EB1.gif)

![EB gallery: every measured EB with FIJIDTAcc's outline, largest first](images/04_eb_gallery.png)

![EB figure: DAPI, the other channel and the merge, with insets](images/07_eb_figure.png)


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

![EBs in all channels: marks 5 and 6 light up in channel 3, the two halves of a dividing micronucleus, so both are counted as bad EBs](images/05_ebs_in_all_channels.png)


**Channels:** click **Channels…** to name each channel, pick its colour (DAPI cyan by default,
colourblind-friendly), choose which channels go in the merge, and optionally subtract an
autofluorescence channel ([how, and when not to](APP_GUIDE.md#subtract-autofluorescence)). This only changes what you see; FIJIDTAcc always measures raw DAPI.
**Channels side by side** saves a picture of every channel at the current slice.

![Load other channels: DAPI cyan, channel 3 red, DIC and autofluorescence left out of the merge](images/03_app_channels_merged.png)


You can stop at any time. Next session, pick the same data folder and the list shows where you
left off.

## Whole folders and strains

**Measure a whole folder:** under *Batch*, choose *All images shown* and click **Measure all marked**.
Every image with marks is measured: your edits in the app, or else the marks saved in a premarked
TIFF. You can still open any image and add or delete marks first.

**Compare strains:** click **Compare groups…**. Under *Group by file name*, pick a ready-made rule
(for example *Strain = 2nd part of the name*, so `20210424_Twi8KO_set1_pos_5` goes into
*Twi8KO*), click **Preview**, then **Apply**. Tick the groups to compare: the table shows mean EB
area and more per group, with a Mann-Whitney p against the reference (WT if there is one).
**Export CSV…** saves the numbers; **EB gallery by group** shows each strain's images with their EBs.

**EBs per cell:** in the *Cells (EBs per cell)* box, click **Find cells**. The cells are outlined on
the DAPI channel, stretched until the faint cytoplasm shows, and touching cells are split at their
macronuclei (each cell of a mating pair is its own cell). Check the yellow outlines: to fix one,
select the *Cells* layer, then paint with the brush (the selected cell number), recolour a whole cell
with the bucket (to merge two), or paint 0 to erase; a new number makes a new cell. Click **Save cells
+ count EBs**: each cell shows how many EBs it holds, also cells with none. Cells cut by the image edge,
merged or oddly sized are flagged (⚑) and left out of the statistics. **Find cells in batch** does a
whole folder (cells you already fixed are kept). *Compare groups* then shows EBs per cell and % of
cells with an EB for each strain, and **Export CSV…** adds every cell with its group. Each cell's
macronuclei (MACs) and micronuclei (MICs) are counted as well; an EB lying over a MAC is flagged
(not left out) so you can look at it in the review.

**Whole cells with their MAC, MICs and EBs:**

1. If the image has a DIC channel, *Outline on* starts at **Whole cells (DIC edge, one per MAC)**. **Find cells** then
   pulls every outline onto the dark edge in the DIC. In a crowd it gives every MAC one soft oval, squashed against its
   neighbours: check those borders, they are estimates. Every outline ends as a smooth oval,
   with smooth empty slide left out. A cell under or over another with the same grain can still lose an end: look there first.
2. Correct the cells (here or in the review window) and save them.
3. Select the images and click **Measure cells, MACs, MICs and EBs in batch** (about 10 to 20 seconds per image). FIJIDTA
   outlines the MACs and MICs, which then show on the image and in the review window. Your outlines, reviews and EB
   results are not changed.
4. Open `results/whole_cells.csv`: one row per cell. `check` says what to look at: no MAC, 2+ MACs, no MIC, crowded,
   stacked, dividing. For cell areas use only rows where `area_ok` is True: cells cut by the image edge, stacked on
   another cell or without exactly one MAC are not real areas. A dividing cell (one long MAC, a MIC at each end) is one cell.
   Corrected more cells since? Do step 3 again.

**Review by hand:** click **Review EBs and cells…** (Groups box) and type your name as *Reviewer*.

1. Click **Make sample…** (300 EBs, at most 10 per image): a random set spread evenly over your
   strains and replicates. Or choose *this image* / *images selected in the list* to review those.
2. **EBs tab.** One image per page, starting with an overview of the whole image: every EB numbered
   and coloured by its call, the cells, and how many EBs and cells it has. Each row shows the measured slice with FIJIDTAcc's outline, the slices it searched
   (9 µm), and channel 3 at the same spot. Press **G** (good), **B** (bad) or **S** (saturated) for your quality call (it moves to the
   next EB), **M** / **N** if the channel-3 signal is / is not a mitotic MIC, **O** if the outline is
   right. Each row shows the area, threshold and slice; an orange **Selection looks wrong** line means the
   outline is tiny, on a slice 3 or more away from your mark, off the mark, much smaller than the spot at
   the mark, peanut-shaped (maybe two bodies: look for a MIC beside the EB), on the same spot as another good EB
   (call one of them **B**, or it counts twice), or that only one slice passed FIJIDTAcc's checks (often a blurred
   one: look at the other slices). It is only a warning, many of these EBs are fine. If the outline is wrong, click **Fix…**: move the **Slice** slider to where the EB is, press
   **Fit to the EB** (or move Black / White) so a faint EB next to a bright MAC shows, and outline it with a
   **Threshold** (click the EB to centre it), a **Circle** (press on its middle, drag to its edge) or **Points**
   clicked around it; the plot below shows the EB's brightness on every slice. **Use this selection**: the EB
   is measured there (its own slice and centre); FIJIDTAcc's numbers stay beside yours. Tick *hide
   FIJIDTAcc's call* to judge blind.
   **G**, **B** and **S** move the frame to the EB below but never open the next page; **✕** clears a call. An orange
   **Duplicate of EB 1** means the same EB was marked twice: leave it B, or it counts twice (the app asks if you
   press G). To undo a fixed selection: **Fix…**, then **Back to FIJIDTAcc's selection**.
   All EBs of the image are on one page: scroll down for the rest. **Next not reviewed** goes to the next EB
   without a call, on this image or another, and says when there is none left.
   **✓ EBs all good, next image**: every EB you have scrolled to is right as FIJIDTAcc called it (call, outline, and the
   MIC check where it flagged one); your own calls are kept and each one is logged as "All good". EBs further
   down are not confirmed unseen: it scrolls to them, and you press it again. A saturated EB (S)
   is left for you: the page stays open with it framed until you press G, B or S. FIJIDTAcc says S when any pixel in the box (or in the selection, if you set *Saturated pixels in* so) reaches the camera's
   maximum, also one of a MAC beside the EB: press **S** if the EB itself is saturated, **G** if only the MAC is and
   the outline is right. S never counts as good and is counted apart from bad. **Saved stack…** opens that EB's saved stack (every slice and channel,
   FIJIDTAcc's selection as a mask) in its own small viewer. **Its cell ▸** jumps to the EB's cell.
3. **Cells tab.** Each cell is shown on DAPI and DIC (tick more channels and pick colours at the top;
   the key explains the marks: yellow circle MIC, yellow dashed MAC, red cross mitotic MIC, blue cross EB).
   **Markers…** changes the marker colours, shapes and sizes.
   Keep or exclude each cell and correct the MAC and MIC counts if the circles are wrong (a cell can have
   3-4 MICs while they divide). The mouse wheel never changes a count box (scrolling the list over it is
   safe): type the number or use its arrows. A count you changed shows orange with the found one beside it, and a cell with
   **No MAC** is flagged (every cell has one: fix the outline or the count); **All good** leaves it for you.
   The automatic MIC search looks at the max projection, where a MIC just above or below the bright MAC is
   hidden, and it does not count a MIC-like spot that has an EB mark on it. So a cell with **No MIC**, or
   with **EB or MIC?** (such a spot), is flagged: click **Find MICs slice by slice…**, move the Slice slider
   through DAPI and channel 3, click each MIC where it shows (pick *mitotic MIC* first for a dividing one),
   click a mark again to take it away, click an "EB or MIC?" ring to count it as a MIC, then **Save**: the
   MIC and mitotic counts follow your marks (`review/mic_points.csv`). Use the same window to examine the
   signal: pick the right picture's channel, set black and white for each, zoom with the wheel at the pointer,
   move with a right drag (**Whole cell** zooms back out), read both intensities under the pointer, and pick
   *Look only: line profile* to drag a line and see the intensity along it. Looking never changes a mark or a review. An EB's own call never changes here:
   make it on the EBs tab (**Its EBs**). Fix an outline with one click: **Split in 2** (orange when the cell is
   flagged *large* or *2+ macronuclei*: cut midway between its MACs, or across the middle), **Merge** with
   the neighbour picked beside it, **Grow** / **Shrink** by 1 µm, **Delete** (not a cell), or **Redraw…**:
   click around the cell in the viewer, double-click, then **Save outline**. To move the outline
   you have: **Drag points…** puts points all around it in the viewer; drag any point and the cell
   follows. The buttons that appear below it do the rest: **Add (I)**, then click the line; **Remove (X)**, then
   click a point; **Drag (D)** to drag again. The **points** box sets how many there are: a few (6 to 10) for a plain
   oval, more for a cell squeezed between others. Changing the number never changes the cell. Then
   **Save outline** (or **Cancel**). Each edit is saved at once and
   logged; cell numbers stay the same, so your other reviews stay with their cells. After a split or merge, set keep / exclude and the counts again.
   While outline changes are not saved, an orange bar at the top of the window says so (**Save outlines** /
   **Undo changes**), and the app asks before another button, another image or closing would drop them. (**Fix in viewer**
   still paints by hand.) **✓ Cells all good, next image** keeps every unflagged cell with its outline OK and
   excludes every cell touching the image edge (not a whole cell: it is left out of EBs per cell, but its EBs
   keep their own calls and still count; a Keep or Exclude you already gave stands). Other flagged cells are left for you (shown in orange: decide Keep or Exclude, then press it again).
   It confirms cells only: if EBs of the image have no G, B or S yet, it lists them and offers to go to them. Cells are
   always whole: holes inside a cell are filled (also in cells saved before). Each cell shows its counts in
   large type (EBs, MAC, MIC, mitotic MICs); correct MACs, MICs and mitotic MICs in the boxes below it. **Its EBs ▸** jumps to the cell's EBs; the tab you switch to always
   opens at the EB or cell you clicked last. An EB without a blue cross
   was never marked: **Add missed EB here…**, click it in the viewer, then **Measure added EBs**.
   The shortcuts of each tab are listed at its top (**Keys**), and each has a button. Hover over any button or box to
   read what it does.
4. **Export answer key (ebmn tune)** for tuning, and **Save reviewed tables** for statistics
   (`results/reviewed_results.csv`, `results/reviewed_cells.csv`: one row per EB / cell with the final
   numbers; `results/review_counts_images.csv` and `review_counts_groups.csv`: per image and per strain, cells
   found, counted and excluded and why, EBs G / B / S, MACs, MICs and mitotic MICs; who reviewed what and when
   is in `review/`). Every click is saved at once with your name and
   the time in `review/audit_log.csv`.

**Statistics for a paper (mixed model):** the Mann-Whitney p in the table treats every EB as
independent and is not corrected for testing many strains. Once cells are outlined in the images, tick
the groups with the control first (**Make selected group the reference**), pick the measure and click
**Run mixed model**. It fits a Gamma GLMM with the cell as random effect and compares every strain with
the control by Dunnett's test (R: glmmTMB and emmeans, step 7 of Part A). The small table shows each
strain's ratio to the control with its 95% CI and Dunnett p, and EBs per cell the same way; a window
shows the model checks. `results/mixed_model/.../report.md` has everything, including a methods
paragraph. Choose *imaging date and cell* (or *imaging date, image and cell*) when strains were imaged on different days.
The date is the 8 digits at the start of the file name (the folder's date is used only if the file name has none). If a
file name has the wrong date, don't rename the image: make `dates.csv` in the output folder with the columns `image,date`
and one line per image, such as `20210719_Twi8KO_set2_pos_2,20210819`. Older
results in a spreadsheet: `ebmn stats old.xlsx --control SB210 -w "<output folder>"`.

**After the hand review:** **All stats + animation** (or **Statistics…** in the review window) uses
your reviewed calls and runs the mixed model, a Welch t-test and Mann-Whitney U per cell (Holm), and EBs
per cell, then shows the EBs dropping from strain bins into the plot with the p-values. Report the mixed
model; the classic tests are for comparison. The marks and methods are explained in `docs/METHODS.md`.

![Compare groups: groups made from the file names, mean EB area per strain and p against WT](images/08_compare_groups.png)

![EB gallery by group: each strain's images (lettered) and EB tiles tagged with image and mark](images/09_eb_gallery_by_group.png)

The pictures in this protocol come from a made-up example stack (`scripts/make_protocol_pictures.py`),
not from lab images.

## Part D: train the CNN, collect and share results

1. **Train.** After adding at least 3 images to the training set, set **Epochs** (30 is a good
   start) and click **6. Train CNN on the training set**. Training takes a few minutes on a laptop.
   The new model is saved and selected automatically, and the status line reports how many EBs it
   found on an image it did not train on. Every round of review and training makes the next
   suggestions better.
2. **Find your results.** Everything is in the output folder (default `ebmn_output` in the data
   folder):

   | Where | What it holds |
   | --- | --- |
   | `results/summary.csv` | One row per image and data type (raw or deconvolved): EBs measured, good/bad/saturated, mean area and intensity of good EBs |
   | `results/all_results.csv` | Every FIJIDTAcc row from every image, for statistics |
   | `results/reviewed_results.csv`, `reviewed_cells.csv` | The same with your review: final G/B/S, fixed areas (with their slice and centre), cells kept, MAC/MIC counts |
   | `results/review_counts_images.csv`, `review_counts_groups.csv` | Counts per image and per group: cells found / counted / excluded (why), EBs G/B/S, MACs, MICs, mitotic MICs |
   | `results/selection_checks.csv` | From `ebmn review checks`: every selection that looks wrong, and why |
   | `results/whole_cells.csv` | One row per cell: its size, MAC and MIC areas (FIJIDTA), EBs marked and good, mean EB area, and what to check |
   | `review/` | Your reviews, the review sample and the audit log (who changed what, when) |
   | `images/<image>/eb_stacks/` | The evidence of every selection, saved when measuring (~0.3 MB per EB): `eb_stack.tif` (all EBs of the image as frames: every slice and channel, plus FIJIDTAcc's selection mask and outline; open in Fiji and scroll T), `eb_context.tif` (50 µm around each EB), `eb_index.csv` |
   | `images/<image>/` | That image's marks (`marks.csv`), a Fiji ROI zip (`marks_rois.zip`), CNN suggestions, FIJIDTAcc tables and logs (`results_deconvolved.csv` too if you measured deconvolved data). Big files only if ticked in Saving: the deconvolved stack, and FIJIDTAcc's per-EB images (needed later for U-Net training) |
   | `manifest.csv` | Every image and its status |
   | `training/training_set.csv` | What was added to the training set |
   | `training/cell/` | The cell model's training set: picked images, black and white masks, example pictures (Part E) |
   | `models/` | Each CNN you trained (`.pth`) with a `.json` note on what it was trained on |

3. **Open marks in Fiji.** Drag `marks_rois.zip` onto Fiji with the stack open; the marks load into
   the ROI Manager. To get a premarked TIFF instead, click **Save premarked TIFF…** in the app.
4. **Share or archive.** Click **Package outputs (.zip)**. A zip of the whole output folder lands
   in `ebmn_output/exports/`. It leaves out the raw images and model weights, so it stays small
   enough to email or attach to a thesis archive.

## Part E: teach a cell model from your corrected outlines

The automatic outlines follow fixed rules. A *cell model* learns from the outlines you corrected
instead. It is the first of four models, built one at a time: cells, then macronuclei (MACs),
micronuclei (MICs) and EBs. Each learns from pairs: the image, and a black and white mask of the same
size with the objects in white, like FIJIDTAcc's EB images and their `_BW` masks. The cell model looks at
DIC, where a cell's edge shows best, together with DAPI. DIC is the channel you named *DIC* under the
channel names, or channel 1 if it has no name.

Commands go in the Miniforge Prompt (`conda activate ebmn` first). `<out>` is your output folder.

1. **Outline** the cells of all images if you have not yet: **Find cells in batch**.
2. **Pick images to correct:** `ebmn model pick -w "<out>" -n 30`. It takes the same number from every strain,
   spread over imaging dates, and sets about 1 in 5 aside as *test* images. Images of one strain from
   one day are never in both sets, because they look alike and the test would be too easy. To use only some
   strains, name them: `--strains SB210 N2KO` (capital letters don't matter). Images in none of your groups
   are left out once you have groups, because their strain is not certain. Picking again with
   other strains keeps the images you finished, and your outlines are never deleted.
3. **Correct them.** Open **Review EBs and cells…**, choose *cell model images* at the top and go to
   the **Cells** tab. Fix the outlines (Split, Merge, Drag points…, Redraw…). A cell that has no outline at all:
   open the image, paint it with a new number on the *Cells* layer, then **Save cells + count EBs**.
   When **every** cell is right, also those cut by the image edge, tick **All outlines right: use for the
   cell model**. Only ticked images are used: a cell left without an outline teaches the model that it
   is background. Correct the *test* images with the same care. `ebmn model status -w "<out>"` shows what is left.
4. **Make the masks:** `ebmn model export -w "<out>"`. Look at the pictures in `training\cell\examples`: the image,
   your outlines, the black and white mask, and single cells. Run it again after more
   corrections; only changed images are redone.
5. **Train:** `ebmn model train -w "<out>"`. This keeps the computer busy, so start it when you don't need it.
   The model is saved in `models\` with a `.json` note listing its images.
6. **Test:** `ebmn model test -w "<out>"` compares the model and the automatic outlines with yours on the test
   images: cells found, cells merged or split, how far the area is off, and how many EB marks land in the right
   cell. Use the model only if it does better. Each look at the test images is counted in `test_log.csv`.
7. **Use it:** in the *Cells* box choose *Trained cell model* under **Outline on**, then **Find cells** as usual
   (or `ebmn cells "<data folder>" -w "<out>" --model "<out>\models\cell_unet_….pth"` for all images: outlines you
   checked or fixed are always kept, the other automatic ones are replaced).

Want more images later? `ebmn model pick -w "<out>" -n 50` adds 20 to the 30 you have; test images stay test images.

**What to keep:** the whole `training\cell` folder. `images.csv` says which image is for training or
testing and who finished it when, and `index.csv` which outlines each mask was made from. It holds
no raw stacks, only small copies.

## Tuning the settings (optional)

To check whether the default FIJIDTAcc or CNN settings suit your images, or to choose your own,
use `ebmn tune` (details in [TUNING.md](TUNING.md)). It locks 20% of your images away, tries many
settings on the rest with 5-fold cross-validation, and reports the best and the defaults on the
locked images. FIJIDTAcc is scored against your own Good/Bad calls (tables you corrected by hand, or the
answer key from the review window: `--labels ebmn_output\review\labels.csv`),
and the CNN against your marks. Measure with the result using `-c <tune folder>\best_config.yaml`.

## Python engine or Fiji: same results

FIJIDTAcc runs in Python by default. The Python engine repeats the macro step by step: the first
circle by DTA, the brightest pixel (HIP) on each slice, DTA pass 2, the quality checks, ImageJ's
Watershed and the choice of slice. It also copies ImageJ's own rounding, outlines and perimeters,
so the numbers match. The golden test checks both engines on Patrick's three reference stacks every
time the code changes.

| Check (3 golden stacks, 23 marked EBs) | Fiji (macro) | Python engine |
| --- | --- | --- |
| Good EBs | 21 of 23 | 21 of 23 |
| Mean area of good EBs | 5.0126 µm² | 5.0126 µm² |
| Mean intensity of good EBs | 1141.337 | 1141.337 |
| Time to measure | about 23 s plus Fiji's start | about 2 s |

For big runs use the Python engine: on the lab PC, Fiji 2025 (`fiji-windows-x64.exe`) runs the
headless macro but does not exit afterwards, so a batch in Fiji stalls after the first chunk.

To compare them yourself, measure an image with *Measure with: Python*, then again with *Fiji*: the
results tables are the same. Each macro step next to its Python code, and both engines' outputs side
by side, are in [Macro and Python side by side](MACRO_VS_PYTHON.md) and
[FIJIDTAcc in Python](../fiji/PYTHON_ENGINE.md).

## Learn: how it works

Twenty-four short animations explain the ideas behind each step. In the app, click
**Learn: how it works (animations)…** at the top of the panel (◀ Previous / Next ▶ to page
through), or the ⓘ next to any setting. All twenty-four are also in the
[README's Learn section](../README.md#learn-how-it-works).

1. **Fluorescence and DAPI:** DAPI sits in AT-rich DNA, absorbs UV (~358 nm) and emits blue
   (~461 nm); a dichroic mirror and filters let only that blue light reach the camera.
2. **DAPI vs antibody staining:** DAPI binds DNA itself, so every bit of DNA glows. An antibody stain
    finds one target (for example pH3S10): the primary antibody binds it, and secondary antibodies
    carrying fluorophores bind the primary and amplify the signal. Only DAPI's intensity follows the
    amount of DNA.
3. **Magnification and NA:** magnification decides how big each pixel is (camera pixel ÷
   magnification, 6.5 µm ÷ 40 ≈ 0.16 µm); NA decides how sharp the picture is.
4. **Pixel size and area:** a wrong pixel size scales every area.
5. **Numerical aperture:** a wider lens catches steeper light, so the blur spot shrinks
   (0.61·λ/NA). Read NA off the objective barrel.
6. **Slices:** each EB is sharpest on one slice; mark it there.
7. **Z-stack:** slices about 1 µm apart stack into a 3D volume; FIJIDTAcc checks every slice
    within 9 µm and keeps the brightest good one.
8. **PSF and deconvolution:** how one point blurs in 3D, and how deconvolution undoes it (an
   optional extra copy).
9. **Widefield vs confocal:** a widefield camera also collects light from above and below focus, so
    every slice carries haze (the macronucleus glows in slices where it isn't). A confocal's pinhole
    blocks that light, so each slice shows only its own plane. Choose the microscope in Settings
    (widefield or confocal), so deconvolution uses the right PSF.
10. **Threshold in 3D:** one threshold cuts the same EB through every slice of the stack.
11. **Derivative threshold analysis (DTA):** 8 lines out from the centre; where the brightness
    drops fastest is the edge, and the mean of those 8 values is the EB's threshold.
12. **Hand, threshold or algorithm:** one made-up circle whose real size is known (the ground truth).
    Every hand tracing (simulated) and every threshold cutoff gives another area; an algorithm picks
    the cutoff by the same rule every time. Pixel size changes the answers too, so compare only areas
    measured with one algorithm and one pixel size.
13. **Watershed in 3D:** splits an EB from a touching nucleus.
14. **Circularity:** 4π·area/perimeter²; FIJIDTAcc's default minimum is 0.5, and Watershed splits
    EBs from touching nuclei.
15. **Filters the CNN sees:** top-hat, CLAHE and blur make EBs stand out.
16. **Mitotic micronucleus check:** three DAPI spots outside the macronucleus look alike: one EB and a
    micronucleus dividing in two. α-pH3S10 lights up both halves, so they become bad selections and only
    the EB counts.
17. **CNN1:** a 50 px window slides over the image and scores each spot.
18. **Training:** your kept marks (1) and deleted suggestions (0) teach the CNN.
19. **CNN1 → FIJIDTAcc → CNN2:** after the mitotic MIC check, the good EBs' boxes and masks become the
    U-Net's training data.
20. **CNN2 (U-Net) as dots:** pixels and neurons, ReLU on the way, a sigmoid at the end gives each
    pixel a probability of being EB.
21. **One learning step, part 1: the guess:** a CNN small enough to show every number turns one
    made-up patch into a guess, and the loss says how wrong it is.
22. **One learning step, part 2: backpropagation:** the mistake travels back layer by layer and nudges
    every weight up or down. The last picture compares this small CNN with CNN1 and CNN2.
23. **Comparing strains: why many EBs:** with few EBs a real difference hides in the spread; with
    many EBs from several images and replicates the test can see it.
24. **Which EBs belong together:** made-up EBs sorted by strain, day, set, image and cell. EBs that share
    a day, image or cell are alike, so counting each one as independent can show a strain difference
    that is not there. The mixed model takes day, image and cell into account.

## Tips

### File structure

A layout that works well, with one data folder per project and one subfolder per strain:

```
EB_project\                          <- pick this as the Data folder
  WT\
    20210424_WT_set1_pos_1.tif
    20210424_WT_set1_pos_2.tif
  Twi8KO\
    20210424_Twi8KO_set1_pos_5.tif
  ebmn_output\                       <- made by the app; don't edit by hand
    images\Twi8KO__20210424_Twi8KO_set1_pos_5\marks.csv
    results\  training\  models\  exports\  manifest.csv
```

- **Name files `date_strain_set_pos`,** for example `20210424_Twi8KO_set1_pos_5.tif`. Use `_` only
  between the parts (`Twi8KO`, not `Twi8_KO`) and no spaces. Then the ready-made rules in
  **Compare groups…** sort images by strain, strain and set, or date with one click. Strain
  subfolders work too: use the *Subfolder* rule.
- **Only stacks in the data folder.** Every TIFF in the data folder and its subfolders shows up in
  the image list. Keep Fiji results, screenshots and deconvolved copies (`ebmn deconvolve`) in
  another folder, and keep either the original stack or its premarked copy there, not both, or the
  image is counted twice. Output folders (`ebmn_output`) are skipped automatically.
- **Raw images stay untouched.** The app only reads them; everything it makes goes into the output
  folder. Keep the originals on the lab drive or SharePoint as the master copy.
- **Don't rename or move images once you have started.** Outputs are filed by the image's path
  inside the data folder (`images\<subfolder>__<name>\`), so a renamed or moved stack looks like
  a new image and its marks and results don't follow it. The same file name in two subfolders is
  fine.
- **One output folder per project.** Keep using the same *Save outputs in* folder, so marks,
  training set, models and groups build up together. For images in more than one place, use
  **Add another folder…** instead of starting a second output folder.
- **Shared folders:** if several people work on the same SharePoint data, let each person pick an
  output folder of their own (for example in Documents), so two people never edit the same marks
  at the same time. Share results with **Package outputs (.zip)**.
- **Data bigger than your C: drive (SharePoint / OneDrive):** process in batches (a few strains or
  replicates at a time) with the output folder on a drive with room (for example an external drive).
  When a batch is done, free its space by setting its images online-only: in a Command Prompt,
  `attrib +U -P "<file>"` (or right-click the folder > **Free up space**). The files stay in SharePoint
  and download again when opened.
- **Weights:** keep `.pth` files you are given in the app's `weights` folder; models you train are
  saved in the output folder's `models\` with a `.json` note on what they were trained on. `.pth`
  files are big, so **Package outputs** leaves them out: share them directly or through a GitHub
  Release.

### Working in the app

- **Intensity bars:** every picture the app makes from your images has an intensity bar labelled
  *Intensity (a.u.)* next to it, and a µm scale bar. The bar shows the display range: its bottom
  number is drawn black, its top number full brightness, and brighter pixels look the same as the
  top. The numbers are the camera's raw grey values. Fluorescence intensity is in arbitrary units
  because it depends on exposure, gain, lamp and staining, so compare it only between images taken
  and stained the same way. Pictures whose channels are stretched separately have one bar per
  channel.

- **Small screen:** the panel scrolls; drag its left edge to make it wider. If napari's own slider
  is hidden, use the Slice slider in the *View* box.
- **Lost in 3D:** click **Reset view** for the flat view on the brightest slice.
- **Mistake while marking:** Ctrl+Z undoes the last add, delete or move (Ctrl+Y redoes), back to
  when you opened the image.
- **Mark each EB on its sharpest slice.** FIJIDTAcc searches around the mark, but a mark on the
  right slice gives the most reliable result.
- **Train early and often:** after every 3 to 5 reviewed images, click **6. Train CNN**. The
  suggestions get noticeably better each round.
- **Deconvolution:** use the real NA and immersion; a wrong NA gives wrong sharpening. A z-stack of
  one fluorescent bead (Bead PSF) is best. If the deconvolved image looks grainy, lower
  **Iterations** to about 10.
- **Don't denoise the data FIJIDTAcc measures.** Raw stays the reference; the CNN already removes
  background and smooths before it looks for EBs.
- **Wait for the blue bar** to disappear before closing the app; other buttons are locked while it
  runs.
- **Back up** with **Package outputs (.zip)** at the end of a session, especially before updating
  the app.

## Updating

1. Download the ZIP again from GitHub (Part A, step 1) and unzip it over the old folder. Keep your
   `weights` folder.
2. In the Miniforge Prompt: `conda activate ebmn`, `cd` into the folder, then
   `pip install -e ".[ui,bigdata]"` again.

Your output folders are separate from the app, so updating never touches your results.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ebmn` is not recognized | Run `conda activate ebmn` first, in the Miniforge Prompt |
| "No Qt bindings could be found", or `conda activate ebmn` fails | The environment is missing or the app was installed without its window parts: redo Part A steps 4 and 5 |
| The image looks black or shows the wrong stain | Set **DAPI channel** to the right number; the image reloads |
| The panel is cut off or the slice slider is missing | Scroll the panel; use the Slice slider in the *View* box; click **Reset view** |
| The first open of a SharePoint image is slow | OneDrive is downloading it; use **Always keep on this device** on the folder |
| "Set the Fiji launcher first" | Pick the Fiji launcher in Settings (Part B, step 3), or set Measure with to Python |
| Fiji opens but a batch never finishes | Fiji 2025 can stay open after the headless macro; measure with Python (the default) |
| "R was not found" although R is installed | Set `EBMN_RSCRIPT` to the full path of `Rscript.exe` (for example `C:\Program Files\R\R-4.4.1\bin\Rscript.exe`) |
| "FIJIDTAcc wrote no table" | Check that Fiji opens normally on its own and that the DAPI channel is right; the message includes Fiji's own output |
| A step takes too long or was started by mistake | Click **Cancel** in the blue bar; nothing from that step is saved |
| "Enter the objective's NA" | Fill in *Objective NA* in the PSF box, or pick a Bead PSF |
| The deconvolved image looks grainy | Lower **Iterations** to about 10, or use a measured bead PSF |
| The CNN finds nothing | The original notebook weights miss EBs on 12-bit images; review a few images by hand, add them to the training set and train your own (Part D) |
| Slow on a network drive with hundreds of stacks | Make a one-time fast copy: `ebmn to-zarr "<data folder>" "<new folder>"`, then use the new folder as the data folder |

For anything else, open an issue on the
[GitHub page](https://github.com/patpando/FIJIDTA-CNN-workflow/issues) with a screenshot of the
panel.

## Quick reference

| Task | Command (in the Miniforge Prompt) |
| --- | --- |
| Start the app | `conda activate ebmn` then `ebmn ui` |
| Find EBs in a whole folder, no review | `ebmn detect "<folder>" -o points.csv --workspace "<folder>\ebmn_output"` |
| Measure premarked TIFFs (Python engine) | `ebmn measure "<premarked folder>" out\` |
| Another smallest EB, in pixels | `ebmn measure "<premarked folder>" out\ --min-pixels 4` |
| Measure in Fiji instead | `ebmn measure "<premarked folder>" out\ --engine fiji --fiji "<Fiji launcher>"` |
| Saturated pixels only inside the EB's selection | `ebmn measure "<premarked folder>" out\ --saturation selection` |
| Outline cells, EBs per cell | `ebmn cells "<data folder>" -w "<output folder>"` |
| Whole cells with their MAC, MICs and EBs | the same with `--outline whole`; `--measure-only` keeps the saved outlines |
| Mixed model, Dunnett vs control (needs R) | `ebmn stats "<output folder>"` or `ebmn stats old.xlsx --control SB210 -w "<output folder>"` |
| Train from a training set | `ebmn train "<output folder>\training\training_set.csv" -o my_cnn.pth` |
| Tune settings against your Good/Bad calls | `ebmn tune fijidtacc --tables results\*.csv --images "<data folder>" -o tune_out` |
| Cell model: pick images, masks, train, test | `ebmn model pick` / `status` / `export` / `train` / `test`, each with `-w "<output folder>"` |
| Zip an output folder | `ebmn package "<output folder>"` |
| Fast copy for big batches | `ebmn to-zarr "<data folder>" "<new folder>"` |
