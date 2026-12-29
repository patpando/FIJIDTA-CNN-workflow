# Picture guide to the app

What every button and box in the app does, with a picture of each part, and how to use it. Every picture has yellow
numbers; the list under it uses the same numbers.

New here? Do [Quick start](#quick-start) first and look the rest up when you need it. To install the app, see
[Install](../README.md#install-once). The [lab protocol](PROTOCOL.md) has every step in more detail.

The pictures show made-up cells, not lab images. In the app you can also **hover** over any button for a short tip, or
click its **ⓘ** for a longer one.

**Words used here:** *EB* = chromatin extrusion body. *MAC* = macronucleus, the big one. *MIC* = micronucleus, the small
one. *FIJIDTAcc* = the published method that measures EBs. *CNN* = a trained model that suggests where EBs are.

**Contents**

| Main window | Other windows |
| --- | --- |
| [Quick start](#quick-start) | [Compare groups](#compare-groups) |
| [The window](#the-window) | [Statistics](#statistics) |
| [Settings](#settings) and [Image info](#image-info) | [Review: the window](#review-ebs-and-cells-by-hand) |
| [Data: open your images](#data-open-your-images) | [Review: one EB](#review-one-eb) |
| [Mark EBs](#mark-ebs) and [CNN suggestions](#let-the-cnn-suggest-ebs) | [Review: fix a selection](#fix-a-selection) |
| [Measure and read the results](#measure-and-read-the-results) | [Review: one cell](#review-one-cell) |
| [View](#view-slices-3d-and-channels) and [channels](#channels), [autofluorescence](#subtract-autofluorescence) | [Review: find MICs](#find-mics-slice-by-slice) |
| [Cells: EBs per cell](#cells-ebs-per-cell) and [outlines](#fix-an-outline-by-dragging-points) | [Learn](#learn-animations) |
| [Train the CNN](#train-the-cnn) | [Which tool do I need?](#which-tool-do-i-need) |
| [Optional: filters, deconvolution, saving](#optional-boxes) | |

## Quick start

1. **Open the app:** in the Miniforge Prompt type `conda activate ebmn`, then `ebmn ui`.
2. **Pick your folder:** in the *Data* box, click **…** next to *Data folder*. Your images appear in the list.
3. **Check two things:** *DAPI channel* (in *Settings*) and *Pixel size* (in *Image info*).
4. **Click an image** in the list to open it.
5. **Mark the EBs:** press **2** and click each EB on the slice where it is sharpest.
6. Click **4. Measure with FIJIDTAcc**. Green = good, red = bad, yellow = saturated.
7. Click **Find cells**, check the outlines, then **Save cells + count EBs**.
8. Do the same for your other images (**Next ▶**), or many at once with *Batch*.
9. Click **Review EBs and cells…** to check the calls by hand.
10. Click **Compare groups…** to compare strains and run the statistics.

Your original images are never changed, and marks are saved when you go to another image.

## The window

![The app with an image open](images/guide/01_window.png)

1. **The image.** Scroll to zoom, drag to move.
2. **Layer controls.** Tools for the selected layer, for example adding and deleting marks.
3. **Layer list.** Everything drawn on the image. Click a name to select that layer; click the eye to hide it.
4. **Slice bar.** Moves through the z-stack.
5. **EB / MN workflow.** The app's own panel. Scroll down in it to see all the boxes. If the right side is cut off, drag
   the three dots on its left edge to make it wider.

## Settings

What you are looking at, and with what. The app remembers these for each output folder.

<img src="images/guide/02_settings.png" width="620" alt="Settings box">

1. **Learn:** animations that explain how everything works ([see below](#learn-animations)).
2. **Body type:** EB, micronucleus (MN) or other. This sets the size limits.
3. **Objective:** 40x or 63x.
4. **Microscope:** widefield or confocal.
5. **DAPI channel:** which channel is DAPI (2 for Lee lab stacks). If the image looks wrong or black, check this first.
6. **Smallest EB:** an outline with fewer pixels than this is rated Bad. EBs start at 9 pixels (3 × 3); the size in µm² is for
   the open image. Lower it if your real EBs are smaller. It counts from the next time you measure; use the same number for all
   images you compare.
7. **CNN weights:** the model file (`.pth`) that suggests EBs. Not needed if you mark by hand.
8. **Measure with:** *Python* is fast and gives the same table as *Fiji*.
9. **Saturated pixels in:** *EB box* (the default, as FIJIDTAcc does) makes an EB saturated (S) when any pixel in its box
   is at the camera's maximum. *EB's selection only* ignores bright pixels beside the EB, for example in the MAC. It counts
   from the next time you measure; use the same choice for all images you compare.
10. **Fiji launcher:** only needed if you measure with Fiji.
11. **Training set:** the file that collects your examples for [training the CNN](#train-the-cnn).

## Image info

<img src="images/guide/03_image_info.png" width="620" alt="Image info box">

1. **Size:** width, height, slices, depth and channels of the open image.
2. **Pixel size:** µm per pixel. Every area depends on it. If it says **unknown**, click **set** and type it in: you can't
   measure without it.
3. **Z step:** µm between slices.
4. **Objective NA:** printed on the objective. Only [deconvolution](#deconvolution) needs it.
5. **Immersion:** oil, water, air…, also printed on the objective.

## Data: open your images

<img src="images/guide/04_data.png" width="620" alt="Data box with the image list">

1. **Data folder:** click **…** and pick the folder with your stacks.
2. **Save outputs in:** where marks and results go. Pick a folder in your own Documents if the data folder is shared.
3. **Include subfolders:** also list images in folders inside the data folder.
4. **Add another folder…:** list one more folder.
5. **Filter:** type part of a name, a status (`measured`) or a group (`WT`) to shorten the list.
6. **Image list:** click an image to open it. Ctrl-click or Shift-click selects several. The symbol shows how far each one
   is: ○ new, ◔ CNN run, ◑ marks reviewed, ● measured, ★ in the training set.
7. **Previous / Next:** go through the list one by one.
8. **Package outputs (.zip):** one file with all your results to share. Raw images are left out.
9. **Batch:** pick *Selected images* or *All images shown*, then **Find candidates** (CNN) or **Measure all marked**.

## Mark EBs

The app measures only what is marked. Marks are cyan circles on the *EB marks* layer. To change them, click
**EB marks** in the layer list, then use these buttons at the top left:

<img src="images/guide/11_mark_tools.png" width="350" alt="Tools for the marks">

1. **Delete** the selected marks (key **Delete**).
2. **Add** (key **2**): click on an EB to mark it.
3. **Select** (key **3**): click a mark, then press **Delete** to remove it.
4. **Move around** (key **4**): drag the image without changing marks.

**How to do it well:** move to the slice where the EB is sharpest, *then* click its middle. Don't mark the MAC or its MIC.
**Ctrl+Z** takes back a change.

## Let the CNN suggest EBs

The numbered buttons in the panel are the steps for one image, from top to bottom:

<img src="images/guide/07_steps.png" width="620" alt="Workflow buttons">

1. **Open one stack…:** open a single file without choosing a data folder.
2. **Find candidates (CNN):** the model looks for EBs. Needs *CNN weights*.
3. **Min confidence:** higher = fewer, surer suggestions.
4. **Accept shown:** turns the suggestions you see into marks.
5. **Measure with FIJIDTAcc:** see [below](#measure-and-read-the-results).
6. **Save and export:** a copy of the image with its marks (for Fiji), or the marks or results as a table.
7. **Show EB boxes, stacks and masks:** the pictures FIJIDTAcc made of each EB. Only there if you measured with Fiji and
   ticked *Keep FIJIDTAcc's EB images*.

![CNN suggestions on an image](images/guide/32_candidates.png)

1. The circles are suggestions, colored by how sure the CNN is. Move through the slices to see them all.
2. Click **Find candidates**.
3. Change **Min confidence** until the circles look right.
4. Click **Accept shown**.

Suggestions can be wrong. After accepting, check every mark: delete the wrong ones and add the missed ones.

## Measure and read the results

Click **4. Measure with FIJIDTAcc**. It takes a few seconds.

![An image after measuring](images/guide/12_measured.png)

1. Each EB is drawn at its measured size: **green** = good, **red** = bad, **yellow** = saturated (too bright to trust).
   Circles show on the EB's own slice, so move through the slices to see them all.
2. The table has one row per EB. Click a row to jump to that EB.

<img src="images/guide/13_results.png" width="620" alt="Results buttons and table">

1. **Status line:** what the app just did, or what is missing. Read it when a button seems to do nothing.
2. **Explain selected EB:** an animation of how the EB you picked in the table was measured
   ([example](images/06_explain_EB1.gif)).
3. **EB gallery:** one picture with every EB and its outline.
4. **EB figure:** a figure with a few EBs in every channel, in black and white or color
   ([example](images/07_eb_figure.png)). Ctrl-click rows to choose the EBs.
5. **EB box / 20 µm / 50 µm:** how much around each EB the gallery shows.
6. **EBs in all channels:** every EB in every channel.
7. **check:** the channel where a real EB should be dark (channel 3, α-pH3S10, in Lee lab stacks).
8. **signal ≥:** how much brighter than its surroundings counts as a signal.
9. **Mitotic MIC check:** an EB that lights up in that channel is really a dividing MIC, so it becomes bad (B).
   Untick this if your images have no such stain.
10. **Table:** quality (G good, B bad, S saturated), area, circularity (1 = perfect circle) and slice. Red rows had a signal
    in the check channel.

**EB gallery** (3), largest EB first. The two red ones are a dividing MIC:

![EB gallery](images/guide/14_eb_gallery.png)

**EBs in all channels** (6). EBs 3 and 4 light up in channel 3, so they are not EBs:

![EBs in all channels](images/guide/15_ebs_in_all_channels.png)

## View: slices, 3D and channels

Only changes what you see, never the results.

<img src="images/guide/06_view.png" width="620" alt="View box">

1. **Slice:** move through the z-stack.
2. **3D view:** see the stack in 3D; click again to go back.
3. **Reset view:** back to the whole image. Use it when you are lost.
4. **Undo / Redo** changes to the marks (Ctrl+Z, Ctrl+Y).
5. **Load other channels:** show the other channels over DAPI. Click again to hide them.
6. **Color (LUT):** pick a layer, then its color.
7. **Channels…:** name the channels and choose their colors.
8. **Channels side by side:** save a picture of this slice with every channel next to each other.

### Channels

<img src="images/guide/16_channels.png" width="620" alt="Channels window">

1. **What the channel is.** Name your DIC channel *DIC*: the app uses that name to find whole cells.
2. **Its color.**
3. **In merge:** show it when the channels are laid over each other.
4. **Subtract:** take an autofluorescence channel away, only for looking. See [below](#subtract-autofluorescence).

With **Load other channels** on:

<img src="images/guide/17_channels_on.png" width="800" alt="DAPI in cyan and channel 3 in red">

1. DAPI is cyan and channel 3 is red here, so the two halves of the dividing MIC stand out.
2. Each channel is a layer: click its eye to show or hide it.

### Subtract autofluorescence

Cells glow a little by themselves, in every channel. If you recorded a channel with only that glow (channel 4 here), the app
can take it away from the other channels, so a real stain stands out. **It only changes what you see:** FIJIDTAcc, the CNN
and the MIC check always use the images as recorded.

Click **Channels…**:

<img src="images/guide/34_subtract_window.png" width="620" alt="Channels window with channel 4 picked to subtract">

1. **Name the channel** *autofluorescence*.
2. **Subtract:** pick that channel.
3. **factor:** how much of it to take away. Leave it on *auto* first: the app compares how much brighter the cells (without
   their MACs) are than the empty slide in both channels. If your stain fills the whole cell, set the factor yourself. Set a higher number if glow is left, a lower one if real
   signal goes away. Then click **OK**.

Now click **Load other channels**. The layer list has the subtracted channels:

<img src="images/guide/35_subtract_layers.png" width="324" alt="Layer list with the subtracted channels">

1. **Ch 3 − Ch 4:** channel 3 without the glow. It is shown instead of channel 3.
2. **DAPI − Ch 4 (look only):** switched off; click its eye to see it.
3. **DAPI:** as recorded. This is the one that is measured.

The message under the buttons gives the factor used for each channel. **Channels side by side** saves the subtracted
channels as a picture. The app stretches the contrast of each layer by itself, so the empty background can look brighter
after subtracting; it is not, it keeps its level.

**Always look at the autofluorescence channel by itself first.** These made-up cells show why (channel 3 has the same
brightness scale before and after):

<img src="images/guide/36_subtract_before_after.png" width="800" alt="Channel 3 before and after subtracting channel 4, once working and once with holes at the MACs">

- **Top, it works:** the glow is gone and the two halves of the dividing MIC stay. Small glowing grains can stay a little,
  because their color differs from the rest of the cell. A spot that is also bright in channel 4 is probably
  not real stain.
- **Bottom, it goes wrong:** the MACs also show in channel 4, so it is not only autofluorescence. Subtracting it cuts dark holes
  where the MACs are, and a real signal there would get weaker or disappear. Use channel 3 as recorded for those places.

## Cells: EBs per cell

Outlines the cells and counts the EBs in each one, also cells with none.

![Cells found on an image](images/guide/18_cells.png)

1. **The image:** each cell has an outline and a label such as `3: 2 EB` (cell 3 has 2 EBs). ⚑ means look at this cell, for
   example because the image edge cuts it. Flagged cells are left out of EBs per cell.
2. **Outline on:** *Whole cells (DIC edge, one per MAC)* is best when there is a DIC channel. Otherwise use *DAPI (stretched)*.
3. **Find cells:** draws the outlines.
4. **Save cells + count EBs:** saves them. Do this after every change.
5. **Find cells in batch:** does all the images picked under *Batch*. Cells you already saved are kept.
6. **Measure cells, MACs, MICs and EBs in batch:** a table with one row per cell (`results/whole_cells.csv`). Correct and save
   the outlines first. For cell sizes, use only rows where `area_ok` is True.
7. **Drag points on a cell:** change an outline by hand.

The outlines are found automatically and can be wrong, above all where cells touch. Look at each image before you save.

### Fix an outline by dragging points

![Dragging points on a cell](images/guide/19_drag_points.png)

1. White points sit around the cell. Drag one and the outline follows.
2. **Drag points on a cell:** first click *Cells* in the layer list and pick the cell's number as the *label*, then click this.
3. **Drag (D):** move points.
4. **Add (I):** click the line to add a point.
5. **Remove (X):** click a point to take it away.
6. **How many points:** few for a plain oval, more for a squeezed cell. Changing this never changes the shape.
7. **Done:** then click **Save cells + count EBs** to keep it.

It is often easier to fix cells in the [review window](#review-one-cell), which shows them one by one.

## Groups

<img src="images/guide/05_groups_box.png" width="620" alt="Groups box">

1. **This image is in:** the open image's group.
2. **Group name:** type a strain or condition. Use `/` for a group inside a group, such as `WT/replicate 1`.
3. **Add selected images:** puts the images selected in the list into that group.
4. **Compare groups…:** tables and statistics.
5. **Review EBs and cells…:** check everything by hand.

## Compare groups

Do you have many images? Let the file names make the groups (3) instead of adding images by hand.

![Compare groups window](images/guide/20_compare_groups.png)

1. **Groups:** tick the ones to compare. The arrow shows the images in a group.
2. **Edit groups:** make, rename or delete groups, and add or remove images. Your image files are never touched.
3. **Group by file name:** pick a rule, click **Preview**, then **Apply**. Here the 2nd part of the name is the strain:
   `20240110_WT_set1` goes into *WT*.
4. **What to compare:** raw or deconvolved data, only good EBs or all, and which measure (area, brightness, …).
5. **The table:** one row per group. The first row is the reference (your control).
6. **Make selected group the reference:** click your control on the left, then this.
7. **Export CSV…:** save the numbers.
8. **EB gallery by group:** a picture of each group's EBs.
9. **Mixed model:** the statistics for a paper, next.

### Statistics

<img src="images/guide/21_statistics.png" width="800" alt="Statistics after a run">

1. **Random effects:** what EBs have in common. Start with *cell*. If the strains were imaged on different days, pick a choice
   with *imaging date*.
2. **Run mixed model:** compares each group with the reference, and takes into account that EBs of one cell are alike.
3. **All stats + animation:** the mixed model plus a t-test and Mann-Whitney U, using your review, with graphs.
4. **Save graphs…:** copies the graphs (PNG and SVG) to a folder.
5. **Results:** *Ratio to ref.* 1.58 means the mean is 1.58 times the control's. *p (Dunnett)* is the p-value to report.
6. **Notes:** whether the model checks are OK, and where the full report was saved.

It needs saved cells, and R for the mixed model ([Install](../README.md#install-once), step 7). What each test means:
[METHODS.md](METHODS.md).

One of the graphs (made-up data):

<img src="images/guide/22_strip_plot.png" width="520" alt="Strip plot of EB area in two made-up strains">

## Review EBs and cells by hand

Opens with **Review EBs and cells…** in the *Groups* box. Here you say whether the app was right. Each click is saved at
once, and FIJIDTAcc's own table is never changed.

![Review window, EBs tab](images/guide/23_review_window.png)

1. **Reviewer:** type your name first. It is saved with every call.
2. **Review:** which images to show: a sample, this image, or the ones selected in the list.
3. **Make sample…:** picks random EBs, spread evenly over your groups, so you don't have to review every EB.
4. **Only not reviewed / hide FIJIDTAcc's call:** show what is left, or judge without seeing the app's answer.
5. **Export answer key:** your G and B calls, for tuning the settings.
6. **Save reviewed tables:** the final tables with your calls. Click this when you are done.
7. **Statistics…:** opens *Compare groups*.
8. **Channels shown:** tick what to see beside DAPI.
9. **EBs / Cells:** the two tabs.
10. **EBs all good, next image:** agrees with every EB you have scrolled past. Fix the wrong ones first.
11. **Markers…:** change the colors, shapes and sizes of the markers.
12. **The list:** first the whole image with every EB numbered, then one row per EB. Scroll down.

The keys for each tab are listed next to the word *Keys*.

### Review one EB

![One EB in the review window](images/guide/24_review_eb.png)

1. **Pictures:** the measured slice with FIJIDTAcc's outline, the slices around it, then the other channels at the same spot.
   This one glows in channel 3 (red frame), so it is a dividing MIC.
2. **Facts:** area, slice, FIJIDTAcc's call and the cell it is in.
3. **Quality:** **G** good, **B** bad, **S** saturated. The ✕ clears your call.
4. **MIC check:** **M** it is a MIC, **N** it is not. Only shown when the check was run.
5. **Selection OK** (**O**): the outline fits the EB.
6. **Fix…:** the outline is wrong; change it (next section).
7. **Note:** anything worth remembering.
8. **Its cell:** go to this EB's cell on the *Cells* tab.
9. **Saved stack…:** open this EB's own small stack.

**Fast way:** press **G**, **B** or **S**. The frame moves to the next EB by itself.

### Fix a selection

![Fix the selection of an EB](images/guide/25_fix_selection.png)

1. **The EB** with its outline (blue).
2. **Brightness on every slice:** the EB is sharpest near the top of the curve.
3. **Slice:** go to the slice where the EB is sharpest.
4. **Black / White:** make a faint EB visible. Only for looking.
5. **Fit to the EB:** sets black and white for you.
6. **Outline with:** *Threshold* (click the EB), *Circle* (press on the middle and drag to the edge) or *Points* (click around it).
7. **Threshold:** higher = smaller outline.
8. **Use this selection:** saves it.
9. **Paint it in the viewer…:** draw it with a brush instead.
10. **Back to FIJIDTAcc's selection:** undo your fix.

### Review one cell

![Review window, Cells tab](images/guide/26_review_cells.png)

1. **Cells all good, next image:** keeps every cell without a flag and leaves out cells cut by the image edge. Flagged cells
   stay for you to decide.
2. **All outlines right:** tick only when *every* outline in the image is right. Such images can train the cell model.
3. **The list:** one row per cell.

![One cell in the review window](images/guide/27_review_cell.png)

1. **Pictures:** pink = the cell's outline, yellow dashed = MAC, yellow circle = MIC, red cross = dividing MIC, blue cross = EB.
2. **Keep / exclude:** does this cell count?
3. **Outline:** **OK**, or **Fix in viewer** to paint it and then **Save fixed outline**.
4. **Split in 2:** two cells were outlined as one.
5. **Merge:** one cell was outlined as two. Pick its neighbor first.
6. **Grow / Shrink:** 1 µm bigger or smaller.
7. **Redraw…:** click a new outline around the cell.
8. **Delete:** it is not a cell.
9. **Drag points…:** move the outline, then **Save outline** or **Cancel**.
10. **Its EBs:** go to this cell's EBs on the *EBs* tab.
11. **Add missed EB here…:** mark an EB that has no blue cross.
12. **Counts and flags:** orange text says what to check.
13. **MACs, MICs, mitotic:** correct the numbers if they are wrong.
14. **Find MICs slice by slice…:** orange when a MIC may be missing (next section).
15. **Note.**

Buttons 4, 5, 6 and 8 save at once.

### Find MICs slice by slice

A MIC can hide above or below the MAC. Here you go through the slices and click each one.

![Find MICs slice by slice](images/guide/28_mics_by_slice.png)

1. **DAPI.** The wheel zooms, a right drag moves.
2. **A second channel** at the same place.
3. **Brightness** under the mouse in both pictures.
4. **Slice:** move until the MIC is sharp.
5. **Black / white** for the left picture. The right one has its own below.
6. **Right picture:** which channel it shows.
7. **Auto levels / Whole cell:** reset the brightness or the zoom.
8. **What a click does:** mark a MIC, mark a dividing (mitotic) MIC, or *Look only* to plot the brightness along a line you
   drag. Click a mark again to remove it.
9. **Clear marks:** start again.
10. **Save:** the cell's MIC counts follow your marks.

*EB or MIC?* (blue, dashed) is a spot you marked as an EB that looks like a MIC. Click it if it is a MIC.

### Change the markers

<img src="images/guide/29_markers.png" width="700" alt="Markers window">

Opens with **Markers…**. Click a color to change it, and pick the shape, size and line width. **Back to defaults** resets all.

## Train the CNN

The CNN gets better when you teach it with images you have checked.

<img src="images/guide/30_train.png" width="620" alt="Training buttons">

1. **Add this image to the training set:** after checking the marks and measuring. Good EBs become examples of EBs, and CNN
   suggestions you deleted become examples of what is not an EB.
2. **Epochs:** how many rounds to train. 30 is a good start.
3. **Train CNN on the training set:** needs at least 3 images to test itself. The new model is picked for you, and the status
   line says how many EBs it found on an image it had not seen.

Long steps show a blue bar at the top of the panel:

<img src="images/guide/31_job_bar.png" width="620" alt="Progress bar with Cancel">

1. **Progress.**
2. **Cancel** stops the step.

## Optional boxes

You can leave these alone.

### Filters

What the CNN sees. FIJIDTAcc always measures the unfiltered image.

<img src="images/guide/08_filters.png" width="620" alt="Filters box">

1. **Top-hat:** removes the background and keeps small bright spots.
2. **Difference of Gaussians:** another way to bring out spots.
3. **CLAHE:** more contrast in each small area.
4. **Gaussian blur:** less pixel noise.
5. **Look-only filter:** one more, not used by the CNN.
6. **Show filtered / Show each step:** see the result as layers.
7. **Use for new CNN training:** train the next model with these filters.

### Deconvolution

Sharpens DAPI by removing the microscope's blur. The raw image stays the default. Set the *Objective NA* first.

<img src="images/guide/09_deconvolution.png" width="620" alt="PSF / deconvolution box">

1. **Emission:** the color of DAPI's light (461 nm).
2. **Iterations:** more = sharper, but noisier.
3. **Bead PSF:** a stack of one tiny bead from your microscope, if you have one.
4. **Deconvolve DAPI:** makes the sharper copy.
5. **Use for CNN + measuring:** measure that copy. Its results are saved apart from the raw ones.
6. **Side by side:** compare it with the raw image.

### Saving

Marks and results are always saved. These are extras.

<img src="images/guide/10_saving.png" width="620" alt="Saving box">

1. **Keep deconvolved stacks:** big files; they can be made again.
2. **Keep FIJIDTAcc's EB images:** needs Fiji.
3. **EB gallery after measuring.**
4. **An animation for every EB:** slower.
5. **Show the algorithm while measuring:** something to watch.

## Learn: animations

Opens with **Learn: how it works** at the top of the panel.

<img src="images/guide/33_learn.png" width="800" alt="Learn window">

1. **Topics.**
2. **The animation**, with an explanation below it.
3. **Previous / Next.**

The same animations are in the [README](../README.md#learn-how-it-works).

## Which tool do I need?

| I want to… | Use |
| --- | --- |
| see EBs that are too dim | *layer controls* → contrast limits of the DAPI layer |
| get back to the whole image | **Reset view** |
| measure a whole folder | *Batch* → *All images shown* → **Measure all marked** |
| know why an EB is bad | select its row → **Explain selected EB** |
| check that an EB is not a MIC | **EBs in all channels** |
| fix an EB's outline | *Review* → *EBs* → **Fix…** |
| split two cells outlined as one | *Review* → *Cells* → **Split in 2** |
| add an EB I missed | *Review* → *Cells* → **Add missed EB here…**, then **Measure added EBs** |
| compare strains | **Compare groups…** |
| get p-values for a paper | *Compare groups* → **Run mixed model** |
| send my results to someone | **Package outputs (.zip)** |

Something not working? See [Troubleshooting](../README.md#troubleshooting).

---

*For developers:* the pictures come from `scripts/make_guide_pictures.py`, which runs the app on made-up stacks and draws the
numbers on the real buttons. Run it again when the app changes, then check the numbered lists.
