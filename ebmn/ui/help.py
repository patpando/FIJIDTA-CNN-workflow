"""Short explanations for every part of the app: hover tooltips and ⓘ help windows.

``HELP[key] = (tooltip, longer text, animation or None)``. ``LEARN`` is the ordered gallery of every
animation with a one-line caption (the app's Learn window and the README's "Learn" section). The
animations are made by ``scripts/make_explainers.py`` and live in ``ebmn/ui/explainers/``. Thesis
figures are linked from the FIJIDTA README (not copied).
"""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QMovie
from qtpy.QtWidgets import QDialog, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout

EXPLAINERS = Path(__file__).resolve().parent / "explainers"
FIJIDTA = "https://github.com/patpando/FIJIDTA"
THESIS_FIGS = f"<a href=\"{FIJIDTA}\" style=\"color:#6ab0ff\">FIJIDTA README</a>"

HELP: dict[str, tuple[str, str, str | None]] = {
    "body": (
        "What you are measuring: EBs, micronuclei (MN) or another extranuclear DNA body.",
        "Chromatin extrusion bodies (EBs, <i>Tetrahymena</i>), micronuclei (MN, mammalian cells) and other "
        "extranuclear DNA bodies are measured the same way. The body type sets FIJIDTAcc's box and size limits, in "
        "µm, so they work at any magnification.", None),
    "objective": (
        "Magnification (40x or 63x). Recorded with your results; NA and pixel size are set under Image info.",
        "The magnification is saved with your outputs. The objective's NA and the camera's pixel size differ "
        "between microscopes, so they are never guessed from it: see <b>Image info</b>. The animation shows how "
        "magnification sets the pixel size with a 6.5 µm camera pixel.", "magnification.gif"),
    "microscope": (
        "Widefield or confocal: changes the PSF model used for deconvolution and the detector's saturation value.",
        "<b>Widefield</b>: the whole field is lit and each point blurs above and below focus (emission PSF only). "
        "<b>Confocal</b>: a pinhole removes most out-of-focus light (excitation × emission PSF). It also sets "
        "the value FIJIDTAcc treats as saturated (4095 for a 12-bit camera, 65535 for 16-bit).",
        "widefield_confocal.gif"),
    "channel": (
        "Which channel holds DAPI (1-based, as in Fiji). Only this channel is loaded.",
        "The app reads only the DAPI channel from each stack, which keeps big files fast. Lee lab stacks use "
        "channel 2. If the image looks black or shows the wrong stain, change this number.", "fluorescence.gif"),
    "weights": (
        "The CNN model (.pth) used by 'Find candidates'.",
        "A CNN1 model file. Use one from Patrick, or train your own with steps 5 and 6; new models are "
        "saved in the output folder's <code>models/</code> and selected automatically.", "pipeline.gif"),
    "engine": (
        "Run FIJIDTAcc in Python (fast, no Fiji needed) or in Fiji. Both give the same table.",
        "<b>Python</b> is FIJIDTAcc rewritten step by step in Python, down to ImageJ's line profiles, "
        "threshold outlines, perimeters and Watershed. On Patrick's golden images it gives the same table as "
        "the macro in Fiji (21 of 23 good, mean area 5.0126 µm²) in a few seconds instead of starting Fiji. "
        "<b>Fiji</b> runs the macro itself; use it to double-check, or to keep FIJIDTAcc's EB image stacks "
        "and masks for U-Net training (these come only from Fiji).", "dta.gif"),
    "saturation": (
        "Where a saturated pixel makes an EB S: anywhere in its EB box (as FIJIDTAcc does) or only inside its selection.",
        "A saturated pixel is at the camera's maximum, so its real brightness is unknown. FIJIDTAcc rates an EB "
        "<b>S</b> (saturated, not used in the averages) when any pixel in its <b>EB box</b> (8.5 µm wide) is saturated, "
        "because such pixels can affect the EB's intensity profile. That is the default. <b>EB's selection</b> looks "
        "only inside the EB's outline, so a bright macronucleus beside the EB no longer makes it S; the EB is then "
        "good or bad by the other rules. Areas and intensities are the same either way. It is used the next time you "
        "measure, needs <b>Measure with: Python</b>, and results made with it have a <i>Saturation check</i> column. "
        "Use one choice for all images you compare.", None),
    "min_pixels": (
        "The smallest outline that can be a Good EB, in pixels. Smaller ones are rated Bad. EBs start at 9 (3 × 3).",
        "At 40x even a single point of DAPI is blurred over about 4 pixels, so an outline of 2 or 3 pixels is too small to "
        "trust. With <b>9 pixels</b> no Good EB of the thesis is lost, and empty spots called Good fell from 27% to 9% "
        "(220 spots) and from 32% to 14% (1,000 new spots). Lower it if your real EBs are smaller; the size in µm² beside "
        "it is for the open image, so check it when your pixels are bigger or smaller. FIJIDTAcc's own minimum is 2 pixels. "
        "It is used the next time you measure. Use one choice for all images you compare. Macronuclei and "
        "micronuclei are not affected.", None),
    "fiji": (
        "The Fiji launcher, e.g. ImageJ-win64.exe or fiji-windows-x64.exe. Only needed to measure with Fiji.",
        "Point this at the Fiji program once if you want to measure with Fiji. FIJIDTAcc then runs in Fiji in "
        "the background; your results are the same as running the macro by hand.", None),
    "training_set": (
        "The CSV that collects reviewed EBs (and deleted CNN suggestions) for training.",
        "Step 5 adds the open image to this file: EBs FIJIDTAcc rated good are examples of EBs, CNN "
        "suggestions you deleted are examples of what is not an EB. Step 6 trains on it.", None),
    "pixel_size": (
        "Width of one pixel in µm. FIJIDTAcc's areas (µm²) depend on it. 'known' = from the file or set by you.",
        "Every area is <i>number of pixels × pixel width²</i>, so the pixel size must be right. It is read from "
        "the file when Fiji saved it with a calibration; otherwise it shows <b>unknown: set</b>. Find it in "
        "Fiji (Image › Properties) or as camera pixel ÷ magnification (e.g. 6.5 µm ÷ 40 ≈ 0.16 µm). Smaller "
        "pixels count an EB's outline more finely; see Figure 2 of Appendix A in the " + THESIS_FIGS + ".",
        "pixel_size.gif"),
    "z_step": (
        "Distance between slices in µm. Used for 3D display and deconvolution.",
        "The microscope records one focal plane at a time; the z step is the distance between them. Each EB is "
        "sharpest on one slice: mark it there. FIJIDTAcc measures each EB on one slice, so its areas do not depend "
        "on the z step, but the 3D view and the PSF for deconvolution do.", "slices.gif"),
    "na": (
        "Numerical aperture, printed on the objective (e.g. '40x/1.30 Oil' = NA 1.30). Used for deconvolution.",
        "NA = n · sin θ: the refractive index of the medium (air 1.0, oil 1.515) times the sine of the half "
        "angle of light the objective collects. A higher NA collects a wider cone of light and blurs a point "
        "less: resolution ≈ 0.61 · λ / NA (about 0.22 µm for DAPI at NA 1.3). Read it off the objective "
        "barrel; only deconvolution uses it. See Figure 1 of Appendix A in the " + THESIS_FIGS + ".",
        "numerical_aperture.gif"),
    "immersion": (
        "What is between objective and slide: air, water, glycerol, silicone or oil.",
        "Sets the refractive index n in NA = n · sin θ. An NA above 1.0 needs oil, glycerol or water.",
        "numerical_aperture.gif"),
    "psf": (
        "Optional: sharpen DAPI by removing the microscope's blur (Richardson-Lucy). Raw data stays the default.",
        "Every point of light is spread out by the microscope into its point spread function (PSF), about 3× "
        "more in z than in x/y on a widefield. Deconvolution estimates the image before that blur. The "
        "deconvolved copy is kept <i>next to</i> the raw data: tick <b>Use for CNN + measuring</b> to analyse "
        "it, and compare both results. A z-stack of one small bead (Bead PSF) is the most accurate PSF.",
        "psf.gif"),
    "saving": (
        "Big files are only written when ticked; marks, tables and logs are always saved.",
        "Deconvolved stacks are about one channel's size each and can be remade from <code>psf.json</code>. "
        "FIJIDTAcc's per-EB images are needed later for U-Net training.", None),
    "data_folder": (
        "The folder with your stacks: local, network drive or a synced SharePoint/OneDrive folder. Never changed.",
        "Every stack in this folder (and its subfolders) is listed. Files are read where they are; nothing is "
        "copied or changed. For SharePoint, click <b>Sync</b> in the browser and pick the folder in File "
        "Explorer. <b>Add another folder…</b> brings in more folders.", None),
    "outputs": (
        "Where marks, results, groups and models are saved (default: ebmn_output inside the data folder).",
        "One subfolder per image plus <code>results/</code>, <code>training/</code>, <code>models/</code> "
        "and <code>groups.yaml</code>. Pick a folder in your own Documents to keep results private.", None),
    "image_list": (
        "○ new  ◔ CNN run  ◑ reviewed  ● measured  ★ in training. Ctrl/Shift-click to select several.",
        "Click an image to open it; your marks are saved when you switch. Select several for groups and "
        "batch steps. Groups are shown in brackets.", None),
    "filter": (
        "Show only images whose line contains all the words, e.g. 'N2KO set2 measured'.",
        "Filters by name, status or group. Previous / Next and 'All images shown' use only the shown images.",
        None),
    "batch": (
        "Run the CNN or FIJIDTAcc on many images at once. Cancel keeps what is finished.",
        "<b>Find candidates</b> runs the CNN on each image (review them afterwards). <b>Measure all marked</b> "
        "runs FIJIDTAcc on every image with marks: the ones you edited in the app, else the marks saved in the file (premarked TIFF). You can still open any image and add or delete marks first. Images without marks or "
        "without a known pixel size are skipped.", None),
    "groups": (
        "Put images into strains, conditions or working sets (WT, WT/replicate 1) to compare them.",
        "Type a group (use / for subgroups) and add the selected images. <b>Compare groups…</b> shows mean EB "
        "area, % good and more per group, and can group hundreds of images by their file names.", None),
    "review": (
        "Check FIJIDTAcc's EBs and the cells by hand: Good/Bad, the MIC check, the outlines and the nuclei counts.",
        "<b>EBs</b>: each row shows the measured slice with FIJIDTAcc's outline, the slices it searched (the 9 µm "
        "z range) and the MIC channel at the same spot. Three separate reviews: <b>Quality</b> (G, B or S = saturated; keys G, B, S), "
        "<b>MIC check</b> (is the channel-3 signal a mitotic micronucleus? keys M, N) and <b>Selection</b> (OK, or "
        "<b>Fix…</b>: a new threshold, or draw the outline in the viewer). FIJIDTAcc's table is never changed; "
        "the reviews and fixed areas are saved beside it.<br><br>"
        "<b>Cells</b>: each cell with its outline, macronuclei (MAC), micronuclei (yellow circles) and EB marks (red "
        "when over a MAC; such EBs are flagged, not left out). Keep or exclude the cell, fix its outline, correct "
        "the MAC and MIC counts.<br><br>"
        "<b>Make sample…</b> draws a random set of EBs spread evenly over strains and replicates, so a few hundred "
        "reviewed EBs stand for the whole data set. Every change is saved at once with your name and the time "
        "(review/audit_log.csv). <b>Export answer key</b> writes the labels file for <i>ebmn tune fijidtacc --labels</i>.",
        None),
    "view": (
        "Slice slider, 2D/3D, Reset view, undo/redo (Ctrl+Z / Ctrl+Y), other channels and colors.",
        "Move through the z-slices with the slider; each EB is sharpest on one of them. <b>3D view</b> shows the "
        "whole stack; <b>Reset view</b> returns to the flat view on the brightest slice.", "slices.gif"),
    "detect": (
        "Step 2: the CNN suggests where EBs are. Suggestions are not marks until you accept them.",
        "CNN1 looks at the max projection through a 50 × 50 px window that slides over the image and scores "
        "each position for 'EB or not'. Overlapping hits are merged into one point per EB. Raise "
        "<b>Min confidence</b> to see fewer, surer suggestions; click <b>Accept shown</b> to make them marks.",
        "cnn.gif"),
    "min_conf": (
        "Show only suggestions the CNN is at least this sure about (0 to 1).", "", "cnn.gif"),
    "measure": (
        "Step 4: FIJIDTAcc measures every mark (area, intensity, circularity) and rates it good, bad or saturated.",
        "FIJIDTAcc finds the brightest pixel near each mark across nearby slices, thresholds the EB there and "
        "measures it: area, mean intensity and circularity (4π · area / perimeter², 1 for a perfect circle). Its "
        "threshold comes from 8 lines out from the centre (animation). Green = good, red = bad, yellow = saturated. "
        "Needs a known pixel size. More in <b>Learn</b>: thresholding and Watershed in 3D, circularity.", "dta.gif"),
    "cells": (
        "Which cell each EB is in: outline the cells, fix them if needed, and count EBs per cell (also cells with none).",
        "Statistics need EBs <i>per cell</i>: one cell can hold several EBs, many hold none. <b>Find cells</b> outlines "
        "the cells on the DAPI channel stretched until the faint glow of the cytoplasm shows (background removed, "
        "log scale); the cutoff sits 80% of the way from the background to Otsu's threshold so dim cells are not cut "
        "short. Touching cells are split at their macronuclei, one per cell, so each cell of a mating pair counts on its "
        "own. Another channel (autofluorescence, or DIC by its texture) can be picked under <b>Outline on</b>, "
        "and so can a cell model trained on your corrected outlines (protocol, Part E).<br><br>"
        "<b>Whole cells (DIC edge, one per MAC)</b> is picked by itself when the image has a DIC channel. It starts from "
        "the DAPI outlines and pulls each cell onto the dark edge in the DIC. In a crowd, where cells have no edge of "
        "their own, every MAC gets one soft oval and the ovals are squashed against each other: those borders are "
        "estimates, so check them. Every cell ends as a smooth oval: spikes, empty corners and pieces of a neighbour "
        "are cut off.<br><br>"
        "<b>Fixing</b>: select the <i>Cells</i> layer. The brush paints the selected cell number, the bucket recolours "
        "a whole cell (e.g. to merge two), label 0 erases, and a new number makes a new cell. <b>Save cells + count "
        "EBs</b> saves the outlines and counts each cell's marks and, once measured, the EBs FIJIDTAcc rated good.<br><br>"
        "Flagged cells (⚑: cut by the image edge, no or 2+ macronuclei, much bigger or smaller than the image's "
        "median cell) are listed but left out of <b>Compare groups</b>' EBs per cell. Marks closer than 1.5 µm to a "
        "cell's edge are noted in <i>marks_cells.csv</i>: check which cell they belong to.", None),
    "whole": (
        "One row per cell: its size, its MAC, its MICs and its EBs, outlined by FIJIDTA.",
        "Works on the images picked under <b>Batch</b>, with the cell outlines as you saved them (they are never "
        "changed). FIJIDTA outlines every macronucleus in every slice and keeps the slice where its edge is sharpest, "
        "and outlines each micronucleus after the MAC's glow is taken away. EBs come from your FIJIDTAcc results, which "
        "stay as they are.<br><br>The table is <i>results/whole_cells.csv</i>; <i>check</i> says what to look at (no MAC, "
        "2+ MACs, no MIC, crowded, stacked, dividing), and <i>area_ok</i> is True for cells whose area can be used: "
        "whole, not stacked on another cell, one MAC. A dividing cell (one long MAC, a MIC at each end) is one cell. "
        "The outlines are shown on the image and in the review window. Correct cells first, "
        "then run it again: about 10 to 20 seconds per image.", None),
    "train": (
        "Steps 5 and 6: teach the CNN from your reviewed images; every round improves the suggestions.",
        "Add at least 3 reviewed images, then train (30 epochs is a good start, a few minutes on a laptop). "
        "The new model is checked on an image it did not train on and selected for step 2. Next comes CNN2 "
        "(U-Net), which learns to draw each EB's outline from FIJIDTAcc's masks.", "training.gif"),
    "filters": (
        "What the CNN sees: top-hat, difference of Gaussians, CLAHE, Gaussian blur. 'Show filtered' adds them as layers.",
        "These are the filters from your CNN notebooks, in the same order (DoG <i>or</i> top-hat, then CLAHE, then "
        "Gaussian). <b>Top-hat</b> keeps bright things smaller than its disk and removes the macronucleus and uneven "
        "background; <b>DoG</b> is a band-pass alternative; <b>CLAHE</b> boosts local contrast; <b>Gaussian</b> "
        "smooths pixel noise. The look-only filters (median, Laplacian of Gaussian for round spots) are not used by "
        "the CNN. The model you use keeps the filters it was trained with; tick <b>Use for new CNN training</b> to "
        "train the next one with yours.", "filters.gif"),
    "eb_boxes": (
        "FIJIDTAcc's per-EB boxes (smallStack), context stack (bigStack) and masks (_BW): the U-Net's training data.",
        "When <b>Keep FIJIDTAcc's EB images</b> is ticked, FIJIDTAcc's EB box stack (one slice per EB), the bigger "
        "context stack and the binary masks of each EB are kept. They open here in a second window, mask in green. "
        "These boxes and masks are the ground truth that CNN2 (U-Net) learns from.", "unet.gif"),
    "channels": (
        "Show the image's other channels as colored layers. Only DAPI is measured; the others are for looking.",
        "Each channel opens as its own layer: DAPI cyan, DIC black and white, the others red, magenta or yellow "
        "(or the colors you pick under <b>Channels…</b> or Color). "
        "Fluorescence channels are mixed additively, so overlaps add up (green + red = yellow). Channels named DIC, "
        "brightfield or phase are transmitted light: they go underneath in gray as a backdrop. Switch one off with "
        "its eye icon in the layer list, or leave it out of the merge under <b>Channels…</b>. The CNN and FIJIDTAcc always use the DAPI "
        "channel set in Settings. Stays on for the next images until you click again.", None),
    "dims": (
        "Width × height (in µm when the pixel size is known), slices and depth, channels with their names, bit depth.",
        "Read from the file without loading the pixels. Images in one folder can differ: one stack may have 3 "
        "channels and the next 4, so check the DAPI channel number in Settings when that happens. Hover an image "
        "in the list to see its size once it has been opened.", None),
    "subtract": (
        "Show the other channels minus an autofluorescence channel. For looking only: DAPI is measured raw.",
        "Each fluorescence channel is shown as signal − factor × (autofluorescence − its background). With "
        "<b>auto</b>, the factor comes from the cells on the middle slice, without the MACs: how much brighter they are "
        "than the empty slide in the channel, divided by the same in the autofluorescence channel. A stain in small "
        "spots hardly counts; if your stain fills the whole cell, or no empty slide is in view, set the factor "
        "yourself. Subtraction can also remove real signal (Leica's note on "
        "autofluorescence), which is why FIJIDTAcc always gets the raw DAPI channel. DAPI minus "
        "autofluorescence is added as an extra layer, switched off.", None),
    "eb_channels": (
        "Every measured EB in every channel, on the EB's own slice, with FIJIDTAcc's outline; EBs with a signal in "
        "the checked channel are listed in red.",
        "For each EB the app takes FIJIDTAcc's selection on the slice it chose and measures every other channel there: "
        "the mean inside the outline and the median of the EB box around it (a ring next to the EB left out). Inside "
        "divided by around is the ratio; at or above the threshold (1.5× by default) the EB counts as having a "
        "signal in that channel. In Tetrahymena, α-pH3S10 marks mitotic micronuclei, so a DAPI body with that signal "
        "is not an EB. With the mitotic MIC check on, those EBs become bad selections (Quality B); otherwise they "
        "are only flagged for you to look at. Numbers per channel are saved as channel_check.csv next to the image's results, the picture as "
        "explain/eb_channels.png. Channels left out of the merge are skipped, except the checked one.", None),
    "mic_check": (
        "On: after FIJIDTAcc measures, every EB is checked in the channel picked above; a signal there makes it a "
        "bad selection (B). Turn it off if your stacks have no such stain.",
        "In Tetrahymena a DAPI spot outside the macronucleus can be an EB or a micronucleus in mitosis, and DAPI "
        "alone can't tell them apart (unlike micronuclei in mammalian cells). An α-pH3S10 (or similar mitotic) stain "
        "can: a signal inside FIJIDTAcc's outline, on the EB's own slice, at or above the ratio set above, means a "
        "mitotic micronucleus. The check runs after every measurement (one image or a whole folder) and when you "
        "click 'EBs in all channels'. FIJIDTAcc's own measurement is not changed: its verdict stays in the column "
        "'FIJIDTAcc Quality', the reason in 'MIC check' (e.g. 'MIC: ch3 ×5.8'), and only 'Quality' becomes B, so "
        "counts, the gallery, Compare groups and CNN training all leave these out. Changing the channel or ratio, "
        "or turning the check off, redoes it from FIJIDTAcc's verdicts.", None),
    "eb_figure": (
        "Paper-style figure: one column per EB (select rows with Ctrl/Shift, or up to 4 good EBs), a row per "
        "channel in black and white, then the merge, each with an enlarged inset.",
        "Rows are DAPI plus the channels in the merge (set under Channels…), DIC left out. Every column of a channel "
        "has the same display range, so brightness can be compared between EBs; DAPI is scaled to the EBs, so the "
        "macronucleus may look saturated. Arrowheads point at the other measured EBs in view. Field size follows "
        "the gallery's context setting (20 µm unless you pick 50). Saved as a 200 dpi PNG.", None),
    "channel_names": (
        "Name each channel (e.g. 1 DIC, 2 DAPI, 4 autofluorescence), pick its color and whether it goes in the merge.",
        "The names are saved with the output folder, so every image in it is labeled the same way, and they appear in "
        "the layer list and the side-by-side pictures. Naming a channel DIC, brightfield or phase shows it in gray "
        "underneath the fluorescence in black and white. Default colors are easy to tell apart for colorblind readers: "
        "DAPI cyan, others red, magenta or yellow (Jambor et al. 2021). Leave a channel out of the merge to see "
        "only the ones you need. Names and colors only change what you see; the measured channel is set in Settings.",
        None),
    "channel_panel": (
        "Picture of the current slice: every channel side by side, then the merge, with the marks circled.",
        "Each channel gets its own contrast stretch (0.5 to 99.8 percentile), so faint channels such as "
        "autofluorescence are visible. That makes the picture good for looking and for figures, but not for comparing "
        "brightness between channels. Saved in the image's output folder as channels_slice&lt;n&gt;.png.", None),
    "lut": (
        "Color lookup table for the chosen layer: gray, fire, HiLo, ice, inferno, green, magenta and more.",
        "A LUT only changes how intensities are shown, never the data. <b>fire</b> and <b>inferno</b> make faint "
        "differences easy to see; <b>HiLo</b> shows saturated pixels in red and zero in blue (useful before "
        "measuring). The choice is remembered per channel for this output folder.", None),
    "learn": (
        "Short animations: fluorescence, pixel size, NA, z-stacks and thresholds in 3D, Watershed, CNNs, U-Net.",
        "", None),
    "explain": (
        "Pictures from your own data: every measured EB with its outline and area, or one EB step by step.",
        "<b>EB gallery</b>: every measured EB of this image, largest first, with FIJIDTAcc's outline (green good, "
        "red bad, yellow saturated) and area, on one gray scale. <b>Explain selected EB</b>: pick a row in the "
        "table; an animation shows the slices FIJIDTAcc searched, its 8 lines, the threshold as a plane through "
        "the EB's intensity, and the result. The numbers are FIJIDTAcc's own; the pictures are redrawn from your "
        "stack. Before measuring, <b>EB gallery</b> shows every mark on its slice for review. The box next to it "
        "shows more around each EB (20 or 50 µm, FIJIDTAcc's EB box dashed). <b>Compare groups → EB gallery by "
        "group</b> puts strains side by side: small pictures of each image with its EBs circled, and EB tiles "
        "tagged with the image they come from. <b>Show the algorithm while measuring</b> plays a preview on your first mark while Fiji runs. "
        "Saved under <code>images/&lt;image&gt;/explain/</code>.", "dta.gif"),
    "circularity": (
        "4π · area / perimeter²: 1 for a perfect circle, lower for elongated or irregular shapes.", "", "circularity.gif"),
}


# The Learn gallery, in reading order: (title, animation, one-line caption).
LEARN: list[tuple[str, str, str]] = [
    ("Fluorescence and DAPI", "fluorescence.gif",
     "DAPI sits in AT-rich DNA, absorbs UV (~358 nm) and emits blue (~461 nm); a dichroic mirror and filters "
     "send only that blue light to the camera, so DNA glows on a dark background."),
    ("DAPI vs antibody staining", "dyes_antibodies.gif",
     "DAPI is a small dye that binds DNA itself, so every bit of DNA glows. An antibody stain finds one target "
     "(e.g. pH3S10 on mitotic chromosomes): the primary antibody binds it, secondary antibodies carrying "
     "fluorophores bind the primary and amplify the signal. Both intensities are in a.u.; only DAPI's follows DNA amount."),
    ("Magnification and NA: pixel size and sharpness", "magnification.gif",
     "Magnification decides how big each pixel is (camera pixel ÷ magnification, e.g. 6.5 µm ÷ 40 = 0.16 µm); "
     "NA decides how sharp the picture is. Both are printed on the objective."),
    ("Pixel size and area", "pixel_size.gif",
     "Area is counted in pixels and converted with the pixel size squared, so a wrong pixel size scales every area."),
    ("Numerical aperture", "numerical_aperture.gif",
     "A wider front lens collects light at steeper angles (higher NA), so the blur spot is smaller "
     "(0.61·λ/NA). Oil lets NA go above 1."),
    ("Slices (z-stack)", "slices.gif",
     "A stack is many focal planes. FIJIDTAcc finds each EB's brightest slice and measures there."),
    ("Z-stack in 3D", "zstack_3d.gif",
     "FIJIDTAcc measures every slice within 9 µm of your mark and keeps the one with the highest mean intensity "
     "of a good selection. In 3D the EB looks ~3x taller than wide: that is the PSF."),
    ("PSF and deconvolution", "psf.gif",
     "Each point blurs in an hourglass shape above and below focus. Deconvolution puts light back where it came "
     "from; it is an extra copy, raw stays the default."),
    ("Widefield vs confocal", "widefield_confocal.gif",
     "Widefield lights the whole depth and the camera takes all the light, so every slice carries haze from above and below. A confocal focuses a laser to a point and puts a pinhole before the detector: out-of-focus light is blocked, so each slice is an optical section. Same made-up z-stack through both."),
    ("Thresholding in 3D", "threshold_3d.gif",
     "The EB box as an intensity mountain: everything above the threshold plane is the EB, so a lower threshold "
     "gives a bigger area."),
    ("How FIJIDTAcc picks the threshold", "dta.gif",
     "Derivative threshold analysis: 8 lines from the centre, 4.25 µm long and 0.85 µm wide; on each, the "
     "intensity where it drops fastest; their mean is the EB's threshold."),
    ("Hand, threshold or algorithm", "circle_measurement.gif",
     "One made-up circle whose real size is known (the ground truth). Every hand tracing and every threshold "
     "cutoff gives another area, and about 2,000 cutoffs are possible in this picture. An algorithm picks the cutoff "
     "by the same rule every time. Pixel size changes the answers too, so compare only areas measured with one "
     "algorithm and one pixel size. The hand tracings are simulated."),
    ("Watershed in 3D", "watershed_3d.gif",
     "When an EB touches a MIC or MAC, one threshold merges them. Watershed treats the mask as a landscape and "
     "cuts at the narrow neck, so the EB is measured alone."),
    ("Circularity", "circularity.gif",
     "4π·area/perimeter²: 1 for a circle, lower for elongated, star-shaped, granulated or merged objects. "
     "FIJIDTAcc's default minimum is 0.5 and Watershed splits EBs from touching nuclei."),
    ("Filters the CNN sees", "filters.gif",
     "Background subtraction (top-hat or difference of Gaussians), CLAHE and a light blur make EBs stand out "
     "before the CNN looks."),
    ("Mitotic micronucleus check", "mic_check.gif",
     "Three DAPI spots outside the macronucleus look alike: one EB and a micronucleus dividing in two. α-pH3S10 "
     "lights up both halves of the dividing micronucleus: inside FIJIDTAcc's outline they are many times brighter "
     "than around it, so both become bad selections (B) and only the EB counts. FIJIDTAcc's own numbers stay."),
    ("CNN1: finding EBs", "cnn.gif",
     "A 50 px window slides over the image; the CNN scores each position, and the peaks become suggestions."),
    ("Training on your review", "training.gif",
     "Kept marks are label 1, deleted suggestions label 0. Each epoch the loss drops and accuracy rises; "
     "then the new model scores whole images."),
    ("CNN1 to FIJIDTAcc to CNN2", "pipeline.gif",
     "CNN1 finds EBs, FIJIDTAcc measures them, the mitotic MIC check turns dividing micronuclei into bad selections, and the good EBs' boxes and masks teach CNN2 to draw the masks."),
    ("CNN2 (U-Net) as dots", "unet.gif",
     "Every dot is a pixel or neuron: weighted sums with ReLU going down and back up, then a sigmoid gives "
     "each pixel a probability of being EB."),
    ("One learning step, part 1: the guess", "cnn_forward.gif",
     "A CNN small enough to show every number looks at one made-up patch: filters, ReLU, pooling and weights give a guess, and the loss says how wrong it is."),
    ("One learning step, part 2: backpropagation", "cnn_backprop.gif",
     "The mistake travels back through the same layers, and every weight gets a nudge up or down. "
     "Repeated on many patches, the guesses become right. The last picture compares this small CNN with CNN1 and CNN2."),
    ("Comparing strains: why many EBs", "sample_size.gif",
     "Two strains whose EBs differ a little, as box-and-whisker plots (whiskers: furthest EB within 1.5× the box). "
     "With few EBs neither the Mann-Whitney U test (EBs) nor the Wilcoxon signed-rank test (paired replicates), both "
     "two-sided, can tell them apart; with many EBs from several replicates they can. Then the same EBs as "
     "histograms, flat and in 3D."),
    ("Which EBs belong together", "eb_grouping.gif",
     "Every EB sits in a cell, on an image, in a set, on an imaging day. EBs that share these are alike, so they are "
     "not independent samples. In this made-up example some days made everything look bigger (strongly, on purpose), "
     "and counting every EB as independent finds a strain difference that is not there; the mixed model (day, image "
     "and cell as random effects) gets both strains right."),
]


def tooltip(key: str) -> str:
    text = HELP.get(key, ("", "", None))[0]
    return f"<p style='white-space:normal'>{text}</p>" if text else ""


def gif_path(key: str) -> Path | None:
    g = HELP.get(key, ("", "", None))[2]
    return EXPLAINERS / g if g and (EXPLAINERS / g).exists() else None


class HelpDialog(QDialog):
    """The ⓘ window: the longer explanation and, where there is one, an animation."""

    def __init__(self, key: str, title: str, parent=None):
        super().__init__(parent)
        tip, text, _ = HELP[key]
        self.setWindowTitle(f"About: {title}")
        lay = QVBoxLayout(self)
        self.text = QLabel(f"<p>{text or tip}</p>")
        self.text.setWordWrap(True)
        self.text.setOpenExternalLinks(True)
        self.text.setTextFormat(Qt.RichText)
        lay.addWidget(self.text)
        self.movie = None
        g = gif_path(key)
        if g is not None:
            anim = QLabel()
            self.movie = _movie(g)
            anim.setMovie(self.movie)
            lay.addWidget(anim)
            self.movie.start()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close)
        self.resize(760, 520 if g is not None else 200)


def _movie(path: Path, width: int = 720) -> QMovie:
    """A looping animation scaled to ``width`` with its own aspect ratio."""
    movie = QMovie(str(path))
    movie.jumpToFrame(0)
    size = movie.currentImage().size()
    if size.width() > 0:
        movie.setScaledSize(QSize(width, round(width * size.height() / size.width())))
    return movie


class LearnWindow(QDialog):
    """Every explainer animation in one place, in reading order, with a short caption."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Learn: how it works")
        lay = QHBoxLayout(self)
        self.topics = QListWidget()
        self.topics.setMaximumWidth(220)
        for i, (title, _gif, _cap) in enumerate(LEARN, 1):
            self.topics.addItem(f"{i}. {title}")
        lay.addWidget(self.topics)
        right = QVBoxLayout()
        self.anim = QLabel()
        self.anim.setMinimumSize(720, 400)
        self.anim.setAlignment(Qt.AlignCenter)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.RichText)
        self.caption.setOpenExternalLinks(True)
        right.addWidget(self.anim)
        right.addWidget(self.caption)
        row = QHBoxLayout()
        self.prev_btn = QPushButton("◀ Previous")
        self.next_btn = QPushButton("Next ▶")
        close = QPushButton("Close")
        self.prev_btn.clicked.connect(lambda: self.show_topic(self.topics.currentRow() - 1))
        self.next_btn.clicked.connect(lambda: self.show_topic(self.topics.currentRow() + 1))
        close.clicked.connect(self.accept)
        row.addWidget(self.prev_btn)
        row.addWidget(self.next_btn)
        row.addStretch(1)
        row.addWidget(close)
        right.addLayout(row)
        lay.addLayout(right, 1)
        self.movie = None
        self.topics.currentRowChanged.connect(self._load)
        self.show_topic(0)
        self.resize(980, 690)  # the tallest animation (525 px) and its caption

    def show_topic(self, i: int):
        self.topics.setCurrentRow(max(0, min(i, len(LEARN) - 1)))

    def _load(self, i: int):
        if i < 0:
            return
        title, gif, cap = LEARN[i]
        if self.movie is not None:
            self.movie.stop()
        path = EXPLAINERS / gif
        self.movie = _movie(path) if path.exists() else None
        self.anim.setMovie(self.movie) if self.movie else self.anim.setText("(animation missing)")
        if self.movie:
            self.movie.start()
        more = (f" Thesis figures: {THESIS_FIGS}." if gif in ("numerical_aperture.gif", "pixel_size.gif") else "")
        self.caption.setText(f"<b>{title}</b><br>{cap}{more}")
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(i < len(LEARN) - 1)


class MediaDialog(QDialog):
    """Shows one picture or animation made from the user's own data (EB gallery, 'how it was measured')."""

    def __init__(self, path, title: str, caption: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.path = Path(path)
        lay = QVBoxLayout(self)
        from qtpy.QtWidgets import QScrollArea

        self.view = QLabel()
        self.view.setAlignment(Qt.AlignCenter)
        scroll = QScrollArea()
        scroll.setWidget(self.view)
        scroll.setWidgetResizable(True)
        self.movie = None
        if self.path.suffix.lower() == ".gif":
            self.movie = _movie(self.path, 760)
            self.view.setMovie(self.movie)
            self.movie.start()
        else:
            from qtpy.QtGui import QPixmap

            pix = QPixmap(str(self.path))
            if pix.width() > 1000:
                pix = pix.scaledToWidth(1000, Qt.SmoothTransformation)
            self.view.setPixmap(pix)
        lay.addWidget(scroll, 1)
        self.resize(1040, min(900, (self.view.sizeHint().height() or 500) + 120))
        self.caption = QLabel(f"{caption}<br><span style='color:#999'>Saved as {self.path}</span>")
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.RichText)
        lay.addWidget(self.caption)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close)
