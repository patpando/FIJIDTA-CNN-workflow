# Fixes in the headless copy of FIJIDTAcc

`20250511_FIJIDTAccV1A.ijm` is FIJIDTAcc exactly as published and is never edited.
`20250511_FIJIDTAccV1A_headless.ijm` adds the headless mode and the fixes below, from a proofread in
December 2026. Each changed line carries a `// FIX:` comment, and `tests/test_fiji_bridge.py`
lists every original code line that was changed (`CHANGED_LINES`).

**None of these fixes changes the golden-test numbers.** The three golden stacks give the same
table as before: 21 of 23 Good, mean good area 5.0431 µm².

| Fix | Why |
| --- | --- |
| `setBackgroundColor(0, 0, 0)` at start; the mask step restores the user's foreground colour | `Clear Outside` fills with the background colour. With white set in Fiji, 16-bit fills took the display maximum, `findHIP` found the cleared area as brightest and only 2 of 23 golden EBs stayed Good. |
| Non-TIFF files in the image folder are skipped; `.tiff` and any letter case are read; the table is named from the first TIFF | A `desktop.ini` or `Thumbs.db` aborted the run before the table was saved. |
| Table and `Log.txt` go in the output folder itself; the log is written from the Log window | With post-processing on they were saved as `smallImgs<table>.csv` / `smallImgsLog.txt`, and `saveAs("Text")` saved whichever text window was in front. |
| x/y mix-ups (`DerivativeThresh` centre, `Roi.contains`, `selectionContains`, edge check row, display range) | Only matter when the EB box is cut by the image edge. |
| Centroid check uses `floor`, edge check uses column/row 0 | `round` moved the tested point half a pixel; the first column/row is 0. |
| Watershed, EB not centred: the saved outline is the measured piece (`bIndex`) | The outline (later the U-Net mask) and the measurement came from different selections. |
| `max >= saturated` | Values above the setting never matched. |
| Defaults before the slice search; `zVol_um` smaller than the z step checks one slice; flat DTA lines fall back to the centre pixel / minimum circle | These cases crashed (undefined variable, NaN threshold). |
| Big-box images are opened in the small-box order; stacks left by an earlier run are skipped | Sorting `...EB<n>` and `...Bg<n>` names could differ, so review pairs and quality flips hit the wrong image. |
| Quality flips read the letter at the start of the file name | Image names containing `G_` or `B_` were cut in the wrong place. |
| W/H order in the `Intensity<slice>` text, `height = round(height)` | Table text only. |
| Parentheses in `A && (B || C)` conditions | ImageJ already evaluates them this way; now they also read that way. |
| Dialog and comment typos | Text only. |

Not changed, because it would change the golden numbers: the DTA line angle stays `0.785 * i`
(exact `PI / 4` changes 29 values and the mean good area to 5.0126 µm²). EBs whose box is cut by
the image edge are still analysed from the cut box's middle.
