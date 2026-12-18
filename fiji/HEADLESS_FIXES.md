# Fixes in the headless copy of FIJIDTAcc

`20250511_FIJIDTAccV1A.ijm` is FIJIDTAcc exactly as published and is never edited.
`20250511_FIJIDTAccV1A_headless.ijm` adds the headless mode and the fixes below, from a proofread in
December 2026. Each changed line carries a `// FIX:` comment, and `tests/test_fiji_bridge.py`
lists every original code line that was changed (`CHANGED_LINES`).

**Only one fix changes the golden-test numbers: the DTA angle (last row).** All the others give the
same table as the published macro. With the angle fix the three golden stacks give 21 of 23 Good,
mean good area 5.0126 µm² (published macro: 5.0431 µm²).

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

## The DTA angle: 0.785 → PI / 4 (changes the golden numbers)

The 8 DTA lines were `0.785 * i` rad apart, which approximates 45° (π/4 = 0.785398...). The last line
(i = 7) was 0.16° off, and because DTA takes the first drop along each line, that shift moves the
threshold slightly. Patrick decided on 2026-12-17 to use exactly `PI / 4`, in the headless macro and
the Python engine (the published macro is unchanged). On the golden stacks this changes 29 values:
every `EB Threshold` moves slightly; `20230627_N2KO_11` EB 13 (Good) goes from 8.135 to 7.496 µm²
(threshold 752.8 → 800.9, circularity 0.863 → 0.885); `N2KO_set1_pos_1-1` EB 4 (Bad) from 30.304 to
30.014 µm². Quality calls are the same (21 of 23 Good); mean good area 5.0431 → 5.0126 µm² (−0.6%),
mean good intensity 1140.494 → 1141.337.

`tests/golden/cases/lee_lab_40x/expected.csv` was re-baselined from the headless macro in plain
ImageJ 1.54f (ij.jar), and the Python engine gives the identical table. Patrick's dialog run of the
published macro is kept as `expected_original_macro.csv`.

## EBs near the image edge: DTA starts on the EB (changes results for edge EBs only)

When the 8.5 µm EB box crosses the image border, `Duplicate` cuts it, so it is no longer square and its
middle is no longer the EB's brightest pixel (HIP). DTA pass 2, the choice of the piece that holds the
centre, the watershed's nearest piece and the first-circle checks all started from that wrong middle,
often measuring a small piece beside the EB. Patrick decided on 2026-12-17 that they start from the HIP,
as for any other EB. `makeSquare` now records where the box centre falls inside a cut box (`boxCX`,
`boxCY`: half the box plus how far it ran past the left / top edge), and `DerivativeThresh`, `getArea`
and `watershed` use it when the box was cut. Boxes that are not cut are untouched, so the golden table
does not change (no golden EB is within 4.25 µm of the edge). An EB whose selection reaches the image
border is still rated Bad by the edge check (it is cut).

Checked on 76 extra marks within 4.25 µm of the edges of the golden stacks: the headless macro in ImageJ
1.54f and the Python engine give the same quality and values for all 99 EBs. Example (before / after):
`dta_pi4_edge/edge_recentre_example.png` in the project files (real images, not in git).
