# FIJIDTAcc in Python

`ebmn/fijidtacc.py` is a second engine for FIJIDTAcc, next to the macro in Fiji. It is the app's
default because it needs no Fiji start: the golden images take about 2 s instead of about 23 s.
The macro stays the reference and stays selectable (`fijidtacc: engine: fiji`,
`ebmn measure --engine fiji`, or *Measure with: Fiji* in the app).

## Method

The engine follows the headless macro (`20250511_FIJIDTAccV1A_headless.ijm`, the published macro
plus the fixes in `HEADLESS_FIXES.md`) function by function, as described in Patrick Pando's thesis
(WWU, Lee lab), *Developing FIJIDTAcc* and *Selection Quality Assessment and Watershed Separation*,
methods figures 14 to 20:

1. **First circle**: from the user's mark, the derivative threshold (DTA) on 8 lines, `PI / 4` rad
   apart (kept at three decimals, not pi/4, as decided for the macro), 0.85 µm wide. The mean
   distance to the steepest drop is the radius, at least 0.5 µm.
2. **HIP per slice**: on the slices within 9 µm around the marked slice (9 slices at 1 µm), the
   highest intensity pixel inside the first circle (the centre of ties).
3. **Pass 2**: an 8.5 µm EB box centred on that slice's HIP; DTA from the box centre gives the
   threshold, and the selection is the thresholded piece that holds the centre.
4. **Quality**: no box edge selected, centroid and centre of mass inside the first circle,
   circularity at least 0.5 (0.75 before ImageJ's Watershed is tried), area at least `min_pixels` (9 pixels for EBs,
   2 for other bodies; the macro's own default is 2).
   G = good, B = bad, S = a saturated pixel (4095) in the box
   (or, with `saturation_check: selection`, which the macro does not have, only in the EB's selection).
5. The good slice with the highest mean is the EB's result (else the brightest slice, B). Duplicate
   good EBs of one image are set to B. The table (with the double header, title cut at `_set`) and
   the Log summary are written like the macro's.

## Ported ImageJ routines (`ebmn/ijport.py`)

FIJIDTAcc's numbers depend on how ImageJ 1.54 rounds and orders things, so these are ports of
ImageJ's code, not look-alikes:

- `getProfile()` of a wide line (`Straightener`: points 1 px apart, 32-bit bilinear samples).
- `makeOval` masks, `makeRectangle` truncation, 16-bit `setThreshold` rounding.
- `Create Selection` outlines in ImageJ's order; one polygon becomes a traced ROI, several a
  composite whose pieces `roiManager("split")` turns into separate ROIs.
- Perimeters: traced perimeter with corner correction; ImageJ never resets its running edge
  length between a composite's pieces, so later small 4-vertex pieces become RECTANGLE ROIs with
  perimeter 2w + 2h. That changes their circularity, and the engine copies it.
- `Watershed`: the float EDM and `MaximumFinder` segmentation (tolerance 0.5) in 32-bit floats.

## Macro language details reproduced on purpose

- `^` in the ImageJ macro language is bitwise XOR of the integer parts, not a power. Watershed's
  "nearest piece" distance `sqrt((x - midWidth) ^ 2 + (y - midHeight) ^ 2)` is therefore computed
  with XOR (`_xor2_distance`).
- `d2s(x, 0)` rounds half up (ImageJ sets HALF_UP only for 0 decimals), used in the
  `<mean>W<width>H<height>` per-slice entries.
- Functions read the caller's variables; assignments stay local.

- A box cut by the image edge keeps its analysis centre on the HIP (`Box.mid`, the macro's `boxCX` / `boxCY`).

## Checked against ImageJ

Step-by-step code side by side and the per-EB comparison: [docs/MACRO_VS_PYTHON.md](../docs/MACRO_VS_PYTHON.md)
(`scripts/compare_engines.py`). On the golden and stress sets, all 151 EBs have the same quality,
the same values at the table's 3 decimals, and the same final selection pixel for pixel.

- Golden case `lee_lab_40x` (23 EBs): identical final table (21/23 G, mean good area 5.0431 µm² with the 0.785 angle; 5.0126 µm² since the exact PI / 4 angle, both engines identical)
  for marks saved in Fiji and marks re-saved by ebmn; checked by `tests/golden/test_golden.py`.
  Of the 136 columns of the full table (per-slice values too), one cell differs (below).
- Stress set: 128 extra marks on the golden stacks (random local maxima, image edges, first and
  last slices): same G/B/S calls and same final values; one per-slice cell differs (below).

**Known difference.** When the box centre lies in no thresholded piece on some slice, the macro runs
`Convert to Mask` on the EB box with ImageJ's automatic threshold, which depends on the window's
display range at that moment (even on earlier `Enhance Contrast`). The slice is always bad (mean
255) and never chosen, but its per-slice `Area<z>` can differ slightly (e.g. 20.978 vs 21.036).
Final results are not affected.

**Not ported.** FIJIDTAcc's EB image stacks and masks (`smallImgs/`, `bigImgs/`, `MaskedImgs/`, used
for U-Net training) come only from Fiji; with *Keep FIJIDTAcc's EB images* and a Fiji launcher set,
the app measures in Fiji.
