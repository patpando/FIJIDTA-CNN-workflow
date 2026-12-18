# FIJIDTAcc macro and Python engine, side by side

Every step of the macro ([`fiji/20250511_FIJIDTAccV1A_headless.ijm`](../fiji/20250511_FIJIDTAccV1A_headless.ijm))
has one Python counterpart in [`ebmn/fijidtacc.py`](../ebmn/fijidtacc.py). The ImageJ commands the
macro calls (getProfile, Create Selection, Measure, Watershed) are ported in
[`ebmn/ijport.py`](../ebmn/ijport.py). Background and the method: [FIJIDTAcc in Python](../fiji/PYTHON_ENGINE.md).

## Outputs side by side

Both engines measured the same premarked images and were compared EB by EB with
[`scripts/compare_engines.py`](../scripts/compare_engines.py): every result column, and the final
selection pixel by pixel (Fiji's from the EB box TIFF it saves, with the selection as overlay).

| Image set | EBs | Same G/B/S | Largest difference in a result column | Same selection pixels | Same EB box image |
| --- | --- | --- | --- | --- | --- |
| Golden case (3 stacks, Patrick's marks) | 23 | 23 | 0 (at Fiji's 3 decimals) | 23 | 23 |
| Stress set (same stacks, random marks, image edges, first and last slices) | 128 | 128 | 0 | 128 | 128 |

Result columns compared: Quality, Area, Mean, EB Threshold, watershed, circularity, Center X,
Center Y, Slice. To repeat it on your own images:

```
python scripts/compare_engines.py "<premarked folder>" --run-fiji -o compare/     # runs Fiji ($FIJI_EXE)
python scripts/compare_engines.py "<premarked folder>" "<Fiji output folder>" -o compare/
```

It writes `compare/comparison.csv` (Fiji and Python values in neighbouring columns, one row per EB) and
`compare/side_by_side.png` (each EB box: Fiji's selection in yellow, Python's in cyan, and the
differing pixels).

## Step by step

| Step (thesis method) | Macro function | Python |
| --- | --- | --- |
| EB box around a point | [`makeSquare`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L381) | [`Engine.box`](../ebmn/fijidtacc.py#L154) |
| Circle of a radius in µm | [`makeSmallCirc`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L392) | [`Engine.circle_points`](../ebmn/fijidtacc.py#L164), [`ijport.oval_mask`](../ebmn/ijport.py#L153) |
| Line profile (8 lines, PI / 4 rad apart) | `makeLine` + `getProfile` ([L474](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L474)) | [`_line_ends`](../ebmn/fijidtacc.py#L65), [`ijport.line_profile`](../ebmn/ijport.py#L122) |
| Steepest drop on a line | [`derivative`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L694), [`dropOff`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L719) | [`_steepest_drop`](../ebmn/fijidtacc.py#L75) |
| DTA threshold (mean of the 8 drops) | [`DerivativeThresh`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L455) | [`dta`](../ebmn/fijidtacc.py#L92) + [`Engine.get_area`](../ebmn/fijidtacc.py#L224) |
| First circle (pass 1, from the mark) | [`makeDerivativeCircle`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L746), [`firstCircle`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L798) | [`Engine.first_circle`](../ebmn/fijidtacc.py#L170) |
| Highest intensity pixel (HIP) per slice | [`findHIP`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L676) | [`Engine.hip`](../ebmn/fijidtacc.py#L180) |
| Threshold, Create Selection, piece at the centre (pass 2) | [`getArea`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L503) | [`Engine.get_area`](../ebmn/fijidtacc.py#L224), [`ijport.create_selection`](../ebmn/ijport.py#L438) |
| Area, mean, centroid, centre of mass, circularity | `List.setMeasurements` / `getValue` | [`ijport.measure`](../ebmn/ijport.py#L458), [`ijport.perimeter_um`](../ebmn/ijport.py#L404) |
| Quality checks (corner, centroid, COM) | [`qualityCheck`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L629) | [`Engine.quality_check`](../ebmn/fijidtacc.py#L208), [`Engine.quality`](../ebmn/fijidtacc.py#L326) |
| Watershed (circularity below 0.5 + 0.25 bias) | [`watershed`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L1513) | [`Engine.watershed`](../ebmn/fijidtacc.py#L269), [`ijport.watershed`](../ebmn/ijport.py#L926) |
| Slices within 9 µm, pick the brightest good one | [`checkSlices`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L823) | [`Engine.measure_eb`](../ebmn/fijidtacc.py#L333) |
| Duplicates, saturated (S) | [`checkDuplicates`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L1634) | [`measure_image`](../ebmn/fijidtacc.py#L521) |
| Results table with the double header | [`createTableWLabels`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L1715) | [`Table`](../ebmn/fijidtacc.py#L553) |
| Log summary (G / total, mean area) | [`printGoodQuality`](../fiji/20250511_FIJIDTAccV1A_headless.ijm#L1153) | [`summary`](../ebmn/fijidtacc.py#L648) |

Line numbers are those of the version that added the Python engine; later edits can move them.

## Three steps in both languages

**The steepest drop on one line** (DTA). The macro walks the profile and keeps the most negative
central difference until the slope turns flat or up; Python does the same loop.

```js
// macro: derivative(line)
for (i = 1; i < line.length - 1; i++) {
    der = (line[i + 1] - line[i - 1]) / (2 * dist);
    if (der < bigSlope) { bigSlope = der; derIntensity = line[i]; }
    if (bigSlope < 0 && (der > 0 || der == 0)) { return derIntensity; }
}
return derIntensity;
```

```python
# Python: _steepest_drop(line, pixel_um)
for i in range(1, len(line) - 1):
    der = (line[i + 1] - line[i - 1]) / (2 * dist)
    if der < big:
        big = der
        val = float(line[i])
        k_at = i
    if big < 0 and (der > 0 or der == 0):
        return k_at, val
return k_at, val
```

**The quality check.** The centroid and centre of mass are floored to pixels and must be pixels of the
first circle; no selected pixel may touch the box edge.

```js
// macro: qualityCheck()
XC = floor(XC / pixelWidth);  YC = floor(YC / pixelWidth);
XM = floor(XM / pixelWidth);  YM = floor(YM / pixelWidth);
if (xpointsA[i] == 0 || xpointsA[i] == width - 1 || ypointsA[i] == 0 || ypointsA[i] == height - 1)
    cornerSelected = true;
if (xpoints[i] == XC && ypoints[i] == YC) centerSelected = true;
if (xpoints[i] == XM && ypoints[i] == YM) centerMSelected = true;
```

```python
# Python: Engine.quality_check(box, region, r_um)
corner = bool(((xs == 0) | (xs == w - 1) | (ys == 0) | (ys == h - 1)).any())
pts = self.circle_points(w / 2, h / 2, r_um)
xc, yc = floor_px(m["X"]), floor_px(m["Y"])
xm, ym = floor_px(m["XM"]), floor_px(m["YM"])
return corner, (xc, yc) in pts, (xm, ym) in pts
```

**The nearest Watershed piece.** In the ImageJ macro language `^` is bitwise XOR, not a power, so
the macro's distance is not the Euclidean one. Python copies what the macro computes, so it picks
the same piece.

```js
// macro: watershed(), line 1565
distance = sqrt((selectionX - midWidth) ^ 2 + (selectionY - midHeight) ^ 2);
```

```python
# Python: _xor2_distance(dx, dy)
v = (int(dx) ^ 2) + (int(dy) ^ 2)   # XOR of the integer parts, as ImageJ does
return math.sqrt(v) if v >= 0 else float("nan")
```
