"""FIJIDTAcc in Python: a second engine next to the Fiji macro, with the same steps and numbers.

The published macro (``fiji/20250511_FIJIDTAccV1A.ijm``, with the reviewed fixes of the headless copy)
stays the reference. This module follows it function by function (names in the docstrings), using the
ImageJ routines ported in :mod:`ebmn.ijport`, and must give the golden test's table exactly.

Method (Pando thesis, "Developing FIJIDTAcc"):

1. **First circle** (``firstCircle`` / ``makeDerivativeCircle``): from the user's mark, 8 lines of
   half the EB box (``PI / 4 * i`` rad apart, ``line_width_um`` wide). On each line's profile the
   steepest drop (central difference) before the slope turns flat or up; the mean distance is the
   radius, at least ``min_circle_radius_um``.
2. **HIP per slice** (``checkSlices`` / ``findHIP``): on each of the ``z_search_um`` slices around the
   marked one, the highest intensity pixel inside that circle (centre of ties).
3. **Pass 2** (``getArea`` / ``DerivativeThresh``): an EB box centred on the slice's HIP; the 8 lines
   from its centre give intensities at the steepest drop; their mean is the threshold. The selection
   is the thresholded piece holding the box centre.
4. **Quality** (``qualityCheck``): no box edge selected, centroid and centre of mass inside the first
   circle, circularity at least the minimum (+0.25 watershed bias before trying ``watershed``), area
   above the minimum. G = good, B = bad, S = any saturated pixel in the box (``saturation_check:
   selection``, not in the macro: only in the EB's selection).
5. The brightest (highest mean) good slice is the EB's result; with none, the brightest slice (B).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import autothreshold
from . import ijport as ij

# config key (configs/*.yaml -> fijidtacc:) -> default, as in the macro's dialog
DEFAULTS = {
    "box_um": 8.5,
    "line_width_um": 0.85,
    "min_circle_radius_um": 0.5,
    "z_search_um": 9.0,
    "context_box_um": 50.0,
    "min_circularity": 0.5,
    "saturated_value": 4095.0,
    "title_cut": "_set",
    "grayscale": True,
    "double_header": True,
    "post_process": True,
    # Constants at the top of the macro, settable here so ``ebmn tune`` can vary them. The defaults are
    # the macro's, so the golden table is unchanged.
    "watershed_bias": 0.25,   # Wbias: watershed is tried below min_circularity + this
    "gaussian_sigma": 0.0,    # gaussianSigma (pixels): blur of the EB box before thresholding
    "threshold_method": "DTA",  # DTA, or an ImageJ auto method as in the macro's threshSweep
    # Where a saturated pixel makes the EB S: "box" (the whole EB box, as in the macro) or "selection"
    "saturation_check": "box",
}
SATURATION_CHECKS = ("box", "selection")
ANGLE_STEP = math.pi / 4  # 45 degrees exactly, as PI / 4 in the headless macro (the published macro has 0.785)
DIRECTIONS = ["leftIntensity", "topLeftIntensity", "topIntensity", "topRightIntensity", "rightIntensity",
              "botRightIntensity", "botIntensity", "botLeftIntensity"]  # line i = 0..7


MACRO_MIN_PIXELS = 2  # the macro's default: its dialog's 1 lets 2 pixels and more through


def settings(cfg: dict | None) -> dict:
    f = dict(DEFAULTS)
    f.update((cfg or {}).get("fijidtacc", {}) or {})
    return f


def min_pixels(f: dict | None) -> int:
    """The smallest selection that can be Good, in pixels, from the ``fijidtacc`` settings: ``min_pixels``, or
    in older config files ``min_area_px``, the number in the macro's dialog (one less than what passes)."""
    f = f or {}
    if "min_area_px" in f:
        if "min_pixels" in f:
            raise ValueError("set min_pixels or min_area_px (the macro's number, one less), not both")
        return int(f["min_area_px"]) + 1
    n = f.get("min_pixels", MACRO_MIN_PIXELS)
    if isinstance(n, bool) or not isinstance(n, (int, float)) or n != int(n) or n < 1:
        raise ValueError(f"min_pixels {n!r}: use a whole number of pixels, 1 or more")
    return int(n)


def macro_min_area(f: dict | None) -> float:
    """``minAreaPixels`` for the macro, whose limit is ``pixelWidth^2 * (minAreaPixels + 1)``. Both engines put the
    limit half a pixel below the minimum: at exactly 9 pixels, rounding (9 * pw * pw < pw * pw * 9) would
    reject a 9-pixel EB at about 1 in 6 pixel sizes."""
    return min_pixels(f) - 1.5


# ------------------------------------------------------------------------------------- the lines
def _line_ends(x: float, y: float, length_px: float, i: int) -> tuple[float, float]:
    point2x = x - length_px
    point2y = y
    angle = ANGLE_STEP * i
    c, s = math.cos(angle), math.sin(angle)
    new_x = x + ((point2x - x) * c - (point2y - y) * s)
    new_y = y + ((point2x - x) * s + (point2y - y) * c)
    return new_x, new_y


def _steepest_drop(line: np.ndarray, pixel_um: float) -> tuple[int, float]:
    """``derivative`` / ``dropOff``: (index, intensity) of the most negative slope before the slope
    turns flat or up; (0, 0) when the line never drops."""
    big = 0.0
    k_at, val = 0, 0.0
    dist = pixel_um
    line = line.tolist()
    for i in range(1, len(line) - 1):
        der = (line[i + 1] - line[i - 1]) / (2 * dist)
        if der < big:
            big = der
            val = line[i]
            k_at = i
        if big < 0 and (der > 0 or der == 0):
            return k_at, val
    return k_at, val


def dta(img: np.ndarray, x: float, y: float, length_px: float, width_px: float, pixel_um: float):
    """The 8 derivative lines from (x, y) (ImageJ coordinates of the line start). Returns a list of
    (index, intensity, profile) per line."""
    out = []
    for i in range(8):
        nx, ny = _line_ends(x, y, length_px, i)
        prof = ij.line_profile(img, x, y, nx, ny, width_px)
        k, v = _steepest_drop(prof, pixel_um)
        out.append((k, v, prof))
    return out


def _mean(vals: list[float]) -> float:
    s = 0.0
    for v in vals:
        s += v
    return s / len(vals)


# ------------------------------------------------------------------------------- per EB box
@dataclass
class Selection:
    region: ij.Region | None
    area: float = 0.0
    mean: float = 0.0
    circ: float = 0.0
    corner: bool = False
    centroid_in: bool = False
    com_in: bool = False


@dataclass
class Box:
    """One EB box (``makeSquare`` + ``Duplicate``) and what FIJIDTAcc measured in it."""

    img: np.ndarray
    x0: int
    y0: int
    threshold: float = 0.0
    lines: list = field(default_factory=list)
    sel: Selection | None = None
    watershed: bool = False
    threshold_used: int = 0  # the rounded threshold the 16-bit selection used
    cx: float | None = None  # box centre (None = middle); off the middle when the image edge cut the box
    cy: float | None = None

    @property
    def mid(self) -> tuple[float, float]:
        """Where the analysis starts: the middle of the box, or for a box cut by the image edge where its
        middle would be (the macro's ``boxCX`` / ``boxCY``), so DTA starts on the EB."""
        h, w = self.img.shape
        return (w / 2 if self.cx is None else self.cx), (h / 2 if self.cy is None else self.cy)


class Engine:
    def __init__(self, cfg: dict | None, pixel_um: float, pixel_um_y: float | None = None, z_um: float = 1.0):
        s = settings(cfg)
        self.s = s
        self.pw = float(pixel_um)
        self.ph = float(pixel_um_y or pixel_um)
        self.z_um = float(z_um or 1.0)
        self.box_um = float(s["box_um"])
        self.line_len_px = (self.box_um / 2) / self.pw
        self.line_w_px = float(s["line_width_um"]) / self.pw
        self.min_circ_um = float(s["min_circle_radius_um"])
        self.min_area_um = (self.pw * self.pw) * (macro_min_area(s) + 1)
        self.circularity = float(s["min_circularity"])
        self.saturated = float(s["saturated_value"])
        self.upper = self.saturated
        self.sat_check = str(s["saturation_check"])
        if self.sat_check not in SATURATION_CHECKS:
            raise ValueError(f"saturation_check {self.sat_check!r}: use {' or '.join(SATURATION_CHECKS)}")
        self.w_bias = float(s["watershed_bias"])
        self.sigma = float(s["gaussian_sigma"])
        self.method = str(s["threshold_method"])
        if self.method != "DTA" and self.method not in autothreshold.METHODS:
            raise ValueError(f"threshold_method {self.method!r}: use DTA or one of {', '.join(autothreshold.METHODS)}")

    def is_saturated(self, box: Box) -> bool:
        """A saturated pixel in the EB box (the macro's ``max >= saturated``) or, with ``saturation_check:
        selection``, in the EB's selection. Pixels above the saturation value are holes in the selection
        (the threshold stops there), so holes count as inside; without a selection the whole box is checked."""
        sat = box.img >= self.saturated
        if self.sat_check == "selection" and box.sel is not None and box.sel.region is not None:
            from scipy.ndimage import binary_fill_holes

            sat = sat & binary_fill_holes(box.sel.region.mask)
        return bool(sat.any())

    # makeSquare + Duplicate
    def box(self, plane: np.ndarray, x: float, y: float) -> Box:
        b = ij.jround(self.box_um / self.pw)
        half = b / 2
        x0, y0 = ij.jint(x - half), ij.jint(y - half)
        h, w = plane.shape
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + b, w), min(y0 + b, h)
        box = Box(plane[ya:yb, xa:xb], xa, ya)
        if xb - xa != b or yb - ya != b:  # cut by the image edge: centre stays on the EB (FIX in the macro)
            box.cx, box.cy = b / 2 + min(x0, 0), b / 2 + min(y0, 0)
        return box

    # makeSmallCirc -> pixels (getContainedPoints)
    def in_circle(self, cx: float, cy: float, r_um: float, points) -> list[bool]:
        """Which of ``points`` (x, y in pixels; None = nowhere) are pixels of the circle."""
        r = ij.jround(r_um / self.pw)
        x0, y0, m = ij.oval_mask(cx - r, cy - r, 2 * r, 2 * r)
        h, w = m.shape
        return [x is not None and y is not None and 0 <= x - x0 < w and 0 <= y - y0 < h and bool(m[y - y0, x - x0])
                for x, y in points]

    def first_circle(self, plane: np.ndarray, x: float, y: float) -> tuple[float, bool, list]:
        """``firstCircle``: (radius in um, derivative circle made, lines)."""
        lines = dta(plane, x, y, self.line_len_px, self.line_w_px, self.pw)
        dists = [float(k) for k, _, _ in lines if k != 0]
        mean = _mean(dists) if dists else 0.0
        r_um = mean * self.pw
        if r_um < self.min_circ_um:
            return self.min_circ_um, False, lines
        return r_um, True, lines

    def hip(self, plane: np.ndarray, ux: float, uy: float, r_um: float) -> tuple[float, float, int, int]:
        """``findHIP`` inside the first circle: (x, y, width, height) of the brightest pixels' bounds."""
        r = ij.jround(r_um / self.pw)
        x0, y0, m = ij.oval_mask(ux - r, uy - r, 2 * r, 2 * r)
        h, w = plane.shape
        ys, xs = np.nonzero(m)
        xs, ys = xs + x0, ys + y0
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs, ys = xs[ok], ys[ok]
        if not len(xs):
            return w / 2, h / 2, w, h
        vals = plane[ys, xs]
        mx = float(vals.max())
        if mx > self.upper:  # nothing in [max, saturated]: ImageJ has no selection, bounds = image
            return w / 2, h / 2, w, h
        if mx <= 0:  # Clear Outside made everything else 0 too: the whole image is selected
            return w / 2, h / 2, w, h
        sel = vals == mx
        sx, sy = xs[sel], ys[sel]
        bx, by = int(sx.min()), int(sy.min())
        bw, bh = int(sx.max()) - bx + 1, int(sy.max()) - by + 1
        return bx + bw / 2, by + bh / 2, bw, bh

    def threshold_mask(self, img: np.ndarray, lower: float) -> np.ndarray:
        lo = ij.jround(max(lower, 0.0))  # 16-bit thresholds are rounded (ShortProcessor.setThreshold)
        hi = ij.jround(min(self.upper, 65535.0))
        return (img >= lo) & (img <= hi)

    def quality_check(self, box: Box, region: ij.Region, r_um: float) -> tuple[bool, bool, bool]:
        """``qualityCheck``: (corner selected, centroid in first circle, centre of mass in first circle)."""
        m = ij.measure(region, box.img, self.pw, self.ph)
        s = region.mask
        corner = bool(s[0].any() or s[-1].any() or s[:, 0].any() or s[:, -1].any())
        r_um = max(r_um, self.min_circ_um) if r_um >= self.min_circ_um else self.min_circ_um

        def floor_px(v):
            return math.floor(v / self.pw) if math.isfinite(v) else None

        centroid, com = self.in_circle(*box.mid, r_um, [(floor_px(m["X"]), floor_px(m["Y"])),
                                                        (floor_px(m["XM"]), floor_px(m["YM"]))])
        return corner, centroid, com

    def get_area(self, box: Box, r_um: float) -> None:
        """``getArea`` (DerivativeThresh, Create Selection, the piece holding the box centre)."""
        if self.sigma > 0:  # gaussianSigma: both box copies are blurred, so the measurements are too
            box.img = _gaussian_blur(box.img, self.sigma)
        img = box.img
        h, w = img.shape
        mid_w, mid_h = box.mid
        if self.method == "DTA":
            box.lines = dta(img, mid_w, mid_h, self.line_len_px, self.line_w_px, self.pw)
            vals = [v for _, v, _ in box.lines if v != 0]
            if vals:
                avg = _mean(vals)
            else:
                avg = float(_getpixel(img, mid_w, mid_h))
        else:  # threshSweep: setAutoThreshold(method + " dark no-reset"), no DTA lines
            box.lines = []
            avg = autothreshold.threshold_16bit(img, self.method)
        box.threshold = avg
        sel_mask = self.threshold_mask(img, avg)
        box.threshold_used = ij.jround(max(avg, 0.0))
        whole, pieces = ij.create_selection(sel_mask, self.pw, self.ph)
        if whole is None:
            c = float(_getpixel(img, mid_w, mid_h))
            sel_mask = self.threshold_mask(img, c)
            box.threshold_used = ij.jround(max(c, 0.0))
            whole, pieces = ij.create_selection(sel_mask, self.pw, self.ph)
            if whole is None:
                box.sel = Selection(None)
                return
        box.mask = sel_mask
        if whole.composite:
            low = ij.measure(whole, img, self.pw, self.ph)["Area"]
            chosen = None
            for reg in list(reversed(pieces)) + [whole]:
                if reg.contains(mid_w, mid_h):
                    a = ij.measure(reg, img, self.pw, self.ph)["Area"]
                    if a <= low:
                        low = a
                        chosen = reg
            if chosen is not None:
                m = ij.measure(chosen, img, self.pw, self.ph)
                corner, cin, comin = self.quality_check(box, chosen, r_um)
                box.sel = Selection(chosen, m["Area"], m["Mean"], m["Circ."], corner, cin, comin)
            else:  # not centred: area, mean, circularity 0; the checks run on the whole selection
                corner, cin, comin = self.quality_check(box, whole, r_um)
                box.sel = Selection(None, 0.0, 0.0, 0.0, corner, cin, comin)
        else:
            m = ij.measure(whole, img, self.pw, self.ph)
            corner, cin, comin = self.quality_check(box, whole, r_um)
            box.sel = Selection(whole, m["Area"], m["Mean"], m["Circ."], corner, cin, comin)

    def watershed(self, box: Box, r_um: float) -> None:
        """``watershed``: binary watershed of the thresholded box, then the piece at the centre (or the
        one nearest to it)."""
        img = box.img
        h, w = img.shape
        mid_w, mid_h = box.mid
        fg = getattr(box, "mask", None)
        if fg is None:
            return
        split = ij.watershed(fg)
        whole, pieces = ij.create_selection(split, self.pw, self.ph)
        if whole is None:
            return
        if whole.composite:
            low = ij.measure(whole, img, self.pw, self.ph)["Area"]
            index, b_index = whole, whole
            min_d = float(w)
            centred = False
            for reg in list(reversed(pieces)) + [whole]:
                m = ij.measure(reg, img, self.pw, self.ph)
                if reg.contains(mid_w, mid_h):
                    centred = True
                    if m["Area"] < low:
                        low = m["Area"]
                        index = reg
                if not centred:
                    sx = ij.jround(m["X"] / self.pw)
                    sy = ij.jround(m["Y"] / self.pw)
                    d = _xor2_distance(sx - mid_w, sy - mid_h)
                    if d < min_d or d == 0:
                        min_d = d
                        b_index = reg
            chosen = index if centred else b_index
        elif box.sel is not None and box.sel.region is not None:
            chosen = box.sel.region  # one piece: FIJIDTAcc measures the selection getArea kept
        else:
            # getArea kept nothing (the centre was in no piece), so the saved box has no overlay and the
            # macro turns the box itself into a mask (auto threshold) and measures that: mean 255.
            mask = _auto_mask(img)
            chosen, _ = ij.create_selection(mask, self.pw, self.ph)
            if chosen is None:
                return
            img = np.where(mask, 255, 0)
        m = ij.measure(chosen, img, self.pw, self.ph)
        corner, cin, comin = self.quality_check(Box(img, box.x0, box.y0, cx=box.cx, cy=box.cy), chosen, r_um)
        box.sel = Selection(chosen, m["Area"], m["Mean"], m["Circ."], corner, cin, comin)
        box.watershed = True

    def measure_box(self, plane: np.ndarray, x: float, y: float, r_um: float) -> Box:
        """getArea, then watershed if the selection fails a check (with the watershed bias)."""
        box = self.box(plane, x, y)
        self.get_area(box, r_um)
        s = box.sel
        if s.circ < self.circularity + self.w_bias or s.corner or not s.com_in or not s.centroid_in:
            self.watershed(box, r_um)
        return box

    def quality(self, box: Box) -> str:
        s = box.sel
        if s.circ < self.circularity or s.area < self.min_area_um or s.corner or not s.com_in or not s.centroid_in:
            return "B"
        return "G"

    # ---------------------------------------------------------------------------- one EB
    def measure_eb(self, dapi, ux: float, uy: float, user_slice: int) -> dict:
        """One mark: the row FIJIDTAcc writes to its table (plus the boxes, under ``_box``)."""
        nz = dapi.shape[0]
        plane = np.asarray(dapi[int(user_slice) - 1])
        r_um, made, first_lines = self.first_circle(plane, ux, uy)
        row: dict[str, Any] = {"User X": ux, "User Y": uy, "User Slice": user_slice,
                               "1st Circle": "1C" if made else "1SC", "1st Radius um": r_um}
        z_f = math.floor(float(self.s["z_search_um"]) / self.z_um)
        if z_f % 2 == 0:
            z_f -= 1
        if z_f < 1:
            z_f = 1
        flank = math.floor(z_f / 2)
        lo = min(max(user_slice - flank, 1), nz)
        hi = min(max(user_slice + flank, 1), nz)
        best = None
        high = None
        high_mean = 0.0
        highest_mean = 0.0
        slices = {}
        for i in range(z_f):
            z = min(max(lo + i, lo), hi)
            pl = np.asarray(dapi[z - 1])
            hx, hy, hw, hh = self.hip(pl, ux, uy, r_um)
            box = self.measure_box(pl, hx, hy, r_um)
            q = self.quality(box)
            s = box.sel
            row[f"x{z}"] = hx
            row[f"y{z}"] = hy
            row[f"Quality{z}"] = q
            row[f"Area{z}"] = s.area
            hw_r, hh_r = ij.jround(hw), ij.jround(hh)
            if hw_r > 1 or hh_r > 1:
                row[f"Intensity{z}"] = f"{_d2s(s.mean, 0)}W{hw_r}H{hh_r}"
            else:
                row[f"Intensity{z}"] = s.mean
            slices[z] = (hx, hy, box, q)
            if q == "G" and s.mean > high_mean:
                high_mean = s.mean
                best = z
            if s.mean > highest_mean:
                highest_mean = s.mean
                high = z
        z = best if best is not None else (high if high is not None else user_slice)
        if z in slices:
            hx, hy, box, q = slices[z]
        else:  # every slice measured 0: the macro's defaults
            hx, hy = ux, uy
            box = self.measure_box(plane, ux, uy, r_um)
        # the main loop measures the chosen box again: same box, same numbers
        q = self.quality(box)
        s = box.sel
        row.update({"Center X": hx, "Center Y": hy, "Slice": z, "watershed": int(box.watershed),
                    "EB Threshold": box.threshold, "Mean": s.mean, "Area": s.area, "circularity": s.circ,
                    "Above min Circularity": "True" if s.circ > self.circularity else "False",
                    "corner selected": int(s.corner), "centroid inside 1st circle": int(s.centroid_in),
                    "COM inside 1st circle": int(s.com_in), "Quality": q})
        for i, name in enumerate(DIRECTIONS):
            row[name] = box.lines[i][1] if box.lines else 0.0
        row["_box"] = box
        return row


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """``Gaussian Blur... sigma=<sigma>`` (pixels) on a 16-bit box: edge pixels extended, rounded back to
    integers. Close to ImageJ's GaussianBlur but not bit-identical (its kernel tails are smoothed);
    only used when ``gaussian_sigma`` > 0, never in the default (golden) settings."""
    from scipy.ndimage import gaussian_filter

    out = gaussian_filter(np.asarray(img, dtype=np.float64), float(sigma), mode="nearest", truncate=4.0)
    return np.clip(np.floor(out + 0.5), 0, 65535).astype(np.asarray(img).dtype)


def _xor2_distance(dx: float, dy: float) -> float:
    """The macro's ``sqrt((x - midWidth) ^ 2 + (y - midHeight) ^ 2)``. In the ImageJ macro language
    ``^`` is bitwise XOR of the integer parts, not a power, so this is what FIJIDTAcc computes when it
    looks for the piece nearest the centre (NaN when the sum is negative)."""
    v = (int(dx) ^ 2) + (int(dy) ^ 2)
    return math.sqrt(v) if v >= 0 else float("nan")


def _auto_mask(img: np.ndarray) -> np.ndarray:
    """``Convert to Mask`` on an un-thresholded 16-bit box (``Thresholder``: ImageJ's default IsoData
    on the box scaled to 8 bits). The display range is taken as the box's own min-max; in Fiji it is
    whatever the original image showed at the time, so this path can differ slightly from Fiji."""
    from scipy.ndimage import gaussian_filter1d

    v = img.astype(np.int64)
    lo, hi = int(v.min()), int(v.max())
    if hi <= lo:
        return np.zeros(img.shape, bool)
    scale = 256.0 / (hi - lo + 1)
    b = np.minimum(np.floor(np.clip(v - lo, 0, None) * scale + 0.5).astype(np.int64), 255)
    hist = np.bincount(b.ravel(), minlength=256)
    mode = int(hist.argmax())
    work = hist.copy()
    second = max(int(hist[i]) for i in range(256) if i != mode)
    if hist[mode] > second * 2 and second != 0:
        work[mode] = int(second * 1.5)
    t = _ij_isodata(work)
    smooth = gaussian_filter1d(hist.astype(float), 2.0, mode="constant")
    smode = int(smooth.argmax())
    if smooth.max() / (smooth.sum() / 256.0) > 1.5 and (b.max() - smode) <= (smode - b.min()):
        lower, upper = 0.0, float(t)
    elif smooth.max() / (smooth.sum() / 256.0) > 1.5:
        lower, upper = float(t), 255.0
    else:
        lower, upper = 0.0, float(t)
    t1 = np.float32(lo + (hi - lo) * (lower / 255.0))
    t2 = np.float32(lo + (hi - lo) * (upper / 255.0))
    f = img.astype(np.float32)
    return (f >= t1) & (f <= t2)


def _ij_isodata(h) -> int:
    """``ImageProcessor.getAutoThreshold(int[])`` (ImageJ's IsoData)."""
    h = [int(x) for x in h]
    h[0] = 0
    h[-1] = 0
    mn, mx = 0, 255
    while h[mn] == 0 and mn < 255:
        mn += 1
    while h[mx] == 0 and mx > 0:
        mx -= 1
    if mn >= mx:
        return 128
    mi = mn
    while True:
        s1 = sum(i * h[i] for i in range(mn, mi + 1))
        s2 = sum(h[mn:mi + 1])
        s3 = sum(i * h[i] for i in range(mi + 1, mx + 1))
        s4 = sum(h[mi + 1:mx + 1])
        res = (s1 / s2 + s3 / s4) / 2.0
        mi += 1
        if not ((mi + 1) <= res and mi < mx - 1):
            break
    return ij.jround(res)


def _getpixel(img: np.ndarray, x: float, y: float) -> float:
    """Macro ``getPixel(x, y)``: integer coordinates read the pixel, others interpolate."""
    if float(x).is_integer() and float(y).is_integer():
        xi, yi = int(x), int(y)
        h, w = img.shape
        return float(img[yi, xi]) if 0 <= xi < w and 0 <= yi < h else 0.0
    return ij._interp(img, x, y)


def _d2s(v: float, places: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NaN"
    if places == 0:  # IJ.d2s(n, 0) rounds half up (ImageJ sets HALF_UP only for 0 places)
        from decimal import ROUND_HALF_UP, Decimal

        return str(Decimal(float(v)).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return f"{v:.{places}f}"


# ------------------------------------------------------------------------------------ images
@dataclass
class ImageData:
    name: str  # file name without extension (FIJIDTAcc's Label)
    dapi: Any  # (Z, Y, X)
    pixel_um: float
    pixel_um_y: float
    z_um: float
    marks: pd.DataFrame  # x, y, slice (ImageJ coordinates, 1-based slices), in marking order


def load_image(path: str | Path, channel: int, marks: pd.DataFrame | None = None) -> ImageData:
    """Read the DAPI channel, ImageJ's calibration and (by default) the image's point overlay."""
    import tifffile

    from . import io, overlay, stack

    path = Path(path)
    info = stack.stack_info(path)
    pw, ph = info.pixel_um, info.pixel_um_y
    if not stack.is_zarr(path):
        with tifffile.TiffFile(path) as tf:  # ImageJ: pixelWidth = 1.0 / (num / den)
            tags = tf.pages[0].tags
            for tag, attr in (("XResolution", "pw"), ("YResolution", "ph")):
                t = tags.get(tag)
                if t is not None:
                    num, den = t.value
                    if num and den:
                        if attr == "pw":
                            pw = 1.0 / (num / den)
                        else:
                            ph = 1.0 / (num / den)
    dapi = stack.read_dapi(path, channel)
    if marks is None:
        marks = overlay.read_points(path)
        if marks["slice"].isna().any():  # the file does not say: start where the EB is brightest, not on slice 1
            marks = io.fill_brightest_slice(marks, dapi)
    return ImageData(path.stem if not stack.is_zarr(path) else path.name.split(".")[0], dapi, pw, ph,
                     info.z_um or 1.0, marks)


def measure_image(img: ImageData, cfg: dict | None = None, progress=None) -> list[dict]:
    """All marks of one image, in marking order, as FIJIDTAcc rows (``Label``, ``Mark``...)."""
    eng = Engine(cfg, img.pixel_um, img.pixel_um_y, img.z_um)
    rows = []
    marks = img.marks.reset_index(drop=True)
    for k, m in marks.iterrows():
        z = m.get("slice")
        z = int(z) if pd.notna(z) else 1
        r = eng.measure_eb(img.dapi, float(m["x"]), float(m["y"]), z)
        r["Label"] = img.name
        r["Mark"] = k + 1
        # checkDuplicates: a good EB on the same centre as an earlier good EB of this image is bad
        if r["Quality"] == "G":
            for prev in rows:
                if prev["Quality"] == "G" and prev["Center X"] == r["Center X"] and prev["Center Y"] == r["Center Y"]:
                    r["Quality"] = "B"
        if eng.is_saturated(r["_box"]):
            r["Quality"] = "S"
        if eng.sat_check != "box":  # the table says so when it isn't the macro's rule
            r["Saturation check"] = eng.sat_check
        rows.append(r)
        if progress:
            progress(k + 1, len(marks))
    return rows


# --------------------------------------------------------------------------------- the table
def table_name(first_image: str, cut: str) -> str:
    """Parameter 10: the first image's name before ``title_cut`` (whole name, with extension, if absent)."""
    if cut and cut in first_image:
        return first_image[:first_image.index(cut)]
    return first_image


class Table:
    """FIJIDTAcc's results table, saved the way ImageJ's ``Table.save`` writes it."""

    def __init__(self, n_slices: int, double_header: bool):
        self.cols: list[str] = []
        self.rows: list[dict] = []
        self.nonint: set[str] = set()
        head = ["Label", "Mark", "Quality", "Area", "Good Areas", "Mean", "Good Mean Intensity", "EB Threshold",
                "watershed", "circularity", "Center X", "Center Y", "Slice", "User X", "User Y", "User Slice",
                "1st Circle", "1st Radius um", "Slices"]
        for i in range(1, n_slices + 1):
            head += [f"Quality{i}", f"Area{i}", f"Intensity{i}", f"x{i}", f"y{i}"]
        head += DIRECTIONS[1:] + DIRECTIONS[:1]
        head += ["Above min Circularity", "corner selected", "centroid inside 1st circle", "COM inside 1st circle"]
        self.cols = head
        self.double_header = double_header
        if double_header:
            r = {c: c for c in head}
            r["centroid inside 1st circle"] = "centroid in 1st circle"
            r["COM inside 1st circle"] = "COM in 1st circle"
            self.rows.append(r)

    # the order the macro first sets each column for an EB (new slice columns go to the end)
    _ORDER = ["Label", "Mark", "User X", "User Y", "User Slice", "1st Circle", "1st Radius um"]

    def add(self, r: dict) -> None:
        keys = [k for k in r if not k.startswith("_")]
        for k in self._ORDER + [k for k in _slice_order(keys)] + keys:
            if k in r and k not in self.cols:
                self.cols.append(k)
        row = {k: r[k] for k in keys}
        for k, v in row.items():
            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                fv = float(v)
                if not math.isnan(fv) and int(fv) != fv:
                    self.nonint.add(k)
        self.rows.append(row)

    def finish(self) -> None:
        """``printGoodQuality``: Good Areas / Good Mean Intensity for G rows."""
        for r in self.rows[1 if self.double_header else 0:]:
            if r.get("Quality") == "G":
                r["Good Areas"] = r["Area"]
                r["Good Mean Intensity"] = r["Mean"]
                for k in ("Good Areas", "Good Mean Intensity"):
                    v = float(r[k])
                    if int(v) != v:
                        self.nonint.add(k)

    def _cell(self, col: str, v) -> str:
        if v is None:
            v = 0
        if isinstance(v, str):
            s = v
        else:
            fv = float(v)
            if math.isnan(fv):
                s = "NaN"
            elif col in self.nonint:
                s = _d2s(fv, 3)
            elif int(fv) == fv:
                s = _d2s(fv, 0)
            else:
                s = _d2s(fv, 3)
        if "," in s:
            s = f'"{s}"'
        return s

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        lines = [",".join(self.cols)]
        for r in self.rows:
            cells = []
            for c in self.cols:
                v = r.get(c, 0)
                if c == "Label" and isinstance(v, str):
                    v = v.replace(",", ";")
                cells.append(self._cell(c, v))
            lines.append(",".join(cells))
        path.write_text("\n".join(lines) + "\n")
        return path

    def frame(self) -> pd.DataFrame:
        body = self.rows[1:] if self.double_header else self.rows
        return pd.DataFrame([{c: r.get(c, 0) for c in self.cols} for r in body], columns=self.cols)


def _slice_order(keys):
    out = []
    for k in keys:
        if re.fullmatch(r"(x|y|Quality|Area|Intensity)\d+", k):
            out.append(k)
    return out


def summary(rows: list[dict]) -> str:
    """The lines FIJIDTAcc prints to its Log (``graphArea``)."""
    good = [r for r in rows if r["Quality"] == "G"]
    areas = [float(r["Area"]) for r in good]
    means = [float(r["Mean"]) for r in good]
    sat = sum(1 for r in rows if r["Quality"] == "S")
    ws = sum(1 for r in rows if int(r["watershed"]) == 1)
    low_circ = sum(1 for r in rows if r["Above min Circularity"] == "False" and int(r["corner selected"]) == 0
                   and int(r["centroid inside 1st circle"]) == 1 and int(r["COM inside 1st circle"]) == 1)
    am = _n2s(sum(areas) / len(areas)) if areas else "NaN"
    im = _n2s(sum(means) / len(means)) if means else "NaN"
    return (f"FIJIDTAcc: {len(good)} / {len(rows)} Average area: {am} Average intensity: {im}\n"
            f"Saturated: {sat}  Isolated with low circularity: {low_circ}  Total watersheds: {ws}\n"
            + ", ".join(_n2s(a, strip=False) for a in areas) + "\n")


def _n2s(v: float, strip: bool = True) -> str:
    """ImageJ macro number to string: integers without decimals, others with 4 (trailing zeros
    dropped in string concatenation, kept by ``Array.print``)."""
    if float(v).is_integer():
        return str(int(v))
    s = f"{v:.4f}"
    if strip:
        s = s.rstrip("0").rstrip(".")
    return s


# ------------------------------------------------------------------------------------ run
def run(images, out_dir: str | Path, cfg: dict | None = None, marks: dict | None = None,
        save_boxes: bool = False, progress=None) -> pd.DataFrame:
    """Measure images like a FIJIDTAcc run: one table ``<title>.csv`` and ``Log.txt`` in ``out_dir``.

    ``images``: TIFF paths (or a folder of premarked TIFFs). ``marks``: optional {path: points table}
    to use instead of each image's overlay. Returns the table (without the double header).
    """
    s = settings(cfg)
    channel = int((cfg or {}).get("image", {}).get("dapi_channel", 2))
    if isinstance(images, (str, Path)) and Path(images).is_dir():
        images = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    images = [Path(p) for p in images]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not images:
        raise ValueError("no images to measure")
    loaded0 = load_image(images[0], channel, (marks or {}).get(images[0]))
    title = table_name(images[0].name, str(s["title_cut"]))
    table = Table(int(loaded0.dapi.shape[0]), bool(s["double_header"]))
    all_rows: list[dict] = []
    for n, p in enumerate(images):
        img = loaded0 if n == 0 else load_image(p, channel, (marks or {}).get(p))
        rows = measure_image(img, cfg, progress=(lambda k, t, n=n: progress(n, len(images), k, t)) if progress else None)
        for r in rows:
            table.add(r)
            if save_boxes:
                _save_box(out, r)
        all_rows += rows
        if n == 0:
            loaded0 = None
    table.finish()
    table.to_csv(out / f"{title}.csv")
    (out / "Log.txt").write_text(summary(all_rows))
    return table.frame()


def _save_box(out: Path, r: dict) -> None:
    """The EB box with its selection as an ImageJ overlay, named like FIJIDTAcc's
    (``<quality>_<image>EB<n>.tif``)."""
    import roifile
    import tifffile

    box: Box = r["_box"]
    path = out / f"{r['Quality']}_{r['Label']}EB{r['Mark']}.tif"
    rois = []
    if box.sel is not None and box.sel.region is not None:
        polys = ij.trace_outlines(box.sel.region.mask)
        for poly in polys[:1]:
            rois.append(roifile.ImagejRoi.frompoints(np.array(poly, float)).tobytes())
    tifffile.imwrite(path, np.asarray(box.img, dtype=np.uint16), imagej=True,
                     metadata={"Overlays": rois} if rois else {})
