"""Which cell each EB is in: cell outlines, EBs per cell, and cells with no EB.

Statistics need EBs *per cell*, so each cell (with 0, 1 or more EBs) is one observation.
:func:`find_cells` outlines the cells of one image as a label image (0 = background, 1..n =
cells); the user can fix it in napari (paint, erase, fill) before it is saved. :func:`assign`
gives every mark (or FIJIDTAcc row) the cell it sits in and its distance to that cell's edge,
and :func:`cell_table` makes one row per cell with its EB counts and flags.

How cells are outlined (``outline: dapi``, the default, chosen on the lab's images):

1. DAPI **mean** projection, smoothed by ``smooth_um``. Besides the bright nuclei, DAPI leaves a
   faint glow in the cytoplasm and almost nothing outside the cells.
2. The uneven background is removed (a grey opening ``background_um`` wide) and the result is
   log-stretched, so the faint cytoplasm is as visible as the bright nuclei. This is the
   "Cells (DAPI stretched)" layer in the app.
3. Threshold: Otsu's threshold of the stretched image is too high for dim cells (it cuts them
   short), so the cutoff is lowered to ``threshold_frac`` of the way from the background (the median
   far from any cell) to Otsu's value. 0.8 matched the autofluorescence outlines best (79-90% overlap).
4. Holes are filled, small specks (< ``cell_min_um2``) removed.
5. Touching cells are split by a watershed seeded with the **macronuclei**: DAPI blobs bigger than
   ``mac_min_um2`` (one per cell; a mating pair is two cells). A piece with no macronucleus (a cell
   cut by the image edge) becomes a cell of its own.

``outline: fluorescence`` uses another channel's max projection instead (autofluorescence or a
cytoplasmic stain); ``outline: dic`` uses DIC texture (local contrast summed over z). Both keep
steps 3-5.

Flags (a flagged cell is listed, but :func:`ebmn.groups.compare_cells` leaves it out by default):
``touches image edge`` (part of the cell is outside the image), ``no macronucleus``,
``2+ macronuclei`` (two cells merged, or a cell in late division), ``large`` / ``small``
(area > ``large_factor`` or < ``small_factor`` times the image's median cell). EBs closer than
``edge_warn_um`` to a cell's edge get ``near cell edge``: they may belong to the neighbour.
Coordinates are ImageJ pixels (top-left origin, pixel centres at +0.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULTS = {
    "outline": "dapi",          # dapi | fluorescence | dic
    "outline_channel": None,    # 1-based channel for fluorescence / dic
    "smooth_um": 1.0,
    "background_um": 60.0,
    "threshold_frac": 0.8,
    "mac_min_um2": 30.0,
    "cell_min_um2": 150.0,
    "large_factor": 1.6,
    "small_factor": 0.5,
    "edge_warn_um": 1.5,
}
CELL_COLUMNS = ["cell", "x", "y", "area_um2", "length_um", "width_um", "macronuclei", "ebs_marked",
                "ebs_good", "flag"]


def settings(cfg: dict | None = None) -> dict:
    """The cell settings with the defaults filled in, from a whole config (its ``cells`` section) or
    from a dict of cell settings."""
    cfg = cfg or {}
    own = cfg.get("cells") if "cells" in cfg else {k: v for k, v in cfg.items() if k in DEFAULTS}
    return {**DEFAULTS, **(own or {})}


def projection(stack_zyx, how: str = "mean") -> np.ndarray:
    """Mean or max over z of a (Z, Y, X) stack (numpy or dask, computed slice by slice), or a 2D image."""
    if getattr(stack_zyx, "ndim", 2) == 2:
        return np.asarray(stack_zyx, dtype=np.float32)
    p = stack_zyx.astype(np.float32).mean(0) if how == "mean" else stack_zyx.max(0)
    return np.asarray(p.compute() if hasattr(p, "compute") else p, dtype=np.float32)


def _odd(n: float) -> int:
    return max(round(n), 1)


def stretched_dapi(dapi: np.ndarray, pixel_um: float, s: dict | None = None) -> np.ndarray:
    """Steps 1-2: DAPI mean projection, background removed, log-stretched (float32, Y x X)."""
    from scipy import ndimage as ndi

    s = {**DEFAULTS, **(s or {})}
    m = ndi.gaussian_filter(projection(dapi, "mean"), s["smooth_um"] / pixel_um)
    step = max(round(2.0 / pixel_um), 1)  # background on a ~2 µm grid: fast and smooth enough
    small = m[::step, ::step]
    bg = ndi.grey_opening(small, size=(_odd(s["background_um"] / pixel_um / step),) * 2)
    bg = ndi.gaussian_filter(bg, max(10.0 / pixel_um / step, 1.0))
    bg = ndi.zoom(bg, (m.shape[0] / small.shape[0], m.shape[1] / small.shape[1]), order=1)
    bg = _fit(bg, m.shape)
    return np.log1p(np.maximum(m - bg, 0)).astype(np.float32)


def _fit(a: np.ndarray, shape) -> np.ndarray:
    out = np.empty(shape, a.dtype)
    h, w = min(a.shape[0], shape[0]), min(a.shape[1], shape[1])
    out[:h, :w] = a[:h, :w]
    out[h:, :w] = a[h - 1:h, :w]
    out[:, w:] = out[:, w - 1:w]
    return out


def fluorescence_signal(channel: np.ndarray, pixel_um: float) -> np.ndarray:
    """Another fluorescence channel (autofluorescence): smoothed max projection, log-stretched."""
    from scipy import ndimage as ndi

    s = ndi.gaussian_filter(projection(channel, "max"), 0.8 / pixel_um)
    return np.log1p(s - s.min()).astype(np.float32)


def dic_signal(dic: np.ndarray, pixel_um: float) -> np.ndarray:
    """DIC texture: local standard deviation (15 px) of each slice, summed over z, smoothed, logged."""
    from scipy import ndimage as ndi

    d = np.asarray(dic, dtype=np.float32)
    d = d[None] if d.ndim == 2 else d
    tex = np.zeros(d.shape[1:], np.float32)
    for z in range(d.shape[0]):
        g = ndi.gaussian_filter(d[z], 1)
        tex += np.sqrt(np.maximum(ndi.uniform_filter(g * g, 15) - ndi.uniform_filter(g, 15) ** 2, 0))
    return np.log1p(ndi.gaussian_filter(tex, 1.0 / pixel_um)).astype(np.float32)


def _clean(fg: np.ndarray, pixel_um: float, min_um2: float) -> np.ndarray:
    from scipy import ndimage as ndi
    from skimage import morphology

    r = max(int(2 / pixel_um), 1)  # opening with a 2 µm disk, done with distance maps (fast)
    fg = ndi.distance_transform_edt(~(ndi.distance_transform_edt(fg) > r)) <= r
    fg = ndi.binary_fill_holes(fg)
    return morphology.remove_small_objects(fg, max_size=int(min_um2 / pixel_um**2))


def cell_mask(signal: np.ndarray, pixel_um: float, s: dict | None = None) -> np.ndarray:
    """Steps 3-4: the cells (True) on a stretched image."""
    from scipy import ndimage as ndi
    from skimage import filters

    s = {**DEFAULTS, **(s or {})}
    t = filters.threshold_otsu(signal)
    otsu = _clean(signal > t, pixel_um, s["cell_min_um2"])
    far = ndi.distance_transform_edt(~otsu) * pixel_um > 15
    bg = float(np.median(signal[far])) if far.any() else float(signal.min())
    cut = bg + float(s["threshold_frac"]) * (t - bg)
    return _clean(signal > cut, pixel_um, s["cell_min_um2"])


def macronuclei(dapi: np.ndarray, pixel_um: float, s: dict | None = None) -> np.ndarray:
    """Bright DAPI blobs bigger than ``mac_min_um2`` on the smoothed max projection (bool, Y x X)."""
    from scipy import ndimage as ndi
    from skimage import filters, morphology

    s = {**DEFAULTS, **(s or {})}
    m = ndi.gaussian_filter(projection(dapi, "max"), 1.0 / pixel_um)
    return morphology.remove_small_objects(m > filters.threshold_otsu(m), max_size=int(s["mac_min_um2"] / pixel_um**2))


def find_cells(dapi: np.ndarray, pixel_um: float, cfg: dict | None = None, other: np.ndarray | None = None,
               return_signal: bool = False):
    """Outline the cells of one image. ``dapi``: the DAPI stack (Z, Y, X) or a 2D image; ``other``:
    the outline channel for ``outline: fluorescence`` / ``dic``. Returns the label image (int32;
    0 = no cell), and with ``return_signal`` also the stretched image the outline was drawn on."""
    from scipy import ndimage as ndi
    from skimage import measure, segmentation

    s = settings(cfg)
    mode = s["outline"]
    if mode == "dapi" or other is None:
        sig = stretched_dapi(dapi, pixel_um, s)
    elif mode == "dic":
        sig = dic_signal(other, pixel_um)
    else:
        sig = fluorescence_signal(other, pixel_um)
    fg = cell_mask(sig, pixel_um, s)
    dist = ndi.distance_transform_edt(fg) * pixel_um
    inside = np.median(sig[fg]) if fg.any() else 1.0
    outside = np.median(sig[~fg]) if (~fg).any() else 0.0
    rel = np.clip((sig - outside) / max(inside - outside, 1e-6), 0, 1.5)
    score = ndi.gaussian_filter(np.minimum(dist, 8.0) * rel, 1.0 / pixel_um)
    mac = macronuclei(dapi, pixel_um, s) & fg
    seeds = measure.label(mac)
    n = int(seeds.max())
    pieces = measure.label(fg)
    for r in measure.regionprops(pieces):  # a piece with no macronucleus is still a cell
        if not seeds[tuple(r.coords.T)].any():
            n += 1
            seeds[tuple(r.coords[int(np.argmax(score[tuple(r.coords.T)]))])] = n
    labels = segmentation.watershed(-score, seeds, mask=fg)
    labels = segmentation.relabel_sequential(labels)[0].astype(np.int32)
    return (labels, sig) if return_signal else labels


def _pixel(x, y, shape):
    """ImageJ coordinates -> (row, col) indices, clipped to the image."""
    xi = np.clip(np.floor(np.asarray(x, float)).astype(int), 0, shape[1] - 1)
    yi = np.clip(np.floor(np.asarray(y, float)).astype(int), 0, shape[0] - 1)
    return yi, xi


def edge_distance(labels: np.ndarray) -> np.ndarray:
    """For every pixel, its distance (px) to the edge of the cell it is in (0 outside cells)."""
    from scipy import ndimage as ndi

    # a pixel next to another cell counts as an edge too
    inner = labels.copy()
    for shift in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(labels, shift, axis=(0, 1))
        inner[(nb != labels)] = 0
    inner[0, :] = inner[-1, :] = 0
    inner[:, 0] = inner[:, -1] = 0
    return ndi.distance_transform_edt(inner > 0) + (labels > 0)


def assign(points: pd.DataFrame, labels: np.ndarray, pixel_um: float, x: str = "x", y: str = "y",
           edge_warn_um: float = DEFAULTS["edge_warn_um"]) -> pd.DataFrame:
    """``points`` with ``cell`` (0 = in no cell), ``um_to_cell_edge`` and ``cell_note``."""
    out = points.copy()
    if not len(out):
        return out.assign(cell=pd.Series(dtype=int), um_to_cell_edge=pd.Series(dtype=float),
                          cell_note=pd.Series(dtype=str))
    yi, xi = _pixel(out[x], out[y], labels.shape)
    out["cell"] = labels[yi, xi].astype(int)
    d = edge_distance(labels)[yi, xi] * pixel_um
    out["um_to_cell_edge"] = np.round(d, 2)
    out["cell_note"] = np.where(out["cell"] == 0, "in no cell",
                                np.where(d < edge_warn_um, "near cell edge", ""))
    return out


def cell_table(labels: np.ndarray, pixel_um: float, marks: pd.DataFrame | None = None,
               results: pd.DataFrame | None = None, dapi: np.ndarray | None = None,
               cfg: dict | None = None) -> pd.DataFrame:
    """One row per cell: centre (ImageJ px), size, macronuclei, EBs marked, EBs FIJIDTAcc rated good
    (empty if not measured) and a flag. ``marks``: points (``x``, ``y``); ``results``: a FIJIDTAcc
    table (its rows are placed by ``User X`` / ``User Y``, the mark they came from)."""
    from skimage import measure

    s = settings(cfg)
    H, W = labels.shape
    n = int(labels.max())
    marked = np.zeros(n + 1, int)
    if marks is not None and len(marks):
        yi, xi = _pixel(marks["x"], marks["y"], labels.shape)
        marked = np.bincount(labels[yi, xi], minlength=n + 1)
    good = None
    if results is not None and len(results) and {"User X", "User Y", "Quality"} <= set(results.columns):
        g = results[results["Quality"].astype(str) == "G"]
        yi, xi = _pixel(g["User X"], g["User Y"], labels.shape) if len(g) else (np.array([], int),) * 2
        good = np.bincount(labels[yi, xi], minlength=n + 1) if len(g) else np.zeros(n + 1, int)
    mac = macronuclei(dapi, pixel_um, s) if dapi is not None else None
    rows = []
    for r in measure.regionprops(labels):
        edge = r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == H or r.bbox[3] == W
        nmac = int(measure.label(mac[r.slice] & r.image).max()) if mac is not None else -1
        flag = ("touches image edge" if edge else "no macronucleus" if nmac == 0
                else "2+ macronuclei" if nmac > 1 else "")
        rows.append({"cell": r.label, "x": round(r.centroid[1] + 0.5, 1), "y": round(r.centroid[0] + 0.5, 1),
                     "area_um2": round(r.area * pixel_um**2, 1),
                     "length_um": round(r.axis_major_length * pixel_um, 1),
                     "width_um": round(r.axis_minor_length * pixel_um, 1),
                     "macronuclei": nmac if nmac >= 0 else pd.NA, "ebs_marked": int(marked[r.label]),
                     "ebs_good": int(good[r.label]) if good is not None else pd.NA, "flag": flag})
    t = pd.DataFrame(rows, columns=CELL_COLUMNS)
    if len(t):
        ok = t["flag"] == ""
        med = t.loc[ok, "area_um2"].median() if ok.any() else t["area_um2"].median()
        t.loc[ok & (t["area_um2"] > s["large_factor"] * med), "flag"] = "large: maybe 2+ cells"
        t.loc[ok & (t["area_um2"] < s["small_factor"] * med), "flag"] = "small: maybe part of a cell"
    t.attrs["ebs_in_no_cell"] = int(marked[0])
    return t


def summary(cells: pd.DataFrame, include_flagged: bool = False) -> dict:
    """Cells, EBs per cell (mean, with the cells that have none) and % of cells with an EB."""
    t = cells if include_flagged else cells[cells["flag"].fillna("") == ""]
    col = "ebs_good" if "ebs_good" in t and t["ebs_good"].notna().all() and len(t) else "ebs_marked"
    v = pd.to_numeric(t[col], errors="coerce").dropna() if len(t) else pd.Series(dtype=float)
    return {"cells": len(t), "cells_flagged": int((cells["flag"].fillna("") != "").sum()), "counted": col,
            "ebs_per_cell": float(v.mean()) if len(v) else float("nan"),
            "pct_cells_with_eb": float(100.0 * (v > 0).mean()) if len(v) else float("nan"),
            "max_ebs_in_a_cell": int(v.max()) if len(v) else 0}
