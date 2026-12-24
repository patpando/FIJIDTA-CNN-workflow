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
steps 3-5. ``outline: model`` uses a cell model trained on your corrected outlines instead of all these
steps (``outline_model``: its .pth; see :mod:`ebmn.idmodel`).

``outline: whole`` starts from the DAPI outlines, seeded with the MACs FIJIDTA outlines (:func:`ebmn.whole.find_macs`,
so a cluster of EBs is not taken for a MAC), then moves every cell to the dark edge in the DIC and shares crowded
groups out as soft ovals, one per MAC (:mod:`ebmn.cell_edge`). Without a DIC channel it is the same as ``dapi``.

Flags (a flagged cell is listed, but :func:`ebmn.groups.compare_cells` leaves it out by default):
``touches image edge`` (part of the cell is outside the image), ``no macronucleus``,
``2+ macronuclei`` (two cells merged, or a cell in late division), ``large`` / ``small``
(area > ``large_factor`` or < ``small_factor`` times the image's median cell). EBs closer than
``edge_warn_um`` to a cell's edge get ``near cell edge``: they may belong to the neighbour.

Nuclei per cell (:func:`nuclei`): macronuclei (MACs) as above, and micronuclei (MICs). In Tetrahymena
DAPI the MIC is a small round spot on the edge of the MAC, brighter than the MAC around it. It is found
as a peak of a difference of Gaussians (0.4 µm minus 1.2 µm: spot-sized things stand out, the MAC's
smooth body does not) within ``mic_zone_um`` of a MAC. The spot's height is divided by the MAC's
brightness (``contrast``) and compared with the MAC's own texture (the median of its other spots,
leaving out the two highest): the brightest spot is the MIC at ``mic_top_ratio`` times the texture.
A second spot on the same MAC's edge (a dividing MIC) counts only at ``mic_extra_ratio`` (2x) the texture.
On the lab's 40x images the MIC was the brightest spot of all 30 MACs looked at, 1.4-5x the texture;
texture spots were up to 1.7x.

**Mitotic MICs** (``mitotic_search``): when a MIC divides, its daughters move away from the MAC, so a cell
can hold 3-4 MICs. Bright spots anywhere in the cell, outside the MACs' edge zones, count as MICs when they
are at least ``mitotic_min_contrast`` of the MAC's brightness and ``mitotic_noise_ratio`` times the cell's
noise (on the 3 golden images: one new spot, 265x noise; every other such spot was an EB mark). EB marks that
the MIC check flagged (signal in the MIC channel) count as MICs too. ``micronuclei`` counts them all and
``mitotic_mics`` says how many were not the MAC's own spot. EBs can sit on a MAC
too: a spot within ``mic_eb_um`` of an EB mark is listed (``note``: at an EB mark) but not counted
as a MIC, and the EB gets ``over MAC`` (it is not left out; the review decides). The counts are
estimates to check in the review window, where they can be corrected.
Coordinates are ImageJ pixels (top-left origin, pixel centres at +0.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULTS = {
    "outline": "dapi",          # dapi | whole | fluorescence | dic | model
    "outline_channel": None,    # 1-based channel for fluorescence / dic
    "outline_model": None,      # outline: model: the trained cell model (.pth)
    "smooth_um": 1.0,
    "background_um": 60.0,
    "threshold_frac": 0.8,
    "mac_min_um2": 30.0,
    "cell_min_um2": 150.0,
    "large_factor": 1.6,
    "small_factor": 0.5,
    "edge_warn_um": 1.5,
    # micronuclei: a small round spot on or right beside a macronucleus (see :func:`nuclei`)
    "mic_zone_um": 1.5,         # how far outside the macronucleus a MIC is looked for
    "mic_min_contrast": 0.12,   # spot height (difference of Gaussians) / the MAC's brightness, at least
    "mic_top_ratio": 1.35,      # a MAC's brightest spot is its MIC if this many times the MAC's texture spots
    "mic_extra_ratio": 2.0,     # a 2nd spot on the same MAC's edge (dividing MIC) at this many times; None = never
    "mic_separation_um": 1.0,   # two spots closer than this are one
    "mic_eb_um": 1.0,           # a spot this close to an EB mark is that EB, not counted as a MIC
    # mitotic MICs: a dividing MIC's daughters move away from the MAC, so a cell can have 3-4 MICs
    "mitotic_search": True,     # look for MIC spots in the whole cell, not only on the MAC's edge
    "mitotic_min_contrast": 0.12,  # spot height / the cell's MAC brightness, at least (as mic_min_contrast)
    "mitotic_noise_ratio": 25.0,   # and this many times the cell's noise (robust SD of the spot filter)
}
CELL_COLUMNS = ["cell", "x", "y", "area_um2", "length_um", "width_um", "macronuclei", "micronuclei", "mitotic_mics",
                "ebs_marked", "ebs_good", "ebs_over_mac", "flag"]
NUCLEI_COLUMNS = ["kind", "x", "y", "cell", "mac", "area_um2", "contrast", "counted", "where", "note"]



def _remove_small(mask: np.ndarray, max_size: int) -> np.ndarray:
    """Drop objects of ``max_size`` pixels or fewer, on any scikit-image: 0.26 takes ``max_size`` (removes
    <=), older versions only ``min_size`` (removes <), so it gets ``max_size + 1``."""
    from skimage import morphology

    try:
        return morphology.remove_small_objects(mask, max_size=max_size)
    except TypeError:
        return morphology.remove_small_objects(mask, min_size=max_size + 1)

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

    r = max(int(2 / pixel_um), 1)  # opening with a 2 µm disk, done with distance maps (fast)
    fg = ndi.distance_transform_edt(~(ndi.distance_transform_edt(fg) > r)) <= r
    fg = ndi.binary_fill_holes(fg)
    return _remove_small(fg, int(min_um2 / pixel_um**2))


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
    from skimage import filters

    s = {**DEFAULTS, **(s or {})}
    m = ndi.gaussian_filter(projection(dapi, "max"), 1.0 / pixel_um)
    return _remove_small(m > filters.threshold_otsu(m), int(s["mac_min_um2"] / pixel_um**2))


def _dog(plane: np.ndarray, pixel_um: float) -> np.ndarray:
    from scipy import ndimage as ndi

    return ndi.gaussian_filter(plane, 0.4 / pixel_um) - ndi.gaussian_filter(plane, 1.2 / pixel_um)


def nuclei(dapi, pixel_um: float, labels: np.ndarray | None = None, marks: pd.DataFrame | None = None,
           cfg: dict | None = None, mac: np.ndarray | None = None) -> pd.DataFrame:
    """Every macronucleus and micronucleus of an image, one row each (:data:`NUCLEI_COLUMNS`): ``kind``
    MAC or MIC, centre (ImageJ px), ``cell`` (0 = none, or no ``labels``), ``mac`` (which MAC, 1..n; a MIC
    belongs to the nearest), MAC area, MIC ``contrast`` (spot height / MAC brightness), ``counted``
    (False for a spot at an EB mark) and ``note``."""
    from scipy import ndimage as ndi
    from skimage import feature, measure

    s = settings(cfg)
    mp = projection(dapi, "max")
    mac = macronuclei(dapi, pixel_um, s) if mac is None else mac
    mlab = measure.label(mac)
    rows = []
    shape = mp.shape

    def cell_at(y, x):
        return int(labels[int(y), int(x)]) if labels is not None and labels.shape == shape else 0

    for r in measure.regionprops(mlab):
        cy, cx = r.centroid
        rows.append({"kind": "MAC", "x": round(cx + 0.5, 1), "y": round(cy + 0.5, 1), "cell": cell_at(cy, cx),
                     "mac": r.label, "area_um2": round(r.area * pixel_um**2, 1), "contrast": np.nan,
                     "counted": True, "where": "", "note": ""})
    if mlab.max():
        dog = _dog(mp, pixel_um)
        zone_px = max(int(round(s["mic_zone_um"] / pixel_um)), 1)
        near, (iy, ix) = ndi.distance_transform_edt(mlab == 0, return_indices=True)
        owner = np.where(near <= zone_px, mlab[iy, ix], 0)  # each pixel near a MAC -> that MAC
        smooth = ndi.gaussian_filter(mp, 0.4 / pixel_um)
        level = ndi.median(smooth, mlab, index=np.arange(1, mlab.max() + 1))
        lvl = np.concatenate([[np.inf], np.asarray(level, float)])
        score = np.where(owner > 0, dog / lvl[owner], 0)
        sep = max(int(round(s["mic_separation_um"] / pixel_um)), 1)
        ebs = (np.c_[marks["x"].to_numpy(float), marks["y"].to_numpy(float)]
               if marks is not None and len(marks) else np.empty((0, 2)))
        for k in range(1, int(mlab.max()) + 1):
            pk = feature.peak_local_max(np.where(owner == k, score, 0), min_distance=sep, threshold_abs=0.03,
                                        exclude_border=False)
            if not len(pk):
                continue
            v = score[pk[:, 0], pk[:, 1]]
            order = np.argsort(-v)
            pk, v = pk[order], v[order]
            texture = float(np.median(v[2:])) if len(v) > 3 else float(np.median(v[1:])) if len(v) > 1 else np.nan
            for i, ((y, x), c) in enumerate(zip(pk, v)):
                ratio = c / texture if texture and np.isfinite(texture) else np.inf
                need = s["mic_top_ratio"] if i == 0 else s["mic_extra_ratio"]
                if need is None or c < s["mic_min_contrast"] or ratio < need:
                    continue
                px_, py_ = x + 0.5, y + 0.5
                d_eb = np.hypot(ebs[:, 0] - px_, ebs[:, 1] - py_).min() * pixel_um if len(ebs) else np.inf
                at_eb = d_eb <= s["mic_eb_um"]
                rows.append({"kind": "MIC", "x": round(px_, 1), "y": round(py_, 1), "cell": cell_at(y, x),
                             "mac": k, "area_um2": np.nan, "contrast": round(float(c), 2),
                             "counted": not at_eb, "where": "MAC edge" if i == 0 else "MAC edge (2nd spot)",
                             "note": "at an EB mark" if at_eb else ""})
        if s["mitotic_search"] and labels is not None and labels.shape == shape and labels.max():
            rows += _mitotic(dog, smooth, mlab, owner, lvl, labels, ebs, pixel_um, s)
    return pd.DataFrame(rows, columns=NUCLEI_COLUMNS)


def _mitotic(dog, smooth, mlab, owner, lvl, labels, ebs, pixel_um, s) -> list[dict]:
    """MIC spots away from the MACs (mitotic MICs, whose daughters move apart; a cell can have 3-4): peaks of
    the spot filter anywhere in a cell outside the MACs' edge zones, at least ``mitotic_min_contrast`` of the
    cell's MAC brightness and ``mitotic_noise_ratio`` times the cell's noise (1.4826 x the median absolute
    deviation of the filter over the cell). A spot at an EB mark is listed, not counted."""
    from scipy import ndimage as ndi
    from skimage import feature

    sep = max(int(round(s["mic_separation_um"] / pixel_um)), 1)
    out = []
    macs_of = ndi.labeled_comprehension(mlab, labels, np.arange(1, labels.max() + 1),
                                        lambda v: int(np.bincount(v[v > 0]).argmax()) if (v > 0).any() else 0,
                                        int, 0)
    default_level = float(np.median(lvl[1:])) if len(lvl) > 1 else np.inf
    free = (owner == 0) & (mlab == 0)
    for cell, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        inside = (labels[sl] == cell)
        area = inside & free[sl]
        if area.sum() < 50:
            continue
        d = dog[sl]
        vals = d[area]
        noise = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) or 1e-6
        k = int(macs_of[cell - 1])
        level = float(lvl[k]) if k else default_level
        need = max(s["mitotic_min_contrast"] * level, s["mitotic_noise_ratio"] * noise)
        pk = feature.peak_local_max(np.where(area, d, 0), min_distance=sep, threshold_abs=need, exclude_border=False)
        for y, x in pk:
            Y, X = y + sl[0].start, x + sl[1].start
            if min(Y, X, labels.shape[0] - 1 - Y, labels.shape[1] - 1 - X) < sep:
                continue  # half a spot at the image edge
            px_, py_ = X + 0.5, Y + 0.5
            d_eb = np.hypot(ebs[:, 0] - px_, ebs[:, 1] - py_).min() * pixel_um if len(ebs) else np.inf
            at_eb = d_eb <= s["mic_eb_um"]
            out.append({"kind": "MIC", "x": round(px_, 1), "y": round(py_, 1), "cell": cell, "mac": k,
                        "area_um2": np.nan, "contrast": round(float(d[y, x] / level), 2) if np.isfinite(level) else np.nan,
                        "counted": not at_eb, "where": "away from MAC (mitotic)",
                        "note": "at an EB mark" if at_eb else f"{d[y, x] / noise:.0f}x noise"})
    return out


def mac_distance(points: pd.DataFrame, mac: np.ndarray, pixel_um: float, x: str = "x", y: str = "y") -> pd.DataFrame:
    """``points`` with ``over_mac`` (the point is on a macronucleus) and ``um_to_mac`` (0 on one)."""
    from scipy import ndimage as ndi

    out = points.copy()
    if not len(out):
        return out.assign(over_mac=pd.Series(dtype=bool), um_to_mac=pd.Series(dtype=float))
    yi, xi = _pixel(out[x], out[y], mac.shape)
    d = ndi.distance_transform_edt(~mac) * pixel_um if mac.any() else np.full(mac.shape, np.inf)
    out["over_mac"] = mac[yi, xi].astype(bool)
    out["um_to_mac"] = np.round(d[yi, xi], 2)
    return out


def find_cells(dapi: np.ndarray, pixel_um: float, cfg: dict | None = None, other: np.ndarray | None = None,
               return_signal: bool = False, macs: np.ndarray | None = None):
    """Outline the cells of one image. ``dapi``: the DAPI stack (Z, Y, X) or a 2D image; ``other``:
    the outline channel for ``outline: fluorescence`` / ``dic``, or DIC (if any) for ``model`` and ``whole``.
    ``macs``: the MACs as a label image, if known (``whole``). Returns the label image (int32;
    0 = no cell), and with ``return_signal`` also the stretched image the outline was drawn on."""
    from scipy import ndimage as ndi
    from skimage import measure, segmentation

    s = settings(cfg)
    mode = s["outline"]
    if mode == "model":
        from . import idmodel

        if not s["outline_model"]:
            raise ValueError("outline: model needs outline_model, the .pth made by `ebmn model train`")
        labels = idmodel.find(dapi, pixel_um, s["outline_model"], other)
        return (labels, stretched_dapi(dapi, pixel_um, s)) if return_signal else labels
    if mode == "whole" and other is not None and macs is None:
        from . import whole

        macs = whole.seeds(*whole.find_macs(dapi, pixel_um, cfg), pixel_um)
    if mode in ("dapi", "whole") or other is None:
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
    if macs is None:
        seeds = measure.label(macronuclei(dapi, pixel_um, s) & fg)
    else:
        seeds = segmentation.relabel_sequential(np.where(fg, macs, 0).astype(np.int32))[0].astype(np.int32)
    n = int(seeds.max())
    pieces = measure.label(fg)
    for r in measure.regionprops(pieces):  # a piece with no macronucleus is still a cell
        if not seeds[tuple(r.coords.T)].any():
            n += 1
            seeds[tuple(r.coords[int(np.argmax(score[tuple(r.coords.T)]))])] = n
    labels = segmentation.watershed(-score, seeds, mask=fg)
    labels = fill_holes(segmentation.relabel_sequential(labels)[0].astype(np.int32))
    if mode == "whole" and other is not None:
        from .cell_edge import whole_cells

        labels = whole_cells(labels, macs, other, dapi, pixel_um)
    return (labels, sig) if return_signal else labels


def outline_channel(cfg: dict | None, names: dict | None, n_channels: int, dapi: int) -> int | None:
    """The other channel :func:`find_cells` needs for these settings (1-based), or None."""
    from .channels import dic_channel

    s = settings(cfg)
    if s["outline"] in ("fluorescence", "dic"):
        return s["outline_channel"]
    return dic_channel(names, n_channels, dapi) if s["outline"] in ("model", "whole") else None


def fill_holes(labels: np.ndarray) -> np.ndarray:
    """Every cell whole: background enclosed by one cell becomes that cell (numbers kept, other cells
    untouched). Cells are outlined on DAPI, so dim cytoplasm inside a cell could be left out as a hole."""
    from scipy import ndimage as ndi

    out = np.array(labels, copy=True)
    for c, sl in enumerate(ndi.find_objects(out), start=1):
        if sl is None:
            continue
        box = out[sl]
        holes = ndi.binary_fill_holes(box == c) & (box == 0)
        box[holes] = c
    return out


def has_holes(labels: np.ndarray) -> bool:
    return not np.array_equal(fill_holes(labels), labels)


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
               cfg: dict | None = None, macs: np.ndarray | None = None) -> pd.DataFrame:
    """One row per cell: centre (ImageJ px), size, macronuclei, EBs marked, EBs FIJIDTAcc rated good
    (empty if not measured) and a flag. ``marks``: points (``x``, ``y``); ``results``: a FIJIDTAcc
    table (its rows are placed by ``User X`` / ``User Y``, the mark they came from). ``macs``: the MACs
    outlined by FIJIDTA (:mod:`ebmn.whole`), to count those instead of the DAPI blobs."""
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
    nuc = nuclei(dapi, pixel_um, labels, marks, s, mac=mac) if dapi is not None else None
    if nuc is not None:
        nuc = _flagged_marks_as_mics(nuc, results, labels)
    counted = nuc[(nuc["kind"] == "MIC") & nuc["counted"].astype(bool)] if nuc is not None else None
    mics = np.bincount(counted["cell"].astype(int), minlength=n + 1) if nuc is not None else None
    mitotic = (np.bincount(counted.loc[counted["where"].astype(str) != "MAC edge", "cell"].astype(int), minlength=n + 1)
               if nuc is not None else None)
    over = np.zeros(n + 1, int)
    if mac is not None and marks is not None and len(marks):
        yi, xi = _pixel(marks["x"], marks["y"], labels.shape)
        over = np.bincount(labels[yi, xi][mac[yi, xi]], minlength=n + 1)
    macs_in = None
    if macs is not None:  # each MAC counts in the cell that holds most of it
        homes = [int(np.bincount(labels[macs == k]).argmax()) for k in np.unique(macs) if k]
        macs_in = np.bincount(homes, minlength=n + 1) if homes else np.zeros(n + 1, int)
    rows = []
    for r in measure.regionprops(labels):
        edge = r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == H or r.bbox[3] == W
        nmac = int(macs_in[r.label]) if macs_in is not None else int(measure.label(mac[r.slice] & r.image).max()) if mac is not None else -1
        flag = ("touches image edge" if edge else "no macronucleus" if nmac == 0
                else "2+ macronuclei" if nmac > 1 else "")
        rows.append({"cell": r.label, "x": round(r.centroid[1] + 0.5, 1), "y": round(r.centroid[0] + 0.5, 1),
                     "area_um2": round(r.area * pixel_um**2, 1),
                     "length_um": round(r.axis_major_length * pixel_um, 1),
                     "width_um": round(r.axis_minor_length * pixel_um, 1),
                     "macronuclei": nmac if nmac >= 0 else pd.NA, "ebs_marked": int(marked[r.label]),
                     "ebs_good": int(good[r.label]) if good is not None else pd.NA, "flag": flag,
                     "micronuclei": int(mics[r.label]) if mics is not None and r.label < len(mics) else pd.NA,
                     "mitotic_mics": int(mitotic[r.label]) if mitotic is not None and r.label < len(mitotic) else pd.NA,
                     "ebs_over_mac": int(over[r.label]) if mac is not None else pd.NA})
    t = pd.DataFrame(rows, columns=CELL_COLUMNS)
    if len(t):
        ok = t["flag"] == ""
        med = t.loc[ok, "area_um2"].median() if ok.any() else t["area_um2"].median()
        t.loc[ok & (t["area_um2"] > s["large_factor"] * med), "flag"] = "large: maybe 2+ cells"
        t.loc[ok & (t["area_um2"] < s["small_factor"] * med), "flag"] = "small: maybe part of a cell"
    t.attrs["ebs_in_no_cell"] = int(marked[0])
    if nuc is not None:
        t.attrs["nuclei"] = nuc
        t.attrs["mac_mask"] = mac
    return t


def _flagged_marks_as_mics(nuc: pd.DataFrame, results: pd.DataFrame | None, labels: np.ndarray) -> pd.DataFrame:
    """EB marks that the MIC check flagged (signal in the MIC channel: a mitotic MIC, not an EB) count as
    MICs of their cell: the spot at that mark is counted, or a MIC row is added if there was no spot."""
    if results is None or not len(results) or "MIC check" not in results or not {"User X", "User Y"} <= set(results):
        return nuc
    flagged = results[results["MIC check"].astype(str).str.startswith("MIC")]
    if not len(flagged):
        return nuc
    nuc = nuc.copy()
    yi, xi = _pixel(flagged["User X"], flagged["User Y"], labels.shape)
    for (x, y), c in zip(zip(flagged["User X"].astype(float), flagged["User Y"].astype(float)), labels[yi, xi]):
        at = (nuc["kind"] == "MIC") & (np.hypot(nuc["x"] - x, nuc["y"] - y) <= 6) & (nuc["note"] == "at an EB mark")
        if at.any():
            i = nuc.index[at][0]
            nuc.loc[i, ["counted", "where", "note"]] = [True, "EB mark (MIC check)", "EB mark flagged by the MIC check"]
        else:
            nuc.loc[len(nuc)] = {"kind": "MIC", "x": round(x, 1), "y": round(y, 1), "cell": int(c), "mac": 0,
                                 "area_um2": np.nan, "contrast": np.nan, "counted": True,
                                 "where": "EB mark (MIC check)", "note": "EB mark flagged by the MIC check"}
    return nuc


def summary(cells: pd.DataFrame, include_flagged: bool = False) -> dict:
    """Cells, EBs per cell (mean, with the cells that have none) and % of cells with an EB."""
    t = cells if include_flagged else cells[cells["flag"].fillna("") == ""]
    col = "ebs_good" if "ebs_good" in t and t["ebs_good"].notna().all() and len(t) else "ebs_marked"
    v = pd.to_numeric(t[col], errors="coerce").dropna() if len(t) else pd.Series(dtype=float)
    return {"cells": len(t), "cells_flagged": int((cells["flag"].fillna("") != "").sum()), "counted": col,
            "ebs_per_cell": float(v.mean()) if len(v) else float("nan"),
            "pct_cells_with_eb": float(100.0 * (v > 0).mean()) if len(v) else float("nan"),
            "max_ebs_in_a_cell": int(v.max()) if len(v) else 0}


# ------------------------------------------------------------------------------------------ editing cells
# The review window's cell tools. Each takes the label image and returns a new one; cell numbers are kept
# (no renumbering), so reviews stay attached to their cells. A new cell gets the next free number.
def grow(labels: np.ndarray, cell: int, um: float, pixel_um: float) -> np.ndarray:
    """Cell ``cell`` grown by ``um`` into the background (never into another cell)."""
    from scipy import ndimage as ndi

    r = max(int(round(abs(um) / pixel_um)), 1)
    out = labels.copy()
    d = ndi.distance_transform_edt(labels != cell)
    out[(d <= r) & (labels == 0)] = cell
    return out


def shrink(labels: np.ndarray, cell: int, um: float, pixel_um: float) -> np.ndarray:
    """Cell ``cell`` with ``um`` taken off its edge (pixels go to the background)."""
    from scipy import ndimage as ndi

    r = max(int(round(abs(um) / pixel_um)), 1)
    out = labels.copy()
    inside = ndi.distance_transform_edt(labels == cell)
    out[(labels == cell) & (inside <= r)] = 0
    return out


def merge(labels: np.ndarray, cell: int, other: int) -> np.ndarray:
    """``other`` becomes part of ``cell`` (two halves of one cell)."""
    out = labels.copy()
    out[labels == other] = cell
    return out


def delete(labels: np.ndarray, cell: int) -> np.ndarray:
    out = labels.copy()
    out[labels == cell] = 0
    return out


def neighbours(labels: np.ndarray, cell: int, gap_px: int = 3) -> list[int]:
    """Cells touching ``cell`` (or within ``gap_px``), nearest first by shared border."""
    from scipy import ndimage as ndi

    ring = ndi.binary_dilation(labels == cell, iterations=gap_px) & (labels != cell) & (labels > 0)
    n = np.bincount(labels[ring])
    return [int(c) for c in np.argsort(-n) if n[c] > 0]


def polygon(labels: np.ndarray, cell: int, points_yx, add: bool = False) -> np.ndarray:
    """Cell ``cell`` redrawn as the polygon ``points_yx`` (row, column in pixels, e.g. a napari shape).
    It takes the background inside the polygon, not other cells. ``add``: keep the old outline too."""
    from skimage.draw import polygon as fill

    pts = np.asarray(points_yx, float)
    rr, cc = fill(pts[:, 0], pts[:, 1], labels.shape)
    out = labels.copy()
    if not add:
        out[labels == cell] = 0
    free = out[rr, cc] == 0
    out[rr[free], cc[free]] = cell
    return out


def outline_points(labels: np.ndarray, cell: int, spacing_px: float = 8.0, min_points: int = 12,
                   max_points: int = 120) -> np.ndarray | None:
    """Cell ``cell``'s outline as evenly spaced points (row, column in pixels), for dragging in the viewer.

    The outline of the cell's biggest piece, traced on pixel edges, with a point every ``spacing_px``
    (at least ``min_points``, at most ``max_points``). ``polygon(labels, cell, points)`` turns the points
    back into the cell, so an unchanged outline gives (almost) the same pixels. None if the cell is empty."""
    line = _contour(labels, cell)
    if line is None:
        return None
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    k = int(np.clip(round(s[-1] / max(spacing_px, 1e-6)), min_points, max_points))
    at = np.linspace(0, s[-1], k, endpoint=False)
    return np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])


def _contour(labels: np.ndarray, cell: int) -> np.ndarray | None:
    """The pixel-edge outline of the cell's biggest piece, closed (first point = last). None if it is empty."""
    from scipy import ndimage as ndi
    from skimage.measure import find_contours

    mask = labels == cell
    if not mask.any():
        return None
    pieces, n = ndi.label(mask)
    if n > 1:
        mask = pieces == 1 + int(np.argmax(np.bincount(pieces.ravel())[1:]))
    mask = ndi.binary_fill_holes(mask)
    rows, cols = np.nonzero(mask)
    r0, c0 = max(rows.min() - 2, 0), max(cols.min() - 2, 0)
    sub = np.pad(mask[r0:rows.max() + 1, c0:cols.max() + 1], 2)
    contours = find_contours(sub.astype(float), 0.5)
    # pixel centres are at integers: the 0.5 contour runs half a pixel outside the cell, which is what
    # polygon() needs to fill exactly the cell's pixels
    return max(contours, key=len) + (r0 - 2, c0 - 2)


class Outline:
    """A cell's full outline with a few points to pull it by.

    The outline itself is ``line``, traced on pixel edges. The points only sit on it: dragging one pulls the
    outline smoothly between its two neighbours, and changing how many there are (``set_count``), adding one or
    taking one away leaves the outline as it is. So an oval keeps its shape with 6 points as well as with 60."""

    def __init__(self, labels: np.ndarray, cell: int, count: int | None = None, spacing_px: float = 8.0):
        line = _contour(labels, cell)
        if line is None:
            raise ValueError(f"cell {cell} is empty")
        self.moved = False  # has the outline changed since it was traced?
        self._trace(line[:-1])
        self.set_count(count or len(outline_points(labels, cell, spacing_px)))

    def _trace(self, ring: np.ndarray):
        """``ring``: the outline's points in order, not closed. ``_u`` is each one's place along it (0 to 1)."""
        ring = np.asarray(ring, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.vstack([ring, ring[:1]]), axis=0).T))])
        self.line, self._u = ring, s[:-1] / max(s[-1], 1e-9)

    def _on_line(self, at) -> np.ndarray:
        return np.column_stack([np.interp(at, self._u, self.line[:, i], period=1.0) for i in (0, 1)])

    def set_count(self, n: int) -> np.ndarray:
        """``n`` points (at least 3), evenly spaced on the outline as it is now."""
        self._trace(self.line)
        self.at = np.arange(max(int(n), 3)) / max(int(n), 3)
        self.points = self._on_line(self.at)
        return self.points

    def update(self, points) -> bool:
        """The points as they are now in the viewer: dragged, one added or one removed. True if the outline moved."""
        new, old = np.asarray(points, float), self.points
        if len(new) == len(old):
            if np.allclose(new, old, atol=1e-3):
                return False
            self.line, self._u = self.pulled(new)
            self.points, self.moved = new.copy(), True
            return True
        if len(new) == len(old) + 1:
            i = _odd_one(new, old)
            if i is not None:  # its place: the nearest bit of outline between its neighbours
                lo = self.at[i - 1] - (i == 0)
                hi = self.at[i] if i < len(old) else self.at[0] + 1
                places = np.linspace(lo, hi, 202)[1:-1]
                place = places[np.argmin(((self._on_line(places) - new[i]) ** 2).sum(1))]
                self.at, self.points = np.insert(self.at, i, place), new.copy()
                return False
        elif len(new) == len(old) - 1:
            i = _odd_one(old, new)
            if i is not None:
                self.at, self.points = np.delete(self.at, i), new.copy()
                return False
        # something else (a new shape): the points are the outline
        steps = np.vstack([new, new[:1]])
        ring = [np.linspace(a, b, max(int(np.ceil(np.hypot(*(b - a)))), 1), endpoint=False)
                for a, b in zip(steps[:-1], steps[1:])]
        self._trace(np.vstack(ring))
        self.moved = True
        self.set_count(len(new))
        return True

    def pulled(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The outline (and places along it) with its points at ``points``. Nothing is kept: see ``update``."""
        from scipy.interpolate import PchipInterpolator

        shift = np.asarray(points, float) - self.points
        knots = np.concatenate([self.at[-2:] - 1, self.at, self.at[:2] + 1])
        by = PchipInterpolator(knots, np.vstack([shift[-2:], shift, shift[:2]]))  # smooth, never overshoots
        # stretched parts need more points: about one per pixel
        u, line = np.append(self._u, 1.0), np.vstack([self.line, self.line[:1]])
        out = line + by(self.at[0] + (u - self.at[0]) % 1.0)
        n = np.maximum(np.ceil(np.hypot(*np.diff(out, axis=0).T)).astype(int), 1)
        fine = np.concatenate([np.linspace(u[i], u[i + 1], k, endpoint=False) for i, k in enumerate(n)])
        return self._on_line(fine) + by(self.at[0] + (fine - self.at[0]) % 1.0), fine


def _odd_one(more: np.ndarray, fewer: np.ndarray) -> int | None:
    """Which row of ``more`` is not in ``fewer`` (the same rows but one), or None."""
    same = np.isclose(more[:-1], fewer, atol=1e-3).all(1)
    i = len(fewer) if same.all() else int(np.argmin(same))
    return i if np.allclose(np.delete(more, i, axis=0), fewer, atol=1e-3) else None


def split(labels: np.ndarray, cell: int, dapi, pixel_um: float, cfg: dict | None = None,
          mac: np.ndarray | None = None) -> tuple[np.ndarray, int, str]:
    """Split a cell that is two (flag ``large`` or ``2+ macronuclei``). Returns (labels, new cell, how).

    - Two or more MACs in it: every pixel goes to its nearest MAC, so the cut runs midway between them
      (more than two MACs are put in two groups along the cell's length).
    - One MAC that looks like two touching ones (two peaks of its distance map, >= 2 µm apart): the same,
      with the two halves as seeds.
    - Otherwise: cut across the middle of the cell, at right angles to its length.
    """
    from scipy import ndimage as ndi
    from skimage import feature, measure

    me = labels == cell
    if not me.any():
        raise ValueError(f"no cell {cell}")
    mac = macronuclei(dapi, pixel_um, settings(cfg)) if mac is None else mac
    seeds = measure.label(mac & me)
    how = ""
    ys, xs = np.nonzero(me)
    cy, cx = ys.mean(), xs.mean()
    cov = np.cov(np.vstack([ys - cy, xs - cx]))
    w, v = np.linalg.eigh(cov)
    axis = v[:, int(np.argmax(w))]  # (dy, dx) along the cell's length
    if seeds.max() > 2:
        props = measure.regionprops(seeds)
        t = np.array([(p.centroid[0] - cy) * axis[0] + (p.centroid[1] - cx) * axis[1] for p in props])
        order = np.argsort(t)
        cut = int(np.argmax(np.diff(t[order]))) + 1  # largest gap along the length
        two = np.zeros_like(seeds)
        for i, k in enumerate(order):
            two[seeds == props[k].label] = 1 if i < cut else 2
        seeds, how = two, f"{len(props)} MACs, in two groups"
    elif seeds.max() == 2:
        how = "between its 2 MACs"
    else:
        one = seeds > 0
        if one.any():
            dist = ndi.distance_transform_edt(one)
            pk = feature.peak_local_max(dist, min_distance=max(int(1.0 / pixel_um), 2), num_peaks=2,
                                        labels=one.astype(int), exclude_border=False)
            if len(pk) == 2 and np.hypot(*(pk[0] - pk[1])) * pixel_um >= 2.0:
                m = np.zeros(labels.shape, int)
                m[tuple(pk.T)] = [1, 2]
                from skimage.segmentation import watershed

                seeds = watershed(-dist, m, mask=one)
                how = "through its MAC (two touching MACs)"
        if not how:
            side = ((ys - cy) * axis[0] + (xs - cx) * axis[1]) > 0
            out = labels.copy()
            new = int(labels.max()) + 1
            out[ys[side], xs[side]] = new
            return out, new, "across the middle"
    # nearest seed for every pixel of the cell (cut midway between them)
    _, (iy, ix) = ndi.distance_transform_edt(seeds == 0, return_indices=True)
    side = seeds[iy, ix]
    out = labels.copy()
    new = int(labels.max()) + 1
    out[me & (side == 2)] = new
    return out, new, how
