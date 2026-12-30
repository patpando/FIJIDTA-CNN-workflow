"""Channels beside the measured one: roles, colors and autofluorescence subtraction.

Everything here is for *looking*. FIJIDTAcc and the CNN always get the raw DAPI channel; a
subtracted channel is an extra layer or picture, never written over the data.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import ndimage as ndi

# Colors a colorblind reader can still tell apart next to a cyan DAPI (Jambor et al. 2021, PLoS Biol:
# cyan and magenta are the safest pair; avoid relying on red vs green).
DAPI_COLOR = "cyan"
TRANSMITTED_COLOR = "gray"
SAFE_WITH_CYAN = ("red", "magenta", "yellow")
FALLBACK = ["magenta", "yellow", "red", "green"]


def is_transmitted(name: str) -> bool:
    """DIC, brightfield and phase contrast are transmitted light, not fluorescence: shown in black and
    white, underneath, and never added into the fluorescence."""
    return bool(re.search(r"\b(dic|bf|bright ?field|phase|transmitted|trans)\b", (name or "").lower()))


def dic_channel(names: dict, n_channels: int, dapi: int) -> int | None:
    """The transmitted-light channel: the one named so, else channel 1 of 3 or more if it has no name and
    is not DAPI (the Lee lab's order); None if there is none."""
    names = {int(k): str(v) for k, v in (names or {}).items() if v}
    named = [c for c in range(1, n_channels + 1) if c != dapi and is_transmitted(names.get(c, ""))]
    if named:
        return named[0]
    return 1 if n_channels >= 3 and dapi != 1 and 1 not in names else None


def is_autofluorescence(name: str) -> bool:
    return bool(re.search(r"auto ?fl", (name or "").lower()))


def default_colors(n_channels: int, dapi: int, names: dict[int, str], file_colors: list) -> dict[int, str]:
    """A color for every channel: DAPI cyan, DIC gray, the others the file's color when it reads well
    next to cyan (red, magenta, yellow), else the next unused of magenta, yellow, red, green."""
    out: dict[int, str] = {}
    used = {DAPI_COLOR}
    for c in range(1, n_channels + 1):
        if c == dapi:
            out[c] = DAPI_COLOR
        elif is_transmitted(names.get(c, "")):
            out[c] = TRANSMITTED_COLOR
    for c in range(1, n_channels + 1):
        if c in out:
            continue
        fc = file_colors[c - 1] if c - 1 < len(file_colors) else None
        color = fc if fc in SAFE_WITH_CYAN and fc not in used else next((k for k in FALLBACK if k not in used), "gray")
        out[c] = color
        used.add(color)
    return out


def _bg(a: np.ndarray) -> float:
    return float(np.percentile(a, 1))


def _cells_and_slide(auto: np.ndarray, dapi: np.ndarray | None):
    """(cell pixels without the MACs, empty slide) of one slice, found on the autofluorescence itself; None when
    the glow doesn't stand out from the slide or too little of either is in view."""
    from skimage.filters import threshold_otsu as otsu

    def split(a):  # Otsu on the smoothed log image, so dim cells count too
        g = np.log(np.maximum(ndi.gaussian_filter(a, 4), 1.0))
        return g > otsu(g)

    found = split(auto)
    cells = ndi.binary_erosion(found, iterations=4)
    slide = ~ndi.binary_dilation(found, iterations=12)
    if dapi is not None:
        d = ndi.gaussian_filter(dapi, 2)
        cells &= ~ndi.binary_dilation(ndi.binary_opening(d > otsu(d), iterations=4), iterations=8)
    if min(cells.sum(), slide.sum()) < max(200, 0.005 * auto.size):
        return None
    level = np.median(auto[slide])
    noise = 1.4826 * np.median(np.abs(auto[slide] - level))
    return (cells, slide) if np.median(auto[cells]) - level > 0.5 * noise else None


def _slope(s: np.ndarray, a: np.ndarray) -> float:
    """Without cells to go by: the slope of signal against autofluorescence (both minus their 1st percentile) over
    all pixels below the signal's 95th percentile. Too low when much of the image is empty slide."""
    s, a = s.ravel() - _bg(s), a.ravel() - _bg(a)
    keep = s < np.percentile(s, 95)
    den = float(a[keep] @ a[keep])
    return max(float(a[keep] @ s[keep]) / den, 0.0) if den > 0 else 0.0


def subtract(signal, auto, factor: float, auto_background: float):
    """signal − factor × (autofluorescence − its background), clipped at 0, as float32.
    Works on numpy and dask arrays alike (big stacks stay lazy)."""
    out = signal.astype("float32") - np.float32(factor) * (auto.astype("float32") - np.float32(auto_background))
    return out.clip(0, None)


def plan_subtraction(signal_plane, auto_plane, dapi_plane=None) -> tuple[float, float]:
    """(factor, autofluorescence background) estimated on one slice.

    The factor is how much brighter the cells are than the empty slide in ``signal``, divided by the same for the
    autofluorescence channel. Medians are used, so a stain in less than half of the cells' area hardly counts; a
    stain that fills the cells would be taken for glow, and then the user has to set the factor. With ``dapi_plane``
    the MACs are left out, as they can show in either channel. The background is the empty slide's level."""
    s, a = np.asarray(signal_plane, dtype=np.float64), np.asarray(auto_plane, dtype=np.float64)
    masks = _cells_and_slide(a, None if dapi_plane is None else np.asarray(dapi_plane, dtype=np.float64))
    if masks is None:
        return _slope(s, a), _bg(a)
    cells, slide = masks
    level = float(np.median(a[slide]))
    glow = float(np.median(s[cells]) - np.median(s[slide]))
    return max(glow / (float(np.median(a[cells])) - level), 0.0), level
