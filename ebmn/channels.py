"""Channels beside the measured one: roles, colors and autofluorescence subtraction.

Everything here is for *looking*. FIJIDTAcc and the CNN always get the raw DAPI channel; a
subtracted channel is an extra layer or picture, never written over the data.
"""

from __future__ import annotations

import re

import numpy as np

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


def subtraction_factor(signal, auto) -> float:
    """How much of the autofluorescence channel is in ``signal``: the slope of signal against
    autofluorescence (both minus their background, the 1st percentile), fitted on the pixels below the
    signal's 95th percentile so the real stain, which is small and bright, hardly counts."""
    s = np.asarray(signal, dtype=np.float64).ravel()
    a = np.asarray(auto, dtype=np.float64).ravel()
    s = s - _bg(s)
    a = a - _bg(a)
    keep = s < np.percentile(s, 95)
    den = float(a[keep] @ a[keep])
    return max(float(a[keep] @ s[keep]) / den, 0.0) if den > 0 else 0.0


def subtract(signal, auto, factor: float, auto_background: float):
    """signal − factor × (autofluorescence − its background), clipped at 0, as float32.
    Works on numpy and dask arrays alike (big stacks stay lazy)."""
    out = signal.astype("float32") - np.float32(factor) * (auto.astype("float32") - np.float32(auto_background))
    return out.clip(0, None)


def plan_subtraction(signal_plane, auto_plane) -> tuple[float, float]:
    """(factor, autofluorescence background) estimated on one slice."""
    return subtraction_factor(signal_plane, auto_plane), _bg(np.asarray(auto_plane, dtype=np.float64))
