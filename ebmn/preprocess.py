"""Image loading and preprocessing, ported from CNN1EBClassifier.ipynb.

Behaviour matches the notebook so the trained weights see the same inputs.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import tifffile


def dapi_stack(img: np.ndarray, dapi_channel: int) -> np.ndarray:
    """Return the DAPI channel of a TIFF array as (z, y, x) or (y, x).

    ``dapi_channel`` is 1-based like ImageJ. The channel axis is guessed the same way the
    notebook did: the small (<= 4) axis among (Z,C,H,W), (C,Z,H,W) or (Z,H,W,C).
    """
    c = dapi_channel - 1
    if c < 0:
        raise ValueError("dapi_channel is 1-based and must be >= 1")
    if img.ndim > 2:
        squeeze = tuple(i for i, n in enumerate(img.shape[:-2]) if n == 1)
        if squeeze:
            img = np.squeeze(img, axis=squeeze)
    if img.ndim in (2, 3):
        return img
    if img.ndim != 4:
        raise ValueError(f"unsupported image ndim {img.ndim}")
    s = img.shape
    if s[1] <= 4 and s[1] < s[0] and s[1] < s[2]:
        axis = 1
    elif s[0] <= 4 and s[0] < s[1] and s[0] < s[2]:
        axis = 0
    elif s[3] <= 4 and s[3] < s[0] and s[3] < s[1]:
        axis = 3
    elif 4 in (s[1], s[0], s[3]):
        axis = 1 if s[1] == 4 else (0 if s[0] == 4 else 3)
    else:
        raise ValueError(f"cannot find the channel axis in shape {s}")
    if c >= s[axis]:
        raise ValueError(f"DAPI channel {dapi_channel} out of range for {s[axis]} channels")
    return np.take(img, c, axis=axis)


def to_uint8(img: np.ndarray, scaling: str = "legacy") -> np.ndarray:
    """Convert to uint8.

    ``legacy``: what CNN1EBClassifier.ipynb did. uint16 is scaled by 65535, so 12-bit camera
    images (max 4095) end up nearly black (0-15). The original weights expect this.
    ``percentile``: stretch the 0.5-99.9 percentile range to 0-255, so dim and bright stacks
    and 12/16-bit cameras look alike. Models trained with ``ebmn train`` use this.
    """
    if scaling == "percentile":
        lo, hi = np.percentile(img, [0.5, 99.9])
        if hi <= lo:
            return np.zeros(img.shape, dtype=np.uint8)
        return (np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255.0).astype(np.uint8)
    if scaling != "legacy":
        raise ValueError(f"unknown scaling {scaling!r}")
    if img.dtype == np.uint16:
        return (img / 65535.0 * 255.0).astype(np.uint8)
    if np.issubdtype(img.dtype, np.floating) or (img.dtype != np.uint8 and img.max() > 255):
        lo, hi = float(img.min()), float(img.max())
        if hi <= lo:
            return np.zeros(img.shape, dtype=np.uint8)
        return ((img.astype(np.float32) - lo) / (hi - lo + 1e-6) * 255.0).astype(np.uint8)
    return img.astype(np.uint8)


def load_dapi_2d(path: str, dapi_channel: int, z_projection: str | None = "max", target_slice: int | None = None,
                 scaling: str = "legacy"):
    """Load one DAPI plane (or projection) as uint8. Returns (image, slice_index_0_based or -1).

    Only the DAPI channel is read from disk (``ebmn.stack.read_dapi``); TIFF or OME-Zarr.
    """
    from .stack import read_dapi

    stack = read_dapi(path, dapi_channel)
    return dapi_2d(stack[0] if stack.shape[0] == 1 else stack, z_projection, target_slice, scaling)


def dapi_2d(stack: np.ndarray, z_projection: str | None = "max", target_slice: int | None = None,
            scaling: str = "legacy"):
    """Same as load_dapi_2d for a DAPI array already in memory, (z, y, x) or (y, x)."""
    u8 = lambda a: to_uint8(a, scaling)  # noqa: E731
    if stack.ndim == 2:
        return u8(stack), 0
    nz = stack.shape[0]
    if target_slice is not None and 0 <= target_slice < nz:
        return u8(stack[target_slice]), target_slice
    proj = {"max": np.max, "min": np.min}.get(z_projection or "")
    if proj is not None:
        return u8(proj(stack, axis=0)), -1
    if z_projection == "mean":
        return u8(np.mean(stack, axis=0).astype(stack.dtype)), -1
    return u8(stack[nz // 2]), nz // 2


def preprocess(image_8bit: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """DoG or top-hat, then CLAHE, then Gaussian blur. ``cfg`` is the ``preprocess`` section of a config."""
    return preprocess_steps(image_8bit, cfg)[-1][1]


def preprocess_steps(image_8bit: np.ndarray, cfg: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    """Every intermediate image of :func:`preprocess`, as ``[(name, image), ...]``: the input first,
    the final (what the CNN sees) last. Used to show the filters in the app."""
    steps = [("input", image_8bit.copy())]
    if not cfg.get("enabled", True):
        return steps
    out = image_8bit.copy()
    use_dog = cfg.get("dog", {}).get("enabled", False)
    use_tophat = cfg.get("tophat", {}).get("enabled", False) and not use_dog
    if use_dog:
        s1 = float(cfg["dog"]["sigma1"])
        s2 = float(cfg["dog"]["sigma2"])
        k1 = int(max(3, 2 * np.ceil(3 * s1) + 1))
        if s1 >= s2:
            s2 = s1 + 2.0
        k2 = int(max(3, 2 * np.ceil(3 * s2) + 1))
        k1 += 1 - k1 % 2
        k2 += 1 - k2 % 2
        dog = cv2.GaussianBlur(out, (k1, k1), s1).astype(np.float32) - cv2.GaussianBlur(out, (k2, k2), s2).astype(np.float32)
        dog[dog < 0] = 0
        m = dog.max()
        out = (dog / (m + 1e-6) * 255.0).astype(np.uint8) if m > 1e-6 else np.zeros_like(out)
        steps.append(("difference of Gaussians", out))
    elif use_tophat:
        k = int(cfg["tophat"]["se_size"])
        k += 1 - k % 2
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out = cv2.morphologyEx(out, cv2.MORPH_TOPHAT, se)
        lo, hi = out.min(), out.max()
        if hi > lo:
            out = ((out.astype(np.float32) - lo) / (hi - lo) * 255.0).astype(np.uint8)
        elif hi > 0:
            out = np.full_like(out, 255)
        steps.append(("top-hat", out))
    clahe = cfg.get("clahe", {})
    if clahe.get("enabled", False):
        grid = tuple(int(v) for v in clahe.get("tile_grid_size", (8, 8)))
        out = cv2.createCLAHE(clipLimit=float(clahe["clip_limit"]), tileGridSize=grid).apply(out)
        steps.append(("CLAHE", out))
    blur = cfg.get("gaussian", {})
    if blur.get("enabled", False):
        k = int(blur["ksize"])
        k += 1 - k % 2
        out = cv2.GaussianBlur(out, (k, k), float(blur["sigma"]))
        steps.append(("Gaussian blur", out))
    return steps


def extra_filter(image_8bit: np.ndarray, name: str, size: float) -> np.ndarray:
    """Filters for looking only (the CNN does not use them): ``median`` (size = window, px) and
    ``log`` (Laplacian of Gaussian, size = sigma, px; bright round spots of radius ≈ sigma·√2 light up)."""
    if name == "median":
        k = int(size) + 1 - int(size) % 2
        return cv2.medianBlur(image_8bit, max(3, k))
    if name == "log":
        k = int(max(3, 2 * np.ceil(4 * size) + 1)) | 1
        g = cv2.GaussianBlur(image_8bit.astype(np.float32), (k, k), float(size))
        log = -cv2.Laplacian(g, cv2.CV_32F, ksize=3) * float(size) ** 2
        log[log < 0] = 0
        m = log.max()
        return (log / m * 255).astype(np.uint8) if m > 0 else np.zeros_like(image_8bit)
    raise ValueError(f"unknown filter {name!r}")
