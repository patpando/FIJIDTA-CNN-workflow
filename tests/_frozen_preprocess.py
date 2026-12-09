"""Frozen copy of ebmn.preprocess.preprocess before it was split into steps (tests compare against it)."""
import cv2
import numpy as np
from typing import Any

def preprocess_old(image_8bit: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """DoG or top-hat, then CLAHE, then Gaussian blur. ``cfg`` is the ``preprocess`` section of a config."""
    if not cfg.get("enabled", True):
        return image_8bit.copy()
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
    clahe = cfg.get("clahe", {})
    if clahe.get("enabled", False):
        grid = tuple(int(v) for v in clahe.get("tile_grid_size", (8, 8)))
        out = cv2.createCLAHE(clipLimit=float(clahe["clip_limit"]), tileGridSize=grid).apply(out)
    blur = cfg.get("gaussian", {})
    if blur.get("enabled", False):
        k = int(blur["ksize"])
        k += 1 - k % 2
        out = cv2.GaussianBlur(out, (k, k), float(blur["sigma"]))
    return out
