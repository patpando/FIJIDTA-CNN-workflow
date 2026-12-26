"""CNN1 patch classifier: sliding-window EB detection, ported from CNN1EBClassifier.ipynb.

Weights are not stored in git. Point ``detect.weights`` in the config at a local .pth file
(a bare state_dict or a checkpoint with ``model_state_dict``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import io
from .preprocess import dapi_2d, preprocess


CPU_BATCH = 64  # windows at a time without a GPU: they stay in the processor's cache, so bigger batches are slower


class SimplePatchClassifier(nn.Module):
    """Same layer layout as the notebook, so saved state_dicts load unchanged."""

    def __init__(self, patch_size: int = 50, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(16), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
        )
        if patch_size // 8 >= 8:
            self.features.add_module("conv4", nn.Conv2d(64, 128, 3, padding=1))
            self.features.add_module("relu4", nn.ReLU())
            self.features.add_module("bn4", nn.BatchNorm2d(128))
            self.features.add_module("pool4", nn.MaxPool2d(2))
        with torch.no_grad():
            n = self.features(torch.zeros(1, 1, patch_size, patch_size)).view(1, -1).size(1)
        self.classifier = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def load_model(weights: str | Path, patch_size: int = 50, num_classes: int = 2, device: str = "cpu") -> nn.Module:
    """Load a .pth. Models from ``ebmn train`` carry the settings they were trained with in
    ``model.ebmn_settings`` (see ``settings_for``); older weights have none."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    settings = ckpt.get("ebmn") if isinstance(ckpt, dict) else None
    if settings:
        patch_size = int(settings["detect"]["patch_size"])
    model = SimplePatchClassifier(patch_size, num_classes)
    model.load_state_dict(state)
    model.ebmn_settings = settings
    # channels_last: over twice as fast on a processor. Scores differ by at most 1e-7, no more than between a
    # computer with 1 core and one with 4
    return model.to(device, memory_format=torch.channels_last).eval()


def settings_for(model: nn.Module, cfg: dict[str, Any]) -> dict[str, Any]:
    """The config to run ``model`` with: the image/preprocess/detect settings it was trained with,
    if it carries them, so inference always matches training. Thresholds stay as in ``cfg``."""
    s = getattr(model, "ebmn_settings", None)
    if not s:
        return cfg
    detect = {**cfg["detect"], **{k: s["detect"][k] for k in ("patch_size", "z_projection", "scaling") if k in s["detect"]}}
    return {**cfg, "preprocess": s["preprocess"], "detect": detect}


def sliding_windows(img: np.ndarray, patch: int, stride: int):
    """Every ``patch`` x ``patch`` window (n, patch, patch), row by row, and their top-left corners (x, y)."""
    h, w = img.shape
    if h < patch or w < patch:
        return np.empty((0, patch, patch), img.dtype), []
    coords = [(x, y) for y in range(0, h - patch + 1, stride) for x in range(0, w - patch + 1, stride)]
    windows = np.lib.stride_tricks.sliding_window_view(img, (patch, patch))[::stride, ::stride]
    return windows.reshape(-1, patch, patch), coords


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS with the notebook's +1 pixel box convention."""
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


@torch.inference_mode()
def window_scores(model: nn.Module, image_2d: np.ndarray, cfg: dict[str, Any], device: str = "cpu",
                  progress=None) -> tuple[np.ndarray, np.ndarray]:
    """EB score of every sliding window: (top-left corners (n, 2), scores (n,)). Thresholds are not
    applied, so ``ebmn tune`` can try many thresholds on one pass of the network."""
    d = cfg["detect"]
    patch, stride = int(d["patch_size"]), int(d["stride"])
    patches, coords = sliding_windows(image_2d, patch, stride)
    if not coords:
        return np.empty((0, 2), np.float32), np.empty(0, np.float32)
    n, scores = len(patches), []
    bs = int(d.get("batch_size", 64))
    if device == "cpu":
        bs = min(bs, CPU_BATCH)
    for i in range(0, n, bs):
        # ToTensor + Normalize(0.5, 0.5) from the notebook
        t = (torch.from_numpy(patches[i:i + bs]).to(device).float().unsqueeze(1) / 255.0 - 0.5) / 0.5
        t = t.contiguous(memory_format=torch.channels_last)
        scores.append(torch.softmax(model(t), dim=1)[:, 1].cpu().numpy())
        if progress is not None:
            progress(min(i + bs, n), n)
    return np.array(coords, dtype=np.float32), np.concatenate(scores)


def select_detections(coords: np.ndarray, scores: np.ndarray, patch: int, threshold: float,
                      nms_iou: float) -> pd.DataFrame:
    """Windows scoring above ``threshold``, then NMS: the detections table of :func:`detect_image`."""
    cols = ["x", "y", "confidence", "patch_x_start", "patch_y_start"]
    sel = np.where(scores > float(threshold))[0]
    if sel.size == 0:
        return pd.DataFrame(columns=cols)
    xy = coords[sel]
    boxes = np.column_stack([xy, xy + patch])
    keep = nms(boxes, scores[sel], float(nms_iou))
    xy, sc = xy[keep], scores[sel][keep]
    return pd.DataFrame(
        {"x": xy[:, 0] + patch / 2.0, "y": xy[:, 1] + patch / 2.0, "confidence": sc,
         "patch_x_start": xy[:, 0], "patch_y_start": xy[:, 1]}
    )


def detect_image(model: nn.Module, image_2d: np.ndarray, cfg: dict[str, Any], device: str = "cpu",
                 progress=None) -> pd.DataFrame:
    """Run the classifier over one preprocessed uint8 image. Returns centres and scores.

    ``progress(done, total)`` is called after each batch of windows (see :mod:`ebmn.jobs`).
    """
    d = cfg["detect"]
    coords, scores = window_scores(model, image_2d, cfg, device, progress)
    return select_detections(coords, scores, int(d["patch_size"]), float(d["threshold"]), float(d["nms_iou"]))


def detect_folder(image_dir: str | Path, cfg: dict[str, Any], weights: str | Path | None = None,
                  device: str = "cpu", fill_slices: bool = True) -> pd.DataFrame:
    """Detect EBs/MN in every TIFF / OME-Zarr in a folder (and its subfolders) -> ``ebmn-points v1``.

    ``image_dir`` may also be a list of image paths. Only the DAPI channel is read.
    """
    from .stack import list_images, read_dapi

    d = cfg["detect"]
    model = load_model(weights or d["weights"], int(d["patch_size"]), int(d.get("num_classes", 2)), device)
    cfg = settings_for(model, cfg)
    d = cfg["detect"]
    channel = int(cfg["image"]["dapi_channel"])
    frames = []
    paths = [Path(p) for p in image_dir] if isinstance(image_dir, (list, tuple)) else list_images(image_dir)
    for path in paths:
        stack = read_dapi(path, channel)
        img2d, _ = dapi_2d(stack[0] if stack.shape[0] == 1 else stack, d.get("z_projection", "max"),
                           scaling=d.get("scaling", "legacy"))
        found = detect_image(model, preprocess(img2d, cfg["preprocess"]), cfg, device)
        pts = pd.DataFrame({
            "image": path.name, "x": found["x"], "y": found["y"],
            "slice": pd.Series([pd.NA] * len(found), dtype="Int64"),
            "channel": channel, "source": "cnn", "confidence": found["confidence"],
            "patch_x_start": found["patch_x_start"], "patch_y_start": found["patch_y_start"],
        })
        if fill_slices and len(pts):
            if stack.shape[0] > 1:
                pts = io.fill_brightest_slice(pts, stack)
            else:
                pts["slice"] = 1
        frames.append(pts)
    if not frames:
        return io.empty_points()
    return io.validate_points(pd.concat(frames, ignore_index=True))
