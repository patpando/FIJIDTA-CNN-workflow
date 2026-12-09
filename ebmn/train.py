"""Train the CNN patch classifier from reviewed marks (the human-in-the-loop part).

Training set: a CSV in ``ebmn-points v1`` with two extra columns,
``image_path`` (where the stack is) and ``label`` (1 = EB, 0 = not an EB).
Positives are reviewed EB marks; when FIJIDTAcc has measured them, its refined centre is used
and EBs it rated bad are left out. Negatives are CNN suggestions the reviewer deleted (hard
negatives) plus random background windows chosen during training.

Patches are cut exactly the way inference sees the image: 50x50 windows of the preprocessed
max projection, with the EB near the window centre. (The notebook trained on EB-sized boxes
resized to 50x50 but ran inference on raw 50x50 windows; that mismatch is removed here.)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import io
from .detect_cnn import SimplePatchClassifier, detect_image
from .preprocess import dapi_2d, dapi_stack, preprocess

TRAIN_COLUMNS = ["image_path", "label"]


# --------------------------------------------------------------------------- training table
def training_rows(image_path: str | Path, marks: pd.DataFrame, results: pd.DataFrame | None = None,
                  rejected: pd.DataFrame | None = None, use_bad: bool = False) -> pd.DataFrame:
    """Rows to add to the training set for one reviewed image.

    ``marks``: reviewed EB marks (ebmn points). ``results``: FIJIDTAcc table for these marks, if
    measured: its Center X/Y and Slice replace the marks and Quality B/S are dropped unless
    ``use_bad``. ``rejected``: CNN suggestions the reviewer deleted, used as negatives.
    """
    image_path = str(Path(image_path).resolve())
    name = Path(image_path).name
    if results is not None and not results.empty:
        keep = results if use_bad else results[results["Quality"].astype(str) == "G"]
        pos = pd.DataFrame({
            "image": name, "x": keep["Center X"].astype(float).to_numpy(),
            "y": keep["Center Y"].astype(float).to_numpy(),
            "slice": pd.array(keep["Slice"].astype(float).round().astype(int), dtype="Int64"),
            "channel": marks["channel"].iloc[0] if len(marks) else pd.NA,
            "source": "dta", "confidence": 1.0,
        })
    else:
        pos = marks.copy()
    pos["label"] = 1
    neg = rejected.copy() if rejected is not None and len(rejected) else io.empty_points()
    neg["label"] = 0
    rows = pd.concat([io.validate_points(pos), io.validate_points(neg)], ignore_index=True)
    rows["image_path"] = image_path
    rows["label"] = rows["label"].astype(int)
    return rows


def add_to_training_set(csv: str | Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Append rows for an image to the training CSV, replacing earlier rows for that image."""
    csv = Path(csv)
    table = read_training_set(csv) if csv.exists() else pd.DataFrame()
    if len(table):
        table = table[~table["image_path"].isin(rows["image_path"].unique())]
    table = pd.concat([table, rows], ignore_index=True)
    csv.parent.mkdir(parents=True, exist_ok=True)
    io.validate_points(table).to_csv(csv, index=False)
    return table


def read_training_set(csv: str | Path) -> pd.DataFrame:
    t = pd.read_csv(csv)
    missing = [c for c in TRAIN_COLUMNS if c not in t]
    if missing:
        raise ValueError(f"training set {csv} lacks columns {missing}")
    return io.validate_points(t)


# --------------------------------------------------------------------------- patches
@dataclass
class ImageSamples:
    image: np.ndarray  # preprocessed uint8 2D image, as inference sees it
    pos: np.ndarray    # (n, 2) x, y in numpy pixel coordinates
    neg: np.ndarray    # (m, 2)


def prepare_image(path: str, channel: int, rows: pd.DataFrame, cfg: dict[str, Any]) -> ImageSamples:
    from .stack import read_dapi

    d = cfg["detect"]
    stack = read_dapi(path, channel)
    img, _ = dapi_2d(stack[0] if stack.shape[0] == 1 else stack, d.get("z_projection", "max"),
                     scaling=d.get("scaling", "percentile"))
    img = preprocess(img, cfg["preprocess"])
    xy = lambda r: np.column_stack([r["x"].to_numpy(float) - 0.5, r["y"].to_numpy(float) - 0.5])  # noqa: E731
    return ImageSamples(img, xy(rows[rows["label"] == 1]), xy(rows[rows["label"] == 0]))


def cut(img: np.ndarray, cx: float, cy: float, patch: int) -> np.ndarray | None:
    x0, y0 = int(round(cx - patch / 2)), int(round(cy - patch / 2))
    if x0 < 0 or y0 < 0 or x0 + patch > img.shape[1] or y0 + patch > img.shape[0]:
        return None
    return img[y0:y0 + patch, x0:x0 + patch]


def sample_patches(s: ImageSamples, patch: int, rng: np.random.Generator, jitter: float = 3.0,
                   per_positive: int = 12, negatives_per_positive: int = 6, min_neg_dist: float | None = None):
    """Positives: windows centred within ``jitter`` px of each EB. Negatives: deleted suggestions
    (jittered) plus background windows at least ``min_neg_dist`` px from every EB, half of them on
    bright structures (nuclei, debris) because those are the hard cases."""
    min_neg_dist = min_neg_dist or patch / 2
    X, y = [], []
    for cx, cy in s.pos:
        for _ in range(per_positive):
            p = cut(s.image, cx + rng.uniform(-jitter, jitter), cy + rng.uniform(-jitter, jitter), patch)
            if p is not None:
                X.append(p), y.append(1)
    for cx, cy in s.neg:
        for _ in range(per_positive // 4):
            p = cut(s.image, cx + rng.uniform(-jitter, jitter), cy + rng.uniform(-jitter, jitter), patch)
            if p is not None:
                X.append(p), y.append(0)
    want = max(negatives_per_positive * max(len(s.pos), 1) * per_positive // 2, 50)
    h, w = s.image.shape
    bright = np.argwhere(s.image > np.percentile(s.image, 95))
    tries = 0
    got = 0
    while got < want and tries < want * 20:
        tries += 1
        if got % 2 and len(bright):
            yy, xx = bright[rng.integers(len(bright))]
        else:
            yy, xx = rng.uniform(patch / 2, h - patch / 2), rng.uniform(patch / 2, w - patch / 2)
        if len(s.pos) and np.min(np.hypot(s.pos[:, 0] - xx, s.pos[:, 1] - yy)) < min_neg_dist:
            continue
        p = cut(s.image, xx, yy, patch)
        if p is not None:
            X.append(p), y.append(0)
            got += 1
    return np.stack(X) if X else np.empty((0, patch, patch), np.uint8), np.array(y, dtype=np.int64)


def augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Random 90-degree rotations, flips and a mild brightness/contrast change (x in [-1, 1])."""
    k = int(rng.integers(4))
    x = torch.rot90(x, k, dims=(2, 3))
    if rng.random() < 0.5:
        x = torch.flip(x, dims=(3,))
    gain = float(rng.uniform(0.85, 1.15))
    bias = float(rng.uniform(-0.1, 0.1))
    return (x * gain + bias).clamp(-1, 1)


def to_tensor(patches: np.ndarray) -> torch.Tensor:
    return (torch.from_numpy(patches).float().unsqueeze(1) / 255.0 - 0.5) / 0.5


# --------------------------------------------------------------------------- training
def train(table: pd.DataFrame, cfg: dict[str, Any], out: str | Path, epochs: int = 30, lr: float = 1e-3,
          batch_size: int = 64, seed: int = 0, val_images: list[str] | None = None, device: str = "cpu",
          log=print, progress=None) -> dict[str, Any]:
    """Train a new CNN on the training table and save it (with its settings) to ``out``.

    Patches are re-sampled every epoch. ``val_images`` (image names) are held out to measure
    detection recall; by default the last image is held out when there are 3 or more.
    """
    cfg = copy.deepcopy(cfg)
    cfg["detect"].setdefault("scaling", "percentile")
    patch = int(cfg["detect"]["patch_size"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    names = list(dict.fromkeys(table["image"]))
    if val_images is None:
        val_images = names[-1:] if len(names) >= 3 else []
    channel_of = lambda r: int(r["channel"].dropna().iloc[0]) if r["channel"].notna().any() else int(cfg["image"]["dapi_channel"])  # noqa: E731
    images = {}
    for path, rows in table.groupby("image_path", sort=False):
        images[Path(path).name] = prepare_image(path, channel_of(rows), rows, cfg)
    train_imgs = [images[n] for n in names if n not in val_images]
    if not train_imgs or not any(len(s.pos) for s in train_imgs):
        raise ValueError("need at least one training image with EB marks")

    model = SimplePatchClassifier(patch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    for epoch in range(epochs):
        X, y = zip(*(sample_patches(s, patch, rng) for s in train_imgs))
        X, y = to_tensor(np.concatenate(X)), torch.from_numpy(np.concatenate(y))
        n_pos = int(y.sum())
        weight = torch.tensor([1.0, max((len(y) - n_pos) / max(n_pos, 1), 1.0)], device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        model.train()
        order = torch.randperm(len(y))
        total = 0.0
        for i in range(0, len(y), batch_size):
            idx = order[i:i + batch_size]
            xb = augment(X[idx], rng).to(device)
            loss = loss_fn(model(xb), y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        history.append({"epoch": epoch + 1, "loss": total / len(y), "patches": len(y), "positives": n_pos})
        log(f"epoch {epoch + 1}/{epochs}  loss {total / len(y):.4f}  ({len(y)} patches, {n_pos} EB)")
        if progress is not None:
            progress(epoch + 1, epochs)  # may raise jobs.Cancelled: nothing is saved then

    model.eval()
    settings = {"preprocess": cfg["preprocess"], "detect": {k: cfg["detect"][k] for k in ("patch_size", "z_projection", "scaling")},
                "image": cfg["image"], "trained_on": [n for n in names if n not in val_images], "val_images": val_images}
    metrics = {}
    for n in val_images:
        metrics[n] = evaluate(model, images[n], cfg, device)
        log(f"held-out {n}: {metrics[n]}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "patch_size": patch,
                "config": {"CNN_PATCH_SIZE": patch, "NUM_CLASSES": 2},
                "ebmn": settings, "history": history, "val_metrics": metrics}, out)
    model.ebmn_settings = settings
    log(f"saved {out}")
    return {"model": model, "history": history, "val_metrics": metrics, "path": out}


def evaluate(model: nn.Module, s: ImageSamples, cfg: dict[str, Any], device: str = "cpu",
             match_px: float = 15.0) -> dict[str, float]:
    """Detection recall/precision on one image: a mark counts as found if a detection is within
    ``match_px`` of it."""
    found = detect_image(model, s.image, cfg, device)
    det = found[["x", "y"]].to_numpy(float) - 0.5 if len(found) else np.empty((0, 2))
    if len(s.pos) == 0:
        return {"marks": 0, "found": 0, "detections": len(det), "recall": float("nan"), "precision": float("nan")}
    if len(det) == 0:
        return {"marks": len(s.pos), "found": 0, "detections": 0, "recall": 0.0, "precision": float("nan")}
    dist = np.hypot(s.pos[:, None, 0] - det[None, :, 0], s.pos[:, None, 1] - det[None, :, 1])
    hit_marks = int((dist.min(1) <= match_px).sum())
    true_dets = int((dist.min(0) <= match_px).sum())
    return {"marks": len(s.pos), "found": hit_marks, "detections": len(det),
            "recall": hit_marks / len(s.pos), "precision": true_dets / len(det)}
