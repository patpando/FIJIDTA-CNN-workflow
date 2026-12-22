"""ID models: small U-Nets that outline one kind of object each (cells first; see :mod:`ebmn.masks`).

How the cell model works:

- **Input**: four pictures at 0.5 µm per pixel (:func:`ebmn.masks.model_input`): two from DIC, where the
  cell's edge shows best, and two from DAPI (faint cytoplasm, nuclei). In training DIC is sometimes blanked
  out, so the model also copes with an image that has none.
- **Network**: a U-Net (4 levels, 16 to 128 filters, about half a million weights). For every pixel it
  gives two numbers: is this a cell, and how central is it in its cell (0 at the edge, 1 in the middle).
- **From pixels to cells**: the central parts are separate even when two cells touch, so each one starts a
  cell, and a watershed grows them to the edge of the cell area (:func:`to_labels`).
- **Training** (:func:`train`): random 96 µm windows of the training images, turned, flipped and made
  lighter or darker. With 5 or more training images, one in five is kept back to choose the best round.
- **Test** (:func:`test`): on the images set aside, against your outlines. A cell is found if it overlaps
  yours by at least half (intersection over union 0.5). The automatic outlines are scored the same way,
  so you see whether the model is better, and every look at the test images is written to ``test_log.csv``.

A trained model is used by :func:`ebmn.cells.find_cells` with ``outline: model``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import masks

CORE = 0.5       # "how central" above this starts a cell
IOU_FOUND = 0.5
NO_DIC = 0.15    # share of training windows shown without DIC
WINDOW = 192      # training window (pixels): several cells across


class UNet(nn.Module):
    def __init__(self, inputs: int = len(masks.INPUTS), outputs: int = 2, width: int = 16, levels: int = 4):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                                 nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

        w = [width * 2**i for i in range(levels)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([inputs] + w[:-1], w))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(w[:0:-1], w[-2::-1]))
        self.last = nn.Conv2d(width, outputs, 1)
        self.shrink = 2 ** (levels - 1)

    def forward(self, x):
        kept = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            kept.append(x)
        for b, side in zip(self.up, kept[-2::-1]):
            x = b(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), side], 1))
        return self.last(x)


# --------------------------------------------------------------------------------- pixels <-> cells
def centrality(labels: np.ndarray) -> np.ndarray:
    """For each pixel, its distance to the edge of its cell divided by the cell's largest (0 outside)."""
    from scipy import ndimage as ndi

    out = np.zeros(labels.shape, np.float32)
    for k, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        # one pixel of margin, except at the image edge: a cell cut there goes on outside
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        me = labels[sl] == k
        d = ndi.distance_transform_edt(me) if not me.all() else np.ones(me.shape)
        out[sl][me] = (d / d.max())[me]
    return out


def to_labels(inside: np.ndarray, centre: np.ndarray, um_per_px: float, min_um2: float) -> np.ndarray:
    """Cells from the network's two maps: each central part starts one cell."""
    from scipy import ndimage as ndi
    from skimage import measure, segmentation

    from .cells import _remove_small

    fg = ndi.binary_fill_holes(inside > 0.5)
    fg = _remove_small(fg, int(min_um2 / um_per_px**2))
    centre = ndi.gaussian_filter(centre, 1.0)
    seeds = measure.label(_remove_small(fg & (centre > CORE), int(5.0 / um_per_px**2)))
    pieces = measure.label(fg)
    bare = np.setdiff1d(np.unique(pieces), np.unique(pieces[seeds > 0]))  # areas with no clear centre: one cell
    for p in bare[bare > 0]:
        seeds[pieces == p] = seeds.max() + 1
    lab = segmentation.watershed(-centre, seeds, mask=fg)
    size = np.bincount(lab.ravel())
    lab[size[lab] * um_per_px**2 < min_um2] = 0
    return masks.whole(segmentation.relabel_sequential(lab)[0].astype(np.int32))


@torch.no_grad()
def maps(model: UNet, img: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """The network's two maps for one uint8 input (channels x Y x X)."""
    model.eval()
    x = torch.from_numpy(img)[None].float().to(device) / 255
    h, w = x.shape[-2:]
    pad = [-n % model.shrink for n in (w, h)]
    y = model(F.pad(x, (0, pad[0], 0, pad[1]), mode="replicate"))[0, :, :h, :w].cpu()
    return torch.sigmoid(y[0]).numpy(), y[1].clamp(0, 1).numpy()


# --------------------------------------------------------------------------------- scoring
def compare_labels(found: np.ndarray, truth: np.ndarray, marks_yx: np.ndarray | None = None) -> dict:
    """``found`` cells against ``truth``: counts to add up over images (see :func:`rates`)."""
    nt, nf = int(truth.max()), int(found.max())
    both = np.bincount((truth.astype(np.int64) * (nf + 1) + found).ravel(), minlength=(nt + 1) * (nf + 1)).reshape(nt + 1, nf + 1)
    at, af = both.sum(1), both.sum(0)
    iou = both[1:, 1:] / np.maximum(at[1:, None] + af[None, 1:] - both[1:, 1:], 1)
    hit_t, hit_f = np.nonzero(iou > IOU_FOUND)  # above one half, a cell can match only one other
    of_t = both[1:, 1:] / np.maximum(at[1:, None], 1)
    of_f = both[1:, 1:] / np.maximum(af[None, 1:], 1)
    out = {"cells": int((at[1:] > 0).sum()), "outlined": int((af[1:] > 0).sum()), "found": len(hit_t),
           "iou_sum": float(iou[hit_t, hit_f].sum()),
           "area_error_sum": float((np.abs(af[1:][hit_f] - at[1:][hit_t]) / at[1:][hit_t]).sum()),
           "merged": int(((of_t > 0.5).sum(0) > 1).sum()), "split": int(((of_f > 0.5).sum(1) > 1).sum()),
           "ebs": 0, "ebs_right": 0}
    if marks_yx is not None and len(marks_yx):
        pair = dict(zip(hit_t + 1, hit_f + 1))
        y, x = (np.clip(marks_yx[:, i].astype(int), 0, truth.shape[i] - 1) for i in (0, 1))
        inside = truth[y, x] > 0
        out["ebs"] = int(inside.sum())
        out["ebs_right"] = int(sum(pair.get(t) == f for t, f in zip(truth[y, x][inside], found[y, x][inside])))
    return out


def rates(t: pd.DataFrame) -> dict:
    s = t.sum(numeric_only=True)
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return {"images": len(t), "cells": int(s["cells"]), "found": div(s["found"], s["cells"]),
            "correct": div(s["found"], s["outlined"]), "f1": div(2 * s["found"], s["cells"] + s["outlined"]),
            "overlap": div(s["iou_sum"], s["found"]), "area_error": div(s["area_error_sum"], s["found"]),
            "merged": int(s["merged"]), "split": int(s["split"]), "ebs": int(s["ebs"]),
            "ebs_right_cell": div(s["ebs_right"], s["ebs"])}


# --------------------------------------------------------------------------------- training
def _windows(pairs: list[dict], size: int, n: int, rng: np.random.Generator):
    X, Y = [], []
    k = len(masks.INPUTS)
    for _ in range(n):
        p = pairs[rng.integers(len(pairs))]
        both = np.concatenate([p["image"].astype(np.float32) / 255, p["maps"]])
        short = [max(size - s, 0) for s in both.shape[1:]]
        if any(short):
            both = np.pad(both, ((0, 0), (0, short[0]), (0, short[1])))
        y, x = (int(rng.integers(s - size + 1)) for s in both.shape[1:])
        w = np.rot90(both[:, y:y + size, x:x + size], int(rng.integers(4)), axes=(1, 2))
        w = w[:, :, ::-1].copy() if rng.random() < 0.5 else w.copy()
        for c in range(k):  # lighter, darker, flatter, noisier: other days and stainings
            w[c] = np.clip(w[c], 0, 1) ** rng.uniform(0.7, 1.4) * rng.uniform(0.75, 1.25) + rng.uniform(-0.08, 0.08)
        w[:k] += rng.normal(0, rng.uniform(0, 0.04), w[:k].shape)
        if rng.random() < NO_DIC:
            w[:2] = 0
        X.append(np.clip(w[:k], 0, 1)), Y.append(w[k:])
    return torch.from_numpy(np.stack(X)).float(), torch.from_numpy(np.stack(Y)).float()


def _loss(out: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    p, inside, centre = torch.sigmoid(out[:, 0]), want[:, 0], want[:, 1]
    dice = 1 - (2 * (p * inside).sum() + 1) / (p.sum() + inside.sum() + 1)
    return F.binary_cross_entropy_with_logits(out[:, 0], inside) + dice + 4 * F.mse_loss(out[:, 1], centre)


def _load(ws, idx: pd.DataFrame, name: str) -> list[dict]:
    pairs = []
    for r in idx.itertuples():
        p = masks.load_pair(ws, r.image_id, name)
        p.update(image_id=r.image_id, maps=np.stack([(p["labels"] > 0).astype(np.float32), centrality(p["labels"])]))
        pairs.append(p)
    return pairs


def train(ws, cfg: dict, name: str = "cell", rounds: int = 40, steps: int = 25, seed: int = 0, out: str | Path | None = None,
          unchecked: bool = False, device: str | None = None, log=print, progress=lambda i, n: None) -> Path:
    """Train a model on the exported training images (never the test images) and save it in the workspace's
    ``models`` folder with a card. ``rounds`` of ``steps`` batches of 8 windows."""
    from .cells import settings

    t = masks.target(name)
    idx = masks.index(ws, name)
    idx = idx[(idx["set"] == "train") & (idx["checked"] | unchecked)]
    if idx.empty:
        raise ValueError("no finished training images: fix the outlines, tick the images as finished, then `ebmn model export`")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order = rng.permutation(len(idx))
    n_val = len(idx) // 5
    kept, used = idx.iloc[order[:n_val]], idx.iloc[order[n_val:]]
    fit, val = _load(ws, used, name), _load(ws, kept, name)
    min_um2 = float(settings(cfg)["cell_min_um2"])
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=rounds * steps)
    best, best_state, history = -1.0, None, []
    for k in range(rounds):
        progress(k, rounds)  # may raise jobs.Cancelled: nothing is saved then
        model.train()
        total = 0.0
        for _ in range(steps):
            x, y = _windows(fit, WINDOW, 8, rng)
            loss = _loss(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach())
        row = {"round": k + 1, "loss": round(total / steps, 4)}
        if val and (k + 1) % 5 == 0 or val and k + 1 == rounds:
            s = rates(pd.DataFrame([compare_labels(to_labels(*maps(model, p["image"], device), t.um_per_px, min_um2), p["labels"])
                                    for p in val]))
            row["f1"] = round(s["f1"], 3)
            score = s["f1"] * s["overlap"] if s["found"] else 0.0
            if score > best:
                best, best_state = score, copy.deepcopy(model.state_dict())
        history.append(row)
        log("  ".join(f"{a} {b}" for a, b in row.items()))
    progress(rounds, rounds)
    if best_state is not None:
        model.load_state_dict(best_state)
    out = Path(out) if out else ws.new_model_path(f"{t.name}_unet")
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {"object": t.name, "um_per_px": t.um_per_px, "min_um2": min_um2, "inputs": list(masks.INPUTS),
            "cells_settings": {k: settings(cfg)[k] for k in ("smooth_um", "background_um")},
            "trained_on": list(used["image_id"]), "best_round_chosen_on": list(kept["image_id"]),
            "strains": sorted(set(idx["strain"])), "dates": sorted({d for d in idx["date"] if d}),
            "cells": int(idx["cells"].astype(int).sum()), "only_finished_images": bool(idx["checked"].all()), "seed": seed}
    torch.save({"model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "ebmn_idmodel": info}, out)
    ws.write_model_card(out, {**info, "history": history})
    return out


def load(weights: str | Path, device: str = "cpu") -> tuple[UNet, dict]:
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    if "ebmn_idmodel" not in ck:
        raise ValueError(f"{Path(weights).name} is not a cell model made by `ebmn model train`")
    model = UNet()
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), ck["ebmn_idmodel"]


def find(dapi, pixel_um: float, weights: str | Path, dic=None, device: str = "cpu") -> np.ndarray:
    """Outline the cells of one image (``dic``: its DIC stack, if any) with a trained model: a label image as big as the image."""
    import cv2
    from scipy import ndimage as ndi

    model, info = load(weights, device)
    img = masks.model_input(dapi, pixel_um, info["um_per_px"], info["cells_settings"], dic)
    inside, centre = maps(model, img, device)
    small = to_labels(inside, centre, info["um_per_px"], info["min_um2"])
    shape = tuple(dapi.shape[-2:])
    # smooth edges at full size: only the rim (1 small pixel each way) is decided on the enlarged map
    _, near = ndi.distance_transform_edt(small == 0, return_indices=True)
    nearest_cell = masks.resize_labels(small[tuple(near)], shape)
    maybe = masks.resize_labels(ndi.maximum_filter(small, 3) > 0, shape)
    surely = masks.resize_labels(ndi.minimum_filter(small, 3) > 0, shape)
    fg = cv2.resize(inside, shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
    return masks.whole(np.where(surely | (fg & maybe), nearest_cell, 0).astype(np.int32))


# --------------------------------------------------------------------------------- the test images
def test(ws, weights: str | Path, name: str = "cell", unchecked: bool = False, by: str = "") -> tuple[pd.DataFrame, str, Path]:
    """Score a model, and the automatic outlines, on the test images. Returns (per image table, report text,
    folder with ``report.md``, ``per_image.csv`` and a picture of each image)."""
    t = masks.target(name)
    model, info = load(weights)
    idx = masks.index(ws, name)
    idx = idx[(idx["set"] == "test") & (idx["checked"] | unchecked)]
    if idx.empty:
        raise ValueError("no finished test images: fix the outlines of the images marked 'test', then `ebmn model export`")
    seen = set(info["trained_on"] + info["best_round_chosen_on"]) & set(idx["image_id"])
    if seen:
        raise ValueError(f"the model was trained on test image(s) {', '.join(sorted(seen))}")
    out = masks.folder(ws, name) / f"test_{Path(weights).stem}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in idx.itertuples():
        p = masks.load_pair(ws, r.image_id, name)
        found = to_labels(*maps(model, p["image"]), t.um_per_px, info["min_um2"])
        f = Path(ws.root) / "images" / r.image_id / "marks.csv"
        m = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["x", "y"])
        yx = m[["y", "x"]].to_numpy(float) * float(r.pixel_um) / t.um_per_px
        for how, lab in (("model", found), ("automatic", p["auto"])):
            rows.append({"image_id": r.image_id, "strain": r.strain, "date": r.date, "outlines": how,
                         **compare_labels(lab, p["labels"], yx)})
        _test_picture(p, found, out / f"{masks.stem(r.image_id)}.png", t.um_per_px)
    table = pd.DataFrame(rows)
    table.to_csv(out / "per_image.csv", index=False)
    log = masks.folder(ws, name) / "test_log.csv"
    s = {how: rates(g) for how, g in table.groupby("outlines")}
    line = pd.DataFrame([{"time": masks._now(), "by": by, "model": Path(weights).name, **s["model"]}])
    line.to_csv(log, mode="a", header=not log.exists(), index=False)
    looks = len(pd.read_csv(log))
    text = _report(s, table, Path(weights).name, looks, bool(idx["checked"].all() and info["only_finished_images"]))
    (out / "report.md").write_text(text, encoding="utf-8")
    return table, text, out


def _report(s: dict, table: pd.DataFrame, model: str, looks: int, checked: bool) -> str:
    pct = lambda v: "–" if v != v else f"{100 * v:.0f}%"  # noqa: E731
    rows = [("Your cells it found", "found", pct), ("Its cells that are right", "correct", pct), ("Both together (F1)", "f1", pct),
            ("Overlap with your outline", "overlap", pct), ("Area off by (average)", "area_error", pct),
            ("Cells merged", "merged", str), ("Cells split", "split", str), ("EB marks in the right cell", "ebs_right_cell", pct)]
    m, a = s["model"], s["automatic"]
    L = [f"# Cell model test: {model}", ""]
    if not checked:
        L += ["**Trial run: some outlines were automatic, not corrected by hand. The numbers say how well the model "
              "copies the automatic outlines, not how good it is.**", ""]
    L += [f"{m['images']} test images, {m['cells']} cells, {m['ebs']} EB marks in cells. The model never saw these images.", "",
          "| | Model | Automatic outlines |", "| --- | --- | --- |"]
    L += [f"| {label} | {fmt(m[k])} | {fmt(a[k])} |" for label, k, fmt in rows]
    L += ["", "By strain (F1):", "", "| Strain | Images | Cells | Model | Automatic outlines |", "| --- | --- | --- | --- | --- |"]
    for strain, g in table.groupby("strain"):
        r = {how: rates(x) for how, x in g.groupby("outlines")}
        L.append(f"| {strain} | {r['model']['images']} | {r['model']['cells']} | {pct(r['model']['f1'])} | {pct(r['automatic']['f1'])} |")
    L += ["", f"A cell counts as found when it overlaps yours by more than half. The test images have now been used {looks} "
          f"time{'s' if looks != 1 else ''}; choosing between many models on them makes the numbers look too good."]
    return "\n".join(L) + "\n"


def _test_picture(p: dict, found: np.ndarray, dst: Path, um_per_px: float):
    from . import explain
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.9), facecolor="black")
    for a, lab, text in zip(ax, (p["labels"], found, p["auto"]), ("Your outlines", "Model", "Automatic outlines")):
        a.imshow(masks.outlined(p["image"], lab))
        a.set_title(f"{text} ({len(np.unique(lab)) - 1} cells)", color="white", fontsize=10)
        a.set_axis_off()
    explain.scale_bar(ax[0], 50, um_per_px)
    fig.tight_layout()
    explain.intensity_bar(ax[2], 0, 255)
    fig.savefig(dst, dpi=110, facecolor="black")
    plt.close(fig)
