"""Training sets for the ID models: black and white masks made from your corrected outlines.

One model per kind of object, built one at a time (:data:`TARGETS`): **cells** first, then
macronuclei (MACs), micronuclei (MICs) and EBs. Each learns from pairs of pictures: the image as the
model sees it, and a black and white mask of the same size where the objects are white, like
FIJIDTAcc's EB stacks and their ``_BW`` masks. For cells the masks come from ``cells.tif``, the
outlines you fixed in the review window.

The steps, all kept in one folder of the workspace::

    <workspace>/training/cell/
      images.csv              the images to correct: strain, imaging date, train or test, finished or not
      <image>_image.tif       what the model sees (DIC sharpest slice, DIC texture, DAPI twice), 0.5 µm pixels
      <image>_bw.tif          the mask: cells 255, background 0, a thin black gap between touching cells
      <image>_labels.tif      the same cells as numbers (1..n), so touching cells stay separate
      <image>_auto.tif        the automatic outlines of the same image, to compare a model with
      index.csv               one row per saved pair: cells, how many you fixed, which cells.tif it came from
      examples/<image>.png    pictures to look at
      test_log.csv            every time the test images were used (see :mod:`ebmn.idmodel`)

1. :func:`pick` chooses images spread over strains and imaging dates and sets some aside for testing.
   Pictures of one strain taken on one day look alike, so a strain's whole day is either training or
   test, never both: the test then says how the model does on a day it has not seen. Once an image
   is a test image it stays one.
2. You fix the outlines and tick the image as finished (:func:`mark_done`). Only finished images are
   used, because a cell without an outline would teach the model that it is background.
3. :func:`export` writes the pairs, as whole cells (a hole left inside an outline is filled). Raw stacks are read once and never changed.

Coordinates in the pairs are pixels of ``um_per_px`` (0.5 µm), the same for every objective.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Target:
    """One kind of object an ID model finds."""

    name: str
    plural: str
    um_per_px: float     # pixel size the model works at
    truth: str           # where its masks come from
    ready: bool = False  # built yet?


TARGETS = {
    "cell": Target("cell", "cells", 0.5, "cells.tif, fixed in the review window", ready=True),
    "mac": Target("mac", "macronuclei", 0.25, "macronuclei (big DAPI blobs, bigger than EBs; usually 1, sometimes 2 per cell), "
                  "checked in the review window"),
    "mic": Target("mic", "micronuclei", 0.17, "micronuclei, checked in the review window"),
    "eb": Target("eb", "EBs", 0.17, "FIJIDTAcc's selection of each EB rated good (images/<id>/eb_stacks)"),
}
INPUTS = ("DIC sharpest slice", "DIC texture", "DAPI stretched", "DAPI brightest over z")
OUTLINE = (255, 60, 200)  # pink
IMAGE_COLUMNS = ["image_id", "strain", "date", "set", "done", "done_by", "done_at"]
INDEX_COLUMNS = ["image_id", "strain", "date", "set", "checked", "cells", "cells_fixed", "dic", "pixel_um", "cells_md5", "exported"]


def target(name: str) -> Target:
    if name not in TARGETS:
        raise ValueError(f"unknown object {name!r}: choose from {', '.join(TARGETS)}")
    t = TARGETS[name]
    if not t.ready:
        raise NotImplementedError(f"The {name.upper()} model is not built yet (cells come first). "
                                  f"Its masks will come from: {t.truth}.")
    return t


def folder(ws, name: str = "cell") -> Path:
    return Path(ws.root) / "training" / target(name).name


def stem(image_id: str) -> str:
    """The image id as the start of a file name (without .tif)."""
    return re.sub(r"\.tiff?$", "", image_id, flags=re.I)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------------------- choosing images
def strain_and_date(ws, image_ids) -> pd.DataFrame:
    """Strain (the top group the image is in, else the part of its name after the date) and imaging date
    (8 digits at the start of the file name, or as corrected in the workspace's ``dates.csv``) of each image. Capital letters don't make another strain: SB210 and
    sb210 are one, in the spelling most images of the workspace's groups use."""
    from .groups import Groups
    from .mixed import batch_of, fixed_dates

    groups, dates = Groups(ws.root), fixed_dates(ws.root)
    count: dict[str, int] = {}
    for g, members in groups.members.items():
        count[g.split("/")[0]] = count.get(g.split("/")[0], 0) + len(members)
    spelling = {s.casefold(): s for s in sorted(count, key=lambda s: (count[s], s))}  # the most used one wins
    rows = []
    for iid in map(str, image_ids):
        tops = sorted({spelling[g.split("/")[0].casefold()] for g in groups.groups_of(iid)})
        m = re.match(r"(?:\d{8}_)?([^_]+)_", iid.rsplit("__", 1)[-1])
        name = m.group(1) if m else "(no strain)"
        rows.append({"image_id": iid, "strain": " + ".join(tops) or spelling.get(name.casefold(), name),
                     "date": batch_of(iid, fixed=dates)})
    return pd.DataFrame(rows, columns=["image_id", "strain", "date"])


def _position(image_id: str) -> str:
    return re.sub(r"(_part\d+|_marked)", "", image_id.rsplit(".", 1)[0], flags=re.I)


def images(ws, name: str = "cell") -> pd.DataFrame:
    """``images.csv``: the images picked so far (empty table if none)."""
    f = folder(ws, name) / "images.csv"
    t = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame(columns=IMAGE_COLUMNS)
    t["done"] = t["done"].astype(str).str.lower().eq("yes")
    return t


def _save_images(ws, t: pd.DataFrame, name: str):
    f = folder(ws, name) / "images.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    t.assign(done=np.where(t["done"].astype(bool), "yes", "")).to_csv(f, index=False)


def _outlined(ws) -> list[str]:
    m = ws.manifest()["image_id"].astype(str)
    return [i for i in m if (Path(ws.root) / "images" / i / "cells.tif").exists()]


def _repair(have: pd.DataFrame, info: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Picked images with today's strain names and dates; where a strain's day is in both sets, its test images move to
    training (they are too much like the training images to test with)."""
    now = info.set_index("image_id")
    have = have.assign(**{c: [now[c].get(i, v) for i, v in zip(have["image_id"], have[c])] for c in ("strain", "date")})
    train = set(zip(*[have.loc[(have["set"] == "train") & (have["date"] != ""), c] for c in ("strain", "date")]))
    both = (have["set"] == "test") & np.array([k in train for k in zip(have["strain"], have["date"])], dtype=bool)
    have.loc[both, "set"] = "train"
    return have, [f"{i}: moved from test to train, other training images are from the same strain and day"
                  for i in have.loc[both, "image_id"]]


def pick(ws, n: int = 30, test: float = 0.2, seed: int = 0, name: str = "cell",
         only: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Choose ``n`` outlined images in all, as even as possible over strains and, within a strain, over
    imaging dates; about ``test`` of each strain's images are set aside, from days that are not used for
    training. Images picked before stay, with the set they had, so asking for a bigger ``n`` later adds
    images. A strain imaged on one day only is split by position instead (and noted). ``only``: these strains;
    images of other strains picked before leave the list unless they are finished (their outlines stay saved).
    Once the workspace has groups, images in none of them are left out: their strain is only a guess from the name.
    Returns (images.csv, notes)."""
    from .groups import Groups

    have = images(ws, name)
    info = strain_and_date(ws, _outlined(ws))
    if info.empty:
        raise ValueError("no image has cell outlines yet: run Find cells in batch (or `ebmn cells`) first")
    have, notes = _repair(have, info)
    groups = Groups(ws.root)
    if any(groups.members.values()):
        loose = {i for i in info["image_id"] if not groups.groups_of(i)}
        info = info[~info["image_id"].isin(loose)]
        out = have["image_id"].isin(loose) & ~have["done"].astype(bool)
        notes += [f"{i}: left the list (in no group)" for i in have.loc[out, "image_id"]]
        have = have[~out]
        if loose:
            notes.append(f"{len(loose)} outlined image(s) in no group were not used: put them in their strain's group first")
        if info.empty:
            raise ValueError("no image that is in a group has cell outlines")
    if only:
        known = {s.casefold(): s for s in info["strain"]}
        missing = [s for s in only if s.casefold() not in known]
        if missing:
            raise ValueError(f"no outlined image of strain {', '.join(missing)}; there are: {', '.join(sorted(known.values()))}")
        keep = {known[s.casefold()] for s in only}
        info = info[info["strain"].isin(keep)]
        out = ~have["strain"].isin(keep) & ~have["done"].astype(bool)
        notes += [f"{i}: left the list ({s})" for i, s in zip(have.loc[out, "image_id"], have.loc[out, "strain"])]
        notes += [f"{i}: kept, it is finished ({s})" for i, s in
                  zip(*[have.loc[~have["strain"].isin(keep) & ~out, c] for c in ("image_id", "strain")])]
        have = have[~out]
    rng = np.random.default_rng(seed)
    info = info.iloc[rng.permutation(len(info))].reset_index(drop=True)
    info["session"] = info["date"]
    strains = sorted(info["strain"].unique())
    quota = {s: 0 for s in strains}
    size = info["strain"].value_counts()
    left = max(n - int((~have["strain"].isin(strains)).sum()), 0)
    while left and any(quota[s] < size[s] for s in strains):  # deal images to strains one at a time
        for s in strains:
            if left and quota[s] < size[s]:
                quota[s] += 1
                left -= 1
    new = []
    for s in strains:
        pool = info[info["strain"] == s].copy()
        old = have[have["strain"] == s]
        if pool["session"].nunique() < 2:
            pool["session"] = pool["image_id"].map(_position)
            if quota[s] > 1:
                notes.append(f"{s}: only one imaging date, so its test images are other positions from the same day")
        session = dict(zip(pool["image_id"], pool["session"]))
        used = {session.get(i): k for i, k in zip(old["image_id"], old["set"])}  # session -> its set, fixed
        order = list(dict.fromkeys(pool["session"]))
        want_test = max(int(round(test * quota[s])), 1) if test > 0 and quota[s] > 1 else 0
        free = pool[~pool["image_id"].isin(old["image_id"])]
        room = int((free["session"].map(used) == "test").sum()) + int((old["set"] == "test").sum())
        for k in order:  # set days aside until they hold enough test images, always keeping one for training
            open_ = [o for o in order if o not in used]
            if room >= want_test or k in used or (len(open_) < 2 and "train" not in used.values()):
                continue
            used[k] = "test"
            room += int((free["session"] == k).sum())
        free = free.assign(set=free["session"].map(used).fillna("train"))
        for which, want in (("test", want_test), ("train", quota[s] - want_test)):
            f = free[free["set"] == which]
            f = f.assign(turn=f.groupby("session").cumcount()).sort_values("turn", kind="stable")  # one per day in turn
            new.append(f.head(max(want - int((old["set"] == which).sum()), 0)))
        if want_test and room == 0:
            notes.append(f"{s}: no test image (not enough images)")
    add = pd.concat(new)[["image_id", "strain", "date", "set"]].assign(done=False, done_by="", done_at="")
    out = pd.concat([have, add], ignore_index=True)[IMAGE_COLUMNS]
    out = out.sort_values(["strain", "date", "image_id"], kind="stable").reset_index(drop=True)
    _save_images(ws, out, name)
    return out, notes


def mark_done(ws, image_id: str, done: bool = True, by: str = "", name: str = "cell") -> pd.Series:
    """Every object of this image has a right outline (or, with ``done=False``, not yet). An image that was
    not picked is added: as a test image if its strain and day are test already, otherwise for training."""
    t = images(ws, name)
    image_id = str(image_id)
    if image_id not in set(t["image_id"]):
        r = strain_and_date(ws, [image_id]).iloc[0]
        key = "date" if r["date"] else "position"
        t["position"] = t["image_id"].map(_position)
        t["date"] = strain_and_date(ws, t["image_id"])["date"].to_numpy(str)
        same = t[(t["strain"] == r["strain"]) & (t[key] == (r["date"] or _position(image_id)))]
        which = "test" if (same["set"] == "test").any() else "train"
        t.loc[len(t)] = {**r.to_dict(), "set": which, "done": False, "done_by": "", "done_at": "", "position": ""}
        t = t.drop(columns="position")
    i = t.index[t["image_id"] == image_id][0]
    t.loc[i, ["done", "done_by", "done_at"]] = [bool(done), by if done else "", _now() if done else ""]
    _save_images(ws, t, name)
    return t.loc[i]


def corrected(ws) -> set[str]:
    """Images whose cell outlines someone checked or fixed (a review of any cell, or ticked as finished):
    new automatic outlines must not replace these."""
    f = Path(ws.root) / "review" / "cells.csv"
    t = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame(columns=["image_id"])
    done = images(ws)
    return set(t["image_id"]) | set(done.loc[done["done"], "image_id"])


def status_text(ws, name: str = "cell") -> str:
    """Images picked and finished, per strain and set."""
    t = images(ws, name)
    if t.empty:
        return f"No images picked yet: ebmn model pick -w \"{ws.root}\""
    lines = [f"{int(t['done'].sum())} of {len(t)} images finished."]
    for (s, which), g in t.groupby(["strain", "set"], sort=True):
        dates = g.loc[g["date"] != "", "date"].nunique()
        lines.append(f"  {s:<16} {which:<5} {int(g['done'].sum())} of {len(g)} finished ({dates} imaging dates)")
    todo = t.loc[~t["done"], "image_id"]
    if len(todo):
        lines.append("Next to correct: " + ", ".join(todo.head(3)))
    return "\n".join(lines)


def is_idmodel(weights: str | Path, name: str = "cell") -> bool:
    """Told by its card, without opening the weights."""
    card = Path(weights).with_suffix(".json")
    try:
        return json.loads(card.read_text()).get("object") == name
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------------------- the pictures
def model_shape(shape, pixel_um: float, um_per_px: float) -> tuple[int, int]:
    return tuple(max(int(round(n * pixel_um / um_per_px)), 1) for n in shape)


def dic_pictures(dic, pixel_um: float) -> tuple[np.ndarray, np.ndarray]:
    """(the sharpest DIC slice with uneven light evened out, DIC texture over all slices)."""
    from scipy import ndimage as ndi

    from . import cells

    d = np.asarray(dic, dtype=np.float32)
    d = d[None] if d.ndim == 2 else d
    sharp = d[int(np.argmax([np.abs(ndi.laplace(z[::2, ::2])).mean() / max(z.mean(), 1e-6) for z in d]))]
    wide = ndi.zoom(ndi.gaussian_filter(sharp[::8, ::8], 25 / pixel_um / 8), np.divide(sharp.shape, sharp[::8, ::8].shape), order=1)
    return sharp / np.maximum(wide, 1e-6), cells.dic_signal(d, pixel_um)


def model_input(dapi, pixel_um: float, um_per_px: float, cfg: dict | None = None, dic=None) -> np.ndarray:
    """What the model sees (uint8, channels x Y x X, see :data:`INPUTS`) at ``um_per_px``: two DIC pictures,
    where the cell's edge shows best (black if the image has no DIC), stretched DAPI
    (:func:`ebmn.cells.stretched_dapi`: the faint cytoplasm) and the brightest DAPI over z (nuclei); each
    from its 1st to 99.8th percentile. Training and use both go through here, so they always match."""
    import cv2

    from . import cells

    top = cells.projection(dapi, "max")
    h, w = model_shape(top.shape, pixel_um, um_per_px)
    out = []
    dics = dic_pictures(dic, pixel_um) if dic is not None else (None, None)
    for img in (*dics, cells.stretched_dapi(dapi, pixel_um, cells.settings(cfg)), top):
        if img is None:
            out.append(np.zeros((h, w), np.uint8))
            continue
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_LINEAR)
        lo, hi = np.percentile(small, (1, 99.8))
        out.append(np.clip((small - lo) / max(hi - lo, 1e-6) * 255, 0, 255).round().astype(np.uint8))
    return np.stack(out)


def resize_labels(labels: np.ndarray, shape) -> np.ndarray:
    """Nearest-pixel resize (cell numbers must not be blended)."""
    yi, xi = (np.minimum(((np.arange(n) + 0.5) * m / n).astype(int), m - 1) for n, m in zip(shape, labels.shape))
    return labels[yi[:, None], xi]


def whole(labels: np.ndarray) -> np.ndarray:
    """The same objects without holes: a cell is a whole cell. Another object inside one is left alone."""
    from scipy import ndimage as ndi

    out = labels.copy()
    for k, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is not None:
            part = out[sl]
            part[ndi.binary_fill_holes(labels[sl] == k) & (part == 0)] = k
    return out


def black_and_white(labels: np.ndarray) -> np.ndarray:
    """The mask: 255 on objects, 0 elsewhere, and a thin black gap where two objects touch (in one white
    blob they could not be told apart)."""
    from scipy import ndimage as ndi

    on = labels > 0
    big = labels.max() + 1
    touch = on & (ndi.maximum_filter(labels, 3) != ndi.minimum_filter(np.where(on, labels, big), 3))
    return np.where(on & ~touch, 255, 0).astype(np.uint8)


def _md5(f: Path) -> str:
    return hashlib.md5(f.read_bytes()).hexdigest()


def index(ws, name: str = "cell") -> pd.DataFrame:
    f = folder(ws, name) / "index.csv"
    t = pd.read_csv(f, dtype={"image_id": str, "strain": str, "date": str}, keep_default_na=False) if f.exists() else pd.DataFrame(columns=INDEX_COLUMNS)
    t["checked"] = t["checked"].astype(str).eq("True")
    return t


def export(ws, cfg: dict, name: str = "cell", unchecked: bool = False, pictures: bool = True,
           progress=lambda i, n: None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Write the training pairs of every finished image. Pairs whose outlines did not change since the last
    export are kept as they are. ``unchecked`` also exports picked images you have not finished (for a trial
    run on automatic outlines); they are marked so in the index. Returns (index, {image id: problem})."""
    import tifffile

    from . import cells, stack
    from .channels import dic_channel

    t = target(name)
    d = folder(ws, name)
    want = images(ws, name)
    want = want if unchecked else want[want["done"]]
    old = index(ws, name).set_index("image_id")
    review = Path(ws.root) / "review" / "cells.csv"
    rv = pd.read_csv(review, dtype=str, keep_default_na=False) if review.exists() else pd.DataFrame(columns=["image_id", "outline"])
    fixed = rv[rv["outline"] == "fixed"]["image_id"].value_counts()
    paths = dict(zip(*[ws.manifest()[c].astype(str) for c in ("image_id", "image_path")]))
    channel = int(ws.settings.get("dapi_channel") or cfg["image"]["dapi_channel"])
    rows, problems = [], {}
    for k, r in enumerate(want.itertuples()):
        progress(k, len(want))
        iid = r.image_id
        row = {"image_id": iid, "strain": r.strain, "date": r.date, "set": r.set, "checked": bool(r.done),
               "cells_fixed": int(fixed.get(iid, 0))}
        try:
            src = Path(ws.root) / "images" / iid / "cells.tif"
            md5 = _md5(src)
            names = {s: d / f"{stem(iid)}_{s}.tif" for s in ("image", "bw", "labels", "auto")}
            if iid in old.index and old.loc[iid, "cells_md5"] == md5 and all(f.exists() for f in names.values()):
                rows.append({**old.loc[iid].to_dict(), **row})
                continue
            path = paths[iid]
            info = stack.stack_info(path)
            px = ws.image_info(path).get("pixel_um") or info.pixel_um
            dapi = stack.lazy_dapi(path, channel) if info.gigabytes > 1.0 else stack.read_dapi(path, channel)
            full = tifffile.imread(src)
            if full.shape != tuple(dapi.shape[-2:]):
                raise ValueError(f"cells.tif is {full.shape}, the image {tuple(dapi.shape[-2:])}")
            dic_c = dic_channel(ws.settings.get("channel_names"), info.shape[1], channel)
            img = model_input(dapi, px, t.um_per_px, cfg, stack.read_dapi(path, dic_c) if dic_c else None)
            labels = whole(resize_labels(full, img.shape[1:]).astype(np.uint16))
            auto_cfg = {**cells.settings(cfg), "outline": "dapi"}
            auto = whole(resize_labels(cells.find_cells(dapi, px, auto_cfg), img.shape[1:]).astype(np.uint16))
            d.mkdir(parents=True, exist_ok=True)
            res = {"imagej": True, "resolution": (1 / t.um_per_px,) * 2}
            tifffile.imwrite(names["image"], img, metadata={"unit": "micron", "axes": "CYX", "Labels": list(INPUTS)}, **res)
            for s, a in (("bw", black_and_white(labels)), ("labels", labels), ("auto", auto)):
                tifffile.imwrite(names[s], a, metadata={"unit": "micron"}, compression="zlib", **res)
            if pictures:
                example_picture(img, labels, d / "examples" / f"{stem(iid)}.png", t.um_per_px,
                                f"{iid}  ({'finished by hand' if r.done else 'automatic outlines, not checked'})")
            rows.append({**row, "cells": int(len(np.unique(labels)) - 1), "dic": bool(dic_c), "pixel_um": px, "cells_md5": md5, "exported": _now()})
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the rest
            problems[iid] = str(e) or type(e).__name__
    progress(len(want), len(want))
    out = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    if d.exists():
        out.to_csv(d / "index.csv", index=False)
    return out, problems


def load_pair(ws, image_id: str, name: str = "cell") -> dict[str, np.ndarray]:
    """``image``, ``labels`` and ``auto`` of one exported image."""
    import tifffile

    d = folder(ws, name)
    return {s: tifffile.imread(d / f"{stem(image_id)}_{s}.tif") for s in ("image", "labels", "auto")}


def outlined(img: np.ndarray, labels: np.ndarray, on: str = "dic") -> np.ndarray:
    """The model's DIC picture (DAPI if there is none, or ``on="dapi"``) with the outlines in pink."""
    from skimage import segmentation

    rgb = np.dstack([img[0] if on == "dic" and img[0].any() else img[2]] * 3)
    rgb[segmentation.find_boundaries(labels, mode="inner")] = OUTLINE
    return rgb


def example_picture(img: np.ndarray, labels: np.ndarray, dst: str | Path, um_per_px: float, title: str = "",
                    cells_shown: int = 6) -> Path:
    """The whole image (DIC, DAPI, outlines on both, mask) and below it the biggest cells one by one:
    DIC, DAPI and the cell's own mask."""
    from skimage import measure

    from . import explain  # sets matplotlib's Agg backend
    import matplotlib.pyplot as plt

    H, W = labels.shape
    props = [p for p in measure.regionprops(labels)
             if p.bbox[0] > 0 and p.bbox[1] > 0 and p.bbox[2] < H and p.bbox[3] < W]
    props = sorted(props, key=lambda p: -p.area)[:cells_shown]
    pics = [("DAPI stretched", outlined(img, labels, "dapi")), ("Black and white mask", black_and_white(labels))]
    if img[0].any():
        pics = [("DIC", img[0]), ("DIC with outlines", outlined(img, labels)), *pics]
    n = max(len(props), 1)
    h_top = 15 / len(pics) * H / W + 1.35
    h_low = 3 * 15 / 6 * 0.72 + 0.4 if props else 0.3
    fig = plt.figure(figsize=(15, h_top + h_low), facecolor="black")
    top, low = fig.subfigures(2, 1, height_ratios=[h_top, h_low])
    ax = top.subplots(1, len(pics), gridspec_kw={"left": 0.01, "right": 0.99, "bottom": 0.75 / h_top, "top": 1 - 0.6 / h_top, "wspace": 0.03})
    for a, (text, im) in zip(ax, pics):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(text, color="white", fontsize=10)
        a.set_axis_off()
    explain.scale_bar(ax[0], 50, um_per_px)
    explain.intensity_bar(ax[0], 0, 255, horizontal=True)
    if props:
        cols = low.subplots(3, n, squeeze=False, gridspec_kw={"left": 0.01, "right": 0.99, "bottom": 0.01, "top": 1 - 0.3 / h_low,
                                                              "wspace": 0.04, "hspace": 0.03})
        half = int(max(max(p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]) for p in props) / 2) + 6
        for j, p in enumerate(props):
            cy, cx = (int(v) for v in p.centroid)
            box = lambda a: np.pad(a, half)[cy:cy + 2 * half, cx:cx + 2 * half]  # noqa: E731
            for i, a in enumerate((img[0], img[2], np.where(labels == p.label, 255, 0))):
                cols[i, j].imshow(box(a), cmap="gray", vmin=0, vmax=255)
                cols[i, j].set_axis_off()
            cols[0, j].set_title(f"cell {p.label}", color="white", fontsize=9)
        explain.scale_bar(cols[0, 0], 20, um_per_px)
    for sub in (fig, top, low):
        sub.set_facecolor("black")
    fig.suptitle(title, color="white", fontsize=10, y=0.995, va="top")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=110, facecolor="black")
    plt.close(fig)
    return dst
