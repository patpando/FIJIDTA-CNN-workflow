"""Parameter tuning: random search with grouped k-fold cross-validation and a locked held-out test set.

What a reviewer asks for when they say "parameter optimization": choose settings on part of the data,
and report how well they do on images that played no part in choosing them.

1. **Split by image** (:func:`split_images`). 20% of the images, stratified by group (strain,
   condition...), are locked away as the *test set* and written to ``split.csv``. Later runs in the same
   folder reuse that file, so the test images never change. Splitting by image, not by EB, keeps EBs
   from one cell or one field of view out of both sides.
2. **Random search** (:func:`sample_trials`). Trial 0 is the current settings (the baseline); the
   others are drawn at random from a search space (:data:`FIJIDTACC_SPACE`, :data:`DETECT_SPACE`, or a
   YAML file of your own).
3. **k-fold cross-validation** on the other 80% (:func:`assign_folds`): the training images are dealt
   into k folds, grouped by image and balanced across groups. Every trial is scored on each fold;
   its CV score is the mean over folds, with the standard error. FIJIDTAcc and the CNN's thresholds
   are not fitted to data, so a fold's training part is not used for fitting; the folds tell you how
   much a score moves from one set of images to another, which is what says whether one setting is
   really better than another.
4. **Pick** the trial with the best mean CV score. If the baseline is within one standard error of
   it, the report says the current settings are as good as the search could tell (the
   one-standard-error rule).
5. **Test** baseline and best on the locked 20% once, with a bootstrap 95% interval over test images
   for the difference. Each look at the test set is counted in ``test_log.csv``: if you change the
   search after seeing it, the test set is no longer untouched, and the report says how often it
   was used.

What it is scored against (the ground truth) is the user's own judgement, never FIJIDTAcc's output:

- **FIJIDTAcc**: the user's Good/Bad call for each marked EB (``quality`` column, G or B), e.g. from
  FIJIDTAcc tables the user corrected by hand. Each trial measures every mark again and is scored on
  how well its automatic G/B agrees (balanced accuracy by default; also Cohen's kappa, precision and
  recall of G). Without the user's calls there is nothing to optimise against (scoring FIJIDTAcc
  against its own output always picks the settings that made it), so the run reports **robustness**
  only: how much the share of Good EBs and the EB areas move across the search space.
- **CNN detection**: the user's marks. A detection within ``match_px`` of a mark (one to one) is a
  true positive; F1 by default, with precision and recall. Marks must be complete for each image
  (every EB marked), or correct detections count as false positives.
"""

from __future__ import annotations

import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from . import io

# ------------------------------------------------------------------------------- search spaces
# Ranges around the values of the macro's own (commented-out) parameter sweep, lines 88-110 of
# 20250511_FIJIDTAccV1A.ijm: line widths 0.17-1.53 um, minimum circle 0.34-2 um, z 1-9 um, threshold
# methods. Spec per parameter: {uniform: [lo, hi]}, {loguniform: [lo, hi]}, {int: [lo, hi]} or
# {choice: [a, b, ...]}.
FIJIDTACC_SPACE: dict[str, dict] = {
    "line_width_um": {"uniform": [0.17, 1.53]},
    "min_circle_radius_um": {"uniform": [0.34, 2.0]},
    "z_search_um": {"choice": [1, 3, 5, 7, 9, 11]},
    "box_um": {"uniform": [6.0, 11.0]},
    "min_circularity": {"uniform": [0.3, 0.8]},
    "watershed_bias": {"uniform": [0.0, 0.4]},
    "gaussian_sigma": {"choice": [0.0, 0.0, 0.5, 1.0]},
    "threshold_method": {"choice": ["DTA", "DTA", "DTA", "Default", "Huang", "Intermodes", "IsoData", "Li",
                                    "MaxEntropy", "Mean", "Minimum", "Moments", "Otsu", "Triangle", "Yen"]},
}
DETECT_SPACE: dict[str, dict] = {
    "threshold": {"uniform": [0.3, 0.98]},
    "nms_iou": {"uniform": [0.05, 0.6]},
}
OBJECTIVES = {"fijidtacc": ("balanced_accuracy", "kappa", "precision_G", "recall_G", "f1_G"),
              "detect": ("f1", "precision", "recall")}


def read_space(path: str | Path | None, stage: str) -> dict[str, dict]:
    if path is None:
        return copy.deepcopy(FIJIDTACC_SPACE if stage == "fijidtacc" else DETECT_SPACE)
    space = yaml.safe_load(Path(path).read_text()) or {}
    space = space.get(stage, space)
    for k, spec in space.items():
        if not isinstance(spec, dict) or len(spec) != 1 or next(iter(spec)) not in ("uniform", "loguniform", "int", "choice"):
            raise ValueError(f"search space {k}: use one of {{uniform|loguniform|int: [lo, hi]}} or {{choice: [...]}}")
    return space


def _draw(spec: dict, rng: np.random.Generator):
    kind, v = next(iter(spec.items()))
    if kind == "uniform":
        return round(float(rng.uniform(v[0], v[1])), 3)
    if kind == "loguniform":
        return round(float(math.exp(rng.uniform(math.log(v[0]), math.log(v[1])))), 4)
    if kind == "int":
        return int(rng.integers(int(v[0]), int(v[1]) + 1))
    x = v[int(rng.integers(len(v)))]
    return x.item() if hasattr(x, "item") else x


def sample_trials(space: dict[str, dict], n: int, baseline: dict[str, Any], seed: int = 0) -> pd.DataFrame:
    """Trial 0 = ``baseline`` (current settings); trials 1..n-1 drawn at random from ``space``."""
    rng = np.random.default_rng(seed)
    rows = [{"trial": 0, **{k: baseline.get(k) for k in space}}]
    for t in range(1, max(int(n), 1)):
        rows.append({"trial": t, **{k: _draw(spec, rng) for k, spec in space.items()}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- the data
@dataclass
class Item:
    """One labelled image: where it is, its group, and the user's marks (``x``, ``y``, ``slice``,
    optional ``quality`` G/B)."""
    image: Path
    group: str
    marks: pd.DataFrame = field(repr=False)

    @property
    def name(self) -> str:
        return self.image.stem


def read_labels(csv: str | Path, root: str | Path | None = None) -> list[Item]:
    """Labels CSV: one row per mark with ``image_path`` (absolute, or relative to ``root`` / the CSV),
    ``x``, ``y``, ``slice`` (1-based, ImageJ pixels), and optionally ``quality`` (G/B, the user's call)
    and ``group``. Group defaults to the image's folder name."""
    csv = Path(csv)
    t = pd.read_csv(csv)
    need = {"image_path", "x", "y"}
    if not need <= set(t.columns):
        raise ValueError(f"{csv}: needs columns {sorted(need)} (got {list(t.columns)})")
    base = Path(root) if root else csv.parent
    items = []
    for path, g in t.groupby("image_path", sort=False):
        p = Path(str(path))
        p = p if p.is_absolute() else base / p
        group = str(g["group"].iloc[0]) if "group" in g and pd.notna(g["group"].iloc[0]) else p.parent.name
        marks = pd.DataFrame({"x": g["x"].astype(float).values, "y": g["y"].astype(float).values,
                              "slice": (g["slice"] if "slice" in g else pd.Series(1, index=g.index)).fillna(1).astype(int).values})
        if "quality" in g:
            marks["quality"] = g["quality"].astype(str).str.strip().str.upper().values
        items.append(Item(p, group, marks))
    return items


def read_table(path: str | Path) -> pd.DataFrame:
    """A FIJIDTAcc results table as CSV, or an Excel workbook (.xlsx/.xls) holding one: every sheet
    with ``Label``, ``Quality`` and ``User X/Y/Slice`` columns is used (double header row allowed)."""
    path = Path(path)
    if path.suffix.lower() not in (".xlsx", ".xlsm", ".xls"):
        return io.read_fijidtacc_table(path)
    need = {"Label", "Quality", "User X", "User Y", "User Slice"}
    frames = []
    for name, df in pd.read_excel(path, sheet_name=None).items():
        df.columns = [str(c).strip() for c in df.columns]
        if not need <= set(df.columns):
            continue
        df = df[df["Label"].astype(str) != "Label"]  # double header
        df = df.dropna(subset=["Label", "User X", "User Y"])
        for c in ("User X", "User Y", "User Slice"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df.dropna(subset=["User X", "User Y", "User Slice"]))
    if not frames:
        raise ValueError(f"{path}: no sheet has the columns {sorted(need)}")
    return pd.concat(frames, ignore_index=True)


def labels_from_tables(tables: list[str | Path], images: str | Path, groups: dict[str, str] | None = None) -> pd.DataFrame:
    """A labels CSV from FIJIDTAcc results tables (CSV or Excel) the user checked by hand: each row's user mark
    (``User X/Y/Slice``) and its ``Quality`` (the user's G/B), matched to the image whose file name
    (without extension) is the table's ``Label``. Saturated (S) rows are left out."""
    from .stack import list_images

    by_stem: dict[str, Path] = {}
    for p in list_images(images):
        by_stem.setdefault(Path(p).stem.split(".")[0], Path(p).resolve())
    rows, missing = [], set()
    for tpath in tables:
        t = read_table(tpath)
        for _, r in t.iterrows():
            label = str(r.get("Label"))
            p = by_stem.get(label) or by_stem.get(label.replace(";", ","))
            if p is None:
                missing.add(label)
                continue
            q = str(r.get("Quality", "")).strip().upper()
            if q not in ("G", "B"):
                continue
            rows.append({"image_path": str(p), "x": float(r["User X"]), "y": float(r["User Y"]),
                         "slice": int(r["User Slice"]), "quality": q,
                         "group": (groups or {}).get(label, p.parent.name)})
    if missing:
        raise ValueError(f"no image found for table labels: {', '.join(sorted(missing)[:10])}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- the split
def split_images(items: list[Item], test_fraction: float = 0.2, seed: int = 0) -> pd.DataFrame:
    """Lock ``test_fraction`` of the images (per group, rounded, at least one image of every group that
    has 3 or more) as the test set. Returns image, group, set (train/test)."""
    rng = np.random.default_rng(seed)
    rows = []
    by_group: dict[str, list[Item]] = {}
    for it in items:
        by_group.setdefault(it.group, []).append(it)
    for g in sorted(by_group):
        its = sorted(by_group[g], key=lambda i: i.name)
        order = rng.permutation(len(its))
        n_test = int(round(len(its) * test_fraction))
        if n_test == 0 and len(its) >= 3 and test_fraction > 0:
            n_test = 1
        for rank, k in enumerate(order):
            rows.append({"image": its[k].name, "group": g, "set": "test" if rank < n_test else "train"})
    return pd.DataFrame(rows)


def assign_folds(split: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Deal the training images into ``k`` folds, group by group, so every fold gets a share of every
    group. Adds a ``fold`` column (-1 for test images)."""
    rng = np.random.default_rng(seed + 1)
    out = split.copy()
    out["fold"] = -1
    train = out[out["set"] == "train"]
    k = max(2, min(int(k), len(train))) if len(train) >= 2 else 1
    start = 0
    for g in sorted(train["group"].unique()):
        idx = train.index[train["group"] == g].to_numpy()
        idx = idx[rng.permutation(len(idx))]
        for j, i in enumerate(idx):
            out.loc[i, "fold"] = (start + j) % k
        start += len(idx)  # the next group continues where this one stopped, so folds stay even
    return out


def load_or_make_split(out_dir: Path, items: list[Item], test_fraction: float, folds: int, seed: int) -> pd.DataFrame:
    """``split.csv`` in ``out_dir`` if it exists (the locked test set), else a new one."""
    f = out_dir / "split.csv"
    names = {it.name for it in items}
    if f.exists():
        s = pd.read_csv(f)
        new = names - set(s["image"])
        if new:
            raise ValueError(f"{f} is locked but {len(new)} labelled image(s) are not in it "
                             f"(e.g. {sorted(new)[0]}). Use a new output folder to make a new split.")
        return s[s["image"].isin(names)].reset_index(drop=True)
    s = assign_folds(split_images(items, test_fraction, seed), folds, seed)
    s.to_csv(f, index=False)
    return s


# ------------------------------------------------------------------------------------- metrics
def quality_metrics(human: pd.Series, pred: pd.Series) -> dict[str, float]:
    """User's G/B vs FIJIDTAcc's (S counts as not G)."""
    h = human.astype(str).eq("G").to_numpy()
    p = pred.astype(str).eq("G").to_numpy()
    n = len(h)
    tp = int((h & p).sum()); tn = int((~h & ~p).sum()); fp = int((~h & p).sum()); fn = int((h & ~p).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    ba = np.nanmean([rec, spec]) if not (math.isnan(rec) and math.isnan(spec)) else float("nan")
    po = (tp + tn) / n if n else float("nan")
    pe = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (n * n) if n else float("nan")
    kappa = (po - pe) / (1 - pe) if n and pe != 1 else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    return {"n": n, "balanced_accuracy": ba, "kappa": kappa, "precision_G": prec, "recall_G": rec,
            "f1_G": f1, "accuracy": po}


def match_points(pred_xy: np.ndarray, true_xy: np.ndarray, max_dist: float) -> int:
    """True positives: greedy one-to-one matching of detections to marks, nearest pairs first."""
    if len(pred_xy) == 0 or len(true_xy) == 0:
        return 0
    d = np.hypot(pred_xy[:, None, 0] - true_xy[None, :, 0], pred_xy[:, None, 1] - true_xy[None, :, 1])
    pairs = np.argwhere(d <= max_dist)
    pairs = pairs[np.argsort(d[pairs[:, 0], pairs[:, 1]], kind="stable")]
    used_p, used_t, tp = set(), set(), 0
    for i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i); used_t.add(j); tp += 1
    return tp


def detection_metrics(tp: int, n_pred: int, n_true: int) -> dict[str, float]:
    prec = tp / n_pred if n_pred else float("nan")
    rec = tp / n_true if n_true else float("nan")
    f1 = 2 * tp / (n_pred + n_true) if n_pred + n_true else float("nan")
    return {"tp": tp, "n_pred": n_pred, "n_true": n_true, "precision": prec, "recall": rec, "f1": f1}


# ------------------------------------------------------------------------------ run the trials
def _fijidtacc_one_image(args) -> list[dict]:
    """Every trial on one image (the image is read once). Rows: trial, mark, Quality, Area, Mean."""
    path, marks, cfg, trials = args
    from . import fijidtacc

    channel = int(cfg.get("image", {}).get("dapi_channel", 2))
    pts = marks[["x", "y", "slice"]].copy()
    img = fijidtacc.load_image(path, channel, pts)
    out = []
    for t in trials:
        c = copy.deepcopy(cfg)
        c.setdefault("fijidtacc", {}).update({k: v for k, v in t.items() if k != "trial"})
        try:
            rows = fijidtacc.measure_image(img, c)
        except Exception as e:  # a setting that cannot run (e.g. box smaller than a pixel) scores as all bad
            rows = [{"Mark": i + 1, "Quality": "B", "Area": float("nan"), "Mean": float("nan"), "_error": str(e)}
                    for i in range(len(pts))]
        for r in rows:
            out.append({"image": img.name if hasattr(img, "name") else Path(path).stem, "trial": int(t["trial"]),
                        "mark": int(r["Mark"]), "pred_quality": r["Quality"], "area": r["Area"], "mean": r["Mean"],
                        "error": r.get("_error", "")})
    return out


def run_fijidtacc_trials(items: list[Item], cfg: dict, trials: pd.DataFrame, jobs: int = 1,
                         progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Per-EB predictions of every trial on every image, with the user's call (``human``) if given."""
    trial_dicts = trials.to_dict("records")
    tasks = [(it.image, it.marks, cfg, trial_dicts) for it in items]
    rows: list[dict] = []
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for k, r in enumerate(ex.map(_fijidtacc_one_image, tasks)):
                rows += r
                if progress:
                    progress(k + 1, len(tasks))
    else:
        for k, task in enumerate(tasks):
            rows += _fijidtacc_one_image(task)
            if progress:
                progress(k + 1, len(tasks))
    pred = pd.DataFrame(rows)
    human = []
    for it in items:
        if "quality" in it.marks:
            human += [{"image": it.name, "mark": i + 1, "human": q} for i, q in enumerate(it.marks["quality"])]
    if human:
        pred = pred.merge(pd.DataFrame(human), on=["image", "mark"], how="left")
    else:
        pred["human"] = pd.NA
    return pred


def _image_windows(args):
    path, cfg, weights, device = args
    from . import detect_cnn
    from .preprocess import dapi_2d, preprocess
    from .stack import read_dapi

    model = detect_cnn.load_model(weights, int(cfg["detect"]["patch_size"]), int(cfg["detect"].get("num_classes", 2)), device)
    c = detect_cnn.settings_for(model, cfg)
    d = c["detect"]
    stack = read_dapi(path, int(c["image"]["dapi_channel"]))
    img2d, _ = dapi_2d(stack[0] if stack.shape[0] == 1 else stack, d.get("z_projection", "max"),
                       scaling=d.get("scaling", "legacy"))
    coords, scores = detect_cnn.window_scores(model, preprocess(img2d, c["preprocess"]), c, device)
    return coords, scores, int(d["patch_size"])


def run_detect_trials(items: list[Item], cfg: dict, trials: pd.DataFrame, weights: str | Path,
                      match_px: float = 10.0, device: str = "cpu", jobs: int = 1,
                      progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Per-image TP / detections / marks of every trial. The network runs once per image; thresholds
    are applied to its window scores. (``stride`` and preprocessing are fixed by ``cfg``.)"""
    from . import detect_cnn

    tasks = [(it.image, cfg, str(weights), device) for it in items]
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            windows = list(ex.map(_image_windows, tasks))
    else:
        windows = []
        for k, task in enumerate(tasks):
            windows.append(_image_windows(task))
            if progress:
                progress(k + 1, len(tasks))
    rows = []
    for it, (coords, scores, patch) in zip(items, windows):
        true_xy = it.marks[["x", "y"]].to_numpy(float)
        for t in trials.to_dict("records"):
            d = {**cfg["detect"], **{k: v for k, v in t.items() if k != "trial"}}
            found = detect_cnn.select_detections(coords, scores, patch, float(d["threshold"]), float(d["nms_iou"]))
            tp = match_points(found[["x", "y"]].to_numpy(float), true_xy, match_px)
            rows.append({"image": it.name, "trial": int(t["trial"]), "tp": tp, "n_pred": len(found), "n_true": len(true_xy)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ scoring
def score(stage: str, pred: pd.DataFrame, images: list[str]) -> dict[str, float]:
    """Metrics of one trial's predictions on a set of images."""
    p = pred[pred["image"].isin(images)]
    if stage == "detect":
        return detection_metrics(int(p["tp"].sum()), int(p["n_pred"].sum()), int(p["n_true"].sum()))
    lab = p[p["human"].isin(["G", "B"])]
    m = quality_metrics(lab["human"], lab["pred_quality"])
    good = p[p["pred_quality"] == "G"]
    m.update({"good_fraction": float((p["pred_quality"] == "G").mean()) if len(p) else float("nan"),
              "mean_good_area": float(good["area"].mean()) if len(good) else float("nan")})
    return m


def cross_validate(stage: str, pred: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Score of every trial on every fold's held-out images (trial, fold, metrics...)."""
    rows = []
    folds = sorted(f for f in split["fold"].unique() if f >= 0)
    for trial, p in pred.groupby("trial"):
        for f in folds:
            imgs = split.loc[split["fold"] == f, "image"].tolist()
            rows.append({"trial": trial, "fold": f, **score(stage, p, imgs)})
    return pd.DataFrame(rows)


def summarize(cv: pd.DataFrame, objective: str) -> pd.DataFrame:
    """Mean, SD and standard error of each trial's fold scores, best first."""
    g = cv.groupby("trial")[objective]
    s = pd.DataFrame({"cv_mean": g.mean(), "cv_sd": g.std(ddof=1), "folds": g.count()})
    s["cv_se"] = s["cv_sd"] / np.sqrt(s["folds"].clip(lower=1))
    return s.reset_index().sort_values(["cv_mean", "trial"], ascending=[False, True]).reset_index(drop=True)


def bootstrap_difference(stage: str, pred: pd.DataFrame, images: list[str], a: int, b: int, objective: str,
                         n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """``objective`` of trial ``b`` minus trial ``a`` on ``images``, and a 95% interval from resampling
    images with replacement."""
    rng = np.random.default_rng(seed)
    pa, pb = pred[pred["trial"] == a], pred[pred["trial"] == b]
    diff = score(stage, pb, images)[objective] - score(stage, pa, images)[objective]
    if len(images) < 2:
        return diff, float("nan"), float("nan")
    by_a = {i: g for i, g in pa.groupby("image")}
    by_b = {i: g for i, g in pb.groupby("image")}
    ds = []
    for _ in range(n):
        pick = [images[k] for k in rng.integers(len(images), size=len(images))]
        # relabel repeated images so each draw counts once
        ra = pd.concat([by_a[i].assign(image=f"{i}#{j}") for j, i in enumerate(pick) if i in by_a])
        rb = pd.concat([by_b[i].assign(image=f"{i}#{j}") for j, i in enumerate(pick) if i in by_b])
        imgs = ra["image"].unique().tolist()
        v = score(stage, rb, imgs)[objective] - score(stage, ra, imgs)[objective]
        if v == v:
            ds.append(v)
    if not ds:
        return diff, float("nan"), float("nan")
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return diff, float(lo), float(hi)


def robustness(pred: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    """No user calls: for each trial, share of Good EBs and the change in each EB's area against the
    baseline (trial 0), over EBs Good in both."""
    base = pred[pred["trial"] == 0].set_index(["image", "mark"])
    rows = []
    for t, p in pred.groupby("trial"):
        q = p.set_index(["image", "mark"])
        both = q.index[(q["pred_quality"] == "G") & (base.reindex(q.index)["pred_quality"] == "G")]
        rel = (q.loc[both, "area"] - base.loc[both, "area"]) / base.loc[both, "area"]
        rows.append({"trial": t, "good_fraction": float((p["pred_quality"] == "G").mean()),
                     "good_both": len(both), "median_area_change": float(rel.median()) if len(rel) else float("nan"),
                     "median_abs_area_change": float(rel.abs().median()) if len(rel) else float("nan"),
                     "mean_good_area": float(p.loc[p["pred_quality"] == "G", "area"].mean())})
    return trials.merge(pd.DataFrame(rows), on="trial")


# ----------------------------------------------------------------------------------- the run
@dataclass
class TuneResult:
    out_dir: Path
    stage: str
    objective: str | None
    best_trial: int | None
    summary: pd.DataFrame
    report: str


def tune(stage: str, items: list[Item], cfg: dict, out_dir: str | Path, *, n_trials: int = 100, folds: int = 5,
         test_fraction: float = 0.2, seed: int = 0, space: dict | None = None, objective: str | None = None,
         weights: str | Path | None = None, match_px: float = 10.0, jobs: int = 1, evaluate_test: bool = True,
         progress: Callable[[int, int], None] | None = None) -> TuneResult:
    """Random search + grouped k-fold CV on the training images, then baseline vs best on the locked
    test images. Writes split.csv, trials.csv, predictions.csv, cv_scores.csv, cv_summary.csv,
    best_config.yaml, test_report.csv, test_log.csv and report.md to ``out_dir``."""
    if stage not in OBJECTIVES:
        raise ValueError(f"stage must be one of {list(OBJECTIVES)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not items:
        raise ValueError("no labelled images")
    space = space if space is not None else read_space(None, stage)
    section = "fijidtacc" if stage == "fijidtacc" else "detect"
    if stage == "fijidtacc":
        from .fijidtacc import settings as fsettings
        baseline = fsettings(cfg)
    else:
        baseline = dict(cfg.get("detect", {}))
    trials = sample_trials(space, n_trials, baseline, seed)
    trials.to_csv(out / "trials.csv", index=False)
    split = load_or_make_split(out, items, test_fraction, folds, seed)
    test_imgs = split.loc[split["set"] == "test", "image"].tolist()
    train_imgs = split.loc[split["set"] == "train", "image"].tolist()
    use = [it for it in items if it.name in set(train_imgs) | (set(test_imgs) if evaluate_test else set())]

    if stage == "fijidtacc":
        pred = run_fijidtacc_trials(use, cfg, trials, jobs, progress)
        labelled = pred["human"].isin(["G", "B"]).any()
    else:
        if not weights:
            raise ValueError("detect tuning needs CNN weights")
        pred = run_detect_trials(use, cfg, trials, weights, match_px, jobs=jobs, progress=progress)
        labelled = True
    pred.to_csv(out / "predictions.csv", index=False)

    if not labelled:
        rob = robustness(pred[pred["image"].isin(train_imgs)], trials)
        rob.to_csv(out / "robustness.csv", index=False)
        rep = _report_robustness(rob, split, space)
        (out / "report.md").write_text(rep)
        return TuneResult(out, stage, None, None, rob, rep)

    objective = objective or OBJECTIVES[stage][0]
    if objective not in OBJECTIVES[stage]:
        raise ValueError(f"objective for {stage}: one of {OBJECTIVES[stage]}")
    train_pred = pred[pred["image"].isin(train_imgs)]
    cv = cross_validate(stage, train_pred, split)
    cv.to_csv(out / "cv_scores.csv", index=False)
    summ = summarize(cv, objective).merge(trials, on="trial")
    summ.to_csv(out / "cv_summary.csv", index=False)
    best = int(summ.iloc[0]["trial"])
    base_row = summ[summ["trial"] == 0].iloc[0]
    best_row = summ.iloc[0]
    baseline_ok = bool(base_row["cv_mean"] >= best_row["cv_mean"] - (best_row["cv_se"] if best_row["cv_se"] == best_row["cv_se"] else 0))

    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in trials[trials["trial"] == best].iloc[0].items() if k != "trial"}
    preset = {"uses": dict(cfg.get("uses") or {}), section: best_params} if cfg.get("uses") else {section: best_params}
    (out / "best_config.yaml").write_text(
        f"# ebmn tune: trial {best}, best mean cross-validated {objective} (trial 0 = the settings it started from).\n"
        f"# A preset: ebmn measure images/ results/ -c {out / 'best_config.yaml'}\n"
        + yaml.safe_dump(preset, sort_keys=False, default_flow_style=None))

    test_rows = []
    if evaluate_test and test_imgs:
        log = out / "test_log.csv"
        prev = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["n", "best_trial", "objective"])
        prev = pd.concat([prev, pd.DataFrame([{"n": len(prev) + 1, "best_trial": best, "objective": objective}])])
        prev.to_csv(log, index=False)
        for name, t in (("baseline", 0), ("best", best)):
            test_rows.append({"setting": name, "trial": t, **score(stage, pred[pred["trial"] == t], test_imgs)})
        diff, lo, hi = bootstrap_difference(stage, pred, test_imgs, 0, best, objective, seed=seed)
        test_rows.append({"setting": "best - baseline", "trial": best, objective: diff, "ci95_low": lo, "ci95_high": hi})
        pd.DataFrame(test_rows).to_csv(out / "test_report.csv", index=False)
        n_looks = len(prev)
    else:
        n_looks = 0
    rep = _report(stage, objective, split, summ, trials, best, baseline_ok, test_rows, n_looks, space, len(cv["fold"].unique()))
    (out / "report.md").write_text(rep)
    return TuneResult(out, stage, objective, best, summ, rep)


# ------------------------------------------------------------------------------------- reports
def _fmt(v) -> str:
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.3f}"
    return str(v)


def _split_line(split: pd.DataFrame) -> str:
    tr, te = split[split["set"] == "train"], split[split["set"] == "test"]
    groups = ", ".join(f"{g} {int((tr['group'] == g).sum())}/{int((te['group'] == g).sum())}" for g in sorted(split["group"].unique()))
    return (f"{len(split)} images: {len(tr)} for tuning, {len(te)} locked for testing "
            f"(per group, tuning/test: {groups}).")


def _report(stage, objective, split, summ, trials, best, baseline_ok, test_rows, n_looks, space, k) -> str:
    params = [c for c in trials.columns if c != "trial"]
    base = summ[summ["trial"] == 0].iloc[0]
    top = summ.head(10)
    lines = [f"# ebmn tune: {stage}", "",
             _split_line(split), "",
             f"Random search over {len(trials)} settings (trial 0 = current settings), each scored by "
             f"{k}-fold cross-validation on the tuning images (folds by image, balanced by group). "
             f"Objective: **{objective}** against the user's own "
             + ("Good/Bad calls." if stage == "fijidtacc" else "marks."), "",
             "## Cross-validation (tuning images)", "",
             "| trial | " + " | ".join(params) + f" | {objective} mean | SE |",
             "|" + "---|" * (len(params) + 3)]
    for _, r in top.iterrows():
        lines.append(f"| {int(r['trial'])} | " + " | ".join(_fmt(r[p]) for p in params) + f" | {_fmt(r['cv_mean'])} | {_fmt(r['cv_se'])} |")
    lines += ["", f"Current settings (trial 0): {_fmt(base['cv_mean'])} ± {_fmt(base['cv_se'])} (SE).", ""]
    if best == 0:
        lines.append("**The current settings scored best.**")
    elif baseline_ok:
        lines.append(f"Trial {best} scored highest, but the current settings are within one standard error of it, "
                     "so the search cannot tell them apart (one-standard-error rule): keep the current settings.")
    else:
        lines.append(f"Trial {best} beats the current settings by more than one standard error.")
    if test_rows:
        lines += ["", "## Locked test images (not used for choosing)", "",
                  f"| setting | {objective} | 95% CI (bootstrap over images) |", "|---|---|---|"]
        for r in test_rows:
            ci = f"{_fmt(r.get('ci95_low'))} to {_fmt(r.get('ci95_high'))}" if "ci95_low" in r else ""
            lines.append(f"| {r['setting']} (trial {r['trial']}) | {_fmt(r.get(objective))} | {ci} |")
        lines += ["", f"The test images have been evaluated {n_looks} time(s) in this folder (test_log.csv). "
                  "Report the first evaluation; if the search was changed after looking, say so."]
    lines += ["", "## Search space", "", "```yaml", yaml.safe_dump(space, sort_keys=False, default_flow_style=None).strip(), "```", "",
              "## Methods text (edit to fit)", "",
              _methods_text(stage, objective, split, len(trials), k)]
    return "\n".join(lines) + "\n"


def _methods_text(stage, objective, split, n_trials, k) -> str:
    n_test = int((split["set"] == "test").sum())
    what = ("FIJIDTAcc parameters were evaluated against the researcher's Good/Bad classification of each marked EB"
            if stage == "fijidtacc" else "CNN detection thresholds were evaluated against the researcher's EB marks")
    return (f"{what}. Images were split at the image level, stratified by group, into a tuning set "
            f"({len(split) - n_test} images) and a held-out test set ({n_test} images, {n_test / max(len(split), 1):.0%}) that was not used for "
            f"any choice. On the tuning set, {n_trials} parameter settings (the original defaults plus random draws "
            f"from the ranges listed) were each scored by {k}-fold cross-validation with folds formed by image; the "
            f"setting with the highest mean {objective.replace('_', ' ')} was selected, and the defaults were "
            f"retained when within one standard error of it. Defaults and selected settings were then compared once "
            f"on the held-out images, with a 95% bootstrap confidence interval over images.")


def _report_robustness(rob: pd.DataFrame, split: pd.DataFrame, space: dict) -> str:
    lines = ["# ebmn tune: FIJIDTAcc robustness (no Good/Bad calls given)", "", _split_line(split), "",
             "There are no user Good/Bad calls in the labels, so no setting can be called better: scoring FIJIDTAcc "
             "against its own output always favours the settings that made it. Instead this shows how much the "
             "results move across the search space (tuning images only).", "",
             f"- share of Good EBs: {_fmt(rob['good_fraction'].min())} to {_fmt(rob['good_fraction'].max())} "
             f"(current {_fmt(float(rob.loc[rob['trial'] == 0, 'good_fraction'].iloc[0]))})",
             f"- median relative change in an EB's area vs current settings: middle 50% of settings "
             f"{_fmt(rob['median_area_change'].quantile(0.25))} to {_fmt(rob['median_area_change'].quantile(0.75))}", "",
             "Per parameter (Spearman correlation with the median area change; large = area depends on it):", ""]
    for p in space:
        col = rob[p]
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 2:
            r = col.rank().corr(rob["median_area_change"].rank())
            lines.append(f"- {p}: {_fmt(float(r))}")
        else:
            m = rob.groupby(p)["median_area_change"].median()
            lines.append(f"- {p}: " + ", ".join(f"{k} {_fmt(float(v))}" for k, v in m.items()))
    lines += ["", "Add the user's G/B call for each mark (`quality` column) to optimise against it.", ""]
    return "\n".join(lines)
