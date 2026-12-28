"""One CSV format shared by every stage, plus readers for the formats used so far.

Points format (``ebmn-points v1``), one row per candidate EB/MN:

=============  ===========================================================
column         meaning
=============  ===========================================================
image          image file name (no directory)
x, y           pixel coordinates (ImageJ convention: origin top-left)
slice          1-based z slice, as in ImageJ. Empty if unknown.
channel        1-based DAPI channel, as in ImageJ. Empty if unknown.
source         who proposed the point: ``user``, ``cnn`` or ``dta``
confidence     0-1 score (1.0 for user marks)
=============  ===========================================================

Extra columns are kept as they are, so a stage can add its own results
(for example ``area_um2`` or ``quality``) without breaking the next one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

POINT_COLUMNS = ["image", "x", "y", "slice", "channel", "source", "confidence"]
SOURCES = {"user", "cnn", "dta"}


def empty_points() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=_dtype(c)) for c in POINT_COLUMNS})


def _dtype(col: str) -> str:
    return {"image": "object", "source": "object", "slice": "Int64", "channel": "Int64"}.get(col, "float64")


def validate_points(df: pd.DataFrame) -> pd.DataFrame:
    """Check required columns and normalise dtypes. Returns a copy with POINT_COLUMNS first."""
    missing = [c for c in POINT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"points table is missing columns: {missing}")
    out = df.copy()
    for c in POINT_COLUMNS:
        out[c] = out[c].astype(_dtype(c))
    bad = set(out["source"].dropna()) - SOURCES
    if bad:
        raise ValueError(f"unknown source values: {sorted(bad)}; expected {sorted(SOURCES)}")
    if (out["slice"].dropna() < 1).any() or (out["channel"].dropna() < 1).any():
        raise ValueError("slice and channel are 1-based (ImageJ); found values < 1")
    extra = [c for c in out.columns if c not in POINT_COLUMNS]
    return out[POINT_COLUMNS + extra]


def write_points(df: pd.DataFrame, path: str | Path) -> None:
    validate_points(df).to_csv(path, index=False)


def read_points(path: str | Path) -> pd.DataFrame:
    """Read a points CSV in any known format and return it in ``ebmn-points v1``."""
    df = pd.read_csv(path)
    cols = set(df.columns)
    if set(POINT_COLUMNS) <= cols:
        return validate_points(df)
    if {"image_filename", "center_x", "center_y"} <= cols:
        return from_detection_csv(df)
    if {"Label", "Center X", "Area"} <= cols:
        return from_fijidtacc_results(path)
    raise ValueError(f"unrecognised points CSV format: {sorted(cols)}")


def from_detection_csv(df: pd.DataFrame, slice_base: int = 1) -> pd.DataFrame:
    """Convert the CNN inference CSV or the hand-made ``TestMake.csv`` layout.

    CNN inference CSV: image_filename, center_x, center_y, confidence_score, patch_x_start, patch_y_start
    (no slice: the CNN runs on a max projection).
    TestMake.csv adds slice_index and channel_index. ``slice_base`` says whether those
    are 0-based (0) or already 1-based like ImageJ (1, the default).
    """
    out = pd.DataFrame(
        {
            "image": df["image_filename"].astype(str),
            "x": df["center_x"].astype(float),
            "y": df["center_y"].astype(float),
            "slice": _shift(df.get("slice_index"), slice_base, len(df)),
            "channel": _shift(df.get("channel_index"), slice_base, len(df)),
            "source": "cnn",
            "confidence": df["confidence_score"].astype(float) if "confidence_score" in df else 1.0,
        }
    )
    for extra in ("patch_x_start", "patch_y_start"):
        if extra in df:
            out[extra] = df[extra].values
    return validate_points(out)


def _shift(col, base: int, n: int) -> pd.Series:
    if col is None:
        return pd.Series([pd.NA] * n, dtype="Int64")
    return (col.astype("Int64") + (1 - base)).astype("Int64")


def read_fijidtacc_table(path: str | Path) -> pd.DataFrame:
    """Read a FIJIDTAcc results table, with or without the 'double header' row."""
    df = pd.read_csv(path)
    if len(df) and str(df.iloc[0].get("Label")) == "Label":
        df = df.iloc[1:].reset_index(drop=True)
    for c in df.columns:
        if c in ("Label", "Quality", "Slices", "1st Circle") or c.startswith("Quality"):
            continue
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() >= df[c].notna().sum():
            df[c] = conv
    return df


def from_fijidtacc_results(path: str | Path) -> pd.DataFrame:
    """Turn a FIJIDTAcc results table into points (refined centres), keeping area and quality."""
    t = read_fijidtacc_table(path)
    out = pd.DataFrame(
        {
            "image": t["Label"].astype(str),
            "x": t["Center X"].astype(float),
            "y": t["Center Y"].astype(float),
            "slice": t["Slice"].round().astype("Int64"),
            "channel": pd.Series([pd.NA] * len(t), dtype="Int64"),
            "source": "dta",
            "confidence": 1.0,
            "mark": t["Mark"].values,
            "quality": t["Quality"].values,
            "area_um2": t["Area"].values,
            "circularity": t["circularity"].values,
            "user_x": t["User X"].values,
            "user_y": t["User Y"].values,
            "user_slice": t["User Slice"].values,
        }
    )
    return validate_points(out)


def fill_brightest_slice(points: pd.DataFrame, stack_zyx: np.ndarray, radius: int = 2) -> pd.DataFrame:
    """Fill empty ``slice`` values with the z slice whose DAPI signal is brightest at the point.

    The CNN works on a max projection, so it does not know which slice an EB sits on.
    FIJIDTAcc searches ``zVol_um`` around the marked slice, so a good starting slice matters.
    ``stack_zyx`` is the DAPI channel of one image as (z, y, x). Mean of a (2r+1)^2 window is used.
    """
    out = points.copy()
    z, h, w = stack_zyx.shape
    for i in out.index[out["slice"].isna()]:
        x, y = int(round(out.at[i, "x"])), int(round(out.at[i, "y"]))
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        means = np.asarray(stack_zyx[:, y0:y1, x0:x1]).reshape(z, -1).mean(axis=1)
        out.at[i, "slice"] = int(np.argmax(means)) + 1
    return out


def to_overlay_csv(points: pd.DataFrame, path: str | Path) -> None:
    """Write points in the layout FIJIMacroCoordResults2Overlay.ijm reads."""
    p = validate_points(points)
    pd.DataFrame(
        {
            "image_filename": p["image"],
            "slice_index": p["slice"],
            "channel_index": p["channel"],
            "center_x": p["x"],
            "center_y": p["y"],
            "confidence_score": p["confidence"],
        }
    ).to_csv(path, index=False)
