"""Conversions between ebmn tables and napari layer data. No Qt needed, so they are unit tested.

napari puts pixel centres on integer coordinates; ImageJ puts them at +0.5. Slices are 0-based in
napari and 1-based in ImageJ. Everything is converted here so the rest of the code never has to.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import io

QUALITY_COLORS = {"G": "#2ca02c", "B": "#d62728", "S": "#ffbf00"}


def points_to_layer(points: pd.DataFrame, default_slice: int = 1) -> np.ndarray:
    """ebmn points -> napari (z, y, x) array in data coordinates."""
    if points.empty:
        return np.empty((0, 3))
    z = points["slice"].fillna(default_slice).astype(float).to_numpy() - 1
    return np.column_stack([z, points["y"].to_numpy(float) - 0.5, points["x"].to_numpy(float) - 0.5])


def layer_to_points(data: np.ndarray, image: str, channel: int, source: str = "user",
                    confidence: np.ndarray | None = None) -> pd.DataFrame:
    """napari (z, y, x) array -> ebmn points table."""
    data = np.asarray(data, dtype=float).reshape(-1, 3)
    n = len(data)
    df = pd.DataFrame({
        "image": image,
        "x": data[:, 2] + 0.5,
        "y": data[:, 1] + 0.5,
        "slice": pd.array(np.rint(data[:, 0]).astype(int) + 1, dtype="Int64"),
        "channel": pd.array([channel] * n, dtype="Int64"),
        "source": source,
        "confidence": np.ones(n) if confidence is None else np.asarray(confidence, float),
    })
    return io.validate_points(df) if n else io.empty_points()


def results_layer(table: pd.DataFrame, pixel_um: float):
    """FIJIDTAcc results table -> (layer data, features, face colours, sizes in pixels).

    Each EB is drawn at its refined centre and slice, as a circle with the same area as the
    FIJIDTAcc selection, coloured by quality (G green, B red, S yellow).
    """
    if table.empty:
        return np.empty((0, 3)), pd.DataFrame(), [], []
    data = np.column_stack([
        table["Slice"].astype(float) - 1,
        table["Center Y"].astype(float) - 0.5,
        table["Center X"].astype(float) - 0.5,
    ])
    area = table["Area"].astype(float).to_numpy()
    diameter_px = 2 * np.sqrt(np.clip(area, 0, None) / np.pi) / pixel_um
    features = pd.DataFrame({
        "mark": table["Mark"].to_numpy(),
        "quality": table["Quality"].astype(str).to_numpy(),
        "area_um2": area,
        "circularity": table["circularity"].astype(float).to_numpy() if "circularity" in table else np.nan,
    })
    colors = [QUALITY_COLORS.get(q, "#888888") for q in features["quality"]]
    return data, features, colors, np.maximum(diameter_px, 3)


def summary(table: pd.DataFrame) -> str:
    """One-line summary like FIJIDTAcc's log: good / total, mean good area and intensity."""
    if table.empty:
        return "No EBs measured."
    q = table["Quality"].astype(str)
    good = table[q == "G"]
    parts = [f"{len(good)} / {len(table)} good"]
    if len(good):
        parts.append(f"mean area {good['Area'].astype(float).mean():.4f} µm²")
        if "Mean" in good:
            parts.append(f"mean intensity {good['Mean'].astype(float).mean():.3f}")
    parts.append(f"saturated {int((q == 'S').sum())}")
    if "MIC check" in table:
        n = int(table["MIC check"].astype(str).str.startswith("MIC").sum())
        parts.append(f"{n} bad as mitotic micronuclei (other channel)")
    return ", ".join(parts)
