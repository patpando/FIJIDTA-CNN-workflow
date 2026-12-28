"""Read and write ImageJ point overlays in TIFF files.

FIJIDTAcc reads its starting points from the image's point overlay ("premarked" images).
These helpers let the UI load existing marks and save reviewed points back as an overlay,
in the same layout Fiji writes: one POINT ROI per EB, on the DAPI channel and its z slice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import roifile
import tifffile

from . import io


def read_stack(path: str | Path):
    """Return (data, info). ``data`` is (Z, C, Y, X); ``info`` holds pixel size and metadata."""
    with tifffile.TiffFile(path) as tf:
        data = tf.series[0].asarray()
        axes = tf.series[0].axes
        ij = dict(tf.imagej_metadata or {})
        xres = tf.pages[0].tags.get("XResolution")
        yres = tf.pages[0].tags.get("YResolution")
    order = [a for a in "ZCYX" if a in axes]
    data = np.transpose(data, [axes.index(a) for a in order])
    for i, a in enumerate("ZCYX"):
        if a not in order:
            data = np.expand_dims(data, i)
    px = _res_to_um(xres)
    py = _res_to_um(yres) or px
    info = {
        "pixel_um": px or 1.0,
        "pixel_um_y": py or 1.0,
        "z_um": float(ij.get("spacing", 1.0)),
        "unit": ij.get("unit", "pixel"),
        "imagej": ij,
        "resolution": (xres.value if xres else None, yres.value if yres else None),
    }
    return data, info


def _res_to_um(tag):
    if tag is None:
        return None
    num, den = tag.value
    return den / num if num else None


def _places(roi, n_points: int, n_channels: int, n_slices: int) -> list[tuple]:
    """(slice, channel) of each point of a Fiji point ROI, 1-based; NA where the file does not say.

    Fiji keeps a mark's slice as the ROI's z position, or only as a place in the whole stack (channels first, then
    slices): one per point (``counter_positions``), or one for the ROI (``position``)."""
    def split(place):
        place = int(place) - 1
        z = place // n_channels % n_slices + 1
        return (z, place % n_channels + 1) if place >= 0 else (pd.NA, pd.NA)

    each = roi.counter_positions
    each = [split(p) for p in each] if each is not None and len(each) == n_points else [split(0)] * n_points
    whole = (roi.z_position, roi.c_position or pd.NA) if roi.z_position else split(roi.position)
    # one point: the ROI's own position first. Several points in one ROI can each be on another slice
    first, second = ([whole] * n_points, each) if n_points == 1 else (each, [whole] * n_points)
    return [(b[0] if a[0] is pd.NA else a[0], b[1] if a[1] is pd.NA else a[1]) for a, b in zip(first, second)]


def read_points(path: str | Path) -> pd.DataFrame:
    """Point overlay of a TIFF as an ``ebmn-points v1`` table (source ``user``)."""
    with tifffile.TiffFile(path) as tf:
        ij = tf.imagej_metadata or {}
    blobs = ij.get("Overlays") or ij.get("ROI") or []
    if isinstance(blobs, bytes):
        blobs = [blobs]
    n_c = int(ij.get("channels") or 1)
    n_z = int(ij.get("slices") or 0) or max(int(ij.get("images") or 1) // n_c, 1)
    rows = []
    for b in blobs:
        roi = roifile.ImagejRoi.frombytes(b)
        if roi.roitype != roifile.ROI_TYPE.POINT:
            continue
        xy = roi.coordinates()
        for (x, y), (z, c) in zip(xy, _places(roi, len(xy), n_c, n_z)):
            rows.append({
                "image": Path(path).name, "x": float(x), "y": float(y),
                "slice": z, "channel": c,
                "source": "user", "confidence": 1.0,
            })
    if not rows:
        return io.empty_points()
    return io.validate_points(pd.DataFrame(rows))


def point_roi(x: float, y: float, z: int, c: int, n_channels: int, index: int) -> bytes:
    """One Fiji-style POINT ROI at 1-based slice ``z`` and channel ``c``."""
    roi = roifile.ImagejRoi.frompoints([[x, y]])
    roi.roitype = roifile.ROI_TYPE.POINT
    roi.c_position, roi.z_position, roi.t_position = int(c), int(z), 1
    roi.counters = np.array([0], dtype=np.uint8)
    roi.counter_positions = np.array([(int(c) - 1) + (int(z) - 1) * n_channels + 1], dtype=np.uint32)
    roi.name = f"{index:04d}-{int(y):04d}-{int(x):04d}"
    return roi.tobytes()


def write_premarked(src: str | Path, dst: str | Path, points: pd.DataFrame, channel: int,
                    pixel_um: float | None = None, z_um: float | None = None) -> Path:
    """Copy ``src`` to ``dst`` with ``points`` as its point overlay (existing overlay replaced).

    Pixel data, calibration, LUTs and display ranges are kept. Points without a slice are
    put on the brightest DAPI slice at that position. ``pixel_um`` / ``z_um`` replace the
    file's calibration (a pixel size the user set because the file has none).
    """
    from .stack import read_stack as read_any

    data, info = read_any(src)  # TIFF or OME-Zarr
    pts = io.validate_points(points)
    if pts["slice"].isna().any():
        pts = io.fill_brightest_slice(pts, data[:, channel - 1])
    n_c = data.shape[1]
    rois = [point_roi(r.x, r.y, int(r.slice), channel, n_c, i + 1) for i, r in enumerate(pts.itertuples())]

    ij = info["imagej"]
    meta = {k: ij[k] for k in ("spacing", "unit", "mode", "loop", "min", "max", "Info", "Labels", "Ranges", "LUTs") if k in ij}
    meta["axes"] = "ZCYX"
    if rois:
        meta["Overlays"] = rois
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = calibrate(meta, info["resolution"], pixel_um, z_um)
    tifffile.imwrite(dst, data, imagej=True, resolution=res, metadata=meta)
    return dst


def write_dapi_only(src: str | Path, dst: str | Path, points: pd.DataFrame, channel: int,
                    pixel_um: float | None = None, z_um: float | None = None) -> Path:
    """:func:`write_premarked` with nothing but the DAPI channel, as channel 1: all FIJIDTAcc's Python engine
    reads, and with 4 channels a quarter of the reading, writing and temporary disk space."""
    from .stack import read_dapi, stack_info

    info = stack_info(src)
    dapi = read_dapi(src, channel)
    if dapi.shape != (info.shape[0], *info.shape[2:]):
        raise ValueError(f"cannot tell the channels of {Path(src).name} apart (shape {dapi.shape})")
    pts = io.validate_points(points)
    if pts["slice"].isna().any():
        pts = io.fill_brightest_slice(pts, dapi)
    meta = {k: info.imagej[k] for k in ("spacing", "unit") if k in info.imagej}
    meta["axes"] = "ZCYX"
    rois = [point_roi(r.x, r.y, int(r.slice), 1, 1, i + 1) for i, r in enumerate(pts.itertuples())]
    if rois:
        meta["Overlays"] = rois
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = calibrate(meta, info.resolution, pixel_um, z_um)
    tifffile.imwrite(dst, dapi[:, None], imagej=True, resolution=res, metadata=meta)
    return dst


def calibrate(meta: dict, resolution, pixel_um: float | None = None, z_um: float | None = None):
    """Put a user-set pixel size / z step into ImageJ metadata; returns the TIFF resolution to write."""
    if z_um:
        meta["spacing"] = float(z_um)
    if pixel_um:
        meta["unit"] = "micron"
        return (1 / float(pixel_um), 1 / float(pixel_um))
    return resolution
