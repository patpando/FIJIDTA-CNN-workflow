"""Read big microscopy stacks without loading what isn't needed.

The analysis only ever uses the DAPI channel, so for a 4-channel stack only a quarter of the
file has to be read. This module reads just that channel, either at once (``read_dapi``) or
lazily, plane by plane as napari displays it (``lazy_dapi``).

Sources:
- ImageJ / Fiji TIFF hyperstacks (what the microscope export and FIJIDTAcc use). Their pages are
  stored slice by slice with channels interleaved, so the DAPI planes are pages ``z*C + c``.
- OME-Zarr folders written by :func:`to_ome_zarr` (optional, needs ``pip install ebmn[bigdata]``).
  Worth it for big batches on a network drive or SharePoint: chunked, so one channel or one slice
  is read without touching the rest, and the conversion is one-time.

Files on a synced OneDrive / SharePoint folder or a mapped network drive are read in place; the
operating system fetches them on first access (OneDrive "Files On-Demand").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from .preprocess import dapi_stack

IMAGE_SUFFIXES = (".tif", ".tiff")
ZARR_SUFFIXES = (".zarr", ".ome.zarr")


def is_zarr(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and (p.name.endswith(".zarr") or (p / ".zattrs").exists() or (p / "zarr.json").exists())


def list_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """TIFF stacks and OME-Zarr folders under ``folder``, sorted. Output folders are skipped."""
    folder = Path(folder)
    found: list[Path] = []

    def walk(d: Path):
        try:
            entries = sorted(d.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for p in entries:
            if p.name.startswith((".", "~$")):
                continue
            if p.is_dir():
                if is_zarr(p):
                    found.append(p)
                elif recursive and not (p / "ebmn_workspace.yaml").exists():
                    walk(p)
            elif p.suffix.lower() in IMAGE_SUFFIXES:
                found.append(p)

    walk(folder)
    return found


@dataclass
class StackInfo:
    """Shape and calibration of a stack. ``shape`` is (Z, C, Y, X)."""

    shape: tuple[int, int, int, int]
    dtype: str
    pixel_um: float = 1.0
    pixel_um_y: float = 1.0
    z_um: float = 1.0
    unit: str = "pixel"
    imagej: dict = field(default_factory=dict)
    resolution: tuple = (None, None)

    def as_dict(self) -> dict:
        return {"pixel_um": self.pixel_um, "pixel_um_y": self.pixel_um_y, "z_um": self.z_um,
                "unit": self.unit, "imagej": self.imagej, "resolution": self.resolution}

    @property
    def gigabytes(self) -> float:
        return float(np.prod(self.shape)) * np.dtype(self.dtype).itemsize / 1e9


_LUT_COLORS = {(255, 255, 255): "gray", (0, 255, 0): "green", (255, 0, 0): "red", (0, 0, 255): "blue",
               (255, 0, 255): "magenta", (0, 255, 255): "cyan", (255, 255, 0): "yellow"}


def file_channel_colors(info: "StackInfo") -> list[str | None]:
    """Each channel's color as saved in the file (ImageJ ``LUTs``: what Fiji shows), e.g.
    ``["gray", "green", "red", "blue"]``; None where unknown or not a plain color."""
    luts = (info.imagej or {}).get("LUTs")
    n = info.shape[1]
    out: list[str | None] = [None] * n
    if luts is None:
        return out
    for i, lut in enumerate(list(luts)[:n]):
        try:
            end = tuple(int(v) for v in np.asarray(lut)[:, -1])
        except (ValueError, IndexError, TypeError):
            continue
        out[i] = _LUT_COLORS.get(end)
    return out


# --------------------------------------------------------------------------- TIFF
def _res_to_um(tag):
    if tag is None:
        return None
    num, den = tag.value
    return den / num if num else None


def _tiff_layout(tf: tifffile.TiffFile):
    """(axes, shape) of the first series, and whether its pages are ImageJ-ordered planes."""
    s = tf.series[0]
    return s.axes, s.shape


def stack_info(path: str | Path) -> StackInfo:
    """Shape and calibration without reading pixels."""
    if is_zarr(path):
        return _zarr_info(path)
    with tifffile.TiffFile(path) as tf:
        axes, shape = _tiff_layout(tf)
        ij = dict(tf.imagej_metadata or {})
        xres = tf.pages[0].tags.get("XResolution")
        yres = tf.pages[0].tags.get("YResolution")
        dtype = str(tf.series[0].dtype)
    zcyx = tuple(int(shape[axes.index(a)]) if a in axes else 1 for a in "ZCYX")
    px = _res_to_um(xres)
    py = _res_to_um(yres) or px
    return StackInfo(shape=zcyx, dtype=dtype, pixel_um=px or 1.0, pixel_um_y=py or 1.0,
                     z_um=float(ij.get("spacing", 1.0)), unit=ij.get("unit", "pixel"), imagej=ij,
                     resolution=(xres.value if xres else None, yres.value if yres else None))


def _plane_pages(tf: tifffile.TiffFile, channel: int) -> list[int] | None:
    """Page indices of one channel's z planes, or None if the file isn't simple ImageJ planes."""
    s = tf.series[0]
    axes = s.axes
    if set(axes) - set("ZCYX") or axes[-2:] != "YX" or len(tf.pages) != int(np.prod(s.shape[:-2])):
        return None
    if "S" in axes:
        return None
    shape = dict(zip(axes, s.shape))
    nz, nc = shape.get("Z", 1), shape.get("C", 1)
    if channel > nc:
        raise ValueError(f"channel {channel} requested but the stack has {nc} channel(s)")
    outer = [a for a in axes[:-2]]
    idx = []
    for z in range(nz):
        pos = {"Z": z, "C": channel - 1}
        flat = 0
        for a in outer:
            flat = flat * shape[a] + pos[a]
        idx.append(flat)
    return idx


def read_dapi(path: str | Path, channel: int) -> np.ndarray:
    """One channel (1-based) as (Z, Y, X), reading only that channel's planes when possible."""
    if is_zarr(path):
        return np.asarray(_zarr_channel(path, channel))
    with tifffile.TiffFile(path) as tf:
        pages = _plane_pages(tf, channel)
        if pages is not None:
            out = tf.asarray(key=pages)
            return out.reshape((len(pages),) + out.shape[-2:])
    arr = dapi_stack(tifffile.imread(path), channel)  # unusual layouts: the CNN notebook's guess
    return arr[None] if arr.ndim == 2 else arr


def lazy_dapi(path: str | Path, channel: int):
    """One channel as a lazy (Z, Y, X) dask array: each slice is read when napari shows it."""
    import dask
    import dask.array as da

    if is_zarr(path):
        return _zarr_channel(path, channel, lazy=True)
    info = stack_info(path)
    with tifffile.TiffFile(path) as tf:
        pages = _plane_pages(tf, channel)
    if pages is None:
        return da.from_array(read_dapi(path, channel), chunks=(1, -1, -1))
    _, _, ny, nx = info.shape
    path = str(path)

    def plane(i):
        with tifffile.TiffFile(path) as tf:
            return tf.pages[i].asarray()

    planes = [da.from_delayed(dask.delayed(plane)(i), (ny, nx), dtype=info.dtype) for i in pages]
    return da.stack(planes)


def read_stack(path: str | Path):
    """Whole stack as (Z, C, Y, X) plus info dict (same as ``overlay.read_stack``, also for Zarr)."""
    if is_zarr(path):
        info = _zarr_info(path)
        return np.asarray(_open_zarr(path)), info.as_dict()
    from .overlay import read_stack as read_tiff

    return read_tiff(path)


def read_marks(path: str | Path):
    """Marks stored with the image: a TIFF's Fiji point overlay, or the points kept by ``to_ome_zarr``."""
    import pandas as pd

    from . import io
    from .overlay import read_points

    if not is_zarr(path):
        return read_points(path)
    pts = _zarr_attrs(path).get("ebmn", {}).get("points") or []
    if not pts:
        return io.empty_points()
    df = pd.DataFrame(pts)
    df["image"] = Path(path).name
    return io.validate_points(df)


# --------------------------------------------------------------------------- OME-Zarr
def _open_zarr(path):
    import zarr

    return zarr.open_group(str(path), mode="r")["0"]


def _zarr_attrs(path) -> dict:
    import zarr

    return dict(zarr.open_group(str(path), mode="r").attrs)


def _zarr_info(path) -> StackInfo:
    arr = _open_zarr(path)
    attrs = _zarr_attrs(path)
    ms = attrs["multiscales"][0]
    scale = ms["datasets"][0]["coordinateTransformations"][0]["scale"]  # z, c, y, x
    eb = attrs.get("ebmn", {})
    shape = tuple(int(n) for n in arr.shape)
    return StackInfo(shape=shape, dtype=str(arr.dtype), pixel_um=float(scale[3]), pixel_um_y=float(scale[2]),
                     z_um=float(scale[0]), unit=eb.get("unit", "micron"), imagej=eb.get("imagej", {}),
                     resolution=tuple(tuple(r) if r else None for r in eb.get("resolution", (None, None))))


def _zarr_channel(path, channel: int, lazy: bool = False):
    arr = _open_zarr(path)
    if channel > arr.shape[1]:
        raise ValueError(f"channel {channel} requested but the stack has {arr.shape[1]} channel(s)")
    if lazy:
        import dask.array as da

        return da.from_zarr(arr)[:, channel - 1]
    return arr[:, channel - 1]


def _json_safe(meta: dict) -> dict:
    out = {}
    for k, v in meta.items():
        if isinstance(v, (bytes, bytearray, np.ndarray)) or k in ("Overlays", "ROI", "LUTs", "Ranges"):
            continue
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = str(v)
    return out


def to_ome_zarr(src: str | Path, dst: str | Path, chunk_yx: int = 512) -> Path:
    """Convert one TIFF stack to OME-Zarr (NGFF 0.4, axes z c y x, one chunk per plane tile).

    Pixel values and calibration are kept exactly. A Fiji point overlay (premarked image) is kept
    as a list of points in the ``ebmn`` attributes; :func:`read_marks` returns it.
    """
    from .overlay import read_points
    import zarr

    src, dst = Path(src), Path(dst)
    info = stack_info(src)
    nz, nc, ny, nx = info.shape
    root = zarr.open_group(str(dst), mode="w", zarr_format=2)
    arr = root.create_array("0", shape=info.shape, dtype=info.dtype,
                            chunks=(1, 1, min(ny, chunk_yx), min(nx, chunk_yx)),
                            chunk_key_encoding={"name": "v2", "separator": "/"})
    for c in range(1, nc + 1):
        arr[:, c - 1] = read_dapi(src, c)
    root.attrs["multiscales"] = [{
        "version": "0.4",
        "name": src.stem,
        "axes": [{"name": "z", "type": "space", "unit": "micrometer"}, {"name": "c", "type": "channel"},
                 {"name": "y", "type": "space", "unit": "micrometer"}, {"name": "x", "type": "space", "unit": "micrometer"}],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [info.z_um, 1.0, info.pixel_um_y, info.pixel_um]}]}],
    }]
    marks = read_points(src)
    marks = marks.astype(object).where(marks.notna(), None)
    root.attrs["ebmn"] = {"source": src.name, "unit": info.unit, "imagej": _json_safe(info.imagej),
                          "resolution": [list(r) if r else None for r in info.resolution],
                          "points": marks.to_dict(orient="records")}
    return dst


# --------------------------------------------------------------------------- fast review reading
class PlaneReader:
    """One channel as a (Z, Y, X) stack that reads a slice only when asked and keeps the last ``keep``
    slices (an LRU cache), with the TIFF file kept open. Indexing with an int gives a numpy plane; anything
    else reads the whole channel. Much faster than opening the file for every slice (the lazy dask stack),
    above all on a synced network folder. ``close()`` releases the file."""

    def __init__(self, path: str | Path, channel: int, keep: int = 24):
        from collections import OrderedDict

        self.path, self.channel, self.keep = Path(path), int(channel), int(keep)
        info = stack_info(path)
        self.shape = (info.shape[0], info.shape[2], info.shape[3])
        self.dtype = np.dtype(info.dtype)
        self.ndim = 3
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._tf = None
        self._pages = None
        self._lazy = None
        if not is_zarr(path):
            self._tf = tifffile.TiffFile(path)
            self._pages = _plane_pages(self._tf, channel)
            if self._pages is None:
                self._tf.close()
                self._tf = None
        if self._pages is None:
            self._lazy = lazy_dapi(path, channel)

    def plane(self, z: int) -> np.ndarray:
        z = int(z)
        if z < 0:
            z += self.shape[0]
        if z in self._cache:
            self._cache.move_to_end(z)
            return self._cache[z]
        if self._tf is not None:
            a = self._tf.pages[self._pages[z]].asarray()
        else:
            a = np.asarray(self._lazy[z])
        self._cache[z] = a
        while len(self._cache) > self.keep:
            self._cache.popitem(last=False)
        return a

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self.plane(int(key))
        return np.stack([self.plane(z) for z in range(self.shape[0])])[key]

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        a = self[:]
        return a.astype(dtype) if dtype is not None else a

    def astype(self, dtype):
        return np.asarray(self[:]).astype(dtype)

    def max(self, axis=0):
        if axis != 0:
            return np.asarray(self[:]).max(axis)
        out = None
        for z in range(self.shape[0]):
            p = self.plane(z)
            out = p.copy() if out is None else np.maximum(out, p, out=out)
        return out

    def mean(self, axis=0):
        if axis != 0:
            return np.asarray(self[:]).mean(axis)
        out = np.zeros(self.shape[1:], np.float64)
        for z in range(self.shape[0]):
            out += self.plane(z)
        return (out / self.shape[0]).astype(np.float32)

    def close(self):
        if self._tf is not None:
            self._tf.close()
            self._tf = None
        self._cache.clear()


class CropStack:
    """A stack (e.g. :class:`PlaneReader`) plus one EB's small saved crops (:class:`ebmn.eb_stacks.Crop`):
    ``box()`` answers from the crop when it covers the box, so a review row needs no read of the big image;
    everything else goes to the stack."""

    def __init__(self, full, crop, channel: int):
        self.full, self.crop, self.channel = full, crop, int(channel)
        self.shape = full.shape
        self.ndim = 3
        self.dtype = getattr(full, "dtype", np.uint16)

    def box(self, z: int, cx: int, cy: int, half: int):
        return self.crop.box(self.channel, z, cx, cy, half)

    def __getitem__(self, key):
        return self.full[key]
