"""Small saved image stacks of every measured EB: the evidence of each selection.

FIJIDTAcc in Fiji saves each EB box (``smallImgs``) and a 50 µm view around it (``bigImgs``) and stacks
them (``smallStack`` / ``bigStack``). The Python engine saves nothing but its table, so after each image is
measured (either engine) this module saves, per image, in ``images/<id>/eb_stacks/``:

``eb_stack.tif``
    One ImageJ hyperstack with **every EB of the image**: frames (T) = EBs in mark order, every z slice,
    every channel of the image plus one more, the **BW mask** of FIJIDTAcc's selection (255 inside, on the
    slice it measured). The selection outline is also an ImageJ overlay on that slice, and each plane is
    labelled (``EB3 G z12 measured``), so in Fiji: open it, scroll T to go from EB to EB.
``eb_context.tif``
    Frames = EBs: the DAPI channel at the measured slice in a ``context_box_um`` square (50 µm, like
    ``bigStack``) around the EB, with FIJIDTAcc's box as a rectangle overlay.
``eb_index.csv``
    One row per frame: mark, call, area, slice, where the crops sit in the image, and ``mask_exact``
    (the saved mask has FIJIDTAcc's area to within a pixel).

The mask is FIJIDTAcc's own selection: the Python engine (:class:`ebmn.fijidtacc.Engine`) measures the
chosen box again, which gives the same numbers as the table (golden test), whichever engine made the table.
Files are zlib-compressed 16-bit TIFFs that ImageJ opens as they are. Measured on the lab's 40x stacks
(50 px box, 15-22 slices, 3-4 channels): about 0.3 MB per EB for both files.

The review window reads these small files instead of the big stack when they are there (:class:`Crops`),
which is what makes paging through EBs fast.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STACK = "eb_stack.tif"
CONTEXT = "eb_context.tif"
INDEX = "eb_index.csv"
DIR = "eb_stacks"
INDEX_COLUMNS = ["frame", "Mark", "Quality", "Area", "Slice", "Center X", "Center Y", "box_x0", "box_y0",
                 "box_px", "context_x0", "context_y0", "context_px", "mask_area_um2", "mask_exact",
                 "channels", "dapi_channel", "n_slices"]


def _half(cfg: dict | None, pixel_um: float, key: str = "box_um", default: float = 8.5) -> int:
    s = (cfg or {}).get("fijidtacc", cfg or {})
    return max(int(round(float(s.get(key, default) or default) / pixel_um / 2)), 1)


def _crop(plane: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    """A (2·half)² crop centred on (cx, cy), edge pixels repeated where it leaves the image (as the review
    pictures cut it: :func:`ebmn.explain._box_at`)."""
    ys = np.clip(np.arange(cy - half, cy + half), 0, plane.shape[0] - 1)
    xs = np.clip(np.arange(cx - half, cx + half), 0, plane.shape[1] - 1)
    return plane[np.ix_(ys, xs)]


def selection(plane: np.ndarray, row: pd.Series, cfg: dict | None, pixel_um: float,
              pixel_um_y: float | None = None, z_um: float = 1.0):
    """FIJIDTAcc's selection of one EB, measured again on its slice by the Python engine: (mask in image
    pixels as a bool array the box's size, box x0, box y0, area µm²). The engine is deterministic, so this
    is the selection behind the table's numbers."""
    from .fijidtacc import Engine

    eng = Engine(cfg, pixel_um, pixel_um_y, z_um)
    r_um = float(row.get("1st Radius um", eng.min_circ_um) or eng.min_circ_um)
    box = eng.measure_box(np.asarray(plane), float(row["Center X"]), float(row["Center Y"]), r_um)
    s = box.sel
    if s is None or s.region is None:
        return np.zeros(box.img.shape, bool), box.x0, box.y0, 0.0
    return np.asarray(s.region.mask, bool), box.x0, box.y0, float(s.area)


def _channel_reader(path):
    """read(c) -> (Z, Y, X) of channel c (1-based), one channel at a time to keep memory low."""
    from . import stack

    return lambda c: np.asarray(stack.read_dapi(path, c))


def save(image_path, table: pd.DataFrame, dst: str | Path, cfg: dict | None, dapi_channel: int,
         pixel_um: float | None = None, z_um: float | None = None, pixel_um_y: float | None = None,
         context_um: float | None = None) -> Path | None:
    """Save the EB stacks of one measured image (see the module doc) in ``dst`` (``images/<id>/eb_stacks``).
    ``pixel_um`` / ``z_um``: the calibration used to measure (None = the file's). Returns ``dst``, or None
    when the table has no EBs. Old files in ``dst`` are replaced."""
    import roifile
    import tifffile

    from . import stack

    t = table.reset_index(drop=True)
    if t.empty or not {"Center X", "Center Y", "Slice", "Mark"} <= set(t.columns):
        return None
    info = stack.stack_info(image_path)
    px = float(pixel_um or info.pixel_um)
    py = float(pixel_um if pixel_um else (pixel_um_y or info.pixel_um_y or px))
    zu = float(z_um or info.z_um or 1.0)
    nz, nc = int(info.shape[0]), int(info.shape[1])
    half = _half(cfg, px)
    n = 2 * half
    ctx_um = float(context_um or ((cfg or {}).get("fijidtacc", {}) or {}).get("context_box_um", 50) or 50)
    half_c = max(int(round(ctx_um / px / 2)), half)
    T = len(t)
    cx = [int(float(v)) for v in t["Center X"]]
    cy = [int(float(v)) for v in t["Center Y"]]
    zs = [min(max(int(float(v)), 1), nz) for v in t["Slice"]]
    read = _channel_reader(image_path)
    data = np.zeros((T, nz, nc + 1, n, n), np.uint16)
    context = np.zeros((T, 2 * half_c, 2 * half_c), np.uint16)
    rows, rois_s, rois_c = [], [], []
    for c in range(1, nc + 1):
        ch = read(c)
        for k in range(T):
            for z in range(nz):
                data[k, z, c - 1] = _crop(ch[z], cx[k], cy[k], half)
        if c != dapi_channel:
            continue
        for k in range(T):
            plane = ch[zs[k] - 1]
            context[k] = _crop(plane, cx[k], cy[k], half_c)
            mask, bx0, by0, area = selection(plane, t.iloc[k], cfg, px, py, zu)
            full = np.zeros((n, n), bool)
            ox, oy = bx0 - (cx[k] - half), by0 - (cy[k] - half)
            ys, xs = np.nonzero(mask)
            ok = (ys + oy >= 0) & (ys + oy < n) & (xs + ox >= 0) & (xs + ox < n)
            full[ys[ok] + oy, xs[ok] + ox] = True
            data[k, zs[k] - 1, nc] = full.astype(np.uint16) * 255
            tab_area = float(pd.to_numeric(pd.Series([t.iloc[k].get("Area")]), errors="coerce").iloc[0])
            exact = bool(np.isfinite(tab_area) and abs(area - tab_area) <= max(px * py, 1e-6) * 1.01)
            rows.append({"frame": k + 1, "Mark": int(t.iloc[k]["Mark"]), "Quality": str(t.iloc[k].get("Quality", "")),
                         "Area": tab_area, "Slice": zs[k], "Center X": float(t.iloc[k]["Center X"]),
                         "Center Y": float(t.iloc[k]["Center Y"]), "box_x0": cx[k] - half, "box_y0": cy[k] - half,
                         "box_px": n, "context_x0": cx[k] - half_c, "context_y0": cy[k] - half_c,
                         "context_px": 2 * half_c, "mask_area_um2": round(area, 4), "mask_exact": exact,
                         "channels": nc, "dapi_channel": dapi_channel, "n_slices": nz})
            if full.any():
                from .ijport import trace_outlines

                for poly in trace_outlines(full)[:1]:
                    rois_s.append(roifile.ImagejRoi.frompoints(np.array(poly, float), name=f"EB{rows[-1]['Mark']}",
                                                               c=dapi_channel, z=zs[k], t=k + 1).tobytes())
            o = half_c - half
            r = roifile.ImagejRoi.frompoints(np.array([[o, o], [o + n, o], [o + n, o + n], [o, o + n]], float),
                                             name=f"EB{rows[-1]['Mark']} box", t=k + 1)
            rois_c.append(r.tobytes())
        del ch
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    labels = []
    for k in range(T):
        q, m = rows[k]["Quality"], rows[k]["Mark"]
        for z in range(1, nz + 1):
            for c in range(1, nc + 2):
                what = "BW mask" if c == nc + 1 else f"ch{c}" + (" DAPI" if c == dapi_channel else "")
                labels.append(f"EB{m} {q} z{z}{' measured' if z == zs[k] else ''} {what}")
    res = (1 / px, 1 / py)
    meta = {"axes": "TZCYX", "unit": "micron", "spacing": zu, "Labels": labels, "mode": "composite"}
    if rois_s:
        meta["Overlays"] = rois_s
    tifffile.imwrite(dst / STACK, data, imagej=True, resolution=res, metadata=meta, compression="zlib")
    labels_c = [f"EB{r['Mark']} {r['Quality']} z{r['Slice']} ({ctx_um:g} µm)" for r in rows]
    tifffile.imwrite(dst / CONTEXT, context, imagej=True, resolution=res, compression="zlib",
                     metadata={"axes": "TYX", "unit": "micron", "Labels": labels_c, "Overlays": rois_c})
    pd.DataFrame(rows, columns=INDEX_COLUMNS).to_csv(dst / INDEX, index=False)
    return dst


# ------------------------------------------------------------------------------------------ reading
@dataclass
class Crop:
    """One EB's saved crops, standing in for the big stack around it: :meth:`box` gives what
    ``_box_at(stack[z], cx, cy, half)`` would, from the small files, or None when the crop does not cover it."""

    stack: np.ndarray       # (Z, C+1, n, n): every slice and channel, then the mask
    context: np.ndarray     # (m, m): DAPI at the measured slice
    row: dict               # the index row

    def box(self, channel: int, z: int, cx: int, cy: int, half: int) -> np.ndarray | None:
        """``channel`` 1-based, ``z`` 0-based."""
        r = self.row
        nz = self.stack.shape[0]
        z = min(max(z, 0), nz - 1)
        for x0, y0, size, img in ((r["box_x0"], r["box_y0"], r["box_px"], None),
                                  (r["context_x0"], r["context_y0"], r["context_px"], "ctx")):
            ox, oy = cx - half - int(x0), cy - half - int(y0)
            if ox < 0 or oy < 0 or ox + 2 * half > int(size) or oy + 2 * half > int(size):
                continue
            if img is None:
                if channel < 1 or channel > self.stack.shape[1] - 1:
                    return None
                return self.stack[z, channel - 1, oy:oy + 2 * half, ox:ox + 2 * half]
            if channel == int(r["dapi_channel"]) and z == int(r["Slice"]) - 1:
                return self.context[oy:oy + 2 * half, ox:ox + 2 * half]
        return None

    @property
    def mask(self) -> np.ndarray:
        """FIJIDTAcc's selection on the box (bool, n x n)."""
        return self.stack[int(self.row["Slice"]) - 1, -1] > 0


class Saved:
    """The saved EB stacks of one image, read once (a few MB)."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self._stack = self._context = None
        f = self.folder / INDEX
        self.index = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=INDEX_COLUMNS)

    @classmethod
    def of(cls, folder) -> "Saved | None":
        s = cls(folder)
        return s if len(s.index) and (s.folder / STACK).exists() else None

    def _load(self):
        if self._stack is None:
            import tifffile

            self._stack = tifffile.imread(self.folder / STACK)
            if self._stack.ndim == 4:  # one EB: ImageJ drops T
                self._stack = self._stack[None]
            c = tifffile.imread(self.folder / CONTEXT)
            self._context = c[None] if c.ndim == 2 else c

    def crop(self, row: pd.Series) -> Crop | None:
        """The crop of this FIJIDTAcc row, if the saved one is of the same EB (same mark, centre and slice)."""
        hit = self.index[self.index["Mark"].astype(int) == int(row["Mark"])]
        if hit.empty:
            return None
        r = hit.iloc[0].to_dict()
        if (abs(float(r["Center X"]) - float(row["Center X"])) > 1e-6 or abs(float(r["Center Y"]) - float(row["Center Y"])) > 1e-6
                or int(r["Slice"]) != int(float(row["Slice"]))):
            return None  # measured again since: the crop is of another selection
        self._load()
        k = int(r["frame"]) - 1
        return Crop(self._stack[k], self._context[k], r)
