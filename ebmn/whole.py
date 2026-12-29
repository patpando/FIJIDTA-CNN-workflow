"""Whole-cell measurements: every cell with its macronucleus (MAC), micronucleus (MIC) and EBs, all outlined by FIJIDTA.

FIJIDTAcc's engine (:mod:`ebmn.fijidtacc`) is used unchanged; its own results table and the EB settings are never touched.
Only what it is given differs:

- **MAC**: in every slice, after a light blur and removing spots narrower than about 5 µm (MICs, EBs), FIJIDTA's 8
  lines, threshold and selection start from the middle of the MAC in a 26 µm box, without the jump to the brightest
  pixel (often the MIC). The outline kept is the Good one from the slice where the MAC's edge is sharpest. DAPI blobs
  that lose over 20% of their brightness with their spots (a cluster of EBs) are not MACs.
- **MIC**: the spots :func:`ebmn.cells.nuclei` finds, measured with the EB settings after the MAC's glow is taken away.
- **EB**: FIJIDTAcc's own table, as measured.

:func:`measure` writes, per image, ``macs.tif`` and ``mics.tif`` (label images), ``macs.csv``, ``mics.csv`` and
``whole_cells.csv`` (one row per cell); :func:`collect` puts all images in ``results/whole_cells.csv``. The cells are
the saved outlines, hand corrections included, and are never changed here: run it again after correcting.

Settings were tuned on three 40x images. On 887 lab pictures the MAC outlines followed the edge in nearly all of 30
looked at; dividing, stretched or broken MACs are the usual misses. ``check`` says what looked odd.
Coordinates are ImageJ pixels, slices are 1-based.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAC = {"box_um": 26.0, "line_width_um": 2.0, "min_circle_radius_um": 2.0}
BIG_BOX_UM = 40.0       # second try for a MAC that does not fit the box
SPOT_UM = 2.0           # radius: brighter spots narrower than twice this are removed
MAC_SPOT_UM = 2.6       # the same before outlining a MAC, so EBs touching it go too
MIN_MAC_UM2 = 20.0
KEEP_LEVEL = 0.8        # a blob keeping less of its brightness without its spots is EBs / MICs, not a MAC
MIN_MIC_UM2 = 1.0
MAC_COLUMNS = ["mac", "cell", "x", "y", "slice", "quality", "area_um2", "length_um", "width_um", "angle", "solidity",
               "mean_intensity", "ebs_marked_inside", "check"]
MIC_COLUMNS = ["mic", "cell", "mac", "x", "y", "slice", "quality", "area_um2", "circularity", "mean_minus_glow",
               "um_to_mac", "where", "check"]
CELL_COLUMNS = ["cell", "x", "y", "area_um2", "length_um", "width_um", "touches_image_edge", "crowded", "stacked", "dividing",
                "area_ok", "macs", "mac_area_um2", "mics", "mic_area_um2", "ebs_marked", "ebs_good", "eb_mean_area_um2", "check"]
LONG_MAC = 1.8          # length / width from which a MAC is stretched: a dividing cell


def _disk(r_px: float) -> np.ndarray:
    r = int(round(r_px))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def _spots_off(img: np.ndarray, px: float, um: float = SPOT_UM) -> np.ndarray:
    import cv2

    return cv2.morphologyEx(img, cv2.MORPH_OPEN, _disk(um / px), borderType=cv2.BORDER_REPLICATE)


def _opened(mask: np.ndarray, r_px: float) -> np.ndarray:
    from scipy import ndimage as ndi

    out = np.zeros_like(mask)
    for box in ndi.find_objects(mask.astype(np.uint8)):  # only where the mask is: the same numbers, much faster
        core = ndi.distance_transform_edt(np.pad(mask[box], 1))[1:-1, 1:-1] > r_px
        if core.any():
            out[box] = ndi.distance_transform_edt(~core) <= r_px
    return out


def _uint16(a: np.ndarray) -> np.ndarray:
    return np.clip(np.round(a), 0, 65535).astype(np.uint16)


def _engine(cfg: dict | None, px: float, z_um: float, **changed):
    """The EB settings except the smallest size: MACs and MICs have their own (MIN_MAC_UM2, MIN_MIC_UM2)."""
    from . import fijidtacc

    f = {k: v for k, v in ((cfg or {}).get("fijidtacc") or {}).items() if k not in ("min_pixels", "min_area_px")}
    return fijidtacc.Engine({"fijidtacc": {**f, **changed}}, px, px, z_um)


def _selection(box):
    """FIJIDTA's selection without holes: (mask of its box, where the box is in the image), or (None, None)."""
    from scipy import ndimage as ndi

    region = box.sel.region
    if region is None or not region.mask.any():
        return None, None
    h, w = region.mask.shape
    return ndi.binary_fill_holes(region.mask), (slice(box.y0, box.y0 + h), slice(box.x0, box.x0 + w))


def _in_image(mask: np.ndarray, at, shape) -> np.ndarray:
    out = np.zeros(shape, bool)
    out[at] = mask
    return out


def _near_edge(mask: np.ndarray, at, shape, margin: int) -> bool:
    """:func:`_at_edge` for a mask of only the part ``at`` of an image."""
    ys, xs = np.nonzero(mask.any(1))[0] + at[0].start, np.nonzero(mask.any(0))[0] + at[1].start
    return bool(ys[0] <= margin or xs[0] <= margin or ys[-1] >= shape[0] - 1 - margin or xs[-1] >= shape[1] - 1 - margin)


def _rim(mask: np.ndarray, px: int = 2) -> np.ndarray:
    """The outer ``px`` pixels of the mask."""
    from scipy import ndimage as ndi

    return mask & ~ndi.binary_erosion(np.pad(mask, px), iterations=px)[px:-px, px:-px]


def _at_edge(mask: np.ndarray, margin: int = 0) -> bool:
    m = margin + 1
    return bool(mask[:m].any() or mask[-m:].any() or mask[:, :m].any() or mask[:, -m:].any())


def _steepness(plane: np.ndarray, at, sigma: float) -> np.ndarray:
    """Gradient of the part ``at`` of a slice, as the whole slice blurred by ``sigma`` (px) gives it."""
    from scipy import ndimage as ndi

    pad = int(4 * sigma + 0.5) + 1  # as far as the blur reaches
    wide = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in at)
    g = ndi.gaussian_gradient_magnitude(plane[wide].astype(np.float32), sigma)
    return g[tuple(slice(s.start - w.start, s.stop - w.start) for s, w in zip(at, wide))]


def _long_mac(plane: np.ndarray, mask: np.ndarray, px: float) -> np.ndarray | None:
    """The whole MAC around ``mask`` at half its brightness, if ``mask`` holds only part of a stretched one."""
    from scipy import ndimage as ndi
    from skimage import measure

    bg = float(np.percentile(plane, 20))
    blob, _ = ndi.label(plane > bg + 0.5 * (float(np.median(plane[mask])) - bg))
    n = np.bincount(blob[mask])
    n[0] = 0
    if not n.any():
        return None
    blob = ndi.binary_fill_holes(blob == n.argmax())
    p = measure.regionprops(blob.astype(np.uint8))[0]
    stretched = p.axis_major_length > 1.6 * max(p.axis_minor_length, 1)
    size = p.area * px**2
    return blob if stretched and p.area > 1.3 * mask.sum() and size <= 400 and p.solidity > 0.8 and not _at_edge(blob, 2) else None


def find_macs(dapi, px: float, cfg: dict | None = None, z_um: float = 1.0) -> tuple[np.ndarray, pd.DataFrame]:
    """Every macronucleus of a DAPI stack: (label image, table; number = ``mac``)."""
    import cv2
    from scipy import ndimage as ndi
    from skimage import measure

    from . import cells

    dapi = np.asarray(dapi)
    dapi = dapi[None] if dapi.ndim == 2 else dapi
    mp, s = dapi.max(0), cells.settings(cfg)
    smooth = ndi.gaussian_filter(mp.astype(np.float32), 0.4 / px)
    bare, bg = _spots_off(smooth, px), float(np.percentile(smooth, 20))
    middles = []
    for r in measure.regionprops(measure.label(cells.macronuclei(dapi, px, s))):  # where they are: from the projection
        c = tuple(r.coords.T)
        kept, was = np.percentile(bare[c], 75) - bg, np.percentile(smooth[c], 75) - bg
        if kept < KEEP_LEVEL * was:
            continue
        m = np.zeros(mp.shape, bool)
        m[c] = bare[c] > bg + 0.6 * kept
        middles += [p.centroid for p in measure.regionprops(measure.label(_opened(m, 2.3 / px)))
                    if p.area * px**2 >= MIN_MAC_UM2]
    labels, rows = np.zeros(mp.shape, np.uint16), []
    planes, blurred = [], []
    for p in dapi if middles else []:
        q = cv2.GaussianBlur(p.astype(np.float32), (0, 0), 0.4 / px)
        blurred.append(q)
        planes.append(_uint16(cv2.GaussianBlur(_spots_off(q, px, MAC_SPOT_UM), (0, 0), 0.5 / px)))
    for k, (cy, cx) in enumerate(middles, 1):
        best = None
        for size in (MAC["box_um"], BIG_BOX_UM):
            engine, tries = _engine(cfg, px, z_um, **{**MAC, "box_um": size}), []
            for z, plane in enumerate(planes):  # FIJIDTA in every slice
                radius, _, _ = engine.first_circle(plane, cx + 0.5, cy + 0.5)
                box = engine.measure_box(plane, cx + 0.5, cy + 0.5, radius)
                m, at = _selection(box)
                if m is None:
                    continue
                tries.append({"z": z, "quality": engine.quality(box), "mask": m, "at": at, "corner": box.sel.corner,
                              "edge": _near_edge(m, at, mp.shape, 2),
                              "sharp": float(_steepness(dapi[z], at, 0.5 / px)[_rim(m)].mean()
                                             / max(blurred[z][at][m].mean(), 1))})
            if not tries:
                break
            best = max([t for t in tries if t["quality"] == "G"] or tries, key=lambda t: t["sharp"])
            if best["quality"] == "G" or best["edge"] or not best["corner"]:
                break
        if best is not None:
            best["mask"] = _in_image(best["mask"], best["at"], mp.shape)
        row = {"mac": k, "x": round(cx + 0.5, 1), "y": round(cy + 0.5, 1), "slice": 0, "quality": "B", "area_um2": 0.0}
        why = []
        m = np.zeros(mp.shape, bool)
        whole = _long_mac(planes[best["z"]], best["mask"], px) if best is not None and not best["edge"] else None
        if whole is not None and sum(whole[int(y), int(x)] for y, x in middles) == 1:
            best = {**best, "mask": whole}
            why.append("long MAC: outlined at half its brightness, not by FIJIDTA")
        if best is not None:
            taken = best["mask"] & (labels > 0)
            if taken.sum() > 0.05 * best["mask"].sum():
                why.append("overlaps MAC " + "+".join(map(str, np.unique(labels[taken]))))
            m = best["mask"] & (labels == 0)
        if not m.any():
            rows.append({**row, "check": "; ".join(why + ["no outline"])})
            continue
        labels[m] = k
        p = measure.regionprops(m.astype(np.uint8), intensity_image=dapi[best["z"]])[0]
        if best["edge"]:
            why.append("touches image edge")
        elif best["quality"] != "G":
            why.append("FIJIDTA rated it Bad")
        if p.solidity < 0.97 and not best["edge"]:
            why.append("not a smooth oval")
        if best["z"] in (0, len(dapi) - 1) and len(dapi) > 1:
            why.append("sharpest in the first or last slice")
        rows.append({**row, "x": round(p.centroid[1] + 0.5, 1), "y": round(p.centroid[0] + 0.5, 1),
                     "slice": best["z"] + 1, "quality": best["quality"], "area_um2": round(p.area * px**2, 2),
                     "length_um": round(p.axis_major_length * px, 2), "width_um": round(p.axis_minor_length * px, 2),
                     "angle": round(float(np.degrees(np.pi / 2 - p.orientation)), 1),  # of its length, clockwise from x
                     "solidity": round(p.solidity, 3), "mean_intensity": round(float(p.intensity_mean), 1),
                     "check": "; ".join(why)})
    return labels, pd.DataFrame(rows, columns=MAC_COLUMNS)


def seeds(macs: np.ndarray, table: pd.DataFrame, px: float) -> np.ndarray:
    """The MACs as seeds for the cells: a MAC that got no outline still counts, as a 1.5 µm disk at its middle."""
    out = macs.astype(np.int32)
    if len(table):
        yy, xx = np.mgrid[:macs.shape[0], :macs.shape[1]]
        for r in table[table["area_um2"] <= 0].itertuples():
            out[((yy + 0.5 - r.y) ** 2 + (xx + 0.5 - r.x) ** 2 <= (1.5 / px) ** 2) & (out == 0)] = r.mac
    return out


def find_mics(dapi, px: float, labels: np.ndarray, marks: pd.DataFrame | None, macs: np.ndarray,
              cfg: dict | None = None, z_um: float = 1.0) -> tuple[np.ndarray, pd.DataFrame]:
    """The micronuclei: (label image of the good ones, table of every spot tried; number = ``mic``)."""
    from scipy import ndimage as ndi

    from . import cells

    dapi = np.asarray(dapi)
    dapi = dapi[None] if dapi.ndim == 2 else dapi
    spots = cells.nuclei(dapi, px, labels, marks, cfg)
    spots = spots[(spots["kind"] == "MIC") & spots["counted"].astype(bool)]
    out, rows = np.zeros(dapi.shape[1:], np.uint16), []
    if not len(spots):
        return out, pd.DataFrame(columns=MIC_COLUMNS)
    planes = dapi.astype(np.float32)
    no_glow = np.stack([_uint16(p - _spots_off(ndi.gaussian_filter(p, 0.4 / px), px)) for p in planes])
    engine = _engine(cfg, px, z_um)
    far, (near_y, near_x) = ndi.distance_transform_edt(macs == 0, return_indices=True)
    for k, r in enumerate(spots.itertuples(), 1):
        y, x = int(r.y), int(r.x)
        z = int(no_glow[:, max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].mean((1, 2)).argmax()) + 1
        eb = engine.measure_eb(no_glow, r.x, r.y, z)
        m, at = _selection(eb["_box"])
        area = float(m.sum() * px**2) if m is not None else 0.0
        why = ["touches image edge"] if m is not None and _near_edge(m, at, out.shape, 0) else []
        if eb["Quality"] != "G":
            why.append("FIJIDTA rated it Bad")
        elif area < MIN_MIC_UM2:
            why.append("tiny: probably no MIC here")
        if not why:
            out[at][m] = k
        rows.append({"mic": k, "cell": int(r.cell), "mac": int(macs[near_y[y, x], near_x[y, x]]) if macs.any() else 0,
                     "x": round(eb["Center X"], 1), "y": round(eb["Center Y"], 1), "slice": int(eb["Slice"]),
                     "quality": eb["Quality"], "area_um2": round(area, 2),
                     "circularity": round(float(eb["circularity"]), 3), "mean_minus_glow": round(float(eb["Mean"]), 1),
                     "um_to_mac": round(float(far[y, x] * px), 2) if macs.any() else np.nan, "where": r.where,
                     "check": "; ".join(why)})
    return out, pd.DataFrame(rows, columns=MIC_COLUMNS)


def _place(table: pd.DataFrame, labels: np.ndarray, x: str, y: str) -> np.ndarray:
    from .cells import _pixel

    return labels[_pixel(table[x], table[y], labels.shape)] if len(table) else np.array([], int)


def cell_rows(labels: np.ndarray, px: float, macs: pd.DataFrame, mics: pd.DataFrame, marks: pd.DataFrame | None,
              results: pd.DataFrame | None, stacked=()) -> pd.DataFrame:
    """One row per cell: its size, MACs, MICs and EBs. Bad MIC outlines are left out; EB areas are FIJIDTAcc's Good ones.
    ``stacked``: cells on or under another (:func:`ebmn.cell_edge.stacked`). ``area_ok``: a whole cell that is not
    stacked, so its area can be used."""
    from skimage import measure

    from .cell_edge import CROWDED, crowding

    share = crowding(labels, px)
    marked = _place(marks, labels, "x", "y") if marks is not None else np.array([], int)
    measured = results is not None and {"User X", "User Y", "Quality", "Area"} <= set(results.columns)
    good = results[results["Quality"].astype(str) == "G"] if measured else None
    good_cell = _place(good, labels, "User X", "User Y") if measured else None
    fine = mics[mics["check"] == ""]
    rows = []
    for p in measure.regionprops(labels):
        k = p.label
        a, b, edge = macs[macs["cell"] == k], fine[fine["cell"] == k], _at_edge(labels == k)
        why = [] if edge else [w for w, odd in (("no MAC found", not len(a)), ("2+ MACs", len(a) > 1),
                                                ("no MIC outlined", not len(b)),
                                                ("stacked on another cell: area not real", k in stacked),
                                                ("check the MAC outline", a["check"].ne("").any())) if odd]
        crowded = share.get(k, 0) > CROWDED
        if crowded:
            why.append("crowded: borders are estimates")
        phase = dividing(a, b, px)
        if phase and not edge:
            why.append({"yes": "dividing: counted as one cell", "maybe": "long MAC: maybe dividing"}[phase])
        eb = good.loc[good_cell == k, "Area"].astype(float) if measured else None
        rows.append({"cell": k, "x": round(p.centroid[1] + 0.5, 1), "y": round(p.centroid[0] + 0.5, 1),
                     "area_um2": round(p.area * px**2, 1), "length_um": round(p.axis_major_length * px, 1),
                     "width_um": round(p.axis_minor_length * px, 1), "touches_image_edge": edge, "crowded": crowded,
                     "stacked": k in stacked, "dividing": phase, "area_ok": not edge and k not in stacked and len(a) == 1,
                     "macs": len(a), "mac_area_um2": round(a["area_um2"].sum(), 2), "mics": len(b),
                     "mic_area_um2": round(b["area_um2"].sum(), 2), "ebs_marked": int((marked == k).sum()),
                     "ebs_good": len(eb) if measured else pd.NA,
                     "eb_mean_area_um2": round(eb.mean(), 3) if measured and len(eb) else np.nan, "check": "; ".join(why)})
    return pd.DataFrame(rows, columns=CELL_COLUMNS)


def dividing(macs: pd.DataFrame, mics: pd.DataFrame, px: float) -> str:
    """"yes": one stretched MAC with a MIC beside it, at least 1 µm off, towards each of its ends (the lab's "happy face");
    "maybe": the stretched MAC alone; else "". ``macs``, ``mics``: one cell's rows."""
    if len(macs) != 1:
        return ""
    r = macs.iloc[0]
    if not r["area_um2"] or r["length_um"] < LONG_MAC * r["width_um"]:
        return ""
    along = [(x - r["x"]) * np.cos(np.radians(r["angle"])) + (y - r["y"]) * np.sin(np.radians(r["angle"]))
             for x, y, off in zip(mics["x"], mics["y"], mics["um_to_mac"]) if off >= 1]
    far = 0.25 * r["length_um"] / px
    return "yes" if along and min(along) < -far and max(along) > far else "maybe"


def _not_mics(marks: pd.DataFrame | None, results: pd.DataFrame | None) -> pd.DataFrame | None:
    """The EB marks without those the MIC check flagged (signal in the MIC channel): those spots may be MICs."""
    if marks is None or results is None or not {"MIC check", "User X", "User Y"} <= set(results.columns):
        return marks
    mic = results[results["MIC check"].astype(str).str.startswith("MIC")]
    near = [bool((np.hypot(mic["User X"] - x, mic["User Y"] - y) <= 1).any()) for x, y in zip(marks["x"], marks["y"])]
    return marks[~np.array(near, bool)]


def _write_labels(f, labels: np.ndarray, px: float):
    import tifffile

    tifffile.imwrite(f, labels, imagej=True, resolution=(1 / px, 1 / px), metadata={"unit": "micron"}, compression="zlib")


def save_macs(ws, path, macs: np.ndarray, table: pd.DataFrame, px: float):
    d = ws.image_dir(path)
    _write_labels(d / "macs.tif", macs, px)
    table.to_csv(d / "macs.csv", index=False)


def load_labels(ws, path, name: str, shape=None) -> np.ndarray | None:
    """``macs.tif`` or ``mics.tif`` of an image (``name``: macs / mics); None if missing or of another size."""
    import tifffile

    f = ws.root / "images" / ws.image_id(path) / f"{name}.tif"
    a = tifffile.imread(f) if f.exists() else None
    return None if a is None or (shape is not None and a.shape != tuple(shape)) else a


def measure(ws, path, dapi, px: float, z_um: float | None = None, cfg: dict | None = None,
            marks: pd.DataFrame | None = None, macs: tuple[np.ndarray, pd.DataFrame] | None = None, dic=None) -> pd.DataFrame:
    """MACs, MICs and EBs of every saved cell of one image; saved beside its cells (outlines are only read).
    ``macs``: :func:`find_macs`' answer, if it is known already. ``dic``: the DIC stack, to tell stacked cells."""
    from . import cell_edge

    labels, _ = ws.load_cells(path)
    if labels is None:
        raise ValueError("no cells saved yet: Find cells first")
    dapi, z_um = np.asarray(dapi), z_um or 1.0
    if labels.shape != dapi.shape[-2:]:
        raise ValueError(f"cells.tif is {labels.shape}, the image {dapi.shape[-2:]}")
    labels = labels.astype(np.int32)
    marks = marks if marks is not None else ws.load_marks(path)
    results = ws.load_results(path)
    mac_labels, mac_table = macs or find_macs(dapi, px, cfg, z_um)
    mac_table = mac_table.copy()
    inside = _place(marks, mac_labels, "x", "y") if marks is not None else np.array([], int)
    for i, r in mac_table.iterrows():
        n = np.bincount(labels[mac_labels == r["mac"]], minlength=1)
        cell = int(n.argmax()) if n.sum() else int(_place(mac_table.loc[[i]], labels, "x", "y")[0])
        ebs = int((inside == r["mac"]).sum())
        more = [w for w, odd in ((f"{ebs} EB mark(s) inside", ebs), ("in no cell", not cell)) if odd]
        mac_table.loc[i, ["cell", "ebs_marked_inside", "check"]] = [cell, ebs, "; ".join([x for x in [r["check"]] if x] + more)]
    mic_labels, mic_table = find_mics(dapi, px, labels, _not_mics(marks, results), mac_labels, cfg, z_um)
    stacked = cell_edge.stacked(labels, dic, dapi, px, mac_labels) if dic is not None else ()
    table = cell_rows(labels, px, mac_table, mic_table, marks, results, stacked)
    save_macs(ws, path, mac_labels, mac_table, px)
    d = ws.image_dir(path)
    _write_labels(d / "mics.tif", mic_labels, px)
    mic_table.to_csv(d / "mics.csv", index=False)
    table.to_csv(d / "whole_cells.csv", index=False)
    return table


def collect(ws) -> pd.DataFrame:
    """``results/whole_cells.csv``: every image's cells, with ``image_id``."""
    frames = []
    for f in sorted((ws.root / "images").glob("*/whole_cells.csv")):
        t = pd.read_csv(f, keep_default_na=False)
        t.insert(0, "image_id", f.parent.name)
        frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["image_id", *CELL_COLUMNS])
    out = pd.concat(frames, ignore_index=True)
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(ws.results_dir / "whole_cells.csv", index=False)
    return out
