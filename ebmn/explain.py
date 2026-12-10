"""See how FIJIDTAcc measured each EB, drawn from your own data (look-only; nothing here changes a result).

- :func:`gallery`: every measured EB of an image (or a group) as tiles sorted by size, with FIJIDTAcc's
  outline, area and quality, on one intensity scale (like the thesis figures).
- :func:`explain_gif`: one EB step by step: the slices FIJIDTAcc looked through, its 8 derivative lines,
  the threshold as a plane through the intensity mountain, and the final selection.

The threshold, area, slice and quality shown are FIJIDTAcc's own numbers from the results table. The
outline is redrawn from that threshold on the same slice (exact without Watershed; with Watershed it is
redrawn with a similar split and marked as approximate). The 8 lines are recomputed here with
FIJIDTAcc's rules (``DerivativeThresh``) to show how such a threshold arises.
"""

from __future__ import annotations

import io as _io
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import matplotlib.lines  # noqa: F401
import matplotlib.patches  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

BG, FG, ACCENT, GOOD, WARN, BAD = "#262930", "#e6e6e6", "#6ab0ff", "#5fd068", "#f0a030", "#ff6b6b"
FIRE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "fire", ["#000000", "#20007a", "#7a00a8", "#d4145a", "#f8641a", "#fdb515", "#ffffff"])
QUALITY_COLOR = {"G": GOOD, "B": BAD, "S": "#ffd84a"}
DEFAULTS = {"box_um": 8.5, "line_width_um": 0.85, "z_search_um": 9.0}
_STYLE = {"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
          "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#555", "font.size": 9}


def _settings(cfg: dict | None) -> dict:
    f = (cfg or {}).get("fijidtacc", cfg or {})
    return {k: float(f.get(k, v)) for k, v in DEFAULTS.items()}


# ------------------------------------------------------------------------------------------ the numbers
def dta_lines(box: np.ndarray, pixel_um: float, box_um: float = 8.5, line_um: float = 0.85):
    """FIJIDTAcc's derivative threshold analysis (``DerivativeThresh`` + ``derivative``): 8 lines from
    the box centre at 0.785 rad steps (the first points left), each box/2 long and ``line_um`` wide;
    on each profile the steepest drop (central difference) before the slope turns flat or up, and the
    intensity there. Returns (lines, mean of the non-zero intensities)."""
    n = box.shape[0]
    c = n / 2
    L = int(round(box_um / 2 / pixel_um))
    half = int(round(line_um / pixel_um)) // 2
    out = []
    for i in range(8):
        ang = 0.785 * i
        dx, dy = -np.cos(ang), -np.sin(ang)
        t = np.arange(L + 1)
        prof = np.zeros(len(t))
        for o in range(-half, half + 1):  # average across the line width
            px_, py_ = c + t * dx - o * dy, c + t * dy + o * dx
            prof += ndi.map_coordinates(box, [py_ - 0.5, px_ - 0.5], order=1, mode="nearest")
        prof /= 2 * half + 1
        big, k_at = 0.0, 0
        for k in range(1, len(prof) - 1):
            der = (prof[k + 1] - prof[k - 1]) / (2 * pixel_um)
            if der < big:
                big, k_at = der, k
            if big < 0 and der >= 0:
                break
        out.append(dict(angle=ang, dx=dx, dy=dy, prof=prof, k=k_at, intensity=float(prof[k_at]) if k_at else 0.0))
    vals = [o["intensity"] for o in out if o["intensity"]]
    return out, float(np.mean(vals)) if vals else 0.0


def selection(box: np.ndarray, threshold: float, watershed: bool = False, pixel_um: float = 0.17) -> np.ndarray:
    """Pixels at or above ``threshold`` connected to the box centre; with ``watershed`` the object is
    split at narrow necks (distance-map watershed, like ImageJ's binary Watershed) and the centre's
    piece is kept."""
    c = (box.shape[0] // 2, box.shape[1] // 2)
    lab, _ = ndi.label(box >= threshold)
    if not lab[c]:
        near = np.bincount(lab[max(c[0] - 3, 0):c[0] + 4, max(c[1] - 3, 0):c[1] + 4].ravel())
        near[0] = 0
        if not near.any():
            return np.zeros(box.shape, bool)
        mask = lab == near.argmax()
    else:
        mask = lab == lab[c]
    if watershed and mask.any():
        from skimage.feature import peak_local_max
        from skimage.segmentation import watershed as ws

        dist = ndi.distance_transform_edt(mask)
        peaks = peak_local_max(dist, min_distance=max(2, int(0.5 / pixel_um)), labels=mask.astype(int),
                               exclude_border=False)
        if len(peaks) > 1:
            markers = np.zeros(mask.shape, int)
            markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
            seg = ws(-dist, markers, mask=mask)
            keep = seg[c] or np.bincount(seg[max(c[0] - 3, 0):c[0] + 4, max(c[1] - 3, 0):c[1] + 4].ravel())[1:].argmax() + 1
            mask = seg == keep
    return mask


def _box_at(plane: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    """A (2·half)² box centred on (cx, cy), padded with the edge value where it leaves the image."""
    plane = np.asarray(plane)
    ys = np.clip(np.arange(cy - half, cy + half), 0, plane.shape[0] - 1)
    xs = np.clip(np.arange(cx - half, cx + half), 0, plane.shape[1] - 1)
    return plane[np.ix_(ys, xs)].astype(float)


@dataclass
class EBView:
    row: pd.Series
    box: np.ndarray
    mask: np.ndarray
    threshold: float
    pixel_um: float
    slice: int  # 1-based, FIJIDTAcc's chosen slice
    exact: bool  # outline matches FIJIDTAcc's area
    slices: list = field(default_factory=list)  # [(1-based slice, box)] around the mark

    @property
    def area(self) -> float:
        return float(self.row["Area"])


def eb_view(dapi, row: pd.Series, pixel_um: float, cfg: dict | None = None, z_um: float | None = None) -> EBView:
    """Cut FIJIDTAcc's EB box out of the DAPI stack (Z, Y, X) at the slice and centre it chose."""
    s = _settings(cfg)
    half = int(round(s["box_um"] / pixel_um / 2))
    cx, cy = int(float(row["Center X"])), int(float(row["Center Y"]))  # ImageJ pixel centres are +0.5
    z = int(row["Slice"])
    nz = dapi.shape[0]
    box = _box_at(dapi[min(max(z - 1, 0), nz - 1)], cx, cy, half)
    thr = float(row.get("EB Threshold", np.nan))
    if not np.isfinite(thr):
        thr = dta_lines(box, pixel_um, s["box_um"], s["line_width_um"])[1]
    ws_flag = bool(int(float(row.get("watershed", 0) or 0)))
    mask = selection(box, thr, ws_flag, pixel_um)
    exact = str(row.get("Quality", "")) == "preview" or abs(mask.sum() * pixel_um ** 2 - float(row["Area"])) <= max(0.02 * float(row["Area"]), 1.5 * pixel_um ** 2)
    user = int(float(row.get("User Slice", z)))
    # FIJIDTAcc's checkSlices: an odd number of slices covering z_search_um, centred on the mark
    n_sl = int(np.floor(s["z_search_um"] / (z_um or 1.0)))
    flank = max((n_sl - 1 if n_sl % 2 == 0 else n_sl) // 2, 1)
    lo, hi = max(1, user - flank), min(nz, user + flank)
    slices = [(k, _box_at(dapi[k - 1], cx, cy, half)) for k in range(lo, hi + 1)]
    return EBView(row, box, mask, thr, pixel_um, z, exact, slices)


def preview_row(dapi, x: float, y: float, user_slice: int, pixel_um: float, cfg: dict | None = None,
                z_um: float | None = None, mark: int = 1) -> pd.Series:
    """A stand-in results row for one mark *before* FIJIDTAcc has run: the brightest slice and pixel near
    the mark and a threshold from the 8 lines, all recomputed here (``Quality`` = "preview")."""
    s = _settings(cfg)
    nz = dapi.shape[0]
    n_sl = int(np.floor(s["z_search_um"] / (z_um or 1.0)))
    flank = max((n_sl - 1 if n_sl % 2 == 0 else n_sl) // 2, 1)
    r = max(1, int(round(0.5 / pixel_um)))
    cx, cy = int(x), int(y)
    best = (-1.0, user_slice, cx, cy)
    for z in range(max(1, user_slice - flank), min(nz, user_slice + flank) + 1):
        win = _box_at(dapi[z - 1], cx, cy, r)
        k = int(np.argmax(win))
        val = float(win.flat[k])
        if val > best[0]:
            best = (val, z, cx - r + k % win.shape[1], cy - r + k // win.shape[1])
    _, z, hx, hy = best
    half = int(round(s["box_um"] / pixel_um / 2))
    box = _box_at(dapi[z - 1], hx, hy, half)
    thr = dta_lines(box, pixel_um, s["box_um"], s["line_width_um"])[1]
    mask = selection(box, thr, False, pixel_um)
    return pd.Series({"Mark": mark, "Quality": "preview", "Area": mask.sum() * pixel_um ** 2,
                      "Mean": float(box[mask].mean()) if mask.any() else np.nan, "EB Threshold": thr,
                      "watershed": 0, "circularity": np.nan, "Center X": hx + 0.5, "Center Y": hy + 0.5,
                      "Slice": z, "User Slice": user_slice})


# ------------------------------------------------------------------------------------------- pictures
def _frame(fig) -> Image.Image:
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _outline(ax, mask, color, lw=1.4):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def _tile(dapi, row: pd.Series, pixel_um: float, cfg, z_um, context_um: float | None):
    """(image, mask or None, box half-size in tile px) for one measured EB, optionally in a bigger context box."""
    v = eb_view(dapi, row, pixel_um, cfg, z_um)
    if not context_um or context_um <= _settings(cfg)["box_um"]:
        return v, v.box, v.mask, None
    half_c = int(round(context_um / pixel_um / 2))
    half = v.box.shape[0] // 2
    cx, cy = int(float(row["Center X"])), int(float(row["Center Y"]))
    img = _box_at(dapi[min(max(v.slice - 1, 0), dapi.shape[0] - 1)], cx, cy, half_c)
    mask = np.zeros(img.shape, bool)
    o = half_c - half
    mask[o:o + 2 * half, o:o + 2 * half] = v.mask
    return v, img, mask, (o, 2 * half)


def _draw_tile(ax, img, mask, color, vmin, vmax, box=None, scale_um=None, pixel_um=None):
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
    if mask is not None:
        _outline(ax, mask, color, 1.1)
    if box is not None:  # where FIJIDTAcc's EB box sits inside the context
        o, w = box
        ax.add_patch(Rectangle((o - 0.5, o - 0.5), w, w, fill=False, ec="#9fc3ff", lw=0.7, ls="--"))
    if scale_um and pixel_um:
        nb = img.shape[0]
        L = scale_um / pixel_um
        ax.add_patch(Rectangle((nb - 0.06 * nb - L, nb - 0.09 * nb), L, 0.03 * nb, color="white"))
        ax.text(nb - 0.06 * nb - L / 2, nb - 0.1 * nb, f"{scale_um:g} µm", color="white", fontsize=6, ha="center")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(color)


def _scale_for(context_um: float | None, box_um: float) -> float:
    span = context_um or box_um
    return 1 if span <= 12 else 5 if span <= 40 else 10


def gallery(dapi_by_label: dict, results: pd.DataFrame, pixel_um: float, dst: str | Path,
            cfg: dict | None = None, title: str = "", per_row: int = 8, max_ebs: int = 64,
            z_um: float | None = None, context_um: float | None = None) -> Path:
    """EB tiles sorted by area (largest first): FIJIDTAcc's outline in its quality colour, the area above,
    one shared intensity scale. ``dapi_by_label`` maps each results ``Label`` (or None for all) to a
    DAPI stack (Z, Y, X). ``context_um``: show a bigger box around each EB (FIJIDTAcc's box dashed)."""
    rows = results.sort_values("Area", ascending=False).head(max_ebs)
    tiles = []
    for _, r in rows.iterrows():
        dapi = dapi_by_label.get(str(r.get("Label", "")))
        if dapi is None:
            dapi = dapi_by_label.get(None)
        if dapi is not None:
            tiles.append(_tile(dapi, r, pixel_um, cfg, z_um, context_um))
    if not tiles:
        raise ValueError("No measured EBs to show.")
    allpix = np.concatenate([t[0].box.ravel() for t in tiles])
    vmin, vmax = float(np.percentile(allpix, 1)), float(np.percentile(allpix, 99.8))
    box_um = _settings(cfg)["box_um"]
    labels = [(f"{t[0].area:.2f} µm²" + ("" if t[0].exact else "*"), f"#{int(t[0].row.get('Mark', i + 1))} "
               f"{str(t[0].row.get('Quality', ''))[:1]}", QUALITY_COLOR.get(str(t[0].row.get("Quality", ""))[:1], ACCENT))
              for i, t in enumerate(tiles)]
    note = ("* split by Watershed: outline redrawn approximately; area is FIJIDTAcc's"
            if not all(t[0].exact for t in tiles) else "")
    head = ((title + "   " if title else "") + f"{len(tiles)} EBs, largest first; outline = FIJIDTAcc's selection "
            "(green good, red bad, yellow saturated)" + (f"; {context_um:g} µm context, dashed = EB box"
                                                        if context_um and context_um > box_um else ""))
    return _tile_figure([(t[1], t[2], t[3]) for t in tiles], labels, vmin, vmax, dst, head, note, per_row,
                        _scale_for(context_um, box_um), pixel_um)


def _tile_figure(tiles, labels, vmin, vmax, dst, head, note="", per_row=8, scale_um=1, pixel_um=None) -> Path:
    ncol = min(per_row, len(tiles))
    nrow = int(np.ceil(len(tiles) / ncol))
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(1.15 * ncol + 1.0, 1.35 * nrow + 0.9))
        W, H = fig.get_size_inches()
        for i, ((img, mask, box), (top, corner, color)) in enumerate(zip(tiles, labels)):
            ax = fig.add_axes([(0.15 + (i % ncol) * 1.15) / W, 1 - (0.75 + (i // ncol + 1) * 1.35) / H,
                               1.05 / W, 1.05 / H])
            _draw_tile(ax, img, mask, color, vmin, vmax, box, scale_um if i == 0 else None, pixel_um)
            ax.set_title(top, fontsize=8, pad=2)
            ax.text(0.03, 0.97, corner, color="white", fontsize=6.5, ha="left", va="top", transform=ax.transAxes)
        bar = fig.add_axes([(0.3 + ncol * 1.15) / W, 1 - (0.75 + nrow * 1.35) / H, 0.12 / W, (nrow * 1.35 - 0.3) / H])
        bar.imshow(np.linspace(1, 0, 100)[:, None], cmap="gray", aspect="auto")
        bar.set_xticks([])
        bar.set_yticks([0, 99])
        bar.set_yticklabels([f"{vmax:.0f}", f"{vmin:.0f}"], fontsize=7)
        bar.yaxis.tick_right()
        fig.text(0.15 / W, 1 - 0.3 / H, head, fontsize=8.5, va="top")
        if note:
            fig.text(0.15 / W, 1 - 0.55 / H, note, fontsize=7, color="#aaa", va="top")
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=110, facecolor=BG)
        plt.close(fig)
    return dst


def marks_gallery(dapi, marks: pd.DataFrame, pixel_um: float, dst: str | Path, cfg: dict | None = None,
                  title: str = "", context_um: float | None = None, per_row: int = 8, max_marks: int = 64) -> Path:
    """Before measuring: every mark as a tile on its own slice, so they can be reviewed side by side."""
    box_um = _settings(cfg)["box_um"]
    span = max(context_um or box_um, box_um)
    half_c, half = int(round(span / pixel_um / 2)), int(round(box_um / pixel_um / 2))
    tiles, labels = [], []
    for i, (_, m) in enumerate(marks.head(max_marks).iterrows(), 1):
        z = int(m["slice"])
        img = _box_at(dapi[min(max(z - 1, 0), dapi.shape[0] - 1)], int(m["x"]), int(m["y"]), half_c)
        box = (half_c - half, 2 * half) if span > box_um else None
        tiles.append((img, None, box))
        src = str(m.get("source", ""))
        labels.append((f"#{i}  slice {z}", "CNN" if src == "cnn" else "", ACCENT))
    if not tiles:
        raise ValueError("No marks to show.")
    allpix = np.concatenate([t[0].ravel() for t in tiles])
    vmin, vmax = float(np.percentile(allpix, 1)), float(np.percentile(allpix, 99.8))
    head = (title + "   " if title else "") + f"{len(tiles)} marks on their slices, in marking order" + (
        f"; {span:g} µm context, dashed = FIJIDTAcc's EB box" if span > box_um else "")
    return _tile_figure(tiles, labels, vmin, vmax, dst, head, "", per_row, _scale_for(span, box_um), pixel_um)


def _overview(ax, plane, ebs: pd.DataFrame, pixel_um: float, label: str):
    """A small picture of the whole image with its EBs circled in their quality colour."""
    plane = np.asarray(plane, float)
    step = max(1, int(np.ceil(max(plane.shape) / 260)))
    small = plane[::step, ::step]
    lo, hi = np.percentile(small, [1, 99.7])
    ax.imshow(small, cmap="gray", vmin=lo, vmax=hi)
    for _, e in ebs.iterrows():
        col = QUALITY_COLOR.get(str(e.get("Quality", ""))[:1], ACCENT)
        ax.add_patch(matplotlib.patches.Circle((float(e["Center X"]) / step, float(e["Center Y"]) / step),
                                               max(3.0, 2.0 / pixel_um / step), fill=False, ec=col, lw=0.9))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(label, fontsize=7, pad=2)


def group_gallery(sections: list[dict], load, dst: str | Path, cfg: dict | None = None,
                  per_group: int = 16, per_row: int = 8, images_per_group: int = 6, pick: str = "spread",
                  context_um: float | None = None, measure: str = "Area") -> Path:
    """Strains side by side. ``sections``: ``[{"group": name, "ebs": DataFrame with image_id + FIJIDTAcc
    columns}]``; ``load(image_id) -> (dapi, pixel_um, z_um, short name)``. Each group gets small
    overviews of its images (EBs circled) and EB tiles tagged with the image they come from. ``pick``:
    "spread" = evenly across the sorted sizes (shows the distribution), "largest" = biggest first."""
    box_um = _settings(cfg)["box_um"]
    cache: dict = {}

    def get(iid):
        if iid not in cache:
            cache[iid] = load(iid)
        return cache[iid]

    blocks = []
    for sec in sections:
        ebs = sec["ebs"].sort_values(measure, ascending=False).reset_index(drop=True)
        if ebs.empty:
            continue
        ids = list(dict.fromkeys(ebs["image_id"].astype(str)))
        letters = {iid: _letter(k) for k, iid in enumerate(ids)}
        if pick == "spread" and len(ebs) > per_group:
            take = np.unique(np.round(np.linspace(0, len(ebs) - 1, per_group)).astype(int))
        else:
            take = np.arange(min(per_group, len(ebs)))
        tiles = []
        for _, r in ebs.iloc[take].iterrows():
            dapi, px, z_um, _ = get(str(r["image_id"]))
            v, img, mask, box = _tile(dapi, r, px, cfg, z_um, context_um)
            tiles.append((img, mask, box, f"{float(r[measure]):.2f}" + (" µm²" if measure == "Area" else ""),
                          f"{letters[str(r['image_id'])]}#{int(r.get('Mark', 0))}",
                          QUALITY_COLOR.get(str(r.get("Quality", ""))[:1], ACCENT), px))
        overviews = []
        for iid in ids[:images_per_group]:
            dapi, px, z_um, name = get(iid)
            sub = ebs[ebs["image_id"].astype(str) == iid]
            z = int(sub["Slice"].median())
            overviews.append((np.asarray(dapi[min(max(z - 1, 0), dapi.shape[0] - 1)]), sub, px,
                              f"{letters[iid]}: {name[:22]} ({len(sub)})"))
        good = ebs[ebs["Quality"].astype(str).str[:1] == "G"] if "Quality" in ebs else ebs
        head = (f"{sec['group']}: {len(ids)} images, {len(ebs)} EBs, mean area "
                f"{good['Area'].mean():.2f} µm² (good)" + (f", showing {len(tiles)} {'across the size range' if pick == 'spread' else 'largest'}"
                                                         if len(ebs) > len(tiles) else ""))
        blocks.append((head, overviews, tiles, len(ids) - len(overviews)))
    if not blocks:
        raise ValueError("No measured EBs in these groups.")
    allpix = np.concatenate([t[0].ravel() for b in blocks for t in b[2]])
    vmin, vmax = float(np.percentile(allpix, 1)), float(np.percentile(allpix, 99.8))
    ncol = per_row
    ov_h, tile_w, tile_h = 1.55, 1.15, 1.32
    heights = [0.45 + ov_h + int(np.ceil(len(b[2]) / ncol)) * tile_h + 0.25 for b in blocks]
    with plt.rc_context(_STYLE):
        W = 0.3 + ncol * tile_w + 0.8
        fig = plt.figure(figsize=(W, sum(heights) + 0.6))
        H = fig.get_size_inches()[1]
        y = 0.45
        fig.text(0.15 / W, 1 - 0.2 / H, "EBs by group, one intensity scale for all; tile tag = image letter and mark; "
                 "outline = FIJIDTAcc's selection (green good, red bad, yellow saturated)", fontsize=8, va="top")
        for (head, overviews, tiles, more), h in zip(blocks, heights):
            fig.add_artist(matplotlib.lines.Line2D([0.1 / W, 1 - 0.1 / W], [1 - (y - 0.05) / H] * 2, color="#555", lw=0.8))
            fig.text(0.15 / W, 1 - (y + 0.05) / H, head, fontsize=9.5, va="top", weight="bold")
            for k, (plane, sub, px, lab) in enumerate(overviews):
                ax = fig.add_axes([(0.15 + k * 1.55) / W, 1 - (y + 0.35 + ov_h - 0.1) / H, 1.45 / W, (ov_h - 0.3) / H])
                _overview(ax, plane, sub, px, lab)
            if more:
                fig.text((0.2 + len(overviews) * 1.55) / W, 1 - (y + 0.9) / H, f"+{more} more images", fontsize=7.5,
                         color="#aaa")
            for i, (img, mask, box, top, corner, color, px) in enumerate(tiles):
                ax = fig.add_axes([(0.15 + (i % ncol) * tile_w) / W,
                                   1 - (y + 0.35 + ov_h + (i // ncol + 1) * tile_h) / H, 1.05 / W, 1.05 / H])
                _draw_tile(ax, img, mask, color, vmin, vmax, box, _scale_for(context_um, box_um) if i == 0 else None, px)
                ax.set_title(top, fontsize=7.5, pad=2)
                ax.text(0.03, 0.97, corner, color="white", fontsize=6.5, ha="left", va="top", transform=ax.transAxes)
            y += h
        bar = fig.add_axes([(0.3 + ncol * tile_w) / W, 1 - (0.45 + heights[0] - 0.3) / H, 0.12 / W, (heights[0] - 0.9) / H])
        bar.imshow(np.linspace(1, 0, 100)[:, None], cmap="gray", aspect="auto")
        bar.set_xticks([])
        bar.set_yticks([0, 99])
        bar.set_yticklabels([f"{vmax:.0f}", f"{vmin:.0f}"], fontsize=7)
        bar.yaxis.tick_right()
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=100, facecolor=BG)
        plt.close(fig)
    return dst


def _letter(k: int) -> str:
    s = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        s = chr(65 + r) + s
    return s


def explain_gif(dapi, row: pd.Series, pixel_um: float, dst: str | Path, cfg: dict | None = None,
                z_um: float | None = None) -> Path:
    """One EB, step by step, as an animated GIF."""
    s = _settings(cfg)
    v = eb_view(dapi, row, pixel_um, cfg, z_um)
    lines, mean_lines = dta_lines(v.box, pixel_um, s["box_um"], s["line_width_um"])
    n = v.box.shape[0]
    c = n / 2
    vmax = float(max(np.percentile(v.box, 99.9), v.threshold * 1.2))
    preview = str(row.get("Quality", "")) == "preview"
    q = "" if preview else str(row.get("Quality", ""))[:1]
    qname = {"G": "good", "B": "bad", "S": "saturated"}.get(q, q)
    mark = int(row.get("Mark", 0))
    head = f"EB #{mark}" + (" (preview)" if preview else "")
    frames = []
    with plt.rc_context(_STYLE):
        # 1. the slices around the mark
        k = len(v.slices)
        fig = plt.figure(figsize=(7.2, 3.6))
        for i, (zs, b) in enumerate(v.slices):
            ax = fig.add_axes([0.02 + i * 0.96 / max(k, 1), 0.3, 0.96 / max(k, 1) - 0.01, 0.45])
            ax.imshow(b, cmap=FIRE, vmin=0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            chosen = zs == v.slice
            for sp in ax.spines.values():
                sp.set_color(GOOD if chosen else "#555")
                sp.set_linewidth(2.5 if chosen else 0.6)
            ax.set_title(f"{zs}", fontsize=8, color=GOOD if chosen else FG)
        fig.text(0.5, 0.15, (f"The brightest of these slices near your mark is slice {v.slice}" if preview else
                             f"FIJIDTAcc searched these slices around your mark and measured on slice {v.slice}\n"
                             "(the brightest good selection)"), ha="center", fontsize=9, color=GOOD)
        fig.suptitle(f"{head}: which slice?", fontsize=11)
        frames += [_frame(fig)] * 3
        # 2. the 8 lines
        for i in range(9):
            fig = plt.figure(figsize=(7.2, 3.6))
            a = fig.add_axes([0.02, 0.08, 0.38, 0.76])
            a.imshow(v.box, cmap="gray", vmin=0, vmax=vmax)
            a.axis("off")
            for j, ln in enumerate(lines[:i + 1]):
                cur = j == i
                L = len(ln["prof"]) - 1
                a.plot([c - 0.5, c - 0.5 + L * ln["dx"]], [c - 0.5, c - 0.5 + L * ln["dy"]],
                       color=WARN if cur else ACCENT, lw=3 if cur else 1.3, alpha=0.9 if cur else 0.6)
                if ln["k"]:
                    a.plot(c - 0.5 + ln["k"] * ln["dx"], c - 0.5 + ln["k"] * ln["dy"], "o", color=GOOD, ms=4)
            a.set_title(f"slice {v.slice}, {s['box_um']:g} µm box", fontsize=9)
            p = fig.add_axes([0.48, 0.18, 0.33, 0.62])
            dist = np.arange(len(lines[0]["prof"])) * pixel_um
            if i < 8:
                ln = lines[i]
                p.plot(dist, ln["prof"], color=WARN, lw=1.5)
                if ln["k"]:
                    p.plot(dist[ln["k"]], ln["prof"][ln["k"]], "o", color=GOOD, ms=6)
                p.set_title(f"line {i + 1}: steepest drop at {ln['intensity']:.0f}", fontsize=9)
            else:
                for ln in lines:
                    p.plot(dist, ln["prof"], color=ACCENT, lw=0.8, alpha=0.6)
                p.axhline(v.threshold, color=GOOD, ls="--", lw=1.5)
                p.set_title(f"{'threshold (mean)' if preview else 'FIJIDTAcc' + chr(39) + 's threshold'}: "
                            f"{v.threshold:.0f}", fontsize=9, color=GOOD)
            p.set_ylim(0, vmax * 1.05)
            p.set_xlabel("µm from the centre", fontsize=8)
            p.tick_params(labelsize=7)
            t = fig.add_axes([0.84, 0.18, 0.15, 0.62])
            t.axis("off")
            rows = [f"{j + 1}  {ln['intensity']:6.0f}" for j, ln in enumerate(lines[:i + 1])]
            extra = (f"\n\nmean {mean_lines:6.0f}" + ("" if preview else f"\nFIJIDTAcc {v.threshold:4.0f}")) if i == 8 else ""
            t.text(0, 1, "line intensity\n" + "\n".join(rows) + extra, va="top", fontsize=7.5, family="monospace")
            fig.suptitle(f"{head}: 8 lines find the edge (derivative threshold analysis)", fontsize=11)
            frames.append(_frame(fig))
        frames += [frames[-1]] * 2
        # 3. the threshold as a plane through the intensity mountain
        yy, xx = np.mgrid[:n, :n]
        for i in range(10):
            fig = plt.figure(figsize=(7.2, 3.6))
            ax = fig.add_axes([-0.05, 0.0, 0.62, 0.95], projection="3d")
            ax.set_facecolor(BG)
            ax.plot_surface(xx, yy, v.box, cmap=FIRE, vmin=0, vmax=vmax, linewidth=0, antialiased=False)
            ax.plot_surface(xx, yy, np.full_like(v.box, v.threshold), color=GOOD, alpha=0.25, linewidth=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.tick_params(labelsize=7)
            ax.set_zlim(0, vmax * 1.05)
            for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
                a_.set_pane_color((0.15, 0.16, 0.19, 1))
            ax.view_init(elev=28, azim=-70 + 4 * i)
            b = fig.add_axes([0.6, 0.15, 0.36, 0.7])
            b.imshow(v.box, cmap=FIRE, vmin=0, vmax=vmax)
            _outline(b, v.mask, "white")
            b.axis("off")
            b.set_title(f"everything above {v.threshold:.0f} is the EB", fontsize=9)
            fig.suptitle(f"{head}: the threshold as a plane", fontsize=11)
            frames.append(_frame(fig))
        # 4. the result
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.04, 0.08, 0.4, 0.8])
        a.imshow(v.box, cmap="gray", vmin=0, vmax=vmax)
        _outline(a, v.mask, QUALITY_COLOR.get(q, ACCENT), 2)
        a.add_patch(Rectangle((n - 2 - 1 / pixel_um, n - 4), 1 / pixel_um, 1.2, color="white"))
        a.text(n - 2 - 0.5 / pixel_um, n - 5, "1 µm", color="white", fontsize=7, ha="center")
        a.axis("off")
        t = fig.add_axes([0.5, 0.1, 0.48, 0.78])
        t.axis("off")
        lines_txt = [f"quality      {'(FIJIDTAcc decides)' if preview else qname}", f"area         {float(row['Area']):.3f} µm²",
                     f"mean         {float(row.get('Mean', np.nan)):.0f}",
                     f"circularity  {float(row.get('circularity', np.nan)):.3f}",
                     f"threshold    {v.threshold:.0f}", f"slice        {v.slice}",
                     f"Watershed    {'yes' if int(float(row.get('watershed', 0) or 0)) else 'no'}"]
        t.text(0, 1, "\n".join(lines_txt), va="top", fontsize=10.5, family="monospace",
               color=QUALITY_COLOR.get(q, FG))
        if preview:
            t.text(0, 0.05, "Preview recomputed in the app while FIJIDTAcc runs.\nFIJIDTAcc's own numbers replace it "
                   "when it finishes.", fontsize=7.5, color="#aaa")
        elif not v.exact:
            t.text(0, 0.05, "Outline redrawn after a Watershed split (approximate);\nthe numbers are FIJIDTAcc's.",
                   fontsize=7.5, color="#aaa")
        fig.suptitle(f"{head}: " + ("the selection" if preview else "FIJIDTAcc's measurement"), fontsize=11)
        frames += [_frame(fig)] * 4
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(dst, save_all=True, append_images=pal[1:], duration=700, loop=0, optimize=True)
    return dst


# --------------------------------------------------------------------------- channels side by side
_RGB = {"gray": (1, 1, 1), "green": (0, 1, 0), "red": (1, 0, 0), "blue": (0.25, 0.45, 1), "magenta": (1, 0, 1),
        "cyan": (0, 1, 1), "yellow": (1, 1, 0)}


def is_transmitted(name: str) -> bool:
    """DIC, brightfield and phase contrast are transmitted light, not fluorescence: shown in gray, underneath."""
    import re

    return bool(re.search(r"\b(dic|bf|bright ?field|phase|transmitted|trans)\b", (name or "").lower()))


def _norm(plane: np.ndarray) -> np.ndarray:
    p = np.asarray(plane, dtype=float)
    lo, hi = np.percentile(p, [0.5, 99.8])
    return np.clip((p - lo) / (hi - lo if hi > lo else 1), 0, 1)


def channel_panel(planes: list[dict], dst: str | Path, pixel_um: float | None = None, title: str = "",
                  marks: pd.DataFrame | None = None) -> Path:
    """One picture with every channel of one slice side by side, plus a merge.

    ``planes``: dicts with ``channel`` (1-based), ``name``, ``color`` (gray, green, red, blue, magenta,
    cyan, yellow) and ``plane`` (2D array). Contrast is stretched per channel (0.5 to 99.8 percentile), so
    the picture is for looking, not for comparing brightness between channels. The merge puts
    transmitted-light channels (DIC) underneath at half strength and adds the fluorescent ones on top.
    ``marks`` (x, y in ImageJ pixels) are circled on every panel.
    """
    n = len(planes)
    h, w = np.asarray(planes[0]["plane"]).shape
    merge = np.zeros((h, w, 3))
    for p in planes:
        rgb = np.array(_RGB.get(p.get("color") or "gray", (1, 1, 1)))
        weight = 0.5 if is_transmitted(p.get("name", "")) else 1.0
        merge += weight * _norm(p["plane"])[..., None] * rgb
    merge = np.clip(merge, 0, 1)
    cols = n + 1
    fig, axes = plt.subplots(1, cols, figsize=(2.6 * cols, 2.6 * h / w + 0.5), facecolor=BG)
    shown = [(p, _norm(p["plane"])[..., None] * np.array(_RGB.get(p.get("color") or "gray", (1, 1, 1))))
             for p in planes] + [({"channel": None, "name": "merge"}, merge)]
    for ax, (p, img) in zip(np.atleast_1d(axes), shown):
        ax.imshow(img)
        head = "Merge" if p["channel"] is None else f"Ch {p['channel']}" + (f": {p['name']}" if p.get("name") else "")
        ax.set_title(head, color=FG, fontsize=9)
        if marks is not None and len(marks):
            ax.scatter(marks["x"].astype(float) - 0.5, marks["y"].astype(float) - 0.5, s=40, facecolors="none",
                       edgecolors="#00e5ff", linewidths=0.7)
        if pixel_um:
            L = 10 / pixel_um
            ax.add_patch(Rectangle((w * 0.95 - L, h * 0.92), L, h * 0.015, color="white"))
            ax.text(w * 0.95 - L / 2, h * 0.9, "10 µm", color="white", fontsize=6, ha="center")
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title, color=FG, fontsize=10)
    fig.tight_layout()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=130, facecolor=BG)
    plt.close(fig)
    return dst
