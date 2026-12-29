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
DEFAULTS = {"box_um": 8.5, "line_width_um": 0.85, "z_search_um": 9.0, "min_circle_radius_um": 0.5}
_STYLE = {"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
          "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#555", "font.size": 9}


def _settings(cfg: dict | None) -> dict:
    f = (cfg or {}).get("fijidtacc", cfg or {})
    return {k: float(f.get(k, v)) for k, v in DEFAULTS.items()}


# ------------------------------------------------------------------------------------------ the numbers
def dta_lines(box: np.ndarray, pixel_um: float, box_um: float = 8.5, line_um: float = 0.85,
              start: tuple[float, float] | None = None):
    """FIJIDTAcc's derivative threshold analysis (``DerivativeThresh`` + ``derivative``): 8 lines from
    the box centre at PI / 4 rad steps (the first points left), each box/2 long and ``line_um`` wide;
    on each profile the steepest drop (central difference) before the slope turns flat or up, and the
    intensity there. ``start`` (x, y in box coordinates, ImageJ style: pixel i spans i..i+1) moves the
    lines' start off the centre, e.g. to the user's click for the first pass. Returns (lines, mean of the
    non-zero intensities)."""
    n = box.shape[0]
    c = n / 2
    sx, sy = start if start is not None else (c, c)
    L = int(round(box_um / 2 / pixel_um))
    half = int(round(line_um / pixel_um)) // 2
    out = []
    for i in range(8):
        ang = np.pi / 4 * i
        dx, dy = -np.cos(ang), -np.sin(ang)
        t = np.arange(L + 1)
        prof = np.zeros(len(t))
        for o in range(-half, half + 1):  # average across the line width
            px_, py_ = sx + t * dx - o * dy, sy + t * dy + o * dx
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


def stack_box(stack_, z: int, cx: int, cy: int, half: int) -> np.ndarray:
    """``_box_at`` on slice ``z`` (0-based, clamped) of a (Z, Y, X) stack. A stack that keeps small saved
    crops (:class:`ebmn.stack.CropStack`) answers from them without reading the big image."""
    z = min(max(int(z), 0), stack_.shape[0] - 1)
    if hasattr(stack_, "box"):
        b = stack_.box(z, cx, cy, half)
        if b is not None:
            return np.asarray(b, float)
    return _box_at(stack_[z], cx, cy, half)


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
    box = stack_box(dapi, z - 1, cx, cy, half)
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
    slices = [(k, stack_box(dapi, k - 1, cx, cy, half)) for k in range(lo, hi + 1)]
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


def _circularity(mask: np.ndarray) -> float:
    """4π·area/perimeter², perimeter from the outline's pixel edges smoothed like ImageJ (≈ regionprops)."""
    from skimage.measure import perimeter

    p = float(perimeter(mask))
    return float(min(4 * np.pi * mask.sum() / p ** 2, 1.0)) if p > 0 else 0.0


def preview_pick(dapi, marks: pd.DataFrame, pixel_um: float, cfg: dict | None = None,
                 z_um: float | None = None, max_try: int = 30) -> pd.Series | None:
    """The preview row for the first mark (in marking order) whose recomputed selection passes FIJIDTAcc's
    quality checks, so the preview shows a good EB. Falls back to the mark passing the most checks."""
    best, best_n = None, -1
    for i, (_, m) in enumerate(marks.head(max_try).iterrows()):
        try:
            row = preview_row(dapi, float(m["x"]), float(m["y"]), int(m["slice"]), pixel_um, cfg, z_um, mark=i + 1)
            v = eb_view(dapi, row, pixel_um, cfg, z_um)
            row["circularity"] = _circularity(v.mask)
            v = eb_view(dapi, row, pixel_um, cfg, z_um)
            crit = quality_checks(v, cfg).get("criteria", [])
        except Exception:  # noqa: BLE001 - a mark at the image edge etc. is simply skipped
            continue
        n = sum(ok for _, ok in crit)
        if crit and n == len(crit):
            return row
        if n > best_n:
            best, best_n = row, n
    return best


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


INTENSITY = "Intensity (a.u.)"


def tint_cmap(color) -> matplotlib.colors.Colormap:
    """Black to ``color`` (a name from the channel colours, a matplotlib colour or an RGB tuple): the
    look-up table a channel is shown in, so its intensity bar matches it."""
    rgb = _RGB.get(color, color) if isinstance(color, str) else color
    return matplotlib.colors.LinearSegmentedColormap.from_list(f"tint_{color}", [(0, 0, 0), rgb])


def _fmt(v: float, span: float) -> str:
    return f"{v:.0f}" if span >= 20 else f"{v:.2g}" if span >= 0.2 else f"{v:.3g}"


def intensity_bar(where, vmin: float, vmax: float, cmap="gray", label: str = INTENSITY, fontsize: float = 6.5,
                  color: str = FG, rect=None, horizontal: bool = False, ticks: int = 3, gamma: float = 1.0):
    """An intensity (calibration) bar showing an image's display range: ``vmin`` is drawn black and
    ``vmax`` full brightness; pixels above ``vmax`` are clipped to full brightness. For raw camera images
    the numbers are the camera's grey values (counts); fluorescence intensity is in arbitrary units (a.u.)
    because it depends on exposure, gain, lamp and staining, so compare it only between images taken
    with the same settings.

    ``where``: an image's axes (the bar goes just to its right, or below it with ``horizontal``), or a
    figure together with ``rect`` (figure fractions). ``gamma``: the image was shown as
    ((value - vmin) / (vmax - vmin)) ** gamma, so the ticks sit where those values appear. Returns the bar's axes.
    """
    if rect is not None:
        cax = where.add_axes(rect)
    else:
        cax = where.inset_axes([0, -0.11, 1, 0.045] if horizontal else [1.03, 0, 0.05, 1])
    cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    vmin, vmax = float(vmin), float(vmax)
    if not vmax > vmin:
        vmax = vmin + 1
    grad = np.linspace(0, 1, 256)  # displayed brightness
    pos = np.linspace(0, 1, ticks)
    labels = [_fmt(vmin + (vmax - vmin) * b ** (1 / gamma), vmax - vmin) for b in pos]
    if horizontal:
        cax.imshow(grad[None, :], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1))
        cax.set_yticks([])
        cax.set_xticks(pos, labels, fontsize=fontsize, color=color)
        cax.set_xlabel(label, fontsize=fontsize, color=color, labelpad=1)
    else:
        cax.imshow(grad[::-1, None], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1))
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_yticks(pos, labels, fontsize=fontsize, color=color)
        cax.set_ylabel(label, fontsize=fontsize, color=color, labelpad=1)
    tl = cax.get_xticklabels() if horizontal else cax.get_yticklabels()
    if len(tl) > 1:  # keep the end labels inside the bar, so neighbouring bars' labels don't touch
        if horizontal:
            tl[0].set_ha("left")
            tl[-1].set_ha("right")
        else:
            tl[0].set_va("bottom")
            tl[-1].set_va("top")
    cax.tick_params(length=2, pad=1, colors=color)
    for sp in cax.spines.values():
        sp.set_color("#777")
        sp.set_linewidth(0.5)
    return cax


def scale_bar(ax, um: float, pixel_um: float, n: int | None = None, fontsize: float = 6.5, color: str = "white",
              extent_px: float | None = None):
    """A ``um`` µm scale bar in the bottom-right corner of an image axes (pixel coordinates)."""
    if not pixel_um:
        return
    x1, x0 = ax.get_xlim()[1], ax.get_xlim()[0]
    y_bot = max(ax.get_ylim())
    w = n or extent_px or (x1 - x0)
    L = um / pixel_um
    x = x0 + w * 0.95 - L
    ax.add_patch(Rectangle((x, y_bot - 0.08 * w), L, 0.025 * w, color=color, lw=0))
    ax.text(x + L / 2, y_bot - 0.095 * w, f"{um:g} µm", color=color, fontsize=fontsize, ha="center", va="bottom")


def _nice_um(span_um: float) -> float:
    """A round scale-bar length about a fifth of ``span_um``."""
    for L in (0.5, 1, 2, 5, 10, 20, 50, 100):
        if L >= span_um / 6:
            return L
    return 100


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
               f"{str(t[0].row.get('Quality', ''))[:1]}" + (" MIC" if mic_flag(t[0].row) else ""), QUALITY_COLOR.get(str(t[0].row.get("Quality", ""))[:1], ACCENT))
              for i, t in enumerate(tiles)]
    note = ("* split by Watershed: outline redrawn approximately; area is FIJIDTAcc's"
            if not all(t[0].exact for t in tiles) else "")
    head = ((title + "   " if title else "") + f"{len(tiles)} EBs, largest first; outline = FIJIDTAcc's selection "
            "(green good, red bad, yellow saturated)" + ("; B MIC = mitotic micronucleus (other channel)"
                                                         if any(mic_flag(t[0].row) for t in tiles) else "")
            + (f"; {context_um:g} µm context, dashed = EB box"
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
        intensity_bar(fig, vmin, vmax, rect=[(0.25 + ncol * 1.15) / W, 1 - (0.75 + nrow * 1.35) / H, 0.1 / W,
                                             (nrow * 1.35 - 0.3) / H], fontsize=7)
        fig.text(0.15 / W, 1 - 0.3 / H, head, fontsize=8.5, va="top")
        if note:
            fig.text(0.15 / W, 1 - 0.55 / H, note, fontsize=7, color="#aaa", va="top")
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=110, facecolor=BG)
        plt.close(fig)
    return dst


# ------------------------------------------------------------------------------- other channels per EB
def channel_check(stacks: dict, results: pd.DataFrame, pixel_um: float, cfg: dict | None = None,
                  z_um: float | None = None, dapi: int = 2) -> pd.DataFrame:
    """Each EB's signal in the other channels, on its own slice, inside FIJIDTAcc's selection.

    ``stacks`` maps channel (1-based) -> stack (Z, Y, X), DAPI included. For every EB and every other
    channel: ``Ch<c> inside`` = mean inside the selection, ``Ch<c> around`` = median of the EB box outside
    a ring around it, ``Ch<c> ratio`` = inside / around. A ratio well above 1 means the channel shows
    something at that spot (in Tetrahymena, an α-pH3S10 signal = a mitotic micronucleus, not an EB).
    FIJIDTAcc's own measurement is not touched."""
    out = []
    for _, r in results.iterrows():
        v = eb_view(stacks[dapi], r, pixel_um, cfg, z_um)
        row = {"Mark": r.get("Mark"), "Slice": int(r["Slice"])}
        if "Label" in r:
            row["Label"] = r["Label"]
        near = ndi.binary_dilation(v.mask, iterations=max(2, int(round(0.5 / pixel_um))))
        cx, cy = int(float(r["Center X"])), int(float(r["Center Y"]))
        half = v.box.shape[0] // 2
        for c, st in stacks.items():
            if c == dapi:
                continue
            nz = st.shape[0]
            box = np.asarray(_box_at(np.asarray(st[min(max(v.slice - 1, 0), nz - 1)]), cx, cy, half), float)
            inside = float(box[v.mask].mean()) if v.mask.any() else np.nan
            around = float(np.median(box[~near])) if (~near).any() else np.nan
            row[f"Ch{c} inside"] = inside
            row[f"Ch{c} around"] = around
            row[f"Ch{c} ratio"] = inside / around if around and np.isfinite(around) and around > 0 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def flag_signal(check: pd.DataFrame, channel: int, ratio: float = 1.5) -> pd.Series:
    """True where ``channel`` shows a signal at the EB (ratio at or above ``ratio``)."""
    col = f"Ch{channel} ratio"
    if col not in check:
        return pd.Series(False, index=check.index)
    return check[col].astype(float) >= ratio


MIC_COLUMNS = ("FIJIDTAcc Quality", "MIC check")


def mic_flag(row) -> str:
    """'' or the reason an EB was made bad by the mitotic-MIC check (e.g. 'mitotic MIC: ch3 ×5.8')."""
    m = str(row.get("MIC check", "") if hasattr(row, "get") else "")
    return m if m.startswith("MIC") else ""


def apply_mic_check(results: pd.DataFrame, check: pd.DataFrame, channel: int, ratio: float = 1.5) -> pd.DataFrame:
    """Turn EBs with a signal in ``channel`` (a mitotic micronucleus in Tetrahymena, e.g. α-pH3S10) into bad
    selections: ``Quality`` becomes ``B``. FIJIDTAcc's own verdict stays in ``FIJIDTAcc Quality`` and every
    measured number is unchanged; ``MIC check`` says why (``MIC: ch3 ×5.8``) or ``ok``. Applying it again
    (another channel or ratio) starts from FIJIDTAcc's verdict, so it can be redone or undone
    (:func:`undo_mic_check`). ``check`` is :func:`channel_check`'s table for the same rows."""
    t = undo_mic_check(results)
    col = f"Ch{channel} ratio"
    if col in check and len(check) == len(t):
        r = check[col].astype(float).to_numpy()
    elif col in check and "Mark" in check and "Mark" in t:  # different rows: match by mark (and image)
        keys = ["Label", "Mark"] if "Label" in check and "Label" in t else ["Mark"]
        r = t[keys].merge(check[keys + [col]], on=keys, how="left")[col].astype(float).to_numpy()
    else:
        return t
    t["FIJIDTAcc Quality"] = t["Quality"].astype(str)
    flag = np.nan_to_num(r, nan=0.0) >= ratio
    t["MIC check"] = [f"MIC: ch{channel} ×{x:.1f}" if f else ("ok" if np.isfinite(x) else "")
                      for f, x in zip(flag, r)]
    t["Quality"] = np.where(flag, "B", t["FIJIDTAcc Quality"])
    return t


def undo_mic_check(results: pd.DataFrame) -> pd.DataFrame:
    """FIJIDTAcc's own verdicts back, without the mitotic-MIC columns."""
    t = results.copy()
    if "FIJIDTAcc Quality" in t:
        t["Quality"] = t["FIJIDTAcc Quality"]
    return t.drop(columns=[c for c in MIC_COLUMNS if c in t])


def channel_gallery(stacks: dict, results: pd.DataFrame, pixel_um: float, dst: str | Path,
                    channels: list[int], names: dict | None = None, check: pd.DataFrame | None = None,
                    check_channel: int | None = None, ratio: float = 1.5, cfg: dict | None = None,
                    z_um: float | None = None, dapi: int = 2, context_um: float | None = None,
                    title: str = "", max_ebs: int = 24) -> Path:
    """One column per EB, one row per channel (DAPI first), all on the EB's own slice with FIJIDTAcc's
    outline, so channels can be compared EB by EB. With a channel check, the checked channel's ratio is
    printed and EBs with a signal there are marked."""
    names = names or {}
    rows = results.head(max_ebs)
    chans = [dapi] + [c for c in channels if c != dapi and c in stacks]
    cols = []
    for i, (_, r) in enumerate(rows.iterrows()):
        v, img, mask, box = _tile(stacks[dapi], r, pixel_um, cfg, z_um, context_um)
        cx, cy = int(float(r["Center X"])), int(float(r["Center Y"]))
        half = img.shape[0] // 2
        tiles = {}
        for c in chans:
            st = stacks[c]
            tiles[c] = img if c == dapi else _box_at(np.asarray(st[min(max(v.slice - 1, 0), st.shape[0] - 1)]),
                                                     cx, cy, half)
        flag, txt = False, ""
        if check is not None and check_channel and f"Ch{check_channel} ratio" in check:
            q = float(check.iloc[i][f"Ch{check_channel} ratio"])
            flag, txt = q >= ratio, f"ch{check_channel} ×{q:.1f}"
        cols.append((v, tiles, mask, box, flag, txt))
    if not cols:
        raise ValueError("No measured EBs to show.")
    rng = {}
    for c in chans:  # one contrast per channel across all EBs, so EBs compare
        pix = np.concatenate([np.asarray(t[1][c], float).ravel() for t in cols])
        rng[c] = (float(np.percentile(pix, 1)), float(np.percentile(pix, 99.8)))
    n, m = len(cols), len(chans)
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(max(1.0 * n + 1.95, 6.8), 1.05 * m + 1.1))
        W, H = fig.get_size_inches()
        for j, c in enumerate(chans):
            fig.text(0.1 / W, 1 - (0.85 + j * 1.05 + 0.45) / H, (names.get(c) or ("DAPI" if c == dapi else f"Ch {c}"))[:12],
                     fontsize=7.5, va="center")
            for i, (v, tiles, mask, box, flag, txt) in enumerate(cols):
                ax = fig.add_axes([(1.2 + i * 1.0) / W, 1 - (0.85 + (j + 1) * 1.05) / H, 0.95 / W, 0.95 / H])
                q = str(v.row.get("Quality", ""))[:1]
                _draw_tile(ax, tiles[c], mask, QUALITY_COLOR.get(q, ACCENT), *rng[c], box,
                           _scale_for(context_um, _settings(cfg)["box_um"]) if (i == 0 and j == m - 1) else None,
                           pixel_um)
                if j == 0:
                    ax.set_title(f"#{int(v.row.get('Mark', i + 1))} {q}  z{v.slice}", fontsize=7, pad=2,
                                 color=BAD if flag else "white")
                if c == check_channel and txt:
                    ax.text(0.03, 0.97, txt, color=BAD if flag else "white", fontsize=6.5, ha="left", va="top",
                            transform=ax.transAxes, fontweight="bold" if flag else "normal")
            # one display range per channel (row), so one intensity bar per row
            intensity_bar(fig, *rng[c], rect=[(1.2 + n * 1.0 + 0.02) / W, 1 - (0.85 + (j + 1) * 1.05) / H,
                                               0.07 / W, 0.95 / H], fontsize=5.5)
        head = (title + "   " if title else "") + f"{n} EBs, each channel on the EB's own slice; outline = FIJIDTAcc's selection"
        fig.text(0.1 / W, 1 - 0.25 / H, head, fontsize=8.5, va="top")
        if check_channel:
            nf = sum(t[4] for t in cols)
            used = "MIC check" in results
            fig.text(0.1 / W, 1 - 0.5 / H, f"red = signal in ch {check_channel} (inside ≥ {ratio:g}× around): "
                     f"{nf} of {n}; " + ("counted as bad EBs (a mitotic micronucleus is not an EB)" if used else
                                         "check these (a mitotic micronucleus is not an EB)"),
                     fontsize=7, color=BAD, va="top")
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
        intensity_bar(fig, vmin, vmax, rect=[(0.25 + ncol * tile_w) / W, 1 - (0.45 + heights[0] - 0.3) / H, 0.1 / W,
                                             (heights[0] - 0.9) / H], fontsize=7)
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


def slice_table(dapi, v: EBView, cfg: dict | None = None) -> list[dict]:
    """FIJIDTAcc's per-slice search for one EB: for each slice it checked, the box it measured, the area,
    mean, quality and highest-intensity pixel (HIP).

    FIJIDTAcc writes these to its table (``Area<z>``, ``Intensity<z>``, ``Quality<z>``, ``x<z>``,
    ``y<z>``); when they are there they are used as they are (``exact``). Otherwise (older tables) each
    slice is redone here: HIP inside the first circle around the mark, box on the HIP, derivative
    threshold, selection at the centre (no Watershed)."""
    s = _settings(cfg)
    px = v.pixel_um
    half = v.box.shape[0] // 2
    row = v.row
    ux, uy = float(row.get("User X", row["Center X"])), float(row.get("User Y", row["Center Y"]))
    r_um = max(float(row.get("1st Radius um", s["min_circle_radius_um"]) or s["min_circle_radius_um"]), s["min_circle_radius_um"])
    r_px = int(round(r_um / px))
    out = []
    for z, _ in v.slices:
        have = all(f"{k}{z}" in row.index and pd.notna(row[f"{k}{z}"]) for k in ("Area", "Intensity", "x", "y"))
        plane = np.asarray(dapi[z - 1], dtype=float)
        if have:
            hx, hy = float(row[f"x{z}"]), float(row[f"y{z}"])
        else:  # HIP inside the first circle around the user's mark
            yy, xx = np.mgrid[:plane.shape[0], :plane.shape[1]]
            circ = (xx + 0.5 - ux) ** 2 + (yy + 0.5 - uy) ** 2 <= r_px ** 2
            masked = np.where(circ, plane, -np.inf)
            iy, ix = np.unravel_index(int(np.argmax(masked)), plane.shape)
            hx, hy = ix + 0.5, iy + 0.5
        box = _box_at(plane, int(hx), int(hy), half)
        _, t = dta_lines(box, px, s["box_um"], s["line_width_um"])
        mask = selection(box, t, False, px)
        if have:
            area, mean = float(row[f"Area{z}"]), float(row[f"Intensity{z}"])
            q = str(row.get(f"Quality{z}", ""))[:1]
        else:
            area, mean, q = mask.sum() * px * px, float(box[mask].mean()) if mask.any() else 0.0, ""
        out.append({"slice": z, "box": box, "mask": mask, "area": area, "mean": mean, "quality": q,
                    "hip": (hx, hy), "user": (ux, uy), "radius_px": r_px, "exact": have, "threshold": t})
    return out


def first_circle_frames(dapi, v: EBView, cfg: dict | None = None, head: str = "EB") -> list:
    """Derivative threshold analysis, first pass (FIJIDTAcc's ``firstCircle`` / ``makeDerivativeCircle``):
    on your marked slice, 8 lines from your mark; where each line's intensity drops fastest gives a
    distance, and their mean is the radius of the first circle. That circle is then used on every slice
    to find the brightest pixel (HIP), and the second pass starts from the HIP."""
    s = _settings(cfg)
    px = v.pixel_um
    half = v.box.shape[0] // 2
    row = v.row
    user_z = int(float(row.get("User Slice", v.slice)))
    ux, uy = float(row.get("User X", row["Center X"])), float(row.get("User Y", row["Center Y"]))
    nz = dapi.shape[0]
    box = _box_at(np.asarray(dapi[min(max(user_z - 1, 0), nz - 1)], float), int(ux), int(uy), half)
    sx, sy = half + (ux - int(ux)), half + (uy - int(uy))  # your click, exactly, in box coordinates
    lines, _ = dta_lines(box, px, s["box_um"], s["line_width_um"], start=(sx, sy))
    ks = [ln["k"] for ln in lines if ln["k"]]
    r_calc = float(np.mean(ks)) * px if ks else 0.0
    r_tab = row.get("1st Radius um")
    r_um = float(r_tab) if r_tab is not None and pd.notna(r_tab) else max(r_calc, s["min_circle_radius_um"])
    n = box.shape[0]
    vmax = float(max(np.percentile(box, 99.9), 1))
    frames = []
    with plt.rc_context(_STYLE):
        for i in range(10):
            fig = plt.figure(figsize=(7.2, 3.6))
            a = fig.add_axes([0.02, 0.08, 0.4, 0.78])
            a.imshow(box, cmap="gray", vmin=0, vmax=vmax)
            a.axis("off")
            intensity_bar(a, 0, vmax)
            scale_bar(a, 1, px)
            for j, ln in enumerate(lines[:min(i + 1, 8)]):
                cur = j == i
                L = len(ln["prof"]) - 1
                a.plot([sx - 0.5, sx - 0.5 + L * ln["dx"]], [sy - 0.5, sy - 0.5 + L * ln["dy"]],
                       color=WARN if cur else ACCENT, lw=2.5 if cur else 1.0, alpha=0.9 if cur else 0.5)
                if ln["k"]:
                    a.plot(sx - 0.5 + ln["k"] * ln["dx"], sy - 0.5 + ln["k"] * ln["dy"], "o", color=GOOD, ms=3.5)
            a.plot(sx - 0.5, sy - 0.5, "+", color=WARN, ms=9, mew=1.5)
            if i >= 8:
                a.add_patch(matplotlib.patches.Circle((sx - 0.5, sy - 0.5), r_um / px, fill=False, ec="white", lw=2))
            a.set_title(f"your slice {user_z}, your mark (+)", fontsize=9)
            t = fig.add_axes([0.52, 0.1, 0.47, 0.76])
            t.axis("off")
            rows_ = [f"line {j + 1}: drop at {ln['k'] * px:.2f} µm" for j, ln in enumerate(lines[:min(i + 1, 8)])]
            t.text(0, 1, "\n".join(rows_), va="top", fontsize=8, family="monospace")
            if i >= 8:
                t.text(0, 0.18, f"mean distance = radius of the first circle: {r_um:.2f} µm\n"
                       "(at least the minimum circle, 0.5 µm)", fontsize=8.5, color=GOOD, va="top")
                t.text(0, 0.02, "Next, in every slice: the brightest pixel (HIP) inside this circle.\n"
                       "The box is re-centred on the HIP, so small differences in where\n"
                       "you clicked do not change the measurement.", fontsize=7.5, color="#aaa", va="top")
            fig.suptitle(f"{head}: derivative threshold analysis, pass 1: the first circle", fontsize=11)
            frames.append(_frame(fig))
        frames += [frames[-1]] * 2
        frames += recentre_frames(dapi, v, (ux, uy), r_um, cfg, head)
    return frames


def recentre_frames(dapi, v: EBView, click: tuple[float, float], r_um: float, cfg: dict | None = None,
                    head: str = "EB", steps: int = 4) -> list:
    """On FIJIDTAcc's chosen slice: the first circle around your click, the brightest pixel (HIP) inside
    it, the EB box sliding over to centre on the HIP, and pass 2's 8 lines starting from the HIP."""
    s = _settings(cfg)
    px = v.pixel_um
    half = v.box.shape[0] // 2
    ux, uy = click
    hx, hy = float(v.row["Center X"]), float(v.row["Center Y"])  # FIJIDTAcc's centre = the HIP it used
    m = half + 8  # view: a bit more than the box, around the click
    vx0, vy0 = int(ux) - m, int(uy) - m
    plane = np.asarray(dapi[min(max(v.slice - 1, 0), dapi.shape[0] - 1)], float)
    view = _box_at(plane, int(ux), int(uy), m)
    vmax = float(max(np.percentile(view, 99.9), 1))
    to = lambda x, y: (x - vx0 - 0.5, y - vy0 - 0.5)  # noqa: E731  image coords -> view pixel centres
    lines, _ = dta_lines(v.box, px, s["box_um"], s["line_width_um"])
    frames = []
    with plt.rc_context(_STYLE):
        for k in range(steps + 3):
            f = min(k / steps, 1.0)
            bx = ux + (hx - ux) * f  # box centre slides from the click to the HIP
            by = uy + (hy - uy) * f
            fig = plt.figure(figsize=(7.2, 3.6))
            a = fig.add_axes([0.02, 0.06, 0.42, 0.82])
            a.imshow(view, cmap="gray", vmin=0, vmax=vmax)
            a.axis("off")
            intensity_bar(a, 0, vmax)
            scale_bar(a, 1, px)
            cxu, cyu = to(ux, uy)
            a.add_patch(matplotlib.patches.Circle((cxu, cyu), r_um / px, fill=False, ec="white", lw=1.5))
            a.plot(cxu, cyu, "+", color=WARN, ms=9, mew=1.5)
            hxv, hyv = to(hx, hy)
            a.plot(hxv, hyv, "s", color=BAD, ms=4)
            ox, oy = to(bx - half + 0.5, by - half + 0.5)
            a.add_patch(Rectangle((ox, oy), 2 * half, 2 * half, fill=False, ec=GOOD if f >= 1 else ACCENT, lw=1.6,
                                  ls="-" if f >= 1 else "--"))
            if k >= steps + 1:  # pass 2 starts from the HIP
                for ln in lines:
                    L = len(ln["prof"]) - 1
                    a.plot([hxv, hxv + L * ln["dx"]], [hyv, hyv + L * ln["dy"]], color=ACCENT, lw=1, alpha=0.7)
            a.set_title(f"example: slice {v.slice}", fontsize=9)
            t = fig.add_axes([0.53, 0.1, 0.46, 0.76])
            t.axis("off")
            txt = [("+  your click", WARN), ("○  first circle (pass 1)", FG), ("■  brightest pixel (HIP) in the circle", BAD)]
            if k >= 1:
                txt.append(("□  the EB box moves to centre on the HIP", GOOD if f >= 1 else ACCENT))
            if k >= steps + 1:
                txt.append(("—  pass 2: 8 lines from the HIP", ACCENT))
            for r_, (line, col) in enumerate(txt):
                t.text(0, 0.95 - r_ * 0.13, line, fontsize=9, color=col, va="top")
            t.text(0, 0.18, f"moved {np.hypot(hx - ux, hy - uy) * px:.2f} µm from your click to the HIP;\n"
                   "every slice is measured from its own HIP the same way", fontsize=8, color="#aaa", va="top")
            fig.suptitle(f"{head}: re-centring on the brightest pixel before pass 2", fontsize=11)
            frames.append(_frame(fig))
    return frames + [frames[-1]] * 2





def slices_frames(dapi, v: EBView, cfg: dict | None = None, head: str = "EB") -> list:
    """FIJIDTAcc's slice search laid out like the thesis figure: one column per slice (the EB box, the
    first circle with the highest-intensity pixel, the outline), with area and mean under each, filled in
    slice by slice, then the user's slice and FIJIDTAcc's chosen slice marked."""
    s = _settings(cfg)
    tab = slice_table(dapi, v, cfg)
    n = len(tab)
    exact = all(t["exact"] for t in tab)
    vmax = float(max(np.percentile(np.stack([t["box"] for t in tab]), 99.9), v.threshold * 1.2))
    user_z = int(float(v.row.get("User Slice", v.slice)))
    frames = []
    title = f"{head}: every slice within {s['z_search_um']:g} µm: HIP in the first circle, then pass 2 from the HIP"
    with plt.rc_context(_STYLE):
        for k in range(n + 1):
            fig = plt.figure(figsize=(7.2, 3.6))
            x0, w = 0.1, 0.81 / n
            intensity_bar(fig, 0, vmax, rect=[0.92, 0.25, 0.012, 0.63], fontsize=6)
            labels = ("EB box", "1st circle\n+ brightest\npixel", "selection")
            for rr, lab in enumerate(labels):
                fig.text(0.055, 0.78 - rr * 0.215, lab, ha="center", va="center", fontsize=6.5, color="#aaa")
            fig.text(0.055, 0.2, "area µm²", ha="center", fontsize=6.5, color="#aaa")
            fig.text(0.055, 0.135, "mean", ha="center", fontsize=6.5, color="#aaa")
            for c, t in enumerate(tab):
                shown = c < k or k == n
                ax_top = None
                for rr in range(3):
                    ax = fig.add_axes([x0 + c * w + 0.003, 0.68 - rr * 0.215, w - 0.006, 0.2])
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_color("#444")
                    if not shown:
                        ax.set_facecolor("#1d2026")
                        continue
                    b = t["box"]
                    nb = b.shape[0]
                    if rr == 0:
                        ax.imshow(b, cmap="gray", vmin=0, vmax=vmax)
                        ax_top = ax
                        if c == 0:
                            scale_bar(ax, 1, v.pixel_um, fontsize=5)
                    elif rr == 1:
                        cx = t["user"][0] - (int(t["hip"][0]) - nb // 2)
                        cy = t["user"][1] - (int(t["hip"][1]) - nb // 2)
                        yy, xx = np.mgrid[:nb, :nb]
                        circ = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= t["radius_px"] ** 2
                        ax.imshow(np.where(circ, b, 0), cmap="gray", vmin=0, vmax=vmax)
                        ax.add_patch(matplotlib.patches.Circle((cx - 0.5, cy - 0.5), t["radius_px"], fill=False,
                                                               ec="white", lw=0.6))
                        ax.plot(nb / 2 - 0.5, nb / 2 - 0.5, "s", color=BAD, ms=2.2)
                    else:
                        ax.imshow(b, cmap="gray", vmin=0, vmax=vmax)
                        mask = v.mask if t["slice"] == v.slice else t["mask"]
                        _outline(ax, mask, "#00e5ff", 1.0)
                        ax.plot(nb / 2 - 0.5, nb / 2 - 0.5, "s", color="white", ms=1.6)
                    if k == n and t["slice"] == v.slice:
                        for sp in ax.spines.values():
                            sp.set_color(GOOD)
                            sp.set_linewidth(1.8)
                color = GOOD if (k == n and t["slice"] == v.slice) else FG
                fig.text(x0 + (c + 0.5) * w, 0.895, f"{t['slice']}", ha="center", fontsize=8, color=color)
                if shown:
                    fig.text(x0 + (c + 0.5) * w, 0.2, f"{t['area']:.2f}", ha="center", fontsize=7.5, color=color)
                    fig.text(x0 + (c + 0.5) * w, 0.135, f"{t['mean']:.0f}", ha="center", fontsize=7.5, color=color)
                if k == n and ax_top is not None:
                    if t["slice"] == user_z and user_z != v.slice:
                        fig.text(x0 + (c + 0.5) * w, 0.06, "your slice", ha="center", fontsize=7, color=WARN)
                    if t["slice"] == v.slice:
                        fig.text(x0 + (c + 0.5) * w, 0.06, "FIJIDTAcc's", ha="center", fontsize=7, color=GOOD)
            fig.text(0.02, 0.895, "slice", fontsize=8, color="#aaa")
            note = ("numbers from FIJIDTAcc's table" if exact else "per-slice numbers redone here (older table)")
            fig.text(0.99, 0.005, note, ha="right", va="bottom", fontsize=6, color="#888")
            if k == n:
                fig.suptitle(f"{head}: FIJIDTAcc keeps slice {v.slice}, the brightest good selection "
                             f"({v.area:.2f} µm², mean {float(v.row.get('Mean', np.nan)):.0f})",
                             fontsize=10, y=0.99, color=GOOD)
            else:
                fig.suptitle(title, fontsize=10, y=0.99)
            frames.append(_frame(fig))
    return frames + [frames[-1]] * 3


def _prism(mask, z0, h, px, ox=0.0, oy=0.0):
    """Faces of a selection extruded from z0 to z0 + h: top, bottom and walls (µm coordinates)."""
    from skimage.measure import find_contours

    faces = []
    for cont in find_contours(np.pad(mask.astype(float), 1), 0.5):
        xy = [((c - 1) * px + ox, (r - 1) * px + oy) for r, c in cont[::2]]
        if len(xy) < 3:
            continue
        faces.append([(x, y, z0) for x, y in xy])
        faces.append([(x, y, z0 + h) for x, y in xy])
        for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]):
            faces.append([(x1, y1, z0), (x2, y2, z0), (x2, y2, z0 + h), (x1, y1, z0 + h)])
    return faces


def stack3d_frames(dapi, v: EBView, cfg: dict | None = None, z_um: float | None = None, head: str = "EB",
                   turns: int = 6) -> list:
    """The z-stack around one EB in 3D: the slices appear one above the other, move together to their real
    spacing, then each slice's selection fills in as a slab, so the EB is built from its selections
    (often cylinder-like: the microscope smears light along z). Slabs and outlines are FIJIDTAcc's boxes
    and thresholds slice by slice; the chosen slice is green."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tab = slice_table(dapi, v, cfg)
    px, dz = v.pixel_um, float(z_um or 1.0)
    n = v.box.shape[0]
    side = n * px
    cx, cy = float(v.row["Center X"]), float(v.row["Center Y"])
    vmax = float(max(np.percentile(np.stack([t["box"] for t in tab]), 99.9), v.threshold * 1.2))
    means = np.array([t["mean"] for t in tab])
    zs = [t["slice"] for t in tab]
    yy, xx = np.mgrid[0:n + 1:2, 0:n + 1:2] * px
    frames = []

    def draw(gap, shown, filled, img_alpha, azim, elev, title, note):
        fig = plt.figure(figsize=(7.2, 3.6))
        ax = fig.add_axes([0.0, 0.0, 0.66, 0.92], projection="3d")
        ax.set_facecolor(BG)
        for k, t in enumerate(tab[:shown]):
            z = k * gap
            ox = (int(t["hip"][0]) - int(cx)) * px
            oy = (int(t["hip"][1]) - int(cy)) * px
            if img_alpha > 0:
                b = t["box"][::2, ::2]
                fc = FIRE(np.clip(b / vmax, 0, 1))
                fc[..., 3] = img_alpha
                ax.plot_surface(xx[:b.shape[0] + 1, :b.shape[1] + 1][:-1, :-1] + ox, yy[:b.shape[0], :b.shape[1]] + oy,
                                np.full(b.shape, z), facecolors=fc, shade=False, linewidth=0, antialiased=False)
            if k < filled:
                mask = v.mask if t["slice"] == v.slice else t["mask"]
                chosen = t["slice"] == v.slice
                col = GOOD if chosen else FIRE(0.3 + 0.65 * (t["mean"] - means.min()) / max(np.ptp(means), 1))
                pc = Poly3DCollection(_prism(mask, z, dz if gap <= dz * 1.01 else dz * 0.6, px, ox, oy),
                                      facecolor=col, edgecolor=(0, 0, 0, 0.25), linewidths=0.2, alpha=0.9)
                # no autoscaling: the limits are set just below, and autoscaling a slab far off-centre can
                # overflow to NaN limits on some numpy / matplotlib builds ("Axis limits cannot be NaN")
                try:
                    ax.add_collection3d(pc, autolim=False)
                except TypeError:  # matplotlib < 3.10 has no autolim (and did not autoscale here)
                    ax.add_collection3d(pc)
        top = max(len(tab) - 1, 1) * max(gap, dz) + dz
        ax.set_xlim(0, side)
        ax.set_ylim(0, side)
        ax.set_zlim(0, top)
        ax.set_box_aspect((side, side, top))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_pane_color((0.15, 0.16, 0.19, 1))
        ax.grid(False)
        ax.view_init(elev=elev, azim=azim)
        if img_alpha > 0:  # the slices' own intensities (the slabs are coloured by mean, not on this scale)
            intensity_bar(fig, 0, vmax, FIRE, rect=[0.03, 0.15, 0.012, 0.55], fontsize=6)
        fig.text(0.66, 0.8, title, fontsize=9.5, color=FG, va="top")
        fig.text(0.66, 0.55, note, fontsize=7.5, color="#aaa", va="top")
        fig.suptitle(f"{head}: the z-stack in 3D", fontsize=11)
        return _frame(fig)

    with plt.rc_context(_STYLE):
        gap0 = 2.4 * dz
        for k in range(1, len(tab) + 1):  # 1. slices appear, spread apart
            frames.append(draw(gap0, k, 0, 1.0, -60, 18, f"slices {zs[0]} to {zs[k - 1]}",
                               f"each slice is one focal plane,\n{dz:g} µm apart; drawn spread out"))
        for g in np.linspace(gap0, dz, 6):  # 2. they move together to the real spacing
            frames.append(draw(g, len(tab), 0, 1.0, -60, 18, "squeezed to the real spacing",
                               f"{len(tab)} slices × {dz:g} µm = {len(tab) * dz:g} µm\nbox {side:.1f} µm wide"))
        for k in range(1, len(tab) + 1):  # 3. every slice's selection fills in
            t = tab[k - 1]
            frames.append(draw(dz, len(tab), k, 0.35, -60, 18, f"slice {t['slice']}: {t['area']:.2f} µm²",
                               "each slice's own selection\n(its own threshold) becomes\na slab 1 slice thick"))
        for k in range(turns):  # 4. turn the stacked selections
            frames.append(draw(dz, len(tab), len(tab), 0.0, -60 + 360 / turns * (k + 1), 18 + 8 * np.sin(k / turns * 2 * np.pi),
                               "the EB from its selections",
                               f"green: slice {v.slice}, the one FIJIDTAcc\nmeasures ({v.area:.2f} µm²).\nTaller than wide: "
                               "the\nmicroscope smears light along z,\nso the area is measured on one slice"))
    return frames


def quality_checks(v: EBView, cfg: dict | None = None) -> dict:
    """FIJIDTAcc's quality criteria for the measured selection: centroid and centre of mass inside the
    first circle (radius '1st Radius um', at least the minimum), no box corner/edge selected, circularity
    and area above their minimums. Redrawn from the outline; circularity is FIJIDTAcc's own value."""
    from .fijidtacc import min_pixels

    s = _settings(cfg)
    px = v.pixel_um
    n = v.box.shape[0]
    r_um = max(float(v.row.get("1st Radius um", s["min_circle_radius_um"]) or s["min_circle_radius_um"]),
               s["min_circle_radius_um"])
    r = int(round(r_um / px))
    c = n / 2
    m = v.mask
    ys, xs = np.nonzero(m)
    if not len(xs):
        return {}
    w = v.box[m].astype(float)
    cen = (xs.mean() + 0.5, ys.mean() + 0.5)
    com = ((xs * w).sum() / w.sum() + 0.5, (ys * w).sum() / w.sum() + 0.5)

    def inside(p):  # ImageJ floors the point, then asks if that pixel is one of the circle's pixels
        return (np.floor(p[0]) + 0.5 - c) ** 2 + (np.floor(p[1]) + 0.5 - c) ** 2 <= r ** 2

    circ = float(v.row.get("circularity", np.nan))
    least = min_pixels((cfg or {}).get("fijidtacc", cfg or {}))
    edge = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    return {"radius_px": r, "centroid": cen, "com": com,
            "criteria": [("Centroid inside first circle", inside(cen)),
                         ("Center of mass inside first circle", inside(com)),
                         ("Corner/edge not selected", not edge),
                         (f"Circularity {circ:.2f} > minimum 0.5", bool(circ > 0.5)),
                         (f"Area {v.area:.2f} µm² ≥ {least * px * px:.2f} ({least} pixels)",
                          bool(v.area >= (least - 0.5) * px * px))]}


def quality_frame(v: EBView, cfg: dict | None = None):
    """One frame in the style of the thesis figure: the selection with the first circle, centroid, centre
    of mass and the box corners, next to the five criteria and FIJIDTAcc's verdict."""
    qc = quality_checks(v, cfg)
    n = v.box.shape[0]
    c = n / 2
    q = str(v.row.get("Quality", ""))[:1]
    vmax = float(max(np.percentile(v.box, 99.9), v.threshold * 1.2))
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.03, 0.08, 0.38, 0.76])
        a.imshow(v.box, cmap="gray", vmin=0, vmax=vmax)
        intensity_bar(a, 0, vmax)
        _outline(a, v.mask, "white", 1.0)
        if qc:
            a.add_patch(matplotlib.patches.Circle((c - 0.5, c - 0.5), qc["radius_px"], fill=False, ec="white", lw=1.2))
            a.plot(qc["com"][0] - 0.5, qc["com"][1] - 0.5, "s", color="#00e5ff", ms=4)
            a.plot(qc["centroid"][0] - 0.5, qc["centroid"][1] - 0.5, "s", color=BAD, ms=2.5)
            a.text(c + qc["radius_px"] + 1, c - 3, "CoM", color="#00e5ff", fontsize=8)
            a.text(c + qc["radius_px"] + 1, c + 4, "Centroid", color=BAD, fontsize=8)
            a.text(1, c - qc["radius_px"] - 2, "First circle", color="white", fontsize=8)
        for (x, y) in ((0, 0), (n - 1, 0), (0, n - 1), (n - 1, n - 1)):
            a.add_patch(Rectangle((x - 0.5, y - 0.5), 1.5, 1.5, color=GOOD))
        a.text(n - 2, 2.5, "Corner", color=GOOD, fontsize=8, ha="right")
        a.text(1.5, 4, f"{v.slice}", color="white", fontsize=11)
        a.axis("off")
        t = fig.add_axes([0.5, 0.08, 0.48, 0.76])
        t.axis("off")
        t.text(0, 1.0, "Quality criteria", fontsize=10.5, va="top")
        cols = [BAD, "#4f8dff", GOOD, FG, FG]
        for k, ((label, ok), col) in enumerate(zip(qc.get("criteria", []), cols)):
            t.text(0, 0.83 - k * 0.12, label, fontsize=9, color=col, va="top")
            t.text(1.0, 0.83 - k * 0.12, "True" if ok else "False", fontsize=9, color=col, va="top", ha="right")
        mic = mic_flag(v.row)
        if mic:  # FIJIDTAcc's verdict, then the mitotic-MIC check overrides it
            q0 = str(v.row.get("FIJIDTAcc Quality", q))[:1]
            t.text(0, 0.2, "FIJIDTAcc", fontsize=9, va="top")
            t.text(1.0, 0.2, {"G": "Good", "B": "Bad", "S": "Saturated"}.get(q0, q0), fontsize=9, va="top",
                   ha="right", color=QUALITY_COLOR.get(q0, FG))
            t.text(0, 0.1, f"Other channel: {mic.split(': ', 1)[-1]}", fontsize=9, va="top", color=BAD)
        verdict = {"G": "Good", "B": "Bad", "S": "Saturated"}.get(q, q) + (": mitotic MIC" if mic else "")
        t.text(0, -0.0 if mic else 0.12, "EB quality", fontsize=10.5, va="top")
        t.text(1.0, -0.0 if mic else 0.12, verdict, fontsize=10.5, va="top", ha="right", color=QUALITY_COLOR.get(q, FG))
        if int(float(v.row.get("watershed", 0) or 0)) and not mic:
            t.text(0, -0.02, "Watershed was used to split this EB from a neighbour", fontsize=7.5, color=WARN, va="top")
        mark = int(v.row.get("Mark", 0))
        fig.suptitle(f"EB #{mark}: threshold first, then the quality check", fontsize=11)
        return _frame(fig)


def mic_frame(v: EBView, check_stack, channel: int, name: str = "", ratio: float = 1.5,
              pixel_um: float = 1.0):
    """The EB in DAPI and in the check channel on its slice, with FIJIDTAcc's outline: a signal inside
    (≥ ``ratio`` × the box around it) means a mitotic micronucleus, so the selection is bad."""
    st = check_stack
    cx, cy = int(float(v.row["Center X"])), int(float(v.row["Center Y"]))
    half = v.box.shape[0] // 2
    other = np.asarray(_box_at(np.asarray(st[min(max(v.slice - 1, 0), st.shape[0] - 1)]), cx, cy, half), float)
    near = ndi.binary_dilation(v.mask, iterations=max(2, int(round(0.5 / pixel_um))))
    inside = float(other[v.mask].mean()) if v.mask.any() else np.nan
    around = float(np.median(other[~near])) if (~near).any() else np.nan
    r = inside / around if around and np.isfinite(around) and around > 0 else np.nan
    flag = bool(np.isfinite(r) and r >= ratio)
    label = name or f"Ch {channel}"
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(7.2, 3.6))
        for k, (img, title) in enumerate(((v.box, "DAPI"), (other, label))):
            a = fig.add_axes([0.02 + k * 0.27, 0.22, 0.25, 0.58])
            lo, hi = np.percentile(img, [1, 99.8])
            a.imshow(img, cmap="gray", vmin=lo, vmax=max(hi, lo + 1))
            intensity_bar(a, lo, max(hi, lo + 1), horizontal=True, fontsize=6)
            if k == 0:
                scale_bar(a, 1, pixel_um)
            _outline(a, v.mask, BAD if (flag and k) else GOOD, 1.5)
            a.set_title(title, fontsize=9)
            a.axis("off")
        t = fig.add_axes([0.58, 0.1, 0.4, 0.75])
        t.axis("off")
        lines = [(f"{label} on slice {v.slice}", FG, 9.5), (f"inside the outline  {inside:.0f}", FG, 9),
                 (f"around it           {around:.0f}", FG, 9), (f"ratio  ×{r:.1f}   (signal from ×{ratio:g})", FG, 9),
                 (("signal: a mitotic micronucleus,\nnot an EB → bad selection") if flag else
                  "no signal: stays an EB", BAD if flag else GOOD, 10)]
        for i, (txt, col, fs) in enumerate(lines):
            t.text(0, 0.95 - i * 0.16, txt, fontsize=fs, color=col, va="top", family="monospace" if 0 < i < 4 else None)
        fig.suptitle(f"EB #{int(v.row.get('Mark', 0))}: mitotic micronucleus check in {label}", fontsize=11)
        return _frame(fig)


def explain_gif(dapi, row: pd.Series, pixel_um: float, dst: str | Path, cfg: dict | None = None,
                z_um: float | None = None, stack_3d: bool = False, check_stack=None, check_channel: int | None = None,
                check_name: str = "", ratio: float = 1.5) -> Path:
    """One EB, step by step, as an animated GIF, in the order FIJIDTAcc works: the first circle on your slice
    and the HIP (``stack_3d``), the 8 lines, the threshold and the quality check (shown on the kept slice as the
    example), then every slice's selection (``stack_3d``) and only then the slice that is kept. ``stack_3d`` also
    adds the z-stack in 3D (longer GIF). ``check_stack`` (the mitotic-MIC channel) adds the other-channel check
    before the result."""
    s = _settings(cfg)
    v = eb_view(dapi, row, pixel_um, cfg, z_um)
    lines, mean_lines = dta_lines(v.box, pixel_um, s["box_um"], s["line_width_um"])
    n = v.box.shape[0]
    c = n / 2
    vmax = float(max(np.percentile(v.box, 99.9), v.threshold * 1.2))
    preview = str(row.get("Quality", "")) == "preview"
    q = "" if preview else str(row.get("Quality", ""))[:1]
    qname = {"G": "good", "B": "bad", "S": "saturated"}.get(q, q) + (" (mitotic MIC)" if mic_flag(row) else "")
    mark = int(row.get("Mark", 0))
    head = f"EB #{mark}" + (" (preview)" if preview else "")
    frames = []
    with plt.rc_context(_STYLE):
        # the slice comparison: drawn here, shown once every slice has its selection (3c)
        k = len(v.slices)
        fig = plt.figure(figsize=(7.2, 3.6))
        for i, (zs, b) in enumerate(v.slices):
            ax = fig.add_axes([0.02 + i * 0.88 / max(k, 1), 0.3, 0.88 / max(k, 1) - 0.01, 0.45])
            ax.imshow(b, cmap=FIRE, vmin=0, vmax=vmax)
            if i == 0:
                scale_bar(ax, 1, pixel_um, fontsize=5)
            ax.set_xticks([])
            ax.set_yticks([])
            chosen = zs == v.slice
            for sp in ax.spines.values():
                sp.set_color(GOOD if chosen else "#555")
                sp.set_linewidth(2.5 if chosen else 0.6)
            ax.set_title(f"{zs}", fontsize=8, color=GOOD if chosen else FG)
        intensity_bar(fig, 0, vmax, FIRE, rect=[0.915, 0.3, 0.012, 0.45], fontsize=6)
        fig.text(0.5, 0.15, (f"The brightest of these slices near your mark is slice {v.slice}" if preview else
                             f"Every slice now has its own selection. FIJIDTAcc keeps slice {v.slice}:\n"
                             "the highest mean intensity among the good selections"
                             + ("" if q == "G" else " (among all, if none is good)")),
                 ha="center", fontsize=9, color=GOOD)
        fig.suptitle(f"{head}: which slice?" if preview else f"{head}: which slice is kept?", fontsize=11)
        choice = [_frame(fig)] * 5
        # 1. your slice and mark: the first circle, then the HIP and the box around it
        if preview:
            frames += choice
        if stack_3d:
            frames += first_circle_frames(dapi, v, cfg, head)
        # 2. the 8 lines, on the kept slice as the example (every slice is done this way)
        for i in range(9):
            fig = plt.figure(figsize=(7.2, 3.6))
            a = fig.add_axes([0.02, 0.08, 0.38, 0.76])
            a.imshow(v.box, cmap="gray", vmin=0, vmax=vmax)
            a.axis("off")
            intensity_bar(a, 0, vmax)
            scale_bar(a, 1, pixel_um)
            for j, ln in enumerate(lines[:i + 1]):
                cur = j == i
                L = len(ln["prof"]) - 1
                a.plot([c - 0.5, c - 0.5 + L * ln["dx"]], [c - 0.5, c - 0.5 + L * ln["dy"]],
                       color=WARN if cur else ACCENT, lw=3 if cur else 1.3, alpha=0.9 if cur else 0.6)
                if ln["k"]:
                    a.plot(c - 0.5 + ln["k"] * ln["dx"], c - 0.5 + ln["k"] * ln["dy"], "o", color=GOOD, ms=4)
            a.set_title(f"slice {v.slice}, {s['box_um']:g} µm box" if preview else
                        f"example: slice {v.slice}, {s['box_um']:g} µm box\n(every slice is done this way)", fontsize=8)
            p = fig.add_axes([0.6, 0.18, 0.225, 0.62])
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
            fig.suptitle(f"{head}: derivative threshold analysis, pass 2: from the brightest pixel (HIP), "
                         "8 lines find the edge", fontsize=10)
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
            b = fig.add_axes([0.56, 0.15, 0.34, 0.7])
            b.imshow(v.box, cmap=FIRE, vmin=0, vmax=vmax)
            _outline(b, v.mask, "white")
            b.axis("off")
            intensity_bar(b, 0, vmax, FIRE)
            scale_bar(b, 1, pixel_um)
            b.set_title(f"everything above {v.threshold:.0f} is the EB", fontsize=9)
            fig.suptitle(f"{head}: the threshold as a plane", fontsize=11)
            frames.append(_frame(fig))
        # 3b. the quality check (after the threshold): FIJIDTAcc's five criteria
        if not preview:
            frames += [quality_frame(v, cfg)] * 4
        # 3c. the same in every slice, then the slice that is kept
        if stack_3d:
            frames += slices_frames(dapi, v, cfg, head)
        if not preview:
            frames += choice
        if stack_3d:
            frames += stack3d_frames(dapi, v, cfg, z_um, head)
        # 3d. the mitotic-MIC check in the other channel (a signal there = not an EB)
        if check_stack is not None and check_channel and not preview:
            frames += [mic_frame(v, check_stack, check_channel, check_name, ratio, pixel_um)] * 4
        # 4. the result
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.04, 0.08, 0.4, 0.8])
        a.imshow(v.box, cmap="gray", vmin=0, vmax=vmax)
        intensity_bar(a, 0, vmax)
        _outline(a, v.mask, QUALITY_COLOR.get(q, ACCENT), 2)
        a.add_patch(Rectangle((n - 2 - 1 / pixel_um, n - 4), 1 / pixel_um, 1.2, color="white"))
        a.text(n - 2 - 0.5 / pixel_um, n - 5, "1 µm", color="white", fontsize=7, ha="center")
        a.axis("off")
        t = fig.add_axes([0.55, 0.1, 0.44, 0.78])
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


from .channels import is_transmitted  # noqa: E402,F401  (kept here for callers)


def _range(plane: np.ndarray) -> tuple[float, float]:
    """The display range a channel is stretched to: 0.5 to 99.8 percentile of its pixels."""
    lo, hi = np.percentile(np.asarray(plane, dtype=float), [0.5, 99.8])
    return float(lo), float(hi if hi > lo else lo + 1)


def _norm(plane: np.ndarray, rng: tuple[float, float] | None = None) -> np.ndarray:
    lo, hi = rng or _range(plane)
    return np.clip((np.asarray(plane, dtype=float) - lo) / (hi - lo), 0, 1)


def channel_panel(planes: list[dict], dst: str | Path, pixel_um: float | None = None, title: str = "",
                  marks: pd.DataFrame | None = None, per_row: int | None = None) -> Path:
    """One picture with every channel of one slice side by side, plus a merge.

    ``planes``: dicts with ``channel`` (1-based), ``name``, ``color`` (gray, green, red, blue, magenta,
    cyan, yellow) and ``plane`` (2D array). Contrast is stretched per channel (0.5 to 99.8 percentile), so
    the picture is for looking, not for comparing brightness between channels; each channel's bar shows
    its range in intensity (a.u.), so a scale bar and an intensity bar are on every panel. The merge puts
    transmitted-light channels (DIC) underneath at half strength and adds the fluorescent ones on top;
    only planes with ``merge`` True (the default) go into it.
    ``marks`` (x, y in ImageJ pixels) are circled on every panel.
    """
    n = len(planes)
    h, w = np.asarray(planes[0]["plane"]).shape
    merge = np.zeros((h, w, 3))
    ranges = [_range(p["plane"]) for p in planes]
    for p, r in zip(planes, ranges):
        if not p.get("merge", True):
            continue
        rgb = np.array(_RGB.get(p.get("color") or "gray", (1, 1, 1)))
        weight = 0.5 if is_transmitted(p.get("name", "")) else 1.0
        merge += weight * _norm(p["plane"], r)[..., None] * rgb
    merge = np.clip(merge, 0, 1)
    cols = per_row or n + 1
    nrows = int(np.ceil((n + 1) / cols))
    pw = 2.6  # panel width, inches
    ph = pw * h / w
    gap_x, bar_h, top_h = 0.15, 0.55, 0.55 if title else 0.3
    W, H = cols * (pw + gap_x) + gap_x, nrows * (ph + 0.25 + bar_h) + top_h
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    shown = [(p, _norm(p["plane"], r)[..., None] * np.array(_RGB.get(p.get("color") or "gray", (1, 1, 1))), r)
             for p, r in zip(planes, ranges)] + [({"channel": None, "name": "merge", "title": "Merge: " + ", ".join(
        str(p["channel"]) for p in planes if p.get("merge", True))}, merge, None)]
    L_um = _nice_um(w * pixel_um) if pixel_um else None
    for k, (p, img, r) in enumerate(shown):
        i, j = divmod(k, cols)
        ax = fig.add_axes([(gap_x + j * (pw + gap_x)) / W, 1 - (top_h + 0.25 + i * (ph + 0.25 + bar_h) + ph) / H,
                           pw / W, ph / H])
        ax.imshow(img)
        head = p.get("title") or (f"Ch {p['channel']}" + (f": {p['name']}" if p.get("name") else ""))
        ax.set_title(head, color=FG, fontsize=9)
        if marks is not None and len(marks):
            ax.scatter(marks["x"].astype(float) - 0.5, marks["y"].astype(float) - 0.5, s=40, facecolors="none",
                       edgecolors="#00e5ff", linewidths=0.7)
        if L_um:
            scale_bar(ax, L_um, pixel_um, fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        with plt.rc_context(_STYLE):
            if r is not None:  # each channel is stretched on its own, so each gets its own bar
                intensity_bar(ax, *r, tint_cmap(p.get("color") or "gray"), horizontal=True, fontsize=6)
            else:
                ax.text(0.5, -0.06, "each channel on its own range (see its bar)", transform=ax.transAxes,
                        ha="center", va="top", fontsize=6, color="#aaa")
    if title:
        fig.suptitle(title, color=FG, fontsize=10, y=1 - 0.08 / H, va="top")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=130, facecolor=BG)
    plt.close(fig)
    return dst


# --------------------------------------------------------------------------- figure: EBs by channel
def eb_figure(columns: list[dict], channels: list[dict], dst: str | Path, pixel_um: float,
              context_um: float = 20.0, inset_um: float = 4.0, title: str = "", colored: bool = False) -> Path:
    """A publication-style grid: one column per EB, one row per channel (black and white, or in its own
    color with ``colored``), then the
    merge; a small square around the EB (``inset_um`` wide) is shown enlarged in the bottom-right inset.

    ``columns``: dicts with ``planes`` ({channel: 2D plane at the EB's slice}), ``x``/``y`` (ImageJ
    pixels), ``label`` (column heading), optional ``arrows`` [(x, y), ...] for white arrowheads.
    ``channels``: dicts with ``channel``, ``name``, ``color`` (merge color). Each channel has ONE
    display range for every column (from the darkest crop pixels to the brightest pixel around the EBs,
    so big nuclei may saturate), so brightness can be compared across columns, as figure guides recommend.
    Each channel row ends in an intensity bar (a.u.) showing that range.
    """
    half = int(round(context_um / pixel_um / 2))
    bh = max(int(round(inset_um / pixel_um / 2)), 2)
    crops = []
    for col in columns:
        cx, cy = int(float(col["x"])), int(float(col["y"]))
        crops.append({ch["channel"]: _box_at(np.asarray(col["planes"][ch["channel"]], float), cx, cy, half)
                      for ch in channels})
    rng = {}
    for ch in channels:
        allv = np.concatenate([c[ch["channel"]].ravel() for c in crops])
        near = np.concatenate([c[ch["channel"]][half - bh:half + bh, half - bh:half + bh].ravel() for c in crops])
        # the first channel (DAPI) is scaled to the EBs, so the big nuclei saturate; the others to the field
        hi = float(np.percentile(near, 99.5)) if ch is channels[0] else float(np.percentile(allv, 99.8))
        lo = float(np.percentile(allv, 0.5))
        rng[ch["channel"]] = (lo, hi if hi > lo else lo + 1)

    def norm(a, c):
        lo, hi = rng[c]
        return np.clip((a - lo) / (hi - lo), 0, 1)

    nr, nc = len(channels) + 1, len(columns)
    size = 2.3
    fig = plt.figure(figsize=(size * nc + 1.15, size * nr + (0.75 if title else 0.45) + 0.2), facecolor="white")
    top = 1 - (0.75 if title else 0.45) / fig.get_figheight()
    bottom = 0.2 / fig.get_figheight()
    cw, rh = (1 - 1.15 / fig.get_figwidth()) / nc, (top - bottom) / nr
    W = fig.get_figwidth()
    for i, ch in enumerate(channels):  # one display range per channel row, so one intensity bar per row
        cm = tint_cmap(ch.get("color") or "gray") if colored else "gray"
        intensity_bar(fig, *rng[ch["channel"]], cm, rect=[0.4 / W + nc * cw + 0.06 / W, top - (i + 1) * rh + 0.02 * rh,
                                                            0.1 / W, 0.96 * rh], fontsize=7.5, color="#333")
    x0 = 0.4 / fig.get_figwidth()
    n = 2 * half
    ins = int(round(0.42 * n))  # inset size in crop pixels
    zoom = ins / (2 * bh)
    for j, (col, crop) in enumerate(zip(columns, crops)):
        fig.text(x0 + (j + 0.04) * cw, top + 0.02, _letter(j), fontsize=15, color="black", va="bottom")
        fig.text(x0 + (j + 0.5) * cw, top + 0.005, col.get("label", ""), fontsize=11, ha="center", va="bottom")
        for i in range(nr):
            ax = fig.add_axes([x0 + j * cw + 0.004, top - (i + 1) * rh + 0.004, cw - 0.008, rh - 0.008])
            if i < len(channels):
                c = channels[i]["channel"]
                tint = np.array(_RGB.get(channels[i].get("color") or "gray", (1, 1, 1))) if colored else np.ones(3)
                img = norm(crop[c], c)[..., None] * tint
            else:
                img = np.zeros((n, n, 3))
                for ch in channels:
                    img += norm(crop[ch["channel"]], ch["channel"])[..., None] * np.array(
                        _RGB.get(ch.get("color") or "gray", (1, 1, 1)))
                img = np.clip(img, 0, 1)
            # inset: the EB box, enlarged, bottom right
            box = img[half - bh:half + bh, half - bh:half + bh]
            if box.size:
                idx = np.minimum((np.arange(ins) / zoom).astype(int), box.shape[0] - 1)
                img = img.copy()
                img[n - ins:, n - ins:] = box[idx][:, idx]
            ax.imshow(img, interpolation="nearest")
            ax.add_patch(Rectangle((half - bh - 0.5, half - bh - 0.5), 2 * bh, 2 * bh, fill=False, ec="white", lw=0.9))
            ax.add_patch(Rectangle((n - ins - 0.5, n - ins - 0.5), ins, ins, fill=False, ec="white", lw=1.4))
            for (ax_, ay_) in col.get("arrows", []):
                px_, py_ = float(ax_) - 0.5 - (int(float(col["x"])) - half), float(ay_) - 0.5 - (int(float(col["y"])) - half)
                if 0 <= px_ < n and 0 <= py_ < n:
                    ax.annotate("", xy=(px_, py_ + 0.06 * n), xytext=(px_, py_ + 0.2 * n),
                                arrowprops=dict(arrowstyle="-|>,head_width=0.6,head_length=0.8", color="white", lw=0))
            if j == 0:
                if i < len(channels):
                    ch = channels[i]
                    ax.text(0.04 * n, 0.1 * n, ch.get("name") or f"Ch {ch['channel']}", fontsize=11, va="center",
                            color=matplotlib.colors.to_hex(_RGB.get(ch.get("color") or "gray", (1, 1, 1))))
                else:
                    ax.text(0.04 * n, 0.1 * n, "Merge", fontsize=11, va="center", color="white")
            if i == nr - 1:  # scale bars: 2 µm on the image, 1 µm on the inset
                for L_um, xr in ((2.0, 0.06), (1.0, None)):
                    L = L_um / pixel_um * (1 if xr is not None else zoom)
                    x = xr * n if xr is not None else n - 0.06 * n - L
                    if xr is None and L > ins * 0.8:
                        continue
                    ax.add_patch(Rectangle((x, n - 0.05 * n), L, 0.018 * n, color="white"))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("white")
    if title:
        fig.suptitle(title, y=0.995, fontsize=10, color="#333")
    fig.text(0.995, 0.003, f"scale bars: 2 µm (image), 1 µm (inset); field {context_um:g} µm, inset {inset_um:g} µm",
             fontsize=6.5, ha="right", va="bottom", color="#666")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=200, facecolor="white")
    plt.close(fig)
    return dst
