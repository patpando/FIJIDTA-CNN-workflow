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


def gallery(dapi_by_label: dict, results: pd.DataFrame, pixel_um: float, dst: str | Path,
            cfg: dict | None = None, title: str = "", per_row: int = 8, max_ebs: int = 64,
            z_um: float | None = None) -> Path:
    """EB tiles sorted by area (largest first): FIJIDTAcc's outline in its quality colour, the area above,
    one shared intensity scale. ``dapi_by_label`` maps each results ``Label`` (or None for all) to a
    DAPI stack (Z, Y, X)."""
    rows = results.sort_values("Area", ascending=False).head(max_ebs)
    views = []
    for _, r in rows.iterrows():
        dapi = dapi_by_label.get(str(r.get("Label", "")))
        if dapi is None:
            dapi = dapi_by_label.get(None)
        if dapi is not None:
            views.append(eb_view(dapi, r, pixel_um, cfg, z_um))
    if not views:
        raise ValueError("No measured EBs to show.")
    vmax = float(np.percentile(np.concatenate([v.box.ravel() for v in views]), 99.8))
    vmin = float(np.percentile(np.concatenate([v.box.ravel() for v in views]), 1))
    ncol = min(per_row, len(views))
    nrow = int(np.ceil(len(views) / ncol))
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(1.15 * ncol + 1.0, 1.35 * nrow + 0.9))
        W, H = fig.get_size_inches()
        for i, v in enumerate(views):
            x0 = (0.15 + (i % ncol) * 1.15) / W
            y0 = 1 - (0.75 + (i // ncol + 1) * 1.35) / H
            ax = fig.add_axes([x0, y0, 1.05 / W, 1.05 / H])
            ax.imshow(v.box, cmap="gray", vmin=vmin, vmax=vmax)
            q = str(v.row.get("Quality", ""))[:1]
            _outline(ax, v.mask, QUALITY_COLOR.get(q, ACCENT), 1.1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(QUALITY_COLOR.get(q, "#555"))
            mark = int(v.row.get("Mark", i + 1))
            ax.set_title(f"{v.area:.2f} µm²" + ("" if v.exact else "*"), fontsize=8, pad=2)
            ax.text(1, 1, f"#{mark} {q}", color="white", fontsize=6.5, ha="left", va="top",
                    transform=ax.transData)
            if i == 0:
                nb = v.box.shape[0]
                ax.add_patch(Rectangle((nb - 3 - 1 / pixel_um, nb - 4), 1 / pixel_um, 1.5, color="white"))
                ax.text(nb - 3 - 0.5 / pixel_um, nb - 5, "1 µm", color="white", fontsize=6, ha="center")
        bar = fig.add_axes([(0.3 + ncol * 1.15) / W, 1 - (0.75 + nrow * 1.35) / H, 0.12 / W, (nrow * 1.35 - 0.3) / H])
        bar.imshow(np.linspace(1, 0, 100)[:, None], cmap="gray", aspect="auto")
        bar.set_xticks([])
        bar.set_yticks([0, 99])
        bar.set_yticklabels([f"{vmax:.0f}", f"{vmin:.0f}"], fontsize=7)
        bar.yaxis.tick_right()
        fig.text(0.15 / W, 1 - 0.3 / H, (title + "   " if title else "") + f"{len(views)} EBs, largest first; "
                 "outline = FIJIDTAcc's selection (green good, red bad, yellow saturated)", fontsize=8.5, va="top")
        if not all(v.exact for v in views):
            fig.text(0.15 / W, 1 - 0.55 / H, "* split by Watershed: outline redrawn approximately; area is FIJIDTAcc's",
                     fontsize=7, color="#aaa", va="top")
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=110, facecolor=BG)
        plt.close(fig)
    return dst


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
