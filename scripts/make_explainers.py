"""Make the short explainer animations shown in the app's ⓘ help and in the README.

    python scripts/make_explainers.py            # writes ebmn/ui/explainers/*.gif

They are drawn from formulas and synthetic shapes (no microscopy images): pixel size and measured
area, numerical aperture and the Airy disk, and how CNN1 slides a 50 px window over the image.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.special import j1  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "ebmn" / "ui" / "explainers"
BG, FG, ACCENT, GOOD, WARN = "#262930", "#e6e6e6", "#6ab0ff", "#5fd068", "#f0a030"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#555", "font.size": 10})


def _frame(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _save(frames, name, ms=350, hold_last=6):
    frames = frames + [frames[-1]] * hold_last
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    OUT.mkdir(parents=True, exist_ok=True)
    pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print(OUT / name, f"{(OUT / name).stat().st_size / 1024:.0f} kB")


# ---------------------------------------------------------------------------------------- pixel size
def pixel_size():
    r_um, true_area = 1.02, np.pi * 1.02 ** 2
    sizes = [0.6, 0.5, 0.4, 0.34, 0.3, 0.25, 0.2, 0.17, 0.14, 0.1, 0.07, 0.05]
    measured = []
    for px in sizes:
        c = (np.arange(-int(2 / px) - 1, int(2 / px) + 2) + 0.5) * px  # pixel centres, circle at a pixel corner
        xx, yy = np.meshgrid(c, c)
        measured.append(((xx ** 2 + yy ** 2) <= r_um ** 2).sum() * px * px)
    frames = []
    for k, px in enumerate(sizes):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
        c = (np.arange(-int(1.6 / px) - 1, int(1.6 / px) + 2) + 0.5) * px
        for x in c:
            for y in c:
                inside = x * x + y * y <= r_um ** 2
                a.add_patch(Rectangle((x - px / 2, y - px / 2), px, px, facecolor=ACCENT if inside else BG,
                                      edgecolor="#555", lw=0.4, alpha=0.85 if inside else 1))
        a.add_patch(Circle((0, 0), r_um, fill=False, ec=WARN, lw=2))
        a.set_xlim(-1.5, 1.5)
        a.set_ylim(-1.5, 1.5)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"pixel = {px:.2f} µm   (EB radius {r_um} µm = {r_um / px:.1f} px)", fontsize=9)
        b.axhline(true_area, color=WARN, lw=1.5, label=f"true area {true_area:.2f} µm²")
        b.plot(sizes[: k + 1], measured[: k + 1], "o-", color=ACCENT, label="area counted from pixels")
        b.set_xlim(0.65, 0.0)
        b.set_ylim(1.5, 5.0)
        b.set_xlabel("pixel size (µm)  →  smaller pixels")
        b.set_ylabel("area (µm²)")
        b.legend(loc="upper right", fontsize=8, facecolor=BG, edgecolor="#555", labelcolor=FG)
        b.set_title(f"measured {measured[k]:.2f} µm²  ({100 * (measured[k] / true_area - 1):+.0f}%)", fontsize=9)
        fig.suptitle("Pixel size: area = number of pixels × pixel width²", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "pixel_size.gif", ms=700)


# ---------------------------------------------------------------------------------- numerical aperture
def numerical_aperture():
    lam = 0.461  # DAPI emission, µm
    steps = [(1.0, na) for na in (0.25, 0.4, 0.55, 0.7, 0.85, 0.95)] + [(1.515, na) for na in (1.1, 1.25, 1.3, 1.4)]
    yy, xx = np.mgrid[-1.2:1.2:241j, -1.2:1.2:241j]
    rr = np.hypot(xx, yy)
    frames = []
    for n, na in steps:
        theta = np.arcsin(na / n)
        res = 0.61 * lam / na
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6))
        # objective and light cone
        a.add_patch(Polygon([[-1.6, 1.25], [1.6, 1.25], [1.1, 0.75], [-1.1, 0.75]], closed=True, fc="#4a4f5a", ec="#888"))
        a.text(0, 1.0, "objective", ha="center", va="center", fontsize=9)
        medium = "#3a5d3a" if n > 1.2 else BG
        a.add_patch(Rectangle((-2, -0.2), 4, 0.95, fc=medium, ec="none", alpha=0.6))
        h = 0.95
        half = min(h * np.tan(theta), 1.9)
        a.add_patch(Polygon([[0, -0.2], [-half, 0.75], [half, 0.75]], closed=True, fc=ACCENT, alpha=0.45, ec=ACCENT))
        a.plot([0, 0], [-0.2, 0.75], ":", color=FG, lw=0.8)
        a.add_patch(Rectangle((-2, -0.45), 4, 0.25, fc="#8a8f9a", ec="none"))
        a.plot(0, -0.2, "o", color="white", ms=5)
        a.text(0.08, 0.05, "θ", color=FG, fontsize=11)
        a.text(-1.9, -0.38, "slide + sample", fontsize=8, color=BG)
        a.text(-1.9, 0.55, "oil  n = 1.515" if n > 1.2 else "air  n = 1.0", fontsize=9, color=FG)
        a.set_xlim(-2, 2)
        a.set_ylim(-0.5, 1.35)
        a.axis("off")
        a.set_title(f"NA = n · sin θ = {n:.3g} × sin {np.degrees(theta):.0f}° = {na:.2f}", fontsize=10)
        # Airy disk of one point (what one tiny EB looks like at best focus)
        v = 2 * np.pi * na * rr / lam
        with np.errstate(invalid="ignore", divide="ignore"):
            I = np.where(v == 0, 1.0, (2 * j1(v) / v) ** 2)
        b.imshow(I ** 0.5, extent=(-1.2, 1.2, -1.2, 1.2), cmap="gray", vmin=0, vmax=1)
        b.add_patch(Circle((0, 0), res, fill=False, ec=WARN, lw=1.5, ls="--"))
        px = 0.17
        for g in np.arange(-1.2, 1.21, px):
            b.axvline(g, color=ACCENT, lw=0.3, alpha=0.5)
            b.axhline(g, color=ACCENT, lw=0.3, alpha=0.5)
        b.set_xticks([-1, 0, 1])
        b.set_yticks([])
        b.set_xlabel("µm   (blue grid: 0.17 µm pixels)")
        b.set_title(f"one point blurs to {2 * res:.2f} µm (resolution 0.61·λ/NA = {res:.2f} µm)", fontsize=9)
        fig.suptitle("Numerical aperture: a wider light cone gives a sharper image", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "numerical_aperture.gif", ms=800)


# ------------------------------------------------------------------------------------------------ CNN
def cnn():
    rng = np.random.default_rng(3)
    H = W = 200
    yy, xx = np.mgrid[:H, :W]
    img = 0.08 + 0.03 * rng.standard_normal((H, W))
    img += 0.55 * np.exp(-(((xx - 70) / 38) ** 2 + ((yy - 95) / 30) ** 2) ** 2)  # macronucleus
    img += 0.45 * np.exp(-(((xx - 128) / 9) ** 2 + ((yy - 70) / 9) ** 2))      # micronucleus
    ebs = [(150, 150), (40, 165), (170, 40)]
    for x, y in ebs:
        img += 0.8 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 18)
    img = np.clip(img, 0, 1)
    P, S = 50, 30

    def score(x0, y0):  # stands in for the trained CNN: is a small round EB near the patch centre?
        cx, cy = x0 + P / 2, y0 + P / 2
        d = min(np.hypot(cx - x, cy - y) for x, y in ebs)
        return float(np.clip(1.05 - d / 22, 0.02, 0.97))

    hits, frames = [], []
    positions = [(x0, y0) for y0 in range(0, H - P + 1, S) for x0 in range(0, W - P + 1, S)]
    for x0, y0 in positions:
        p = score(x0, y0)
        if p > 0.5:
            hits.append((x0 + P / 2, y0 + P / 2, p))
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.02, 0.04, 0.45, 0.78])
        a.imshow(img, cmap="gray", vmin=0, vmax=1)
        a.add_patch(Rectangle((x0, y0), P, P, fill=False, ec=ACCENT, lw=2))
        for hx, hy, hp in hits:
            a.add_patch(Rectangle((hx - P / 2, hy - P / 2), P, P, fill=False, ec=GOOD, lw=0.8, alpha=0.6))
        a.axis("off")
        a.set_title("max projection, preprocessed", fontsize=9)
        pa = fig.add_axes([0.52, 0.42, 0.18, 0.36])
        pa.imshow(img[y0:y0 + P, x0:x0 + P], cmap="gray", vmin=0, vmax=1)
        pa.set_xticks([])
        pa.set_yticks([])
        pa.set_title("50 × 50 px patch", fontsize=9)
        fig.text(0.715, 0.6, "→ CNN →", fontsize=12, color=FG, va="center")
        ba = fig.add_axes([0.9, 0.42, 0.05, 0.36])
        ba.bar([0], [p], color=GOOD if p > 0.5 else "#777", width=0.8)
        ba.axhline(0.5, color=WARN, lw=1, ls="--")
        ba.set_ylim(0, 1)
        ba.set_xticks([])
        ba.set_yticks([0, 0.5, 1])
        ba.set_title(f"EB? {p:.2f}", fontsize=9)
        fig.text(0.52, 0.22, "The window slides 5 px at a time (30 px here).\nEvery patch gets a probability; above the "
                 "minimum\nconfidence (dashed) it becomes a candidate.", fontsize=8.5, color=FG)
        fig.suptitle("CNN1: a 50 px window scores every position for 'EB or not'", fontsize=11)
        frames.append(_frame(fig))
    # non-maximum suppression: overlapping candidates -> one point per EB
    fig = plt.figure(figsize=(7.2, 3.6))
    a = fig.add_axes([0.02, 0.04, 0.45, 0.78])
    a.imshow(img, cmap="gray", vmin=0, vmax=1)
    for x, y in ebs:
        a.add_patch(Circle((x, y), 7, fill=False, ec="cyan", lw=2))
    a.axis("off")
    a.set_title("after merging overlaps (NMS)", fontsize=9)
    fig.text(0.52, 0.55, "Overlapping candidates are merged into\none point per EB (non-maximum suppression).\n\n"
             "Note: the large macronucleus and the\nmicronucleus are not EBs, so they score low.\n\n"
             "You then review: keep, delete or add points,\nand FIJIDTAcc measures each one.", fontsize=9, color=FG,
             va="center")
    fig.suptitle("CNN1: candidates for you to review", fontsize=11)
    frames.append(_frame(fig))
    _save(frames, "cnn.gif", ms=300, hold_last=10)


if __name__ == "__main__":
    which = sys.argv[1:] or ["pixel_size", "numerical_aperture", "cnn"]
    for name in which:
        globals()[name]()
