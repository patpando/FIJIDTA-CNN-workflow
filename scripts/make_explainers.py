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
    """A wider front lens (at the same focal distance) catches a wider cone of the blue DAPI light;
    oil instead of air lets the steepest rays in. NA = n · sin θ."""
    lam = 0.461  # DAPI emission, µm
    f = 0.8      # focal distance in the drawing
    steps = [(1.0, a) for a in (0.15, 0.3, 0.5, 0.75, 1.1, 1.6, 2.3)] + [(1.515, a) for a in (1.6, 2.0, 2.4)]
    yy, xx = np.mgrid[-1.2:1.2:241j, -1.2:1.2:241j]
    rr = np.hypot(xx, yy)
    frames = []
    for n, a in steps:
        theta = np.arctan(a / f)
        na = min(n * np.sin(theta), 1.45 if n > 1.2 else 0.95)
        res = 0.61 * lam / na
        fig, (ax, b) = plt.subplots(1, 2, figsize=(7.2, 3.6))
        y0, top = -0.2, -0.2 + f
        medium = "#3a5d3a" if n > 1.2 else BG
        ax.add_patch(Rectangle((-2.6, y0), 5.2, f, fc=medium, ec="none", alpha=0.6))
        ax.add_patch(Polygon([[0, y0], [-a, top], [a, top]], closed=True, fc="#3d7bff", alpha=0.55, ec="#6ab0ff"))
        ax.add_patch(matplotlib.patches.Ellipse((0, top + 0.04), 2 * a, 0.16, fc="#bcd6ff", ec="white", lw=1))
        body = max(a, 0.5) + 0.25
        ax.add_patch(Polygon([[-body, top + 0.12], [body, top + 0.12], [body + 0.2, top + 0.75], [-body - 0.2, top + 0.75]],
                             closed=True, fc="#4a4f5a", ec="#888"))
        ax.text(0, top + 0.45, "objective", ha="center", va="center", fontsize=9)
        ax.annotate("", xy=(a, top + 0.22), xytext=(-a, top + 0.22),
                    arrowprops=dict(arrowstyle="<->", color=WARN, lw=1.2))
        ax.text(a + 0.08, top + 0.18, "front lens", color=WARN, fontsize=8)
        ax.plot([0, 0], [y0, top], ":", color=FG, lw=0.8)
        arc = np.linspace(np.pi / 2 - theta, np.pi / 2, 20)
        ax.plot(0.28 * np.cos(arc), y0 + 0.28 * np.sin(arc), color=FG, lw=1)
        ax.text(0.1, y0 + 0.32, "θ", color=FG, fontsize=11)
        ax.add_patch(Rectangle((-2.6, y0 - 0.25), 5.2, 0.25, fc="#8a8f9a", ec="none"))
        ax.plot(0, y0, "o", color="#9fc3ff", ms=6)
        ax.text(-2.5, y0 - 0.18, "slide: one DAPI-stained point", fontsize=8, color=BG)
        ax.text(-2.5, top - 0.15, "oil  n = 1.515" if n > 1.2 else "air  n = 1.0", fontsize=9, color=FG)
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-0.5, 1.45)
        ax.axis("off")
        ax.set_title(f"NA = n · sin θ = {n:.3g} × sin {np.degrees(theta):.0f}° = {na:.2f}", fontsize=10)
        v = 2 * np.pi * na * rr / lam
        with np.errstate(invalid="ignore", divide="ignore"):
            I = np.where(v == 0, 1.0, (2 * j1(v) / v) ** 2)
        b.imshow(I ** 0.5, extent=(-1.2, 1.2, -1.2, 1.2), cmap="Blues_r", vmin=0, vmax=1)
        b.add_patch(Circle((0, 0), res, fill=False, ec=WARN, lw=1.5, ls="--"))
        b.set_xticks([-1, 0, 1])
        b.set_yticks([])
        b.set_xlabel("µm")
        b.set_title(f"the point's image: resolution 0.61·λ/NA = {res:.2f} µm", fontsize=9)
        fig.suptitle("Numerical aperture: a bigger lens angle catches more light, so a sharper image", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "numerical_aperture.gif", ms=800)


# ------------------------------------------------------------------------------------------ circularity
def circularity():
    """Circularity = 4π · area / perimeter², as FIJIDTAcc (ImageJ) reports it: 1 for a circle."""
    import cv2

    px = 0.17
    shapes = [("circle", 0, 1.0, 0), ("ellipse 1.3 : 1", 0, 1.3, 0), ("ellipse 2 : 1", 0, 2.0, 0),
              ("bumpy", 0.12, 1.0, 5), ("lobed", 0.25, 1.0, 4), ("two touching EBs", None, 1, 0)]
    frames = []
    for name, bump, aspect, k in shapes:
        c = (np.arange(-14, 14) + 0.5) * px
        xx, yy = np.meshgrid(c, c)
        if bump is None:
            mask = (np.hypot(xx + 0.55, yy) < 0.62) | (np.hypot(xx - 0.55, yy) < 0.62)
        else:
            r = np.hypot(xx * np.sqrt(aspect) / aspect ** 0.0 / np.sqrt(aspect) * 1.0, yy)
            phi = np.arctan2(yy, xx)
            R = 1.02 * (1 + bump * np.cos(k * phi))
            mask = np.hypot(xx / np.sqrt(aspect), yy * np.sqrt(aspect)) < R
        m8 = mask.astype(np.uint8)
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = sum(cv2.arcLength(cn, True) for cn in cnts) * px
        area = mask.sum() * px * px
        circ = min(1.0, 4 * np.pi * area / per ** 2) if per else 0
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 0.8]})
        a.imshow(mask, cmap="Blues", extent=(c[0] - px / 2, c[-1] + px / 2, c[0] - px / 2, c[-1] + px / 2), vmin=0, vmax=1.4)
        for cn in cnts:
            pts = cn[:, 0, :] * px + c[0]
            a.plot(np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]], color=WARN, lw=1.5)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"{name}: area {area:.2f} µm², perimeter {per:.2f} µm", fontsize=9)
        b.barh([0], [circ], color=GOOD if circ > 0.8 else WARN, height=0.5)
        b.set_xlim(0, 1)
        b.set_ylim(-1, 1)
        b.set_yticks([])
        b.axvline(1, color=FG, lw=0.8, ls=":")
        b.set_xlabel("circularity  (1 = perfect circle)")
        b.set_title(f"4π · {area:.2f} / {per:.2f}² = {circ:.2f}", fontsize=10)
        fig.suptitle("Circularity: how round the measured EB is (FIJIDTAcc's 'circularity' column)", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "circularity.gif", ms=1300, hold_last=2)


def _synthetic_cell(H=200, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :H]
    img = 0.08 + 0.03 * rng.standard_normal((H, H)) + 0.12 * (xx / H)       # uneven background
    img += 0.55 * np.exp(-(((xx - 70) / 38) ** 2 + ((yy - 95) / 30) ** 2) ** 2)  # macronucleus
    img += 0.45 * np.exp(-(((xx - 128) / 9) ** 2 + ((yy - 70) / 9) ** 2))      # micronucleus
    ebs = [(150, 150), (40, 165), (170, 40), (104, 112)]                         # one EB next to the MAC
    for x, y in ebs:
        img += 0.5 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 18)
    return np.clip(img, 0, 1), ebs


# ---------------------------------------------------------------------------------------------- filters
def filters():
    """The CNN's preprocessing, step by step, on a synthetic cell (same code as the app: ebmn.preprocess)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ebmn.config import load_config
    from ebmn.preprocess import extra_filter, preprocess_steps

    img, ebs = _synthetic_cell()
    img8 = (img * 120).astype(np.uint8)  # dim, like a 12-bit image scaled to 8 bits
    cfg = load_config("tetrahymena_eb_40x")["preprocess"]
    steps = preprocess_steps(img8, cfg)
    notes = {"input": "max projection: dim, uneven background, a big macronucleus",
             "top-hat": "top-hat (11 px disk): keeps bright things smaller than the disk, removes the rest",
             "CLAHE": "CLAHE: local contrast boost, so faint EBs stand out",
             "Gaussian blur": "Gaussian blur (σ 0.5): smooths pixel noise; this is what the CNN sees"}
    extra = [("difference of Gaussians", preprocess_steps(img8, {**cfg, "dog": {**cfg["dog"], "enabled": True}})[1][1],
              "DoG (σ 1 − σ 6): band-pass, an alternative to top-hat"),
             ("Laplacian of Gaussian", extra_filter(img8, "log", 2.0), "LoG (σ 2): lights up round spots ≈ 3 px across"),
             ("median", extra_filter(img8, "median", 5), "median (5 px): removes salt noise, keeps edges")]
    row = 112  # the line through the macronucleus and the EB beside it
    frames = []
    for name, im, note in [(n, i, notes.get(n, n)) for n, i in steps] + extra:
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.1]})
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.axhline(row, color=ACCENT, lw=0.8, ls="--")
        a.axis("off")
        a.set_title(name, fontsize=10)
        b.plot(im[row].astype(float), color=ACCENT)
        b.set_ylim(0, 260)
        b.set_xlabel("x (px) along the dashed line")
        b.set_ylabel("value")
        b.axvline(104, color=GOOD, lw=0.8, ls=":")
        b.text(106, 240, "EB", color=GOOD, fontsize=8)
        b.text(35, 240, "macronucleus", color=FG, fontsize=8)
        b.set_title(note, fontsize=8.5, wrap=True)
        fig.suptitle("Filters: making EBs stand out before the CNN looks", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "filters.gif", ms=1600, hold_last=1)


# --------------------------------------------------------------------------------------------- pipeline
def pipeline():
    """CNN1 finds EBs → you review → FIJIDTAcc measures and makes masks (ground truth) → CNN2 (U-Net) learns to segment."""
    img, ebs = _synthetic_cell()
    yy, xx = np.mgrid[:50, :50]
    boxes = []
    for x, y in ebs:
        box = img[y - 25:y + 25, x - 25:x + 25] if 25 <= y <= 175 and 25 <= x <= 175 else None
        if box is not None:
            boxes.append(box)
    mask = (np.hypot(xx - 25, yy - 25) < 5).astype(float)
    stages = [
        ("1  CNN1 finds candidates", "50 px window scores every position;\nhits become candidate points"),
        ("2  You review", "keep, delete or add marks,\non each EB's sharpest slice"),
        ("3  FIJIDTAcc measures", "per EB: a box around the mark, threshold\n→ mask, area, intensity, circularity, G/B/S"),
        ("4  Ground truth for CNN2", "the EB boxes (smallStack) and their\nmasks (_BW) become U-Net training data"),
        ("5  CNN2 (U-Net) segments", "it learns to draw the mask itself;\nchecked against FIJIDTAcc (IoU), then measures"),
    ]
    frames = []
    for k, (title, note) in enumerate(stages):
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.02, 0.05, 0.45, 0.78])
        a.imshow(img, cmap="gray", vmin=0, vmax=1)
        a.axis("off")
        if k == 0:
            for x, y in ebs + [(128, 70)]:
                a.add_patch(Circle((x, y), 7, fill=False, ec=WARN, lw=1.5))
        elif k == 1:
            for x, y in ebs:
                a.add_patch(Circle((x, y), 7, fill=False, ec="cyan", lw=1.5))
            a.plot([128 - 8, 128 + 8], [70 - 8, 70 + 8], color="red", lw=2)
            a.plot([128 - 8, 128 + 8], [70 + 8, 70 - 8], color="red", lw=2)
        else:
            for x, y in ebs:
                a.add_patch(Rectangle((x - 25, y - 25), 50, 50, fill=False, ec=GOOD, lw=1))
                a.add_patch(Circle((x, y), 5, fill=False, ec=GOOD, lw=1.5))
        for j, (t, _) in enumerate(stages):
            fig.text(0.52, 0.86 - j * 0.07, t, fontsize=9, color=FG if j == k else "#777",
                     weight="bold" if j == k else "normal")
        fig.text(0.52, 0.47, note, fontsize=9, color=FG, va="top")
        if k >= 2:
            for j, bx in enumerate(boxes[:3]):
                ax = fig.add_axes([0.52 + j * 0.13, 0.05, 0.11, 0.22])
                ax.imshow(bx, cmap="gray", vmin=0, vmax=1)
                if k >= 3:
                    ax.contour(mask, levels=[0.5], colors=[GOOD if k == 3 else ACCENT], linewidths=1.5)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_title({2: "EB boxes", 3: "boxes + FIJIDTAcc masks", 4: "U-Net masks"}[k], fontsize=8,
                                 loc="left")
        fig.suptitle("From CNN1 to CNN2: how FIJIDTAcc's measurements train the next model", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "pipeline.gif", ms=2200, hold_last=1)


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


# ----------------------------------------------------------------------------------------------- slices
def _blob3d(shape=(15, 64, 64), centres=((7, 32, 32),), sxy=2.0, sz=3.0):
    z, y, x = np.mgrid[:shape[0], :shape[1], :shape[2]]
    out = np.zeros(shape, np.float32)
    for cz, cy, cx in centres:
        out += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sxy ** 2) - (z - cz) ** 2 / (2 * sz ** 2))
    return out


def slices():
    """A z-stack: the focus steps through the cell; an EB is sharpest on one slice (mark it there)."""
    dz = 0.3
    vol = _blob3d(centres=((6, 30, 22), (9, 36, 44)), sxy=2.2, sz=2.4)
    vol += 0.04 * np.random.default_rng(2).standard_normal(vol.shape)
    frames = []
    for k in range(vol.shape[0]):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1]})
        side = vol[:, 30, :] + vol[:, 36, :]
        a.imshow(side, cmap="gray", aspect=dz / 0.17, origin="lower", vmin=0, vmax=1.2)
        a.axhline(k, color=WARN, lw=2)
        a.set_xlabel("x (pixels)")
        a.set_ylabel(f"slice (z step {dz} µm)")
        a.set_title("side view (x-z) of two EBs", fontsize=9)
        b.imshow(vol[k], cmap="gray", vmin=0, vmax=1.1)
        b.axis("off")
        sharp = {6: "left EB sharpest: mark it on this slice", 9: "right EB sharpest: mark it on this slice"}
        b.set_title(f"slice {k + 1} of {vol.shape[0]}  (z = {k * dz:.1f} µm)", fontsize=9)
        if k in sharp:
            b.text(32, 60, sharp[k], color=GOOD, ha="center", fontsize=9)
        fig.suptitle("Slices: the microscope images one focal plane at a time", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "slices.gif", ms=450, hold_last=2)


# -------------------------------------------------------------------------------------------------- PSF
def psf():
    """The point spread function (calculated with ebmn.psf, NA 1.3 oil, DAPI), and what deconvolution does."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ebmn.psf import richardson_lucy, widefield_psf

    px, dz = 0.1, 0.2
    h = widefield_psf(px, dz, na=1.3, nz=31, nxy=31)
    hz = h / h.max()
    frames = []
    c = h.shape[0] // 2
    for k in list(range(2, h.shape[0] - 2, 2)):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6))
        a.imshow(hz[:, c, :] ** 0.4, cmap="inferno", aspect=dz / px, origin="lower")
        a.axhline(k, color=ACCENT, lw=1.5)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title("one point, side view (x-z): an hourglass", fontsize=9)
        b.imshow((hz[k] / hz[k].max()) ** 0.6, cmap="inferno", vmin=0, vmax=1)
        b.axis("off")
        b.set_title(f"x-y at {(k - c) * dz:+.1f} µm from focus ({100 * hz[k].max():.0f}% as bright)", fontsize=9)
        fig.suptitle("PSF: how the microscope spreads one point of light (widefield, NA 1.3)", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    # blur and deconvolution, side view
    truth = np.zeros((31, 48, 48), np.float32)
    for z, y, x in ((15, 24, 14), (15, 24, 22), (12, 24, 34)):
        truth[z - 1:z + 1, y - 1:y + 2, x - 1:x + 2] = 1
    from scipy.signal import fftconvolve

    blurred = np.clip(fftconvolve(truth, h, mode="same"), 0, None)
    blurred += 0.002 * np.random.default_rng(0).random(blurred.shape)
    decon = richardson_lucy(blurred, h, iterations=30)
    for title, vol in (("true EBs (sharp)", truth), ("recorded = true blurred by the PSF", blurred),
                       ("deconvolved (Richardson-Lucy, 30 iterations)", decon)):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6))
        a.imshow(vol[:, 24, :], cmap="inferno", aspect=dz / px, origin="lower")
        a.set_title("side view (x-z)", fontsize=9)
        a.axis("off")
        b.imshow(vol[15], cmap="inferno")
        b.set_title("x-y at focus", fontsize=9)
        b.axis("off")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        frames += [_frame(fig)] * 4
    _save(frames, "psf.gif", ms=350, hold_last=2)


# -------------------------------------------------------------------------------------- CNN training
def _patches(n, rng, P=50):
    yy, xx = np.mgrid[:P, :P]
    X, y = [], []
    for i in range(n):
        img = 0.1 + 0.08 * rng.standard_normal((P, P))
        kind = i % 4
        if kind in (0, 1):  # EB: small round spot near the centre
            cx, cy = 25 + rng.normal(0, 2, 2)
            img += rng.uniform(0.15, 0.6) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rng.uniform(1.5, 2.5) ** 2))
            label = 1
        elif kind == 2:  # piece of a macronucleus: big and bright
            cx, cy = rng.uniform(-10, 60, 2)
            img += 0.6 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 15 ** 2))
            label = 0
        else:  # background, maybe an off-centre spot
            if rng.random() < 0.6:
                cx, cy = rng.choice([5, 45]), rng.uniform(0, 50)
                img += 0.5 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 8)
            label = 0
        X.append(np.clip(img, 0, 1))
        y.append(label)
    return np.array(X, np.float32), np.array(y)


def training():
    """A real (tiny) training run of the app's CNN on synthetic patches: it learns from your examples."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import torch

    from ebmn.detect_cnn import SimplePatchClassifier

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    X, y = _patches(160, rng)
    Xt, yt = _patches(8, np.random.default_rng(42))
    order = [0, 2, 1, 3, 4, 6, 5, 7]
    Xt, yt = Xt[order], yt[order]
    model = SimplePatchClassifier(50)
    opt = torch.optim.SGD(model.parameters(), lr=0.004, momentum=0.5)
    tx = torch.from_numpy((X - 0.5) / 0.5)[:, None]
    ty = torch.from_numpy(y).long()
    ttx = torch.from_numpy((Xt - 0.5) / 0.5)[:, None]
    losses, frames = [], []
    for epoch in range(0, 13):
        if epoch:
            model.train()
            perm = torch.randperm(len(tx))
            tot = 0.0
            for i in range(0, len(tx), 32):
                idx = perm[i:i + 32]
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(tx[idx]), ty[idx])
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(idx)
            losses.append(tot / len(tx))
        model.eval()
        with torch.no_grad():
            p = torch.softmax(model(ttx), 1)[:, 1].numpy()
        w = model.features[0].weight.detach().numpy()[:, 0]
        fig = plt.figure(figsize=(7.2, 3.6))
        for j in range(8):
            ax = fig.add_axes([0.02 + (j % 4) * 0.105, 0.44 - (j // 4) * 0.4, 0.095, 0.3])
            ax.imshow(Xt[j], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ok = (p[j] > 0.5) == bool(yt[j])
            ax.set_title(f"{'EB' if yt[j] else 'not'}: {p[j]:.2f}", fontsize=8, color=GOOD if ok else WARN)
        fig.text(0.02, 0.84, "new patches it never saw: P(EB)", fontsize=8.5, color=FG)
        la = fig.add_axes([0.5, 0.16, 0.22, 0.62])
        la.plot(range(1, len(losses) + 1), losses, "o-", color=ACCENT, ms=3)
        la.set_xlim(0.5, 12.5)
        la.set_ylim(0, 0.75)
        la.set_xlabel("epoch")
        la.set_title("loss (lower = fewer mistakes)", fontsize=8.5)
        for j in range(16):
            ax = fig.add_axes([0.76 + (j % 4) * 0.055, 0.6 - (j // 4) * 0.13, 0.05, 0.1])
            ax.imshow(w[j], cmap="RdBu_r", vmin=-0.6, vmax=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.text(0.76, 0.76, "first-layer filters\n(what it learned to look for)", fontsize=8, color=FG)
        fig.suptitle(f"Training the CNN: epoch {epoch} of 12", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "training.gif", ms=650, hold_last=4)


# ------------------------------------------------------------------------------------------------ U-Net
def unet():
    """CNN2 (U-Net): EB box in, mask out; it learns from FIJIDTAcc's masks."""
    P = 50
    yy, xx = np.mgrid[:P, :P]
    rng = np.random.default_rng(1)
    box = 0.1 + 0.05 * rng.standard_normal((P, P)) + 0.9 * np.exp(-(((xx - 26) / 4.5) ** 2 + ((yy - 24) / 3.6) ** 2))
    truth = np.hypot((xx - 26) / 4.5, (yy - 24) / 3.6) < 1.2
    # encoder / decoder blocks: (x, width, height, label)
    blocks = [(0.04, 0.13, 0.5, "EB box"), (0.22, 0.07, 0.4, "conv 25²"), (0.33, 0.06, 0.28, "conv 12²"),
              (0.43, 0.05, 0.16, "6²"), (0.52, 0.06, 0.28, "up 12²"), (0.62, 0.07, 0.4, "up 25²"),
              (0.73, 0.13, 0.5, "mask")]
    frames = []
    for k in range(len(blocks) + 2):
        fig = plt.figure(figsize=(7.2, 3.6))
        bg = fig.add_axes([0, 0, 1, 1])
        bg.set_xlim(0, 1)
        bg.set_ylim(0, 1)
        bg.axis("off")
        for j, (x, w, h, lab) in enumerate(blocks):
            on = j <= k
            y0 = 0.47 - h / 2
            if j in (0, len(blocks) - 1):
                ax = fig.add_axes([x, y0, w, h])
                ax.imshow(box if j == 0 else (truth if k >= len(blocks) else np.zeros_like(truth)),
                          cmap="gray" if j == 0 else "Greens", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0 and k >= len(blocks) + 1:
                    ax.contour(truth, levels=[0.5], colors=[ACCENT], linewidths=1.5)
            else:
                bg.add_patch(Rectangle((x, y0), w, h, fc=ACCENT if on else "#3a3f4a", ec="#888", alpha=0.85 if on else 1))
            bg.text(x + w / 2, y0 - 0.03, lab, ha="center", va="top", fontsize=8, color=FG)
            if j < len(blocks) - 1:
                nx = blocks[j + 1][0]
                bg.annotate("", xy=(nx, 0.47), xytext=(x + w, 0.47),
                            arrowprops=dict(arrowstyle="->", color=FG if j < k else "#555", lw=1))
        for a_, b_ in ((1, 5), (2, 4)):  # skip connections keep fine detail for the outline
            xa = blocks[a_][0] + blocks[a_][1] / 2
            xb = blocks[b_][0] + blocks[b_][1] / 2
            ya = 0.47 + blocks[a_][2] / 2
            col = WARN if k >= b_ else "#555"
            top = 0.47 + blocks[1][2] / 2 + (0.1 if a_ == 1 else 0.05)
            bg.plot([xa, xa, xb, xb], [ya, top, top, ya], color=col, lw=1, ls="--")
        bg.text(0.5, 0.82, "skip connections (dashed) carry fine detail across, so the outline stays sharp",
                ha="center", fontsize=8.5, color=FG)
        msg = ("output: a mask of the EB; checked against FIJIDTAcc's mask (IoU), then area and circularity "
               "are measured from it" if k >= len(blocks) else "the image is squeezed to find the EB, then expanded "
               "back to full size to draw its outline")
        bg.text(0.5, 0.06, msg, ha="center", fontsize=8.5, color=GOOD if k >= len(blocks) else FG)
        fig.suptitle("CNN2 (U-Net): from an EB box to its outline", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "unet.gif", ms=700, hold_last=4)


if __name__ == "__main__":
    which = sys.argv[1:] or ["pixel_size", "numerical_aperture", "circularity", "filters", "pipeline", "cnn", "slices",
                             "psf", "training", "unet"]
    for name in which:
        globals()[name]()
