"""Make the short explainer animations shown in the app's ⓘ help and in the README.

    python scripts/make_explainers.py            # writes ebmn/ui/explainers/*.gif

They are drawn from formulas and synthetic shapes (no microscopy images). The app's Learn window,
the ⓘ help and the README's "Learn" gallery all show them; their order and captions live in
``ebmn/ui/help.py`` (``LEARN``). One GIF: ``python scripts/make_explainers.py unet``.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.special import j1  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebmn.explain import INTENSITY, intensity_bar, scale_bar, tint_cmap  # noqa: E402

# EBMN_EXPLAINERS_OUT: write somewhere else, e.g. when EBMN_EXAMPLE puts a real image in (those GIFs hold
# microscopy data and must not be committed into ebmn/ui/explainers).
OUT = Path(os.environ.get("EBMN_EXPLAINERS_OUT") or Path(__file__).resolve().parent.parent / "ebmn" / "ui" / "explainers")
BG, FG, ACCENT, GOOD, WARN = "#262930", "#e6e6e6", "#6ab0ff", "#5fd068", "#f0a030"
BAD_C = "#ff6b6b"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#555", "font.size": 10})


def _frame(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _save(frames, name, ms=350, hold_last=6, colors=64):
    frames = frames + [frames[-1]] * hold_last
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=colors) for f in frames]
    OUT.mkdir(parents=True, exist_ok=True)
    pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print(OUT / name, f"{(OUT / name).stat().st_size / 1024:.0f} kB")


# ------------------------------------------------------------------------------- fluorescence microscopy
def _example_dapi():
    """A real DAPI crop for the 'camera image' (EBMN_EXAMPLE="stack.tif:channel:slice:y0:y1:x0:x1"),
    or None to draw a made-up cell. Microscopy images never go in git; this reads the user's own file."""
    spec = os.environ.get("EBMN_EXAMPLE")
    if not spec:
        return None
    from ebmn import stack

    path, ch, z, y0, y1, x0, x1 = spec.rsplit(":", 6)
    img = np.asarray(stack.lazy_dapi(path, int(ch))[int(z) - 1], dtype=float)[int(y0):int(y1), int(x0):int(x1)]
    lo, hi = np.percentile(img, [1, 99.7])
    return np.clip((img - lo) / (hi - lo), 0, 1)


def fluorescence():
    """DAPI fluorescence and the epifluorescence light path, with photons moving through it."""
    from matplotlib.patches import FancyBboxPatch

    UV, BLUE = "#a070ff", "#4f8dff"
    wl = np.linspace(300, 600, 400)

    def band(c, w, left=1.0, right=1.0):
        s = np.where(wl < c, w * left, w * right)
        return np.exp(-((wl - c) / s) ** 2)

    exc = band(358, 22, 1.4, 0.8)  # DAPI bound to DNA: excitation peak ~358 nm
    em = band(461, 38, 0.8, 1.5)  # emission peak ~461 nm
    yy, xx = np.mgrid[:60, :60]
    rng = np.random.default_rng(3)
    cell = 0.9 * np.exp(-(((xx - 26) / 11) ** 2 + ((yy - 30) / 9) ** 2) ** 1.5)  # macronucleus
    cell += 0.75 * np.exp(-((xx - 37) ** 2 + (yy - 22) ** 2) / 3)  # micronucleus, in the macronucleus' notch
    cell += np.exp(-((xx - 47) ** 2 + (yy - 46) ** 2) / 6)  # EB, outside the nucleus
    cell = np.clip(cell + 0.03 * rng.standard_normal(cell.shape), 0, 1)
    real = _example_dapi()
    if real is not None:
        cell = real
    dapi = np.zeros(cell.shape + (3,))
    dapi[..., 0], dapi[..., 1], dapi[..., 2] = 0.2 * cell, 0.45 * cell, cell

    stages = [
        (0, 6, "1. UV light (~358 nm) hits DAPI, a dye that sits in the minor groove of AT-rich DNA"),
        (6, 12, "2. DAPI re-emits blue light (~461 nm): longer wavelength, less energy (the Stokes shift)"),
        (12, 18, "3. Bound to DNA, DAPI is ~20x brighter, so DNA glows and the rest of the cell stays dark"),
        (18, 24, "4. The dichroic mirror sends UV down and lets only the blue light back up to the camera"),
    ]
    # light path (axes coords): lamp at right, dichroic in the middle, sample below, camera above
    lamp, dich, samp, cam = (0.93, 0.55), (0.45, 0.55), (0.45, 0.1), (0.45, 0.95)
    stages = [(2 * a, 2 * b, txt) for a, b, txt in stages]  # twice the frames: smoother photons
    frames = []
    for f in range(48):
        stage = next(i for i, (a, b, _) in enumerate(stages) if a <= f < b)
        fig = plt.figure(figsize=(7.2, 4.0))
        # spectra
        sp = fig.add_axes([0.07, 0.5, 0.38, 0.36])
        sp.fill_between(wl, exc, color=UV, alpha=0.35 if stage != 1 else 0.15)
        sp.plot(wl, exc, color=UV, lw=1.5, label="absorbs (excitation)")
        if stage >= 1:
            sp.fill_between(wl, em, color=BLUE, alpha=0.35)
            sp.plot(wl, em, color=BLUE, lw=1.5, label="emits (emission)")
            sp.annotate("", xy=(461, 1.08), xytext=(358, 1.08), arrowprops=dict(arrowstyle="->", color=FG))
            sp.text(410, 1.12, "Stokes shift", ha="center", fontsize=7.5)
        if stage >= 3:
            sp.axvspan(330, 385, color=UV, alpha=0.12)
            sp.axvline(400, color=FG, ls="--", lw=1)
            sp.axvspan(435, 485, color=BLUE, alpha=0.12)
            sp.text(400, 0.55, " dichroic\n 400 nm", fontsize=7)
        sp.set_xlim(300, 600)
        sp.set_ylim(0, 1.25)
        sp.set_yticks([])
        sp.set_xlabel("wavelength (nm)")
        sp.legend(fontsize=7, loc="upper right", frameon=False)
        sp.set_title("DAPI bound to DNA", fontsize=9.5)
        # what the camera sees
        im = fig.add_axes([0.07, 0.07, 0.19, 0.25])
        im.imshow(dapi * (0 if stage == 0 else (0.25 if stage == 1 else 1)), interpolation="bilinear")
        im.set_xticks([])
        im.set_yticks([])
        im.set_ylabel("camera image", fontsize=8)
        if stage >= 2 and real is not None:
            fig.text(0.28, 0.24, "your image (DAPI)", fontsize=7.5, color=BLUE)
            fig.text(0.28, 0.18, "1 EB (top)", fontsize=7.5, color=BLUE)
            fig.text(0.28, 0.12, "2 macronucleus (bottom)", fontsize=7.5, color=BLUE)
        elif stage >= 2:
            for num, (x, y) in enumerate([(11, 17), (43, 15), (55, 53)], 1):  # numbers next to each object
                im.text(x, y, str(num), color="white", fontsize=7, ha="center", va="center", weight="bold")
            fig.text(0.28, 0.24, "1 macronucleus (MAC)", fontsize=7.5, color=BLUE)
            fig.text(0.28, 0.18, "2 micronucleus (MIC)", fontsize=7.5, color=BLUE)
            fig.text(0.28, 0.12, "3 EB", fontsize=7.5, color=BLUE)
        # light path
        lp = fig.add_axes([0.5, 0.08, 0.48, 0.8])
        lp.set_xlim(0, 1)
        lp.set_ylim(0, 1)
        lp.axis("off")
        lp.add_patch(FancyBboxPatch((0.86, 0.49), 0.12, 0.12, boxstyle="round,pad=0.01", fc="#555", ec=FG))
        lp.text(0.92, 0.44, "UV lamp\n/ LED", ha="center", va="top", fontsize=7.5)
        lp.add_patch(Rectangle((0.72, 0.48), 0.025, 0.14, fc=UV, alpha=0.6))
        lp.text(0.73, 0.44, "excitation\nfilter", ha="center", va="top", fontsize=7)
        lp.plot([0.37, 0.53], [0.47, 0.63], color=FG, lw=3)
        lp.text(0.35, 0.6, "dichroic\nmirror", fontsize=7, ha="right")
        lp.add_patch(Polygon([(0.36, 0.33), (0.54, 0.33), (0.5, 0.22), (0.4, 0.22)], fc="#666", ec=FG))
        lp.text(0.58, 0.27, "objective", fontsize=7.5)
        lp.add_patch(Rectangle((0.3, 0.06), 0.3, 0.04, fc="#8aa", ec=FG))
        lp.text(0.62, 0.07, "sample (cells + DAPI)", fontsize=7.5)
        lp.add_patch(Rectangle((0.38, 0.78), 0.14, 0.025, fc=BLUE, alpha=0.6))
        lp.text(0.56, 0.78, "emission filter", fontsize=7)
        lp.add_patch(Rectangle((0.36, 0.9), 0.18, 0.07, fc="#333", ec=FG))
        lp.text(0.56, 0.92, "camera", fontsize=7.5)
        # photons: UV goes lamp -> dichroic -> sample, blue comes back sample -> camera
        t = (f % 12) / 12  # each frame moves a photon 1/12 of the way; photons 1/3 apart
        for k in range(3):
            u = (t + k / 3) % 1
            if u < 0.5:
                v = u / 0.5
                p = (lamp[0] + (dich[0] - lamp[0]) * v, lamp[1])
            else:
                v = (u - 0.5) / 0.5
                p = (dich[0] - 0.02, dich[1] + (samp[1] - dich[1]) * v)
            lp.plot(*p, "o", color=UV, ms=7, mec="white", mew=0.5)
            if stage >= 1:
                y = samp[1] + (cam[1] - samp[1]) * u
                lp.plot(dich[0] + 0.03, y, "o", color=BLUE, ms=7, mec="white", mew=0.5)
            if stage >= 3 and k == 0:  # stray UV reflected back is blocked by the dichroic and filter
                lp.plot(dich[0] - 0.05, 0.4 + 0.1 * u, "x", color=UV, ms=6)
        lp.annotate("", xy=(0.47, 0.53), xytext=(0.86, 0.53), arrowprops=dict(arrowstyle="->", color=UV, lw=1.2))
        lp.annotate("", xy=(0.43, 0.12), xytext=(0.43, 0.46), arrowprops=dict(arrowstyle="->", color=UV, lw=1.2))
        if stage >= 1:
            lp.annotate("", xy=(0.48, 0.88), xytext=(0.48, 0.12), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))
        fig.text(0.5, 0.01, stages[stage][2], ha="center", fontsize=8.5,
                 color=FG if stage < 3 else GOOD)
        fig.suptitle("Fluorescence microscopy with DAPI (widefield / epifluorescence)", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "fluorescence.gif", ms=280, hold_last=8)


# ------------------------------------------------------------------------------ magnification -> pixel
def magnification():
    """The camera pixel is fixed; the objective decides how much of the sample one pixel covers."""
    from scipy import ndimage as ndi

    cam_um = 6.5  # a common sCMOS pixel; check your camera's spec sheet
    lam = 0.461  # DAPI emission, µm
    objs = [(10, 0.30, "air"), (20, 0.75, "air"), (40, 1.30, "oil"), (63, 1.40, "oil"), (100, 1.45, "oil")]
    fov, fine = 6.0, 0.02  # µm shown, µm per fine-grid pixel
    n = int(fov / fine)
    yy, xx = (np.mgrid[:n, :n] - n / 2) * fine
    eb = (np.hypot(xx - 0.2, yy) < 1.1).astype(float) + 0.6 * (np.hypot(xx + 1.6, yy - 1.4) < 0.35)
    frames = []
    for M, na, imm in objs + objs[-1:]:
        pix = cam_um / M
        res = 0.61 * lam / na
        blurred = ndi.gaussian_filter(eb, 0.21 * lam / na / fine)
        k = max(1, int(round(pix / fine)))
        m = n // k
        sampled = blurred[:m * k, :m * k].reshape(m, k, m, k).mean((1, 3))
        fig = plt.figure(figsize=(7.2, 3.8))
        a = fig.add_axes([0.03, 0.14, 0.3, 0.62])
        a.imshow(sampled, cmap="gray", vmin=0, vmax=1, extent=(0, m * k * fine, m * k * fine, 0),
                 interpolation="nearest")
        a.set_xlim(0, fov)
        a.set_ylim(fov, 0)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"same EB, {pix:.3f} µm pixels", fontsize=9)
        a.add_patch(Rectangle((fov - 1.3, fov - 0.5), 1, 0.15, color=WARN))
        a.text(fov - 0.8, fov - 0.6, "1 µm", ha="center", fontsize=7, color=WARN)
        # chip: the magnified image lands on fixed camera pixels
        c = fig.add_axes([0.37, 0.14, 0.26, 0.62])
        G = 40
        c.set_xlim(0, G)
        c.set_ylim(G, 0)
        c.set_aspect("equal")
        rad = 1.1 * M / cam_um  # EB radius on the chip, in camera pixels
        on = np.hypot(np.arange(G)[None] + 0.5 - G / 2, np.arange(G)[:, None] + 0.5 - G / 2) < rad
        chip = np.zeros(on.shape + (3,))
        chip[:] = matplotlib.colors.to_rgb("#30343c")
        chip[on] = matplotlib.colors.to_rgb(ACCENT)
        c.imshow(chip, extent=(0, G, G, 0))
        for i in range(G + 1):
            c.plot([i, i], [0, G], color="#555", lw=0.35)
            c.plot([0, G], [i, i], color="#555", lw=0.35)
        c.add_patch(Circle((G / 2, G / 2), rad, fc="none", ec=ACCENT, lw=1.2))
        c.set_xticks([])
        c.set_yticks([])
        c.set_title(f"on the camera: EB is {2 * rad:.1f} pixels wide", fontsize=9)
        c.text(G / 2, G * 1.06, f"each square = one {cam_um} µm camera pixel", ha="center", fontsize=7.5, va="top")
        t = fig.add_axes([0.66, 0.1, 0.33, 0.7])
        t.axis("off")
        sharp = "very sharp" if res < 0.25 else "sharp" if res < 0.45 else "blurry"
        enough = 2 * rad >= 10
        lines = [
            (f"{M}x objective, NA {na:.2f} ({imm})", FG, 11),
            ("Magnification → pixel size", ACCENT, 10),
            (f"   {cam_um} µm ÷ {M} = {pix:.2f} µm per pixel", ACCENT, 9),
            ("NA (numerical aperture) → sharpness", GOOD, 10),
            (f"   finest detail ≈ {res:.2f} µm: {sharp}", GOOD, 9),
            ("✓ enough pixels to measure an EB" if enough else "✗ too few pixels per EB", GOOD if enough else WARN, 9.5),
        ]
        for i, (txt, col, fs) in enumerate(lines):
            t.text(0, 0.95 - i * 0.15, txt, fontsize=fs, color=col, va="top")
        fig.text(0.5, 0.02, "Magnification decides how big each pixel is; NA decides how sharp the picture is. "
                 "Both are printed on the objective.", ha="center", fontsize=8.5)
        fig.suptitle("Magnification and NA: pixel size and sharpness", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames[:-1], "magnification.gif", ms=1800, hold_last=1)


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
    _save(frames, "pixel_size.gif", ms=900)


# --------------------------------------------------------------------------------- numerical aperture
def numerical_aperture():
    """NA = n · sin θ. Rays from one DAPI point: in air the steep ones bend away at the coverslip or
    reflect back and miss the lens; oil (n = 1.515, like glass) lets them through. Higher NA gives a
    smaller Airy disk, so two points 0.26 µm apart go from one blob to two."""
    lam, n_glass, d = 0.461, 1.515, 0.26
    # (medium index, NA) per frame: air sweep, hold, then oil sweep
    air = [(1.0, v) for v in np.linspace(0.25, 0.95, 16)]
    oil = [(n_glass, v) for v in np.linspace(0.95, 1.40, 10)]
    steps = air + [air[-1]] * 3 + oil + [oil[-1]] * 4
    xs = np.linspace(-0.8, 0.8, 321)
    yy, xx = np.mgrid[-0.8:0.8:161j, -0.8:0.8:161j]

    def airy(r, na):
        v = 2 * np.pi * na * r / lam
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(v == 0, 1.0, (2 * j1(v) / np.where(v == 0, 1, v)) ** 2)

    frames = []
    for n_med, na in steps:
        oil_on = n_med > 1.2
        th_med = np.arcsin(min(na / n_med, 0.999))  # acceptance half-angle in the medium
        res = 0.61 * lam / na
        fig = plt.figure(figsize=(7.2, 4.0))
        # --- light path
        ax = fig.add_axes([0.01, 0.1, 0.46, 0.76])
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-0.35, 1.5)
        ax.axis("off")
        t_glass, f = 0.18, 0.75  # coverslip thickness, gap to the lens
        ax.add_patch(Rectangle((-1.6, -0.35), 3.2, 0.35, fc="#55606e", ec="none"))
        ax.text(-1.55, -0.3, "sample", fontsize=7.5, color=FG)
        ax.add_patch(Rectangle((-1.6, 0), 3.2, t_glass, fc="#9fb3c8", ec="none", alpha=0.55))
        ax.text(1.55, 0.05, "coverslip  n 1.515", fontsize=7.5, ha="right", color=BG)
        ax.add_patch(Rectangle((-1.6, t_glass), 3.2, f, fc="#c9a227" if oil_on else BG, alpha=0.25 if oil_on else 1,
                               ec="none"))
        ax.text(-1.55, t_glass + f - 0.1, "oil  n 1.515" if oil_on else "air  n 1.0", fontsize=8.5,
                color="#e8c75a" if oil_on else FG)
        top = t_glass + f
        a = t_glass * np.tan(np.arcsin(na / n_glass)) + f * np.tan(th_med)  # lens half-width it takes
        a = min(a, 1.45)
        ax.add_patch(matplotlib.patches.Ellipse((0, top + 0.03), 2 * a, 0.1, fc="#bcd6ff", ec="white", lw=1))
        body = max(a, 0.35) + 0.12
        ax.add_patch(Polygon([[-body, top + 0.08], [body, top + 0.08], [body + 0.12, top + 0.55],
                              [-body - 0.12, top + 0.55]], closed=True, fc="#4a4f5a", ec="#888"))
        ax.text(0, top + 0.32, "objective", ha="center", va="center", fontsize=8.5)
        # rays from the point at the bottom of the coverslip
        for phi in np.radians(np.arange(-80, 81, 8)):
            s_med = n_glass * np.sin(abs(phi)) / n_med
            x1 = t_glass * np.tan(phi)
            if s_med >= 1:  # total internal reflection at the coverslip surface
                ax.plot([0, x1, 2 * x1], [0, t_glass, 0], color="#ff6b6b", lw=0.9, ls="--", alpha=0.85)
                continue
            psi = np.arcsin(s_med) * np.sign(phi)
            x2 = x1 + f * np.tan(psi)
            caught = abs(psi) <= th_med + 1e-9
            col = "#4f8dff" if caught else "#777"
            ax.plot([0, x1, np.clip(x2, -1.6, 1.6)], [0, t_glass, t_glass + f * min(1, 1.6 / max(abs(x2), 1e-9) * 0 + 1)],
                    color=col, lw=1.2 if caught else 0.7, alpha=0.95 if caught else 0.6)
        ax.plot(0, 0, "o", color="#9fc3ff", ms=6, mec="white", mew=0.6)
        ax.text(1.55, -0.18, "one DAPI point", fontsize=7.5, ha="right")
        ax.plot([], [], color="#4f8dff", label="caught by the lens")
        ax.plot([], [], color="#777", label="misses the lens")
        ax.plot([], [], color="#ff6b6b", ls="--", label="reflected back (lost)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.08), frameon=False, ncol=3,
                  handlelength=1.4, columnspacing=0.8)
        collected = (1 - np.cos(np.arcsin(na / n_glass))) / 2
        ax.text(0, -0.48, f"NA = n · sin θ = {n_med:.3g} × sin {np.degrees(th_med):.0f}° = {na:.2f}     "
                f"light caught: {100 * collected:.0f}%", ha="center", fontsize=9, color=FG)
        # --- two points d apart
        im = fig.add_axes([0.52, 0.5, 0.22, 0.36])
        I2 = airy(np.hypot(xx - d / 2, yy), na) + airy(np.hypot(xx + d / 2, yy), na)
        im.imshow(I2 / I2.max(), extent=(-0.8, 0.8, -0.8, 0.8), cmap="Blues_r", vmin=0, vmax=1)
        im.plot([-d / 2, d / 2], [0.62, 0.62], color=WARN, lw=2)
        im.text(0, 0.68, f"{d} µm", color=WARN, fontsize=7, ha="center", va="bottom")
        im.set_xticks([])
        im.set_yticks([])
        im.set_title("two points, as imaged", fontsize=8.5)
        intensity_bar(im, 0, 1, "Blues_r", horizontal=True, fontsize=6, label="relative intensity")
        ad = fig.add_axes([0.77, 0.5, 0.22, 0.36])
        I1 = airy(np.hypot(xx, yy), na)
        ad.imshow(I1 ** 0.5, extent=(-0.8, 0.8, -0.8, 0.8), cmap="Blues_r", vmin=0, vmax=1)
        ad.add_patch(Circle((0, 0), res, fill=False, ec=WARN, lw=1.2, ls="--"))
        ad.set_xticks([])
        ad.set_yticks([])
        ad.set_title(f"one point: Airy disk r = {res:.2f} µm", fontsize=8.5)
        intensity_bar(ad, 0, 1, "Blues_r", horizontal=True, fontsize=6, label="relative intensity", gamma=0.5)
        pr = fig.add_axes([0.55, 0.1, 0.42, 0.17])
        prof = airy(np.abs(xs - d / 2), na) + airy(np.abs(xs + d / 2), na)
        prof /= prof.max()
        dip = 1 - prof[len(xs) // 2] / prof.max()
        resolved = dip >= 0.2  # Rayleigh's limit (d = 0.61·λ/NA) gives a dip of about 26%
        pr.fill_between(xs, prof, color=GOOD if resolved else WARN, alpha=0.35)
        pr.plot(xs, prof, color=GOOD if resolved else WARN, lw=1.5)
        for s in (-d / 2, d / 2):
            pr.axvline(s, color="#888", ls=":", lw=0.8)
        pr.set_xlim(-0.8, 0.8)
        pr.set_ylim(0, 1.1)
        pr.set_yticks([])
        pr.set_xlabel("µm across both points", fontsize=8)
        pr.tick_params(labelsize=7)
        pr.set_title(f"dip {100 * dip:.0f}%: resolved, two objects" if resolved else
                     f"dip {100 * dip:.0f}%: seen as one object (needs ~26%)",
                     fontsize=8.5, color=GOOD if resolved else WARN)
        fig.suptitle("Numerical aperture: steeper light caught, smaller blur, finer detail", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "numerical_aperture.gif", ms=260, hold_last=8)


# ------------------------------------------------------------------------------------------ circularity
def circularity():
    """Circularity = 4π · area / perimeter² of the thresholded EB, as FIJIDTAcc (ImageJ) reports it.
    Round, elongated, lumpy, star-shaped and granulated EBs, an EB beside a macronucleus, and one touching it."""
    import cv2
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    px, P = 0.17, 48
    yy, xx = (np.mgrid[:P, :P] - P / 2 + 0.5)
    rng = np.random.default_rng(4)
    r = np.hypot(xx, yy)
    phi = np.arctan2(yy, xx)

    def blur(a, s=1.0):
        return ndi.gaussian_filter(a.astype(float), s)

    def spots(n, rad, seed):  # granulated EB: DNA in clumps
        g = np.random.default_rng(seed)
        out = np.zeros((P, P))
        for _ in range(n):
            a_, d_ = g.uniform(0, 2 * np.pi), rad * np.sqrt(g.random())
            out += np.exp(-((xx - d_ * np.cos(a_)) ** 2 + (yy - d_ * np.sin(a_)) ** 2) / (2 * 1.3 ** 2))
        return out / out.max()

    tex = 0.8 + 0.2 * blur(rng.random((P, P)), 2) / 0.5
    mac_far = 0.65 * blur((np.hypot((xx + 17) / 7, (yy - 3) / 12) < 1) * tex, 1.2)
    mac_near = 0.65 * blur((np.hypot((xx + 10) / 5.5, (yy - 1) / 16) < 1) * tex, 1.2)
    eb = blur(r < 5)
    # (title, image, mode, what it means)
    cases = [
        ("round EB", blur(r < 6), None, "a smooth round EB: the shortest edge for its area"),
        ("elongated EB", blur(np.hypot(xx / 1.8, yy * 1.2) < 5.5), None, "stretched: the same area needs a longer edge"),
        ("lumpy EB", blur(r < 6 * (1 + 0.2 * np.cos(4 * phi + 0.4))), None, "bumps add edge without adding much area"),
        ("star-shaped EB", blur(r < 6 * (1 + 0.4 * np.cos(6 * phi))), None, "spikes: lots of edge, little area"),
        ("granulated EB (clumped DNA)", blur(r < 6.5, 0.8) * (0.3 + 0.9 * spots(26, 6.5, 2)), None,
         "clumps leave dents and gaps in the outline: less round than it looks"),
        ("EB beside a macronucleus", np.maximum(eb, mac_far), None,
         "dark pixels between them keep them apart: the EB is measured on its own"),
        ("EB touching a macronucleus", np.maximum(eb, mac_near), "merged",
         "the threshold joins them into one object: big area, low circularity"),
        ("same EB after Watershed", np.maximum(eb, mac_near), "watershed",
         "FIJIDTAcc runs Watershed to cut the EB off at the narrow neck"),
    ]
    results = []  # (circularity, thumbnail mask)
    frames = []
    for name, img, mode, note in cases:
        img = img / img.max() + 0.05 * rng.standard_normal(img.shape)
        mask = ndi.binary_opening(img > 0.42)
        lab, _ = ndi.label(mask)
        near = np.bincount(lab[r < 7].ravel(), minlength=lab.max() + 1)
        near[0] = 0
        keep = lab == near.argmax()  # the object at the clicked point
        if mode == "watershed":
            dist = ndi.distance_transform_edt(keep)
            markers = np.zeros(keep.shape, np.int32)
            markers[P // 2, P // 2] = 1
            markers[P // 2 + 1, P // 2 - 10] = 2
            keep = watershed(-dist, markers, mask=keep) == 1
        cnts, _ = cv2.findContours(keep.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        holes, _ = cv2.findContours(keep.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        per = sum(cv2.arcLength(cn, True) for cn in holes) * px
        area = keep.sum() * px * px
        circ = min(1.0, 4 * np.pi * area / per ** 2) if per else 0
        results.append((circ, keep))
        col = GOOD if circ > 0.5 else WARN

        fig = plt.figure(figsize=(7.2, 3.9))
        a = fig.add_axes([0.02, 0.3, 0.34, 0.58])
        a.imshow(img, cmap="gray", vmin=0, vmax=1.1)
        for cn in holes:
            pts = cn[:, 0, :]
            a.plot(np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]], color=col, lw=1.6)
        a.add_patch(Rectangle((P - 2 - 1 / px, P - 4), 1 / px, 1.2, color=FG))
        a.text(P - 2 - 0.5 / px, P - 5, "1 µm", color=FG, fontsize=7, ha="center", va="bottom")
        a.axis("off")
        a.set_title(name, fontsize=10.5, color=col)
        t = fig.add_axes([0.4, 0.3, 0.58, 0.58])
        t.axis("off")
        t.text(0, 0.95, "circularity = 4π · area / perimeter²", fontsize=11, va="top")
        t.text(0, 0.72, f"area       {area:5.2f} µm²\nperimeter  {per:5.2f} µm", fontsize=10, va="top",
               family="monospace")
        t.text(0, 0.42, f"= {circ:.2f}", fontsize=20, va="top", color=col, weight="bold")
        t.text(0.38, 0.38, "1.00 = perfect circle\nFIJIDTAcc's default minimum\nfor a good EB is 0.50",
               fontsize=8, va="top", color="#aaa")
        t.text(0, 0.02, note, fontsize=9, va="bottom", wrap=True)
        # line-up: every shape so far placed on the 0..1 scale
        s = fig.add_axes([0.05, 0.03, 0.9, 0.2])
        s.set_xlim(-0.03, 1.08)
        s.set_ylim(0, 1)
        s.axis("off")
        s.plot([0, 1], [0.25, 0.25], color="#777", lw=1)
        for v in (0, 0.25, 0.5, 0.75, 1):
            s.plot([v, v], [0.2, 0.3], color="#777", lw=1)
            s.text(v, 0.02, f"{v:g}", ha="center", fontsize=7, color="#aaa")
        s.axvline(0.5, ymin=0.15, ymax=0.35, color=WARN, lw=1.5)
        s.text(0.5, 0.36, "min 0.5", ha="center", fontsize=6.5, color=WARN)
        placed = []
        for k, (cv, m) in enumerate(results):
            ys, xs = np.nonzero(m)
            cy, cx = int(ys.mean()), int(xs.mean())
            crop = np.pad(m, 14)[cy:cy + 28, cx:cx + 28]
            lvl = sum(abs(cv - q) < 0.06 for q in placed)
            placed.append(cv)
            w = 0.065
            off = 0.07 * lvl * (-1 if cv > 0.9 else 1)
            ia = s.inset_axes([cv - w / 2 + off, 0.42, w, 0.56], transform=s.transData)
            rgb = np.zeros(crop.shape + (3,))
            rgb[:] = np.array(matplotlib.colors.to_rgb(BG))
            rgb[crop] = matplotlib.colors.to_rgb(GOOD if cv > 0.5 else WARN)
            ia.imshow(rgb)
            ia.set_xticks([])
            ia.set_yticks([])
            last = k == len(results) - 1
            for sp in ia.spines.values():
                sp.set_color(FG if last else "#555")
                sp.set_linewidth(1.6 if last else 0.6)
            s.plot([cv, cv], [0.25, 0.42], color=FG if last else "#555", lw=0.8)
        fig.suptitle("Circularity: how round is the thresholded EB?", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames, "circularity.gif", ms=2300, hold_last=1)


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
        intensity_bar(a, 0, 255, horizontal=True, fontsize=6.5, label="Intensity (a.u., 8-bit after filtering)")
        a.set_title(name, fontsize=10)
        b.plot(im[row].astype(float), color=ACCENT)
        b.set_ylim(0, 260)
        b.set_xlabel("x (px) along the dashed line")
        b.set_ylabel(INTENSITY)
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
    """CNN1 finds EBs → you review → FIJIDTAcc measures → the mitotic-MIC check removes dividing micronuclei
    → FIJIDTAcc's masks (ground truth) → CNN2 (U-Net) learns to segment."""
    img, ebs = _synthetic_cell()
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    # a micronucleus dividing in two, beside the macronucleus: the half at (128, 70) is the one you delete
    # in review, the other half (120, 52) looks like an EB until the mitotic-MIC check
    caught, mics = (128, 70), [(120, 52)]
    for x, y in mics:
        img = img + 0.45 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 40)
    img = np.clip(img, 0, 1)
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
        ("4  Mitotic MIC check", "the micronucleus beside the macronucleus is\ndividing: you deleted one half, pH3S10 catches\nthe other (B, left out). The rest are EBs"),
        ("5  Ground truth for CNN2", "the good EBs' boxes (smallStack) and\nmasks (_BW) become U-Net training data"),
        ("6  CNN2 (U-Net) segments", "it learns to draw the mask itself;\nchecked against FIJIDTAcc (IoU), then measures"),
    ]
    frames = []
    for k, (title, note) in enumerate(stages):
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.02, 0.05, 0.45, 0.78])
        a.imshow(img, cmap="gray", vmin=0, vmax=1)
        a.axis("off")
        if k == 0:
            for x, y in ebs + mics + [caught]:
                a.add_patch(Circle((x, y), 7, fill=False, ec=WARN, lw=1.5))
        elif k == 1:
            for x, y in ebs + mics:
                a.add_patch(Circle((x, y), 7, fill=False, ec="cyan", lw=1.5))
            cx, cy = caught
            a.plot([cx - 8, cx + 8], [cy - 8, cy + 8], color="red", lw=2)
            a.plot([cx - 8, cx + 8], [cy + 8, cy - 8], color="red", lw=2)
            a.text(cx + 10, cy + 2, "MIC", color="red", fontsize=8, va="center")
        else:
            for x, y in ebs:
                a.add_patch(Rectangle((x - 25, y - 25), 50, 50, fill=False, ec=GOOD, lw=1.6))
                a.add_patch(Circle((x, y), 5, fill=False, ec=GOOD, lw=1.5))
            for x, y in mics:
                col = GOOD if k == 2 else BAD_C
                a.add_patch(Circle((x, y), 5, fill=False, ec=col, lw=1.5))
                if k == 3:
                    a.add_patch(Circle((x, y), 9, fill=False, ec=BAD_C, lw=1, ls="--"))
            if k == 3:
                a.text(mics[0][0] + 6, mics[0][1] - 12, "B: other half of the MIC", color=BAD_C, fontsize=8,
                       ha="right", va="bottom")
        for j, (t, _) in enumerate(stages):
            fig.text(0.52, 0.88 - j * 0.065, t, fontsize=9, color=FG if j == k else "#777",
                     weight="bold" if j == k else "normal")
        fig.text(0.52, 0.47, note, fontsize=9, color=FG, va="top")
        if k >= 2 and k != 3:
            for j, bx in enumerate(boxes[:4]):  # every good EB in the picture
                ax = fig.add_axes([0.52 + j * 0.118, 0.05, 0.105, 0.21])
                ax.imshow(bx, cmap="gray", vmin=0, vmax=1)
                if k >= 4:
                    ax.contour(mask, levels=[0.5], colors=[GOOD if k == 4 else ACCENT], linewidths=1.5)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_title({2: "EB boxes", 4: "boxes + FIJIDTAcc masks", 5: "U-Net masks"}[k], fontsize=8,
                                 loc="left")
        fig.suptitle("From CNN1 to CNN2: how FIJIDTAcc's measurements train the next model", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "pipeline.gif", ms=2200, hold_last=1, colors=256)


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
    _save(frames, "cnn.gif", ms=520, hold_last=8)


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
        intensity_bar(b, 0, 1.1, fontsize=7)
        scale_bar(b, 2, 0.17, fontsize=7)
        sharp = {6: "left EB sharpest: mark it on this slice", 9: "right EB sharpest: mark it on this slice"}
        b.set_title(f"slice {k + 1} of {vol.shape[0]}  (z = {k * dz:.1f} µm)", fontsize=9)
        if k in sharp:
            b.text(32, 60, sharp[k], color=GOOD, ha="center", fontsize=9)
        fig.suptitle("Slices: the microscope images one focal plane at a time", fontsize=11)
        fig.tight_layout()
        frames.append(_frame(fig))
    _save(frames, "slices.gif", ms=750, hold_last=3)


# -------------------------------------------------------------------------------------------------- PSF
def psf():
    """The point spread function (calculated with ebmn.psf, NA 1.3 oil, DAPI), and what deconvolution does."""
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
        intensity_bar(b, 0, 1, "inferno", fontsize=7, label="relative intensity (this plane)", gamma=0.6)
        scale_bar(b, 1, px, fontsize=7)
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
        top = float(vol.max())  # one range for both views, so the bar reads for both
        a.imshow(vol[:, 24, :], cmap="inferno", aspect=dz / px, origin="lower", vmin=0, vmax=top)
        a.set_title("side view (x-z)", fontsize=9)
        a.axis("off")
        b.imshow(vol[15], cmap="inferno", vmin=0, vmax=top)
        b.set_title("x-y at focus", fontsize=9)
        b.axis("off")
        intensity_bar(b, 0, top, "inferno", fontsize=7)
        scale_bar(b, 1, px, fontsize=7)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        frames += [_frame(fig)] * 4
    _save(frames, "psf.gif", ms=620, hold_last=3)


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
    """A real (tiny) training run of the app's CNN on synthetic patches: your examples, the loss and
    accuracy going down and up, what the first layer learns, and the trained model scoring a whole image."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import torch

    from ebmn.detect_cnn import SimplePatchClassifier

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    X, y = _patches(160, rng)
    Xv, yv = _patches(48, np.random.default_rng(7))  # held-out check set
    Xt, yt = _patches(8, np.random.default_rng(42))
    order = [0, 2, 1, 3, 4, 6, 5, 7]
    Xt, yt = Xt[order], yt[order]
    frames = []

    # 1-2: the training set is your own review
    for step in range(2):
        fig = plt.figure(figsize=(7.2, 3.6))
        for j in range(16):
            ax = fig.add_axes([0.03 + (j % 8) * 0.118, 0.5 - (j // 8) * 0.37, 0.1, 0.27])
            ax.imshow(X[j], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if step:
                col = GOOD if y[j] else WARN
                for sp in ax.spines.values():
                    sp.set_color(col)
                    sp.set_linewidth(2.5)
                ax.set_title("EB = 1" if y[j] else "not = 0", fontsize=8, color=col)
        msg = ("Your training set: 50 px patches cut where you clicked, and where the CNN suggested something"
               if not step else "Label 1 = EB you reviewed (FIJIDTAcc-good, not a mitotic MIC).  Label 0 = a suggestion you deleted.")
        fig.text(0.5, 0.06, msg, ha="center", fontsize=8.5, color=FG if not step else GOOD)
        fig.suptitle("Training the CNN: it learns from your examples", fontsize=11)
        frames.append(_frame(fig))

    model = SimplePatchClassifier(50)
    opt = torch.optim.SGD(model.parameters(), lr=0.004, momentum=0.5)
    norm = lambda a: torch.from_numpy((a - 0.5) / 0.5)[:, None]  # noqa: E731
    tx, ttx, vx = norm(X), norm(Xt), norm(Xv)
    ty = torch.from_numpy(y).long()
    E = 16
    losses, accs = [], []
    for epoch in range(0, E + 1):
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
            if epoch:
                accs.append(float(((torch.softmax(model(vx), 1)[:, 1].numpy() > 0.5) == yv).mean()))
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
        la.plot(range(1, len(losses) + 1), losses, "o-", color=ACCENT, ms=3, label="loss")
        la.plot(range(1, len(accs) + 1), accs, "s-", color=GOOD, ms=3, label="accuracy")
        la.set_xlim(0.5, E + 0.5)
        la.set_ylim(0, 1.05)
        la.set_xlabel("epoch (one pass over all patches)", fontsize=8)
        la.legend(fontsize=7, loc="center right", frameon=False)
        la.set_title("loss down, accuracy up", fontsize=8.5)
        for j in range(16):
            ax = fig.add_axes([0.76 + (j % 4) * 0.055, 0.6 - (j // 4) * 0.13, 0.05, 0.1])
            ax.imshow(w[j], cmap="RdBu_r", vmin=-0.6, vmax=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.text(0.76, 0.76, "first-layer filters\n(what it learned to look for)", fontsize=8, color=FG)
        fig.suptitle(f"Training the CNN: epoch {epoch} of {E}", fontsize=11)
        frames.append(_frame(fig))

    # last: the trained model slides over a whole image
    img, ebs = _synthetic_cell()
    H, S = img.shape[0], 4
    pad = np.pad(img, 25, mode="constant", constant_values=float(np.median(img)))
    cs = list(range(0, H, S))
    win = np.stack([pad[r:r + 50, c:c + 50] for r in cs for c in cs]).astype(np.float32)
    with torch.no_grad():
        heat = torch.softmax(model(norm(win)), 1)[:, 1].numpy().reshape(len(cs), len(cs))
    for reveal in (False, True):
        fig = plt.figure(figsize=(7.2, 3.6))
        a = fig.add_axes([0.04, 0.12, 0.4, 0.74])
        a.imshow(img, cmap="gray", vmin=0, vmax=1)
        a.set_title("a whole image", fontsize=9)
        a.axis("off")
        b = fig.add_axes([0.52, 0.12, 0.4, 0.74])
        b.imshow(img, cmap="gray", vmin=0, vmax=1)
        if reveal:
            # P(EB) for every window, drawn at the window's centre (smooth, so no squares)
            b.imshow(np.ma.masked_less(heat, 0.5), cmap="autumn_r", alpha=0.55, vmin=0.5, vmax=1,
                     extent=(-S / 2, cs[-1] + S / 2, cs[-1] + S / 2, -S / 2), interpolation="bilinear")
            from scipy import ndimage as ndi

            peaks = (heat == ndi.maximum_filter(heat, size=5)) & (heat >= 0.5)
            for i, j in zip(*np.nonzero(peaks)):  # the CNN's suggestions: one per bright spot
                b.add_patch(Circle((cs[j], cs[i]), 6, fill=False, ec=WARN, lw=1.2))
            for x, y_ in ebs:
                b.add_patch(Circle((x, y_), 10, fill=False, ec=GOOD, lw=1.2, ls="--"))
        b.set_title("P(EB) at every window position" if reveal else "the trained CNN slides over it ...", fontsize=9)
        b.axis("off")
        fig.text(0.5, 0.02, "orange = the CNN's suggestions, dashed green = real EBs. It misses the EB touching the macronucleus:\n"
                 "review its suggestions, add examples like that one, and train again" if reveal else "",
                 ha="center", fontsize=8.5, color=GOOD if reveal else FG)
        fig.suptitle("After training: finding EBs in a new image", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "training.gif", ms=900, hold_last=2, colors=128)


# ------------------------------------------------------------------------------------------------ U-Net
def unet():
    """CNN2 (U-Net) drawn as dots: each dot is a pixel or a neuron; layers light up one after another.
    Hidden layers use ReLU, the last one a sigmoid that turns each pixel into a probability of 'EB'."""
    from scipy import ndimage as ndi

    N = 12
    yy, xx = np.mgrid[:N, :N]
    rng = np.random.default_rng(1)
    box = np.clip(0.08 + 0.06 * rng.standard_normal((N, N)) + np.exp(-(((xx - 6.2) / 2.4) ** 2 + ((yy - 5.6) / 2.0) ** 2) * 1.5), 0, 1)
    box[1:4, 9:12] += 0.35  # a bit of a neighbouring macronucleus in the corner
    box = np.clip(box, 0, 1)
    sm = ndi.gaussian_filter(box, 0.8)
    enc = np.maximum(0, sm.reshape(6, 2, 6, 2).max((1, 3)) - 0.3)  # conv + ReLU + pool
    bott = np.maximum(0, ndi.gaussian_filter(enc, 0.7).reshape(3, 2, 3, 2).mean((1, 3)) - 0.1)
    dec = np.maximum(0, np.kron(bott, np.ones((2, 2))) * 1.2 + 0.4 * enc - 0.15)  # up + skip
    logit = 9 * (np.kron(dec / dec.max(), np.ones((2, 2))) * 0.6 + 0.4 * sm / sm.max() - 0.45)
    prob = 1 / (1 + np.exp(-logit))
    truth = np.hypot((xx - 6.2) / 2.6, (yy - 5.6) / 2.2) < 1
    # layer: (name, values, centre x, grid width in figure units)
    L = [("input pixels\n(EB box)", box, 0.08, 0.12), ("encoder\nconv + ReLU", enc / enc.max(), 0.255, 0.08),
         ("bottleneck", bott / bott.max(), 0.39, 0.05), ("decoder\nup + skip", dec / dec.max(), 0.525, 0.08),
         ("output\nbefore sigmoid", (logit - logit.min()) / np.ptp(logit), 0.69, 0.12),
         ("mask\nsigmoid > 0.5", prob, 0.88, 0.12)]
    yc = 0.6

    def pos(li, i, j):
        name, v, cx, w = L[li]
        n = v.shape[0]
        step = w / max(n - 1, 1)
        return cx - w / 2 + j * step, yc + w / 2 * 1.9 - i * step * 1.9

    steps = []  # (layer lit, focus dot in that layer or None, caption)
    steps.append((0, None, "Each dot is one pixel of the EB box: bright = on, dark = off"))
    steps.append((1, (1, 2), "A neuron adds up a 3x3 patch of dots below, each times a learned weight ..."))
    steps.append((1, (2, 3), "... then ReLU: negative sums become 0 (off), positive ones pass (on)"))
    steps.append((2, (1, 1), "Pooling squeezes the image: fewer dots, each seeing a bigger area (finds the EB)"))
    steps.append((3, (2, 3), "The decoder grows it back; skip connections (dashed) bring back fine edges"))
    steps.append((4, (5, 6), "The last layer gives each pixel a score from -∞ to +∞"))
    steps.append((5, (5, 6), "Sigmoid turns the score into a probability 0..1; above 0.5 the pixel is EB"))
    steps.append((5, None, "Training: compare with FIJIDTAcc's mask (outline), nudge every weight, repeat"))
    frames = []
    for k, (lit, focus, cap) in enumerate(steps):
        fig = plt.figure(figsize=(7.2, 4.0))
        bg = fig.add_axes([0, 0, 1, 1])
        bg.set_xlim(0, 1)
        bg.set_ylim(0, 1)
        bg.axis("off")
        for li, (name, v, cx, w) in enumerate(L):
            n = v.shape[0]
            on = li <= lit
            pts = [(pos(li, i, j), v[i, j]) for i in range(n) for j in range(n)]
            xs = [p[0][0] for p in pts]
            ys = [p[0][1] for p in pts]
            if li == 5:
                cols = [(GOOD if val > 0.5 else "#30343c") for _, val in pts] if on else ["#30343c"] * len(pts)
            else:
                cmap = plt.get_cmap("magma" if li == 4 else "gray" if li == 0 else "viridis")
                cols = [cmap(0.15 + 0.85 * val) if on else "#30343c" for _, val in pts]
            size = {12: 16, 6: 34, 3: 60}[n]
            bg.scatter(xs, ys, s=size, c=cols, edgecolors="#555", linewidths=0.3)
            if li == 5 and k == len(steps) - 1:
                for i in range(n):
                    for j in range(n):
                        if truth[i, j]:
                            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                                ii, jj = i + di, j + dj
                                if not (0 <= ii < n and 0 <= jj < n) or not truth[ii, jj]:
                                    x0, y0 = pos(li, i, j)
                                    st = w / (n - 1)
                                    hx, hy = st / 2, st * 0.95
                                    if di:
                                        bg.plot([x0 - hx, x0 + hx], [y0 - di * hy] * 2, color=WARN, lw=1.2)
                                    else:
                                        bg.plot([x0 + dj * hx] * 2, [y0 - hy, y0 + hy], color=WARN, lw=1.2)
            bg.text(cx, yc - w / 2 * 1.9 - 0.06, name, ha="center", va="top", fontsize=7.5,
                    color=FG if on else "#777")
        # skip connections
        for a_, b_ in ((0, 4), (1, 3)):
            xa, xb = L[a_][2], L[b_][2]
            top = yc + L[0][3] / 2 * 1.9 + (0.07 if a_ == 0 else 0.03)
            bg.plot([xa, xa, xb, xb], [top - 0.02, top, top, top - 0.02], color=WARN if lit >= b_ else "#555",
                    lw=1, ls="--")
        # connections from the receptive field below to the focus neuron
        if focus is not None:
            i, j = focus
            src = lit - 1
            ns = L[src][1].shape[0]
            n = L[lit][1].shape[0]
            if lit == 5:
                src, ns = 4, n
                pairs = [(i, j)]
            else:
                f = ns / n
                ci, cj = int((i + 0.5) * f), int((j + 0.5) * f)
                pairs = [(a, b) for a in range(ci - 1, ci + 2) for b in range(cj - 1, cj + 2)
                         if 0 <= a < ns and 0 <= b < ns]
            x1, y1 = pos(lit, i, j)
            for a, b in pairs:
                x0, y0 = pos(src, a, b)
                bg.plot([x0, x1], [y0, y1], color=ACCENT, lw=0.7, alpha=0.8)
                bg.scatter([x0], [y0], s=40, facecolors="none", edgecolors=ACCENT, linewidths=1)
            bg.scatter([x1], [y1], s=90, facecolors="none", edgecolors="white", linewidths=1.5)
        # activation function inset
        if 1 <= lit <= 3 and focus is not None:
            ax = fig.add_axes([0.08, 0.06, 0.15, 0.15])
            z = np.linspace(-3, 3, 50)
            ax.plot(z, np.maximum(0, z), color=ACCENT)
            ax.set_title("ReLU: max(0, sum)", fontsize=8)
            ax.set_xticks([0])
            ax.set_yticks([0])
        if lit >= 5 or (lit == 4 and focus is not None):
            ax = fig.add_axes([0.08, 0.06, 0.15, 0.15])
            z = np.linspace(-6, 6, 80)
            ax.plot(z, 1 / (1 + np.exp(-z)), color=GOOD)
            ax.axhline(0.5, color="#888", ls=":", lw=0.8)
            if focus is not None:
                zz = float(np.clip(logit[focus], -6, 6))
                ax.plot([zz], [1 / (1 + np.exp(-zz))], "o", color=WARN, ms=5)
            ax.set_title("sigmoid: 1 / (1 + e^-score)", fontsize=8)
            ax.set_xticks([0])
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=7)
        if lit == 5:
            fig.text(0.28, 0.1, "CNN1 ends the same way but with softmax over 2 classes\n"
                     "(EB / not EB) for the whole patch instead of one value per pixel", fontsize=7.5, color="#aaa")
        bg.text(0.5, 0.33, cap, ha="center", fontsize=9, color=GOOD if lit == 5 else FG)
        fig.suptitle("CNN2 (U-Net) as dots: pixels in, a mask out", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames, "unet.gif", ms=1900, hold_last=1)


# ------------------------------------------------------------------------------------- 3D: shared data
FIRE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "fire", ["#000000", "#20007a", "#7a00a8", "#d4145a", "#f8641a", "#fdb515", "#ffffff"])
PX = 0.17  # µm per pixel (Lee lab 40x)


def _eb_box(seed=2, n=50, mac=True):
    """An 8.5 µm (50 px) EB box like FIJIDTAcc's: a bright EB, a bit of macronucleus in a corner, noise.
    Counts are 12-bit like the camera (0-4095)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n] - n / 2 + 0.5
    r = np.hypot(xx / 1.1, yy)
    img = 2600 * np.exp(-(r / 6.0) ** 3) + 260
    if mac:
        img += 1500 * np.exp(-(((xx + 30) / 14) ** 2 + ((yy - 22) / 14) ** 2) ** 2)
    img += 60 * rng.standard_normal((n, n))
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(img, 0.7)


def _region_at(img, thresh, c):
    from scipy import ndimage as ndi
    lab, _ = ndi.label(img >= thresh)
    return lab == lab[c] if lab[c] else np.zeros(img.shape, bool)


def _dta(img, line_um=0.85, box_um=8.5):
    """FIJIDTAcc's derivative threshold analysis, the same code the app uses on real EBs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ebmn.explain import dta_lines

    return dta_lines(img, PX, box_um, line_um)


# ------------------------------------------------------------------------------- 3D: threshold mountain
def threshold_3d():
    """The EB box as an intensity mountain (fire LUT). A threshold plane sinks; everything above it is
    the EB, so the area grows as the threshold drops. FIJIDTAcc's own threshold comes from 8 lines."""
    img = _eb_box()
    n = img.shape[0]
    _, t_dta = _dta(img)
    yy, xx = np.mgrid[:n, :n]
    levels = list(np.linspace(2700, 500, 22))
    levels.insert(int(np.searchsorted(-np.array(levels), -t_dta)), t_dta)
    frames = []
    for k, T in enumerate(levels + [t_dta] * 4):
        final = k >= len(levels)
        fig = plt.figure(figsize=(7.2, 4.0))
        ax = fig.add_axes([-0.04, 0.02, 0.62, 0.9], projection="3d")
        ax.set_facecolor(BG)
        ax.plot_surface(xx, yy, img, cmap=FIRE, vmin=0, vmax=3000, rstride=1, cstride=1, linewidth=0,
                        antialiased=False, alpha=0.95)
        plane = np.full_like(img, T)
        ax.plot_surface(xx, yy, plane, color=GOOD if final else ACCENT, alpha=0.28, linewidth=0)
        m = _region_at(img, T, (n // 2, n // 2))
        ax.contour(xx, yy, m.astype(float), levels=[0.5], zdir="z", offset=T, colors=["white"], linewidths=1.2)
        ax.set_zlim(0, 3200)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([0, 1000, 2000, 3000])
        ax.tick_params(colors=FG, labelsize=7)
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_pane_color((0.15, 0.16, 0.19, 1))
        ax.set_zlabel(INTENSITY, fontsize=8, color=FG)
        ax.view_init(elev=28, azim=-75 + 1.6 * k)
        b = fig.add_axes([0.57, 0.2, 0.34, 0.64])
        b.imshow(img, cmap=FIRE, vmin=0, vmax=3000)
        intensity_bar(b, 0, 3000, FIRE, fontsize=7)
        b.contour(m, levels=[0.5], colors=["white"], linewidths=1.3)
        b.add_patch(Rectangle((n - 13, n - 4), 1 / PX, 1.2, color="white"))
        b.text(n - 13 + 0.5 / PX, n - 5, "1 µm", color="white", fontsize=7, ha="center")
        b.axis("off")
        area = m.sum() * PX * PX
        b.set_title(f"threshold {T:.0f}  →  area {area:.2f} µm²", fontsize=9.5,
                    color=GOOD if final else FG)
        fig.text(0.78, 0.08, "FIJIDTAcc's threshold, from its 8 lines:\n"
                 f"{t_dta:.0f}  (see 'How FIJIDTAcc picks the threshold')" if final else
                 "lower threshold = bigger outline = bigger area", ha="center", fontsize=8,
                 color=GOOD if final else "#aaa")
        fig.suptitle("Thresholding in 3D: the EB is everything above the plane", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames, "threshold_3d.gif", ms=260, hold_last=6, colors=128)


# ------------------------------------------------------------------------------------- DTA: 8 lines
def dta():
    """How FIJIDTAcc picks each EB's threshold: 8 lines from the centre, the steepest drop on each,
    the mean of their intensities."""
    img = _eb_box()
    n = img.shape[0]
    c = n / 2
    lines, t_dta = _dta(img)
    frames = []
    for k in range(len(lines) + 2):
        fig = plt.figure(figsize=(7.2, 3.9))
        a = fig.add_axes([0.02, 0.1, 0.4, 0.75])
        a.imshow(img, cmap="gray", vmin=0, vmax=3000)
        a.axis("off")
        intensity_bar(a, 0, 3000, fontsize=7)
        scale_bar(a, 1, PX, fontsize=7)
        done = lines[:min(k + 1, len(lines))]
        for j, ln in enumerate(done):
            cur = j == k
            L = len(ln["prof"]) - 1
            a.plot([c - 0.5, c - 0.5 + L * ln["dx"]], [c - 0.5, c - 0.5 + L * ln["dy"]],
                   color=WARN if cur else ACCENT, lw=3.2 if cur else 1.5, alpha=0.9 if cur else 0.6,
                   solid_capstyle="butt")
            if ln["k"]:
                a.plot(c - 0.5 + ln["k"] * ln["dx"], c - 0.5 + ln["k"] * ln["dy"], "o", color=GOOD, ms=5,
                       mec="white", mew=0.6)
        a.plot(c - 0.5, c - 0.5, "+", color="white", ms=10, mew=1.5)
        a.set_title("EB box (8.5 µm), lines 0.85 µm wide", fontsize=9)
        p = fig.add_axes([0.62, 0.2, 0.205, 0.6])
        t = fig.add_axes([0.84, 0.2, 0.15, 0.6])
        t.axis("off")
        if k < len(lines):
            ln = lines[k]
            dist = np.arange(len(ln["prof"])) * PX
            p.plot(dist, ln["prof"], color=WARN, lw=1.6)
            if ln["k"]:
                kk = ln["k"]
                p.plot(dist[kk - 1:kk + 2], ln["prof"][kk - 1:kk + 2], color=GOOD, lw=4, alpha=0.6)
                p.plot(dist[kk], ln["prof"][kk], "o", color=GOOD, ms=7)
                p.annotate(f"steepest drop\nintensity {ln['intensity']:.0f}", (dist[kk], ln["prof"][kk]),
                           xytext=(dist[kk] + 0.6, ln["prof"][kk] + 600), fontsize=8, color=GOOD,
                           arrowprops=dict(arrowstyle="->", color=GOOD))
            p.set_title(f"line {k + 1} of 8: intensity from the centre out", fontsize=9)
        else:
            for ln in lines:
                p.plot(np.arange(len(ln["prof"])) * PX, ln["prof"], color=ACCENT, lw=0.8, alpha=0.6)
            p.axhline(t_dta, color=GOOD, lw=1.5, ls="--")
            p.text(4.2, t_dta + 80, f"threshold = mean = {t_dta:.0f}", color=GOOD, fontsize=8.5, ha="right")
            p.set_title("all 8 lines", fontsize=9)
            if k == len(lines) + 1:
                m = _region_at(img, t_dta, (n // 2, n // 2))
                a.contour(m, levels=[0.5], colors=[GOOD], linewidths=1.8)
                a.set_title(f"threshold {t_dta:.0f}: area {m.sum() * PX * PX:.2f} µm²", fontsize=9.5, color=GOOD)
        p.set_xlim(0, 4.3)
        p.set_ylim(0, 3200)
        p.set_xlabel("distance from centre (µm)", fontsize=8)
        p.set_ylabel(INTENSITY, fontsize=8)
        p.tick_params(labelsize=7)
        rows = [f"{j + 1}   {ln['intensity']:5.0f}" for j, ln in enumerate(done)]
        t.text(0, 1, "line  intensity\n" + "\n".join(rows) + (f"\n\nmean  {t_dta:5.0f}" if k >= len(lines) else ""),
               va="top", fontsize=8, family="monospace", color=FG)
        fig.suptitle("How FIJIDTAcc picks each EB's threshold (derivative threshold analysis)", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "dta.gif", ms=1300, hold_last=2)


# ---------------------------------------------------------------------------------- 3D: z-stack volume
def zstack_3d():
    """A z-stack as stacked slices in 3D; FIJIDTAcc measures each slice around the mark and keeps the
    brightest good one; then the EB turns as a volume (taller in z than wide: the PSF)."""
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes

    Z, n, dz = 13, 50, 0.5  # slices, box size (px), z step (µm)
    zz = np.arange(Z)[:, None, None] - 6.3
    base = _eb_box(mac=False) - 260
    prof = np.exp(-(zz * dz / 1.4) ** 2)  # widefield: about 3x longer in z than wide
    blur = np.stack([ndi.gaussian_filter(base, 0.6 + 0.9 * abs(z) * dz) for z in zz[:, 0, 0]])
    vol = 260 + blur * prof / blur.max() * 2700 * (1 + 0.0 * zz)
    vol += 50 * np.random.default_rng(1).standard_normal(vol.shape)
    stats = []
    for z in range(Z):
        sl = vol[z]
        _, t = _dta(sl)
        m = _region_at(sl, t, (n // 2, n // 2))
        stats.append((m.sum() * PX * PX, sl[m].mean() if m.any() else 0, m))
    best = int(np.argmax([s[1] for s in stats]))
    frames = []
    yy, xx = np.mgrid[:n, :n]
    for k in range(Z + 1):
        fig = plt.figure(figsize=(7.2, 4.0))
        ax = fig.add_axes([0.0, 0.08, 0.5, 0.84])
        ax.set_xlim(-5, 75)
        ax.set_ylim(-4, Z * 8 + 22)
        ax.axis("off")
        cs = slice(n // 2 - 15, n // 2 + 15)  # the middle 5 µm of each slice
        hz = best if k == Z else min(k, Z - 1)
        for z in range(Z - 1, -1, -1):  # back to front, each slice a tilted sheet
            tr = (matplotlib.transforms.Affine2D().scale(1.0, 0.4).skew_deg(40, 0).translate(z * 1.2, z * 8)
                  + ax.transData)
            on = z == hz
            ax.imshow(vol[z][cs, cs][::-1], cmap=FIRE, vmin=0, vmax=3000, origin="lower", transform=tr,
                      extent=(0, 30, 0, 30), alpha=1.0 if on or z <= hz else 0.85)
            ax.add_patch(Rectangle((0, 0), 30, 30, transform=tr, fill=False, lw=2 if on else 0.6,
                                   ec=(GOOD if k == Z else "white") if on else "#666"))
            ax.text(-4 + z * 1.2, z * 8 + 3, f"{z + 1}", fontsize=7, color=FG if on else "#888", ha="right")
        ax.text(-4, Z * 8 + 10, "slice", fontsize=8, color=FG)
        b = fig.add_axes([0.53, 0.38, 0.22, 0.46])
        z = best if k == Z else min(k, Z - 1)
        b.imshow(vol[z], cmap=FIRE, vmin=0, vmax=3000)
        b.contour(stats[z][2], levels=[0.5], colors=["white"], linewidths=1.2)
        b.axis("off")
        intensity_bar(b, 0, 3000, FIRE, horizontal=True, fontsize=6.5)
        scale_bar(b, 2, PX, fontsize=6.5)
        b.set_title(f"slice {z + 1}", fontsize=9, color=GOOD if k == Z else FG)
        t = fig.add_axes([0.77, 0.12, 0.22, 0.75])
        t.axis("off")
        rows = ["slice  area  mean"]
        for j in range(min(k + 1, Z)):
            mark = "  ◀" if (k == Z and j == best) else ""
            if vol[j].max() < 3 * 260:  # nothing above the background: no EB on this slice
                rows.append(f"{j + 1:4d}     –     –")
            else:
                rows.append(f"{j + 1:4d}  {stats[j][0]:4.2f}  {stats[j][1]:4.0f}{mark}")
        t.text(0, 1, "\n".join(rows), va="top", fontsize=7.5, family="monospace", color=FG)
        msg = (f"FIJIDTAcc keeps slice {best + 1}: the highest mean intensity of a good selection"
               if k == Z else "FIJIDTAcc measures every slice within 9 µm of your mark")
        fig.text(0.64, 0.06, msg, ha="center", fontsize=8.5, color=GOOD if k == Z else FG)
        fig.suptitle("A z-stack in 3D: which slice is the EB measured on?", fontsize=11.5)
        frames.append(_frame(fig))
    # the EB as a 3D object, turning
    verts, faces, _, _ = marching_cubes(vol, level=0.45 * vol.max(), spacing=(dz, PX, PX))
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for k in range(18):
        fig = plt.figure(figsize=(7.2, 4.0))
        ax = fig.add_axes([0.1, 0.0, 0.6, 0.95], projection="3d")
        ax.set_facecolor(BG)
        mesh = Poly3DCollection(verts[faces][:, :, ::-1], alpha=0.9)
        tri = verts[faces][:, :, ::-1]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        az = np.radians(-60 + 20 * k)
        light = np.array([np.cos(az) * 0.6, np.sin(az) * 0.6, 0.55])
        shade = np.clip(np.abs(nrm @ (light / np.linalg.norm(light))), 0, 1)
        mesh.set_facecolor(FIRE(0.25 + 0.7 * shade))
        mesh.set_edgecolor("none")
        ax.add_collection3d(mesh)
        cx = n * PX / 2
        ax.set_xlim(cx - 2.2, cx + 2.2)
        ax.set_ylim(cx - 2.2, cx + 2.2)
        ax.set_zlim(0, Z * dz)
        ax.set_box_aspect((4.4, 4.4, Z * dz))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([0, 2, 4, 6])
        ax.grid(False)
        ax.set_zlabel("z (µm)", fontsize=8, color=FG)
        ax.tick_params(colors=FG, labelsize=7)
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.set_pane_color((0.15, 0.16, 0.19, 1))
        ax.view_init(elev=15 + 10 * np.sin(k / 18 * 2 * np.pi), azim=-60 + 20 * k)
        fig.text(0.72, 0.6, "the same EB in 3D", fontsize=10, color=FG)
        fig.text(0.72, 0.35, "taller in z than wide:\nthe microscope blurs\n~3x more along z\n(the PSF), so area is\n"
                 "measured on one slice", fontsize=8.5, color="#aaa")
        fig.suptitle("A z-stack in 3D: which slice is the EB measured on?", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames, "zstack_3d.gif", ms=600, hold_last=0, colors=128)


# ------------------------------------------------------------------------------------ 3D: watershed
def watershed_3d():
    """ImageJ's Watershed, which FIJIDTAcc uses to cut an EB off a touching MIC: the binary mask's
    distance map is a landscape; flooding from each peak meets at the saddle, and the cut goes there."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    n = 64
    yy, xx = np.mgrid[:n, :n].astype(float)
    rng = np.random.default_rng(3)
    img = 300 + 2400 * np.exp(-((np.hypot(xx - 40, yy - 32) / 7.5) ** 4))  # EB
    img += 1700 * np.exp(-((np.hypot(xx - 23, yy - 33) / 9.5) ** 4))       # MIC touching it
    img = ndi.gaussian_filter(img + 60 * rng.standard_normal(img.shape), 1)
    T = 900
    mask = img > T
    lab, _ = ndi.label(mask)
    mask = lab == lab[32, 40]
    dist = ndi.distance_transform_edt(mask)
    markers = np.zeros_like(lab)
    markers[32, 40], markers[33, 23] = 1, 2
    split = watershed(-dist, markers, mask=mask)
    area_merged = mask.sum() * PX * PX
    area_eb = (split == 1).sum() * PX * PX
    frames = []
    # stage 1: intensity mountain with the threshold plane
    for k in range(6):
        fig = plt.figure(figsize=(7.2, 4.0))
        ax = fig.add_axes([-0.04, 0.02, 0.62, 0.9], projection="3d")
        ax.plot_surface(xx, yy, img, cmap=FIRE, vmin=0, vmax=3000, linewidth=0, antialiased=False)
        ax.plot_surface(xx, yy, np.full_like(img, T), color=ACCENT, alpha=0.25, linewidth=0)
        _style3d(ax, "intensity", azim=-70 + 6 * k)
        b = fig.add_axes([0.57, 0.2, 0.34, 0.64])
        b.imshow(img, cmap=FIRE, vmin=0, vmax=3000)
        intensity_bar(b, 0, 3000, FIRE, fontsize=7)
        b.contour(mask, levels=[0.5], colors=["white"], linewidths=1.3)
        b.text(40, 20, "EB", color="white", fontsize=9, ha="center")
        b.text(23, 19, "MIC", color="white", fontsize=9, ha="center")
        b.axis("off")
        b.set_title(f"one threshold: EB + MIC merged, {area_merged:.1f} µm²", fontsize=9, color=WARN)
        fig.suptitle("Watershed in 3D: cutting an EB off a touching MIC", fontsize=11.5)
        frames.append(_frame(fig))
    # stage 2: the mask's distance map, flooded from each peak downwards
    lv = np.linspace(dist.max(), 0, 14)
    for k, level in enumerate(lv):
        reg = np.where(dist >= level, split, 0)
        fig = plt.figure(figsize=(7.2, 4.0))
        ax = fig.add_axes([-0.04, 0.02, 0.62, 0.9], projection="3d")
        cols = np.zeros(dist.shape + (4,))
        cols[...] = matplotlib.colors.to_rgba("#3a3f4a")
        cols[reg == 1] = matplotlib.colors.to_rgba(GOOD)
        cols[reg == 2] = matplotlib.colors.to_rgba(ACCENT)
        cy, cx = slice(12, 54), slice(8, 56)
        ax.plot_surface(xx[cy, cx], yy[cy, cx], dist[cy, cx], facecolors=cols[cy, cx], linewidth=0,
                        antialiased=False, shade=True)
        ax.plot_surface(xx[cy, cx], yy[cy, cx], np.full_like(dist[cy, cx], level), color="#9fc3ff", alpha=0.15,
                        linewidth=0)
        _style3d(ax, "distance to edge (px)", azim=-75 + 2 * k, zmax=dist.max() * 1.15)
        ax.set_zticks([0, 5, 10])
        ax.view_init(elev=32, azim=-75 + 2 * k)
        b = fig.add_axes([0.6, 0.2, 0.36, 0.64])
        show = np.zeros(dist.shape + (3,))
        show[mask] = (0.25, 0.27, 0.3)
        show[reg == 1] = matplotlib.colors.to_rgb(GOOD)
        show[reg == 2] = matplotlib.colors.to_rgb(ACCENT)
        last = k == len(lv) - 1
        if last:
            edge = (split == 1) & ndi.binary_dilation(split == 2)
            show[edge] = (1, 1, 1)
        b.imshow(show)
        b.text(40, 20, "EB", color=GOOD, fontsize=9, ha="center")
        b.text(23, 19, "MIC", color=ACCENT, fontsize=9, ha="center")
        b.axis("off")
        b.set_title(f"cut at the narrow neck: EB alone {area_eb:.1f} µm²" if last else
                    "the mask as a landscape: flood down from each peak", fontsize=9,
                    color=GOOD if last else FG)
        fig.suptitle("Watershed in 3D: cutting an EB off a touching MIC", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames, "watershed_3d.gif", ms=450, hold_last=6, colors=128)


def _style3d(ax, zlabel, azim, zmax=3200):
    ax.set_facecolor(BG)
    ax.set_zlim(0, zmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(colors=FG, labelsize=7)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.set_pane_color((0.15, 0.16, 0.19, 1))
    ax.set_zlabel(zlabel, fontsize=8, color=FG)
    ax.view_init(elev=30, azim=azim)

# ------------------------------------------------------------------------------- mitotic micronucleus check
def mic_check():
    """Three DAPI spots outside the macronucleus look alike: one EB and a micronucleus dividing in two. The
    α-pH3S10 channel lights up both halves of the dividing micronucleus, so those are bad selections and only
    the EB is measured."""
    yy, xx = np.mgrid[:80, :80].astype(float)
    g = lambda x, y, w=6: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / w)  # noqa: E731
    spots = [(64, 62, "EB"), (51, 24, "MIC"), (53, 40, "MIC")]  # the MIC halves pull apart beside the MAC
    mac = 0.85 * np.exp(-(((xx - 28) / 14) ** 2 + ((yy - 33) / 11) ** 2) ** 1.5)
    dapi = np.clip(mac + sum(0.8 * g(x, y) for x, y, _ in spots) + 0.03, 0, 1)
    ph3 = np.clip(sum(0.9 * g(x, y, 7) for x, y, k in spots if k == "MIC") + 0.04, 0, 1)
    cyan = np.dstack([0 * dapi, dapi, dapi])
    red = np.dstack([np.clip(ph3 * 1.3, 0, 1), 0.25 * ph3, 0.25 * ph3])
    steps = [
        ("three DAPI spots outside the macronucleus", [(cyan, "DAPI")], None,
         "All three look like EBs in DAPI. In Tetrahymena a micronucleus dividing in mitosis sits outside the "
         "macronucleus too, as two spots."),
        ("α-pH3S10 in the other channel marks mitosis", [(cyan, "DAPI"), (red, "pH3S10")], None,
         "pH3S10 lights up chromosomes in mitosis: both halves of the dividing micronucleus. FIJIDTAcc's outline "
         "from DAPI is laid on the same slice."),
        ("inside the outline vs the box around it", [(cyan, "DAPI"), (red, "pH3S10")], "ratio",
         "Spot 1: inside ≈ around (×1.0), no signal. Spots 2 and 3: inside ≫ around (×5+), a signal."),
        ("spots 2 and 3 are one dividing micronucleus, not EBs", [(np.clip(cyan + red, 0, 1), "merge")], "verdict",
         "Spots 2 and 3 become bad selections (B, 'MIC check'); FIJIDTAcc's numbers stay. Only spot 1 counts "
         "as an EB."),
    ]
    frames = []
    for title, panels, extra, foot in steps:
        for k in range(2 if extra != "verdict" else 3):
            fig = plt.figure(figsize=(7.2, 3.6))
            for i, (img, name) in enumerate(panels):
                ax = fig.add_axes([0.04 + i * 0.33, 0.28, 0.3, 0.52])
                ax.imshow(img)
                ax.set_title(name, fontsize=9)
                ax.axis("off")
                if name in ("DAPI", "pH3S10"):  # made-up channels, each shown 0 to 1
                    intensity_bar(ax, 0, 1, tint_cmap("cyan" if name == "DAPI" else (1, 0.25, 0.25)),
                                  horizontal=True, fontsize=6.5)
                for n, (x, y, kind) in enumerate(spots, 1):
                    col = FG if extra != "verdict" else (GOOD if kind == "EB" else BAD_C)
                    ax.add_patch(Circle((x, y), 5, fill=False, ec=col, lw=1.4))
                    ax.text(x + 8, y, str(n), color=col, fontsize=10, ha="left", va="center")
                    if extra == "ratio" and name == "pH3S10":
                        ax.add_patch(Rectangle((x - 9, y - 9), 18, 18, fill=False, ec=ACCENT, lw=1, ls="--"))
            t = fig.add_axes([0.70, 0.17, 0.29, 0.64])
            t.axis("off")
            if extra == "ratio":
                rows = (("spot 1  ×1.0", GOOD), ("no signal", GOOD), ("", FG),
                        ("spot 2  ×5.6", BAD_C), ("spot 3  ×5.9", BAD_C), ("signal ≥ ×1.5", BAD_C))
            elif extra == "verdict":
                rows = (("1    G  EB", GOOD), ("     measured, counted", FG), ("", FG),
                        ("2+3  B  dividing MIC", BAD_C), ("     left out of counts,", FG),
                        ("     stats and training", FG))
            else:
                rows = ()
            for n, (txt, col) in enumerate(rows):
                t.text(0, 0.95 - n * 0.14, txt, color=col, fontsize=10, va="top")
            fig.text(0.5, 0.03, foot, ha="center", fontsize=8, wrap=True)
            fig.suptitle(f"Mitotic micronucleus check: {title}", fontsize=11)
            frames.append(_frame(fig))
    _save(frames, "mic_check.gif", ms=900, hold_last=3, colors=128)


# ------------------------------------------------------------------- widefield vs confocal
def widefield_confocal():
    """Widefield lights the whole depth and the camera takes all the light, so every slice also holds the
    blur of everything above and below it (haze). A point-scanning confocal focuses the laser to a point
    and puts a pinhole in front of the detector: out-of-focus light misses the pinhole, so each slice is an
    optical section. Same made-up z-stack through both PSFs (ebmn.psf, NA 1.3 oil), intensity in a.u."""
    from scipy.signal import fftconvolve

    from ebmn.psf import confocal_psf, widefield_psf

    px, dz, nz, n = 0.1, 0.25, 33, 96
    zz, yy, xx = np.mgrid[:nz, :n, :n].astype(float)
    ell = lambda x, y, z, rxy, rz: ((xx - x) ** 2 + (yy - y) ** 2) / rxy ** 2 + (zz - z) ** 2 / rz ** 2 <= 1  # noqa: E731
    truth = 1.0 * ell(38, 40, 16, 20, 6)  # macronucleus: 4 µm wide, 3 µm deep
    ebs = [(76, 74, 9, "EB 1"), (82, 42, 16, "EB 2"), (74, 14, 24, "EB 3")]  # three EBs at different depths
    for x, y, z, _ in ebs:
        truth = truth + 1.6 * ell(x, y, z, 5, 3)
    rng = np.random.default_rng(5)
    recs = {}
    for name, fn in (("widefield", widefield_psf), ("confocal", confocal_psf)):
        h = fn(px, dz, 1.3, nz=nz, nxy=61, oversample=1)
        b = np.clip(fftconvolve(truth, h, mode="same"), 0, None)
        b = 100 + 2500 * b / b.max()
        recs[name] = rng.poisson(b).astype(float)
    rngs = {k: (float(np.percentile(v, 0.5)), float(np.percentile(v, 99.95))) for k, v in recs.items()}
    hw = widefield_psf(px, dz, 1.3, nz=nz, nxy=121, oversample=1)
    hc = confocal_psf(px, dz, 1.3, nz=nz, nxy=121, oversample=1)
    zax = (np.arange(nz) - nz // 2) * dz
    cw, cc = hw.sum((1, 2)) / hw.sum((1, 2)).max(), hc.sum((1, 2)) / hc.sum((1, 2)).max()
    BLUE, LASER, RED = "#6ab0ff", "#7b5cff", "#ff6b6b"

    def light_path(ax, confocal: bool, k: int):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.4)
        ax.axis("off")
        ax.add_patch(Rectangle((1.5, 0.4), 7, 2.2, color="#3a404c"))  # sample
        ax.plot([1.5, 8.5], [1.5, 1.5], color=FG, ls="--", lw=0.8)
        ax.text(8.6, 1.5, "focus", fontsize=7, va="center")
        ax.add_patch(Polygon([(3.2, 3.0), (6.8, 3.0), (7.6, 4.0), (2.4, 4.0)], color="#8a93a6"))
        ax.text(5, 3.5, "objective", ha="center", va="center", fontsize=7, color="#1d2026")
        if confocal:  # laser focused to one point: an hourglass of light
            ax.fill([3.4, 6.6, 5.08, 4.92], [3.0, 3.0, 1.5, 1.5], color=LASER, alpha=0.35, lw=0)
            ax.fill([4.92, 5.08, 6.2, 3.8], [1.5, 1.5, 0.4, 0.4], color=LASER, alpha=0.2, lw=0)
            ax.add_patch(Rectangle((1.6, 8.0), 3.25, 0.18, color="#c9ced8"))  # pinhole plate
            ax.add_patch(Rectangle((5.15, 8.0), 3.25, 0.18, color="#c9ced8"))
            ax.text(8.5, 8.4, "pinhole", fontsize=7, ha="right")
            ax.add_patch(Rectangle((4.2, 9.3), 1.6, 0.6, fc="#1d2026", ec=FG, lw=0.8))
            ax.text(5, 10.15, "detector (one point at a time)", ha="center", fontsize=7)
        else:  # lamp light fills the whole field and depth
            ax.add_patch(Rectangle((1.5, 0.4), 7, 2.2, color=LASER, alpha=0.3, lw=0))
            ax.add_patch(Rectangle((2.5, 9.3), 5, 0.6, fc="#1d2026", ec=FG, lw=0.8))
            ax.text(5, 10.15, "camera (whole field at once)", ha="center", fontsize=7)
        if k >= 1:  # light from the in-focus point: focused at the pinhole / camera
            for xo in (3.3, 6.7):
                ax.plot([5, xo, 5], [1.5, 4.0, 8.05], color=BLUE, lw=1.3)
            ax.plot([5, 5], [8.05, 9.3], color=BLUE, lw=1.3)
            ax.plot(5, 1.5, "o", color=BLUE, ms=5)
        if k >= 2:  # light from a point below focus: focused too early, then spreads
            for xo in (3.6, 6.4):
                end_x = 5 + (5 - xo) * (8.0 - 6.6) / (6.6 - 4.0)
                if confocal:
                    ax.plot([5, xo, 5, end_x], [0.8, 4.0, 6.6, 8.0], color=WARN, lw=1.1, ls="--")
                    ax.plot(end_x, 8.0, "x", color=RED, ms=7, mew=2)
                else:
                    end_x = 5 + (5 - xo) * (9.3 - 6.6) / (6.6 - 4.0)
                    ax.plot([5, xo, 5, end_x], [0.8, 4.0, 6.6, 9.3], color=WARN, lw=1.1, ls="--")
            ax.plot(5, 0.8, "o", color=WARN, ms=5)
            ax.text(5.3, 0.65, "out of focus", color=WARN, fontsize=7)
            ax.text(9.9, 5.6, "blocked" if confocal else "reaches the\ncamera as haze",
                    color=RED if confocal else WARN, fontsize=7.5, ha="right", va="center")
        ax.set_title("confocal (laser + pinhole)" if confocal else "widefield (lamp + camera)", fontsize=9.5,
                     color=BLUE if not confocal else LASER)

    frames = []
    intro = [("1. How the light gets in", 0), ("2. Light from the focal plane", 1), ("3. Light from above or below focus", 2)]
    notes = ["Widefield lights the whole sample depth at once; a confocal focuses a laser to one point and scans it.",
             "In both, light from the focal plane is focused onto the camera or through the pinhole.",
             "Out-of-focus light still reaches a widefield camera (haze); at the confocal pinhole it is out of focus\n"
             "and is blocked. Only light from a thin slice gets through: an optical section."]
    for (title, k), note in zip(intro, notes):
        fig = plt.figure(figsize=(7.2, 4.0))
        light_path(fig.add_axes([0.02, 0.17, 0.3, 0.7]), False, k)
        light_path(fig.add_axes([0.36, 0.17, 0.3, 0.7]), True, k)
        c = fig.add_axes([0.74, 0.3, 0.23, 0.45])
        c.plot(zax, cw, color=BLUE, lw=2, label="widefield")
        if k >= 2:
            c.plot(zax, cc, color=LASER, lw=2, label="confocal")
        c.set_xlabel("distance from focus (µm)", fontsize=7.5)
        c.set_ylabel("light from one point\nthat is detected", fontsize=7.5)
        c.set_ylim(0, 1.1)
        c.tick_params(labelsize=7)
        c.legend(fontsize=7, frameon=False, loc="lower center")
        fig.text(0.5, 0.06, note, ha="center", fontsize=8, va="center")
        fig.suptitle(f"Widefield vs confocal: {title}", fontsize=11)
        frames += [_frame(fig)] * 3
    # the same made-up z-stack through both microscopes
    side_y = 42  # through the macronucleus and EB 2
    for z in list(range(4, nz - 4, 2)) + [16] * 3:
        fig = plt.figure(figsize=(7.2, 4.0))
        for j, name in enumerate(("widefield", "confocal")):
            v = recs[name]
            lo, hi = rngs[name]
            a = fig.add_axes([0.03 + j * 0.48, 0.47, 0.3, 0.4])
            a.imshow(v[z], cmap="gray", vmin=lo, vmax=hi)
            a.axhline(side_y, color=ACCENT, lw=0.6, ls=":")
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"{name}: slice {z + 1} ({(z - 16) * dz:+.2f} µm)", fontsize=8.5,
                        color=BLUE if j == 0 else LASER)
            for x, y, ze, lab in ebs:
                if abs(ze - z) <= 1:
                    a.text(x, y - 9, lab, color=GOOD, fontsize=6.5, ha="center")
            scale_bar(a, 2, px, fontsize=6)
            intensity_bar(a, lo, hi, fontsize=6)
            b = fig.add_axes([0.03 + j * 0.48, 0.1, 0.3, 0.29])
            b.imshow(v[:, side_y, :], cmap="gray", vmin=lo, vmax=hi, aspect=dz / px, origin="lower")
            b.axhline(z, color=WARN, lw=1)
            b.set_xticks([])
            b.set_yticks([])
            b.set_ylabel("z", fontsize=7)
            b.set_title("side view (x-z) along the dotted line", fontsize=7)
        fig.text(0.5, 0.012, "Same made-up cell: a macronucleus and 3 EBs at different depths. Widefield: the "
                 "macronucleus's haze is in every slice\n(an hourglass in the side view). Confocal: each slice "
                 "shows only its own plane. Each microscope on its own range (bars).",
                 ha="center", fontsize=6.8, color="#aaa")
        fig.suptitle("Widefield vs confocal: stepping through the same z-stack", fontsize=11)
        frames.append(_frame(fig))
    _save(frames, "widefield_confocal.gif", ms=600, hold_last=4, colors=128)


# ------------------------------------------------------------------- DAPI vs antibody staining
def _antibody(ax, x, y, ang, size, color, fluor=None, lw=2.4):
    """A Y-shaped antibody whose two arms (the binding ends) point along ``ang`` (degrees) from (x, y), the
    tip it binds with; ``fluor``: colour of the fluorophores it carries (stars), or None."""
    a = np.radians(ang)
    fork = (x - 0.45 * size * np.cos(a), y - 0.45 * size * np.sin(a))  # where the arms meet
    for d in (-32, 32):
        b = a + np.radians(d)
        ax.plot([fork[0], fork[0] + 0.5 * size * np.cos(b)], [fork[1], fork[1] + 0.5 * size * np.sin(b)],
                color=color, lw=lw, solid_capstyle="round")
    end = (fork[0] - 0.55 * size * np.cos(a), fork[1] - 0.55 * size * np.sin(a))
    ax.plot([fork[0], end[0]], [fork[1], end[1]], color=color, lw=lw, solid_capstyle="round")
    if fluor:
        for t in (0.35, 0.8):
            ax.plot(fork[0] - t * 0.55 * size * np.cos(a), fork[1] - t * 0.55 * size * np.sin(a), marker="*",
                    ms=11, color=fluor, mec="white", mew=0.4)
    return end


def dyes_antibodies():
    """DAPI is a small dye that binds DNA itself; an antibody stain finds one protein (here the mitosis mark
    pH3S10) with a primary antibody, and fluorophore-carrying secondary antibodies make it visible. Made-up
    cell; both channels in intensity (a.u.) with their own bars."""
    CYAN, RED = "#3fd8ff", "#ff5a4f"
    # made-up cell: a macronucleus, an EB and a mitotic micronucleus (the only thing pH3S10 marks)
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[:90, :90].astype(float)
    g = lambda x, y, w: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / w)  # noqa: E731
    mac = np.exp(-(((xx - 38) / 20) ** 2 + ((yy - 45) / 15) ** 2) ** 1.5)
    dapi = 150 + 2200 * mac + 2600 * g(72, 70, 10) + 2400 * (g(70, 22, 9) + g(73, 32, 9))
    dapi = rng.poisson(dapi).astype(float)
    ab = 300 + 250 * mac + 3200 * (g(70, 22, 12) + g(73, 32, 12))  # nonspecific background + the dividing MIC
    ab = rng.poisson(ab).astype(float)
    dr, ar = (float(np.percentile(dapi, 0.5)), float(np.percentile(dapi, 99.8))), \
        (float(np.percentile(ab, 0.5)), float(np.percentile(ab, 99.8)))

    def helix(ax, x0, x1, y, amp=0.6, color="#9aa4b5"):
        t = np.linspace(x0, x1, 300)
        ax.plot(t, y + amp * np.sin(t * 1.6), color=color, lw=2)
        ax.plot(t, y + amp * np.sin(t * 1.6 + np.pi), color=color, lw=2)
        for xt in np.arange(x0 + 0.2, x1, 0.5):
            ax.plot([xt, xt], [y + amp * np.sin(xt * 1.6), y + amp * np.sin(xt * 1.6 + np.pi)], color="#555c6a", lw=0.8)

    stages = [
        ("DAPI: a small dye that binds DNA itself",
         "DAPI (0.35 kDa) slips into the minor groove of AT-rich DNA and only then glows brightly\n"
         "(UV in, ~358 nm; blue out, ~461 nm). One step, no antibody: every bit of DNA lights up,\n"
         "so the MAC, MICs and EBs all show, roughly in proportion to how much DNA they hold."),
        ("Antibodies, step 1: the primary antibody finds one target",
         "An antibody (IgG, ~150 kDa, ~10 nm) recognises one epitope, e.g. histone H3 phosphorylated on\n"
         "serine 10 (pH3S10), which is only on condensed mitotic chromosomes. The primary antibody\n"
         "(e.g. made in rabbit) usually carries no dye. Cells must be fixed and permeabilised first."),
        ("Antibodies, step 2: secondary antibodies carry the fluorophores",
         "Secondary antibodies (e.g. goat anti-rabbit) bind the primary's stem; each carries several\n"
         "fluorophores (e.g. Alexa Fluor 568: ~578 nm in, ~603 nm out). Several secondaries per primary\n"
         "amplify the signal (indirect immunofluorescence). A dye on the primary itself = direct, dimmer."),
        ("Two different questions, two different intensities",
         "DAPI intensity ~ amount of DNA (what FIJIDTAcc measures). Antibody intensity ~ amount of target,\n"
         "but also antibody dilution, amplification and unspecific background, so it is in a.u. that compare\n"
         "only between samples stained and imaged together. Bars show each channel's own display range."),
    ]
    frames = []
    for k, (title, note) in enumerate(stages):
        for step in range(3):
            fig = plt.figure(figsize=(7.2, 4.1))
            ax = fig.add_axes([0.02, 0.3, 0.47, 0.58])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 6)
            ax.set_aspect("equal")
            ax.axis("off")
            if k == 0:
                helix(ax, 0.5, 9.5, 3)
                ax.text(0.5, 4.3, "DNA", color="#9aa4b5", fontsize=9)
                for i, x in enumerate(np.arange(1.2, 9.3, 1.3)[:2 + 3 * step]):
                    ax.plot(x, 3 + 0.25 * np.sin(x * 3), "o", ms=7, color=CYAN, mec="white", mew=0.5)
                ax.text(5, 0.9, "DAPI in the minor groove (blue dots)", color=CYAN, ha="center", fontsize=9)
            else:
                # chromatin: nucleosomes with histone H3 tails; the target is the phospho-mark
                helix(ax, 0.3, 9.7, 1.0, amp=0.35)
                for x in (2.0, 5.0, 8.0):
                    ax.add_patch(Circle((x, 1.0), 0.75, color="#6b7385", zorder=3))
                    ax.plot([x, x], [1.75, 2.35], color="#cfd5df", lw=1.5, zorder=3)
                    ax.plot(x, 2.45, "o", ms=6, color="#ffd84a", zorder=4)
                ax.text(9.9, 2.4, "pH3S10\n(target)", color="#ffd84a", fontsize=7.5, ha="right", va="bottom")
                ax.text(0.3, 0.0, "nucleosomes (histones + DNA)", color="#aaa", fontsize=7.5)
                n_prim = 3 if (k > 1 or step >= 1) else 1
                tops = []
                for x in (2.0, 5.0, 8.0)[:n_prim]:
                    tops.append(_antibody(ax, x, 2.55, -90, 1.6, "#d9d9d9"))
                if k == 1:
                    ax.text(5, 5.5, "primary antibody (no dye)", color="#d9d9d9", ha="center", fontsize=9)
                if k >= 2:
                    n_sec = {0: 1, 1: 2, 2: 3}[step] if k == 2 else 3
                    for (tx, ty) in tops:  # secondaries bind the primary's stem: top, left, right
                        my = ty - 0.35
                        for (sx, sy, ang) in ((tx, ty + 0.05, -90), (tx - 0.08, my, 0), (tx + 0.08, my, 180))[:n_sec]:
                            _antibody(ax, sx, sy, ang, 1.0, "#b57bff", fluor=RED, lw=1.6)
                    ax.text(5, 5.6, "secondary antibodies with fluorophores (stars)", color="#b57bff", ha="center",
                            fontsize=9)
            # right: what the camera records, each channel with its own intensity bar
            show_dapi = True
            show_ab = k >= 2 and (k == 3 or step >= 1)
            for j, (img, rr, name, col, on) in enumerate(((dapi, dr, "DAPI", "cyan", show_dapi),
                                                          (ab, ar, "anti-pH3S10 + secondary", (1, 0.35, 0.3),
                                                           show_ab))):
                im = fig.add_axes([0.53 + j * 0.235, 0.36, 0.2, 0.5])
                im.set_xticks([])
                im.set_yticks([])
                if not on:
                    im.set_facecolor("#1d2026")
                    im.text(0.5, 0.5, "not stained yet", color="#666", ha="center", va="center",
                            transform=im.transAxes, fontsize=8)
                    continue
                cm = tint_cmap(col)
                im.imshow(img, cmap=cm, vmin=rr[0], vmax=rr[1])
                im.set_title(name, fontsize=8, color=CYAN if j == 0 else RED)
                intensity_bar(im, *rr, cm, horizontal=True, fontsize=6)
                scale_bar(im, 2, 0.17, fontsize=6)
                if k == 3:
                    for x, y, lab in ((72, 70, "EB"), (71, 27, "MIC")):
                        im.add_patch(Circle((x, y), 9, fill=False, ec="white", lw=0.8, ls="--"))
                        im.text(x - 12, y, lab, color="white", fontsize=6.5, ha="right", va="center")
            fig.text(0.02, 0.2, note, fontsize=7.6, va="top", color=FG, linespacing=1.45)
            fig.suptitle(title, fontsize=11)
            fig.text(0.98, 0.015, "made-up cell", fontsize=6.5, color="#888", ha="right")
            frames.append(_frame(fig))
        frames += [frames[-1]] * 3
    _save(frames, "dyes_antibodies.gif", ms=900, hold_last=4, colors=128)


# ------------------------------------------------------------------------------- comparing strains
def sample_size():
    """Two strains whose EBs differ a little, measured with more and more EBs: box-and-whisker plots
    (Tukey whiskers) with every EB, the Mann-Whitney U test on EBs and the Wilcoxon signed-rank test on
    paired replicates (both two-sided); then the same EBs as histograms, flat and in 3D."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from scipy.stats import mannwhitneyu, wilcoxon

    rng = np.random.default_rng(12)
    per_rep = 10  # EBs per strain per replicate (WT and KO imaged side by side the same day)
    n_rep_max = 30
    day = rng.normal(0, 0.12, n_rep_max)  # day-to-day staining/imaging differences, shared by the pair
    a_all = np.concatenate([rng.lognormal(np.log(2.0) + d, 0.33, per_rep) for d in day])   # WT, µm²
    b_all = np.concatenate([rng.lognormal(np.log(2.35) + d, 0.33, per_rep) for d in day])  # KO ~17% bigger
    cols = {"WT": ACCENT, "KO": WARN}
    frames = []

    def boxplot(ax, vals, k, col):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo = vals[vals >= q1 - 1.5 * iqr].min()  # Tukey whiskers: furthest EB within 1.5 IQR
        hi = vals[vals <= q3 + 1.5 * iqr].max()
        ax.add_patch(Rectangle((k - 0.22, q1), 0.44, q3 - q1, fc=col, alpha=0.25, ec=col, lw=1.4))
        ax.plot([k - 0.22, k + 0.22], [med, med], color=FG, lw=2)
        for y0, y1 in ((q1, lo), (q3, hi)):
            ax.plot([k, k], [y0, y1], color=col, lw=1.3)
            ax.plot([k - 0.1, k + 0.1], [y1, y1], color=col, lw=1.3)
        out = vals[(vals < lo) | (vals > hi)]
        ax.scatter(np.full(len(out), k), out, s=14, facecolors="none", edgecolors=col, lw=1)
        return med

    for n_rep in (1, 2, 4, 6, 10, 16, 30):
        n = n_rep * per_rep
        a, b = a_all[:n], b_all[:n]
        p_mw = mannwhitneyu(a, b, alternative="two-sided").pvalue
        ra = a.reshape(n_rep, per_rep).mean(1)
        rb = b.reshape(n_rep, per_rep).mean(1)
        p_w = wilcoxon(ra, rb, alternative="two-sided").pvalue if n_rep >= 2 else np.nan
        fig = plt.figure(figsize=(7.2, 3.6))
        ax = fig.add_axes([0.08, 0.15, 0.46, 0.68])
        for k, (vals, name) in enumerate(((a, "WT"), (b, "KO"))):
            x = k + 0.38 + rng.uniform(-0.08, 0.08, len(vals))
            ax.scatter(x, vals, s=max(3, 30 / np.sqrt(n)), color=cols[name], alpha=0.5, lw=0)
            med = boxplot(ax, vals, k, cols[name])
            ax.text(k - 0.26, med, f"{med:.2f}", fontsize=7.5, va="center", ha="right", color=FG)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["WT", "KO"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 6)
        ax.set_ylabel("EB area (µm²)")
        ax.set_title(f"{n} EBs per strain ({n_rep} replicate{'s' if n_rep > 1 else ''})", fontsize=10)
        t = fig.add_axes([0.58, 0.1, 0.41, 0.75])
        t.axis("off")
        lines = [("box = middle half, line = median,", FG, 8),
                 ("whiskers = furthest EB within 1.5×box,", FG, 8),
                 ("circles = outliers, dots = every EB", FG, 8),
                 ("Mann-Whitney U, two-sided (EBs):", FG, 8.5),
                 (f"   p = {p_mw:.2g}", GOOD if p_mw < 0.05 else WARN, 10.5),
                 ("Wilcoxon signed-rank, two-sided", FG, 8.5),
                 ("(paired replicate means, same day):", FG, 8.5),
                 ("   needs 2+ pairs" if np.isnan(p_w) else f"   p = {p_w:.2g}"
                  + ("  (6+ pairs to reach 0.05)" if n_rep < 6 else ""), GOOD if p_w < 0.05 else WARN, 10)]
        for i, (txt, col, fs) in enumerate(lines):
            t.text(0, 0.97 - i * 0.115, txt, fontsize=fs, color=col, va="top")
        fig.text(0.5, 0.02, "Same true difference in every frame (KO EBs ~17% bigger); only the number of EBs and "
                 "replicates grows.", ha="center", fontsize=8.5)
        fig.suptitle("Comparing strains: why you need many EBs", fontsize=11.5)
        frames.append(_frame(fig))

    # the same 300 + 300 EBs as histograms: the box plot is a summary of this shape
    bins = np.linspace(0, 6, 25)
    ha, _ = np.histogram(a_all, bins)
    hb, _ = np.histogram(b_all, bins)
    for grow in (0.35, 0.7, 1.0):
        fig = plt.figure(figsize=(7.2, 3.6))
        ax = fig.add_axes([0.08, 0.15, 0.6, 0.68])
        w = np.diff(bins)
        for k, (h, name) in enumerate(((ha, "WT"), (hb, "KO"))):
            ax.barh(bins[:-1], h / h.max() * 0.45 * grow, height=w * 0.9, left=k, align="edge",
                    color=cols[name], alpha=0.75)
            boxplot(ax, a_all if k == 0 else b_all, k - 0.12, cols[name])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["WT", "KO"])
        ax.set_xlim(-0.5, 1.6)
        ax.set_ylim(0, 6)
        ax.set_ylabel("EB area (µm²)")
        ax.set_title("each box plot next to its histogram (300 EBs per strain)", fontsize=10)
        fig.text(0.71, 0.6, "the histogram shows the\nwhole shape: most EBs\nnear the median, a tail\nof big ones",
                 fontsize=8.5, color=FG, va="top")
        fig.suptitle("Comparing strains: box plot → histogram", fontsize=11.5)
        frames.append(_frame(fig))
    centers = (bins[:-1] + bins[1:]) / 2
    for azim in (-70, -55, -40, -25):
        fig = plt.figure(figsize=(7.2, 3.6))
        ax = fig.add_axes([0.0, 0.0, 0.75, 0.92], projection="3d")
        for k, (h, name) in enumerate(((ha, "WT"), (hb, "KO"))):
            ax.bar3d(centers - 0.1, np.full(len(h), k) - 0.2, np.zeros(len(h)), 0.2, 0.4, h,
                     color=cols[name], alpha=0.85, shade=True)
        ax.set_xlabel("EB area (µm²)", fontsize=8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["WT", "KO"])
        ax.set_zlabel("EBs", fontsize=8)
        ax.view_init(elev=24, azim=azim)
        _style3d_simple(ax)
        fig.text(0.74, 0.55, "KO's mountain sits a\nlittle to the right:\nbigger EBs on average", fontsize=8.5,
                 color=FG, va="top")
        fig.suptitle("Comparing strains: the histograms in 3D", fontsize=11.5)
        frames.append(_frame(fig))
    _save(frames, "sample_size.gif", ms=1500, hold_last=3, colors=128)


def _style3d_simple(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.15, 0.16, 0.19, 1.0))
        axis.label.set_color(FG)
    ax.tick_params(colors=FG, labelsize=7)


def circle_measurement():
    """One circle by hand, by threshold and by algorithm, at many pixel sizes (scripts/circle_measurement.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import circle_measurement as cm

    OUT.mkdir(parents=True, exist_ok=True)
    cm.make(OUT / "circle_measurement.gif")


def eb_grouping():
    """Made-up EBs sorted by strain, day, set, image and cell, and why that matters (scripts/eb_grouping_gif.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eb_grouping_gif as eg

    OUT.mkdir(parents=True, exist_ok=True)
    eg.make(OUT / "eb_grouping.gif")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fluorescence", "magnification", "pixel_size", "numerical_aperture", "circularity", "filters", "pipeline", "cnn", "slices",
                             "psf", "training", "unet", "threshold_3d", "dta", "zstack_3d", "watershed_3d", "sample_size", "mic_check", "dyes_antibodies", "widefield_confocal", "circle_measurement",
                             "eb_grouping"]
    for name in which:
        globals()[name]()
