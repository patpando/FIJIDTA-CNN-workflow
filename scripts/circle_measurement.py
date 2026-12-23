"""circle_measurement.gif: one made-up fluorescent circle of known size, measured by hand (simulated
tracings), by threshold cutoffs and by algorithms (FIJIDTAcc's own Python engine among them), then again
at other pixel sizes. The hand tracings' error is a chosen number, not measured from people.

    python scripts/make_explainers.py circle_measurement      # into ebmn/ui/explainers
    python scripts/circle_measurement.py out.gif
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as nd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebmn import autothreshold, fijidtacc  # noqa: E402
from ebmn.config import load_config  # noqa: E402
from ebmn.explain import intensity_bar  # noqa: E402

R, TRUE = 1.02, np.pi * 1.02 ** 2   # µm, µm²
BG, PEAK, SIGMA = 200., 2000., 0.18  # background, signal (a.u.), microscope blur (µm)
FIELD = 14.0                         # µm across
SHIFT = (0.043, -0.031)              # the circle does not sit neatly on the pixel grid
CFG = load_config("tetrahymena_eb_40x")
FINE = 0.01
_c = (np.arange(int(4 / FINE)) + .5) * FINE - 2
_g = nd.gaussian_filter((np.add.outer(_c ** 2, _c ** 2) <= R * R).astype(float), SIGMA / FINE)


def image(px, seed=4):
    """Each pixel = mean light over its own square (what a camera does), plus a little noise."""
    n = int(round(FIELD / px)); c = (np.arange(n) - n // 2 + .5) * px
    k = max(1, int(np.ceil(px / FINE))); sub = ((np.arange(k) + .5) / k - .5) * px
    fx = ((c[:, None] + sub).ravel() - SHIFT[0] + 2) / FINE - .5
    fy = ((c[:, None] + sub).ravel() - SHIFT[1] + 2) / FINE - .5
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    v = nd.map_coordinates(_g, [yy, xx], order=1).reshape(n, k, n, k).mean((1, 3))
    noise = np.random.default_rng(seed).normal(0, 15, (n, n))
    return np.round(BG + PEAK * v + noise).astype(np.uint16), n // 2  # image, pixel index of 0 µm


def region(img, cut, o, px):
    lab, _ = nd.label(img >= cut, np.ones((3, 3)))
    k = lab[int(o + SHIFT[1] / px), int(o + SHIFT[0] / px)]
    return lab == k if k else np.zeros(img.shape, bool)


def cutoff(frac):
    return BG + PEAK * frac


def hand(px, o, shape, who):
    """Simulated tracing: each try puts the edge somewhere else in the blur, wobbles, and clicks land on
    pixel corners (as in ImageJ's polygon tool). Same person offset (µm) at every pixel size."""
    rng = np.random.default_rng(100 + who)
    off = (-.16, .13, .02, .24, -.06)[who]
    th = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    r = R + off + sum(rng.normal(0, .035) * np.cos(m * th + rng.uniform(0, 6.3)) for m in (2, 3, 4, 5))
    x = np.round((SHIFT[0] + r * np.cos(th)) / px + o); y = np.round((SHIFT[1] + r * np.sin(th)) / px + o)
    a = .5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) * px * px
    return (x - o) * px, (y - o) * px, a


def fijidta(img, o, px):
    st = np.stack([img] * 3)
    return fijidtacc.Engine(CFG, px, px, 5.0).measure_eb(st, o + SHIFT[0] / px, o + SHIFT[1] / px, 2)


BGC, FG, HAND, THR, ALG = "#262930", "#e6e6e6", "#f0a030", "#6ab0ff", "#5fd068"
plt.rcParams.update({"figure.facecolor": BGC, "axes.facecolor": BGC, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#777", "font.size": 11})
SIZES = [.6, .5, .42, .35, .3, .25, .21, .17, .145, .12, .1, .08, .065, .05]
CUTS = np.arange(.10, .905, .04)
VMAX, YL, W = 2400, (0, 6.2), 1.75
ALGS = [("FIJIDTAcc", None), ("Otsu", "Otsu"), ("Li", "Li"), ("Mean", "Mean"), ("Max\nentropy", "MaxEntropy")]


def auto(img, o, px, method):
    h = int(round(4.25 / px)); s = slice(max(o - h, 0), o + h)
    m = np.zeros(img.shape, bool)
    m[s, s] = img[s, s] >= autothreshold.threshold_16bit(img[s, s], method)
    lab, _ = nd.label(m, np.ones((3, 3)))
    k = lab[int(o + SHIFT[1] / px), int(o + SHIFT[0] / px)]
    return lab == k if k else np.zeros(img.shape, bool)


def fiji_mask(img, r):
    """FIJIDTAcc's selection redrawn from its own cutoff (checked against its area)."""
    lab, _ = nd.label(img >= int(np.floor(r["EB Threshold"] + .5)), np.ones((3, 3)))
    k = lab[int(r["Center Y"]), int(r["Center X"])]
    return lab == k


class Shot:
    def __init__(self, px):
        self.px = px; self.img, self.o = image(px); A = px * px
        self.hand = [hand(px, self.o, None, w) for w in range(5)]
        self.cut = [region(self.img, cutoff(f), self.o, px) for f in CUTS]
        self.cut_a = [m.sum() * A for m in self.cut]
        r = fijidta(self.img, self.o, px); m = fiji_mask(self.img, r)
        assert abs(m.sum() * A - r["Area"]) < 1e-6, (px, m.sum() * A, r["Area"])
        self.alg = [m] + [auto(self.img, self.o, px, k) for _, k in ALGS[1:]]
        self.alg_a = [q.sum() * A for q in self.alg]
        # the same circle photographed 20 times (only camera noise differs)
        rep = []
        for s in range(20):
            im, o = image(px, 50 + s); q = fijidta(im, o, px); rep.append(q["Area"])
        self.rep = np.percentile(rep, [0, 50, 100])


def edges(mask, o, px):
    m = np.pad(mask, 1); seg = []
    ys, xs = np.nonzero(m[:, 1:] != m[:, :-1]); seg += [((x, y - 1), (x, y)) for y, x in zip(ys, xs)]
    ys, xs = np.nonzero(m[1:] != m[:-1]); seg += [((x - 1, y), (x, y)) for y, x in zip(ys, xs)]
    return (np.array(seg, float).reshape(-1, 2, 2) - o) * px


def draw(s, title, sub, h=None, t=None, a=None, mode="methods", upto=None, active=None, clean=False):
    fig = plt.figure(figsize=(9.6, 7.0))
    fig.text(.5, .962, title, ha="center", va="center", fontsize=16, weight="bold")
    fig.text(.5, .918, sub, ha="center", va="center", fontsize=11.5)
    for c, (name, col) in enumerate((("By hand", HAND), ("Threshold", THR), ("Algorithm", ALG))):
        x0 = .075 + c * .288
        ax = fig.add_axes([x0, .46, .262, .262 * 9.6 / 7]); n = s.img.shape[0]
        on = active is None or active == c
        ext = (-s.o * s.px, (n - s.o) * s.px, (n - s.o) * s.px, -s.o * s.px)
        if clean:
            ax.set_facecolor("black"); ax.add_patch(Circle(SHIFT, R, color="#ddd", lw=0))
        else:
            ax.imshow(s.img, cmap="gray", vmin=0, vmax=VMAX, extent=ext, interpolation="nearest")
            ax.add_patch(Circle(SHIFT, R, fill=False, ec="white", lw=1.2, ls=(0, (3, 3))))
        ax.set(xlim=(-W, W), ylim=(W, -W), xticks=[], yticks=[])
        for sp in ax.spines.values(): sp.set(color=col if on else "#555", lw=2.5 if on else 1)
        ax.set_title(name, color=col if on else "#999", fontsize=13, weight="bold", pad=5)
        ax.plot([.62, 1.62], [1.58, 1.58], color="white", lw=4, solid_capstyle="butt")
        ax.text(1.12, 1.48, "1 µm", ha="center", va="bottom", color="white", fontsize=10)
        lab = None
        if c == 0 and h:
            for k in range(h):
                x, y, ar = s.hand[k]; last = k == h - 1 and mode == "methods"
                ax.plot(np.append(x, x[0]), np.append(y, y[0]), color=HAND, lw=2.4 if last else 1.2,
                        alpha=1 if last or mode == "pixels" else .55)
            v = [q[2] for q in s.hand[:h]]
            lab = f"{v[-1]:.2f} µm²" if mode == "methods" else f"{min(v):.2f} to {max(v):.2f} µm²"
        if c == 1 and t is not None:
            for k in ([t] if mode == "methods" else [int(np.argmin(abs(CUTS - f))) for f in (.1, .5, .9)]):
                ax.add_collection(LineCollection(edges(s.cut[k], s.o, s.px), colors=THR, lw=2.2))
            lab = f"{s.cut_a[t]:.2f} µm²" if mode == "methods" else f"{min(s.cut_a):.2f} to {max(s.cut_a):.2f} µm²"
        if c == 2 and a is not None:
            ax.add_collection(LineCollection(edges(s.alg[a], s.o, s.px), colors=ALG, lw=2.2))
            lab = f"{ALGS[a][0]}: {s.alg_a[a]:.2f} µm²".replace("\n", " ")
        if lab:
            ax.text(-W + .1, -W + .1, lab, va="top", fontsize=12, weight="bold", color=col,
                    bbox=dict(fc="black", ec="none", alpha=.7, pad=2.5))
        if c == 2 and not clean: 
            intensity_bar(fig, 0, VMAX, rect=[x0 + .27, .46, .012, .262 * 9.6 / 7], fontsize=9)
        b = fig.add_axes([x0, .125, .262, .262]); b.set_ylim(*YL); b.grid(axis="y", color="#444", lw=.6)
        b.set_axisbelow(True); b.axhline(TRUE, color="white", ls=(0, (4, 3)), lw=1.3)
        if c == 0:
            b.set_ylabel("measured area (µm²)")
        else: b.set_yticklabels([])
        for q in ("top", "right"): b.spines[q].set_visible(False)
        if mode == "methods":
            if c == 0:
                b.set(xlim=(.4, 5.6), xticks=range(1, 6), xlabel="tracing number")
                b.text(.5, TRUE + .12, f"ground truth {TRUE:.2f}", fontsize=10, va="bottom")
                if h: b.plot(range(1, h + 1), [q[2] for q in s.hand[:h]], "o", color=HAND, ms=9)
            if c == 1:
                b.set(xlim=(0, 100), xticks=[10, 50, 90], xticklabels=["10%", "50%", "90%"],
                      xlabel="cutoff (% of circle brightness)")
                if t is not None:
                    e = len(CUTS) if active == 2 else t + 1  # the whole sweep stays once it is done
                    b.plot(CUTS[:e] * 100, s.cut_a[:e], "-", color=THR, lw=3)
                    b.plot(CUTS[t] * 100, s.cut_a[t], "o", color=THR, ms=9)
            if c == 2:
                b.set(xlim=(-.5, 4.5), xticks=range(5)); b.set_xticklabels([q[0] for q in ALGS], fontsize=9)
                b.get_xticklabels()[0].set_ha("center")
                if a is not None: b.plot(range(a + 1), s.alg_a[:a + 1], "o", color=ALG, ms=9)
        else:
            q = SHOTS[:upto + 1]; xs = [z.px for z in q]
            b.set_xscale("log"); b.set_xlim(.68, .034 if c == 1 else .044); b.minorticks_off()
            b.set_xticks([.6, .3, .17, .1, .05], ["0.6", "0.3", "0.17", "0.1", "0.05"])
            b.set_xlabel("pixel size (µm), smaller →")
            if c == 0:
                for w in range(5): b.plot(xs, [z.hand[w][2] for z in q], "-", color=HAND, lw=1.5)
                b.plot([xs[-1]] * 5, [w[2] for w in q[-1].hand], "o", color=HAND, ms=6)
            if c == 1:
                b.fill_between(xs, [min(z.cut_a) for z in q], [max(z.cut_a) for z in q], color=THR, alpha=.35, lw=0)
                for f in (.1, .5, .9):
                    k = int(np.argmin(abs(CUTS - f)))
                    b.plot(xs, [z.cut_a[k] for z in q], "-", color=THR, lw=1.8)
                    b.plot(xs[-1], q[-1].cut_a[k], "o", color=THR, ms=6)
                    b.text(xs[-1] * .92, q[-1].cut_a[k] + (.12 if f == .5 else 0), f"{f:.0%}", color=FG, fontsize=9,
                           va="bottom" if f == .5 else "center")
            if c == 2:
                r = np.array([z.rep for z in q])
                b.fill_between(xs, r[:, 0], r[:, 2], color=ALG, alpha=.35, lw=0)
                b.plot(xs, r[:, 1], "-", color=ALG, lw=2)
                b.plot(xs[-1], q[-1].alg_a[0], "o", color=ALG, ms=7)
                b.text(.655, .2, "FIJIDTAcc: line = median,\nband = 20 noisy pictures", fontsize=9, va="bottom")
    fig.text(.5, .025, "Made-up circle. Hand tracings are simulated; thresholds and algorithms are really run on the picture."
             "  Dashed white = ground truth.", ha="center", fontsize=9.5, color="#bbb")
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100, facecolor=BGC); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("RGB")


SHOTS: list[Shot] = []


def make(out: Path):
    SHOTS[:] = [Shot(p) for p in SIZES]
    s = SHOTS[SIZES.index(.17)]; F = []
    add = lambda ms, *a, **k: F.append((draw(s, *a, **k), ms))
    add(4500, "One circle. How big is it?", f"Ground truth: radius {R} µm, area {TRUE:.2f} µm²", clean=True)
    add(4500, "The microscope blurs the edge", "Pixel size 0.17 µm. Where does the circle stop?")
    for k in range(1, 6):
        add(2000, "By hand: every tracing is a new answer", "Same circle, traced 5 times", h=k, active=0)
    for k in range(len(CUTS)):
        add(2500 if k in (0, len(CUTS) - 1) else 400, "Threshold: every cutoff is a new answer",
            f"About {round(PEAK, -2):,.0f} grey levels could be the cutoff here. Which one is right?", h=5, t=k, active=1)
    mid = int(np.argmin(abs(CUTS - .5)))
    for k in range(5):
        add(2800, "Algorithm: one rule picks the cutoff, the same way every time", "So nobody has to choose. Rules differ from each other, so stick to one",
            h=5, t=mid, a=k, active=2)
    for i, z in enumerate(SHOTS):
        s = z
        add(3500 if i == 0 else 2200, f"Now change the pixel size: {z.px:g} µm",
            f"1 pixel = {z.px ** 2:.3f} µm², so counted areas move in steps of {z.px ** 2:.3f} µm²",
            h=5, t=mid, a=0, mode="pixels", upto=i)
    add(10000, "The ground truth never changed. The ruler did.",
        "With so many cutoffs to choose from, use one algorithm and one pixel size, and report both", h=5, t=mid, a=0, mode="pixels", upto=len(SHOTS) - 1)
    ref = Image.new("RGB", (960, 1400)); ref.paste(F[33][0], (0, 0)); ref.paste(F[-1][0], (0, 700))
    pal = ref.quantize(128, dither=0)
    P = [f.quantize(palette=pal, dither=0) for f, _ in F]
    P[0].save(out, save_all=True, append_images=P[1:], duration=[m for _, m in F], loop=0)
    print(out, out.stat().st_size // 1024, "kB", len(F), sum(m for _, m in F) / 1000, "s")


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "circle_measurement.gif"))
