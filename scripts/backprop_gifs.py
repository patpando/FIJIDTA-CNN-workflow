"""Two Learn animations on how a CNN learns, with every number coming from a real (tiny) CNN.

    python scripts/backprop_gifs.py [folder]     # writes cnn_forward.gif and cnn_backprop.gif (+ .mp4 if ffmpeg is there)

1. ``cnn_forward.gif``: one patch goes forward through the CNN, and the guess is compared with the truth (the loss).
2. ``cnn_backprop.gif``: the mistake travels back, layer by layer, and changes the weights; then many patches.

The network and its hand-written backward pass are in ``backprop_net.py``. MADE UP patches, no microscopy data.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import backprop_net as bn  # noqa: E402
from ebmn.explain import intensity_bar, scale_bar  # noqa: E402

BG, FG, SOFT, ACCENT, GOOD, WARN = "#262930", "#e6e6e6", "#a5abb5", "#6ab0ff", "#5fd068", "#f0a030"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#666", "font.size": 10})
# values and weights: purple below 0, white or green above; nudges: blue = turn down, orange = turn up
VALUE = LinearSegmentedColormap.from_list("value", ["#b05cff", "#000000", "#ffffff"])
WEIGHT = LinearSegmentedColormap.from_list("weight", ["#a45ae0", "#30333b", "#4fbf6a"])
NUDGE = LinearSegmentedColormap.from_list("nudge", ["#3f8cff", "#14161a", "#ffa02e"])
SEED, RATE = 5166, 0.2  # a random start that guesses "no EB" for the example patch
X = {"patch": 0.025, "filter": 0.254, "map": 0.408, "pool": 0.580, "weight": 0.712, "score": 0.872}  # left edges
WIDE = {"patch": 0.185, "filter": 0.114, "map": 0.125, "pool": 0.095, "weight": 0.095, "score": 0.112}
MID = (0.665, 0.385)  # the two rows (filter A, filter B)
NAMES = {"patch": "patch\n12 × 12 pixels", "filter": "2 filters\n3 × 3 weights each", "map": "filter maps\n10 × 10",
         "pool": "after pooling\n5 × 5", "weight": "50 weights\none per pixel", "score": "guess and\nmistake"}


def _axes(fig, col, row=None):
    w = WIDE[col]
    h = w * 9.6 / 5.4
    y = (sum(MID) / 2 if row is None else MID[row]) - h / 2
    ax = fig.add_axes([X[col], y, w, h])
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def _n(v):
    return f"{v:+.2f}".replace("-", "−")


def _numbers(ax, a, size=8.5):
    for (i, j), v in np.ndenumerate(a):
        ax.text(j, i, _n(v), ha="center", va="center", fontsize=size, color="white")


def _grid(ax, n):
    for k in range(1, n):
        ax.axhline(k - 0.5, color=BG, lw=0.8)
        ax.axvline(k - 0.5, color=BG, lw=0.8)


def _box(ax, x, y, n, color=ACCENT, lw=2):
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), n, n, fill=False, ec=color, lw=lw, clip_on=False))


def _arrow(fig, a, b, y, color, back=False):
    x0, x1 = X[a] + WIDE[a] + 0.007, X[b] - 0.007
    if back:
        x0, x1 = x1, x0
    fig.add_artist(matplotlib.patches.FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, color=color,
                                                      arrowstyle="-|>", mutation_scale=13, lw=1.8))


def scene(title, text, x, show, *, box=None, active=(), back=False, p=None, loss=None, note=None):
    """One frame. ``show``: column -> (2 arrays, "value" | "weight" | "nudge", scale); a column left out stays empty."""
    fig = plt.figure(figsize=(9.6, 5.4))
    fig.text(0.5, 0.955, title, ha="center", va="center", fontsize=14)
    fig.text(0.5, 0.085, text, ha="center", va="center", fontsize=11.5, linespacing=1.45)
    for col, name in NAMES.items():
        on = col in active
        nudged = col in show and show[col][1] == "nudge"
        name = {"filter": "nudges of the\n2 filters", "map": "nudges of the\nfilter maps", "pool": "nudges of the\npooled pixels",
                "weight": "nudges of the\n50 weights"}.get(col, name) if nudged else name
        fig.text(X[col] + WIDE[col] / 2, 0.875, name, ha="center", va="center", fontsize=9, linespacing=1.2,
                 color=(WARN if back else ACCENT) if on else (WARN if nudged else SOFT))
    a = _axes(fig, "patch")
    a.imshow(x, cmap="gray", vmin=0, vmax=1)
    scale_bar(a, 2, bn.UM_PER_PX, fontsize=8)
    intensity_bar(a, 0, 1, horizontal=True, fontsize=8)
    if box is not None:
        _box(a, box[1], box[0], bn.K)
    cmaps = {"value": VALUE, "weight": WEIGHT, "nudge": NUDGE}
    for col in ("filter", "map", "pool", "weight"):
        for r in range(2):
            ax = _axes(fig, col, r)
            n = {"filter": bn.K, "map": bn.M, "pool": bn.Q, "weight": bn.Q}[col]
            if col in show:
                arr, kind, top = show[col]
                ax.imshow(np.ma.masked_invalid(arr[r]), cmap=cmaps[kind], vmin=-top, vmax=top)
                if col == "filter":
                    _numbers(ax, arr[r])
            else:
                ax.set_xlim(-0.5, n - 0.5)
                ax.set_ylim(n - 0.5, -0.5)
            _grid(ax, n)
            if col == "map" and box is not None and (len(box) < 3 or r == box[2]):
                _box(ax, box[1], box[0], 1)
            if col == "filter":
                ax.set_title(f"filter {'AB'[r]}", fontsize=8.5, pad=3, color=SOFT)
    # a colour key under each column: what black, white and the colours stand for
    for col in ("filter", "map", "pool", "weight"):
        if col not in show:
            continue
        _, kind, top = show[col]
        w = WIDE[col]
        c = fig.add_axes([X[col], 0.225, w, 0.014])
        ramp = np.linspace(-1, 1, 101)[None]
        c.imshow(ramp, cmap=cmaps[kind], aspect="auto", extent=(-top, top, 0, 1))
        c.set_yticks([])
        c.set_xticks([-top, 0, top], [f"{-top:.2g}", "0", f"{top:.2g}"], fontsize=7)
        c.tick_params(length=2, pad=1.5)
        if kind == "nudge":
            c.set_xlabel("down          up", fontsize=7.5, color=WARN, labelpad=1)
    pairs = [("patch", "filter"), ("filter", "map"), ("map", "pool"), ("weight", "score")]
    for u, v in pairs:
        lit = v in active if not back else u in active
        for y in MID:
            _arrow(fig, u, v, y, (WARN if back else ACCENT) if lit else "#555b66", back)
    for y in MID:
        fig.text((X["pool"] + WIDE["pool"] + X["weight"]) / 2, y, "×", ha="center", va="center", fontsize=14, color=SOFT)
    if p is not None:
        ax = fig.add_axes([X["score"] + 0.03, 0.555, 0.05, 0.245])
        ax.bar([0], [p], color=GOOD if p > 0.5 else "#8a8f99", width=0.9)
        ax.axhline(1, color=GOOD, lw=2)
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=8)
        ax.set_xlabel(f"EB? {p:.2f}", fontsize=10.5, labelpad=3)
        ax.text(0.68, 1.02, "ground\ntruth", color=GOOD, fontsize=7.5, va="center", linespacing=1)
    if loss is not None:
        ax = fig.add_axes([X["score"] + 0.012, 0.285, 0.1, 0.15])
        g = np.linspace(0.06, 1, 100)
        ax.plot(g, -np.log(g), color=SOFT, lw=1.5)
        ax.plot([p], [loss], "o", color=WARN, ms=7)
        ax.set_xticks([0, 1], ["0", "1"], fontsize=8)
        ax.set_yticks([0, 2], ["0", "2"], fontsize=8)
        ax.set_xlabel("guess", fontsize=8, labelpad=-6)
        ax.set_title(f"mistake (loss) {loss:.2f}", fontsize=9, color=WARN, pad=4)
    if note:
        fig.text(X["score"] + 0.056, 0.36, note, ha="center", va="center", fontsize=11, color=WARN, linespacing=1.4)
    return _image(fig)


def _image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _seen(a, k):
    """The first ``k`` positions of each map, the rest still empty."""
    out = np.full(a.shape, np.nan)
    for r in range(len(a)):
        out[r].flat[:k] = a[r].flat[:k]
    return out


def _top(a):
    return float(f"{np.abs(a).max():.1g}") or 1.0


def forward_gif(net, x, truth):
    s = bn.forward(net, x)
    F, C, R, Pq, W = net["f"], s["conv"], s["relu"], s["pool"], net["w"]
    f_top, c_top, w_top = _top(F), _top(C), _top(W)
    T = "A CNN makes a guess: one patch goes forward"
    fr, ms = [], []

    def add(t, text, show=(), title=T, **kw):
        fr.append(scene(title, text, x, dict(show), **kw))
        ms.append(t)

    fs = {"filter": (F, "weight", f_top)}
    add(5000, "A made-up patch with one EB. You marked it as an EB, so the ground truth is 1.\n"
        "This CNN is tiny, so that every number fits on the screen.", active=("patch",))
    add(6500, "A filter is 9 numbers, called weights (green: above 0, purple: below 0).\n"
        "At the start they are random, so the CNN knows nothing yet.", fs, active=("filter",))
    M = bn.M
    for k in [0, 1, 2, 3] + list(range(5, M * M, 6)) + [M * M - 1]:
        i, j = divmod(k, M)
        parts = f"{_n(C[0, i, j])} for filter A and {_n(C[1, i, j])} for filter B"
        add(1500 if k < 4 else 420, "Each filter slides over the patch. Multiply the 9 pixels in the box by the 9 weights and add them up:\n"
            f"{parts}. That sum is one pixel of the filter's map.",
            {**fs, "map": (_seen(C, k + 1), "value", c_top)}, box=(i, j), active=("map",))
    add(4500, "Both filter maps are full. White is above 0, purple is below 0.",
        {**fs, "map": (C, "value", c_top)}, active=("map",))
    add(5500, "ReLU: everything below 0 becomes 0, so the purple pixels turn black.\nThe rest stays as it is.",
        {**fs, "map": (R, "value", c_top)}, active=("map",))
    m = {**fs, "map": (R, "value", c_top)}
    add(5500, "Max pooling: from every block of 2 × 2 pixels only the largest one goes on.\nThe map gets smaller, the strongest signals stay.",
        {**m, "pool": (Pq, "value", c_top)}, active=("pool",))
    m["pool"] = (Pq, "value", c_top)
    m["weight"] = (W, "weight", w_top)
    add(5500, "Each of the 50 pooled pixels has its own weight, also random at the start.\n"
        f"Multiply each pixel by its weight and add up all 50: the score is {_n(s['z'])}.", m, active=("weight",),
        note=f"score\n{_n(s['z'])}")
    add(6500, f"The score is squeezed to between 0 and 1: the CNN is {s['p']:.0%} sure that this is an EB.\n"
        "The ground truth is 1, so the guess is wrong.", m, active=("score",), p=s["p"])
    L = bn.loss(s["p"], truth)
    add(8000, "The loss turns \"how wrong\" into one number: 0 for a perfect guess, larger the further off it is.\n"
        f"Here it is −ln({s['p']:.3f}) = {L:.2f}. Learning means making this number smaller.", m, active=("score",), p=s["p"], loss=L)
    add(8000, "But which of the 71 numbers in this CNN should change, and in which direction?\n"
        "Backpropagation answers that. It is the next GIF.", m, title="Next: who is to blame for the mistake?",
        p=s["p"], loss=L, active=("filter", "weight"))
    return fr, ms


def backward_gif(net, x, truth):
    s = bn.forward(net, x)
    g = bn.backward(net, s, truth)
    F, W = net["f"], net["w"]
    L = bn.loss(s["p"], truth)
    c_top, f_top, w_top = _top(s["conv"]), _top(F), _top(W)
    now = {"filter": (F, "weight", f_top), "map": (s["relu"], "value", c_top), "pool": (s["pool"], "value", c_top),
           "weight": (W, "weight", w_top)}
    T = "Backpropagation: the mistake travels back"
    fr, ms = [], []

    def add(t, text, show, title=T, **kw):
        kw.setdefault("back", True)
        kw.setdefault("p", s["p"])
        kw.setdefault("loss", L)
        fr.append(scene(title, text, x, dict(show), **kw))
        ms.append(t)

    add(6500, f"The CNN gave this EB only {s['p']:.2f}, and the ground truth is 1. The loss is {L:.2f}.\n"
        "Now go backwards, and ask every number: which way should you move to make the loss smaller?", now, active=("score",))
    add(6500, f"Start at the end. Ground truth minus guess = 1 − {s['p']:.2f} = {_n(g['score'])}.\n"
        "This is the score's nudge: the score should go up.", now, active=("score",), loss=None, note=f"nudge\n{_n(g['score'])}")
    i = np.unravel_index(np.abs(g["w"]).argmax(), g["w"].shape)
    sh = {**now, "weight": (g["w"], "nudge", _top(g["w"]))}
    add(8000, "Each of the 50 weights gets a nudge: the score's nudge × the pooled pixel it was multiplied by.\n"
        f"For example {_n(g['score'])} × {s['pool'][i]:.2f} = {_n(g['w'][i])}. Bright pixels had a big say, so their weights move most.",
        sh, active=("weight",))
    i = np.unravel_index(np.abs(g["pool"]).argmax(), g["pool"].shape)
    sh["pool"] = (g["pool"], "nudge", _top(g["pool"]))
    add(8000, "The pooled pixels get a nudge too: the score's nudge × their weight.\n"
        f"For example {_n(g['score'])} × {_n(W[i])} = {_n(g['pool'][i])}. Orange pixels should have been brighter, blue ones darker.",
        sh, active=("pool",))
    sh["map"] = (g["conv"], "nudge", _top(g["pool"]))
    add(8500, "Back through pooling and ReLU: only the pixel that was passed on gets the nudge.\n"
        "Pixels that lost in their 2 × 2 block, or were cut to 0, had no part in the guess. They stay black.", sh, active=("map",))
    # the filters: every map pixel passes its nudge to the 9 weights, through the 9 patch pixels it looked at
    ft = _top(g["f"])
    done = np.zeros_like(F)
    r = int(np.abs(g["f"]).max((1, 2)).argmax())
    spots = np.argwhere(g["conv"][r] != 0)
    spots = spots[np.argsort(-np.abs(g["conv"][r][tuple(spots.T)]))]
    part = np.full_like(F, np.nan)
    for k, (y0, x0) in enumerate(spots):
        done[r] += g["conv"][r, y0, x0] * s["win"][y0, x0]
        part[r] = done[r]
        add(4000 if k < 2 else 450, f"Back to filter {'AB'[r]}: each map pixel's nudge × the 9 patch pixels it looked at, added up over the map.\n"
            f"Pixel {k + 1} of {len(spots)}, with a nudge of {_n(g['conv'][r, y0, x0])}.",
            {**sh, "filter": (np.nan_to_num(part), "nudge", ft)}, box=(y0, x0, r), active=("filter",))
    assert np.allclose(done[r], g["f"][r])
    sh["filter"] = (g["f"], "nudge", ft)
    add(7500, f"Filter {'BA'[r]} works the same way. Now every number in the CNN has its nudge,\n"
        "from one trip back. The patch itself never changes, only the weights do.", sh, active=("filter",))
    new = bn.step(net, [g], RATE)
    fr.append(_update(F, g["f"], new["f"], f_top, ft))
    ms.append(9500)
    s2 = bn.forward(new, x)
    now2 = {"filter": (new["f"], "weight", f_top), "map": (s2["relu"], "value", c_top), "pool": (s2["pool"], "value", c_top),
            "weight": (new["w"], "weight", w_top)}
    L2 = bn.loss(s2["p"], truth)
    add(8500, f"Show the same patch again: the guess went from {s['p']:.2f} to {s2['p']:.2f}, and the loss from {L:.2f} to {L2:.2f}.\n"
        "One step forward, one trip back, and the CNN is a little less wrong.", now2, title="After one step", back=False,
        active=("score",), p=s2["p"], loss=L2)
    a, b = _training(new)
    return fr + a, ms + b


def _update(old, nudge, new, f_top, n_top):
    fig = plt.figure(figsize=(9.6, 5.4))
    fig.text(0.5, 0.955, "The update: every weight takes a small step", ha="center", va="center", fontsize=14)
    for r, y in enumerate((0.54, 0.2)):
        fig.text(0.075, y + 0.142, f"filter {'AB'[r]}", ha="center", va="center", fontsize=11, color=SOFT)
        for k, (arr, cmap, top, name) in enumerate([(old, WEIGHT, f_top, "old weights"), (nudge, NUDGE, n_top, "nudge"),
                                                    (new, WEIGHT, f_top, "new weights")]):
            x = (0.14, 0.45, 0.72)[k]
            ax = fig.add_axes([x, y, 0.16, 0.16 * 9.6 / 5.4])
            ax.imshow(arr[r], cmap=cmap, vmin=-top, vmax=top)
            _numbers(ax, arr[r], 11)
            _grid(ax, 3)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                fig.text(x + 0.08, 0.865, name, ha="center", va="center", fontsize=11, color=WARN if k == 1 else FG)
        fig.text(0.375, y + 0.142, f"+  {RATE:g}  ×", ha="center", va="center", fontsize=14)
        fig.text(0.665, y + 0.142, "=", ha="center", va="center", fontsize=16)
    fig.text(0.5, 0.085, f"New weight = old weight + {RATE:g} × nudge. The {RATE:g} is the learning rate: small enough not to overshoot.\n"
             "The 50 weights and the 3 offsets (one per filter, one for the score) change the same way.", ha="center",
             va="center", fontsize=11.5, linespacing=1.45)
    return _image(fig)


def _training(net, steps=60, batch=8):
    """The same step again and again, on new batches; watched on patches the CNN never trains on."""
    xs, ys = bn.patches(480, np.random.default_rng(1))
    xv, yv = bn.patches(200, np.random.default_rng(2))
    rng = np.random.default_rng(0)
    eg = [1, 0, 3, 2, 5, 4]
    f_top = 1.0
    order, hist, fr, ms = rng.permutation(len(xs)), [], [], []
    shots = [0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40, 45, 50, 55, 60]
    for t in range(steps + 1):
        if t:
            ids = order[(t - 1) * batch:t * batch]
            net = bn.step(net, [bn.backward(net, bn.forward(net, xs[i]), ys[i]) for i in ids], RATE)
        pv = np.array([bn.forward(net, v)["p"] for v in xv])
        hist.append(np.mean([bn.loss(p, k) for p, k in zip(pv, yv)]))
        if t not in shots:
            continue
        right = int(((pv > 0.5) == yv).sum())
        fig = plt.figure(figsize=(9.6, 5.4))
        fig.text(0.5, 0.955, f"Again and again: step {t} of {steps}", ha="center", va="center", fontsize=14)
        for r in range(2):
            ax = fig.add_axes([0.05, 0.535 - r * 0.315, 0.15, 0.15 * 9.6 / 5.4])
            ax.imshow(net["f"][r], cmap=WEIGHT, vmin=-f_top, vmax=f_top)
            _numbers(ax, net["f"][r], 11)
            _grid(ax, 3)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_ylabel("AB"[r], rotation=0, fontsize=11, labelpad=10, va="center", color=SOFT)
        fig.text(0.125, 0.86, "the 2 filters", ha="center", va="center", fontsize=11)
        ax = fig.add_axes([0.285, 0.3, 0.25, 0.5])
        ax.plot(range(t + 1), hist, color=ACCENT, lw=2)
        ax.plot([t], [hist[-1]], "o", color=ACCENT, ms=6)
        ax.set_xlim(-1, steps + 1)
        ax.set_ylim(0, 0.9)
        ax.set_xlabel("steps")
        ax.set_ylabel("average loss")
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.41, 0.86, "the loss goes down", ha="center", va="center", fontsize=11, color=ACCENT)
        fig.text(0.775, 0.86, "patches it never trained on: EB?", ha="center", va="center", fontsize=11)
        for k, i in enumerate(eg):
            ok = (pv[i] > 0.5) == yv[i]
            ax = fig.add_axes([0.6 + (k % 3) * 0.125, 0.555 - (k // 3) * 0.29, 0.105, 0.105 * 9.6 / 5.4])
            ax.imshow(xv[i], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set(color=GOOD if ok else WARN, linewidth=2.5)
            ax.set_title(f"{pv[i]:.2f} {'right' if ok else 'wrong'}", fontsize=10, color=GOOD if ok else WARN, pad=4)
            ax.set_xlabel("EB" if yv[i] else "no EB", fontsize=9, color=SOFT, labelpad=3)
            if k == 5:
                scale_bar(ax, 2, bn.UM_PER_PX, fontsize=7)
                intensity_bar(ax, 0, 1, fontsize=7)
        end = t == steps
        fig.text(0.5, 0.085, (f"Now {right} of 200 patches it never trained on are right.\n"
                 "They are made up; real images are harder.") if end else
                 (f"Every step: {batch} patches forward, their mistakes back, and the average nudge changes the weights.\n"
                  f"Right on {right} of 200 patches it never trained on."), ha="center", va="center", fontsize=11.5, linespacing=1.45)
        fr.append(_image(fig))
        ms.append(6000 if end else 5000 if t == 0 else 1300)
    return fr + [_compare()], ms + [16000]


def _compare():
    """What is the same in the app's CNNs (ebmn/detect_cnn.py, ebmn/train.py) and what this small one leaves out."""
    rows = [("", "this small CNN", "CNN1 in the app"),
            ("patch", "12 × 12 pixels", "50 × 50 pixels"),
            ("filters", "1 layer: 2 filters,\nReLU, max pooling", "3 layers: 16, 32 and 64 filters, each with\nReLU, batch normalization, max pooling"),
            ("last part", "50 weights, 1 score", "128 neurons in between, 2 scores (EB, not EB)"),
            ("score to guess", "sigmoid", "softmax (for 2 choices it is the same formula)"),
            ("loss", "−ln(guess)", "the same, but the rarer EBs count more"),
            ("backward trip", "score, weights, pooling,\nReLU, filters", "the same rules, through every layer in turn"),
            ("update", "learning rate × nudge", "Adam: uses the nudges, with a step size\nof its own for each weight"),
            ("numbers it learns", "71", "318,818")]
    fig = plt.figure(figsize=(9.6, 5.4))
    fig.text(0.5, 0.955, "The same idea in your CNNs", ha="center", va="center", fontsize=14)
    for k, row in enumerate(rows):
        y = 0.875 - k * 0.083
        for x, text, color in zip((0.05, 0.225, 0.5), row, (SOFT, FG, FG)):
            fig.text(x, y, text, va="center", fontsize=10.5, color=ACCENT if k == 0 else color, linespacing=1.2)
        if k:
            fig.add_artist(matplotlib.lines.Line2D([0.05, 0.95], [y + 0.0415] * 2, color="#444a55", lw=0.8))
    fig.text(0.5, 0.085, "CNN2 (U-Net) learns this way too. It makes one guess per pixel, so every pixel sends a mistake back,\n"
             "and its loss also has a Dice part: how well the whole mask overlaps.", ha="center", va="center",
             fontsize=11, linespacing=1.45)
    return _image(fig)


def save(frames, ms, path: Path):
    # one palette for all frames, from their distinct colours: small coloured marks keep their colour, nothing flickers
    seen = np.unique(np.concatenate([np.unique(np.asarray(f).reshape(-1, 3), axis=0) for f in frames]), axis=0)
    vivid = seen[np.ptp(seen.astype(int), axis=1) > 24]
    fixed = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (BG, FG, SOFT, ACCENT, GOOD, WARN)]
    fixed += [(g, g, g) for g in np.linspace(0, 255, 58).round().astype(int).tolist()]  # pure greys for the pictures
    colours = Image.fromarray(vivid[None]).quantize(190, method=Image.Quantize.MAXCOVERAGE).getpalette()[:570]
    master = Image.new("P", (1, 1))
    master.putpalette([v for c in fixed for v in c] + colours)
    pal = [f.quantize(palette=master, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print(path, len(frames), "frames", sum(ms) / 1000, "s", path.stat().st_size // 1024, "kB")
    if not shutil.which("ffmpeg"):
        return
    with tempfile.TemporaryDirectory() as d:
        lines = []
        for k, f in enumerate(frames):
            f.save(f"{d}/{k:03d}.png")
            lines += [f"file '{k:03d}.png'", f"duration {ms[k] / 1000}"]
        (Path(d) / "list.txt").write_text("\n".join(lines + [f"file '{len(frames) - 1:03d}.png'"]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", f"{d}/list.txt", "-vf", "fps=20,format=yuv420p",
                        "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", str(path.with_suffix(".mp4"))], check=True)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ebmn" / "ui" / "explainers"
    out.mkdir(parents=True, exist_ok=True)
    net = bn.start(SEED)
    x = bn.patches(200, np.random.default_rng(1))[0][1]
    assert bn.check(net, x, 1) < 1e-8, "the hand-written backward pass is wrong"
    assert sum(v.size for v in net.values()) == 71
    with ProcessPoolExecutor(2) as pool:
        for job in [pool.submit(_make, *a) for a in ((forward_gif, net, x, out / "cnn_forward.gif"),
                                                     (backward_gif, net, x, out / "cnn_backprop.gif"))]:
            job.result()


def _make(draw, net, x, path):
    save(*draw(net, x, 1), path)


if __name__ == "__main__":
    main()
