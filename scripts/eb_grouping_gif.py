"""The Learn animation "Which EBs belong together": strain > imaging day > set > image > cell > EB.

    python scripts/eb_grouping_gif.py          # writes ebmn/ui/explainers/eb_grouping.gif
    python scripts/eb_grouping_gif.py --fit    # refits the numbers in FIT (needs R: glmmTMB, emmeans)

Everything here is MADE UP: ``made_up_ebs`` draws the EBs from known strain, day, image and cell
effects, so the right answer is known. No microscopy data and no lab results go in.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from math import ceil
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "ebmn" / "ui" / "explainers"
W, H, S = 960, 600, 2  # drawn S times larger, then scaled down for smooth edges
BG, FG, SOFT, LINE = (38, 41, 48), (230, 230, 230), (165, 171, 181), (88, 94, 105)
STRAINS = ["Control", "KO A", "KO B"]
COL = {"Control": (190, 196, 205), "KO A": (240, 160, 48), "KO B": (106, 176, 255)}
TRUE = {"Control": 1.0, "KO A": 1.0, "KO B": 1.5}  # true EB size compared with Control
BASE = 1.6  # typical Control EB, µm²
DAYS = {"Control": [1, 2, 3, 4, 5], "KO A": [3, 4, 5], "KO B": [1, 2, 4]}
DAY_SHIFT = {1: 0.8, 2: 0.75, 3: 1.4, 4: 1.0, 5: 1.45}  # made strong on purpose, to show what a day can do
SEED = 7
# From --fit: ratio to Control, 95% CI, Dunnett p. N_SUM guards against changing the data without refitting.
N_SUM = (336, 608.607)
FIT: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "independent": {"KO A": (1.156, 1.01, 1.324, 0.03266), "KO B": (1.332, 1.157, 1.533, 1.194e-05)},
    "grouped": {"KO A": (0.9898, 0.8475, 1.156, 0.977), "KO B": (1.561, 1.34, 1.819, 1.943e-10)},
}


def made_up_ebs() -> tuple[list[dict], dict]:
    """EBs (one dict each) and the number of cells per image, from known effects."""
    rng = np.random.default_rng(SEED)
    ebs, n_cells = [], {}
    for s in STRAINS:
        for day in DAYS[s]:
            for st in (1, 2):
                for pos in range(4):
                    img, f_img = (s, day, st, pos), rng.lognormal(0, 0.12)
                    n_cells[img] = int(rng.integers(4, 9))
                    for cell in range(1, n_cells[img] + 1):
                        f_cell = rng.lognormal(0, 0.18)
                        for _ in range(rng.choice([0, 1, 2, 3, 5], p=[0.6, 0.27, 0.075, 0.035, 0.02])):
                            left = rng.gamma(6, 1 / 6)
                            typical = BASE * TRUE[s]
                            ebs.append(dict(strain=s, day=day, set=st, img=img, cell=cell, typical=typical,
                                            f_img=f_img, f_cell=f_cell, left=left,
                                            area=typical * DAY_SHIFT[day] * f_img * f_cell * left))
    return ebs, n_cells


def fit(ebs: list[dict]) -> None:
    """Print N_SUM and FIT: the model ebmn uses, and the same model with every EB taken as independent."""
    code = """
    suppressPackageStartupMessages({library(glmmTMB); library(emmeans)})
    d <- read.csv(commandArgs(TRUE)[1]); d$group <- relevel(factor(d$group), ref = "Control"); d$batch <- factor(d$batch)
    for (n in c("independent", "grouped")) {
      f <- if (n == "grouped") value ~ group + (1|batch) + (1|image_id) + (1|cell_id) else value ~ group
      m <- glmmTMB(f, family = Gamma("log"), data = d)
      s <- as.data.frame(summary(emmeans(m, trt.vs.ctrl ~ group, type = "response")$contrasts, infer = TRUE))
      for (i in seq_len(nrow(s))) cat(n, as.character(s$contrast[i]), s$ratio[i], s$asymp.LCL[i], s$asymp.UCL[i],
                                      s$p.value[i], m$sdr$pdHess, sep = ";", fill = TRUE)
    }"""
    with tempfile.TemporaryDirectory() as t:
        with open(f"{t}/ebs.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "batch", "image_id", "cell_id", "value"])
            w.writerows([e["strain"], e["day"], str(e["img"]), f"{e['img']}:{e['cell']}", e["area"]] for e in ebs)
        Path(t, "fit.R").write_text(code)
        r = subprocess.run(["Rscript", "--vanilla", f"{t}/fit.R", f"{t}/ebs.csv"], capture_output=True, text=True, check=False)
    print(f"N_SUM = ({len(ebs)}, {sum(e['area'] for e in ebs):.3f})")
    print(r.stdout or r.stderr)


_fonts: dict = {}


def _font(px: int, bold: bool):
    if (px, bold) not in _fonts:
        path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        _fonts[px, bold] = ImageFont.truetype(path, px * S)
    return _fonts[px, bold]


def _mix(c, a):
    return tuple(round(b + (x - b) * a) for x, b in zip(c, BG))


class _Page:
    def __init__(self, title: str, sub: str):
        self.im = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.im)
        self.text(30, 18, title, 23, bold=True)
        self.text(30, 52, sub, 16, SOFT)
        self.text(W - 30, H - 14, "Made-up data", 14, SOFT, anchor="rb")

    def text(self, x, y, t, px=16, c=FG, bold=False, anchor="la", a=1.0):
        if a > 0.03:
            self.d.text((x * S, y * S), t, font=_font(px, bold), fill=_mix(c, a), anchor=anchor)

    def box(self, x0, y0, x1, y1, c=LINE, fill=None, w=1.5, a=1.0):
        if a > 0.03:
            self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], 6 * S, outline=_mix(c, a), fill=fill,
                                     width=round(w * S))

    def circle(self, x, y, r, c=None, fill=None, w=1.5, a=1.0):
        if a > 0.03:
            self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], outline=c and _mix(c, a),
                           fill=fill and _mix(fill, a), width=round(w * S))

    def line(self, *pts, c=LINE, w=1.5, a=1.0):
        if a > 0.03:
            self.d.line([(x * S, y * S) for x, y in pts], fill=_mix(c, a), width=round(w * S))

    def done(self) -> Image.Image:
        return self.im.resize((W, H), Image.LANCZOS)


def make(out: Path = OUT / "eb_grouping.gif") -> None:
    ebs, n_cells = made_up_ebs()
    if (len(ebs), round(sum(e["area"] for e in ebs), 3)) != N_SUM:
        raise SystemExit("The made-up EBs changed: run --fit and update N_SUM and FIT.")
    n = len(ebs)
    area = np.array([e["area"] for e in ebs])
    colour = np.array([COL[e["strain"]] for e in ebs], float)
    rad = 4.2 * np.sqrt(area / area.mean())  # dot AREA is proportional to EB area
    counts = [(n, "EBs"), (len(STRAINS), "strains"), (len(DAY_SHIFT), "days"),
              (len({e["img"][:3] for e in ebs}), "sets"), (len({e["img"] for e in ebs}), "images"),
              (len({(e["img"], e["cell"]) for e in ebs}), "cells with an EB")]
    frames: list[Image.Image] = []
    times: list[int] = []

    def add(p, ms):
        frames.append(p.done())
        times.append(ms)

    def footer(p, level):
        p.line((30, 540), (W - 30, 540))
        for i, (k, name) in enumerate(counts):
            a = 1 if i <= level else 0.3
            p.text(30 + i * 118, 550, str(k), 18, bold=True, a=a)
            p.text(30 + i * 118, 574, name, 14, SOFT, a=a)

    def dots(p, xy, r, cols, alpha=1.0):
        for (x, y), q, c in zip(xy, r, cols):
            p.circle(x, y, q, fill=tuple(c), a=alpha)

    def move(title, a, b, draw, level, ra=rad, rb=rad, ca=colour, cb=colour, who=slice(None)):
        for i in range(1, 12):
            t = i / 12
            t = t * t * (3 - 2 * t)
            p = _Page(*title)
            draw(p, t)
            dots(p, a + (b - a) * t, ra + (rb - ra) * t, (ca + (cb - ca) * t)[who])
            footer(p, level)
            add(p, 110)

    # ---- where every dot goes: a pile, by strain, by day
    rng = np.random.default_rng(1)
    t, q = rng.uniform(0, 2 * np.pi, n), np.sqrt(rng.uniform(0, 1, n))
    pile = np.c_[480 + 390 * q * np.cos(t), 312 + 195 * q * np.sin(t)]
    rows, step, x0 = 6, 16, 150

    def row_y(k):
        return 96 + k * 146

    by_strain, by_day, days = np.zeros((n, 2)), np.zeros((n, 2)), []
    for k, s in enumerate(STRAINS):
        idx = [i for i in range(n) if ebs[i]["strain"] == s]
        for j, i in enumerate(idx):
            by_strain[i] = x0 + 12 + j // rows * step, row_y(k) + 34 + j % rows * step
        x = x0
        for day in DAYS[s]:
            mine = [i for i in idx if ebs[i]["day"] == day]
            for j, i in enumerate(mine):
                by_day[i] = x + 12 + j // rows * step, row_y(k) + 34 + j % rows * step
            w = max(68, ceil(len(mine) / rows) * step + 8)
            days.append((k, day, x, x + w))
            x += w + 10
        assert x < W

    def strain_names(p, a=1.0, with_days=0.0):
        for k, s in enumerate(STRAINS):
            p.text(30, row_y(k) + 40, s, 19, COL[s], True, a=a)
            p.text(30, row_y(k) + 66, f"{sum(e['strain'] == s for e in ebs)} EBs", 15, SOFT, a=a)
            p.text(30, row_y(k) + 88, f"{len(DAYS[s])} days", 15, SOFT, a=a * with_days)

    def day_boxes(p, a=1.0, hot=None):
        for k, day, a0, a1 in days:
            on = hot == (STRAINS[k], day)
            p.box(a0, row_y(k), a1, row_y(k) + 128, FG if on else LINE, w=3 if on else 1.5, a=a)
            p.text((a0 + a1) / 2, row_y(k) + 5, f"Day {day}", 14, SOFT, anchor="ma", a=a)

    # ---- one day opened: the one holding the cell with the most EBs
    per_cell: dict = {}
    for i, e in enumerate(ebs):
        per_cell.setdefault((e["img"], e["cell"]), []).append(i)
    big = max(per_cell, key=lambda c: len(per_cell[c]))
    (show_s, show_d, show_set, show_pos), show_cell = big
    hi = [i for i in range(n) if ebs[i]["img"][:2] == (show_s, show_d)]
    rest = np.array([i for i in range(n) if i not in set(hi)])
    pw = 443

    def panel(st):
        return 30 + (st - 1) * (pw + 14)

    def img_box(img):
        return panel(img[2]) + 10 + img[3] % 2 * 214, 126 + img[3] // 2 * 200

    in_set, in_img, in_cell, seen, rings = {}, {}, {}, {}, []
    for i in hi:
        img = ebs[i]["img"]
        j = seen[img[2]] = seen.get(img[2], -1) + 1
        in_set[i] = panel(img[2]) + 80 + j % 8 * 40, 260 + j // 8 * 44
        j = seen[img] = seen.get(img, -1) + 1
        bx, by = img_box(img)
        in_img[i] = bx + 28 + j % 6 * 29, by + 80 + j // 6 * 32
    for img, nc in n_cells.items():
        if img[:2] != (show_s, show_d):
            continue
        bx, by = img_box(img)
        per = ceil(nc / 2)
        for c in range(1, nc + 1):
            cx, cy, r = bx + 102 + ((c - 1) % per - (per - 1) / 2) * 49, by + 66 + (c - 1) // per * 68, 22.5
            mine = per_cell.get((img, c), [])
            rings.append((img, c, cx, cy, r, len(mine)))
            for j, i in enumerate(mine):
                a = 2 * np.pi * j / len(mine) - np.pi / 2
                off = 0 if len(mine) == 1 else 12.5
                in_cell[i] = cx + off * np.cos(a), cy + off * np.sin(a)
    P_set, P_img, P_cell = (np.array([m[i] for i in hi]) for m in (in_set, in_img, in_cell))
    r_hi = rad[hi]
    r_cell = r_hi * np.array([0.72 if len(per_cell[ebs[i]["img"], ebs[i]["cell"]]) > 2 else 1 for i in hi])

    def sets(p, a=1.0):
        for st in (1, 2):
            p.box(panel(st), 90, panel(st) + pw, 532, COL[show_s], w=2, a=a)
            p.text(panel(st) + 12, 97, f"Set {st}", 17, bold=True, a=a)

    def images(p, a=1.0):
        for st in (1, 2):
            for pos in range(4):
                x, y = img_box((show_s, show_d, st, pos))
                p.box(x, y, x + 208, y + 194, a=a)
                p.text(x + 8, y + 6, f"Image {pos + 1}", 14, SOFT, a=a)

    def cells(p, a=1.0, hot=False):
        for img, c, x, y, r, k in rings:
            p.circle(x, y, r, c=COL[show_s] if k else LINE, a=a)
            if hot and (img, c) == big:
                p.circle(x, y, r + 4, c=FG, w=3, a=a)

    grey = np.full((n, 3), 150.0)
    title = (f"{n} EBs, before sorting", "Each dot is one EB. A bigger dot is a bigger EB.")
    p = _Page(*title); dots(p, pile, rad, grey); footer(p, 0); add(p, 4200)
    title = ("1. Sort by strain", "The strain is what we want to compare.")
    move(title, pile, by_strain, strain_names, 1, ca=grey)
    p = _Page(*title); strain_names(p); dots(p, by_strain, rad, colour); footer(p, 1); add(p, 4000)
    title = ("2. Split each strain by imaging day", "EBs imaged on one day share the staining and the microscope settings.")
    move(title, by_strain, by_day, lambda p, t: (day_boxes(p, t), strain_names(p, 1, t)), 2)
    p = _Page(*title); day_boxes(p); strain_names(p, 1, 1); dots(p, by_day, rad, colour); footer(p, 2); add(p, 5000)
    title = (f"Open one day: {show_s}, day {show_d}", f"{len(hi)} EBs. Every other day is sorted the same way.")
    p = _Page(*title); day_boxes(p, 1, (show_s, show_d)); strain_names(p, 1, 1); dots(p, by_day, rad, colour)
    footer(p, 2); add(p, 3600)

    title = ("3. Split the day by set", "A set is a slide, or one area of a slide.")

    def opening(p, t):
        day_boxes(p, 1 - t); strain_names(p, 1 - t, 1); sets(p, t)
        dots(p, by_day[rest], rad[rest], colour[rest], max(0, 1 - 1.7 * t))

    move(title, by_day[hi], P_set, opening, 3, r_hi, r_hi, who=hi)
    p = _Page(*title); sets(p); dots(p, P_set, r_hi, colour[hi]); footer(p, 3); add(p, 4000)
    title = ("4. Split each set by image", "Each box is one image.")
    move(title, P_set, P_img, lambda p, t: (sets(p), images(p, t)), 4, r_hi, r_hi, who=hi)
    p = _Page(*title); sets(p); images(p); dots(p, P_img, r_hi, colour[hi]); footer(p, 4); add(p, 4000)
    title = ("5. Put every EB in the cell it sits in", "Each circle is one cell. Empty circles are cells with no EB.")
    move(title, P_img, P_cell, lambda p, t: (sets(p), images(p), cells(p, t)), 5, r_hi, r_cell, who=hi)
    p = _Page(*title); sets(p); images(p); cells(p); dots(p, P_cell, r_cell, colour[hi]); footer(p, 5); add(p, 4800)
    mine = sorted(per_cell[big], key=lambda i: -area[i])
    title = (f"One cell can hold several EBs. This one has {len(mine)}.",
             f"Circled in white: set {show_set}, image {show_pos + 1}, cell {show_cell}.")
    p = _Page(*title); sets(p); images(p); cells(p, 1, True); dots(p, P_cell, r_cell, colour[hi]); footer(p, 5); add(p, 4200)

    # ---- one cell and its address
    title = (f"These {len(mine)} EBs share one address",
             f"They come from the same cell, so they do not count as {len(mine)} unrelated samples.")
    cx, cy, cr = 235, 315, 195
    start = next(r for r in rings if (r[0], r[1]) == big)
    a = 2 * np.pi * np.arange(len(mine)) / len(mine) - 1.1
    far = np.c_[cx + 112 * np.cos(a), cy + 112 * np.sin(a)]
    near = np.array([in_cell[i] for i in mine])
    r0, r1 = np.array([r_cell[hi.index(i)] for i in mine]), 26 * np.sqrt(area[mine] / area.mean())

    def zoomed(p, t):
        x, y, r = (u + (v - u) * t for u, v in zip(start[2:5], (cx, cy, cr)))
        p.circle(x, y, r, c=COL[show_s], fill=(52, 57, 67), w=2.5)
        dots(p, near + (far - near) * t, r0 + (r1 - r0) * t, colour[mine])

    for i in range(1, 12):
        t = i / 12
        p = _Page(*title); sets(p, 1 - t); images(p, max(0, 1 - 2 * t)); cells(p, max(0, 1 - 2 * t)); zoomed(p, t); add(p, 110)
    address = [("Strain", show_s), ("Imaging day", str(show_d)), ("Set", str(show_set)), ("Image", str(show_pos + 1)),
               ("Cell", str(show_cell)), ("EBs in this cell", str(len(mine)))]
    for k in range(1, len(address) + 1):
        p = _Page(*title); zoomed(p, 1)
        for (x, y), r, i in zip(far, r1, mine):
            p.text(x, y + r + 4, f"{area[i]:.2f} µm²", 14, anchor="ma")
        for j, (name, v) in enumerate(address[:k]):
            x, y = 490 + j * 16, 104 + j * 70
            if j:
                p.line((x - 8, y - 16), (x - 8, y + 26), (x, y + 26), w=2)
            p.box(x, y, x + 340, y + 52, COL[show_s] if j == 5 else LINE, w=2)
            p.text(x + 14, y + 26, name, 16, SOFT, anchor="lm")
            p.text(x + 326, y + 26, v, 18, bold=True, anchor="rm")
        add(p, 900 if k < len(address) else 6000)

    # ---- how one EB's area is built (known exactly, because the data are made up)
    e = ebs[mine[0]]
    parts = [(f"Typical {show_s} EB", f"{e['typical']:.2f} µm²", e["typical"], COL[show_s], "the strain, which is what we test"),
             ("This day", f"× {DAY_SHIFT[show_d]:.2f}", DAY_SHIFT[show_d], (150, 200, 120), f"every EB imaged on day {show_d}"),
             ("This image", f"× {e['f_img']:.2f}", e["f_img"], (225, 130, 180), "every EB in this image"),
             ("This cell", f"× {e['f_cell']:.2f}", e["f_cell"], (90, 200, 180), f"all {len(mine)} EBs in this cell"),
             ("This EB", f"× {e['left']:.2f}", e["left"], (165, 171, 181), "what is left over for this one EB")]
    title = ("Each group shifts its EBs a little", f"Example: the biggest EB in that cell, {e['area']:.2f} µm².")
    top = max(np.cumprod([q[2] for q in parts]))
    scale = 420 / ceil(top)
    for k in range(1, len(parts) + 1):
        p, run = _Page(*title), 1.0
        for v in range(ceil(top) + 1):
            p.line((460 + v * scale, 100), (460 + v * scale, 498), c=(62, 67, 77), w=1)
            p.text(460 + v * scale, 503, str(v), 14, SOFT, anchor="ma")
        p.text(670, 524, "EB area so far (µm²)", 14, SOFT, anchor="ma")
        for j, (name, num, f, c, why) in enumerate(parts[:k]):
            y = 106 + j * 78
            run *= f
            p.text(30, y + 4, name, 18, bold=True)
            p.text(30, y + 30, why, 15, SOFT)
            p.text(445, y + 26, num, 18, c, True, anchor="rm")
            p.d.rectangle([460 * S, (y + 6) * S, (460 + run * scale) * S, (y + 48) * S], fill=c)
            p.text(460 + run * scale + 7, y + 27, f"{run:.2f}", 15, anchor="lm")
        if k == len(parts):
            p.text(30, 548, "A mixed model gives each day, image and cell its own shift like this.", 16)
        add(p, 1500 if k < len(parts) else 7500)

    # ---- the result with and without the grouping, next to the known truth
    title = ("Sorting the EBs changes the answer", "EB size compared with Control. A bar that crosses 1 means no clear difference.")

    def X(v):
        return 150 + (v - 0.6) * 320

    for shown in (1, 2):
        p = _Page(*title)
        for v in (0.75, 1, 1.25, 1.5, 1.75, 2):
            p.line((X(v), 104), (X(v), 418), c=FG if v == 1 else (62, 67, 77), w=2 if v == 1 else 1)
            p.text(X(v), 424, f"{v:g}×", 14, SOFT, anchor="ma")
        for j, s in enumerate(STRAINS[1:]):
            y = 150 + j * 160
            p.text(30, y + 32, s, 20, COL[s], True, anchor="lm")
            p.d.polygon([(X(TRUE[s]) * S + dx * S, (y - 28) * S + dy * S) for dx, dy in ((-8, -8), (8, -8), (0, 5))],
                        fill=(95, 208, 104))
            for m, name in enumerate(["independent", "grouped"][:shown]):
                r, lo, up, pv = FIT[name][s]
                yy = y + 8 + m * 48
                p.line((X(lo), yy), (X(up), yy), c=COL[s], w=4)
                p.circle(X(r), yy, 8, c=COL[s], fill=COL[s] if m else BG, w=3)
                p.text(660, yy, f"{r:.2f}×", 16, bold=True, anchor="lm")
                p.text(735, yy, "p < 0.0001" if pv < 1e-4 else f"p = {pv:.2g}", 16, anchor="lm")
        p.d.polygon([((38 + dx) * S, (470 + dy) * S) for dx, dy in ((-8, -8), (8, -8), (0, 5))], fill=(95, 208, 104))
        p.text(56, 469, "the true size, known because we made the data up", 15, anchor="lm")
        p.circle(38, 500, 8, c=FG, fill=BG, w=3)
        p.text(56, 500, "every EB counted as independent", 15, anchor="lm")
        if shown == 2:
            p.circle(38, 531, 8, fill=FG)
            p.text(56, 531, "mixed model: day, image and cell taken into account", 15, anchor="lm")
            p.text(30, 562, "KO A was imaged mostly on days when everything looked bigger, so it only seemed different.", 16, bold=False)
        add(p, 5000 if shown == 1 else 10000)

    # one palette for all frames, so nothing flickers and no colour is lost
    base = [FG, SOFT, LINE, (150, 150, 150), (62, 67, 77), (52, 57, 67), (95, 208, 104)] + list(COL.values()) + [q[3] for q in parts[1:4]]
    tints = [BG] + [_mix(c, k / 14) for c in base for k in range(1, 15)]
    pal = Image.new("P", (1, 1))
    pal.putpalette([v for c in tints for v in c])
    ims = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=times, loop=0, disposal=1)
    print(out.name, len(ims), "frames", sum(times) / 1000, "s", out.stat().st_size // 1024, "KB", {b: a for a, b in counts})


if __name__ == "__main__":
    fit(made_up_ebs()[0]) if "--fit" in sys.argv else make()
