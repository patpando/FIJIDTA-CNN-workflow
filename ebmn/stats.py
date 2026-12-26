"""Statistics after the hand review: the mixed model (main result) plus the classic tests people know,
and an animation that shows where the numbers come from.

Inputs are the *reviewed* tables (:func:`reviewed_inputs`): an EB counts as Good when the reviewer
said G (or, not reviewed, FIJIDTAcc said G and the MIC check did not object); a re-drawn selection
replaces FIJIDTAcc's area; cells the reviewer excluded are left out and cells they kept stay in even
when flagged. With no review saved this is simply FIJIDTAcc's own table.

Tests, every group against the control (SB210):

* **Mixed model** (:mod:`ebmn.mixed`, needs R): Gamma(log) GLMM with the cell as random effect,
  Dunnett-adjusted. EBs of one cell are not independent, so this is the result to report.
* **Welch t-test** and **Mann-Whitney U**, each two ways: every EB as a point (treats EBs as
  independent, so p is too small when one cell has many EBs) and one value per cell (the mean of its
  EBs; honest about clustering, fewer points). Holm correction across the strains within each row type.
* **EBs per cell**: the same t-test and Mann-Whitney U on the count per cell (cells with no EB count).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TESTS = ("Welch t-test", "Mann-Whitney U")
# Okabe-Ito, colorblind-friendly
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
UNITS = {"Area": "Area (µm²)", "Mean": "Mean intensity (a.u.)", "EBs": "EBs per cell"}


# ---------------------------------------------------------------------- reviewed inputs
def reviewed_inputs(ws) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(results, cells)`` shaped like ``ws.all_results()`` / ``ws.all_cells()`` but with the review
    applied: ``Quality`` = reviewed call, ``Area`` / ``Mean`` = re-measured values where the selection
    was fixed, cell ``flag`` cleared for cells kept and set for cells excluded, ``ebs_good`` = good EBs by
    the reviewed calls. The original columns are kept as ``FIJIDTAcc Quality`` / ``FIJIDTAcc Area``."""
    from .review import Review

    rv = Review(ws)
    res = ws.collect_results()
    if len(res):
        res = rv.with_reviews(res)
        if "FIJIDTAcc Quality" not in res:
            res["FIJIDTAcc Quality"] = res["Quality"]
        res["FIJIDTAcc Area"] = res.get("Area")
        res["Quality"] = res["Reviewed Quality"]
        res["Area"] = res["Final Area"]
        if "Mean" in res:
            m = pd.to_numeric(res["Reviewed Mean"], errors="coerce")
            res["Mean"] = m.where(m.notna(), pd.to_numeric(res["Mean"], errors="coerce"))
    cells = rv.reviewed_cells(res)
    if len(cells):
        cells = cells.copy()
        cells["flag"] = np.where(cells["counted"].astype(bool), "",
                                 np.where(cells["Keep review"].astype(str) == "exclude", "excluded in review",
                                          cells["flag"].fillna("").astype(str)))
        rev = pd.to_numeric(cells["ebs_good_reviewed"], errors="coerce")
        cells["ebs_good"] = rev.where(rev.notna(), pd.to_numeric(cells.get("ebs_good"), errors="coerce"))
    else:
        cells = ws.all_cells()
    return res, cells


# ---------------------------------------------------------------------- classic tests
def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.where(~np.isnan(p))[0]
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def _test(name, a, b):
    from scipy.stats import mannwhitneyu, ttest_ind

    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return math.nan, math.nan
    if name == "Welch t-test":
        r = ttest_ind(a, b, equal_var=False)
    else:
        r = mannwhitneyu(a, b, alternative="two-sided")
    return float(r.statistic), float(r.pvalue)


def classic_tests(values: pd.DataFrame, control: str, value: str = "value", group: str = "group",
                  unit: str = "EB", measure: str = "Area") -> pd.DataFrame:
    """Each group vs ``control`` with each test in :data:`TESTS`; Holm across groups per test.
    Columns: measure, unit (what one point is), test, group, control, n, n_control, median, median_control,
    mean, mean_control, statistic, p, p_holm."""
    v = values.dropna(subset=[value])
    ctrl = v.loc[v[group] == control, value].astype(float)
    others = [g for g in pd.unique(v[group]) if g != control]
    rows = []
    for test in TESTS:
        block = []
        for g in others:
            x = v.loc[v[group] == g, value].astype(float)
            stat, p = _test(test, x, ctrl)
            block.append({"measure": measure, "unit": unit, "test": test, "group": g, "control": control,
                          "n": len(x), "n_control": len(ctrl), "median": x.median(), "median_control": ctrl.median(),
                          "mean": x.mean(), "mean_control": ctrl.mean(), "statistic": stat, "p": p})
        for r, ph in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = ph
        rows += block
    return pd.DataFrame(rows)


def cell_means(ebs: pd.DataFrame, value: str = "value") -> pd.DataFrame:
    """One row per cell (``cell_id``): the mean of its EBs."""
    return ebs.groupby(["group", "cell_id"], as_index=False)[value].mean()


# ---------------------------------------------------------------------- animation
def _ease(t):
    return 1 - (1 - t) ** 3


def animate(values: pd.DataFrame, path: str | Path, groups: list[str] | None = None, value: str = "value",
            group: str = "group", ylabel: str = "Area (µm²)", title: str = "",
            pvalues: dict | None = None, max_dots: int = 400, seed: int = 0, frames: int = 36,
            fps: int = 12, integer: bool = False) -> Path:
    """GIF: the dots (one per EB or cell) start sorted into one bin per strain, then drop to their
    value in a strip plot; the median and quartile box and the p-values appear at the end. ``pvalues``
    = {group: text shown above it}. Groups with more than ``max_dots`` points show a random
    ``max_dots`` of them (said in the caption); the box and stats always use all of them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = np.random.default_rng(seed)
    v = values.dropna(subset=[value])
    groups = groups or list(pd.unique(v[group]))
    data = {g: v.loc[v[group] == g, value].astype(float).to_numpy() for g in groups}
    shown, thinned = {}, False
    for g, a in data.items():
        if len(a) > max_dots:
            a = rng.choice(a, max_dots, replace=False)
            thinned = True
        shown[g] = a
    allv = np.concatenate([a for a in data.values() if len(a)]) if any(len(a) for a in data.values()) else np.array([1.0])
    top = float(np.nanpercentile(allv, 99.5)) * 1.08 or 1.0
    ymin = 0.0
    bin_lo, bin_hi = top * 1.18, top * 1.62
    # start: a tidy grid inside each bin; end: jittered strip at the value
    starts, ends, colors = [], [], []
    for i, g in enumerate(groups):
        a = shown[g]
        n = len(a)
        if not n:
            continue
        cols = max(1, int(math.ceil(math.sqrt(n * 1.6))))
        rows = int(math.ceil(n / cols))
        k = np.arange(n)
        sx = i + (k % cols - (cols - 1) / 2) * (0.7 / max(cols, 1))
        sy = bin_lo + (bin_hi - bin_lo) * (0.12 + 0.76 * ((k // cols) + 0.5) / max(rows, 1))
        jit = 0.28 if integer else 0.2
        ex = i + rng.uniform(-jit, jit, n)
        ey = np.minimum(a, top) + (rng.uniform(-0.18, 0.18, n) if integer else 0)
        starts.append(np.c_[sx, sy])
        ends.append(np.c_[ex, ey])
        colors += [PALETTE[i % len(PALETTE)]] * n
    S = np.vstack(starts) if starts else np.zeros((0, 2))
    E = np.vstack(ends) if ends else np.zeros((0, 2))
    # each dot leaves its bin a little after the one before, per group
    delay = rng.uniform(0, 0.45, len(S))

    # one still frame at each end (shown longer), the fall, then the box fading in
    hold_start, fall, show_box = 1, frames, 6
    total = hold_start + fall + show_box
    imgs = []
    for f in range(total):
        fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(groups), 4.6), dpi=90)
        t = np.clip((f - hold_start) / fall, 0, 1)
        tt = np.clip((t - delay) / 0.55, 0, 1)
        e = _ease(tt)[:, None]
        P = S + (E - S) * e
        for i, g in enumerate(groups):
            ax.add_patch(plt.Rectangle((i - 0.42, bin_lo), 0.84, bin_hi - bin_lo, fill=False, lw=1.2,
                                       ec=PALETTE[i % len(PALETTE)], alpha=0.9))
            ax.text(i, bin_hi + top * 0.03, f"{g}\nn = {len(data[g])}", ha="center", va="bottom", fontsize=9)
        ax.scatter(P[:, 0], P[:, 1], s=9 if len(S) > 300 else 16, c=colors, alpha=0.75, lw=0)
        if f >= hold_start + fall:
            a_box = min(1.0, (f - hold_start - fall + 1) / show_box)
            for i, g in enumerate(groups):
                a = data[g]
                if not len(a):
                    continue
                q1, med, q3 = np.percentile(a, [25, 50, 75])
                ax.add_patch(plt.Rectangle((i - 0.3, q1), 0.6, max(q3 - q1, 1e-9), fill=False, lw=1.5,
                                           ec="black", alpha=a_box))
                ax.plot([i - 0.34, i + 0.34], [med, med], color="black", lw=2.5, alpha=a_box)
                if pvalues and g in pvalues:
                    ax.text(i, top * 1.0, pvalues[g], ha="center", va="top", fontsize=7.5, alpha=a_box,
                            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9 * a_box))
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(ymin, bin_hi + top * 0.22)
        ax.set_xticks(range(len(groups)), groups)
        ticks = [y for y in ax.get_yticks() if ymin <= y <= top]
        ax.set_yticks(ticks)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(top * 1.09, color="0.85", lw=0.8)
        ax.set_title(title, fontsize=10)
        cap = "line = median, box = middle half (25-75%)"
        if pvalues:
            cap += "; t-test, MWU " + ("on counts per cell" if integer else "on cell means") + " (Holm)"
        if thinned:
            cap += f"; {max_dots} random dots shown per strain, stats use all"
        fig.text(0.5, 0.01, cap, ha="center", fontsize=7, color="0.35")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for im in imgs]
    durations = [1000 // fps] * len(pal)
    durations[0], durations[-1] = 1200, 4000
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    return path


# ---------------------------------------------------------------------- still graphs
def _save(fig, stem: Path, formats=("png", "svg")) -> list[Path]:
    out = []
    for fmt in formats:
        f = stem.with_suffix(f".{fmt}")
        fig.savefig(f, dpi=300, bbox_inches="tight")
        out.append(f)
    return out


def strip_plot(values: pd.DataFrame, stem: str | Path, groups: list[str] | None = None, value: str = "value",
               group: str = "group", ylabel: str = "Area (µm²)", title: str = "", pvalues: dict | None = None,
               seed: int = 0, integer: bool = False, formats=("png", "svg")) -> list[Path]:
    """The animation's last frame as a still graph for papers: every point, median line, 25-75% box,
    n per strain and the p-value text. Saved as ``stem.png`` (300 dpi) and ``stem.svg`` (editable)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    v = values.dropna(subset=[value])
    groups = groups or list(pd.unique(v[group]))
    fig, ax = plt.subplots(figsize=(1.6 + 1.8 * len(groups), 4.2))
    top = 0.0
    for i, g in enumerate(groups):
        a = v.loc[v[group] == g, value].astype(float).to_numpy()
        if not len(a):
            continue
        top = max(top, float(a.max()))
        jit = 0.28 if integer else 0.2
        ax.scatter(i + rng.uniform(-jit, jit, len(a)), a + (rng.uniform(-0.18, 0.18, len(a)) if integer else 0),
                   s=10 if len(a) > 300 else 16, color=PALETTE[i % len(PALETTE)], alpha=0.7, lw=0)
        q1, med, q3 = np.percentile(a, [25, 50, 75])
        ax.add_patch(plt.Rectangle((i - 0.3, q1), 0.6, max(q3 - q1, 1e-9), fill=False, lw=1.5, ec="black"))
        ax.plot([i - 0.34, i + 0.34], [med, med], color="black", lw=2.5)
    for i, g in enumerate(groups):
        if pvalues and g in pvalues:
            ax.text(i, top * 1.04, pvalues[g], ha="center", va="bottom", fontsize=7.5)
    n = {g: int((v[group] == g).sum()) for g in groups}
    ax.set_xticks(range(len(groups)), [f"{g}\nn = {n[g]}" for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, top * 1.3 if top else 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    note = "line = median, box = middle half (25-75%)"
    if pvalues:
        note += ("; p vs control: mixed model (Dunnett), t-test and MWU " +
                 ("on counts per cell" if integer else "on cell means") + " (Holm)")
    fig.text(0.5, -0.02, note, ha="center", fontsize=7, color="0.35")
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    out = _save(fig, Path(stem), formats)
    plt.close(fig)
    return out


def histogram(values: pd.DataFrame, stem: str | Path, groups: list[str] | None = None, value: str = "value",
              group: str = "group", xlabel: str = "Area (µm²)", title: str = "", integer: bool = False,
              density: bool = True, formats=("png", "svg")) -> list[Path]:
    """One histogram per strain, stacked with the same bins and x axis (shape of the distribution: the
    long right tail is why the mixed model uses a Gamma family). Y = share of that strain's points, so
    strains with different n compare; dashed line = median."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = values.dropna(subset=[value])
    groups = groups or list(pd.unique(v[group]))
    allv = v[value].astype(float).to_numpy()
    if integer:
        bins = np.arange(-0.5, (allv.max() if len(allv) else 0) + 1.5, 1)
    else:
        hi = float(np.nanpercentile(allv, 99.5)) if len(allv) else 1.0
        bins = np.linspace(0, hi, 31)
    fig, axes = plt.subplots(len(groups), 1, figsize=(5.5, 1.1 + 1.25 * len(groups)), sharex=True, squeeze=False)
    for i, (g, ax) in enumerate(zip(groups, axes[:, 0])):
        a = v.loc[v[group] == g, value].astype(float).to_numpy()
        a = np.clip(a, bins[0], bins[-1])
        w = np.full(len(a), 100.0 / len(a)) if (density and len(a)) else None
        ax.hist(a, bins=bins, weights=w, color=PALETTE[i % len(PALETTE)], alpha=0.85, ec="white", lw=0.4)
        if len(a):
            ax.axvline(np.median(a), color="black", ls="--", lw=1)
        ax.text(0.98, 0.85, f"{g} (n = {len(a)})", transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        ax.set_ylabel("% of " + ("cells" if integer else "EBs"), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel(xlabel + ("" if integer else " (top 0.5% shown in the last bin)"))
    axes[0, 0].set_title(title, fontsize=10)
    fig.tight_layout()
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    out = _save(fig, Path(stem), formats)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------- everything at once
@dataclass
class StatsResult:
    folder: Path
    control: str
    measure: str
    classic: pd.DataFrame
    summary: pd.DataFrame
    gifs: dict = field(default_factory=dict)
    graphs: list = field(default_factory=list)
    mixed: object | None = None
    mixed_error: str = ""
    info: dict = field(default_factory=dict)

    @property
    def report_md(self) -> Path:
        return self.folder / "report.md"


def _fmt_p(p) -> str:
    return "n/a" if p is None or pd.isna(p) else ("< 0.0001" if p < 1e-4 else f"{p:.4f}")


def _label(r: StatsResult, g: str, unit: str) -> str:
    c = r.classic
    lines = []
    if r.mixed is not None:
        t = r.mixed.table()
        col = "p_dunnett" if unit != "cell count" else "p_dunnett_per_cell"
        row = t[t["group"] == g]
        if len(row) and col in row and pd.notna(row[col].iloc[0]):
            lines.append(f"mixed model p = {_fmt_p(row[col].iloc[0])}")
    first = "cell count" if unit == "cell count" else "cell mean"
    per = ""
    for test, short in (("Welch t-test", "t-test"), ("Mann-Whitney U", "MWU")):
        x = c[(c["group"] == g) & (c["test"] == test) & (c["unit"] == first)]
        if len(x):
            lines.append(f"{short}{per} p = {_fmt_p(x['p_holm'].iloc[0])}")
    return "\n".join(lines)


def save_graphs(res: StatsResult, dst: str | Path) -> list[Path]:
    """Copy every graph (PNG, SVG) and animation (GIF) of ``res`` to the folder ``dst``."""
    import shutil

    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    return [Path(shutil.copy(f, dst / Path(f).name)) for f in [*res.graphs, *res.gifs.values()]]


def run_all(ws, groups, paths: list[str], control: str | None = None, measure: str = "Area",
            random: str = "cell", folder: str | Path | None = None, mixed: bool = True,
            reviewed: bool = True, data: str = "raw", animation: bool = True, **mixed_kw) -> StatsResult:
    """Reviewed tables -> classic tests (``classic_tests.csv``), the mixed model (if R is there),
    the animations (``<measure>.gif``, ``ebs_per_cell.gif``) and ``report.md`` in ``folder``
    (default ``results/stats/<measure>``)."""
    from . import mixed as mx
    from .groups import compare, compare_cells

    control = control or paths[0]
    folder = Path(folder or ws.results_dir / "stats" / f"{measure}_{data}")
    folder.mkdir(parents=True, exist_ok=True)
    results, cells = reviewed_inputs(ws) if reviewed else (ws.all_results(), ws.all_cells())
    summary, ebs = compare(results, groups, paths, data=data, good_only=True, measure=measure)
    if not len(ebs):
        raise ValueError("no Good EBs in these groups")
    ebs = ebs.copy()
    ebs["cell"] = mx.cells_of_points(ebs, mx.workspace_labels(ws))
    names = {p: p.split("/")[-1] if p.count("/") else p for p in paths}
    ctrl_name = names.get(control, control)

    # per EB: every Good EB; per cell: EBs that sit in a cell, mean per cell
    per_eb = pd.DataFrame({"group": ebs["group"].map(names).fillna(ebs["group"]),
                           "value": pd.to_numeric(ebs[measure], errors="coerce")})
    tab, info = mx.eb_table(ebs.assign(group=per_eb["group"]), measure)
    frames = [classic_tests(per_eb, ctrl_name, unit="EB", measure=measure)]
    if len(tab):
        frames.append(classic_tests(cell_means(tab), ctrl_name, unit="cell mean", measure=measure))
    ct = pd.DataFrame()
    if len(cells):
        _, cl = compare_cells(cells, groups, paths, count="ebs_good")
        if len(cl):
            ct = pd.DataFrame({"group": cl["group"].map(names).fillna(cl["group"]),
                               "value": pd.to_numeric(cl["EBs"], errors="coerce")})
            frames.append(classic_tests(ct, ctrl_name, unit="cell count", measure="EBs per cell"))
    classic = pd.concat(frames, ignore_index=True)
    classic.to_csv(folder / "classic_tests.csv", index=False)
    res = StatsResult(folder=folder, control=ctrl_name, measure=measure, classic=classic, summary=summary,
                      info={**info, "cells": len(ct)})

    if mixed:
        try:
            res.mixed = mx.from_workspace(ws, groups, paths, control=control, data=data, measure=measure,
                                          random=random, folder=folder / "mixed_model", reviewed=reviewed,
                                          **mixed_kw)
        except Exception as e:  # noqa: BLE001 - classic tests still stand; the reason goes in the report
            res.mixed_error = str(e)

    order = [names.get(p, p) for p in paths]
    ylab = UNITS.get(measure, measure)
    lab_eb = {g: _label(res, g, "EB") for g in order if g != ctrl_name}
    lab_c = {g: _label(res, g, "cell count") for g in order if g != ctrl_name}
    gdir = folder / "graphs"
    res.graphs += strip_plot(per_eb, gdir / f"{measure}_by_strain", order, ylabel=ylab,
                             title=f"Good EBs: {measure} (vs {ctrl_name})", pvalues=lab_eb)
    res.graphs += histogram(per_eb, gdir / f"{measure}_histogram", order, xlabel=ylab,
                            title=f"Good EBs: {measure} by strain")
    if len(ct):
        res.graphs += strip_plot(ct, gdir / "ebs_per_cell_by_strain", order, ylabel="EBs per cell",
                                 title=f"EBs per cell (vs {ctrl_name})", pvalues=lab_c, integer=True)
        res.graphs += histogram(ct, gdir / "ebs_per_cell_histogram", order, xlabel="EBs per cell",
                                title="EBs per cell by strain", integer=True)
    if animation:
        lab = {g: _label(res, g, "EB") for g in order if g != ctrl_name}
        res.gifs["EB"] = animate(per_eb, folder / f"{measure}.gif", order, ylabel=UNITS.get(measure, measure),
                                 title=f"Good EBs: {measure} by strain (vs {ctrl_name})", pvalues=lab)
        if len(ct):
            lab = {g: _label(res, g, "cell count") for g in order if g != ctrl_name}
            res.gifs["cells"] = animate(ct, folder / "ebs_per_cell.gif", order, ylabel="EBs per cell",
                                        title=f"EBs per cell by strain (vs {ctrl_name})", pvalues=lab,
                                        integer=True)
    res.report_md.write_text(report(res))
    return res


def report(r: StatsResult) -> str:
    out = [f"# Statistics: {r.measure}, every strain vs {r.control}", ""]
    if r.mixed is not None:
        out += ["## Mixed model (main result)", "",
                f"Gamma(log) GLMM, random effect: {r.mixed.random}; Dunnett-adjusted vs {r.control}. "
                f"Full output: `mixed_model/report.md`.", "",
                "| strain | ratio of means vs control | 95% CI | p (Dunnett) | p EBs per cell |",
                "|---|---|---|---|---|"]
        for _, x in r.mixed.table().iterrows():
            if x["group"] == r.control:
                continue
            out.append(f"| {x['group']} | {x['ratio']:.3g} | {x['lower']:.3g} - {x['upper']:.3g} | "
                       f"{_fmt_p(x['p_dunnett'])} | {_fmt_p(x.get('p_dunnett_per_cell'))} |")
        out.append("")
    else:
        out += ["## Mixed model", "", f"Not run: {r.mixed_error or 'switched off'}", ""]
    out += ["## Classic tests", "",
            "Holm-adjusted across strains within each row type. *EB* rows treat every EB as independent "
            "(p too small when cells hold several EBs); *cell mean* rows use one value per cell.", "",
            "| measure | one point = | test | strain | n | n control | median | median control | p | p (Holm) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in r.classic.iterrows():
        out.append(f"| {x['measure']} | {x['unit']} | {x['test']} | {x['group']} | {x['n']} | {x['n_control']} | "
                   f"{x['median']:.3g} | {x['median_control']:.3g} | {_fmt_p(x['p'])} | {_fmt_p(x['p_holm'])} |")
    i = r.info
    out += ["", "## What went in", "",
            f"- Good EBs (reviewed calls): {i.get('EBs', 0)}; in a cell: {i.get('used', 0)}; "
            f"no cells outlined in their image: {i.get('no_cells_outlined', 0)}; outside every cell: {i.get('in_no_cell', 0)}.",
            f"- Cells counted for EBs per cell: {i.get('cells', 0)} (flagged cells out unless kept in review).",
            "", "Graphs (300 dpi PNG + editable SVG) are in `graphs/`: strip plots with p-values and histograms "
            "per strain. Animations: the `.gif` files.",
            "", "Methods: see docs/METHODS.md in the ebmn repository.", ""]
    return "\n".join(out)
