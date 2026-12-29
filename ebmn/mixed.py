"""Mixed-effects statistics: EBs of one cell are not independent, and many strains tested against one
control need a multiple-comparison correction.

EB measure (``Area``, ``Mean``, ...): Gamma GLMM with log link, ``value ~ group + (1 | cell)``, then
Dunnett comparisons of every group with the control (``emmeans(model, trt.vs.ctrl ~ group)``), as
ratios of means. Optional random-effect structures add the image, and the imaging date (``batch``).
EBs per cell (cells with none count too): negative binomial GLMM with the image as random effect.

The models run in R (glmmTMB + emmeans; Python has no Gamma GLMM), through ``mixed_model.R`` next to
this file. Everything else (building the tables, finding the cell of each EB, reading old result
spreadsheets, the report) is here. Cell numbers restart in every image, so a cell is identified by
``image_id:cell``. EBs in no cell are left out and counted.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

R_SCRIPT = Path(__file__).with_name("mixed_model.R")
RANDOM = {
    "cell": "(1 | cell)",
    "image_cell": "(1 | image) + (1 | cell)",
    "batch_cell": "(1 | date) + (1 | cell)",
    "batch_image_cell": "(1 | date) + (1 | image) + (1 | cell)",
}
RANDOM_LABELS = {
    "cell": "cell (as the reviewer suggested)",
    "image_cell": "image and cell",
    "batch_cell": "imaging date and cell",
    "batch_image_cell": "imaging date, image and cell",
}
INSTALL_HELP = ('Install R (https://cran.r-project.org), then in R run: install.packages(c("glmmTMB", "emmeans")). '
                "If Rscript is not on the PATH, set stats: rscript: in the config or the EBMN_RSCRIPT variable.")


class RNotAvailable(RuntimeError):
    pass


def find_rscript(cfg: dict | None = None) -> str | None:
    """Rscript from ``EBMN_RSCRIPT``, ``stats: rscript:`` in the config, the PATH, or a standard
    Windows / macOS install."""
    for c in (os.environ.get("EBMN_RSCRIPT"), ((cfg or {}).get("stats") or {}).get("rscript")):
        if c and Path(c).exists():
            return str(c)
    w = shutil.which("Rscript")
    if w:
        return w
    pats = [os.path.join(os.environ.get(v, ""), "R", "R-*", "bin", "Rscript.exe")
            for v in ("ProgramFiles", "ProgramW6432") if os.environ.get(v)]
    pats.append("/Library/Frameworks/R.framework/Resources/bin/Rscript")
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[-1]
    return None


# ---------------------------------------------------------------------- building the tables
def image_key(label: str) -> str:
    """A FIJIDTAcc ``Label`` (premarked copy's file stem) -> the image it came from: no extension, no
    trailing ``_marked`` / ``-marked``."""
    s = Path(str(label)).name
    s = re.sub(r"\.(ome\.)?(tiff?|zarr)$", "", s, flags=re.I)
    return re.sub(r"[_-]marked$", "", s, flags=re.I)


def match_images(labels, image_ids) -> dict[str, str | None]:
    """Each label -> the workspace image id it belongs to (same name with or without ``_marked``, or the
    file name part of an id in a subfolder), or None."""
    by_key: dict[str, str] = {}
    for iid in image_ids:
        for k in {image_key(iid), image_key(str(iid).split("__")[-1])}:
            by_key.setdefault(k, iid)
    return {lab: by_key.get(image_key(lab)) for lab in dict.fromkeys(labels)}


DATE_PATTERN = r"(?:^|__)(\d{8})"
DATES_FILE = "dates.csv"


def fixed_dates(root: str | Path) -> dict[str, str]:
    """Imaging dates corrected by hand: ``dates.csv`` in the workspace (columns ``image`` and ``date``, more
    are ignored), for images whose file name has a typo. {image name: date}, for :func:`batch_of`."""
    f = Path(root) / DATES_FILE
    if not f.exists():
        return {}
    t = pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"image", "date"} <= set(t.columns):
        raise ValueError(f"{f}: needs the columns image and date")
    out = {}
    for image, date in zip(t["image"].str.strip(), t["date"].str.strip()):
        if not image and not date:
            continue
        if not re.fullmatch(r"\d{4}([-/.]?)\d{2}\1\d{2}", date) or not image:
            raise ValueError(f"{f}: {image or '(no image)'} has the date {date!r}, write it as 20210819")
        out[_file_key(image)] = re.sub(r"\D", "", date)
    return out


def _file_key(name: str) -> str:
    return image_key(str(name).rsplit("__", 1)[-1]).casefold()


def batch_of(name: str, pattern: str | None = DATE_PATTERN, fixed: dict[str, str] | None = None) -> str:
    """Imaging date (or any batch) of an image: from ``fixed`` (:func:`fixed_dates`) if it is there, else the
    ( ) of ``pattern`` in its name; '' if none. The last match counts, so the date of the file goes before
    that of its folder: a folder can cover two days (``20210719-20210720 (...)__20210720_N2KO_set1``)."""
    if not pattern:
        return ""
    if fixed and (day := fixed.get(_file_key(name))):
        return day
    found = [m.group(1) for m in re.finditer(pattern, str(name))]
    return found[-1] if found else ""


def group_of(name: str, pattern: str) -> str | None:
    """Group (strain) from the image name: the first ( ) of ``pattern``, e.g. ``^[^_]+_([^_]+)`` gives
    N2KO for 20210420_N2KO_set1_pos_1_marked."""
    m = re.search(pattern, image_key(name))
    return m.group(1) if m and m.groups() else None


def cells_of_points(ebs: pd.DataFrame, labels_for, x: str = "User X", y: str = "User Y",
                    image_col: str = "image_id") -> pd.Series:
    """The cell (number in its image; 0 = in no cell, NA = image has no cells) of every EB, looked up at
    its mark (``User X`` / ``User Y``, ImageJ pixels). ``labels_for(image_id)`` gives the cell label image
    or None."""
    from .cells import _pixel

    out = pd.Series(pd.NA, index=ebs.index, dtype="Int64")
    for iid, t in ebs.groupby(image_col, sort=False):
        lab = labels_for(iid)
        if lab is None or not len(t):
            continue
        yi, xi = _pixel(t[x], t[y], lab.shape)
        out.loc[t.index] = lab[yi, xi].astype(int)
    return out


def workspace_labels(ws):
    """``labels_for`` reading ``<workspace>/images/<image id>/cells.tif`` (cached)."""
    import tifffile

    from .cells import fill_holes

    cache: dict = {}

    def get(iid):
        if iid not in cache:
            f = ws.root / "images" / str(iid) / "cells.tif"
            cache[iid] = fill_holes(tifffile.imread(f)) if f.exists() else None
        return cache[iid]

    return get


def eb_table(ebs: pd.DataFrame, measure: str = "Area", cell_col: str = "cell", group_col: str = "group",
             image_col: str = "image_id", batch_pattern: str | None = DATE_PATTERN,
             dates: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """The table the model needs: ``group, image_id, cell_id, value, batch``; and counts of what was left
    out (EBs in no cell, in images without cells, without a value). ``dates``: :func:`fixed_dates`."""
    t = ebs.copy()
    v = pd.to_numeric(t[measure], errors="coerce") if measure in t else pd.Series(np.nan, index=t.index)
    cell = pd.to_numeric(t[cell_col], errors="coerce") if cell_col in t else pd.Series(np.nan, index=t.index)
    info = {"EBs": len(t), "no_cells_outlined": int(cell.isna().sum()), "in_no_cell": int((cell == 0).sum()),
            "no_value": int((~(v > 0)).sum())}
    keep = cell.notna() & (cell > 0) & (v > 0)
    t = t[keep]
    out = pd.DataFrame({
        "group": t[group_col].astype(str).values,
        "image_id": t[image_col].astype(str).values,
        "cell_id": (t[image_col].astype(str) + ":" + cell[keep].astype(int).astype(str)).values,
        "value": v[keep].astype(float).values,
        "batch": [batch_of(i, batch_pattern, dates) for i in t[image_col].astype(str)],
    })
    info["used"] = len(out)
    return out, info


def cell_count_table(cells: pd.DataFrame, group_col: str = "group", count: str = "EBs",
                     batch_pattern: str | None = DATE_PATTERN, dates: dict[str, str] | None = None) -> pd.DataFrame:
    """EBs per cell for the count model: ``group, image_id, EBs, batch`` (flagged cells already out)."""
    if cells is None or not len(cells):
        return pd.DataFrame(columns=["group", "image_id", "EBs", "batch"])
    c = cells[pd.to_numeric(cells[count], errors="coerce").notna()]
    return pd.DataFrame({"group": c[group_col].astype(str).values, "image_id": c["image_id"].astype(str).values,
                         "EBs": pd.to_numeric(c[count]).astype(int).values,
                         "batch": [batch_of(i, batch_pattern, dates) for i in c["image_id"].astype(str)]})


# ---------------------------------------------------------------------- old result spreadsheets
def read_results_table(path: str | Path, sheet=0) -> pd.DataFrame:
    """A FIJIDTAcc results table from a CSV or Excel file, also one with notes, sums or plots above it:
    the header is the first row that has ``Label``, ``Mark`` and ``Quality``; rows run until ``Label`` is
    empty. Unnamed columns are dropped."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    else:
        raw = pd.read_csv(path, header=None, dtype=object, skip_blank_lines=False)
    need = {"label", "mark", "quality"}
    for i in range(len(raw)):
        names = [str(v).strip() for v in raw.iloc[i].tolist()]
        if need <= {n.lower() for n in names}:
            break
    else:
        raise ValueError(f"{path.name}: no header row with Label, Mark and Quality")
    body = raw.iloc[i + 1:].copy()
    body.columns = names
    body = body.loc[:, [bool(n) and n.lower() != "nan" for n in names]]
    body = body.loc[:, ~body.columns.duplicated()]
    lab = next(c for c in body.columns if c.lower() == "label")
    filled = body[lab].notna() & (body[lab].astype(str).str.strip() != "")
    end = np.argmin(filled.values) if not filled.all() else len(body)
    body = body.iloc[:end]
    body = body.rename(columns={c: c.title() if c.lower() in need else c for c in body.columns})
    for c in body.columns:
        if c not in ("Label", "Quality", "MIC check"):
            conv = pd.to_numeric(body[c], errors="coerce")
            if conv.notna().sum() >= body[c].notna().sum() * 0.9:
                body[c] = conv
    body["Label"] = body["Label"].astype(str).str.strip()
    body["Quality"] = body["Quality"].astype(str).str.strip()
    return body.reset_index(drop=True)


# ---------------------------------------------------------------------- running the model
def _unwrap(side: str) -> str:
    side = side.strip()
    return side[1:-1] if side.startswith("(") and side.endswith(")") else side


def clean_contrast(contrast, groups=(), control: str | None = None) -> str:
    """``"(Twi2-6,8KO) / SB210"`` -> ``"Twi2-6,8KO / SB210"``. emmeans puts a level in parentheses
    when its name has "-", ",", spaces or other non-name characters; the known group names are matched
    first so a name with " / " in it still comes out whole."""
    c = str(contrast).strip()
    names = [str(g) for g in groups]
    ctrls = [str(control)] if control is not None else names
    for g in names:
        for k in ctrls:
            for a in (g, f"({g})"):
                for b in (k, f"({k})"):
                    if c == f"{a} / {b}":
                        return f"{g} / {k}"
    parts = c.split(" / ")
    return " / ".join(_unwrap(x) for x in parts) if len(parts) == 2 else c



@dataclass
class MixedResult:
    folder: Path
    control: str
    measure: str
    random: str
    dunnett: pd.DataFrame
    group_means: pd.DataFrame
    models: pd.DataFrame
    dunnett_all: pd.DataFrame
    diagnostics: pd.DataFrame
    random_effects: pd.DataFrame
    cells_dunnett: pd.DataFrame | None = None
    cells_means: pd.DataFrame | None = None
    cells_models: pd.DataFrame | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        groups = [str(g) for g in self.group_means["group"]] if self.group_means is not None else []
        for name in ("dunnett", "dunnett_all", "cells_dunnett"):
            d = getattr(self, name)
            if d is not None and "contrast" in d:
                d = d.copy()
                d["contrast"] = [clean_contrast(c, groups, self.control) for c in d["contrast"]]
                setattr(self, name, d)

    @property
    def diagnostics_png(self) -> Path:
        return self.folder / "diagnostics.png"

    @property
    def report_md(self) -> Path:
        return self.folder / "report.md"

    def table(self) -> pd.DataFrame:
        """One row per group for the app: model mean, ratio to control, Dunnett p (and per cell)."""
        g = self.group_means.rename(columns={"response": "model_mean"})
        rows = []
        for _, r in g.iterrows():
            row = {"group": r["group"], "EBs": r.get("EBs"), "cells": r.get("cells"), "images": r.get("images"),
                   "model_mean": r["model_mean"], "ratio": np.nan, "lower": np.nan, "upper": np.nan, "p_dunnett": np.nan}
            d = self.dunnett[self.dunnett["contrast"].astype(str).str.startswith(f"{r['group']} / ")]
            if len(d):
                row.update(ratio=d["ratio"].iloc[0], lower=d["lower"].iloc[0], upper=d["upper"].iloc[0],
                           p_dunnett=d["p.value"].iloc[0])
            if self.cells_dunnett is not None:
                cm = self.cells_means[self.cells_means["group"] == r["group"]] if self.cells_means is not None else []
                if len(cm):
                    row["EBs_per_cell_model"] = cm["EBs_per_cell"].iloc[0]
                c = self.cells_dunnett[self.cells_dunnett["contrast"].astype(str).str.startswith(f"{r['group']} / ")]
                row["p_dunnett_per_cell"] = c["p.value"].iloc[0] if len(c) else np.nan
            rows.append(row)
        return pd.DataFrame(rows)


def _read(folder: Path, name: str) -> pd.DataFrame | None:
    f = folder / name
    return pd.read_csv(f) if f.exists() else None


def run(ebs: pd.DataFrame, control: str, folder: str | Path, cells: pd.DataFrame | None = None,
        random: str = "cell", measure: str = "Area", nsim: int = 500, seed: int = 1,
        rscript: str | None = None, cfg: dict | None = None, info: dict | None = None,
        timeout: float = 1800) -> MixedResult:
    """Fit the models in R. ``ebs`` from :func:`eb_table`, ``cells`` from :func:`cell_count_table`.
    Writes inputs, every output table, ``diagnostics.png`` and ``report.md`` in ``folder``."""
    if random not in RANDOM:
        raise ValueError(f"random must be one of {list(RANDOM)}")
    if control not in set(ebs["group"]):
        raise ValueError(f"control group {control!r} has no EBs with a cell (groups: {sorted(set(ebs['group']))})")
    if ebs["group"].nunique() < 2:
        raise ValueError("need at least two groups")
    if random.startswith("batch") and ebs["batch"].replace("", np.nan).nunique() < 2:
        raise ValueError("no imaging dates found in the image names (or only one): pick another random effect")
    rs = rscript or find_rscript(cfg)
    if not rs:
        raise RNotAvailable("R was not found. " + INSTALL_HELP)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.csv"):
        f.unlink()
    ebs.to_csv(folder / "ebs.csv", index=False)
    if cells is not None and len(cells) and control in set(cells["group"]) and cells["group"].nunique() > 1:
        cells.to_csv(folder / "cells.csv", index=False)
    (folder / "settings.txt").write_text(f"control={control}\nrandom={random}\nnsim={int(nsim)}\nseed={int(seed)}\n")
    p = subprocess.run([rs, "--vanilla", str(R_SCRIPT), str(folder)], capture_output=True, text=True,
                       timeout=timeout)
    if p.returncode == 3 or "MISSING_R_PACKAGES" in p.stdout:
        miss = p.stdout.split("MISSING_R_PACKAGES:")[-1].strip()
        raise RNotAvailable(f"R is missing the packages {miss}. " + INSTALL_HELP)
    if p.returncode != 0 or "OK" not in p.stdout:
        raise RuntimeError(f"the mixed model failed in R:\n{p.stderr[-3000:]}")
    res = MixedResult(folder=folder, control=control, measure=measure, random=random,
                      dunnett=_read(folder, "dunnett.csv"), group_means=_read(folder, "group_means.csv"),
                      models=_read(folder, "model_comparison.csv"), dunnett_all=_read(folder, "dunnett_all_models.csv"),
                      diagnostics=_read(folder, "diagnostics.csv"), random_effects=_read(folder, "random_effects.csv"),
                      cells_dunnett=_read(folder, "cells_dunnett.csv"), cells_means=_read(folder, "cells_group_means.csv"),
                      cells_models=_read(folder, "cells_model_comparison.csv"),
                      info=dict(info or {}))
    res.table().to_csv(folder / "summary.csv", index=False)
    res.report_md.write_text(report(res))
    return res


def _p(p) -> str:
    return "n/a" if p is None or pd.isna(p) else ("< 0.0001" if p < 1e-4 else f"{p:.4f}")


def report(res: MixedResult) -> str:
    """Plain-language report: results, checks and a methods paragraph."""
    m, ctrl = res.measure, res.control
    gm = res.group_means
    L = [f"# Mixed-effects model: {m} of EBs, every group vs {ctrl}", ""]
    i = res.info
    if i:
        L += [f"EBs used: {i.get('used', len(gm))} of {i.get('EBs', '?')} "
              f"(left out: {i.get('in_no_cell', 0)} in no cell, {i.get('no_cells_outlined', 0)} in images "
              f"without cell outlines, {i.get('no_value', 0)} without a value)." + (
                  f" {i['note']}" if i.get("note") else ""), ""]
    L += [f"Model: Gamma GLMM, log link, {m} ~ group + {RANDOM[res.random]} (glmmTMB), "
          f"Dunnett comparisons with {ctrl} (emmeans trt.vs.ctrl).", "",
          "| group | EBs | cells | images | model mean | ratio to control (95% CI) | p (Dunnett) |",
          "|---|---|---|---|---|---|---|"]
    for _, r in res.table().iterrows():
        ci = "" if pd.isna(r["ratio"]) else f"{r['ratio']:.2f} ({r['lower']:.2f}-{r['upper']:.2f})"
        L.append(f"| {r['group']} | {r['EBs']} | {r['cells']} | {r['images']} | {r['model_mean']:.3g} | {ci} | "
                 f"{'' if pd.isna(r['p_dunnett']) else _p(r['p_dunnett'])} |")
    re_ = res.random_effects
    if re_ is not None and len(re_):
        parts = [f"{t.replace('cell_id', 'cell').replace('image_id', 'image').replace('batch', 'date')}: "
                 f"SD {s:.2f} (x{np.exp(s):.2f})" for t, s in zip(re_["term"], re_["sd_log_scale"])]
        L += ["", "Random effects on the log scale (x = typical fold difference between cells, images, dates): "
              + "; ".join(parts) + "."]
    L += ["", "## Checks", ""]
    for _, r in res.diagnostics.iterrows():
        L.append(f"- {'OK' if bool(r['ok']) else 'LOOK'}: {r['check']}"
                 + ("" if pd.isna(r["p_value"]) else f" (p = {_p(r['p_value'])})") + f": {r['meaning']}.")
    L += ["", "Plots: diagnostics.png. A LOOK does not void the result; check the plot, and the other models below.",
          "", "## Other models (same data)", "", "| model | AIC | dAIC | converged |", "|---|---|---|---|"]
    for _, r in res.models.iterrows():
        L.append(f"| {r['model']}{' (used)' if r['chosen'] else ''} | {r['AIC']:.1f} | {r['dAIC']:.1f} | {r['converged']} |")
    if res.dunnett_all is not None and len(res.dunnett_all):
        L += ["", "Dunnett p under each model (do the conclusions hold?):", ""]
        piv = res.dunnett_all.pivot_table(index="contrast", columns="model", values="p.value", aggfunc="first")
        L.append("| contrast | " + " | ".join(piv.columns) + " |")
        L.append("|---" * (len(piv.columns) + 1) + "|")
        for c, r in piv.iterrows():
            L.append(f"| {c} | " + " | ".join(_p(v) for v in r.values) + " |")
    if res.cells_dunnett is not None:
        fam = res.cells_dunnett["family"].iloc[0] if "family" in res.cells_dunnett else "nbinom2"
        cre = (res.cells_models["random"].iloc[0] if res.cells_models is not None else "(1 | image_id)")
        cre = cre.replace("image_id", "image").replace("batch", "date")
        L += ["", "## EBs per cell (cells with none count too)", "",
              f"Model: {fam} GLMM, EBs ~ group + {cre}, Dunnett vs {ctrl}.", "",
              "| contrast | ratio (95% CI) | p (Dunnett) |", "|---|---|---|"]
        for _, r in res.cells_dunnett.iterrows():
            L.append(f"| {r['contrast']} | {r['ratio']:.2f} ({r['lower']:.2f}-{r['upper']:.2f}) | {_p(r['p.value'])} |")
    L += ["", "## Methods (for a paper)", "", methods_text(res), ""]
    return "\n".join(L)


def methods_text(res: MixedResult) -> str:
    re_words = {"cell": "cell as a random intercept",
                "image_cell": "image and cell as random intercepts",
                "batch_cell": "imaging date and cell as random intercepts",
                "batch_image_cell": "imaging date, image and cell as random intercepts"}[res.random]
    t = (f"Because several EBs can come from the same cell, EB {res.measure.lower()} was analysed with a "
         f"generalized linear mixed model with a Gamma distribution and log link, with strain as a fixed effect "
         f"and {re_words} (glmmTMB, R). Each strain was compared with {res.control} by Dunnett's test on the "
         f"estimated marginal means (emmeans), which corrects for multiple comparisons; effects are reported as "
         f"ratios of means with 95% confidence intervals. Model fit was checked with simulation-based quantile "
         f"residuals (uniformity, dispersion, outliers) and by comparing alternative random-effect structures and a "
         f"lognormal error model by AIC.")
    if res.cells_dunnett is not None:
        t += (" The number of EBs per cell, including cells without EBs, was analysed with a negative binomial "
              "(or Poisson, by AIC) GLMM with image as a random intercept and Dunnett comparisons with "
              f"{res.control}.")
    return t


# ---------------------------------------------------------------------- the two ways in
def from_workspace(ws, groups, paths: list[str], control: str | None = None, data: str = "raw",
                   good_only: bool = True, measure: str = "Area", random: str = "cell",
                   folder: str | Path | None = None, reviewed: bool = True, **kw) -> MixedResult:
    """Ticked groups of a workspace (as in Compare groups): each EB gets the cell it is in from the
    image's ``cells.tif``; ``control`` defaults to the reference (first) group. With ``reviewed`` (default)
    the hand review counts: reviewed G/B calls, re-drawn areas, cells kept or excluded
    (:func:`ebmn.stats.reviewed_inputs`); with no review saved this is FIJIDTAcc's own table."""
    from .groups import compare, compare_cells

    if reviewed:
        from .stats import reviewed_inputs

        results, cells = reviewed_inputs(ws)
    else:
        results, cells = ws.all_results(), ws.all_cells()
    _, ebs = compare(results, groups, paths, data=data, good_only=good_only, measure=measure)
    if not len(ebs):
        raise ValueError("no measured EBs in these groups")
    ebs = ebs.copy()
    ebs["cell"] = cells_of_points(ebs, workspace_labels(ws))
    dates = fixed_dates(ws.root)
    table, info = eb_table(ebs, measure, dates=dates)
    ct = None
    if len(cells):
        _, cl = compare_cells(cells, groups, paths, count="ebs_good" if good_only else "ebs_marked")
        ct = cell_count_table(cl, dates=dates)
    folder = folder or ws.results_dir / "mixed_model" / f"{measure}_{data}"
    if "cfg" not in kw and ws.settings.get("config"):
        try:
            from .config import load_config

            kw["cfg"] = load_config(ws.settings["config"])
        except Exception:  # noqa: BLE001 - only used to find Rscript
            pass
    return run(table, control or paths[0], folder, cells=ct, random=random, measure=measure, info=info, **kw)


def from_table(path: str | Path, control: str, group_pattern: str = r"^[^_]+_([^_]+)", measure: str = "Area",
               good_only: bool = True, cell_col: str | None = None, ws=None, random: str = "cell",
               folder: str | Path | None = None, sheet=0, **kw) -> MixedResult:
    """An old FIJIDTAcc results table (CSV or Excel, e.g. many images pasted one under the other). Group
    (strain) from each ``Label`` by ``group_pattern``. The cell: a column of the table (``cell_col``, or
    one named Cell), or looked up in a workspace whose images have cells outlined (``ws``)."""
    t = read_results_table(path, sheet)
    if good_only:
        t = t[t["Quality"] == "G"]
    t = t.copy()
    t["group"] = [group_of(lab, group_pattern) for lab in t["Label"]]
    t = t[t["group"].notna()]
    col = cell_col or next((c for c in t.columns if c.lower() in ("cell", "cell id", "cell_id", "cell.id")), None)
    note = ""
    if col:
        t["image_id"] = [image_key(lab) for lab in t["Label"]]
        t["cell"] = pd.to_numeric(t[col], errors="coerce")
    elif ws is not None:
        m = match_images(t["Label"], ws.manifest()["image_id"].astype(str))
        t["image_id"] = t["Label"].map(m)
        missing = sorted(lab for lab, iid in m.items() if iid is None)
        if missing:
            note = f"{len(missing)} labels matched no workspace image: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}."
        t["cell"] = pd.Series(pd.NA, index=t.index, dtype="Int64")
        ok = t["image_id"].notna()
        t.loc[ok, "cell"] = cells_of_points(t[ok], workspace_labels(ws))
        t["image_id"] = t["image_id"].fillna(t["Label"].map(image_key))
    else:
        raise ValueError("the table has no Cell column: give a workspace with the images' cells outlined")
    table, info = eb_table(t, measure, dates=fixed_dates(ws.root) if ws is not None else None)
    if note:
        info["note"] = note
    folder = folder or Path(path).with_suffix("").parent / f"{Path(path).stem}_mixed_model"
    return run(table, control, folder, random=random, measure=measure, info=info, **kw)
