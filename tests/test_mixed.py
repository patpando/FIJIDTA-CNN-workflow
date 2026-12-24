"""Mixed-effects statistics (ebmn.mixed): tables, cell lookup, old spreadsheets, and the R model on made-up data.

The R tests run when Rscript with glmmTMB and emmeans is installed (CI installs them), and are skipped otherwise.
"""

import subprocess

import numpy as np
import pandas as pd
import pytest
import tifffile

from ebmn import mixed
from ebmn.groups import Groups
from ebmn.workspace import Workspace


def _r_ready() -> bool:
    rs = mixed.find_rscript()
    if not rs:
        return False
    p = subprocess.run([rs, "-e", "quit(status = !all(sapply(c('glmmTMB','emmeans'), requireNamespace, quietly=TRUE)))"],
                       capture_output=True)
    return p.returncode == 0


needs_r = pytest.mark.skipif(not _r_ready(), reason="R with glmmTMB and emmeans not installed")


def test_names_groups_dates():
    assert mixed.image_key("20210420_N2KO_set1_pos_1_marked") == "20210420_N2KO_set1_pos_1"
    assert mixed.image_key("a-marked.tif") == "a"
    assert mixed.group_of("20210420_N2KO_set1_pos_1_marked", r"^[^_]+_([^_]+)") == "N2KO"
    assert mixed.group_of("nounderscore", r"^[^_]+_([^_]+)") is None
    assert mixed.batch_of("20210420_N2KO_set1") == "20210420"
    assert mixed.batch_of("WT__20210420_x.tif") == "20210420"
    assert mixed.batch_of("N2KO_set1") == ""
    assert mixed.batch_of("20210719-20210720 (rep 1)__20210720_N2KO_marked__20210720_N2KO_set1.tif") == "20210720"
    assert mixed.batch_of("20210816_SB210__20210819_sb210_set3.tif") == "20210819"
    assert mixed.batch_of("20210816_SB210__set3.tif") == "20210816"  # no date in the file name: its folder's
    m = mixed.match_images(["20210420_A_1_marked", "B_2", "C_3"], ["20210420_A_1.tif", "sub__B_2.tif"])
    assert m == {"20210420_A_1_marked": "20210420_A_1.tif", "B_2": "sub__B_2.tif", "C_3": None}


def test_dates_corrected_by_hand(tmp_path):
    assert mixed.fixed_dates(tmp_path) == {}
    f = tmp_path / "dates.csv"
    f.write_text("\ufeffimage,date,note\n20210719_Twi8KO_set2_pos_2,20210819,typo\nsub__A_2_marked.tif,2021-08-20,\n,,\n", encoding="utf-8")
    d = mixed.fixed_dates(tmp_path)
    assert mixed.batch_of("20210819_Twi8KO__20210719_Twi8KO_set2_pos_2_marked.tif", fixed=d) == "20210819"
    assert mixed.batch_of("20210719_Twi7KO_set2_pos_2_marked.tif", fixed=d) == "20210719"  # really that day
    assert mixed.batch_of("other__A_2.tif", fixed=d) == "20210820"
    ebs = pd.DataFrame({"group": "A", "image_id": ["20210719_Twi8KO_set2_pos_2.tif"], "Area": [1.0], "cell": [1]})
    assert mixed.eb_table(ebs, "Area", dates=d)[0]["batch"].tolist() == ["20210819"]
    assert mixed.cell_count_table(ebs.assign(EBs=1), dates=d)["batch"].tolist() == ["20210819"]
    f.write_text("image,date\na,8/19/2021\n")
    with pytest.raises(ValueError, match="20210819"):
        mixed.fixed_dates(tmp_path)


def test_cells_of_points_and_eb_table():
    lab = np.zeros((20, 30), int)
    lab[:, :10], lab[:, 10:20] = 1, 2
    ebs = pd.DataFrame({"group": "A", "image_id": ["i1", "i1", "i1", "i2"], "User X": [2.5, 15.5, 25.5, 2.5],
                        "User Y": [5.5, 5.5, 5.5, 5.5], "Area": [1.0, 2.0, 3.0, 4.0]})
    ebs["cell"] = mixed.cells_of_points(ebs, lambda iid: lab if iid == "i1" else None)
    assert ebs["cell"].tolist()[:3] == [1, 2, 0] and pd.isna(ebs["cell"].iloc[3])
    t, info = mixed.eb_table(ebs, "Area")
    assert info == {"EBs": 4, "no_cells_outlined": 1, "in_no_cell": 1, "no_value": 0, "used": 2}
    assert t["cell_id"].tolist() == ["i1:1", "i1:2"]  # cell numbers restart per image: keyed by image


def _old_sheet(path, cell=False):
    """An Excel sheet like the lab's summaries: notes and sums above, unnamed copies of Area beside it."""
    rows = [["20210420_N2KO", "FIJIDTA:", 102, 117], [], ["", "Avg Area", "Median"], ["Sb210", 1.56, 2.6]]
    head = ["", "Label", "Mark", "Quality", "Area", None, None, "Mean", "User X", "User Y"] + (["Cell"] if cell else [])
    rows.append(head)
    for lab, q, a in [("20210420_N2KO_set1_pos_1_marked", "G", 3.9), ("20210420_N2KO_set1_pos_1_marked", "S", 9.6),
                      ("20210421_SB210_set1_pos_2_marked", "G", 1.5)]:
        rows.append(["", lab, 1, q, a, a, a, 500.0, 10.5, 12.5] + ([3] if cell else []))
    rows += [[], ["", "", "", "", "a note under the table"]]
    pd.DataFrame(rows).to_excel(path, header=False, index=False)


def test_read_results_table(tmp_path):
    f = tmp_path / "old.xlsx"
    _old_sheet(f, cell=True)
    t = mixed.read_results_table(f)
    assert len(t) == 3 and list(t.columns[:4]) == ["Label", "Mark", "Quality", "Area"]
    assert t["Area"].tolist() == [3.9, 9.6, 1.5] and t["Cell"].tolist() == [3, 3, 3]
    with pytest.raises(ValueError):
        pd.DataFrame([[1, 2]]).to_csv(tmp_path / "x.csv", index=False, header=False)
        mixed.read_results_table(tmp_path / "x.csv")


def test_missing_r_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(mixed, "find_rscript", lambda cfg=None: None)
    t = pd.DataFrame({"group": ["A", "B"], "image_id": "i", "cell_id": ["i:1", "i:2"], "value": 1.0, "batch": ""})
    with pytest.raises(mixed.RNotAvailable, match="glmmTMB"):
        mixed.run(t, "A", tmp_path)


# ---------------------------------------------------------------------- the model (R)
def made_up_ebs(seed=3, n_img=6, effects=None):
    """EB areas with a real cell effect: KObig 1.6x the control, KOsame 1.0x."""
    rng = np.random.default_rng(seed)
    effects = effects or {"Control": 1.0, "KOsame": 1.0, "KObig": 1.6}
    rows = []
    for g, eff in effects.items():
        for i in range(n_img):
            iid = f"2021050{i % 3 + 1}_{g}_pos_{i}"
            for c in range(1, 9):
                ce = rng.normal(0, 0.35)
                for _ in range(rng.integers(1, 4)):
                    rows.append({"group": g, "image_id": iid, "cell": c,
                                 "Area": rng.gamma(6, 1.5 * eff * np.exp(ce) / 6)})
    return pd.DataFrame(rows)


@needs_r
def test_gamma_glmm_dunnett_and_checks(tmp_path):
    t, info = mixed.eb_table(made_up_ebs(), "Area")
    cells = pd.DataFrame({"group": t["group"], "image_id": t["image_id"], "EBs": 1, "batch": t["batch"]})
    res = mixed.run(t, "Control", tmp_path / "m", cells=None, nsim=200, info=info)
    tab = res.table().set_index("group")
    assert np.isnan(tab.loc["Control", "ratio"])
    assert tab.loc["KObig", "ratio"] == pytest.approx(1.6, rel=0.25) and tab.loc["KObig", "p_dunnett"] < 0.01
    assert tab.loc["KOsame", "p_dunnett"] > 0.05
    assert res.diagnostics["ok"].astype(bool).all()
    assert set(res.models["model"]) == {"cell", "image_cell", "batch_cell", "batch_image_cell", "cell_lognormal"}
    assert res.random_effects.loc[0, "sd_log_scale"] == pytest.approx(0.35, abs=0.15)
    assert res.diagnostics_png.exists() and "Dunnett" in res.report_md.read_text()
    assert "random intercept" in res.report_md.read_text()
    del cells


@needs_r
def test_workspace_route_with_cells_per_eb(tmp_path):
    """Workspace: results + cells.tif per image -> each EB's cell, EBs per cell with empty cells, via the CLI."""
    from ebmn.cli import main

    ws = Workspace(tmp_path / "ws", data_dir=tmp_path)
    ebs = made_up_ebs(n_img=4)
    lab = np.repeat(np.arange(1, 11), 10)[None, :].repeat(40, 0)  # 10 stripe cells, 10 px wide
    g = Groups(ws.root)
    for iid, t in ebs.groupby("image_id"):
        d = ws.root / "images" / f"{iid}.tif"
        d.mkdir(parents=True)
        tifffile.imwrite(d / "cells.tif", lab.astype("uint16"))
        res = pd.DataFrame({"Label": iid, "Mark": range(1, len(t) + 1), "Quality": "G", "Area": t["Area"].values,
                            "User X": (t["cell"].values - 1) * 10 + 5.5, "User Y": 20.5})
        res.to_csv(d / "results.csv", index=False)
        n = t["cell"].value_counts()
        pd.DataFrame({"cell": range(1, 11), "ebs_marked": [int(n.get(c, 0)) for c in range(1, 11)],
                      "ebs_good": [int(n.get(c, 0)) for c in range(1, 11)], "flag": ""}).to_csv(d / "cells.csv", index=False)
        g.assign(t["group"].iloc[0], [f"{iid}.tif"])
    ws.collect_results()
    ws.collect_cells()
    for p in ("Control", "KOsame", "KObig"):
        g.hold(p)
    assert main(["stats", str(ws.root), "--nsim", "100"]) == 0
    res_dir = ws.results_dir / "mixed_model" / "Area_raw"
    s = pd.read_csv(res_dir / "summary.csv").set_index("group")
    assert s.loc["KObig", "p_dunnett"] < 0.05 and s.loc["Control", "cells"] == 4 * 8
    assert "p_dunnett_per_cell" in s and (res_dir / "cells_dunnett.csv").exists()


@needs_r
def test_old_table_route(tmp_path):
    """An old results table with a Cell column: strain from the Label, control named."""
    ebs = made_up_ebs(n_img=4)
    rows = [["notes"], [], ["Label", "Mark", "Quality", "Area", "Cell"]]
    for _, r in ebs.iterrows():
        rows.append([f"{r['image_id']}_marked", 1, "G", r["Area"], r["cell"]])
    rows.append([ebs["image_id"].iloc[0] + "_marked", 2, "B", 99.0, 1])  # bad EB: not used
    f = tmp_path / "old.csv"
    pd.DataFrame(rows).to_csv(f, index=False, header=False)
    res = mixed.from_table(f, "Control", nsim=100)
    assert res.info["used"] == len(ebs)
    assert res.folder == tmp_path / "old_mixed_model"
    tab = res.table().set_index("group")
    assert tab.loc["KObig", "p_dunnett"] < 0.05


def test_strain_names_with_dash_and_comma(tmp_path):
    """emmeans wraps levels like Twi2-6KO or Twi2-6,8KO in parentheses; the summary and report must still find them,
    and a Dunnett p of exactly 0 prints as < 0.0001 (lab run 2026-12-18)."""
    assert mixed.clean_contrast("(Twi2-6,8KO) / SB210", ["Twi2-6,8KO", "SB210"], "SB210") == "Twi2-6,8KO / SB210"
    assert mixed.clean_contrast("(WT / rep 1) / (S B)", ["WT / rep 1", "S B"], "S B") == "WT / rep 1 / S B"
    assert mixed.clean_contrast("(a-b) / (c-d)") == "a-b / c-d"
    groups = ["SB210", "Twi2-6,8KO", "Twi2-6KO", "Twi7,8KO"]
    means = pd.DataFrame({"group": groups, "response": [1.0, 3.1, 1.4, 1.1], "EBs": 50, "cells": 20, "images": 5})
    dun = pd.DataFrame({"contrast": ["(Twi2-6,8KO) / SB210", "(Twi2-6KO) / SB210", "(Twi7,8KO) / SB210"],
                        "ratio": [3.13, 1.38, 1.05], "SE": 0.1, "lower": [2.54, 1.11, 0.85],
                        "upper": [3.87, 1.70, 1.30], "z.ratio": 1.0, "p.value": [0.0, 0.0008, 0.9]})
    dall = dun.assign(model="gamma_cell")[["model", "contrast", "p.value"]]
    diag = pd.DataFrame({"check": ["dispersion"], "p_value": [0.5], "ok": [True], "meaning": ["fine"]})
    models = pd.DataFrame({"model": ["gamma_cell"], "AIC": [1.0], "dAIC": [0.0], "converged": [True], "chosen": [True]})
    res = mixed.MixedResult(folder=tmp_path, control="SB210", measure="Area", random="cell", dunnett=dun,
                            group_means=means, models=models, dunnett_all=dall, diagnostics=diag,
                            random_effects=None, cells_dunnett=dun.copy(),
                            cells_means=means.rename(columns={"response": "EBs_per_cell"}))
    tab = res.table().set_index("group")
    assert tab.loc["Twi2-6,8KO", "ratio"] == pytest.approx(3.13) and tab.loc["Twi2-6,8KO", "p_dunnett"] == 0
    assert tab.loc["Twi2-6KO", "upper"] == pytest.approx(1.70) and tab.loc["Twi2-6KO", "p_dunnett_per_cell"] == 0.0008
    assert tab[["ratio", "p_dunnett"]].drop(index="SB210").notna().all().all()
    md = mixed.report(res)
    assert "| Twi2-6,8KO | 50 | 20 | 5 | 3.1 | 3.13 (2.54-3.87) | < 0.0001 |" in md
    assert "| Twi2-6KO | 50 | 20 | 5 | 1.4 | 1.38 (1.11-1.70) | 0.0008 |" in md
    assert "(Twi" not in md and "n/a" not in md and "| 0.0000 |" not in md


@needs_r
def test_r_model_with_lab_strain_names(tmp_path):
    names = {"Control": "SB210", "KObig": "Twi2-6,8KO", "KOsame": "Twi2-6KO"}
    ebs = made_up_ebs()
    ebs["group"] = ebs["group"].map(names)
    t, info = mixed.eb_table(ebs, "Area")
    res = mixed.run(t, "SB210", tmp_path / "m", nsim=100, info=info)
    tab = res.table().set_index("group")
    assert tab.loc["Twi2-6,8KO", "p_dunnett"] < 0.01 and tab.loc["Twi2-6KO", ["ratio", "p_dunnett"]].notna().all()
    assert set(res.dunnett["contrast"]) == {"Twi2-6,8KO / SB210", "Twi2-6KO / SB210"}
    assert "(Twi" not in res.report_md.read_text()
