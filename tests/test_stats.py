"""ebmn.stats: reviewed inputs, classic tests with Holm, the animation, and run_all on a made-up workspace."""

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from ebmn import stats
from ebmn.groups import Groups
from ebmn.review import Review
from ebmn.workspace import Workspace

from test_mixed import made_up_ebs, needs_r


def test_holm():
    p = stats.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(p[:3], [0.03, 0.06, 0.06]) and np.isnan(p[3])


def test_classic_tests():
    rng = np.random.default_rng(0)
    v = pd.DataFrame({"group": ["C"] * 40 + ["A"] * 40 + ["B"] * 40,
                      "value": np.r_[rng.gamma(4, 1, 40), rng.gamma(4, 1, 40), rng.gamma(4, 2, 40)]})
    t = stats.classic_tests(v, "C")
    assert set(t["test"]) == set(stats.TESTS) and len(t) == 4
    b = t[t["group"] == "B"]
    assert (b["p_holm"] < 0.01).all() and (t["p_holm"] >= t["p"]).all()


def test_animation(tmp_path):
    v = pd.DataFrame({"group": ["C"] * 30 + ["K"] * 50, "value": np.r_[np.arange(30), np.arange(50) * 2.0]})
    f = stats.animate(v, tmp_path / "a.gif", ["C", "K"], pvalues={"K": "MWU p = 0.01"}, frames=6, max_dots=20)
    im = Image.open(f)
    assert im.n_frames >= 10


def _workspace(tmp_path):
    ws = Workspace(tmp_path / "ws", data_dir=tmp_path)
    ebs = made_up_ebs(n_img=4)
    lab = np.repeat(np.arange(1, 11), 10)[None, :].repeat(40, 0)
    g = Groups(ws.root)
    for iid, t in ebs.groupby("image_id"):
        d = ws.root / "images" / f"{iid}.tif"
        d.mkdir(parents=True)
        tifffile.imwrite(d / "cells.tif", lab.astype("uint16"))
        pd.DataFrame({"Label": iid, "Mark": range(1, len(t) + 1), "Quality": "G", "Area": t["Area"].values,
                      "User X": (t["cell"].values - 1) * 10 + 5.5, "User Y": 20.5}).to_csv(d / "results.csv", index=False)
        n = t["cell"].value_counts()
        pd.DataFrame({"cell": range(1, 11), "ebs_marked": [int(n.get(c, 0)) for c in range(1, 11)],
                      "ebs_good": [int(n.get(c, 0)) for c in range(1, 11)], "flag": ""}).to_csv(d / "cells.csv", index=False)
        g.assign(t["group"].iloc[0], [f"{iid}.tif"])
    ws.collect_results()
    ws.collect_cells()
    return ws, g


def test_reviewed_inputs(tmp_path):
    ws, _ = _workspace(tmp_path)
    iid = sorted(p.name for p in (ws.root / "images").iterdir())[0]
    rv = Review(ws, reviewer="me")
    rv.set_eb(iid, 1, "quality", "B")
    rv.set_cell(iid, 2, "keep", "exclude")
    res, cells = stats.reviewed_inputs(ws)
    r = res[(res["image_id"] == iid) & (res["Mark"] == 1)].iloc[0]
    assert r["Quality"] == "B" and r["FIJIDTAcc Quality"] == "G"
    c = cells[(cells["image_id"] == iid)].set_index("cell")
    assert c.loc[2, "flag"] == "excluded in review" and c.loc[1, "flag"] == ""


def test_run_all_without_r(tmp_path):
    ws, g = _workspace(tmp_path)
    r = stats.run_all(ws, g, ["Control", "KOsame", "KObig"], mixed=False)
    assert set(r.classic["unit"]) == {"EB", "cell mean", "cell count"}
    big = r.classic[(r.classic["group"] == "KObig") & (r.classic["unit"] == "EB")]
    assert (big["p_holm"] < 0.05).all()
    assert r.gifs["EB"].exists() and r.gifs["cells"].exists() and "Classic tests" in r.report_md.read_text()
    names = {f.name for f in r.graphs}
    assert {"Area_histogram.png", "Area_histogram.svg", "ebs_per_cell_by_strain.png"} <= names
    assert len(stats.save_graphs(r, tmp_path / "out")) == len(r.graphs) + 2


@needs_r
def test_run_all_with_mixed_model(tmp_path):
    ws, g = _workspace(tmp_path)
    r = stats.run_all(ws, g, ["Control", "KOsame", "KObig"], nsim=50, animation=False)
    assert r.mixed is not None, r.mixed_error
    assert "Mixed model (main result)" in r.report_md.read_text()


def test_cli_classic(tmp_path, capsys):
    from ebmn.cli import main

    ws, g = _workspace(tmp_path)
    for p in ("Control", "KOsame", "KObig"):
        g.hold(p)
    assert main(["stats", str(ws.root), "--classic", "--nsim", "50"]) == 0
    out = capsys.readouterr().out
    assert "Classic tests" in out and (ws.results_dir / "stats" / "Area_raw" / "classic_tests.csv").exists()
