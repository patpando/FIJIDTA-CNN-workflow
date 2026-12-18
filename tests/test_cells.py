"""Cell outlines and EBs per cell (ebmn.cells), on a made-up image of three cells."""

import numpy as np
import pandas as pd
import pytest
import tifffile

from ebmn import cells
from ebmn.groups import Groups, compare, compare_cells
from ebmn.workspace import Workspace

PX = 0.5  # µm per pixel


def made_up_cells(touching: bool = True, seed: int = 0):
    """DAPI (Z, Y, X): 3 elliptical cells (two touching, like a mating pair), each with a faint
    cytoplasm glow and one bright macronucleus, plus 4 small EBs. Returns (dapi, ebs as points, truth)."""
    rng = np.random.default_rng(seed)
    H, W, Z = 160, 220, 5
    yy, xx = np.mgrid[:H, :W]
    truth = np.zeros((H, W), int)
    img = np.zeros((H, W), float)
    # centre (x, y), half axes (px); cells 1 and 2 touch along their long sides
    specs = [((60, 70), (22, 40)), ((104 if touching else 120, 70), (22, 40)), ((175, 110), (30, 20))]
    for i, ((cx, cy), (ax, ay)) in enumerate(specs, 1):
        inside = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2 <= 1
        truth[inside & (truth == 0)] = i
        img += 60 * inside                                                  # cytoplasm glow
        img += 3000 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 7.0 ** 2))  # macronucleus (~10 µm)
    ebs = [(55, 45), (66, 95), (100, 50), (190, 105)]  # x, y: 2 in cell 1, 1 in cell 2, 1 in cell 3
    for x, y in ebs:
        img += 1500 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2 ** 2))
    from scipy import ndimage as ndi

    img = ndi.gaussian_filter(img, 2.0)  # widefield blur
    dapi = np.stack([img * w for w in (0.6, 0.9, 1.0, 0.9, 0.6)]) + 20 + rng.normal(0, 3, (Z, H, W))
    pts = pd.DataFrame({"image": "cells.tif", "x": [x + 0.5 for x, _ in ebs], "y": [y + 0.5 for _, y in ebs],
                        "slice": pd.array([3] * 4, dtype="Int64"), "channel": pd.array([1] * 4, dtype="Int64"),
                        "source": "user", "confidence": 1.0})
    return np.clip(dapi, 0, 65535).astype(np.uint16), pts, truth


def _match(labels, truth):
    """For each true cell, the found label covering most of it."""
    return {t: int(np.bincount(labels[truth == t]).argmax()) for t in range(1, truth.max() + 1)}


def test_find_cells_outlines_and_splits_a_pair():
    dapi, pts, truth = made_up_cells()
    labels = cells.find_cells(dapi, PX)
    assert labels.max() == 3
    m = _match(labels, truth)
    assert len(set(m.values())) == 3 and 0 not in m.values()  # the touching pair is two cells
    for t, lab in m.items():
        iou = ((labels == lab) & (truth == t)).sum() / ((labels == lab) | (truth == t)).sum()
        assert iou > 0.7, (t, iou)


def test_assign_and_cell_table_count_cells_with_none():
    dapi, pts, truth = made_up_cells()
    labels = cells.find_cells(dapi, PX)
    m = _match(labels, truth)
    a = cells.assign(pts, labels, PX)
    assert a["cell"].tolist() == [m[1], m[1], m[2], m[3]]
    assert (a["um_to_cell_edge"] > 0).all()
    t = cells.cell_table(labels, PX, pts, dapi=dapi)
    assert list(t.columns) == cells.CELL_COLUMNS
    by = t.set_index("cell")
    assert by.loc[m[1], "ebs_marked"] == 2 and by.loc[m[2], "ebs_marked"] == 1 and by.loc[m[3], "ebs_marked"] == 1
    assert (t["macronuclei"] == 1).all() and (t["flag"] == "").all()
    # FIJIDTAcc good EBs are counted by the mark they came from (User X / User Y)
    res = pd.DataFrame({"User X": pts["x"], "User Y": pts["y"], "Quality": ["G", "B", "G", "G"]})
    t2 = cells.cell_table(labels, PX, pts, res, dapi=dapi).set_index("cell")
    assert t2.loc[m[1], "ebs_good"] == 1
    s = cells.summary(t2.reset_index())
    assert s["counted"] == "ebs_good" and s["cells"] == 3 and s["ebs_per_cell"] == pytest.approx(1.0)


def test_cell_with_no_eb_and_edge_flag():
    dapi, pts, truth = made_up_cells(touching=False)
    labels = cells.find_cells(dapi, PX)
    t = cells.cell_table(labels, PX, pts.iloc[:2], dapi=dapi)  # only cell 1 has EBs
    assert sorted(t["ebs_marked"].tolist()) == [0, 0, 2]
    assert cells.summary(t)["pct_cells_with_eb"] == pytest.approx(100 / 3)
    t3 = cells.cell_table(labels[:, 50:], PX)  # crop: the left cell is now cut by the image edge
    assert "touches image edge" in set(t3["flag"])
    a = cells.assign(pd.DataFrame({"x": [0.5], "y": [0.5]}), labels, PX)
    assert a["cell"].tolist() == [0] and a["cell_note"].tolist() == ["in no cell"]


def test_other_outline_channels_run():
    dapi, pts, truth = made_up_cells()
    auto = (dapi.astype(float) * 0 + 50 + 40 * (truth > 0)).astype(np.uint16)
    for mode in ("fluorescence", "dic"):
        labels = cells.find_cells(dapi, PX, {"cells": {"outline": mode}}, other=auto)
        assert labels.max() >= 2


def test_workspace_cells_and_compare(tmp_path):
    dapi, pts, truth = made_up_cells()
    data = tmp_path / "data"
    data.mkdir()
    img = data / "cells.tif"
    tifffile.imwrite(img, dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron"})
    ws = Workspace(tmp_path / "ws", data_dir=data)
    ws.save_marks(img, pts)
    labels = cells.find_cells(dapi, PX)
    t = ws.save_cells(img, labels, PX, dapi=dapi)
    assert t["ebs_marked"].sum() == 4
    assert ws._cells_pixel(img) == pytest.approx(PX)
    back, table = ws.load_cells(img)
    assert (back == labels).all() and len(table) == 3
    # fewer marks / FIJIDTAcc results update the counts, outlines stay
    ws.save_marks(img, pts.iloc[:3])
    assert ws.load_cells(img)[1]["ebs_marked"].sum() == 3
    res = pd.DataFrame({"Label": "cells", "Mark": [1, 2, 3], "Quality": ["G", "G", "B"], "Area": 1.0,
                        "User X": pts["x"][:3], "User Y": pts["y"][:3]})
    ws.save_results(img, res)
    tab = ws.load_cells(img)[1]
    assert tab["ebs_good"].sum() == 2 and list(tab.columns) == cells.CELL_COLUMNS
    allc = ws.all_cells()
    assert len(allc) == 3 and allc["image_id"].iloc[0] == "cells.tif"
    assert "cells.tif" in {p.split("/")[-1] for p in __import__("zipfile").ZipFile(ws.package()).namelist()}

    g = Groups.__new__(Groups)
    g.file, g.held = None, []
    g.members = {"A": ["cells.tif"], "B": []}
    s, per_cell = compare_cells(allc, g, ["A", "B"])
    assert s.loc[0, "cells"] == 3 and s.loc[0, "EBs_per_cell"] == pytest.approx(2 / 3)
    assert s.loc[0, "pct_cells_with_EB"] == pytest.approx(100 / 3)
    assert sorted(per_cell["EBs"]) == [0, 0, 2]
    summary, _ = compare(ws.all_results(), g, ["A"], cells=allc)
    assert summary.loc[0, "EBs_per_cell"] == pytest.approx(2 / 3)


def test_cli_cells(tmp_path, capsys):
    from ebmn.cli import main

    dapi, pts, truth = made_up_cells()
    data = tmp_path / "data"
    data.mkdir()
    tifffile.imwrite(data / "a.tif", dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron"})
    assert main(["cells", str(data), "-w", str(tmp_path / "ws"), "--channel", "1"]) == 0
    out = capsys.readouterr().out
    assert "a.tif: 3 cells" in out
    assert (tmp_path / "ws" / "results" / "all_cells.csv").exists()


def test_remove_small_both_skimage_apis(monkeypatch):
    """Objects of max_size px or fewer go, on scikit-image 0.26 (max_size) and older (min_size)."""
    import numpy as np
    from skimage import morphology

    from ebmn.cells import _remove_small

    m = np.zeros((10, 10), bool)
    m[0, :3] = True   # 3 px: removed
    m[5, :4] = True   # 4 px: kept
    want = _remove_small(m, 3)
    assert want.sum() == 4
    real = morphology.remove_small_objects

    def old(mask, min_size=64, **kw):
        if "max_size" in kw:
            raise TypeError("unexpected keyword argument 'max_size'")
        return real(mask, max_size=min_size - 1)

    monkeypatch.setattr(morphology, "remove_small_objects", old)
    assert (_remove_small(m, 3) == want).all()
