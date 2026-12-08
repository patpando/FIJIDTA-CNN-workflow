"""The workspace layout: per-image outputs, manifest, collected results, packaging."""

import zipfile

import pandas as pd
import pytest

from ebmn import io, overlay
from ebmn.workspace import Workspace, find_workspace


@pytest.fixture
def ws(tmp_path, marked_stack):
    return Workspace(tmp_path / "out", data_dir=tmp_path, config="tetrahymena_eb_40x", dapi_channel=2)


def test_marks_round_trip_and_rois(ws, marked_stack):
    marks = overlay.read_points(marked_stack)
    ws.save_marks(marked_stack, marks, n_channels=2)
    d = ws.root / "images" / "marked.tif"
    assert (d / "marks.csv").exists()
    with zipfile.ZipFile(d / "marks_rois.zip") as z:
        assert len(z.namelist()) == 2
    back = ws.load_marks(marked_stack)
    assert back[["x", "y"]].values.tolist() == marks[["x", "y"]].values.tolist()
    assert ws.status(marked_stack) == "reviewed"
    assert find_workspace(d) == ws.root


def test_image_ids_keep_subfolders_apart(ws, tmp_path):
    assert ws.image_id(tmp_path / "a" / "pos_1.tif") == "a__pos_1.tif"
    assert ws.image_id(tmp_path / "b" / "pos_1.tif") == "b__pos_1.tif"


def test_results_collected_and_packaged(ws, marked_stack, tmp_path):
    table = io.read_fijidtacc_table("tests/golden/cases/lee_lab_40x/expected.csv")
    ws.register([marked_stack, tmp_path / "other.tif"])
    ws.save_marks(marked_stack, overlay.read_points(marked_stack), 2)
    ws.save_results(marked_stack, table)
    m = ws.manifest().set_index("image_id")
    assert m.loc["marked.tif", "status"] == "measured"
    assert int(m.loc["marked.tif", "n_good"]) == 21
    assert m.loc["other.tif", "status"] == "new"
    s = pd.read_csv(ws.results_dir / "summary.csv")
    assert s.loc[0, "good"] == 21 and s.loc[0, "measured"] == 23
    assert s.loc[0, "mean_area_good"] == pytest.approx(table[table["Quality"] == "G"]["Area"].astype(float).mean())
    # saving marks again does not move the status back
    ws.save_marks(marked_stack, overlay.read_points(marked_stack), 2)
    assert ws.status(marked_stack) == "measured"

    (ws.models_dir).mkdir()
    (ws.models_dir / "m.pth").write_bytes(b"x")
    ws.write_model_card(ws.models_dir / "m.pth", {"epochs": 3})
    (ws.root / "images" / "marked.tif" / "premarked.tif").write_bytes(b"x")
    names = zipfile.ZipFile(ws.package()).namelist()
    assert "out/results/summary.csv" in names and "out/manifest.csv" in names
    assert "out/models/m.json" in names and "out/models/m.pth" not in names
    assert not any(n.endswith(".tif") for n in names)
    assert "out/models/m.pth" in zipfile.ZipFile(ws.package(tmp_path / "w.zip", include_weights=True)).namelist()
