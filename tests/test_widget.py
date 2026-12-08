"""Smoke test of the napari widget with a real viewer (offscreen Qt)."""

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
napari = pytest.importorskip("napari")

from ebmn import overlay  # noqa: E402
from ebmn.io import read_points, read_fijidtacc_table  # noqa: E402
from ebmn.ui.widget import CANDIDATES, MARKS, RESULTS, EBMNWidget  # noqa: E402


@pytest.fixture
def widget(make_napari_viewer):
    viewer = make_napari_viewer()
    w = EBMNWidget(viewer)
    viewer.window.add_dock_widget(w)
    return w


def test_open_review_save_export(widget, marked_stack, tmp_path):
    widget.load(str(marked_stack))
    assert len(widget.viewer.layers[MARKS].data) == 2
    assert widget.viewer.layers[0].scale[1] == pytest.approx(0.17)

    # CNN proposes 2 candidates; only one passes the confidence filter
    widget._show_candidates(pd.DataFrame({"x": [40.0, 10.0], "y": [40.0, 10.0], "confidence": [0.9, 0.2]}))
    assert widget.viewer.layers[CANDIDATES].shown.tolist() == [True, False]
    widget.accept_candidates()
    assert len(widget.viewer.layers[MARKS].data) == 3
    assert CANDIDATES not in widget.viewer.layers

    out = tmp_path / "reviewed.tif"
    widget.save_premarked(str(out))
    saved = overlay.read_points(out)
    assert len(saved) == 3
    assert saved[["x", "y"]].values.tolist()[:2] == [[20.5, 30.5], [60.5, 15.5]]

    csv = tmp_path / "marks.csv"
    widget.export_marks(str(csv))
    assert len(read_points(csv)) == 3


def test_show_results(widget, marked_stack):
    widget.load(str(marked_stack))
    table = read_fijidtacc_table("tests/golden/cases/lee_lab_40x/expected.csv")
    widget.show_results(table)
    assert len(widget.viewer.layers[RESULTS].data) == 23
    assert widget.table.rowCount() == 23
    assert widget.status.text().startswith("21 / 23 good")
    widget._jump_to_row(0, 0)


def test_review_feeds_training_set(widget, marked_stack, tmp_path, qtbot):
    widget.training_csv.setText(str(tmp_path / "training" / "set.csv"))
    widget.load(str(marked_stack))
    widget._show_candidates(pd.DataFrame({"x": [40.0, 70.0], "y": [40.0, 50.0], "confidence": [0.9, 0.8]}))
    widget.accept_candidates()
    marks = widget.viewer.layers[MARKS]
    marks.data = marks.data[:-1]  # the user deletes the suggestion at (70, 50): not an EB
    rejected = widget.rejected_suggestions()
    assert rejected[["x", "y"]].values.tolist() == [[70.0, 50.0]]

    widget.add_to_training()
    from ebmn.train import read_training_set

    t = read_training_set(tmp_path / "training" / "set.csv")
    assert t["label"].tolist() == [1, 1, 1, 0]
    assert "Training set: 3 EBs from 1 image" in widget.status.text()

    widget.epochs.setValue(2)
    widget.train_cnn()
    qtbot.waitUntil(lambda: "New CNN saved" in widget.status.text(), timeout=120000)
    assert widget.weights.text().endswith(".pth")


def test_data_folder_and_workspace(widget, marked_stack, tmp_path):
    """Open a folder, review an image, switch images: marks are saved to and reloaded from the workspace."""
    import shutil

    sub = tmp_path / "data" / "day1"
    sub.mkdir(parents=True)
    shutil.copy(marked_stack, sub / "a.tif")
    shutil.copy(tmp_path / "plain.tif", sub / "b.tif")
    widget.open_folder(str(tmp_path / "data"))
    ws_root = tmp_path / "data" / "ebmn_output"
    assert widget.ws.root == ws_root
    assert [p.name for p in widget.images] == ["a.tif", "b.tif"]
    assert widget.path.name == "a.tif"
    assert widget.dapi.shape == (5, 64, 80)  # only the DAPI channel is loaded
    assert widget.training_csv.text() == str(ws_root / "training" / "training_set.csv")

    marks = widget.viewer.layers[MARKS]
    marks.data = marks.data[:1]  # the reviewer deletes one mark
    widget.step_image(1)  # switching saves the marks
    assert widget.path.name == "b.tif"
    saved = read_points(ws_root / "images" / "day1__a.tif" / "marks.csv")
    assert len(saved) == 1
    assert (ws_root / "images" / "day1__a.tif" / "marks_rois.zip").exists()

    widget.step_image(-1)  # back to a.tif: the saved review wins over the TIFF overlay
    assert len(widget.viewer.layers[MARKS].data) == 1
    widget.show_results(read_fijidtacc_table("tests/golden/cases/lee_lab_40x/expected.csv"))
    assert (ws_root / "results" / "summary.csv").exists()
    assert "measured" in widget.image_list.item(0).text()

    widget.package()
    assert list((ws_root / "exports").glob("*.zip"))


def test_lazy_loading_for_big_stacks(widget, marked_stack, monkeypatch):
    import ebmn.ui.widget as wmod

    monkeypatch.setattr(wmod, "LAZY_GB", 0.0)
    widget.load(str(marked_stack))
    assert type(widget.dapi).__module__.startswith("dask")
    widget._show_candidates(pd.DataFrame({"x": [20.0], "y": [30.0], "confidence": [0.9]}))
    assert int(widget.viewer.layers[CANDIDATES].data[0, 0]) == 1  # brightest slice 2 -> napari 1
