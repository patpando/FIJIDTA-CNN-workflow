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
