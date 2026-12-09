"""Smoke test of the napari widget with a real viewer (offscreen Qt)."""

import os
from pathlib import Path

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


def test_undo_redo_marks(widget, marked_stack):
    widget.load(str(marked_stack))
    layer = widget.viewer.layers[MARKS]
    assert not widget.undo_btn.isEnabled()
    layer.add([1, 40, 40])            # add a mark
    layer.selected_data = {0}
    layer.remove_selected()           # delete one
    assert len(layer.data) == 2
    widget.undo()
    assert len(layer.data) == 3
    widget.undo()
    assert len(layer.data) == 2 and [1, 40, 40] not in layer.data.tolist()
    widget.redo()
    widget.redo()
    assert len(layer.data) == 2
    widget.undo()
    layer.add([2, 10, 10])            # a new edit clears redo
    assert not widget.redo_btn.isEnabled()
    widget.accept_candidates()        # no candidates: nothing changes, nothing recorded
    widget.undo()
    assert len(layer.data) == 3


def test_slice_slider_and_reset_view(widget, marked_stack):
    widget.load(str(marked_stack))
    assert widget.slice_slider.maximum() == 5
    widget.slice_slider.setValue(4)
    assert widget.viewer.dims.current_step[0] == 3
    widget.viewer.dims.set_current_step(0, 1)
    assert widget.slice_label.text() == "2 / 5"
    widget.toggle_3d()
    assert widget.viewer.dims.ndisplay == 3 and not widget.slice_slider.isEnabled()
    widget.viewer.dims.order = (2, 1, 0)
    widget.reset_view()
    assert widget.viewer.dims.ndisplay == 2 and tuple(widget.viewer.dims.order) == (0, 1, 2)
    assert widget.slice_slider.isEnabled()
    assert widget.minimumWidth() >= 480


def test_deconvolve_side_by_side_and_use(widget, marked_stack, qtbot):
    from ebmn.ui.widget import DECON, MIRROR

    widget.load(str(marked_stack))
    assert widget.psf_na.value() == 1.3  # from the 40x objective preset
    widget.psf_na.setValue(0)
    widget.deconvolve()
    assert "NA" in widget.status.text()  # NA not set: asks for it
    widget.psf_na.setValue(1.3)
    widget.psf_iter.setValue(3)
    widget.keep_decon.setChecked(True)
    assert widget.ws.settings["psf"]["na"] == 1.3  # remembered with the workspace
    widget.deconvolve()
    assert widget.job_box.isVisibleTo(widget) and not widget.detect_btn.isEnabled()  # busy: bar shown, steps locked
    qtbot.waitUntil(lambda: widget.decon is not None and widget._job is None, timeout=60000)
    assert not widget.job_box.isVisibleTo(widget) and widget.detect_btn.isEnabled()
    assert DECON in widget.viewer.layers and MIRROR in widget.viewer.layers
    assert widget.viewer.layers[DECON].translate[2] > 0
    assert widget.variant() == "raw"
    widget.use_decon.setChecked(True)
    assert widget.variant() == "deconvolved"
    marks = widget.viewer.layers[MARKS]
    marks.add([1, 10, 10])
    assert len(widget.viewer.layers[MIRROR].data) == len(marks.data)
    assert widget.ws.deconvolved_path(marked_stack).exists()

    table = read_fijidtacc_table("tests/golden/cases/lee_lab_40x/expected.csv")
    widget.show_results(table, variant="deconvolved")
    widget.show_results(table, variant="raw")
    assert "[raw]" in widget.status.text() and "[deconvolved]" in widget.status.text()
    s = pd.read_csv(widget.ws.results_dir / "summary.csv")
    assert sorted(s["data"]) == ["deconvolved", "raw"]

    widget.side_by_side.setChecked(False)  # deconvolved shown in place, on top of the raw
    assert widget.viewer.layers[DECON].translate[2] == 0 and MIRROR not in widget.viewer.layers
    widget.step_image(0)
    widget.load(str(marked_stack))  # reopening finds the saved deconvolution
    assert widget.decon is not None



def test_cancel_deconvolution_saves_nothing(widget, marked_stack, qtbot):
    widget.load(str(marked_stack))
    widget.psf_na.setValue(1.3)
    widget.psf_iter.setValue(200)
    widget.keep_decon.setChecked(True)
    widget.deconvolve()
    widget.cancel_job()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert widget.status.text().startswith("Cancelled")
    assert widget.decon is None
    d = widget.ws.root / "images" / "marked.tif"
    assert not (d / "psf.json").exists() and not widget.ws.deconvolved_path(marked_stack).exists()


def test_deconvolved_stack_not_kept_by_default(widget, marked_stack, qtbot):
    widget.load(str(marked_stack))
    widget.psf_na.setValue(1.3)
    widget.psf_iter.setValue(2)
    widget.deconvolve()
    qtbot.waitUntil(lambda: widget.decon is not None and widget._job is None, timeout=60000)
    d = widget.ws.root / "images" / "marked.tif"
    assert (d / "psf.json").exists() and not (d / "dapi_deconvolved.tif").exists() and not (d / "psf.tif").exists()


FAKE_FIJI = """#!/usr/bin/env python3
import shutil, sys, time
from pathlib import Path
args = dict(kv.split("=", 1) for kv in sys.argv[-1].split(";"))
out = Path(args["saveImg"])
if "--slow" in open(__file__).read().split("MODE:")[-1]:
    time.sleep(60)
(out / "stack_EB").mkdir(parents=True, exist_ok=True)
(out / "stack_EB" / "G_box1.tif").write_bytes(b"x" * 1000)
(out / "stack_EB" / "Log.txt").write_text("log")
shutil.copy("{expected}", out / "results.csv")
# MODE:{mode}
"""


def _fake_fiji(tmp_path, mode=""):
    import stat

    exe = tmp_path / f"fiji{mode}.py"
    exe.write_text(FAKE_FIJI.format(expected=Path("tests/golden/cases/lee_lab_40x/expected.csv").resolve(), mode=mode))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def test_measure_keeps_tables_not_eb_images(widget, marked_stack, tmp_path, qtbot):
    widget.load(str(marked_stack))
    widget.fiji.setText(str(_fake_fiji(tmp_path)))
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert widget.table.rowCount() == 23, widget.status.text()
    d = widget.ws.fijidtacc_dir(marked_stack)
    assert (d / "results.csv").exists() and (d / "stack_EB" / "Log.txt").exists() and (d / "fiji_log.txt").exists()
    assert not list(d.rglob("*.tif"))
    widget.keep_fiji_images.setChecked(True)
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert list(d.rglob("*.tif"))


def test_cancel_measure_stops_fiji(widget, marked_stack, tmp_path, qtbot):
    widget.load(str(marked_stack))
    widget.fiji.setText(str(_fake_fiji(tmp_path, "--slow")))
    widget.measure()
    qtbot.wait(1500)
    widget.cancel_job()
    qtbot.waitUntil(lambda: widget._job is None, timeout=10000)
    assert widget.status.text().startswith("Cancelled")
    assert widget.ws.load_results(marked_stack) is None



def test_body_objective_microscope_choices(widget, marked_stack, tmp_path):
    from ebmn.config import load_config

    assert widget.uses() == {"body": "eb", "objective": "40x", "microscope": "widefield"}
    assert widget.cfg["fijidtacc"] == load_config("tetrahymena_eb_40x")["fijidtacc"]
    widget.channel.setValue(1)
    widget.objective.setCurrentIndex(widget.objective.findData("63x"))
    widget.microscope.setCurrentIndex(widget.microscope.findData("confocal"))
    widget.body.setCurrentIndex(widget.body.findData("mn"))
    assert widget.psf_na.value() == 1.4 and widget.psf_settings().model == "confocal"
    assert widget.cfg["fijidtacc"]["saturated_value"] == 65535 and widget.cfg["object"] == "MN"
    assert widget.channel.value() == 1  # the user's DAPI channel is kept
    widget.load(str(marked_stack))  # creates the workspace: it remembers the three choices
    assert widget.ws.settings["uses"] == {"body": "mn", "objective": "63x", "microscope": "confocal"}
    widget.body.setCurrentIndex(widget.body.findData("eb"))
    widget.set_workspace(str(widget.ws.root))
    assert widget.uses()["body"] == "eb"
