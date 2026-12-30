"""Smoke test of the napari widget with a real viewer (offscreen Qt)."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
napari = pytest.importorskip("napari")

import tifffile  # noqa: E402
from ebmn import overlay, stack  # noqa: E402
from ebmn.io import read_points, read_fijidtacc_table  # noqa: E402
from ebmn.ui.widget import CANDIDATES, MARKS, RESULTS, EBMNWidget  # noqa: E402


def scroll_through(win):
    """Every EB of the review page into view: pictures are drawn, and 'All good' takes them as looked at."""
    for k in range(len(win.rows)):
        win._scroll_to(k)
        win._note_seen()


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
    assert widget.psf_na.value() == 0 and "unknown" in widget.na_row.label.text()  # never guessed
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
    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))  # the fake Fiji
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


def test_measure_with_python_engine_needs_no_fiji(widget, marked_stack, qtbot):
    widget.load(str(marked_stack))
    widget.fiji.setText("")
    assert widget.engine.currentData() == "python"  # the default
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert widget.table.rowCount() == 2, widget.status.text()
    assert "Python engine" in (widget.ws.fijidtacc_dir(marked_stack) / "fiji_log.txt").read_text()
    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))
    assert widget.ws.settings["engine"] == "fiji"  # remembered with the workspace
    widget.measure()
    assert "Fiji launcher" in widget.status.text()


def test_smallest_eb_can_be_changed_and_is_remembered(widget, marked_stack, qtbot):
    assert widget.min_pixels.value() == 9 and widget.cfg["fijidtacc"]["min_pixels"] == 9
    widget.load(str(marked_stack))
    px = widget.info["pixel_um"]
    assert f"{9 * px * px:.2f} µm²" in widget.min_pixels.suffix()
    widget.min_pixels.setValue(400)  # bigger than both EBs
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert set(widget.results["Quality"]) == {"B"}
    assert "Smallest EB: 400 pixels" in (widget.ws.fijidtacc_dir(marked_stack) / "fiji_log.txt").read_text()
    widget.body.setCurrentIndex(widget.body.findData("mn"))  # every body type has its own
    assert widget.min_pixels.value() == widget.cfg["fijidtacc"]["min_pixels"] == 2
    widget.body.setCurrentIndex(widget.body.findData("eb"))
    assert widget.min_pixels.value() == widget.cfg["fijidtacc"]["min_pixels"] == 400
    root = widget.ws.root
    widget.set_workspace(str(root.parent / "another"))
    assert widget.min_pixels.value() == 9
    widget.set_workspace(str(root))
    assert widget.min_pixels.value() == widget.cfg["fijidtacc"]["min_pixels"] == 400


def test_cancel_measure_stops_fiji(widget, marked_stack, tmp_path, qtbot):
    widget.load(str(marked_stack))
    widget.fiji.setText(str(_fake_fiji(tmp_path, "--slow")))
    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))  # the fake Fiji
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
    assert widget.psf_settings().model == "confocal"
    assert widget.cfg["fijidtacc"]["saturated_value"] == 65535 and widget.cfg["object"] == "MN"
    assert widget.channel.value() == 1  # the user's DAPI channel is kept
    widget.load(str(marked_stack))  # creates the workspace: it remembers the three choices
    assert widget.ws.settings["uses"] == {"body": "mn", "objective": "63x", "microscope": "confocal"}
    widget.body.setCurrentIndex(widget.body.findData("eb"))
    widget.set_workspace(str(widget.ws.root))
    assert widget.uses()["body"] == "eb"


def _uncalibrated(tmp_path, name):
    import tifffile

    data = np.random.default_rng(1).integers(100, 200, (3, 2, 32, 40), dtype=np.uint16)
    f = tmp_path / "data" / name
    f.parent.mkdir(exist_ok=True)
    tifffile.imwrite(f, data, imagej=True, metadata={"axes": "ZCYX"})
    return f


def test_image_info_known_or_unknown(widget, marked_stack, tmp_path):
    widget.load(str(marked_stack))
    assert "known:</b> 0.17 µm" in widget.pixel_row.label.text() and "from the file" in widget.pixel_row.label.text()
    assert widget.z_row.known and not widget.na_row.known
    widget.psf_na.setValue(1.25)  # NA is free to change, never taken from the magnification
    assert "known:</b> 1.25" in widget.na_row.label.text()
    assert widget.ws.settings["psf"]["na"] == 1.25
    widget.objective.setCurrentIndex(widget.objective.findData("63x"))
    assert widget.psf_na.value() == 1.25  # switching objective doesn't overwrite it

    a, b = _uncalibrated(tmp_path, "a.tif"), _uncalibrated(tmp_path, "b.tif")
    widget.open_folder(str(a.parent))
    widget.load(str(a))
    assert not widget.pixel_row.known and not widget.z_row.known
    assert "unknown" in widget.pixel_row.label.text() and "set" in widget.pixel_row.label.text()
    widget.fiji.setText(str(_fake_fiji(tmp_path)))
    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))  # the fake Fiji
    widget.viewer.layers[MARKS].add([1, 10, 10])
    widget.measure()
    assert "Pixel size is unknown" in widget.status.text() and widget._job is None
    widget.pixel_row.edit()
    widget.pixel_edit.setValue(0.2)
    widget.pixel_row.finish()  # the OK button
    assert widget.pixel_row.known and "set by you" in widget.pixel_row.label.text()
    assert widget.viewer.layers[0].scale[2] == pytest.approx(0.2)
    assert widget.ws.image_info(a) == {"pixel_um": 0.2}
    assert widget._calibration_overrides() == {"pixel_um": 0.2}
    widget.load(str(b))  # another image without a pixel size gets the same one
    assert "images without one" in widget.pixel_row.label.text()
    dst = tmp_path / "premarked.tif"
    widget.save_premarked(str(dst))
    from ebmn import stack

    assert stack.stack_info(dst).pixel_um == pytest.approx(0.2)  # what FIJIDTAcc will measure with
    widget.set_calibration("pixel_um", 0)  # forget
    assert not widget.pixel_row.known


def test_groups_and_compare_window(widget, tmp_path, qtbot):
    from ebmn.groups import Groups

    files = [_uncalibrated(tmp_path, f"{s}_{i}.tif") for s in ("WT", "KO") for i in (1, 2)]
    widget.open_folder(str(files[0].parent))
    table = read_fijidtacc_table("tests/golden/cases/lee_lab_40x/expected.csv")
    for f, rows in zip(files, (slice(0, 6), slice(6, 12), slice(12, 18), slice(18, 23))):
        widget.ws.save_results(f, table.iloc[rows].reset_index(drop=True))
    ids = [widget.ws.image_id(f) for f in files]

    widget.image_list.clearSelection()
    widget.image_list.item(widget.images.index(files[0])).setSelected(True)
    widget.image_list.item(widget.images.index(files[1])).setSelected(True)
    widget.group_pick.setEditText("WT/replicate 1")
    widget.add_to_group()
    assert Groups(widget.ws.root).images("WT") == sorted(ids[:2])

    win = widget.open_compare()
    assert win.tree.topLevelItemCount() == 1
    assert win.new_group("KO") == "KO"
    win.add_images(ids[2:], path="KO")
    win.select("KO")
    win.new_group("day 2", sub=True)
    assert widget.groups.paths == ["KO", "KO/day 2", "WT", "WT/replicate 1"]
    widget.groups.held = []
    widget.groups.hold("WT")
    widget.groups.hold("KO")
    win.reload()
    assert win.table.rowCount() == 2
    s = win.summary.set_index("group")
    good = table[table["Quality"] == "G"]
    n_wt = int((table.iloc[:12]["Quality"] == "G").sum())
    assert s.loc["WT", "good"] == n_wt and s.loc["WT", "images"] == 2
    assert s.loc["WT", "mean_Area"] == pytest.approx(good["Area"].iloc[:n_wt].mean())
    assert pd.notna(s.loc["KO", "p_vs_first"])
    out = win.export(str(tmp_path / "out" / "compare_summary.csv"))
    assert out.exists() and (tmp_path / "out" / "compare_ebs.csv").exists()
    ebs = pd.read_csv(tmp_path / "out" / "compare_ebs.csv")
    assert set(ebs["group"]) == {"WT", "KO"} and len(ebs) == len(good)

    # mixed model: without cell outlines it says why; with them it fits (when R is installed)
    res = win.run_mixed(wait=True)
    assert isinstance(res, Exception) and "cell" in win.mixed_note.text()
    import tifffile

    from ebmn import mixed

    stripes = np.repeat(np.arange(1, 12), 100)[None, :].repeat(1100, 0).astype("uint16")  # 11 cells, 100 px wide
    for f in files:
        tifffile.imwrite(widget.ws.root / "images" / widget.ws.image_id(f) / "cells.tif", stripes)
    if mixed.find_rscript():
        res = win.run_mixed(wait=True)
        if not isinstance(res, mixed.RNotAvailable):
            assert win.mixed_table.rowCount() == 2, win.mixed_note.text()
            assert widget._media_dialog.windowTitle() == "Mixed model checks"
            assert (widget.ws.results_dir / "mixed_model" / "Area_raw" / "report.md").exists()
    # all stats: classic tests (always) + the animation
    res = win.run_stats(wait=True)
    assert not isinstance(res, Exception), res
    assert "Classic tests vs WT" in win.mixed_note.text() and res.gifs["EB"].exists()
    assert "histogram" in widget._media_dialog.windowTitle()
    saved = win.save_graphs(str(tmp_path / "graphs"))
    assert any(f.suffix == ".svg" for f in saved) and any(f.suffix == ".gif" for f in saved)

    # strains side by side: overviews and EB tiles tagged by image (needs a pixel size)
    widget.ws.save_settings(image_defaults={"pixel_um": 0.17})
    widget.gallery_context.setCurrentIndex(widget.gallery_context.findData(20.0))
    dst = win.group_gallery()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert dst.exists() and widget._media_dialog.windowTitle() == "EBs by group", widget.status.text()

    win.select("WT/replicate 1")
    win.rename_group("Controls/WT rep 1")
    assert "Controls/WT rep 1" in widget.groups.paths and "WT/replicate 1" not in widget.groups.paths
    widget.load(str(files[0]))
    assert "Controls/WT rep 1" in widget.group_label.text()


BATCH_FIJI = """#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd
args = dict(kv.split("=", 1) for kv in sys.argv[-1].split(";"))
imgs, out = Path(args["imgDir"]), Path(args["saveImg"])
out.mkdir(parents=True, exist_ok=True)
t = pd.read_csv("{expected}")
names = sorted(p.stem for p in imgs.glob("*.tif"))
t["Label"] = [names[i % len(names)] for i in range(len(t))]
(out / "runs.txt").write_text(str(len(names)))
with open(Path("{log}"), "a") as f:
    f.write(str(len(names)) + "\\n")
t.to_csv(out / "results.csv", index=False)
"""


def test_many_images_rules_filter_and_batch_measure(widget, tmp_path, qtbot):
    import stat

    lib1 = tmp_path / "lib1"
    lib2 = tmp_path / "lib2"
    for d, strain in ((lib1, "WT"), (lib2, "N2KO")):
        for k in (1, 2):
            for i in range(3):
                f = _uncalibrated(tmp_path, f"x.tif")
                d.mkdir(exist_ok=True)
                f.rename(d / f"20210424_{strain}_set{k}_pos_{i}.tif")
    widget.open_folder(str(lib1))
    win = widget.open_compare()
    win.rule_preset.setCurrentIndex(2)  # strain / set
    assert "6 of 6 images into 2 groups" in win.note.text()
    win.apply_rule()
    widget.add_folder(str(lib2))  # images from another folder follow the saved rule
    assert len(widget.images) == 12
    assert sorted(widget.groups.children(None)) == ["N2KO", "WT"]
    assert widget.groups.images("N2KO") == sorted(widget.ws.image_id(p) for p in lib2.iterdir())
    assert all(i.startswith("lib2__") for i in widget.groups.images("N2KO"))

    widget.list_filter.setText("N2KO set2")
    shown = widget.shown_images()
    assert len(shown) == 3 and all("N2KO_set2" in p.name for p in shown)
    widget.image_list.setCurrentRow(widget.images.index(shown[0]))
    widget.step_image(1)
    assert widget.path == shown[1]  # Next skips hidden images
    widget.list_filter.setText("")

    # marks for 5 images; pixel size set for images without one
    widget.set_calibration("pixel_um", 0.17)
    for p in widget.images[:5]:
        widget.ws.save_marks(p, pd.DataFrame({"image": p.name, "x": [10.5], "y": [10.5],
                                              "slice": pd.array([1], dtype="Int64"),
                                              "channel": pd.array([2], dtype="Int64"), "source": "user", "confidence": 1.0}))
    log = tmp_path / "fiji_runs.txt"
    exe = tmp_path / "batch_fiji.py"
    exe.write_text(BATCH_FIJI.format(expected=Path("tests/golden/cases/lee_lab_40x/expected.csv").resolve(), log=log))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    widget.fiji.setText(str(exe))
    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))  # the fake Fiji
    import ebmn.batch

    ebmn.batch.MEASURE_CHUNK = 2
    try:
        from ebmn.batch import measure_images

        widget.batch_scope.setCurrentIndex(widget.batch_scope.findData("shown"))
        assert len(widget.batch_images()) == 12
        cfg = {**widget.cfg, "image": {**widget.cfg["image"], "dapi_channel": 2},
               "fijidtacc": {**widget.cfg["fijidtacc"], "engine": "fiji"}}
        rep = measure_images(widget.ws, widget.images, cfg, str(exe), chunk=2,
                             calibration=lambda p: {"pixel_um": 0.17})
    finally:
        ebmn.batch.MEASURE_CHUNK = 20
    assert len(rep.done) == 5 and len(rep.skipped) == 7 and not rep.failed
    assert log.read_text().split() == ["2", "2", "1"]  # 3 Fiji runs for 5 images
    allr = widget.ws.all_results()
    assert allr["image_id"].nunique() == 5 and len(allr) == 3 * 23  # each fake run returns 23 EBs
    assert "skipped 7 (no marks)" in rep.text("Measured")

    widget.batch_measure()  # same through the app's job runner
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert widget.status.text().startswith("Measured 5 images"), widget.status.text()
    win.refresh(recollect=True)
    assert list(win.summary["group"]) == ["WT", "N2KO"]  # WT is the reference
    win.make_reference("N2KO")
    assert list(win.summary["group"]) == ["N2KO", "WT"]
    s = win.summary.set_index("group")
    assert s.loc["WT", "images_measured"] == 5 and s.loc["N2KO", "images_measured"] == 0


def test_batch_find_candidates(widget, tmp_path, qtbot):
    import torch

    from ebmn.detect_cnn import SimplePatchClassifier

    torch.manual_seed(0)
    torch.save(SimplePatchClassifier(50).eval().state_dict(), tmp_path / "w.pth")
    for i in range(3):
        _uncalibrated(tmp_path, f"img_{i}.tif")
    widget.open_folder(str(tmp_path / "data"))
    widget.weights.setText(str(tmp_path / "w.pth"))
    widget.batch_scope.setCurrentIndex(widget.batch_scope.findData("shown"))
    widget.batch_detect()
    qtbot.waitUntil(lambda: widget._job is None, timeout=120000)
    assert widget.status.text().startswith("Found candidates in 3 images"), widget.status.text()
    m = widget.ws.manifest()
    assert (m["status"] == "candidates").sum() == 3


def test_help_tooltips_and_explainers(widget, qtbot):
    from qtpy.QtWidgets import QLabel

    from ebmn.ui.help import HELP, gif_path

    assert all(HELP[k][0] for k in HELP)
    for gif in ("pixel_size.gif", "numerical_aperture.gif", "cnn.gif", "circularity.gif", "filters.gif", "pipeline.gif"):
        assert any(gif_path(k) and gif_path(k).name == gif for k in HELP)
    labels = [l for l in widget.findChildren(QLabel) if "ⓘ" in l.text()]
    assert len(labels) >= 12 and all(l.toolTip() for l in labels)
    assert widget.detect_btn.toolTip() and widget.batch_measure_btn.toolTip()
    dlg = widget.show_help("na", "Objective NA")
    assert "n · sin θ" in dlg.text.text() and dlg.movie is not None and dlg.movie.isValid()
    dlg.close()
    dlg = widget.show_help("saving", "Saving")
    assert dlg.movie is None
    dlg.close()


def test_learn_gallery_has_every_animation(widget):
    from ebmn.ui.help import EXPLAINERS, LEARN

    gifs = [g for _t, g, _c in LEARN]
    assert sorted(gifs) == sorted(p.name for p in EXPLAINERS.glob("*.gif"))  # every animation, once
    win = widget.open_learn()
    assert win.topics.count() == len(LEARN) and win.movie is not None and win.movie.isValid()
    assert "Fluorescence" in win.caption.text() and not win.prev_btn.isEnabled()
    win.next_btn.click()
    assert win.topics.currentRow() == 1 and "antibody" in win.caption.text()
    win.show_topic(len(LEARN) - 1)
    assert "Which EBs belong together" in win.caption.text() and not win.next_btn.isEnabled()
    win.close()


def test_filters_preview_and_training_settings(widget, marked_stack):
    from ebmn.config import load_config

    widget.load(str(marked_stack))
    base = load_config("tetrahymena_eb_40x")["preprocess"]
    assert all(widget.filter_settings()[k] == base[k] for k in ("tophat", "dog", "clahe", "gaussian"))
    widget.show_filtered(steps=True)
    names = [l.name for l in widget.viewer.layers if l.name.startswith("Filtered: ")]
    assert names == ["Filtered: input", "Filtered: top-hat", "Filtered: CLAHE", "Filtered: Gaussian blur"]
    assert widget.viewer.layers[-1].name == MARKS
    widget.f_tophat_size.setValue(21)
    widget.f_extra.setCurrentIndex(widget.f_extra.findData("log"))
    widget.show_filtered()
    names = [l.name for l in widget.viewer.layers if l.name.startswith("Filtered: ")]
    assert names == ["Filtered: Gaussian blur", "Filtered: Laplacian of Gaussian"]
    widget.f_for_training.setChecked(True)
    assert widget.ws.settings["filters"]["preprocess"]["tophat"]["se_size"] == 21
    assert widget.ws.settings["filters"]["for_training"] is True


def test_eb_boxes_and_masks(widget, marked_stack):
    import tifffile

    widget.load(str(marked_stack))
    widget.show_eb_boxes()
    assert "Keep FIJIDTAcc's EB images" in widget.status.text()
    d = widget.ws.fijidtacc_dir(marked_stack)
    (d / "smallImgs").mkdir()
    (d / "bigImgs" / "MaskedImgs").mkdir(parents=True)
    boxes = np.random.default_rng(0).integers(0, 4000, (3, 50, 50), dtype=np.uint16)
    tifffile.imwrite(d / "smallImgs" / "markedsmallStack.tif", boxes)
    tifffile.imwrite(d / "bigImgs" / "MaskedImgs" / "markedsmallStack_BW.tif", (boxes > 3000).astype(np.uint8) * 255)
    tifffile.imwrite(d / "bigImgs" / "markedbigStack.tif", boxes)
    found = widget.eb_box_files()
    assert len(found) == 1 and found[0][1].name == "markedsmallStack_BW.tif"
    v = widget.show_eb_boxes()
    assert [l.name for l in v.layers] == ["markedsmallStack", "markedsmallStack_BW", "markedbigStack"]
    v.close()


def test_other_channels_and_luts(widget, marked_stack):
    widget.load(str(marked_stack))
    assert not widget._channel_layers()
    widget.other_channels_btn.setChecked(True)
    layers = widget._channel_layers()
    assert [l.name for l in layers] == ["Ch 1"] and layers[0].blending == "additive"
    assert widget.viewer.layers[-1].name == MARKS  # marks stay on top
    widget.set_lut("fire", layer="DAPI (marked.tif)")
    widget.set_lut("magenta", layer="Ch 1")
    assert widget.viewer.layers["DAPI (marked.tif)"].colormap.name == "fire"
    assert widget.ws.settings["luts"] == {"DAPI": "fire", "Ch 1": "magenta"}
    widget.load(str(marked_stack))  # reopening keeps the channels and colors
    assert widget.viewer.layers["Ch 1"].colormap.name == "magenta"
    assert widget.viewer.layers["DAPI (marked.tif)"].colormap.name == "fire"
    assert "Ch 1" in [widget.lut_layer.itemText(i) for i in range(widget.lut_layer.count())]
    widget.other_channels_btn.setChecked(False)
    assert not widget._channel_layers()


def test_named_channels_dic_underneath_and_side_by_side(widget, tmp_path):
    """Patrick's layout: 1 DIC, DAPI, 4 autofluorescence. DIC goes underneath in gray, names stick per folder."""
    rng = np.random.default_rng(1)
    data = rng.integers(100, 140, (3, 4, 40, 50), dtype=np.uint16)
    data[:, 0] += 1500  # DIC: bright everywhere
    data[1, 2, 18:22, 23:27] += 3000  # an EB in the stain channel
    src = tmp_path / "four.tif"
    luts = [np.stack([np.arange(256) * r, np.arange(256) * g, np.arange(256) * b]).astype(np.uint8)
            for r, g, b in [(1, 1, 1), (0, 1, 0), (1, 0, 0), (0, 0, 1)]]
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron", "LUTs": luts})
    assert stack.file_channel_colors(stack.stack_info(src)) == ["gray", "green", "red", "blue"]
    widget.channel.setValue(2)
    widget.load(str(src))
    assert "50 × 40 px" in widget.dims_label.text() and "3 slices" in widget.dims_label.text()
    assert "4 channels" in widget.dims_label.text()
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"}, hidden=[4])
    assert "1 DIC" in widget.dims_text() and "2 (DAPI, measured)" in widget.dims_text()
    widget.other_channels_btn.setChecked(True)
    names = [l.name for l in widget.viewer.layers]
    assert names[0] == "Ch 1: DIC" and "Ch 4: autofluorescence" in names and "Ch 3" in names
    dic = widget.viewer.layers["Ch 1: DIC"]
    assert dic.colormap.name == "gray" and dic.blending == "opaque"
    assert widget.viewer.layers["Ch 3"].colormap.name == "red"  # file's red reads well next to cyan
    assert widget.viewer.layers["Ch 4: autofluorescence"].colormap.name == "magenta"  # file's blue doesn't
    assert not widget.viewer.layers["Ch 4: autofluorescence"].visible  # left out of the merge
    assert widget._dapi_layer().blending == "additive" and widget._dapi_layer().colormap.name == "cyan"
    widget.set_lut("yellow", layer="Ch 4: autofluorescence")
    assert widget.ws.settings["luts"]["Ch 4"] == "yellow"
    widget.load(str(src))  # names, colors and the merge choice come back
    assert widget.viewer.layers["Ch 4: autofluorescence"].colormap.name == "yellow"
    assert not widget.viewer.layers["Ch 4: autofluorescence"].visible
    dlg = widget.edit_channels()
    dlg.reject()
    dst = widget.channel_panel(z=2, show=False)
    assert dst.exists() and dst.name == "channels_slice2.png"
    # autofluorescence subtracted from the other fluorescence channels, for looking only
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"}, hidden=[], subtract=4)
    names = [l.name for l in widget.viewer.layers]
    assert "Ch 3 − Ch 4" in names and "DAPI − Ch 4 (look only)" in names
    assert "Ch 1: DIC" in names  # DIC is never subtracted
    assert not widget.viewer.layers["DAPI − Ch 4 (look only)"].visible
    assert np.array_equal(np.asarray(widget._dapi_layer().data), widget.dapi)  # measured DAPI stays raw
    assert widget.channel_panel(z=2, show=False).exists()
    widget.other_channels_btn.setChecked(False)
    assert widget._dapi_layer().blending == "translucent" and widget._dapi_layer().colormap.name == "gray"
    assert not widget._channel_layers()


def test_eb_gallery_and_explain_from_own_results(widget, marked_stack, tmp_path, qtbot):
    from ebmn.ui.help import MediaDialog

    widget.load(str(marked_stack))
    widget.explain_selected()
    assert "Measure first" in widget.status.text()
    widget.fiji.setText(str(_fake_fiji(tmp_path)))
    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))  # the fake Fiji
    widget.measure()  # also plays a preview on the first mark while "Fiji" runs
    assert widget._preview_dialog is not None and widget._preview_dialog.movie.isValid()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)  # measuring, then the gallery
    out = widget.ws.image_dir(marked_stack) / "explain"
    assert (out / "eb_gallery.png").exists() and widget._preview_dialog is None
    assert isinstance(widget._media_dialog, MediaDialog)
    widget.table.selectRow(2)
    dst = widget.explain_selected()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert dst.exists() and dst.name == f"EB{int(widget.results.iloc[2]['Mark'])}.gif"
    assert widget._media_dialog.movie is not None and widget._media_dialog.movie.isValid()
    widget.table.selectRow(1)
    widget.explain_btn.click()  # clicked(bool) must not reach explain_selected's row argument
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert (out / f"EB{int(widget.results.iloc[1]['Mark'])}.gif").exists()
    fig = widget.eb_figure(show=False)  # one selected row -> one column; DAPI + the other channel
    assert fig.exists() and fig.name == "eb_figure.png" and "channels 2, 1" in widget.status.text()
    widget.figure_color.setCurrentIndex(1)
    assert widget.ws.settings["figure_colored"] is True and widget.eb_figure(show=False).exists()
    widget.table.clearSelection()
    assert len(widget.figure_rows()) == min(4, len(widget.results))
    widget.make_gallery.setChecked(False)
    assert widget.ws.settings["saving"]["gallery"] is False
    widget.gallery_context.setCurrentIndex(widget.gallery_context.findData(50.0))
    assert widget.ws.settings["gallery_context_um"] == 50.0


def test_marks_gallery_for_review(widget, marked_stack, qtbot):
    widget.load(str(marked_stack))
    widget.gallery_context.setCurrentIndex(widget.gallery_context.findData(20.0))
    dst = widget.show_gallery()  # not measured yet: the marks, for review
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert dst.name == "marks_gallery.png" and dst.exists() and widget._media_dialog.windowTitle().startswith("Marks")


def test_explain_matches_fijidtacc_on_golden_numbers():
    """The outline redrawn from FIJIDTAcc's threshold gives FIJIDTAcc's area (no Watershed)."""
    from ebmn import explain

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:120, :120]
    plane = 300 + 2000 * np.exp(-(((xx - 60) / 7) ** 2 + ((yy - 50) / 6) ** 2) ** 1.5) + 20 * rng.standard_normal((120, 120))
    dapi = np.stack([plane * 0.5, plane, plane * 0.6])
    lines, thr = explain.dta_lines(explain._box_at(plane, 60, 50, 25), 0.17)
    assert len(lines) == 8 and 300 < thr < 2300
    mask = explain.selection(explain._box_at(plane, 60, 50, 25), thr)
    row = pd.Series({"Mark": 1, "Quality": "G", "Area": mask.sum() * 0.17 ** 2, "EB Threshold": thr,
                     "watershed": 0, "Center X": 60.5, "Center Y": 50.5, "Slice": 2, "User Slice": 2})
    v = explain.eb_view(dapi, row, 0.17, z_um=1.0)
    assert v.exact and v.slice == 2 and [z for z, _ in v.slices] == [1, 2, 3]
    pre = explain.preview_row(dapi, 59, 49, 1, 0.17, z_um=1.0)
    assert pre["Slice"] == 2 and abs(pre["Center X"] - 60.5) <= 1 and pre["Quality"] == "preview"


def test_ebs_in_all_channels_flags_a_signal_in_channel_3(widget, tmp_path, qtbot):
    """Lee lab layout: 1 DIC, 2 DAPI, 3 α-pH3S10, 4 autofluorescence. An EB lit up in channel 3 is flagged."""
    zz, yy, xx = np.mgrid[:5, :100, :100]
    spot = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 30 - (zz - 2) ** 2 / 2)  # noqa: E731
    data = np.zeros((5, 4, 100, 100), np.uint16)
    data[:, 0] = 1500
    data[:, 1] = 100 + 3000 * (spot(30, 30) + spot(70, 70))
    data[:, 2] = 200 + 2000 * spot(70, 70)
    data[:, 3] = 300
    src = tmp_path / "four.tif"
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    widget.channel.setValue(2)
    widget.load(str(src))
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"})
    assert widget.check_channel.currentData() == 3  # the stain, not DIC, DAPI or autofluorescence
    res = pd.DataFrame([{"Mark": m, "Quality": "G", "Area": 1.0, "EB Threshold": 1200.0, "watershed": 0,
                         "circularity": 0.9, "Center X": x + 0.5, "Center Y": x + 0.5, "Slice": 3,
                         "User Slice": 3, "1st Radius um": 0.9} for m, x in ((1, 30), (2, 70))])
    widget.show_results(res)
    dst = widget.eb_channels(show=False)
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    assert dst.exists() and (widget.ws.image_dir(src) / "channel_check.csv").exists()
    assert widget.flagged_marks() == {"2"} and "Signal in channel 3 at EB 2" in widget.status.text()
    assert widget.table.item(1, 0).foreground().color().name() == "#ff6b6b"
    widget.check_ratio.setValue(20.0)  # stricter: nothing flagged
    assert widget.flagged_marks() == set() and widget.ws.settings["check_ratio"] == 20.0
    widget.load(str(src))  # the saved check comes back with the results
    widget.check_ratio.setValue(1.5)
    assert widget.flagged_marks() == {"2"}


def _mic_stack(tmp_path):
    """Lee lab layout with two DAPI bodies; the one at (70, 70) also lights up channel 3 (a mitotic MIC)."""
    zz, yy, xx = np.mgrid[:5, :100, :100]
    spot = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 30 - (zz - 2) ** 2 / 2)  # noqa: E731
    data = np.zeros((5, 4, 100, 100), np.uint16)
    data[:, 0] = 1500
    data[:, 1] = 100 + 3000 * (spot(30, 30) + spot(70, 70))
    data[:, 2] = 200 + 2000 * spot(70, 70)
    data[:, 3] = 300
    src = tmp_path / "mic.tif"
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    return src


def test_mic_check_makes_a_mitotic_micronucleus_a_bad_eb(widget, tmp_path, qtbot):
    src = _mic_stack(tmp_path)
    widget.channel.setValue(2)
    widget.load(str(src))
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"})
    assert widget.mic_check.isChecked() and widget.mic_settings() == (3, 1.5)
    res = pd.DataFrame([{"Mark": m, "Quality": "G", "Area": 1.0, "EB Threshold": 1200.0, "watershed": 0,
                         "circularity": 0.9, "Center X": x + 0.5, "Center Y": x + 0.5, "Slice": 3,
                         "User Slice": 3, "1st Radius um": 0.9} for m, x in ((1, 30), (2, 70))])
    widget.show_results(res)
    widget.eb_channels(show=False)
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    saved = widget.ws.load_results(src)
    assert list(saved["Quality"]) == ["G", "B"] and list(saved["FIJIDTAcc Quality"]) == ["G", "G"]
    assert saved["MIC check"][0] == "ok" and saved["MIC check"][1].startswith("MIC: ch3")
    assert list(saved["Area"]) == [1.0, 1.0]  # FIJIDTAcc's numbers are not touched
    assert widget.table.item(1, 1).text() == "B" and "mitotic" in widget.status.text()
    widget.check_ratio.setValue(20.0)  # stricter: FIJIDTAcc's verdict is back
    assert list(widget.ws.load_results(src)["Quality"]) == ["G", "G"]
    widget.check_ratio.setValue(1.5)
    widget.mic_check.setChecked(False)  # off: no MIC columns, still flagged in red for a look
    t = widget.ws.load_results(src)
    assert list(t["Quality"]) == ["G", "G"] and "MIC check" not in t and widget.flagged_marks() == {"2"}
    assert widget.ws.settings["mic_check"] is False


def test_measuring_runs_the_mic_check(widget, tmp_path, qtbot):
    """Python engine on real marks: the body lit up in channel 3 comes out bad, the other as FIJIDTAcc says."""
    src = _mic_stack(tmp_path)
    widget.channel.setValue(2)
    widget.load(str(src))
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"})
    widget.engine.setCurrentIndex(widget.engine.findData("python"))
    widget.show_while_measuring.setChecked(False)
    widget.viewer.layers[MARKS].data = np.array([[2.0, 30.0, 30.0], [2.0, 70.0, 70.0]])  # z, y, x
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=120000)
    t = widget.ws.load_results(src)
    assert "MIC check" in t, widget.status.text()
    mic = t["MIC check"].astype(str).str.startswith("MIC")
    assert mic.sum() == 1 and (t.loc[mic, "Quality"] == "B").all()
    assert float(t.loc[mic, "Center X"].iloc[0]) > 50
    assert (widget.ws.image_dir(src) / "channel_check.csv").exists()


def test_saturated_pixels_in_the_eb_box_or_the_selection(widget, tmp_path, qtbot):
    """The Settings choice: the EB box unless changed, remembered with the output folder, used by the next
    measurement (one image or a batch); Fiji can only look in the box."""
    z, y, x = np.mgrid[0:9, 0:80, 0:80]
    dapi = np.round(100 + 2500 * np.exp(-((x - 40) ** 2 + (y - 40) ** 2) / 12.5 - (z - 4) ** 2 / 2.0)).astype(np.uint16)
    dapi[4, 50, 62] = 4095  # beside the EB, in its box
    src = tmp_path / "sat.tif"
    tifffile.imwrite(src, np.stack([np.zeros_like(dapi), dapi], axis=1), imagej=True, resolution=(1 / 0.1453, 1 / 0.1453),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    widget.channel.setValue(2)
    widget.load(str(src))
    widget.show_while_measuring.setChecked(False)
    widget.viewer.layers[MARKS].data = np.array([[4.0, 40.0, 40.0]])

    def quality(measure):
        measure()
        qtbot.waitUntil(lambda: widget._job is None, timeout=120000)
        t = widget.ws.load_results(src)
        return t["Quality"][0], "Saturation check" in t

    assert widget.saturation.currentData() == "box"
    assert quality(widget.measure) == ("S", False)
    widget.saturation.setCurrentIndex(widget.saturation.findData("selection"))
    assert "Measure again" in widget.status.text()  # results on screen were made with the other choice
    assert quality(widget.measure) == ("G", True)
    widget.batch_scope.setCurrentIndex(widget.batch_scope.findData("shown"))
    widget.images = [src]
    widget._refresh_list()
    widget.saturation.setCurrentIndex(widget.saturation.findData("box"))
    assert quality(widget.batch_measure) == ("S", False)
    widget.saturation.setCurrentIndex(widget.saturation.findData("selection"))
    assert quality(widget.batch_measure) == ("G", True)

    root = widget.ws.root
    widget.saturation.setCurrentIndex(widget.saturation.findData("box"))
    widget.ws.save_settings(saturation_check="selection")
    widget.set_workspace(str(root))
    assert widget.saturation.currentData() == "selection"

    widget.engine.setCurrentIndex(widget.engine.findData("fiji"))
    widget.fiji.setText("fiji")
    widget.measure()
    assert widget._job is None and "EB box" in widget.status.text() and "Python" in widget.status.text()


def test_measure_all_marked_uses_premarked_tiffs(widget, marked_stack, tmp_path, monkeypatch):
    import ebmn.batch as batch

    widget.load(str(marked_stack))  # opens the workspace; marks only in the file
    (widget.ws.image_dir(marked_stack) / "marks.csv").unlink(missing_ok=True)
    seen = {}
    monkeypatch.setattr(batch, "_measure_chunks", lambda ws, todo, *a: seen.update(todo=todo))
    batch.measure_images(widget.ws, [marked_stack], widget.cfg, calibration=lambda p: {})
    assert len(seen["todo"]) == 1 and len(seen["todo"][0][2]) == len(stack.read_marks(marked_stack)) > 0


def test_measure_all_marked_runs_the_mic_check(widget, tmp_path, qtbot):
    import ebmn.batch as batch

    src = _mic_stack(tmp_path)
    widget.channel.setValue(2)
    widget.load(str(src))
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"})
    widget.viewer.layers[MARKS].data = np.array([[2.0, 30.0, 30.0], [2.0, 70.0, 70.0]])
    widget.save_marks()
    cfg = {**widget.cfg, "image": {**widget.cfg["image"], "dapi_channel": 2},
           "fijidtacc": {**widget.cfg.get("fijidtacc", {}), "engine": "python"}}
    rep = batch.measure_images(widget.ws, [src], cfg, calibration=lambda p: {},
                               after=widget._mic_for_measure())
    assert rep.done and not rep.notes, rep.text("Measured")
    t = widget.ws.load_results(src)
    assert t["MIC check"].astype(str).str.startswith("MIC").sum() == 1
    s = pd.read_csv(widget.ws.results_dir / "summary.csv")
    assert int(s["mitotic_MIC"].iloc[0]) == 1


def test_cells_find_fix_save(widget, tmp_path, qtbot):
    """Find cells, fix one by hand on the Cells layer, save: EBs per cell, reloaded with the image."""
    from ebmn.ui.widget import CELL_COUNTS, CELLS
    from test_cells import PX, made_up_cells

    dapi, pts, truth = made_up_cells()
    data = tmp_path / "data"
    data.mkdir()
    img = data / "cells.tif"
    tifffile.imwrite(img, dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron"})
    widget.channel.setValue(1)
    widget.open_folder(str(data))
    widget.load(str(img))
    widget.ws.save_marks(img, pts)
    widget.load(str(img))
    assert widget.cell_source.count() == 1  # one channel: DAPI only
    widget.find_cells()
    qtbot.waitUntil(lambda: widget._job is None and CELLS in widget.viewer.layers, timeout=60000)
    lay = widget.viewer.layers[CELLS]
    assert lay.data.max() == 3 and lay.scale[-1] == pytest.approx(PX)
    texts = list(widget.viewer.layers[CELL_COUNTS].features["text"])
    assert sorted(int(t.split(": ")[1].split()[0]) for t in texts) == [1, 1, 2]
    # fix by hand: merge the pair (paint cell 2 as cell 1)
    one, two = lay.data[70, 60], lay.data[70, 104]
    d = lay.data.copy()
    d[d == two] = one
    lay.data = d
    table = widget.save_cells()
    assert len(table) == 2 and sorted(table["ebs_marked"]) == [1, 3]
    assert "Saved 2 cells" in widget.cells_note.text()
    widget.load(str(img))  # saved cells come back with the image
    assert widget.viewer.layers[CELLS].data.max() == 2


def test_whole_cells_found_measured_and_shown(widget, tmp_path, qtbot):
    """With a DIC channel the app outlines whole cells by itself; the batch button measures MACs and MICs and shows them."""
    from ebmn.ui.widget import CELLS, NUCLEI
    from test_whole import PX, picture

    dic, dapi, _ = picture([(30, 25), (65, 28), (45, 58)])
    img = tmp_path / "a.tif"
    tifffile.imwrite(img, np.stack([dic, dapi, np.full_like(dapi, 50)], 1), imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron", "spacing": 1.0})
    widget.channel.setValue(2)
    widget.open_folder(str(tmp_path))
    widget.load(str(img))
    assert widget.cell_source.currentData() == ("whole", None)
    widget.find_cells()
    qtbot.waitUntil(lambda: widget._job is None and CELLS in widget.viewer.layers, timeout=60000)
    assert widget.viewer.layers[CELLS].data.max() == 3
    widget.save_cells()
    saved = widget.ws.cells_path(img).read_bytes()
    widget.batch_scope.setCurrentIndex(widget.batch_scope.findData("shown"))
    widget.batch_whole()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    t = pd.read_csv(widget.ws.results_dir / "whole_cells.csv")
    assert len(t) == 3 and (t["macs"] == 1).all()
    assert widget.ws.cells_path(img).read_bytes() == saved
    for name, _ in NUCLEI.values():
        assert widget.viewer.layers[name].data.max() == 3
    assert widget.viewer.layers.selection.active.name not in [n for n, _ in NUCLEI.values()]


def test_review_window_ebs(widget, tmp_path, qtbot):
    """Review EBs: quality, MIC check and a fixed selection, saved with the reviewer's name; the answer key."""
    from ebmn.review import Review
    from ebmn.ui.review import EBRow, SelectionDialog

    src = _mic_stack(tmp_path)
    widget.channel.setValue(2)
    widget.open_folder(str(tmp_path))
    widget.load(str(src))
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"})
    res = pd.DataFrame([{"Mark": m, "Quality": "G", "Area": 1.0, "EB Threshold": 1200.0, "watershed": 0,
                         "circularity": 0.9, "Center X": x + 0.5, "Center Y": x + 0.5, "Slice": 3,
                         "User X": x + 0.5, "User Y": x + 0.5, "User Slice": 3} for m, x in ((1, 30), (2, 70))])
    widget.show_results(res)
    widget.eb_channels(show=False)
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)

    win = widget.open_review()
    assert "No review sample" in win.status.text()
    win.scope.setCurrentIndex(win.scope.findData("image"))
    assert len(win.rows) == 2 and all(isinstance(r, EBRow) for r in win.rows)
    assert not win.rows[0].mic_row.isHidden() and "MIC check" in win.rows[1].title.text()
    scroll_through(win)
    assert win.rows[0]._pix.width() > 600  # measured slice, z slices, ch3 (full size; shown shrunk on a narrow window)
    assert sorted(win._channel_widgets) == [1, 2, 3, 4] and not win._channel_widgets[2][0].isEnabled()
    assert win._channel_widgets[1][0].isChecked() and win._channel_widgets[3][0].isChecked()  # DIC + MIC check
    w0 = win.rows[0]._pix.width()
    win._channel_widgets[1][0].setChecked(False)  # no DIC tile
    scroll_through(win)
    assert win.rows[0]._pix.width() < w0 and widget.ws.settings["review_channels"] == [3]
    win._channel_widgets[3][1].setCurrentText("yellow")
    assert widget.ws.settings["review_colors"]["3"] == "yellow"
    # long channel names go on more lines, so the window still fits a 1536 px laptop screen (it was 1638 wide)
    widget.set_channel_names({1: "DIC transmitted light", 3: "pH3S10 (mitotic MIC)", 4: "autofluorescence 488 nm"})
    win._build_channels()
    from qtpy.QtWidgets import QApplication

    QApplication.processEvents()
    win.layout().activate()
    assert win.minimumSizeHint().width() < 1000  # 1217 when the channels sat on one line
    widget.set_channel_names({1: "DIC", 4: "autofluorescence"})
    win._build_channels()
    # one image per page, with its overview; markers can be changed
    assert "Image 1 of 1" in win.page_label.text()
    ov = win.overview_picture(widget.ws.image_id(src))
    assert ov.size[0] > 600
    dlg = win.edit_markers()
    dlg.set("eb", color="#00ff00", shape="circle", size=9)
    st = win.style()
    assert st["eb"]["color"] == "#00ff00" and st["eb"]["shape"] == "circle" and st["mic"]["shape"] == "circle"
    assert "○</span> EB" in win._key_labels[1][0].text() and widget.ws.settings["review_markers"]["eb"]["size"] == 9
    dlg.reset()
    assert win.style()["eb"]["shape"] == "cross"
    win.reviewer.setText("Patrick")
    win._reviewer_changed()
    win._key("quality", "B")          # first EB: G -> B, moves on
    assert win.current == 1
    win._key("mic", "not MIC")        # second: the ch3 spot is not a MIC
    dlg = win.fix_selection(win.rows[1])
    assert isinstance(dlg, SelectionDialog)
    dlg.thr.setValue(1800.0)
    dlg.use_threshold()
    r = Review(widget.ws)
    iid = widget.ws.image_id(src)
    assert r.eb(iid, 1)["quality"] == "B" and r.eb(iid, 1)["reviewer"] == "Patrick"
    assert r.eb(iid, 2)["mic"] == "not MIC" and r.eb(iid, 2)["selection"] == "threshold"
    assert 0 < float(r.eb(iid, 2)["area_um2"]) and "Selections: 0 ok, 1 fixed" in win.status.text()
    t = r.with_reviews(widget.ws.collect_results())
    assert t["Reviewed Quality"].tolist() == ["B", "G"]  # mark 2 back to FIJIDTAcc's G
    win._key("quality", "G")
    out = win.export_labels(str(tmp_path / "labels.csv"))
    lab = pd.read_csv(out)
    assert lab["quality"].tolist() == ["B", "G"] and "ebmn tune" in win.status.text()
    assert len(r.audit_log()) >= 5
    win.blind.setChecked(True)
    assert "FIJIDTAcc:" not in win.rows[0].title.text()

    s = win.make_sample(n=2, seed=0)
    assert len(s) == 2 and win.scope.currentData() == "sample" and len(win.rows) == 2
    win.save_tables()
    assert (widget.ws.root / "results" / "reviewed_results.csv").exists()


def test_review_window_cells(widget, tmp_path, qtbot):
    """Review cells: MAC / MIC counts, keep / exclude, outline fixed in the viewer."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from ebmn.review import Review
    from ebmn.ui.review import CellRow
    from test_cells import PX, made_up_cells

    dapi, pts, truth = made_up_cells()
    data = tmp_path / "data"
    data.mkdir()
    img = data / "cells.tif"
    tifffile.imwrite(img, dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron"})
    widget.channel.setValue(1)
    widget.open_folder(str(data))
    widget.load(str(img))
    widget.ws.save_marks(img, pts)
    widget.load(str(img))
    widget.find_cells()
    qtbot.waitUntil(lambda: widget._job is None and "Cells" in widget.viewer.layers, timeout=60000)
    widget.save_cells()
    (widget.ws.image_dir(img) / "nuclei.csv").unlink()  # as saved before MICs were counted

    win = widget.open_review()
    win.scope.setCurrentIndex(win.scope.findData("image"))
    win.tabs.setCurrentIndex(1)
    rows = win.cell_area.widget().findChildren(CellRow)
    assert len(rows) == 3 and (widget.ws.image_dir(img) / "nuclei.csv").exists()
    assert rows[0].pic.pixmap().width() > 200 and rows[0].macs.value() == 1
    # scrolling the list over a count box never changes it
    from qtpy.QtCore import QPoint, QPointF
    from qtpy.QtGui import QWheelEvent

    def wheel(w):
        ev = QWheelEvent(QPointF(5, 5), QPointF(w.mapToGlobal(QPoint(5, 5))), QPoint(0, 0), QPoint(0, -120),
                         Qt.NoButton, Qt.NoModifier, Qt.ScrollEnd, False)
        QApplication.sendEvent(w, ev)

    wheel(rows[0].macs)
    rows[0].macs.setFocus()  # also after a click into it (it keeps the focus)
    wheel(rows[0].macs)
    assert rows[0].macs.value() == 1 and Review(widget.ws).cell(widget.ws.image_id(img), int(rows[0].row["cell"])) == {}
    # a MAC count of 0: orange (changed from the automatic 1), warned, and left out of "All good"
    rows[2].macs.setValue(0)
    t = rows[2].counts.text()
    assert "No MAC" in t and "found 1" in t
    rows[0].k_btns[1].click()
    rows[0].mics.setValue(2)
    win.fix_cell(rows[1])
    lay = widget.viewer.layers["Cells"]
    assert lay.selected_label == int(rows[1].row["cell"]) and lay.mode == "paint"
    win.save_cell_fix(rows[1])
    r = Review(widget.ws)
    iid = widget.ws.image_id(img)
    c0, c1 = int(rows[0].row["cell"]), int(rows[1].row["cell"])
    assert r.cell(iid, c0)["keep"] == "exclude" and r.cell(iid, c0)["micronuclei"] == "2"
    assert r.cell(iid, c1)["outline"] == "fixed"
    q = r.cells_queue([iid]).set_index("cell")
    assert not bool(q.loc[c0, "counted"]) and q.loc[c0, "micronuclei_final"] == 2
    c2 = int(rows[2].row["cell"])
    r.accept_cells(r.cells_queue([iid]))
    assert r.cell(iid, c2).get("keep", "") == ""  # 0 MACs: not accepted by "All good"
    # MICs slice by slice: starts from the automatic ones (each on its brightest slice); a click on a mark takes
    # it away, a click elsewhere marks one on the slice shown; Save sets the counts
    from ebmn.review import mic_points
    from ebmn.ui.review import CellSlicesDialog

    rows = win.cell_area.widget().findChildren(CellRow)
    row1 = next(x for x in rows if int(x.row["cell"]) == c1)
    dlg = win.find_mics(row1)
    assert isinstance(dlg, CellSlicesDialog) and dlg.source == "found automatically"
    n0 = len(dlg.points)
    assert n0 == int(row1.row["micronuclei"]) and "Save: " in dlg.save_btn.text()
    s = dlg.SIZE / dlg.box[2]
    if n0:
        p = dlg.points.iloc[0]
        dlg.zs.setValue(int(p["slice"]))
        dlg.click((p["x"] - dlg.box[0]) * s, (p["y"] - dlg.box[1]) * s)  # take it away
        assert len(dlg.points) == n0 - 1
    dlg.clear()
    assert "No MIC yet" in dlg.info.text()
    dlg.zs.setValue(2)
    dlg.click(dlg.SIZE / 2, dlg.SIZE / 2)
    dlg.kind_btns["mitotic"].setChecked(True)
    dlg.zs.setValue(4)
    dlg.click(dlg.SIZE / 3, dlg.SIZE / 3)
    dlg.save()
    r = Review(widget.ws)
    assert r.cell(iid, c1)["micronuclei"] == "2" and r.cell(iid, c1)["mitotic_mics"] == "1"
    pts = mic_points(widget.ws, iid, c1)
    assert sorted(pts["slice"].astype(int)) == [2, 4] and sorted(pts["kind"]) == ["MIC", "mitotic"]
    dlg = win.find_mics(row1)
    assert dlg.source == "your marks" and len(dlg.points) == 2
    # looking at the signal never changes a mark: zoom, pan, read-out, levels, line profile
    before = dlg.points.copy()
    side = dlg.view[2]
    dlg.zoom_at(dlg.SIZE / 2, dlg.SIZE / 2, 120)
    assert dlg.view[2] < side
    dlg.press(10, 10, False)
    dlg.move(30, 30)
    dlg.release(30, 30)
    dlg.move(dlg.SIZE / 2, dlg.SIZE / 2)
    assert "DAPI" in dlg.readout.text() and "z " in dlg.readout.text()
    dlg.white.setValue(500)
    dlg.black.setValue(100)
    dlg.auto_levels()
    assert dlg.white.value() == 1000 and dlg.black.value() == 0
    dlg.kind_btns["look"].setChecked(True)
    assert dlg.press(dlg.SIZE / 4, dlg.SIZE / 4, True)
    dlg.move(dlg.SIZE * 3 / 4, dlg.SIZE * 3 / 4)
    dlg.release(dlg.SIZE * 3 / 4, dlg.SIZE * 3 / 4)
    assert dlg.line is not None and not dlg.profile.isHidden()
    dlg.click(dlg.SIZE / 2, dlg.SIZE / 2)
    pd.testing.assert_frame_equal(dlg.points, before)
    dlg.reset_view()
    assert dlg.view == list(dlg.box)
    dlg.reject()
    # a MIC-like spot on an EB mark is not counted automatically: flagged "EB or MIC?", one click counts it
    f = widget.ws.image_dir(img) / "nuclei.csv"
    nuc = pd.read_csv(f)
    mac = nuc[(nuc["kind"] == "MAC") & (nuc["cell"] == c1)].iloc[0]
    nuc.loc[len(nuc)] = {"kind": "MIC", "x": mac["x"] + 6, "y": mac["y"], "cell": c1, "mac": mac["mac"],
                         "area_um2": np.nan, "contrast": 0.5, "counted": False, "where": "MAC edge",
                         "note": "at an EB mark"}
    nuc.to_csv(f, index=False)
    win.image_data(iid).cells_changed()
    row1.refresh()
    assert row1.n_ask == 1 and "EB or MIC?" in row1.counts.text()
    dlg = win.find_mics(row1)
    assert len(dlg._open()) == 1 and "EB or MIC?" in dlg.info.text()
    ask = dlg._open().iloc[0]
    dlg.click((ask["x"] - dlg.box[0]) * s, (ask["y"] - dlg.box[1]) * s)
    assert len(dlg._open()) == 0 and len(dlg.points) == 3
    dlg.save()
    assert Review(widget.ws).cell(iid, c1)["micronuclei"] == "3"
    from ebmn.groups import Groups

    g = Groups(widget.ws.root)
    g.assign("WT/replicate 1", [iid])
    per_image, per_group = r.counts()
    im = per_image.set_index("image_id").loc[iid]
    assert im["cells_found"] == 3 and im["cells_excluded_in_review"] == 1 and im["cells_counted"] <= 2
    assert set(per_group["group"]) == {"WT", "WT/replicate 1"} and per_group["cells_excluded"].tolist() == [im["cells_excluded"]] * 2
    assert (widget.ws.root / "results" / "review_counts_groups.csv").exists()


def test_review_add_missed_eb(widget, marked_stack, qtbot):
    """An EB nobody marked: add it from the review window, measure again, logged and kept numbering."""
    from ebmn.review import Review

    widget.load(str(marked_stack))
    widget.fiji.setText("")
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    iid = widget.ws.image_id(marked_stack)
    before = widget.ws.load_results(marked_stack)
    assert len(before) == 2
    win = widget.open_review()
    win.measure_added(iid)  # nothing added yet: says so
    assert "No new marks" in win.status.text()
    win.add_eb(iid, 20.0, 20.0)
    marks = widget.viewer.layers[MARKS]
    assert marks.mode == "add"
    new = marks.data[0].copy()
    new[1:] = new[1:] + 6  # a few pixels away from mark 1
    marks.data = np.vstack([marks.data, new[None]])
    win.measure_added(iid)
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    after = widget.ws.load_results(marked_stack)
    assert len(after) == 3, widget.status.text()
    assert (after["User X"].iloc[:2].to_numpy() == before["User X"].to_numpy()).all()  # numbers kept
    assert Review(widget.ws).eb(iid, 3)["note"] == "added in review"
    assert "added EB" in win.status.text()


def test_review_window_all_good_sync_cell_tools_and_saved_stacks(widget, tmp_path, qtbot):
    """All good (EBs and cells), the two tabs following each other, split / merge in one click, saved EB stacks."""
    from ebmn.review import Review
    from ebmn.ui.review import CellRow
    from test_cells import PX, made_up_cells

    dapi, pts, truth = made_up_cells()
    data = tmp_path / "data"
    data.mkdir()
    img = data / "cells.tif"
    tifffile.imwrite(img, dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron", "spacing": 1.0})
    widget.channel.setValue(1)
    widget.open_folder(str(data))
    widget.load(str(img))
    widget.ws.save_marks(img, pts)
    widget.load(str(img))
    widget.measure()
    qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
    iid = widget.ws.image_id(img)
    assert (widget.ws.eb_stacks_dir(img) / "eb_index.csv").exists()  # saved when measuring
    widget.find_cells()
    qtbot.waitUntil(lambda: widget._job is None and "Cells" in widget.viewer.layers, timeout=60000)
    widget.save_cells()

    win = widget.open_review()
    win.scope.setCurrentIndex(win.scope.findData("image"))
    assert len(win.rows) == 4 and win.image_data(iid).saved is not None
    assert win.rows[0].stack_btn.isEnabled()
    v = win.open_eb_stack(win.rows[0].row)
    assert "FIJIDTAcc selection" in v.layers and v.layers["FIJIDTAcc selection"].data.max() == 1
    v.close()
    # EB -> its cell on the Cells tab
    eb = win.rows[0]
    win.select_eb(eb)
    win.tabs.setCurrentIndex(1)
    cur = [r for r in win.cell_rows if "solid" in r.styleSheet()]
    assert len(cur) == 1 and cur[0].key[1] == eb.cell
    # cell -> its EBs on the EBs tab
    other = next(r for r in win.cell_rows if r.key[1] != eb.cell and int(r.row["ebs_marked"]))
    win.go_to_ebs(iid, other.key[1])
    assert win.tabs.currentIndex() == 0 and win.rows[win.current].cell == other.key[1]
    # All good: EBs
    scroll_through(win)
    win.all_good_ebs()
    r = Review(widget.ws)
    assert all(r.eb(iid, k).get("selection") == "ok" for k in range(1, 5))
    assert (r.audit_log()["note"] == "All good").sum() >= 8
    # All good: cells (no flags here: all kept)
    win.tabs.setCurrentIndex(1)
    win.all_good_cells()
    r = Review(widget.ws)
    assert all(r.cell(iid, c).get("keep") == "keep" for c in (1, 2, 3))
    # tick the image as finished for the cell model; it then shows up in that scope
    from ebmn import masks

    win.turn_cells(0)
    win.finished.setChecked(True)
    assert masks.images(widget.ws).set_index("image_id").loc[iid, "done"] and "1 of 1" in win.status.text()
    assert Review(widget.ws).audit_log()["field"].iloc[-1] == "cell outlines finished"
    win.scope.setCurrentIndex(win.scope.findData("cell_model"))
    assert win.cell_image_ids() == [iid] and win.finished.isChecked()
    # merge the pair in one click, then split it again
    rows = win.cell_area.widget().findChildren(CellRow)
    pair = next(x for x in rows if x.merge_with.count())
    a, b = pair.key[1], pair.merge_with.currentData()
    win.edit_cell(pair, "merge", other=b)
    labels = tifffile.imread(widget.ws.image_dir(img) / "cells.tif")
    assert b not in np.unique(labels) and len(win.cells) == 2
    assert Review(widget.ws).cell(iid, a)["outline"] == "fixed" and Review(widget.ws).cell(iid, b) == {}
    merged = next(x for x in win.cell_rows if x.key[1] == a)
    win.edit_cell(merged, "split")
    labels = tifffile.imread(widget.ws.image_dir(img) / "cells.tif")
    assert len(np.unique(labels)) == 4 and "MACs" in win.status.text()
    assert widget.viewer.layers["Cells"].data.max() == labels.max()  # the open viewer follows
    log = Review(widget.ws).audit_log()
    assert log.loc[log["field"] == "edit", "new"].tolist() == ["merged", "split"]


def test_drag_points_on_a_cell(widget, marked_stack):
    from ebmn.ui import outline
    from ebmn.ui.widget import CELLS

    widget.load(str(marked_stack))
    labels = np.zeros((64, 80), np.int32)
    labels[10:40, 10:40] = 1
    labels[20:50, 50:75] = 2
    widget._show_cells(labels)
    widget.viewer.layers[CELLS].selected_label = 1
    widget.cell_points()
    layer = widget.viewer.layers[outline.POINTS_LAYER]
    assert layer.mode == "direct" and layer.selected_data == {0}
    pts = np.asarray(layer.data[0])
    assert np.allclose(np.asarray(outline.preview(layer)), labels)  # untouched points: the same cell
    # drag the points on the right edge 6 px further right; the Cells layer follows when they are let go
    right = pts[:, 1] > 39
    pts[right, 1] += 6
    layer.data = [pts]
    cells_now = np.asarray(widget.viewer.layers[CELLS].data)
    assert (cells_now == 1).sum() > (labels == 1).sum() and cells_now[25, 43] == 1
    assert ((cells_now == 2) == (labels == 2)).all()
    widget.cell_points(done=True)
    assert outline.POINTS_LAYER not in widget.viewer.layers
    assert (np.asarray(widget.viewer.layers[CELLS].data) == 1).sum() == (cells_now == 1).sum()
    # cancel puts the cell back
    widget.cell_points()
    layer = widget.viewer.layers[outline.POINTS_LAYER]
    layer.data = [np.asarray(layer.data[0]) + (0, 5)]
    outline.stop(widget, undo=True)
    assert (np.asarray(widget.viewer.layers[CELLS].data) == cells_now).all()


def test_review_tabs_follow_where_you_are_and_cells_are_whole(widget, marked_stack, tmp_path, qtbot):
    """Next / All good / paging move both tabs together (not back to the last click); cells have no holes."""
    import shutil

    import tifffile

    from ebmn.review import make_sample

    folder = tmp_path / "imgs"
    folder.mkdir()
    for name in ("a", "b", "c"):
        shutil.copy(marked_stack, folder / f"{name}.tif")
    widget.open_folder(str(folder))
    widget.engine.setCurrentIndex(widget.engine.findData("python"))
    labels = np.zeros((64, 80), np.int32)
    labels[5:60, 5:40] = 1
    labels[25:36, 15:26] = 0  # a hole, with EB 1 (x 20, y 30) in it
    labels[5:30, 45:78] = 2
    for name in ("a", "b", "c"):
        widget.load(str(folder / f"{name}.tif"))
        widget.measure()
        qtbot.waitUntil(lambda: widget._job is None, timeout=60000)
        widget._show_cells(labels)
        widget.save_cells()
        saved = tifffile.imread(widget.ws.root / "images" / widget.ws.image_id(widget.path) / "cells.tif")
        assert saved[30, 20] == 1 and (saved == 1).sum() == 55 * 35  # whole: the hole is part of the cell
    make_sample(widget.ws, 6, max_per_image=2)
    # a cells.tif saved by an older version, with its hole: the review fills it and recounts (numbers kept)
    iid_c = widget.ws.image_id(folder / "c.tif")
    tifffile.imwrite(widget.ws.root / "images" / iid_c / "cells.tif", labels.astype("uint16"), imagej=True)
    rw = widget.open_review()
    rw.scope.setCurrentIndex(rw.scope.findData("sample"))
    rw.reload()
    eb_images = list(dict.fromkeys(p[0] for p in rw._pages()))
    assert len(eb_images) == 3
    # fits a 1536 x 864 laptop screen (Windows fonts are wider: keep a margin); rows scroll sideways
    assert rw.minimumSizeHint().width() < 1000
    # each row's buttons are never cut off, and on a narrow window the pictures shrink so the row fits
    rw.resize(1000, 800)
    rw.show()
    qtbot.wait(50)
    for area, rows in ((rw.eb_area, rw.rows), (rw.cell_area, rw.cell_rows) if rw.cell_rows else (None, [])):
        for r in rows:
            assert r.holder.width() >= r.holder.minimumSizeHint().width()
            assert r.sizeHint().width() <= area.viewport().width()
    rw.tabs.setCurrentIndex(1)
    assert rw.cell_image_ids() == eb_images  # same order on both tabs
    for r in rw.cell_rows:
        assert r.holder.width() >= r.holder.minimumSizeHint().width()
        assert r.sizeHint().width() <= rw.cell_area.viewport().width()
    rw.tabs.setCurrentIndex(0)

    rw.select_eb(rw.rows[0])
    rw.turn(1)
    assert rw._pages()[rw.page][0] == eb_images[1]
    rw.tabs.setCurrentIndex(1)  # the Cells tab opens at the image the EBs tab is on now, not the clicked one
    assert rw.cell_page == 1
    rw.tabs.setCurrentIndex(0)
    assert rw._pages()[rw.page][0] == eb_images[1]  # and back: not backwards
    scroll_through(rw)
    rw.all_good_ebs()
    assert rw._pages()[rw.page][0] == eb_images[2]
    rw.tabs.setCurrentIndex(1)
    assert rw.cell_page == 2
    # every image's cells have been shown now: the old one with a hole was filled and recounted
    assert not (tifffile.imread(widget.ws.root / "images" / iid_c / "cells.tif") == 0)[25:36, 15:26].any()
    cells_c = pd.read_csv(widget.ws.root / "images" / iid_c / "cells.csv")
    assert int(cells_c.loc[cells_c["cell"] == 1, "ebs_marked"].iloc[0]) == 1  # EB 1 in the hole now counts
    rw.turn_cells(-1)  # paging the cells: the EBs tab follows
    rw.tabs.setCurrentIndex(0)
    assert rw._pages()[rw.page][0] == eb_images[1]
    # the next image is read while this one is looked at (idle steps); nothing breaks when you move on
    qtbot.wait(1500)
    assert len(rw._data) >= 2
    rw.tabs.setCurrentIndex(1)
    row = rw.cell_rows[0]
    assert "EBs" in row.counts.text() and "mitotic" in row.counts.text()
    row.mitotic.setValue(3)  # a corrected mitotic MIC count is kept, logged and in the slim table
    assert rw.review.cell(*row.key)["mitotic"] == "3"
    assert "mitotic 3" in row.counts.text()
    from ebmn.review import slim_cells

    slim = slim_cells(rw.review.cells_queue([row.key[0]]))
    assert int(slim.loc[slim["cell"] == row.key[1], "mitotic_mics"].iloc[0]) == 3


def test_loading_window_shows_progress_and_closes(qtbot):
    from qtpy.QtWidgets import QApplication

    from ebmn.ui import loading

    titles = lambda: [w for w in QApplication.topLevelWidgets() if w.isVisible() and w.windowTitle() == "ebmn: loading"]  # noqa: E731
    loading.step("nothing open: does nothing")
    with loading.Loading("Opening the review…", now=True) as ld:
        loading.step("Checking saved cells", 3, 10)
        assert ld.dlg is not None and "3 of 10" in ld.dlg.labelText() and ld.dlg.value() == 3
        assert titles()

        @loading.while_("Drawing the cells…")
        def inner():
            assert len(titles()) == 1  # inside another one: a line in it, not a second window
            return 7

        assert inner() == 7
    assert not titles() and not loading.busy()


def test_fix_selection_moves_a_faint_eb_to_its_slice(widget, tmp_path, qtbot):
    """A faint EB measured as a speck on the wrong slice next to a bright MAC: flagged, then fixed with a circle
    on its own slice (the EB's slice and centre move with it) and with points; FIJIDTAcc's values stay."""
    from ebmn.review import Review
    from ebmn.ui.review import SelectionDialog

    zz, yy, xx = np.mgrid[:20, :100, :100]
    dapi = (100 + 3000 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2) / (2 * 15**2))
            + 200 * np.exp(-((zz - 16) ** 2) / 8 - ((xx - 60) ** 2 + (yy - 60) ** 2) / 50))
    dapi[12, 52:54, 52:54] += 500  # the speck FIJIDTAcc measured, on z13
    data = np.zeros((20, 2, 100, 100), np.uint16)
    data[:, 0] = 1500
    data[:, 1] = dapi
    src = tmp_path / "faint.tif"
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    widget.channel.setValue(2)
    widget.open_folder(str(tmp_path))
    widget.load(str(src))
    res = pd.DataFrame([{"Mark": 1, "Quality": "G", "Area": 0.1156, "EB Threshold": 450.0, "watershed": 0,
                         "circularity": 0.9, "Center X": 53.5, "Center Y": 53.5, "Slice": 13,
                         "User X": 60.5, "User Y": 60.5, "User Slice": 16}])
    widget.show_results(res)
    win = widget.open_review()
    win.scope.setCurrentIndex(win.scope.findData("image"))
    scroll_through(win)
    row = win.rows[0]
    t = row.title.text()
    assert "Selection looks wrong" in t and "marked on z16" in t and "threshold 450" in t and "z13" in t
    ov = win.overview_picture(widget.ws.image_id(src))
    assert ov.size[0] > 600
    from ebmn.review import check_selections

    ch = check_selections(widget.ws)
    assert ch["Selection check"].tolist() == ["tiny, far slice, off the mark, smaller than the spot"]
    assert (widget.ws.root / "results" / "selection_checks.csv").exists()

    dlg = win.fix_selection(row)
    assert isinstance(dlg, SelectionDialog) and dlg.z == 13 and dlg.nz == 20
    assert max(dlg.profile(), key=dlg.profile().get) == 13  # the speck is the brightest at FIJIDTAcc's centre
    dlg.zs.setValue(17)
    dlg.fit_to_eb()
    assert dlg.white.value() < 1000  # white comes from the EB, not the MAC
    dlg.tool_btns["Circle"].setChecked(True)
    v = 60 - dlg.v0[0]
    dlg.press(v, v)
    dlg.drag(v + 6, v)
    dlg.release(v + 6, v)
    assert abs(dlg.cx - 60.5) <= 1 and dlg.use_btn.isEnabled() and 2 < dlg.area < 5
    assert "Still looks wrong" not in dlg.info.text()
    dlg.use()
    r = Review(widget.ws)
    iid = widget.ws.image_id(src)
    st = r.eb(iid, 1)
    assert st["selection"] == "redrawn" and int(float(st["slice"])) == 17 and abs(float(st["center_x"]) - 60.5) <= 1
    t = r.with_reviews(widget.ws.collect_results())
    assert t["Final Slice"].tolist() == [17] and t["Slice"].tolist() == [13]  # FIJIDTAcc's stays beside it
    assert t["Area"].tolist() == [0.1156] and 2 < t["Final Area"].iloc[0] < 5
    assert "at z17" in row.title.text() and "Selection looks wrong" not in row.title.text()
    assert check_selections(widget.ws)["Selection check"].tolist() == [""]  # checked as fixed
    assert Review(widget.ws).with_reviews(widget.ws.collect_results())["Selection check"].tolist() == [""]

    dlg = win.fix_selection(row)  # opens where it was fixed; points this time
    assert dlg.z == 17 and dlg.mask_v is not None and dlg.mask_v.any()
    dlg.tool_btns["Points"].setChecked(True)
    for x, y in ((-4, -4), (4, -4), (4, 4), (-4, 4)):
        dlg.press(v + x, v + y)
    assert dlg.kind == "redrawn" and 1.5 < dlg.area < 3.5
    dlg.use()
    got = Review(widget.ws).load_selection(iid, 1)
    assert got is not None and got[2] == 17

    dlg = win.fix_selection(row)  # threshold: a click moves the centre
    dlg.tool_btns["Threshold"].setChecked(True)
    dlg.thr.setValue(200.0)
    dlg.press(v, v)
    assert abs(dlg.cx - 60.5) <= 1 and dlg.area > 0.5
    dlg.use()
    assert Review(widget.ws).eb(iid, 1)["selection"] == "threshold"


def test_opened_marks_keep_their_slice(widget, marked_stack, tmp_path):
    """Marks whose slice is only in Fiji's counters open on it; marks with none open on the brightest, and it says so."""
    from test_overlay import _mark_as

    xyz = [(20.5, 30.5, 3), (60.5, 15.5, 5)]
    widget.load(str(_mark_as(marked_stack, tmp_path / "counter.tif", xyz, "counter")))
    assert widget.marks()["slice"].tolist() == [3, 5] and "brightest" not in widget.status.text()
    widget.load(str(_mark_as(marked_stack, tmp_path / "none.tif", xyz, "nothing")))
    assert widget.marks()["slice"].tolist() == [2, 4] and "2 marks have no slice" in widget.status.text()
