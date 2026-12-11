"""Pictures of the app for the protocol (docs/images/), made from a synthetic stack so no lab image
ends up in git.

    xvfb-run -a python scripts/make_protocol_pictures.py [out_dir]

The stack imitates the Lee lab layout: 1 DIC, 2 DAPI, 3 α-pH3S10, 4 autofluorescence, with a
macronucleus, a few EBs and a dividing micronucleus (two DAPI bodies that also light up in channel 3).
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def synthetic_stack(dst: Path, eb_r: float = 4.0, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    nz, ny, nx = 15, 260, 340
    zz, yy, xx = np.mgrid[:nz, :ny, :nx].astype(np.float32)

    def blob(x, y, z, r, zr=1.6):
        return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * r * r) - (zz - z) ** 2 / (2 * zr * zr))

    cell = np.exp(-(((xx - 170) / 120) ** 2 + ((yy - 130) / 95) ** 2) ** 3)  # one cell, flat top
    dapi = 110 + 2600 * blob(150, 120, 7, 26, 3.5)  # macronucleus
    ebs = [(250, 80, 7), (90, 200, 6), (230, 190, 8), (70, 100, 7)]
    for x, y, z in ebs:
        dapi += 2200 * blob(x, y, z, eb_r)
    mics = [(185, 104, 7), (188, 128, 7)]  # a micronucleus in mitosis: two halves, DAPI and α-pH3S10
    ph3 = 150 + 220 * cell
    for m in mics:
        dapi += 2000 * blob(*m, 4.5)
        ph3 = ph3 + 2400 * blob(*m, 4.5)
    auto = 250 + 380 * cell * (0.7 + 0.3 * rng.random((nz, ny, nx)))
    dic = 1800 + 500 * np.gradient(cell * 1.0 + 0.3 * blob(150, 120, 7, 26, 3.5), axis=2) * 40 \
        + rng.normal(0, 25, (nz, ny, nx))
    data = np.stack([dic, dapi + rng.normal(0, 30, dapi.shape), ph3 + rng.normal(0, 25, ph3.shape), auto], axis=1)
    data = np.clip(data, 0, 4095).astype(np.uint16)
    src = dst.with_name("example_raw.tif")
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    from ebmn import overlay

    pts = [(x + 0.5, y + 0.5, z + 1) for x, y, z in ebs + mics]
    marks = pd.DataFrame({"image": dst.name, "x": [p[0] for p in pts], "y": [p[1] for p in pts],
                          "slice": pd.array([p[2] for p in pts], dtype="Int64"),
                          "channel": pd.array([2] * len(pts), dtype="Int64"), "source": "user", "confidence": 1.0})
    overlay.write_premarked(src, dst, marks, channel=2)
    src.unlink()
    return dst


def main(out: Path):
    import napari
    from qtpy.QtWidgets import QApplication

    from ebmn.ui.widget import EBMNWidget

    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ebmn_protocol_"))
    data = work / "data"
    data.mkdir()
    stack_path = synthetic_stack(data / "20240101_WT_set1_pos_1.tif")
    synthetic_stack(data / "20240101_KO_set1_pos_1.tif", eb_r=5.5, seed=8)  # bigger EBs in the "KO"

    viewer = napari.Viewer(title="ebmn: EB / MN workflow", show=True)
    w = EBMNWidget(viewer)
    dock = viewer.window.add_dock_widget(w, name="EB / MN workflow", area="right")
    win = viewer.window._qt_window
    win.resize(1600, 950)
    from qtpy.QtCore import Qt

    win.resizeDocks([dock], [640], Qt.Horizontal)
    app = QApplication.instance()

    def settle(n=20):
        for _ in range(n):
            app.processEvents()

    def wait_job():
        while w._job is not None:
            app.processEvents()

    from qtpy.QtWidgets import QScrollArea

    scroll = w.findChild(QScrollArea)

    def shot(name, show=None, zoom=None):
        if show is not None:
            scroll.ensureWidgetVisible(show, 0, 200)
            scroll.horizontalScrollBar().setValue(0)
        if zoom:
            viewer.camera.zoom = zoom
        settle()
        win.grab().save(str(out / name))
        print("saved", out / name)

    w.channel.setValue(2)
    w.open_folder(str(data))
    settle()
    w.load(str(stack_path))
    w.set_channel_names({1: "DIC", 3: "pH3S10", 4: "autofluorescence"}, hidden=[1, 4], colors={3: "red"})
    viewer.dims.set_current_step(0, 7)
    viewer.reset_view()
    shot("01_app_marks.png", show=w.image_list)

    w.engine.setCurrentIndex(w.engine.findData("python"))
    w.show_while_measuring.setChecked(False)
    w.measure()
    wait_job()
    shot("02_app_measured.png", show=w.table)

    w.other_channels_btn.setChecked(True)
    settle()
    shot("03_app_channels_merged.png")
    w.other_channels_btn.setChecked(False)

    for name, make in (("04_eb_gallery.png", lambda: w.make_eb_pictures()),
                       ("05_ebs_in_all_channels.png", lambda: w.eb_channels(show=False))):
        dst = make()
        wait_job()
        shutil.copy(dst, out / name)
        print("saved", out / name)
    w.table.selectRow(0)
    dst = w.explain_selected()
    wait_job()
    shutil.copy(dst, out / "06_explain_EB1.gif")
    w.table.clearSelection()  # the first 4 good EBs
    dst = w.eb_figure(show=False)
    shutil.copy(dst, out / "07_eb_figure.png")
    w.batch_scope.setCurrentIndex(w.batch_scope.findData("shown"))
    w.batch_measure()  # both images, from the marks saved in the files
    wait_job()
    w.open_compare()
    cw = w.compare_window
    cw.rule_pattern.setText(r"^[^_]+_([^_]+)")
    cw.rule_group.setText("{1}")
    cw.apply_rule()
    cw.refresh(recollect=True)
    cw.resize(1100, 650)
    settle()
    cw.grab().save(str(out / "08_compare_groups.png"))
    dst = cw.group_gallery()
    wait_job()
    shutil.copy(dst, out / "09_eb_gallery_by_group.png")
    viewer.close()
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/images"))
