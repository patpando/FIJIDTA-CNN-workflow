"""Pictures of every part of the app for the picture guide (docs/APP_GUIDE.md), saved in docs/images/guide/.

    xvfb-run -a -s "-screen 0 3600x2400x24" python scripts/make_guide_pictures.py [out_dir]
    ... make_guide_pictures.py --only subtraction [out_dir]   # only the autofluorescence pictures (34-36), seconds

The app runs on made-up stacks, so no lab image ends up in git. The numbers are drawn on the real buttons and boxes
(``Shots.save``), so they stay in the right place when the app changes: run this again and check the guide's lists.
No review call is clicked: what the review window shows is what FIJIDTAcc and the app found by themselves.
R (glmmTMB, emmeans) is needed for the statistics picture; without it that one is skipped.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_SCALE_FACTOR", "2")  # sharp pictures

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

PX = 0.17  # µm per pixel
SIZE = (520, 640)  # y, x
NZ = 11
#: Made-up cells: centre x, y (µm), turn (degrees), half length and width (µm)
CELLS = [(27, 24, 15, 21, 13), (76, 21, -10, 20, 12.5), (22, 62, -20, 19, 12.5), (62, 57, 5, 21, 13.5),
         (97, 60, 80, 20, 12)]


def synthetic_stack(dst: Path, eb_um: float, seed: int, glow_in_3: float = 0.0, nuclei_in_4: float = 0.0) -> Path:
    """A field of oval cells: 1 DIC, 2 DAPI (MAC, MIC on its edge, EBs), 3 α-pH3S10 (one MIC in mitosis),
    4 autofluorescence. EBs and the two halves of the mitotic MIC are marked, as in a premarked TIFF.
    For the subtraction pictures: ``glow_in_3`` of channel 4's light also reaches channel 3 (1.6 times as much for
    small glowing grains, which have another color than the rest of the cell, as in real images), and ``nuclei_in_4`` of the MACs' DAPI light reaches channel 4, which then isn't pure autofluorescence."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE[0], :SIZE[1]] * PX
    truth, far = np.zeros(SIZE, int), np.full(SIZE, np.inf)
    mac, spots, ph3, marks = np.zeros(SIZE), [], [], []
    for i, (x, y, turn, a, b) in enumerate(CELLS, 1):
        x, y = x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5)
        t = np.deg2rad(turn + rng.uniform(-8, 8))
        u, v = np.cos(t) * (xx - x) + np.sin(t) * (yy - y), -np.sin(t) * (xx - x) + np.cos(t) * (yy - y)
        d = np.hypot(u / a, v / b)
        truth[(d <= 1) & (d < far)] = i
        far = np.minimum(far, d)
        mac += 1500 * (np.hypot(u / 5.2, v / 4.6) <= 1)

        def at(along, across, x=x, y=y, t=t):
            return x + np.cos(t) * along - np.sin(t) * across, y + np.sin(t) * along + np.cos(t) * across

        if i == 2:  # a dividing MIC: two halves beside the MAC, bright in channel 3
            for along in (-2.2, 2.2):
                p = at(along, 8.3)
                spots.append((*p, 5, 0.75, 1700))
                ph3.append((*p, 5, 0.8, 1900))
                marks.append((*p, 5))
        else:
            spots.append((*at(4.6, -4.4), 5, 0.75, 2600))  # the MIC on the MAC's edge
        for along, across in ((-12, 3), (12, -2), (13, 4))[:[2, 1, 3, 2, 1][i - 1] - (seed % 3 == 0 and i == 4)]:
            p, z = at(along + rng.uniform(-1.5, 1.5), across + rng.uniform(-1, 1)), int(rng.integers(4, 7))
            spots.append((*p, z, eb_um * rng.lognormal(0, 0.16), rng.uniform(1300, 2000)))
            marks.append((*p, z))
    inside = truth > 0
    grain = ndi.gaussian_filter(rng.normal(0, 1, SIZE), 3)
    mac = ndi.gaussian_filter(mac * (1 + 0.9 * grain), 2.5)
    glow = ndi.gaussian_filter(inside.astype(float), 6)
    edge = inside & (ndi.distance_transform_edt(inside) * PX < 0.6)
    texture = ndi.gaussian_filter(rng.normal(0, 1, SIZE), 2) * 900 * inside
    dic = 2000 + texture - 600 * ndi.gaussian_filter(edge.astype(float), 1) - 0.12 * ndi.sobel(mac, 1)

    def spot(x, y, z, r, top, k):  # a small round body, blurred by the microscope, sharpest on slice z
        far_z = abs(k - z)
        s = np.hypot(r * 0.62, 0.12 + 0.16 * far_z)
        return top * np.exp(-0.5 * (far_z / 2.2) ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2 / s**2)

    planes = []
    for k in range(NZ):
        w = np.exp(-0.5 * ((k - 5) / 3.2) ** 2)
        blur = 0.6 * abs(k - 5)
        dapi = 110 + (90 * glow + ndi.gaussian_filter(mac, blur)) * w + sum(spot(*s, k) for s in spots)
        third = 150 + 110 * glow + sum(spot(*s, k) for s in ph3)
        planes.append([ndi.gaussian_filter(dic, blur), dapi, third, 240 + 330 * glow * (1 + 0.6 * grain)])
    data = np.asarray(planes)
    if glow_in_3:
        own = np.random.default_rng(seed + 100)  # so the other pictures' stacks stay as they are
        far_in = np.argwhere(ndi.distance_transform_edt(inside & (mac < 50)) * PX > 1)
        grains = sum(spot(x * PX, y * PX, 5, own.uniform(0.5, 0.8), own.uniform(250, 600), 5)
                     for y, x in own.choice(far_in, 60, replace=False))
        light = data[:, 3] - 240
        data[:, 2] = 150 + sum(spot(*s, 5) for s in ph3) + glow_in_3 * (light + 1.6 * grains)
        data[:, 3] = 240 + light + grains + nuclei_in_4 * mac
    data = data + rng.normal(0, 12, data.shape)
    data = np.clip(data, 0, 4095).astype(np.uint16)

    from ebmn import overlay

    src = dst.with_name("raw_" + dst.name)
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    m = np.array(marks, float)
    overlay.write_premarked(src, dst, pd.DataFrame({
        "image": dst.name, "x": m[:, 0] / PX + 0.5, "y": m[:, 1] / PX + 0.5,
        "slice": pd.array(m[:, 2].astype(int) + 1, dtype="Int64"), "channel": pd.array([2] * len(m), dtype="Int64"),
        "source": "user", "confidence": 1.0}), channel=2)
    src.unlink()
    return dst


def small(png: Path, width: int = 1800):
    """At most ``width`` px wide, all colours kept (fewer colours turn the small red markers orange)."""
    from PIL import Image

    im = Image.open(png).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)
    im.save(png, optimize=True)


class Shots:
    """Grabs a window or part of it and draws numbers on its buttons and boxes."""

    COLOR = "#ffd23f"

    def __init__(self, app, out: Path):
        self.app, self.out = app, out

    def settle(self, n: int = 30):
        import time

        for _ in range(n):
            self.app.processEvents()
            time.sleep(0.005)

    def save(self, name: str, root, marks=(), crop=None, margin: int = 30, box: bool = True):
        """``marks``: what gets 1, 2, 3…: a widget, a list of widgets (one frame around all) or a QRect in ``root``.
        ``crop``: widgets (or rects) to cut the picture to. ``margin``: room left of the picture for the numbers."""
        from qtpy.QtCore import QPoint, QPointF, QRect, QRectF, Qt
        from qtpy.QtGui import QColor, QFont, QPainter, QPen, QPixmap

        def rect(w):
            if isinstance(w, QRect):
                return QRect(w)
            if isinstance(w, (list, tuple)):
                r = rect(w[0])
                for other in w[1:]:
                    r = r.united(rect(other))
                return r
            return QRect(w.mapTo(root, QPoint(0, 0)), w.size())

        self.settle()
        pic = root.grab()
        whole = QRect(QPoint(0, 0), root.size())
        area = rect(crop).adjusted(-4, -4, 4, 4).intersected(whole) if crop is not None else whole
        dpr = pic.devicePixelRatio()
        canvas = QPixmap(int((area.width() + margin) * dpr), int(area.height() * dpr))
        canvas.setDevicePixelRatio(dpr)
        canvas.fill(QColor("#262930"))
        p = QPainter(canvas)
        p.setRenderHint(QPainter.Antialiasing)
        p.drawPixmap(QPointF(margin, 0), pic, QRectF(area.x() * dpr, area.y() * dpr, area.width() * dpr, area.height() * dpr))
        for i, w in enumerate(marks, 1):
            r = rect(w).translated(margin - area.x(), -area.y()).adjusted(-2, -2, 2, 2)
            r = r.intersected(QRect(margin + 1, 1, area.width() - 2, area.height() - 2))
            if box:
                p.setPen(QPen(QColor(self.COLOR), 2))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r, 4, 4)
            left = margin and r.x() < margin + 45
            c = QPointF(margin / 2, r.center().y() if r.height() < 60 else r.y() + 14) if left else QPointF(r.x(), r.y())
            c.setY(max(c.y(), 11))
            p.setPen(QPen(QColor("black"), 1))
            p.setBrush(QColor(self.COLOR))
            p.drawEllipse(c, 10, 10)
            f = QFont()
            f.setPixelSize(13)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(c.x() - 10, c.y() - 10, 20, 20), Qt.AlignCenter, str(i))
        p.end()
        self.out.mkdir(parents=True, exist_ok=True)
        dst = self.out / name
        canvas.toImage().save(str(dst))
        small(dst)
        print("saved", dst, f"{canvas.width()}x{canvas.height()}", flush=True)


def find(root, text: str, nth: int = 0):
    """The button or tick box with this text."""
    from qtpy.QtWidgets import QAbstractButton

    hits = [b for b in root.findChildren(QAbstractButton) if b.text() == text]
    if len(hits) <= nth:
        raise LookupError(f"no button {text!r}: did the app change? Update this script and docs/APP_GUIDE.md")
    return hits[nth]


def box_of(root, title: str):
    from qtpy.QtWidgets import QGroupBox

    return next(b for b in root.findChildren(QGroupBox) if b.title().startswith(title))


def before_after(rows: list[dict], dst: Path):
    """One row per stack: channel 4, channel 3 as recorded, channel 3 minus channel 4. Both versions of channel 3
    have the same display range, so a darker picture really is less light."""
    import matplotlib.pyplot as plt

    from ebmn.explain import BG, FG, intensity_bar, scale_bar, tint_cmap

    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 4.2 * len(rows)), facecolor=BG, squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.04, hspace=0.42)
    for line, r in zip(axes, rows):
        top = float(np.percentile(r["raw"], 99.9))
        for ax, img, name, color, hi in (
                (line[0], r["auto"], "Ch 4: autofluorescence", "yellow", float(np.percentile(r["auto"], 99.9))),
                (line[1], r["raw"], "Ch 3 as recorded", "red", top),
                (line[2], r["minus"], f"Ch 3 − {r['factor']:.2f} × Ch 4", "red", top)):
            ax.imshow(img, cmap=tint_cmap(color), vmin=0, vmax=hi)
            ax.set_title(name, color=FG, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            scale_bar(ax, 20, PX, fontsize=8)
            intensity_bar(ax, 0, hi, tint_cmap(color), horizontal=True, fontsize=8)
        line[0].text(0, 1.17, r["title"], transform=line[0].transAxes, color=FG, fontsize=13, weight="bold")
    fig.savefig(dst, dpi=160, facecolor=BG)
    plt.close(fig)
    small(dst)
    print("saved", dst)


def subtraction_pictures(out: Path):
    """Autofluorescence subtraction: the Channels window, the layers it gives, and before / after."""
    import napari
    from qtpy.QtCore import QPoint, QRect, Qt
    from qtpy.QtWidgets import QApplication, QComboBox, QDoubleSpinBox

    from ebmn.ui.widget import EBMNWidget

    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ebmn_guide_"))
    data = work / "EB images"
    data.mkdir()
    good = synthetic_stack(data / "20240110_WT_set1_pos_1.tif", 0.85, 1, glow_in_3=0.5)
    nuclei = synthetic_stack(data / "20240110_WT_set1_pos_2.tif", 0.85, 1, glow_in_3=0.5, nuclei_in_4=0.2)
    viewer = napari.Viewer(title="ebmn: EB / MN workflow", show=True)
    app = QApplication.instance()
    s = Shots(app, out)
    w = EBMNWidget(viewer)
    dock = viewer.window.add_dock_widget(w, name="EB / MN workflow", area="right")
    win = viewer.window._qt_window
    win.resize(1700, 930)
    win.resizeDocks([dock], [640], Qt.Horizontal)
    w.channel.setValue(2)
    w.open_folder(str(data))
    names = {1: "DIC", 3: "pH3S10", 4: "autofluorescence"}
    rows = []
    for path, title in ((good, "Works: channel 4 shows only autofluorescence"),
                        (nuclei, "Goes wrong: the MACs also show in channel 4")):
        w.load(str(path))
        w.set_channel_names(names, hidden=[1, 2, 4], colors={3: "red", 4: "yellow"}, subtract=4)
        w.other_channels_btn.setChecked(True)
        s.settle()
        z = int(viewer.dims.current_step[0])
        layer = next(x for x in viewer.layers if x.name.startswith("Ch 3") and "−" in x.name)
        rows.append(dict(title=title, raw=tifffile.imread(path)[z, 2], auto=tifffile.imread(path)[z, 3],
                         minus=np.asarray(layer.data[z]), factor=w._subtracted[3]))
        print(w.status.text())
        if path == good:
            dlg = w.edit_channels()
            s.settle()
            combos, factor = dlg.findChildren(QComboBox), dlg.findChildren(QDoubleSpinBox)[0]
            s.save("34_subtract_window.png", dlg, [combos[-3], combos[-1], factor])
            dlg.reject()
            qv = viewer.window._qt_viewer
            view = qv.layers

            def line(start):  # the layer's line in the list, which shows the last layer first
                i = next(k for k, x in enumerate(reversed(viewer.layers)) if x.name.startswith(start))
                box = view.visualRect(view.model().index(i, 0))
                return QRect(view.viewport().mapTo(win, box.topLeft()), box.size())

            s.save("35_subtract_layers.png", win, [line("Ch 3"), line("DAPI −"), line("DAPI (")],
                   crop=[line("EB marks"), line("Ch 1")])
    before_after(rows, out / "36_subtract_before_after.png")
    w._closing = None
    viewer.close()
    shutil.rmtree(work, ignore_errors=True)


def main(out: Path):
    import napari
    from qtpy.QtCore import QPoint, QRect, Qt
    from qtpy.QtWidgets import QApplication, QPushButton, QScrollArea

    from ebmn.mixed import find_rscript
    from ebmn.ui.compare import CompareWindow  # noqa: F401 - so a missing dependency shows before the long part
    from ebmn.ui.widget import CANDIDATES, CELLS, MARKS, EBMNWidget

    work = Path(tempfile.mkdtemp(prefix="ebmn_guide_"))
    data = work / "EB images"
    data.mkdir()
    paths = [synthetic_stack(data / f"{day}_{strain}_set{k}_pos_1.tif", um, seed) for day, strain, k, um, seed in (
        (20240110, "WT", 1, 0.85, 1), (20240111, "WT", 2, 0.85, 2), (20240112, "WT", 3, 0.85, 3),
        (20240110, "KO", 1, 1.15, 4), (20240111, "KO", 2, 1.15, 5), (20240112, "KO", 3, 1.15, 6))]

    viewer = napari.Viewer(title="ebmn: EB / MN workflow", show=True)
    app = QApplication.instance()
    s = Shots(app, out)
    w = EBMNWidget(viewer)
    dock = viewer.window.add_dock_widget(w, name="EB / MN workflow", area="right")
    win = viewer.window._qt_window
    win.resize(1700, 930)
    win.resizeDocks([dock], [640], Qt.Horizontal)
    s.settle()
    scroll = w.findChild(QScrollArea)
    inner = scroll.widget()

    def wait_job():
        while w._job is not None:
            app.processEvents()
        s.settle()

    def close_media():
        from ebmn.ui.help import MediaDialog

        for d in app.topLevelWidgets():
            if isinstance(d, MediaDialog):
                d.close()

    def show(widget):
        scroll.ensureWidgetVisible(widget, 0, 200)
        scroll.horizontalScrollBar().setValue(0)
        s.settle()

    def canvas():
        q = viewer.window._qt_viewer.canvas.native
        return QRect(q.mapTo(win, QPoint(0, 0)), q.size())

    w.channel.setValue(2)
    w.show_while_measuring.setChecked(False)
    w.open_folder(str(data))
    w.load(str(paths[3]))
    w.set_channel_names({1: "DIC", 3: "pH3S10", 4: "autofluorescence"}, hidden=[1, 4], colors={3: "red"})
    s.settle()

    # --- the whole window
    qv = viewer.window._qt_viewer
    show(w.image_list)
    s.save("01_window.png", win, [canvas(), qv.dockLayerControls, qv.dockLayerList, qv.dims, dock])

    # --- the panel, box by box
    b = box_of(w, "Settings")
    s.save("02_settings.png", inner, [w.learn_btn, w.body, w.objective, w.microscope, w.channel, w.min_pixels, w.weights, w.engine,
                                      w.saturation, w.fiji, w.training_csv], crop=[w.learn_btn, b])
    b = box_of(w, "Image info")
    s.save("03_image_info.png", inner, [w.dims_label, w.pixel_row, w.z_row, w.na_row, w.psf_immersion], crop=b)
    b = box_of(w, "Data")
    s.save("04_data.png", inner, [w.data_dir, w.workspace_dir, w.recursive, find(b, "Add another folder…"),
                                  w.list_filter, w.image_list, [find(b, "◀ Previous"), find(b, "Next ▶")],
                                  find(b, "Package outputs (.zip)"),
                                  [w.batch_scope, w.batch_detect_btn, w.batch_measure_btn]], crop=b)
    b = box_of(w, "Groups")
    s.save("05_groups_box.png", inner, [w.group_label, w.group_pick, find(b, "Add selected images"),
                                        find(b, "Compare groups…"), w.review_btn], crop=b)
    b = box_of(w, "View")
    s.save("06_view.png", inner, [w.slice_slider, w.ndisplay_btn, find(b, "Reset view"), [w.undo_btn, w.redo_btn],
                                  w.other_channels_btn, [w.lut_layer, w.lut], w.channels_btn, w.panel_btn], crop=b)
    s.save("07_steps.png", inner, [w.open_btn, w.detect_btn, w.min_conf, w.accept_btn, w.measure_btn,
                                   [find(w, "Save premarked TIFF…"), find(w, "Export results CSV…")], w.eb_boxes_btn],
           crop=[w.open_btn, w.eb_boxes_btn])
    b = box_of(w, "Filters")
    s.save("08_filters.png", inner, [w.f_tophat, w.f_dog, w.f_clahe, w.f_gauss, w.f_extra,
                                     [find(b, "Show filtered"), find(b, "Show each step")], w.f_for_training], crop=b)
    b = box_of(w, "PSF")
    s.save("09_deconvolution.png", inner, [w.psf_emission, w.psf_iter, w.psf_bead, w.decon_btn, w.use_decon,
                                           w.side_by_side], crop=b)
    b = box_of(w, "Saving")
    s.save("10_saving.png", inner, [w.keep_decon, w.keep_fiji_images, w.make_gallery, w.explain_all,
                                    w.show_while_measuring], crop=b)

    # --- marks: napari's point tools
    from napari._qt.layer_controls.qt_layer_controls_container import QtLayerControlsContainer

    ctrl = qv.dockLayerControls.findChild(QtLayerControlsContainer).currentWidget()
    viewer.layers.selection.active = viewer.layers[MARKS]
    s.settle()
    ctrl = qv.dockLayerControls.findChild(QtLayerControlsContainer).currentWidget()
    s.save("11_mark_tools.png", win, [ctrl.delete_button, ctrl.addition_button, ctrl.select_button,
                                      ctrl.panzoom_button], crop=qv.dockLayerControls)

    # --- measure
    w.measure()
    wait_job()
    show(w.table)
    s.save("12_measured.png", win, [canvas(), w.table])
    s.save("13_results.png", inner, [w.status, w.explain_btn, w.gallery_btn, [w.figure_btn, w.figure_color],
                                     w.gallery_context, w.channels_eb_btn, w.check_channel, w.check_ratio, w.mic_check,
                                     w.table], crop=[w.status, w.table])
    for name, make in (("14_eb_gallery.png", w.make_eb_pictures),
                       ("15_ebs_in_all_channels.png", lambda: w.eb_channels(show=False))):
        dst = make()
        wait_job()
        shutil.copy(dst, out / name)
        small(out / name)
        print("saved", out / name)
    close_media()

    # --- channels
    dlg = w.edit_channels()
    s.settle()
    from qtpy.QtWidgets import QCheckBox, QComboBox

    combos = [c for c in dlg.findChildren(QComboBox)]
    s.save("16_channels.png", dlg, [combos[0], combos[1], dlg.findChildren(QCheckBox)[0], combos[-1]])
    dlg.reject()
    w.other_channels_btn.setChecked(True)
    s.settle()
    s.save("17_channels_on.png", win, [canvas(), qv.dockLayerList], crop=[qv.dockLayerControls, qv.dockLayerList, canvas()])
    w.other_channels_btn.setChecked(False)

    # --- the other images, measured in one go
    w.batch_scope.setCurrentIndex(w.batch_scope.findData("shown"))
    w.batch_measure()
    wait_job()

    # --- cells
    w.find_cells()
    wait_job()
    show(w.cells_note)
    s.save("18_cells.png", win, [canvas(), w.cell_source, w.find_cells_btn, w.save_cells_btn, w.batch_cells_btn,
                                 w.whole_btn, w.cell_points_btn])
    lay = viewer.layers[CELLS]
    lay.selected_label = 1
    w.cell_points()
    s.settle()
    tools = w.cell_point_tools
    s.save("19_drag_points.png", win, [canvas(), w.cell_points_btn, tools.modes["direct"], tools.modes["vertex_insert"],
                                       tools.modes["vertex_remove"], tools.count, w.cell_points_done_btn])
    w.cell_points(done=True)
    w.save_cells()
    s.settle()

    # --- the cells of the other images, then groups
    w.batch_cells()
    wait_job()
    w.batch_whole()
    wait_job()
    w.open_compare()
    cw = w.compare_window
    cw.rule_preset.setCurrentIndex(1)
    cw.apply_rule()
    g = cw.groups
    print("groups", list(g.held))
    cw.make_reference("WT")
    cw.refresh(recollect=True)
    cw.resize(1250, 760)
    s.save("20_compare_groups.png", cw, [cw.tree, [cw.new_btn, find(cw, "Delete group")], box_of(cw, "Group by file name"),
                                         [cw.data, cw.which, cw.measure], cw.table,
                                         find(cw, "Make selected group the reference"), find(cw, "Export CSV…"),
                                         cw.gallery_btn, box_of(cw, "Mixed model")])
    if find_rscript() is None:
        print("R not found: 21_statistics.png and 22_strip_plot.png skipped")
    else:
        cw.run_stats(wait=True)
        close_media()
        s.save("21_statistics.png", cw, [cw.random, cw.mixed_btn, cw.stats_btn, cw.save_graphs_btn, cw.mixed_table,
                                         cw.mixed_note], crop=box_of(cw, "Mixed model"))
        strip = next(f for f in cw.stats.graphs if f.suffix == ".png" and "histogram" not in f.name)
        shutil.copy(strip, out / "22_strip_plot.png")
        small(out / "22_strip_plot.png")
    cw.close()

    # --- review (no call is clicked)
    w.open_review()
    r = w.review_window
    r.reviewer.setText("Your name")
    r.scope.setCurrentIndex(r.scope.findData("image"))
    r.resize(1320, 950)
    s.settle(120)
    s.save("23_review_window.png", r, [r.reviewer, r.scope, find(r, "Make sample…"), [r.only_open, r.blind],
                                       find(r, "Export answer key (ebmn tune)…"), find(r, "Save reviewed tables"),
                                       find(r, "Statistics…"), r.channel_box, r.tabs.tabBar(), r.good_ebs_btn,
                                       next(b for b in r.findChildren(QPushButton)
                                            if b.text() == "Markers…" and b.isVisible()), r.eb_area])
    flagged = [x for x in r.rows if str(x.row.get("MIC check", "")).startswith("MIC")] or r.rows
    row = flagged[0]
    r.eb_area.ensureWidgetVisible(row, 0, 0)
    s.settle(120)
    s.save("24_review_eb.png", row, [row.pic, row.title, [*row.q_btns, row.q_clear], [*row.m_btns, row.m_clear], row.s_ok, row.s_fix,
                                     row.note, row.cell_btn, row.stack_btn])
    dlg = r.fix_selection(r.rows[0])
    s.settle(60)
    s.save("25_fix_selection.png", dlg, [dlg.canvas, dlg.plot, dlg.zs, [dlg.black, dlg.white], dlg.auto,
                                         list(dlg.tool_btns.values()), dlg.thr, dlg.use_btn, dlg.draw_btn, dlg.undo_btn])
    dlg.reject()
    r.tabs.setCurrentIndex(1)
    s.settle(120)
    c = r.cell_rows[0]
    r.select_cell(c)
    r.cell_area.verticalScrollBar().setValue(c.y())
    s.settle(60)
    s.save("26_review_cells.png", r, [r.good_cells_btn, r.finished, r.cell_area])
    s.save("27_review_cell.png", c, [c.pic, [*c.k_btns, c.k_clear], [c.o_ok, c.o_fix, c.o_done], c.split_btn,
                                     [c.merge_with, find(c, "Merge")], [find(c, "Grow"), find(c, "Shrink")],
                                     find(c, "Redraw…"), find(c, "Delete"), [c.points_btn, c.cancel_drawn], c.ebs_btn,
                                     c.add_btn, c.counts, [c.macs, c.mitotic], c.slices_btn, c.note])
    mitotic = next((x for x in r.cell_rows if int(float(x.row.get("mitotic_mics", 0) or 0)) > 0), c)
    dlg = r.find_mics(mitotic)
    s.settle(60)
    s.save("28_mics_by_slice.png", dlg, [dlg.pic, dlg.pic_check, dlg.readout, dlg.zs, [dlg.black, dlg.white], dlg.chan,
                                         [find(dlg, "Auto levels"), find(dlg, "Whole cell")],
                                         list(dlg.kind_btns.values()), find(dlg, "Clear marks"), dlg.save_btn])
    dlg.reject()
    from ebmn.ui.review import MarkersDialog

    dlg = MarkersDialog(r)
    dlg.show()
    s.save("29_markers.png", dlg)
    dlg.close()
    r.close()

    # --- teach the CNN on five images, then ask it about the sixth
    for p in paths[:5]:
        w.load(str(p))
        w.add_to_training()
    s.save("30_train.png", inner, [w.add_train_btn, w.epochs, w.train_btn], crop=[w.add_train_btn, w.train_btn])
    w.train_cnn()
    while w._job is not None and w.job_bar.value() < 20:
        app.processEvents()
    s.save("31_job_bar.png", w, [w.job_bar, w.cancel_btn], crop=w.job_box)
    wait_job()
    print(w.status.text())
    w.load(str(paths[5]))
    for name in [x.name for x in viewer.layers if x.name not in (MARKS,) and not x.name.startswith("DAPI")]:
        viewer.layers.remove(name)
    viewer.layers[MARKS].data = np.empty((0, 3))
    w.detect()
    wait_job()
    show(w.detect_btn)
    print(w.status.text(), viewer.layers[CANDIDATES].features)
    s.save("32_candidates.png", win, [canvas(), w.detect_btn, w.min_conf, w.accept_btn])

    # --- the explanations
    w.open_learn()
    learn = next(d for d in app.topLevelWidgets() if type(d).__name__ == "LearnWindow")
    learn.show_topic(8)
    s.settle(100)
    s.save("33_learn.png", learn, [learn.topics, learn.anim, [learn.prev_btn, learn.next_btn]])
    learn.close()
    w._closing = None
    viewer.close()
    shutil.rmtree(work, ignore_errors=True)
    subtraction_pictures(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    make = main
    if args[:2] == ["--only", "subtraction"]:
        make, args = subtraction_pictures, args[2:]
    make(Path(args[0]) if args else Path("docs/images/guide"))
