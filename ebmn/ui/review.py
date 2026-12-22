"""The "Review" window: look at every EB and cell, and correct what the automatic steps got wrong.

EBs tab, one row per EB: the measured slice with FIJIDTAcc's outline, the slices it searched (the
``z_search_um`` range), and the MIC channel at the same spot. Three separate reviews per EB: quality
(G / B), the MIC check (MIC / not MIC) and the selection (OK, or Fix: a new threshold or an outline drawn
in the viewer). Keys: G, B, M (MIC), N (not MIC), O (selection OK), ↓ / ↑ to move.

Cells tab, one row per cell: the cell's outline, its macronuclei (MAC) and micronuclei (yellow circles)
and the EB marks (red when over a MAC). Reviews: keep / exclude the cell, its outline (OK, or fix it in
the viewer), and the MAC and MIC counts.

Every change is saved at once with the reviewer's name and the time (:mod:`ebmn.review`).
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QKeySequence, QPixmap
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QGroupBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QScrollArea, QShortcut, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .. import masks, stack
from ..review import MIC, QUALITY, Review, make_sample
from ..review_pictures import (
    CELL_KEY, CELL_KEYS, EB_KEY, EB_KEYS, LINE_SHAPES, POINT_SHAPES, STYLE, SYMBOL, key, style_of,
)
from . import loading, outline


def _key_label(key) -> QLabel:
    """The colour key: symbol in its colour, then what it means."""
    parts = [f"<span style='color:rgb{c}; font-weight:bold'>{sym}</span> {what}" for sym, c, what in key]
    lab = QLabel("Key: " + " &nbsp; ".join(parts))
    lab.setTextFormat(Qt.RichText)
    lab.setWordWrap(True)  # wraps on a narrow screen instead of widening the window
    return lab


def _key_text(k) -> str:
    return "Key: " + " &nbsp; ".join(f"<span style='color:rgb{c}; font-weight:bold'>{sym}</span> {what}"
                                     for sym, c, what in k)


class MarkersDialog(QDialog):
    """Colour, shape, size and line width of every marker; saved with the output folder."""

    def __init__(self, win):
        super().__init__(win)
        from qtpy.QtWidgets import QGridLayout

        self.win = win
        self.setWindowTitle("Markers and key")
        lay = QVBoxLayout(self)
        grid = QGridLayout()
        for j, h in enumerate(("", "Colour", "Shape", "Size", "Line")):
            grid.addWidget(QLabel(f"<b>{h}</b>"), 0, j)
        self.widgets = {}
        st = win.style()
        for i, (k, spec) in enumerate(st.items(), 1):
            grid.addWidget(QLabel(STYLE[k]["label"]), i, 0)
            col = QPushButton(spec["color"])
            col.setStyleSheet(f"background-color: {spec['color']}; color: black;")
            col.clicked.connect(lambda _c=False, k=k: self.pick_color(k))
            grid.addWidget(col, i, 1)
            shape = QComboBox()
            shapes = LINE_SHAPES if STYLE[k]["shape"] in LINE_SHAPES else POINT_SHAPES
            if k == "measured":
                shapes = ("square",)
            shape.addItems(list(shapes))
            shape.setCurrentText(spec["shape"])
            shape.currentTextChanged.connect(lambda t, k=k: self.set(k, shape=t))
            grid.addWidget(shape, i, 2)
            size = QSpinBox()
            size.setRange(2, 30)
            size.setValue(int(spec.get("size", 5)))
            size.setEnabled("size" in STYLE[k])
            size.valueChanged.connect(lambda v, k=k: self.set(k, size=v))
            grid.addWidget(size, i, 3)
            width = QSpinBox()
            width.setRange(1, 6)
            width.setValue(int(spec.get("width", 1)))
            width.valueChanged.connect(lambda v, k=k: self.set(k, width=v))
            grid.addWidget(width, i, 4)
            self.widgets[k] = (col, shape, size, width)
        lay.addLayout(grid)
        row = QHBoxLayout()
        reset = QPushButton("Back to defaults")
        reset.clicked.connect(lambda _c=False: self.reset())
        row.addWidget(reset)
        row.addStretch(1)
        done = QPushButton("Done")
        done.clicked.connect(self.accept)
        row.addWidget(done)
        lay.addLayout(row)

    def pick_color(self, k):
        from qtpy.QtGui import QColor
        from qtpy.QtWidgets import QColorDialog

        c = QColorDialog.getColor(QColor(self.win.style()[k]["color"]), self, f"Colour of {STYLE[k]['label']}")
        if c.isValid():
            self.set(k, color=c.name())

    def set(self, k, **values):
        self.win.set_marker(k, **values)
        col = self.widgets[k][0]
        c = self.win.style()[k]["color"]
        col.setText(c)
        col.setStyleSheet(f"background-color: {c}; color: black;")

    def reset(self):
        self.win.main.ws.save_settings(review_markers={})
        self.win.markers_changed()
        self.close()

COLORS = ["gray", "cyan", "magenta", "yellow", "red", "green", "blue", "white"]
EB_PAGE = 5
CELL_PAGE = 6
EDIT_LAYER = "EB selection (edit)"
DRAW_LAYER = "Draw cell outline"
GOOD, BAD, ACCENT = "#5fd068", "#ff6b6b", "#6ab0ff"


def to_pixmap(img) -> QPixmap:
    a = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    h, w, _ = a.shape
    return QPixmap.fromImage(QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def _hold_buttons(holder: QWidget, at_least: int):
    """The button column as wide as its buttons need (Windows fonts and the app's style make them wider than
    here), never cut off. Called again once the row is in the window and styled (``_fit_rows``)."""
    holder._at_least = at_least
    holder.ensurePolished()
    holder.setFixedWidth(max(at_least, holder.sizeHint().width()))


def _fit_rows(rows, area):
    for r in rows:
        h = getattr(r, "holder", None)
        if h is not None:
            _hold_buttons(h, getattr(h, "_at_least", 0))
        _refit(r, area)


def _show_fitted(row, pixmap, area):
    """The row's picture, shrunk (never grown) so picture + buttons fit the visible width of ``area``."""
    row._pix = pixmap
    _refit(row, area)


def _refit(row, area):
    pix = getattr(row, "_pix", None)
    if pix is None:
        return
    holder = getattr(row, "holder", None)
    room = area.viewport().width() - (holder.width() if holder is not None else 0) - 60
    if area.isVisible() and 200 <= room < pix.width():  # (not shown yet: its width isn't known)
        pix = pix.scaledToWidth(room, Qt.SmoothTransformation)
    row.pic.setPixmap(pix)


def _choice(row: QHBoxLayout, labels, colors=None):
    """Checkable buttons, at most one checked; returns them."""
    out = []
    for i, t in enumerate(labels):
        b = QPushButton(t)
        b.setCheckable(True)
        b.setMinimumWidth(52)
        if colors:
            b.setStyleSheet(f"QPushButton:checked {{ background-color: {colors[i]}; color: black; font-weight: bold; }}")
        row.addWidget(b)
        out.append(b)
    return out


def _set_checked(buttons, labels, value):
    for b, t in zip(buttons, labels):
        b.blockSignals(True)
        b.setChecked(t == value)
        b.blockSignals(False)


class ImageData:
    """What the pictures of one image need, read once and kept while the image is on screen: each channel as a
    :class:`ebmn.stack.PlaneReader` (a slice is read only when needed, the file stays open), the saved EB
    stacks (:mod:`ebmn.eb_stacks`: the EB rows then need no read of the big image at all), the cell outlines,
    nuclei and marks of the cell rows, calibration and MIC ratios."""

    def __init__(self, win, image_id: str, path: Path):
        from .. import eb_stacks

        main = win.main
        self.win = win
        self.image_id, self.path = image_id, path
        si = stack.stack_info(path)
        cal = main._calibration(si, path)
        self.pixel_um = cal["pixel_um"][0] or 1.0
        self.z_um = cal["z_um"][0]
        ch = main.channel.value()
        self.n_channels = si.shape[1]
        self.dapi_channel = ch
        self._stacks: dict[int, stack.PlaneReader] = {}
        self.dapi = self.stack(ch)
        self.check_channel = win.check_channel(si.shape[1], ch)
        self.check = self.stack(self.check_channel) if self.check_channel else None
        self.folder = main.ws.root / "images" / image_id
        f = self.folder / "channel_check.csv"
        self.ratios = {}
        if f.exists() and self.check_channel:
            c = pd.read_csv(f)
            col = f"Ch{self.check_channel} ratio"
            if col in c and "Mark" in c:
                self.ratios = dict(zip(c["Mark"].astype(int), c[col].astype(float)))
        self.saved = eb_stacks.Saved.of(self.folder / eb_stacks.DIR)
        self._crops: dict = {}
        self._planes = {}
        self._proj = None
        self._mac = None
        self._cells = None
        self.mitotic_cache = None

    def stack(self, c: int):
        if c not in self._stacks:
            self._stacks[c] = stack.PlaneReader(self.path, c)
        return self._stacks[c]

    def crop(self, row: pd.Series):
        """This EB's saved crops (or None: measured before EB stacks were saved, or measured again since)."""
        if self.saved is None:
            return None
        k = int(row["Mark"])
        if k not in self._crops:
            try:
                self._crops[k] = self.saved.crop(row)
            except Exception:  # noqa: BLE001 - a damaged file: read the big image instead
                self._crops[k] = None
        return self._crops[k]

    def for_row(self, row: pd.Series, c: int):
        """Channel ``c`` for one EB row: its saved crops when there are some, else the whole channel."""
        crop = self.crop(row)
        return stack.CropStack(self.stack(c), crop, c) if crop is not None else self.stack(c)

    def reload_saved(self):
        from .. import eb_stacks

        self.saved = eb_stacks.Saved.of(self.folder / eb_stacks.DIR)
        self._crops = {}

    def cell_plane(self, c: int, transmitted: bool):
        """A 2D picture of channel ``c`` for the cell rows: DIC's sharpest slice (most contrast), or the max
        projection of a fluorescence channel."""
        if c not in self._planes:
            st = self.stack(c)
            if transmitted:
                sd = [float(np.asarray(st[z], np.float32).std()) for z in range(st.shape[0])]
                self._planes[c] = np.asarray(st[int(np.argmax(sd))], np.float32)
            else:
                self._planes[c] = np.asarray(st.max(), np.float32)
        return self._planes[c]

    @property
    def projection(self):
        if self._proj is None:
            self._proj = np.asarray(self.dapi.max(), np.float32)
        return self._proj

    def mac(self, cfg):
        if self._mac is None:
            from ..cells import macronuclei, settings

            self._mac = macronuclei(self.projection, self.pixel_um, settings(cfg))
        return self._mac

    def cells(self):
        """(labels, nuclei, marks with cells) saved for this image, read once (None where missing)."""
        if self._cells is None:
            import tifffile

            f = self.folder
            from ..cells import fill_holes

            labels = fill_holes(tifffile.imread(f / "cells.tif")) if (f / "cells.tif").exists() else None
            nuc = pd.read_csv(f / "nuclei.csv") if (f / "nuclei.csv").exists() else None
            marks = pd.read_csv(f / "marks_cells.csv") if (f / "marks_cells.csv").exists() else None
            self._cells = (labels, nuc, marks)
        return self._cells

    def cells_changed(self):
        self._cells = None
        self.mitotic_cache = None

    def close(self):
        for st in self._stacks.values():
            st.close()


class EBRow(QFrame):
    def __init__(self, win, row: pd.Series):
        super().__init__()
        self.win, self.row = win, row
        self.setFrameShape(QFrame.StyledPanel)
        lay = QHBoxLayout(self)
        self.pic = QLabel()
        lay.addWidget(self.pic)
        side = QVBoxLayout()
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setTextFormat(Qt.RichText)
        side.addWidget(self.title)
        r = QHBoxLayout()
        r.addWidget(QLabel("Quality"))
        self.q_btns = _choice(r, QUALITY, [GOOD, BAD])
        for b, v in zip(self.q_btns, QUALITY):
            b.clicked.connect(lambda _c=False, v=v: self.set("quality", v))
        side.addLayout(r)
        self.mic_row = QWidget()
        r = QHBoxLayout(self.mic_row)
        r.setContentsMargins(0, 0, 0, 0)
        r.addWidget(QLabel("MIC check"))
        self.m_btns = _choice(r, MIC, [BAD, GOOD])
        for b, v in zip(self.m_btns, MIC):
            b.clicked.connect(lambda _c=False, v=v: self.set("mic", v))
        side.addWidget(self.mic_row)
        r = QHBoxLayout()
        r.addWidget(QLabel("Selection"))
        self.s_ok = QPushButton("OK")
        self.s_ok.setCheckable(True)
        self.s_ok.setStyleSheet(f"QPushButton:checked {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        self.s_ok.clicked.connect(lambda _c=False: self.set("selection", "ok"))
        self.s_fix = QPushButton("Fix…")
        self.s_fix.setCheckable(True)
        self.s_fix.setStyleSheet(f"QPushButton:checked {{ background-color: {ACCENT}; color: black; font-weight: bold; }}")
        self.s_fix.clicked.connect(lambda _c=False: self.win.fix_selection(self))
        r.addWidget(self.s_ok)
        r.addWidget(self.s_fix)
        side.addLayout(r)
        self.note = QLineEdit()
        self.note.setPlaceholderText("note (optional)")
        self.note.editingFinished.connect(lambda: self.set("note", self.note.text(), advance=False))
        side.addWidget(self.note)
        r = QHBoxLayout()
        self.cell_btn = QPushButton("Its cell ▸")
        self.cell_btn.setToolTip("Show this EB's cell on the Cells tab.")
        self.cell_btn.clicked.connect(lambda _c=False: self.win.go_to_cell(str(self.row["image_id"]), self.cell))
        self.cell_btn.setEnabled(self.cell is not None)
        r.addWidget(self.cell_btn)
        self.stack_btn = QPushButton("Saved stack…")
        self.stack_btn.setToolTip("Open this EB's saved stack (every slice and channel, and FIJIDTAcc's selection "
                                  "mask) in its own viewer.")
        self.stack_btn.clicked.connect(lambda _c=False: self.win.open_eb_stack(self.row))
        r.addWidget(self.stack_btn)
        side.addLayout(r)
        side.addStretch(1)
        holder = QWidget()
        holder.setLayout(side)
        self.holder = holder
        lay.addWidget(holder)
        lay.addStretch(1)
        self.refresh(draw=True)
        _hold_buttons(holder, 300)  # after refresh: its texts and lists are filled in

    @property
    def key(self):
        return str(self.row["image_id"]), int(self.row["Mark"]), str(self.row.get("data", "raw"))

    @property
    def cell(self) -> int | None:
        c = self.row.get("cell")
        return int(float(c)) if c is not None and pd.notna(c) and float(c) > 0 else None

    def mousePressEvent(self, ev):  # noqa: N802 - Qt name
        self.win.select_eb(self)
        super().mousePressEvent(ev)

    def set(self, field, value, advance=True, **extra):
        iid, mark, data = self.key
        cur = self.win.review.eb(iid, mark, data).get(field, "")
        if field in ("quality", "mic") and cur == value:
            value = ""  # clicking the chosen one again clears it
        self.win.review.set_eb(iid, mark, field, value, data=data, row=self.row, **extra)
        self.refresh(draw=field == "selection")
        self.win.rows_changed()
        if advance and value and field == "quality":
            self.win.move(1)

    def refresh(self, draw: bool = False):
        iid, mark, data = self.key
        st = self.win.review.eb(iid, mark, data)
        _set_checked(self.q_btns, QUALITY, st.get("quality", ""))
        _set_checked(self.m_btns, MIC, st.get("mic", ""))
        sel = st.get("selection", "")
        self.s_ok.setChecked(sel == "ok")
        self.s_fix.setChecked(sel in ("threshold", "redrawn"))
        self.note.setText(str(st.get("note", "")))
        r = self.row
        mic = str(r.get("MIC check", "") or "")
        self.mic_row.setVisible(bool(mic) and mic != "nan")
        fq = r.get("FIJIDTAcc Quality")
        fq = str(r["Quality"]) if fq is None or pd.isna(fq) or str(fq) in ("", "nan") else str(fq)
        auto = "" if self.win.blind.isChecked() else (
            f" · FIJIDTAcc: <b style='color:{GOOD if fq == 'G' else BAD}'>{fq}</b>")
        mic_txt = f" · MIC check: <b style='color:{BAD}'>{mic}</b>" if mic.startswith("MIC") else ""
        cell = r.get("cell")
        where = (f" · cell {int(cell)}" if pd.notna(cell) and float(cell) > 0 else " · in no cell" if pd.notna(cell) else "")
        over = str(r.get("over_mac", "")).lower() in ("true", "1")
        over_txt = " · <b style='color:#f0a030'>over a MAC</b>" if over else ""
        crop = None
        try:
            crop = self.win.image_data(iid).crop(r) if data == "raw" else None
        except Exception:  # noqa: BLE001
            pass
        self.stack_btn.setEnabled(crop is not None)
        fixed = ""
        if sel in ("threshold", "redrawn"):
            fixed = f"<br>Fixed ({sel}): {float(st['area_um2']):.2f} µm²" if st.get("area_um2", "") != "" else ""
        self.title.setText(
            f"<b>EB {mark}</b> · {iid}<br><span style='color:#aaa'>{r.get('stratum', '')}</span><br>"
            f"Area {float(r['Area']):.2f} µm² · circ. {float(r.get('circularity', np.nan)):.2f}"
            f"{auto}{mic_txt}{where}{over_txt}{fixed}")
        if draw:
            _show_fitted(self, to_pixmap(self.win.strip(self.row)), self.win.eb_area)

    def set_current(self, on: bool, linked: bool = False):
        self.setStyleSheet(f"EBRow {{ border: 2px solid {ACCENT}; }}" if on else
                           f"EBRow {{ border: 2px dashed {ACCENT}; }}" if linked else "")


class SelectionDialog(QDialog):
    """Fix one EB's selection: a new threshold (FIJIDTAcc's rules, recomputed live) or an outline drawn in
    the viewer."""

    def __init__(self, win, ebrow: EBRow):
        super().__init__(win)
        from ..review import reselect

        self.win, self.ebrow = win, ebrow
        self.row = ebrow.row
        self.data = win.image_data(str(self.row["image_id"]))
        self.setWindowTitle(f"Fix the selection of EB {int(self.row['Mark'])}")
        lay = QVBoxLayout(self)
        self.pic = QLabel()
        lay.addWidget(self.pic)
        form = QFormLayout()
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0, 1e6)
        self.thr.setDecimals(1)
        thr0 = float(self.row.get("EB Threshold", np.nan))
        self.thr.setValue(thr0 if np.isfinite(thr0) else 0)
        self.thr.setSingleStep(max(abs(thr0) * 0.02, 1) if np.isfinite(thr0) else 10)
        self.thr.valueChanged.connect(self.preview)
        form.addRow(f"Threshold (FIJIDTAcc's: {thr0:.1f})", self.thr)
        self.info = QLabel()
        form.addRow(self.info)
        lay.addLayout(form)
        self._reselect = reselect
        row = QHBoxLayout()
        self.use_thr = QPushButton("Use this threshold")
        self.use_thr.clicked.connect(self.use_threshold)
        self.draw_btn = QPushButton("Draw it in the viewer…")
        self.draw_btn.clicked.connect(self.draw)
        self.use_drawn = QPushButton("Use the drawn outline")
        self.use_drawn.setEnabled(False)
        self.use_drawn.clicked.connect(self.use_drawing)
        for b in (self.use_thr, self.draw_btn, self.use_drawn):
            row.addWidget(b)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.mask = None
        self.preview()

    def preview(self, *_):
        d = self.data
        self.mask, area, mean, self.origin = self._reselect(d.dapi, self.row, d.pixel_um, self.thr.value(),
                                                             self.win.cfg, d.z_um)
        self.info.setText(f"Area {area:.2f} µm² (FIJIDTAcc {float(self.row['Area']):.2f}) · mean {mean:.1f}")
        self.area, self.mean = area, mean
        self.pic.setPixmap(to_pixmap(self.win.strip(self.row, mask=self.mask, checks=False)))

    def use_threshold(self):
        self.ebrow.set("selection", "threshold", advance=False, threshold=round(self.thr.value(), 2),
                       area_um2=round(self.area, 4), mean=round(self.mean, 3))
        self.accept()

    def draw(self):
        """Open the image in the viewer with the current outline as a labels layer to paint on."""
        main = self.win.main
        d = self.data
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve():
            main.load(d.path)
        H, W = main.dapi.shape[1:]
        lab = np.zeros((H, W), np.uint8)
        x0, y0 = self.origin
        n = self.mask.shape[0]
        ys, xs = np.nonzero(self.mask)
        ok = (ys + y0 >= 0) & (ys + y0 < H) & (xs + x0 >= 0) & (xs + x0 < W)
        lab[ys[ok] + y0, xs[ok] + x0] = 1
        if EDIT_LAYER in main.viewer.layers:
            main.viewer.layers.remove(EDIT_LAYER)
        layer = main.viewer.add_labels(lab, name=EDIT_LAYER, scale=main._scale()[1:], opacity=0.6)
        layer.selected_label = 1
        layer.brush_size = 2
        layer.mode = "paint"
        main.viewer.layers.selection.active = layer
        z, py, px = main._scale()
        main.viewer.dims.set_point(0, (int(self.row["Slice"]) - 1) * z)
        main.viewer.camera.center = (main.viewer.camera.center[0], (y0 + n / 2) * py, (x0 + n / 2) * px)
        main.viewer.camera.zoom = max(main.viewer.camera.zoom, 6.0)
        self._box = (x0, y0, n)
        self.use_drawn.setEnabled(True)
        self.info.setText("Paint the EB in the viewer (brush = 1, eraser = 0), then 'Use the drawn outline'.")

    def use_drawing(self):
        from ..review import measure_mask

        main = self.win.main
        layer = main.viewer.layers[EDIT_LAYER] if EDIT_LAYER in main.viewer.layers else None
        if layer is None:
            return
        x0, y0, n = self._box
        full = np.asarray(layer.data) > 0
        H, W = full.shape
        ys = np.clip(np.arange(y0, y0 + n), 0, H - 1)
        xs = np.clip(np.arange(x0, x0 + n), 0, W - 1)
        mask = full[np.ix_(ys, xs)]
        d = self.data
        area, mean = measure_mask(d.dapi, self.row, mask, d.pixel_um, self.win.cfg, d.z_um)
        iid, mark, data = self.ebrow.key
        self.win.review.save_selection(iid, mark, mask, (x0, y0), int(self.row["Slice"]), data)
        self.ebrow.set("selection", "redrawn", advance=False, threshold="", area_um2=round(area, 4), mean=round(mean, 3))
        main.viewer.layers.remove(EDIT_LAYER)
        self.accept()


class CellRow(QFrame):
    def __init__(self, win, row: pd.Series):
        super().__init__()
        self.win, self.row = win, row
        self.setFrameShape(QFrame.StyledPanel)
        lay = QHBoxLayout(self)
        self.pic = QLabel()
        lay.addWidget(self.pic)
        side = QVBoxLayout()
        self.title = QLabel()
        self.title.setTextFormat(Qt.RichText)
        self.title.setWordWrap(True)
        side.addWidget(self.title)
        r = QHBoxLayout()
        r.addWidget(QLabel("Quality"))
        self.k_btns = _choice(r, ("keep", "exclude"), [GOOD, BAD])
        for b, v in zip(self.k_btns, ("keep", "exclude")):
            b.clicked.connect(lambda _c=False, v=v: self.set("keep", v))
        side.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(QLabel("Outline"))
        self.o_ok = QPushButton("OK")
        self.o_ok.setCheckable(True)
        self.o_ok.setStyleSheet(f"QPushButton:checked {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        self.o_ok.clicked.connect(lambda _c=False: self.set("outline", "ok"))
        self.o_fix = QPushButton("Fix in viewer")
        self.o_fix.clicked.connect(lambda _c=False: self.win.fix_cell(self))
        self.o_done = QPushButton("Save fixed outline")
        self.o_done.setStyleSheet(f"QPushButton:checked {{ background-color: {ACCENT}; color: black; font-weight: bold; }}")
        self.o_done.setCheckable(True)
        self.o_done.clicked.connect(lambda _c=False: self.win.save_cell_fix(self))
        for b in (self.o_ok, self.o_fix, self.o_done):
            r.addWidget(b)
        side.addLayout(r)
        # quick outline tools: each one saves at once and logs the edit (no painting needed)
        r = QHBoxLayout()
        flag = str(row.get("flag", "") or "")
        self.split_btn = QPushButton("Split in 2")
        self.split_btn.setToolTip("Two cells outlined as one: cut midway between its MACs (or through a MAC that is "
                                  "two touching ones, or across the middle).")
        if "large" in flag or "2+" in flag:
            self.split_btn.setStyleSheet("QPushButton { background-color: #f0a030; color: black; font-weight: bold; }")
        self.split_btn.clicked.connect(lambda _c=False: self.win.edit_cell(self, "split"))
        r.addWidget(self.split_btn)
        self.merge_with = QComboBox()
        self.merge_with.setToolTip("Neighbouring cells: pick one and click Merge (two halves of one cell).")
        r.addWidget(self.merge_with)
        b = QPushButton("Merge")
        b.clicked.connect(lambda _c=False: self.win.edit_cell(self, "merge", other=self.merge_with.currentData()))
        r.addWidget(b)
        side.addLayout(r)
        r = QHBoxLayout()
        for text, what, tip in (("Grow", "grow", "1 µm bigger, into the background only"),
                                ("Shrink", "shrink", "1 µm smaller"),
                                ("Redraw…", "redraw", "Click around the cell in the viewer (polygon), then 'Save outline'"),
                                ("Delete", "delete", "Not a cell: remove the outline")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, w=what: self.win.edit_cell(self, w))
            r.addWidget(b)
        side.addLayout(r)
        r = QHBoxLayout()
        self.points_btn = QPushButton("Drag points…")
        self.points_btn.setToolTip("Points all around the outline in the viewer: drag them and the cell follows. "
                                   "I adds a point (click the line), X removes one, D goes back to dragging.")
        self.points_btn.clicked.connect(lambda _c=False: self.win.edit_cell(self, "points"))
        r.addWidget(self.points_btn)
        self.use_drawn = QPushButton("Save outline")
        self.use_drawn.setToolTip("Save the outline moved with points (or drawn with Redraw…) as this cell.")
        self.use_drawn.setEnabled(False)
        self.use_drawn.clicked.connect(lambda _c=False: self.win.edit_cell(self, "polygon"))
        r.addWidget(self.use_drawn)
        self.cancel_drawn = QPushButton("Cancel")
        self.cancel_drawn.setToolTip("Put the outline back as it was (nothing saved).")
        self.cancel_drawn.setEnabled(False)
        self.cancel_drawn.clicked.connect(lambda _c=False: self.win.cancel_outline())
        r.addWidget(self.cancel_drawn)
        side.addLayout(r)
        self.ebs_btn = QPushButton("Its EBs ▸")
        self.ebs_btn.setToolTip("Show the EBs in this cell on the EBs tab.")
        self.ebs_btn.clicked.connect(lambda _c=False: self.win.go_to_ebs(str(self.row["image_id"]), int(self.row["cell"])))
        self.add_btn = QPushButton("Add missed EB here…")
        self.add_btn.setToolTip("Mark an EB in this cell that has no blue cross (opens the viewer in add mode).")
        self.add_btn.clicked.connect(lambda _c=False: self.win.add_eb(str(self.row["image_id"]), float(self.row["x"]),
                                                                      float(self.row["y"])))
        r = QHBoxLayout()
        r.addWidget(self.ebs_btn)
        r.addWidget(self.add_btn)
        side.addLayout(r)
        self.counts = QLabel()
        self.counts.setTextFormat(Qt.RichText)
        self.counts.setWordWrap(True)
        self.counts.setToolTip("This cell's counts (yours where you changed them). EBs and MACs: DAPI. MICs: "
                               "DAPI spots (yellow circles). Mitotic MICs: MICs away from the MAC (red crosses: "
                               "an EB mark the channel 3 check says is a MIC).")
        side.addWidget(self.counts)
        r = QHBoxLayout()
        self.macs, self.mics, self.mitotic = QSpinBox(), QSpinBox(), QSpinBox()
        self.mitotic.setToolTip("Mitotic MICs: of the MICs, how many are away from the MAC (dividing). "
                                "Check them on channel 3.")
        for lab, sp, field in (("MACs", self.macs, "macronuclei"), ("MICs", self.mics, "micronuclei"),
                               ("mitotic", self.mitotic, "mitotic_mics")):
            sp.setRange(0, 20)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(lambda v, f=field: self.set(f, v))
            r.addWidget(QLabel(lab))
            r.addWidget(sp)
        side.addLayout(r)
        self.note = QLineEdit()
        self.note.setPlaceholderText("note (optional)")
        self.note.editingFinished.connect(lambda: self.set("note", self.note.text()))
        side.addWidget(self.note)
        side.addStretch(1)
        holder = QWidget()
        holder.setLayout(side)
        self.holder = holder
        lay.addWidget(holder)
        lay.addStretch(1)
        self.refresh(draw=True)
        _hold_buttons(holder, 440)  # after refresh: its texts and lists are filled in

    @property
    def key(self):
        return str(self.row["image_id"]), int(self.row["cell"])

    def mousePressEvent(self, ev):  # noqa: N802 - Qt name
        self.win.select_cell(self)
        super().mousePressEvent(ev)

    def set_current(self, on: bool):
        self.setStyleSheet(f"CellRow {{ border: 2px solid {ACCENT}; }}" if on else "")

    def set(self, field, value):
        iid, cell = self.key
        cur = self.win.review.cell(iid, cell).get(field, "")
        if field == "keep" and cur == value:
            value = ""
        if field in ("macronuclei", "micronuclei", "mitotic_mics"):
            auto = self.row.get(field)
            if pd.notna(auto) and int(value) == int(float(auto)) and cur == "":
                return  # unchanged from the automatic count
        self.win.review.set_cell(iid, cell, field, value)
        self.refresh()
        self.win.rows_changed()

    def refresh(self, draw: bool = False):
        iid, cell = self.key
        st = self.win.review.cell(iid, cell)
        _set_checked(self.k_btns, ("keep", "exclude"), st.get("keep", ""))
        self.o_ok.setChecked(st.get("outline", "") == "ok")
        self.o_done.setChecked(st.get("outline", "") == "fixed")
        r = self.row
        final = {}
        for sp, field in ((self.macs, "macronuclei"), (self.mics, "micronuclei"), (self.mitotic, "mitotic_mics")):
            v = st.get(field, "")
            v = v if v != "" else r.get(field)
            final[field] = int(float(v)) if pd.notna(v) and str(v) not in ("", "nan") else 0
            sp.blockSignals(True)
            sp.setValue(final[field])
            sp.blockSignals(False)
        n_eb = int(r.get("ebs_marked", 0) or 0)
        good = r.get("ebs_good")
        big = "font-size:15px; font-weight:bold"
        self.counts.setText(
            f"<span style='{big}'>EBs {n_eb}</span>"
            + (f" <span style='color:#aaa'>({int(good)} good)</span>" if pd.notna(good) else "")
            + f" &nbsp;·&nbsp; <span style='{big}'>MAC {final['macronuclei']}</span>"
            + f" &nbsp;·&nbsp; <span style='{big}'>MIC {final['micronuclei']}</span>"
            + f" &nbsp;·&nbsp; <span style='{big}; color:#e05050'>mitotic {final['mitotic_mics']}</span>")
        self.note.setText(str(st.get("note", "")))
        flag = str(r.get("flag", "") or "")
        flag = "" if flag == "nan" else flag
        good = r.get("ebs_good")
        self.title.setText(
            f"<b>Cell {cell}</b> · {iid}<br>{float(r['area_um2']):.0f} µm² · EBs marked {int(r['ebs_marked'])}"
            + (f", good {int(good)}" if pd.notna(good) else "")
            + (f" · over a MAC: {int(r['ebs_over_mac'])}" if pd.notna(r.get("ebs_over_mac")) and int(r["ebs_over_mac"]) else "")
            + (f"<br><b style='color:#f0a030'>⚑ {flag}</b>" if flag else "")
            + f"<br><span style='color:#aaa'>found: {r.get('macronuclei', '–')} MAC, {r.get('micronuclei', '–')} MIC</span>")
        mitotic = r.get("mitotic_mics")
        if pd.notna(mitotic) and str(mitotic) not in ("", "nan") and int(float(mitotic)):
            self.title.setText(self.title.text() + f" <span style='color:#aaa'>({int(float(mitotic))} away from the MAC: mitotic)</span>")
        n_ebs = int(r.get("ebs_marked", 0) or 0)
        self.ebs_btn.setText(f"Its EBs ({n_ebs}) ▸")
        self.ebs_btn.setEnabled(n_ebs > 0)
        if draw:
            self.merge_with.clear()
            labels = self.win.image_data(iid).cells()[0]
            if labels is not None:
                from ..cells import neighbours

                for c in neighbours(labels, cell):
                    self.merge_with.addItem(f"with cell {c}", c)
            _show_fitted(self, to_pixmap(self.win.cell_picture(self.row)), self.win.cell_area)


class ReviewWindow(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.review = Review(main.ws)
        self.setWindowTitle("Review EBs and cells")
        self._fit_screen()
        self._data: dict[str, ImageData] = {}
        self.queue = pd.DataFrame()
        self._added_from: dict[str, int] = {}
        self.cells = pd.DataFrame()
        self.page = 0
        self.cell_page = 0
        self.current = 0
        self.rows: list[EBRow] = []
        self.cell_rows: list[CellRow] = []
        self.show_overview = True
        self._key_labels: list[tuple[QLabel, tuple]] = []
        try:
            from napari.qt import get_stylesheet

            self.setStyleSheet(get_stylesheet(str(main.viewer.theme)))
        except Exception:  # noqa: BLE001 - only cosmetic
            pass

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Reviewer"))
        self.reviewer = QLineEdit(self.review.reviewer)
        self.reviewer.setMaximumWidth(160)
        self.reviewer.setToolTip("Saved with every change, so the audit log says who decided what.")
        self.reviewer.editingFinished.connect(self._reviewer_changed)
        top.addWidget(self.reviewer)
        top.addWidget(QLabel("Review"))
        self.scope = QComboBox()
        self.scope.addItem("the review sample", "sample")
        self.scope.addItem("this image", "image")
        self.scope.addItem("images selected in the list", "selected")
        self.scope.addItem("cell model images", "cell_model")
        self.scope.currentIndexChanged.connect(lambda _i: self.reload())
        top.addWidget(self.scope)
        b = QPushButton("Make sample…")
        b.setToolTip("A random set of measured EBs spread evenly over the groups (strain, replicate).")
        b.clicked.connect(lambda _c=False: self.make_sample_dialog())
        top.addWidget(b)
        self.only_open = QCheckBox("only not reviewed")
        self.only_open.toggled.connect(lambda _on: self.reload())
        top.addWidget(self.only_open)
        self.blind = QCheckBox("hide FIJIDTAcc's call")
        self.blind.setToolTip("Judge each EB without seeing what FIJIDTAcc said.")
        self.blind.toggled.connect(lambda _on: [r.refresh() for r in self.rows])
        top.addWidget(self.blind)
        top.addStretch(1)
        lay.addLayout(top)
        top = QHBoxLayout()  # second row: a laptop screen is too narrow for one
        b = QPushButton("Export answer key (ebmn tune)…")
        b.clicked.connect(lambda _c=False: self.export_labels())
        top.addWidget(b)
        b = QPushButton("Save reviewed tables")
        b.setToolTip("results/reviewed_results.csv (every EB with its final call and area) and "
                     "results/reviewed_cells.csv (cells with final counts, EBs good by the reviewed calls).")
        b.clicked.connect(lambda _c=False: self.save_tables())
        top.addWidget(b)
        b = QPushButton("Statistics…")
        b.setToolTip("Opens Compare groups: tick the strains (control first), then 'All stats + animation'. "
                     "The statistics use this review.")
        b.clicked.connect(lambda _c=False: self.main.open_compare())
        top.addWidget(b)
        top.addStretch(1)
        lay.addLayout(top)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.channel_box = QGroupBox("Channels shown (tick) and their colours")
        self.channel_row = QHBoxLayout(self.channel_box)
        self.channel_row.setContentsMargins(6, 2, 6, 2)
        self._channel_widgets: dict[int, tuple] = {}
        lay.addWidget(self.channel_box)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        # EBs
        w = QWidget()
        wl = QVBoxLayout(w)
        pager = QHBoxLayout()
        for text, slot in (("◀ Previous", lambda: self.turn(-1)), ("Next ▶", lambda: self.turn(1)),
                           ("Next not reviewed", lambda: self.next_open())):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, s=slot: s())
            pager.addWidget(b)
        b = QPushButton("✓ All good, next page")
        b.setStyleSheet(f"QPushButton {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        b.setToolTip("Every EB on this page: FIJIDTAcc's call and its selection are right (the MIC check too, "
                     "where it flagged one). Calls you already made are kept. Logged as 'All good'. Then the next page.")
        b.clicked.connect(lambda _c=False: self.all_good_ebs())
        pager.addWidget(b)
        self.page_label = QLabel()
        pager.addWidget(self.page_label)
        pager.addStretch(1)
        wl.addLayout(pager)
        keys = QLabel("Keys: G / B quality · M / N MIC or not · O selection OK · ↑ ↓ move")
        keys.setWordWrap(True)
        wl.addWidget(keys)
        r = QHBoxLayout()
        lab = _key_label(EB_KEY)
        self._key_labels.append((lab, EB_KEYS))
        r.addWidget(lab)
        r.addStretch(1)
        b = QPushButton("Markers…")
        b.setToolTip("Change the colour, shape and size of every marker and outline.")
        b.clicked.connect(lambda _c=False: self.edit_markers())
        r.addWidget(b)
        wl.addLayout(r)
        self.eb_area = QScrollArea()
        self.eb_area.setWidgetResizable(True)
        wl.addWidget(self.eb_area, 1)
        self.tabs.addTab(w, "EBs")
        # cells
        w = QWidget()
        wl = QVBoxLayout(w)
        pager = QHBoxLayout()
        for text, d in (("◀ Previous", -1), ("Next ▶", 1)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, d=d: self.turn_cells(d))
            pager.addWidget(b)
        b = QPushButton("✓ All good, next image")
        b.setStyleSheet(f"QPushButton {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        b.setToolTip("Every cell of this image without a flag: keep it, outline OK. Flagged cells (orange) are left "
                     "for you. Calls you already made are kept. Logged as 'All good'. Then the next image.")
        b.clicked.connect(lambda _c=False: self.all_good_cells())
        pager.addWidget(b)
        self.cell_label = QLabel()
        pager.addWidget(self.cell_label)
        pager.addStretch(1)
        wl.addLayout(pager)
        pager = QHBoxLayout()
        self.finished = QCheckBox("All outlines right: use for the cell model")
        self.finished.setToolTip("Tick when every cell of this image has a right outline, also cells at the image edge, "
                                 "and nothing else is outlined. Only ticked images teach (or test) the cell model.")
        self.finished.toggled.connect(self.set_finished)
        pager.addWidget(self.finished)
        pager.addStretch(1)
        wl.addLayout(pager)
        pager = QHBoxLayout()
        lab = _key_label(CELL_KEY)
        self._key_labels.append((lab, CELL_KEYS))
        pager.addWidget(lab)
        b = QPushButton("Markers…")
        b.clicked.connect(lambda _c=False: self.edit_markers())
        pager.addWidget(b)
        wl.addLayout(pager)
        self.cell_area = QScrollArea()
        self.cell_area.setWidgetResizable(True)
        wl.addWidget(self.cell_area, 1)
        self.tabs.addTab(w, "Cells")
        self.focus: dict = {}  # what was picked last on either tab: {"image", "cell", "mark"}; the other tab follows
        self.tabs.currentChanged.connect(self._tab_changed)

        for key, fn in (("G", lambda: self._key("quality", "G")), ("B", lambda: self._key("quality", "B")),
                        ("M", lambda: self._key("mic", "MIC")), ("N", lambda: self._key("mic", "not MIC")),
                        ("O", lambda: self._key("selection", "ok")), ("Down", lambda: self.move(1)),
                        ("Up", lambda: self.move(-1))):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)
        self.reload()

    def showEvent(self, ev):
        super().showEvent(ev)
        _fit_rows(self.rows, self.eb_area)
        _fit_rows(self.cell_rows, self.cell_area)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        _fit_rows(self.rows, self.eb_area)
        _fit_rows(self.cell_rows, self.cell_area)

    def _fit_screen(self):
        """1320 x 900, or less on a smaller screen (a 1536 x 864 laptop): the whole window stays on it."""
        w, h = 1320, 900
        screen = self.screen() if hasattr(self, "screen") else None
        if screen is None:
            from qtpy.QtWidgets import QApplication

            screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w, h = min(w, avail.width() - 20), min(h, avail.height() - 60)
        self.resize(max(w, 640), max(h, 480))

    # -------------------------------------------------------------- settings and data
    @property
    def cfg(self) -> dict:
        return self.main._explain_cfg()

    def check_channel(self, n_channels: int, dapi: int) -> int | None:
        mic = self.main.mic_settings()
        c = mic[0] if mic else self.main.default_check_channel()
        return c if c and c != dapi and c <= n_channels else None

    def image_data(self, image_id: str) -> ImageData:
        if image_id in self._data:
            self._data[image_id] = self._data.pop(image_id)  # most recently used last: dropped last
        else:
            if len(self._data) > 4:
                self._data.pop(next(iter(self._data))).close()
            path = self.review.image_path(image_id)
            if path is None:
                raise FileNotFoundError(f"{image_id} is not in this workspace's manifest")
            self._data[image_id] = ImageData(self, image_id, path)
        return self._data[image_id]

    def _preload(self, image_id: str | None, cells: bool = False):
        """Read the next image while this one is looked at (projection, cells, MACs; for the Cells tab also
        the other channels' planes), one small step at a time when the app is idle, so 'Next' is quick.
        Any error is left for when the image is really shown."""
        if not image_id:
            return
        from qtpy.QtCore import QTimer

        token = object()
        self._preload_token = token

        def steps():
            d = self.image_data(image_id)
            yield lambda: d.projection
            yield lambda: self._ensure_whole(image_id)
            yield d.cells
            yield lambda: d.mac(self.main._cells_cfg())
            if cells:
                for c in self.shown_channels(d):
                    yield lambda c=c: d.cell_plane(c, self.is_transmitted(c, d.n_channels))

        it = steps()

        def run():
            if self._preload_token is not token:  # the user moved on: preload the new next image instead
                return
            if loading.busy():  # something is being loaded now: wait for it
                QTimer.singleShot(300, run)
                return
            try:
                step = next(it, None)
                if step is None:
                    return
                step()
            except Exception:  # noqa: BLE001
                return
            QTimer.singleShot(50, run)

        QTimer.singleShot(300, run)

    def strip(self, row: pd.Series, mask=None, checks: bool = True):
        from ..review_pictures import eb_strip

        d = self.image_data(str(row["image_id"]))
        iid, mark, data = str(row["image_id"]), int(row["Mark"]), str(row.get("data", "raw"))
        raw = data == "raw"  # saved EB stacks are of the raw image
        dapi = d.for_row(row, d.dapi_channel) if raw else d.dapi
        crop = d.crop(row) if raw else None
        st = self.review.eb(iid, mark, data) if mask is None else {}
        if st.get("selection") == "redrawn":
            got = self.review.load_selection(iid, mark, data)
            mask = got[0] if got else None
        elif st.get("selection") == "threshold" and st.get("threshold", "") != "":
            from ..review import reselect

            thr = float(st["threshold"])
            mask = reselect(dapi, row, d.pixel_um, thr, self.cfg, d.z_um)[0]
        extra = []
        if checks:
            for c in self.shown_channels(d):
                is_check = c == d.check_channel
                r = d.ratios.get(mark) if is_check else None
                flag = is_check and str(row.get("MIC check", "")).startswith("MIC")
                extra.append({"stack": d.for_row(row, c) if raw else d.stack(c), "label": self.channel_label(c),
                              "color": self.color(c), "ratio": r, "flag": flag})
        return eb_strip(dapi, row, d.pixel_um, self.cfg, d.z_um, mask=mask, extra=extra,
                        dapi_color=self.color(d.dapi_channel), style=self.style(),
                        auto_mask=crop.mask if crop is not None else None)

    # -------------------------------------------------------------- channels and colours
    def _first_image(self) -> ImageData | None:
        ids = list(dict.fromkeys(self.queue["image_id"].astype(str))) if len(self.queue) else self.cell_image_ids()
        for iid in ids[:1]:
            try:
                return self.image_data(iid)
            except Exception:  # noqa: BLE001
                return None
        return None

    def is_transmitted(self, c: int, n: int) -> bool:
        from ..channels import is_transmitted

        name = self.main.channel_names().get(c, "")
        return is_transmitted(name) or (c == 1 and not name and n >= 3)  # Lee lab: channel 1 is DIC

    def channel_label(self, c: int) -> str:
        name = self.main.channel_names().get(c, "")
        return f"ch{c}" + (f" {name}" if name else "")

    def _default_channels(self, d: ImageData) -> list[int]:
        out = [c for c in range(1, d.n_channels + 1) if c != d.dapi_channel and self.is_transmitted(c, d.n_channels)]
        if d.check_channel:
            out.insert(0, d.check_channel)
        return out

    def shown_channels(self, d: ImageData) -> list[int]:
        saved = self.main.ws.settings.get("review_channels")
        chosen = [int(c) for c in saved] if saved is not None else self._default_channels(d)
        chosen = [c for c in chosen if c != d.dapi_channel and c <= d.n_channels]
        if d.check_channel in chosen:  # the MIC channel first
            chosen = [d.check_channel] + [c for c in chosen if c != d.check_channel]
        return chosen

    def color(self, c: int) -> str:
        saved = self.main.ws.settings.get("review_colors") or {}
        if str(c) in saved:
            return saved[str(c)]
        d = self._first_image()
        n = d.n_channels if d else int(self.main.info.get("n_channels", 1) or 1)
        if d is not None and c == d.dapi_channel:
            return "gray"
        if self.is_transmitted(c, n):
            return "gray"
        if d is not None and c == d.check_channel:
            return "magenta"
        return {1: "yellow", 3: "magenta", 4: "yellow"}.get(c, "green")

    def _build_channels(self):
        while self.channel_row.count():
            w = self.channel_row.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self._channel_widgets = {}
        d = self._first_image()
        if d is None:
            self.channel_box.setVisible(False)
            return
        self.channel_box.setVisible(True)
        shown = set(self.shown_channels(d))
        for c in range(1, d.n_channels + 1):
            box = QCheckBox(self.channel_label(c) + (" (DAPI)" if c == d.dapi_channel else
                                                     " (DIC)" if self.is_transmitted(c, d.n_channels) and
                                                     not self.main.channel_names().get(c) else
                                                     " (MIC check)" if c == d.check_channel else ""))
            box.setChecked(c == d.dapi_channel or c in shown)
            box.setEnabled(c != d.dapi_channel)
            box.toggled.connect(lambda _on: self._channels_changed())
            col = QComboBox()
            for name in COLORS:
                col.addItem(name)
            cur = self.color(c)
            if col.findText(cur) < 0:
                col.addItem(cur)
            col.setCurrentText(cur)
            col.currentTextChanged.connect(lambda _t: self._channels_changed())
            self.channel_row.addWidget(box)
            self.channel_row.addWidget(col)
            self._channel_widgets[c] = (box, col)
        self.channel_row.addStretch(1)

    def _channels_changed(self):
        d = self._first_image()
        shown = [c for c, (b, _) in self._channel_widgets.items() if b.isChecked() and (d is None or c != d.dapi_channel)]
        colors = {str(c): col.currentText() for c, (_, col) in self._channel_widgets.items()}
        self.main.ws.save_settings(review_channels=shown, review_colors=colors)
        self._fill_rows()
        if self.tabs.currentIndex() == 1:
            self._fill_cells()

    # -------------------------------------------------------------- markers and key
    def style(self) -> dict:
        return style_of(self.main.ws.settings.get("review_markers") or {})

    def set_marker(self, k: str, **values):
        """Change one marker (``color``, ``shape``, ``size``, ``width``); saved and redrawn."""
        saved = dict(self.main.ws.settings.get("review_markers") or {})
        saved[k] = {**(saved.get(k) or {}), **values}
        self.main.ws.save_settings(review_markers=saved)
        self.markers_changed()

    def markers_changed(self):
        for lab, keys in self._key_labels:
            lab.setText(_key_text(key(keys, self.style())))
        self._fill_rows()
        if self.tabs.currentIndex() == 1:
            self._fill_cells()

    def edit_markers(self):
        dlg = MarkersDialog(self)
        dlg.setModal(False)
        dlg.show()
        self._markers_dialog = dlg
        return dlg

    def _reviewer_changed(self):
        self.review.reviewer = self.reviewer.text()

    def scope_ids(self) -> list[str] | str:
        s = self.scope.currentData()
        if s == "sample":
            return "sample"
        if s == "image":
            return [self.main.ws.image_id(self.main.path)] if self.main.path is not None else []
        if s == "cell_model":  # always in the same order, so ticking one does not move the pages
            return list(masks.images(self.main.ws)["image_id"])
        return self.main.selected_image_ids()

    @loading.while_("Reading the review list…")
    def reload(self):
        self.review = Review(self.main.ws, self.reviewer.text() if hasattr(self, "reviewer") else None)
        scope = self.scope_ids()
        if scope == "sample" and self.review.sample().empty:
            self.queue = pd.DataFrame()
            self.status.setText("No review sample yet: click 'Make sample…', or review this image or the selected images.")
            self._fill_rows()
            return
        self.queue = self.review.queue(scope)
        self._build_channels()
        for lab, keys in self._key_labels:
            lab.setText(_key_text(key(keys, self.style())))
        if self.only_open.isChecked() and len(self.queue):
            self.queue = self.queue[~self.queue["Quality review"].isin(QUALITY)].reset_index(drop=True)
        self.page = 0
        self.current = 0
        self._fill_rows()
        self.rows_changed()
        if self.tabs.currentIndex() == 1:
            self.show_cells()

    # -------------------------------------------------------------- EBs, one image per page
    def _pages(self) -> list[tuple[str, list[int]]]:
        """(image id, queue rows) per page: the queue split by image (in review order), at most EB_PAGE rows."""
        if not len(self.queue):
            return []
        if getattr(self, "_pages_of", None) is not None and self._pages_of[0] is self.queue:
            return self._pages_of[1]
        by: dict[str, list[int]] = {}
        for i, iid in enumerate(self.queue["image_id"].astype(str)):
            by.setdefault(iid, []).append(i)
        pages = [(iid, idx[k:k + EB_PAGE]) for iid, idx in by.items() for k in range(0, len(idx), EB_PAGE)]
        self._pages_of = (self.queue, pages)
        return pages

    def _image_header(self, iid: str, part: str = "") -> QWidget:
        """Image name, group, counts and the overview picture (hide / show)."""
        w = QFrame()
        w.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        title = QLabel(f"<b style='font-size:14px'>{iid}</b> {part}")
        title.setTextFormat(Qt.RichText)
        top.addWidget(title)
        top.addStretch(1)
        add = QPushButton("Add missed EB…")
        add.setToolTip("An EB nobody marked: opens the image in the viewer with the EB marks layer in add mode. "
                       "Click the EB (on its brightest slice), then 'Measure added EBs'.")
        add.clicked.connect(lambda _c=False: self.add_eb(iid))
        top.addWidget(add)
        meas = QPushButton("Measure added EBs")
        meas.setToolTip("Saves the marks and measures the image again with FIJIDTAcc. Marks keep their numbers "
                        "(new ones come last), so reviews stay attached; new EBs are logged as added in review "
                        "and counted in their cells.")
        meas.clicked.connect(lambda _c=False: self.measure_added(iid))
        top.addWidget(meas)
        try:
            has_stacks = self.image_data(iid).saved is not None
        except Exception:  # noqa: BLE001
            has_stacks = True
        if not has_stacks and not self.review._image_results(iid).empty:
            sv = QPushButton("Save EB stacks")
            sv.setToolTip("Measured before EB stacks were saved: save every EB's box (all slices and channels) and "
                          "FIJIDTAcc's selection mask now (images/<id>/eb_stacks). Review rows then load faster.")
            sv.clicked.connect(lambda _c=False: self.save_eb_stacks(iid))
            top.addWidget(sv)
        btn = QPushButton("Hide overview" if self.show_overview else "Show overview")
        top.addWidget(btn)
        lay.addLayout(top)
        st = self.style()
        sym = lambda k: f"<span style='color:{st[k]['color']}; font-weight:bold'>{SYMBOL[st[k]['shape']]}</span>"  # noqa: E731
        okey = QLabel(f"Overview key: EBs coloured by call <span style='color:#5fd068'><b>G</b></span> "
                      f"<span style='color:#ff6b6b'><b>B</b></span> <span style='color:#ffd84a'><b>S</b></span> "
                      f"(white number = mark) · {sym('mitotic')} mitotic MIC · {sym('mic')} MIC · {sym('mac')} MAC · "
                      f"<span style='color:{st['cell']['color']}'>━ cells (number = cell)</span>")
        okey.setTextFormat(Qt.RichText)
        lay.addWidget(okey)
        pic = QLabel()
        lay.addWidget(pic)

        def draw():
            if self.show_overview:
                try:
                    pic.setPixmap(to_pixmap(self.overview_picture(iid)))
                except Exception as e:  # noqa: BLE001
                    pic.setText(f"No overview: {e}")
            pic.setVisible(self.show_overview)
            okey.setVisible(self.show_overview)

        def toggle():
            self.show_overview = not self.show_overview
            btn.setText("Hide overview" if self.show_overview else "Show overview")
            draw()

        btn.clicked.connect(lambda _c=False: toggle())
        draw()
        return w

    def overview_picture(self, iid: str):
        """The whole image: every EB numbered and coloured by its call, cells, MACs and MICs, and the counts."""

        from ..review_pictures import overview

        d = self.image_data(iid)
        folder = self.main.ws.root / "images" / iid
        res = self.review._image_results(iid)
        ebs, title = None, f"{iid}"
        if not res.empty and {"User X", "User Y"} <= set(res):
            res.insert(0, "image_id", iid)
            t = self.review.with_reviews(res)
            q = t["Reviewed Quality"].astype(str)
            ebs = pd.DataFrame({"x": t["User X"].astype(float), "y": t["User Y"].astype(float),
                                "mark": t["Mark"].astype(int), "quality": q})
            ebs["mitotic"] = self._mitotic(iid, ebs)
            title = (f"{len(t)} EBs: {int((q == 'G').sum())} G, {int((q == 'B').sum())} B"
                     + (f", {int((q == 'S').sum())} S" if (q == "S").any() else "")
                     + (f" ({int(t['reviewed'].sum())} reviewed)" if t["reviewed"].any() else ""))
        else:
            mf = folder / "marks.csv"
            if mf.exists():
                m = pd.read_csv(mf)
                ebs = pd.DataFrame({"x": m["x"], "y": m["y"], "mark": range(1, len(m) + 1)})
                title = f"{len(m)} EBs marked, not measured yet"
        labels, nuc, _ = d.cells()
        if labels is not None:
            cq = self.review.cells_queue([iid])
            kept = cq[cq["counted"].astype(bool)] if len(cq) else cq
            good = pd.to_numeric(kept.get("ebs_good"), errors="coerce") if len(kept) else pd.Series(dtype=float)
            title += f" · {int(labels.max())} cells ({len(kept)} counted)"
            if len(kept) and good.notna().any():
                title += f" · {good.mean():.2f} good EBs per cell"
        return overview(d.projection, d.pixel_um, ebs, labels, nuc, d.mac(self.main._cells_cfg()), width=620,
                        dapi_color=self.color(d.dapi_channel), style=self.style(), title=title)

    @loading.while_("Drawing the EBs…")
    def _fill_rows(self):
        box = QWidget()
        bl = QVBoxLayout(box)
        self.rows = []
        pages = self._pages()
        self.page = min(self.page, max(len(pages) - 1, 0))
        if pages:
            iid, idx = pages[self.page]
            with contextlib.suppress(Exception):  # shown as it is
                self._ensure_whole(iid)
            n_img = sum(1 for p in pages if p[0] == iid)
            k_img = sum(1 for p in pages[:self.page + 1] if p[0] == iid)
            stratum = str(self.queue.iloc[idx[0]].get("stratum", ""))
            bl.addWidget(self._image_header(iid, f"· {stratum}" + (f" · part {k_img} of {n_img}" if n_img > 1 else "")))
            for n_done, i in enumerate(idx, 1):
                loading.step(f"EBs of {iid}", n_done, len(idx))
                try:
                    r = EBRow(self, self.queue.iloc[i])
                except Exception as e:  # noqa: BLE001 - an unreadable image should not stop the review
                    r = QLabel(f"EB {self.queue.iloc[i].get('Mark')} of {self.queue.iloc[i].get('image_id')}: {e}")
                bl.addWidget(r)
                if isinstance(r, EBRow):
                    self.rows.append(r)
            images = list(dict.fromkeys(p[0] for p in pages))
            self.page_label.setText(f"Image {images.index(iid) + 1} of {len(images)} · EBs {idx[0] + 1}-{idx[-1] + 1} "
                                    f"of {len(self.queue)}")
        else:
            self.page_label.setText("No EBs to review here.")
        bl.addStretch(1)
        self.eb_area.setWidget(box)
        _fit_rows(self.rows, self.eb_area)
        self.current = min(self.current, max(len(self.rows) - 1, 0))
        for k, r in enumerate(self.rows):
            r.set_current(k == self.current)
        self._focus_eb()
        if pages:
            later = [p[0] for p in pages[self.page + 1:] if p[0] != pages[self.page][0]]
            self._preload(later[0] if later else None)

    def _focus_eb(self):
        """The other tab opens where this one is: the current EB (after Next, All good, paging, a click)."""
        if self.rows and self.current < len(self.rows):
            r = self.rows[self.current]
            iid, mark, _ = r.key
            self.focus = {"image": iid, "cell": r.cell, "mark": mark, "from": "eb"}

    def turn(self, d: int):
        pages = max(len(self._pages()), 1)
        new = min(max(self.page + d, 0), pages - 1)
        if new != self.page:
            self.page = new
            self.current = 0 if d > 0 else EB_PAGE - 1
            self._fill_rows()

    def move(self, d: int):
        if not self.rows:
            return
        k = self.current + d
        if k >= len(self.rows):
            return self.turn(1)
        if k < 0:
            return self.turn(-1)
        self.rows[self.current].set_current(False)
        self.current = k
        self.rows[k].set_current(True)
        self._focus_eb()
        self.eb_area.ensureWidgetVisible(self.rows[k])
        self.eb_area.horizontalScrollBar().setValue(0)  # a wide row must not scroll its pictures out of view

    def next_open(self):
        rev = Review(self.main.ws).with_reviews(self.queue) if len(self.queue) else self.queue
        pages = self._pages()
        here = pages[self.page][1][self.current] if pages and self.current < len(pages[self.page][1]) else -1
        flat = [(p, k, i) for p, (_, idx) in enumerate(pages) for k, i in enumerate(idx)]
        after = [x for x in flat if (x[0], x[1]) > (self.page, self.current) and x[2] != here]
        open_ = [x for x in after if rev.iloc[x[2]]["Quality review"] not in QUALITY]
        if not open_:
            return self.status.setText("Every EB from here on has a quality review.")
        self.page, self.current = open_[0][0], open_[0][1]
        self._fill_rows()

    def _key(self, field, value):
        if self.tabs.currentIndex() != 0 or not self.rows:
            return
        row = self.rows[self.current]
        if field == "mic" and not row.mic_row.isVisible():
            return
        row.set(field, value)

    def fix_selection(self, row: EBRow):
        row.refresh()
        dlg = SelectionDialog(self, row)
        dlg.setModal(False)
        dlg.show()
        self._dialog = dlg
        return dlg

    def rows_changed(self):
        """Quick count of this list (the whole workspace summary reads every image's table: only on reload)."""
        for d in self._data.values():
            d.mitotic_cache = None
        self.status.setText(self.quick_status())

    def quick_status(self) -> str:
        parts = []
        if len(self.queue):
            k = self.queue[["image_id", "Mark"]].astype({"image_id": str})
            k["Mark"] = k["Mark"].astype(int)
            r = self.review.ebs
            done = pd.DataFrame({"image_id": r["image_id"].astype(str),
                                 "Mark": pd.to_numeric(r["mark"], errors="coerce"), "q": r["quality"].astype(str),
                                 "sel": r["selection"].astype(str), "mic": r["mic"].astype(str),
                                 "data": r["data"].astype(str)})
            done = done[(done["data"] == str(self.queue["data"].iloc[0])) & done["Mark"].notna()]
            m = k.merge(done.astype({"Mark": int}), on=["image_id", "Mark"], how="left")
            n_done = int(m["q"].isin(QUALITY).sum())
            parts.append(f"EBs here: {n_done} of {len(k)} reviewed.")
            auto = self.queue["Quality"].astype(str).to_numpy()
            flips = int(((m["q"].isin(QUALITY)).to_numpy() & (m["q"].to_numpy() != auto)).sum())
            if flips:
                parts.append(f"{flips} call(s) changed.")
            ok, fixed = int((m["sel"] == "ok").sum()), int(m["sel"].isin(["threshold", "redrawn"]).sum())
            if ok or fixed:
                parts.append(f"Selections: {ok} ok, {fixed} fixed.")
            if m["mic"].isin(MIC).any():
                parts.append(f"MIC check: {int((m['mic'] == 'MIC').sum())} confirmed, "
                             f"{int((m['mic'] == 'not MIC').sum())} not a MIC.")
        if len(self.cells):
            c = self.review.cells
            have = set(zip(c["image_id"].astype(str), pd.to_numeric(c["cell"], errors="coerce")))
            n = sum((str(i), float(x)) in have for i, x in zip(self.cells["image_id"], self.cells["cell"]))
            parts.append(f"Cells here: {n} of {len(self.cells)} reviewed.")
        return " ".join(parts) or self.review.summary_text()

    # -------------------------------------------------------------- cells
    def cell_image_ids(self) -> list[str]:
        scope = self.scope_ids()
        if scope == "sample":
            ids = list(dict.fromkeys(self.review.sample()["image_id"].astype(str)))
        else:
            ids = list(scope)
        if self.scope.currentData() == "cell_model":  # its own fixed order (ticking one must not move pages)
            return ids
        # the same image order as the EBs tab, so 'Image k of n' is the same image on both tabs
        order = list(dict.fromkeys(p[0] for p in self._pages()))
        rank = {iid: k for k, iid in enumerate(order)}
        return sorted(ids, key=lambda i: rank.get(str(i), len(rank)))

    def _ensure_nuclei(self, image_id: str):
        """Images whose cells were saved before MACs and MICs were counted: count them now."""
        f = self.main.ws.root / "images" / image_id / "nuclei.csv"
        cf = f.with_name("cells.tif")
        if f.exists() or not cf.exists():
            return
        import tifffile

        d = self.image_data(image_id)
        self.main.ws.save_cells(d.path, tifffile.imread(cf), d.pixel_um, None, d.projection, self.main._cells_cfg())

    def _ensure_whole(self, image_id: str) -> bool:
        """Cells saved with holes inside (before cells were made whole): fill them and recount, numbers kept.
        Done once per image, when it is first shown (or preloaded). True if the cells were saved again."""
        checked = self.__dict__.setdefault("_whole_checked", set())
        if image_id in checked:
            return False
        checked.add(image_id)
        f = self.main.ws.root / "images" / image_id / "cells.tif"
        if not f.exists():
            return False
        import tifffile

        from ..cells import has_holes

        raw = tifffile.imread(f)
        if not has_holes(raw):
            return False
        d = self.image_data(image_id)
        marks = self.main.ws.load_marks(d.path)
        if marks is None:  # marked in Fiji: the marks are in the TIFF's overlay
            with contextlib.suppress(Exception):
                marks = stack.read_marks(d.path)
        self.main.ws.save_cells(d.path, raw, d.pixel_um, marks, d.projection, self.main._cells_cfg(),
                                collect=False, relabel=False)  # save_cells fills the holes
        d.cells_changed()
        self._requeue_cells(image_id)
        if len(self.cells):  # the cell rows' counts follow
            self.cells = self.review.cells_queue(self.cell_image_ids())
        return True

    def _requeue_cells(self, iid: str):
        """After this image's cells were saved again: the EBs' cells in the EB list follow."""
        mc = self.main.ws.root / "images" / iid / "marks_cells.csv"
        if len(self.queue) and mc.exists() and {"User X", "User Y"} <= set(self.queue):
            m = pd.read_csv(mc)
            key = lambda a, b: (np.round(a.astype(float), 1).astype(str) + "," + np.round(b.astype(float), 1).astype(str))  # noqa: E731
            m = m.assign(_k=key(m["x"], m["y"])).drop_duplicates("_k").set_index("_k")
            here = self.queue["image_id"].astype(str) == iid
            k = key(self.queue.loc[here, "User X"], self.queue.loc[here, "User Y"])
            self.queue.loc[here, "cell"] = k.map(m["cell"]).values

    @loading.while_("Opening the cells…")
    def show_cells(self):
        ids = self.cell_image_ids()
        for k, iid in enumerate(ids, 1):
            loading.step("Checking saved cells", k, len(ids))
            try:
                self._ensure_nuclei(iid)
            except Exception:  # noqa: BLE001
                pass
        self.cells = self.review.cells_queue(ids)
        self._fill_cells()

    @loading.while_("Drawing the cells…")
    def _fill_cells(self):
        box = QWidget()
        bl = QVBoxLayout(box)
        self.cell_rows: list[CellRow] = []
        images = list(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else []
        self.cell_page = min(self.cell_page, max(len(images) - 1, 0))
        if images:
            iid = images[self.cell_page]
            with contextlib.suppress(Exception):  # shown as it is
                self._ensure_whole(iid)  # updates self.cells if it saved them again
            rows = self.cells[self.cells["image_id"].astype(str) == iid]
            bl.addWidget(self._image_header(iid, f"· {len(rows)} cells"))
            for i in range(len(rows)):
                loading.step(f"Cells of {iid}", i + 1, len(rows))
                try:
                    w = CellRow(self, rows.iloc[i])
                    self.cell_rows.append(w)
                    bl.addWidget(w)
                except Exception as e:  # noqa: BLE001
                    bl.addWidget(QLabel(f"cell {rows.iloc[i].get('cell')} of {iid}: {e}"))
            self.cell_label.setText(f"Image {self.cell_page + 1} of {len(images)} · {len(self.cells)} cells in all")
            t = masks.images(self.main.ws).set_index("image_id")
            self.finished.blockSignals(True)
            self.finished.setChecked(iid in t.index and bool(t.loc[iid, "done"]))
            self.finished.blockSignals(False)
            if self.tabs.currentIndex() == 1:  # paging the cells: the EBs tab follows to this image
                self.focus = {"image": iid, "cell": None, "from": "cell"}
            self._preload(images[self.cell_page + 1] if self.cell_page + 1 < len(images) else None, cells=True)
        else:
            self.cell_label.setText("No saved cells in these images: find cells first.")
        bl.addStretch(1)
        self.cell_area.setWidget(box)
        _fit_rows(self.cell_rows, self.cell_area)

    # -------------------------------------------------------------- the two tabs follow each other
    def _tab_changed(self, i: int):
        f = dict(self.focus)  # where the other tab was (showing the cells must not change it)
        if i == 1:
            self.show_cells()
            if f.get("image"):
                self.go_to_cell(f["image"], f.get("cell"), switch=False)
            self.focus = f  # an image with no cells: coming back still lands on the same EB
        elif f.get("from") == "cell" and f.get("image"):
            self.go_to_ebs(f["image"], f.get("cell"), switch=False)

    def select_eb(self, row: "EBRow"):
        if row in self.rows:
            for r in self.rows:
                r.set_current(False)
            self.current = self.rows.index(row)
            row.set_current(True)
        iid, mark, _ = row.key
        self.focus = {"image": iid, "cell": row.cell, "mark": mark, "from": "eb"}

    def select_cell(self, row: "CellRow"):
        for r in self.cell_rows:
            r.set_current(r is row)
        iid, cell = row.key
        self.focus = {"image": iid, "cell": cell, "from": "cell"}

    def go_to_cell(self, iid: str, cell: int | None, switch: bool = True):
        """Cells tab at this image, the cell highlighted and scrolled to."""
        if switch:
            self.focus = {"image": iid, "cell": cell, "from": "eb"}
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(1)
            self.tabs.blockSignals(False)
            self.show_cells()
        images = list(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else []
        if iid not in images:
            return self.status.setText(f"{iid} has no saved cells in this list.")
        if images.index(iid) != self.cell_page:
            self.cell_page = images.index(iid)
            self._fill_cells()
        for r in self.cell_rows:
            on = cell is not None and r.key[1] == int(cell)
            r.set_current(on)
            if on:
                self.cell_area.ensureWidgetVisible(r)
                self.cell_area.horizontalScrollBar().setValue(0)

    def go_to_ebs(self, iid: str, cell: int | None, switch: bool = True):
        """EBs tab at the first EB of this image in ``cell``; that cell's EBs get a dashed frame."""
        if switch:
            self.focus = {"image": iid, "cell": cell, "from": "cell"}
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(0)
            self.tabs.blockSignals(False)
        pages = self._pages()
        if not len(self.queue) or "cell" not in self.queue:
            return self.status.setText("These EBs have no cells yet.")
        q = self.queue
        in_cell = (q["image_id"].astype(str) == iid) & (pd.to_numeric(q["cell"], errors="coerce") == (cell or -1))
        hits = list(np.nonzero(in_cell.to_numpy())[0])
        if not hits:
            hits = list(np.nonzero((q["image_id"].astype(str) == iid).to_numpy())[0])
            if not hits:
                return self.status.setText(f"No EBs of {iid} in this list (change 'Review' to this image).")
            self.status.setText(f"No EB in cell {cell} in this list; showing {iid}.")
        for pi, (_, idx) in enumerate(pages):
            if hits[0] in idx:
                self.page, self.current = pi, idx.index(hits[0])
                break
        self._fill_rows()
        page_idx = pages[self.page][1]
        for k, r in enumerate(self.rows):
            r.set_current(k == self.current, linked=page_idx[k] in hits)
        if self.rows:
            self.eb_area.ensureWidgetVisible(self.rows[self.current])

    # -------------------------------------------------------------- All good
    def all_good_ebs(self):
        pages = self._pages()
        if not pages:
            return
        idx = pages[self.page][1]
        n = self.review.accept_ebs(self.queue.iloc[idx])
        for r in self.rows:
            r.refresh()
        self.rows_changed()
        msg = f"All good: {n} EB(s) confirmed on this page."
        if self.page < len(pages) - 1:
            self.turn(1)
        self.status.setText(msg + " " + self.quick_status())

    def all_good_cells(self):
        images = list(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else []
        if not images:
            return
        iid = images[self.cell_page]
        n, left = self.review.accept_cells(self.cells[self.cells["image_id"].astype(str) == iid])
        for r in self.cell_rows:
            r.refresh()
        msg = f"All good: {n} cell(s) of {iid} kept." + (f" {left} flagged cell(s) left for you." if left else "")
        if left:  # stay: the flagged cells need a decision (keep or exclude), then this button goes on
            todo = [r for r in self.cell_rows
                    if str(r.row.get("flag", "") or "") not in ("", "nan") and not self.review.cell(*r.key).get("keep")]
            if todo:
                self.select_cell(todo[0])
            for r in todo[1:]:
                r.setStyleSheet("CellRow { border: 3px solid #f0a030; }")
            if todo:
                self.cell_area.ensureWidgetVisible(todo[0])
                self.cell_area.horizontalScrollBar().setValue(0)
            self.status.setText(msg + " Still on this image: decide Keep or Exclude for the orange one(s) "
                                "(⚑ touching the edge, 2+ MACs, size), then press 'All good, next image' again.")
            return
        self.turn_cells(1)
        self.status.setText(msg + " " + self.quick_status())

    def set_finished(self, on: bool):
        """The image on this page is (not) ready for the cell model's training set; logged like every review."""
        images = list(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else []
        if not images:
            return
        iid = images[self.cell_page]
        r = masks.mark_done(self.main.ws, iid, on, self.review.reviewer)
        self.review.log(iid, "image", "", "cell outlines finished", "" if on else "yes", "yes" if on else "")
        t = masks.images(self.main.ws)
        self.status.setText(f"{iid}: {'finished' if on else 'not finished'} ({r['set']} image). "
                            f"{int(t['done'].sum())} of {len(t)} cell model images finished.")

    # -------------------------------------------------------------- cell outline tools
    def edit_cell(self, row: "CellRow", what: str, other: int | None = None):
        """grow / shrink / split / merge / delete / redraw (start drawing) / polygon (use the drawing):
        cells.tif changed, the cell table recounted (cell numbers kept) and the edit logged."""
        from .. import cells as cm

        iid, cell = row.key
        d = self.image_data(iid)
        labels = d.cells()[0]
        if labels is None:
            return self.status.setText("This image has no saved cells.")
        cfg = self.main._cells_cfg()
        new, how = None, ""
        if what == "redraw":
            return self._start_drawing(row)
        if what == "points":
            return self._start_points(row)
        if what == "grow":
            out = cm.grow(labels, cell, 1.0, d.pixel_um)
        elif what == "shrink":
            out = cm.shrink(labels, cell, 1.0, d.pixel_um)
        elif what == "merge":
            if not other:
                return self.status.setText("No neighbouring cell to merge with.")
            out = cm.merge(labels, cell, int(other))
        elif what == "delete":
            out = cm.delete(labels, cell)
        elif what == "split":
            out, new, how = cm.split(labels, cell, d.projection, d.pixel_um, cfg, mac=d.mac(cfg))
        elif what == "polygon":
            pts = self._drawn_polygon()
            if pts is None and outline.cell(self.main) == cell:
                pts = outline.points(self.main)
                outline.stop(self.main)
            if pts is None:
                return self.status.setText("Move the points (Drag points…) or draw the outline (Redraw…) first.")
            self._outline_buttons(None)
            out = cm.polygon(labels, cell, pts)
        else:
            raise ValueError(what)
        if np.array_equal(out, labels):
            return self.status.setText(f"Cell {cell}: nothing changed.")
        marks = self.main.ws.load_marks(d.path)
        if marks is None:
            try:
                marks = stack.read_marks(d.path)
            except Exception:  # noqa: BLE001
                marks = None
        self.main.ws.save_cells(d.path, out, d.pixel_um, marks, d.projection, cfg, relabel=False)
        verb = {"grow": "grown", "shrink": "shrunk", "merge": "merged", "delete": "deleted", "split": "split",
                "polygon": "redrawn"}[what]
        self.review.cell_edited(iid, cell, verb, other=other, new=new)
        d.cells_changed()
        self._cells_saved(iid, d)
        self.status.setText(f"Cell {cell} {verb}" + (f" ({how}; the other half is cell {new})" if new else "")
                            + (f" with cell {other}" if what == "merge" else "") + ". Saved and recounted.")

    def _cells_saved(self, iid: str, d: "ImageData"):
        """After an outline edit: cell rows, the EBs' cells and the open viewer follow."""
        self.cells = self.review.cells_queue(self.cell_image_ids())
        self._fill_cells()
        self._requeue_cells(iid)
        main = self.main
        if main.path is not None and Path(main.path).resolve() == Path(d.path).resolve() and main._layer("Cells") is not None:
            labels = d.cells()[0]
            main._layer("Cells").data = labels.astype(np.int32)
            main._update_cell_counts()

    def _outline_buttons(self, row: CellRow | None):
        for r in self.cell_rows:
            r.use_drawn.setEnabled(r is row)
            r.cancel_drawn.setEnabled(r is row)

    def _start_points(self, row: CellRow):
        """The cell's outline as points in the viewer; dragging them reshapes the cell ('Save outline' keeps it)."""
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve():
            main.load(d.path)
        if DRAW_LAYER in main.viewer.layers:
            main.viewer.layers.remove(DRAW_LAYER)
        outline.stop(main, undo=True)
        cell = int(row.row["cell"])
        if outline.start(main, cell) is None:
            return self.status.setText(f"Cell {cell} is not on the 'Cells' layer of this image.")
        _, py, px = main._scale()
        main.viewer.camera.center = (main.viewer.camera.center[0], (float(row.row["y"]) - 0.5) * py,
                                     (float(row.row["x"]) - 0.5) * px)
        self._outline_buttons(row)
        self.status.setText(f"Cell {cell}: {outline.HELP} Then 'Save outline' (or Cancel).")

    def cancel_outline(self):
        if DRAW_LAYER in self.main.viewer.layers:
            self.main.viewer.layers.remove(DRAW_LAYER)
        outline.stop(self.main, undo=True)
        self._outline_buttons(None)
        self.status.setText("Outline left as it was.")

    def _start_drawing(self, row: "CellRow"):
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve():
            main.load(d.path)
        if DRAW_LAYER in main.viewer.layers:
            main.viewer.layers.remove(DRAW_LAYER)
        outline.stop(main, undo=True)
        layer = main.viewer.add_shapes(name=DRAW_LAYER, scale=main._scale()[1:], edge_color="yellow",
                                       face_color="transparent", edge_width=0.4)
        layer.mode = "add_polygon"
        main.viewer.layers.selection.active = layer
        _, py, px = main._scale()
        main.viewer.camera.center = (main.viewer.camera.center[0], (float(row.row["y"]) - 0.5) * py,
                                     (float(row.row["x"]) - 0.5) * px)
        self._outline_buttons(row)
        self.status.setText(f"Cell {int(row.row['cell'])}: click around the cell in the viewer, double-click to close "
                            "the outline, then 'Save outline'.")

    def _drawn_polygon(self):
        main = self.main
        layer = main.viewer.layers[DRAW_LAYER] if DRAW_LAYER in main.viewer.layers else None
        if layer is None or not len(layer.data):
            return None
        pts = np.asarray(layer.data[-1])[:, -2:]  # (row, column) in pixels
        main.viewer.layers.remove(DRAW_LAYER)
        return pts

    # -------------------------------------------------------------- saved EB stacks
    def open_eb_stack(self, row: pd.Series):
        """This EB's saved stack (every slice and channel) with FIJIDTAcc's selection, in its own small viewer."""
        import napari

        d = self.image_data(str(row["image_id"]))
        crop = d.crop(row)
        if crop is None:
            return self.status.setText("No saved stack for this EB: measure the image again, or 'Save EB stacks'.")
        z_um = d.z_um or 1.0
        scale = (z_um, d.pixel_um, d.pixel_um)
        v = napari.Viewer(title=f"EB {int(row['Mark'])} · {row['image_id']} (saved stack)", show=True)
        data = crop.stack[:, :-1]  # (Z, C, n, n)
        for c in range(data.shape[1]):
            v.add_image(data[:, c], name=self.channel_label(c + 1), scale=scale, blending="additive",
                        colormap=self.color(c + 1) if self.color(c + 1) in COLORS else "gray",
                        visible=(c + 1) in ([d.dapi_channel] + self.shown_channels(d)[:1]))
        mask = crop.stack[:, -1] > 0
        lab = v.add_labels(mask.astype(np.uint8), name="FIJIDTAcc selection", scale=scale, opacity=0.5)
        lab.contour = 1
        v.dims.set_point(0, (int(crop.row["Slice"]) - 1) * z_um)
        self._stack_viewers = getattr(self, "_stack_viewers", []) + [v]
        return v

    def save_eb_stacks(self, iid: str):
        """EB stacks for an image measured before they were saved automatically."""
        from .. import eb_stacks

        d = self.image_data(iid)
        res = self.review._image_results(iid)
        if res.empty:
            return self.status.setText(f"{iid} is not measured yet.")
        cfg = {**self.main.cfg, "image": {**self.main.cfg["image"], "dapi_channel": d.dapi_channel}}
        eb_stacks.save(d.path, res, self.main.ws.root / "images" / iid / eb_stacks.DIR, cfg, d.dapi_channel,
                       pixel_um=d.pixel_um, z_um=d.z_um)
        d.reload_saved()
        self._fill_rows()
        self.status.setText(f"Saved the EB stacks of {iid} ({len(res)} EBs).")

    def turn_cells(self, d):
        n = len(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else 1
        self.cell_page = min(max(self.cell_page + d, 0), max(n - 1, 0))
        self._fill_cells()

    def cell_picture(self, row: pd.Series):

        from ..review_pictures import cell_tile

        iid = str(row["image_id"])
        d = self.image_data(iid)
        labels, nuc, marks = d.cells()
        if labels is None:
            raise FileNotFoundError("no saved cells")
        if marks is not None and len(marks):
            marks = marks.copy()
            marks["mitotic"] = self._mitotic(iid, marks)
        extra = [{"image": d.cell_plane(c, self.is_transmitted(c, d.n_channels)), "label": self.channel_label(c),
                  "color": self.color(c)}
                 for c in sorted(self.shown_channels(d), key=lambda c: not self.is_transmitted(c, d.n_channels))]
        return cell_tile(d.projection, labels, int(row["cell"]), d.pixel_um, nuc, marks, d.mac(self.main._cells_cfg()),
                         extra=extra, dapi_color=self.color(d.dapi_channel), style=self.style())

    def _mitotic(self, image_id: str, marks: pd.DataFrame) -> list[bool]:
        """Which marks are mitotic MICs: the MIC check flagged them (and the reviewer did not say 'not MIC'),
        or the reviewer said 'MIC'."""
        key = lambda x, y: [f"{float(a):.1f},{float(b):.1f}" for a, b in zip(x, y)]  # noqa: E731
        d = self._data.get(image_id)
        hits = d.mitotic_cache if d is not None else None
        if hits is None:
            res = self.review._image_results(image_id)
            if res.empty or not {"User X", "User Y"} <= set(res):
                return [False] * len(marks)
            res.insert(0, "image_id", image_id)
            t = self.review.with_reviews(res)
            auto = t["MIC check"].astype(str).str.startswith("MIC") if "MIC check" in t else pd.Series(False, index=t.index)
            mit = (t["MIC review"] == "MIC") | (auto & (t["MIC review"] != "not MIC"))
            hits = {k for k, m in zip(key(t["User X"], t["User Y"]), mit) if m}
            if d is not None:
                d.mitotic_cache = hits
        return [k in hits for k in key(marks["x"], marks["y"])]

    def fix_cell(self, row: CellRow):
        """Open the image with its cells, select the cell's number for painting and centre on it."""
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve():
            main.load(d.path)
        layer = main._layer("Cells")
        if layer is None:
            return self.status.setText("This image has no saved cells.")
        layer.selected_label = int(row.row["cell"])
        layer.mode = "paint"
        main.viewer.layers.selection.active = layer
        _, py, px = main._scale()
        main.viewer.camera.center = (main.viewer.camera.center[0], (float(row.row["y"]) - 0.5) * py,
                                     (float(row.row["x"]) - 0.5) * px)
        self.status.setText(f"Painting cell {int(row.row['cell'])} in the viewer (0 erases). Then 'Save fixed outline'.")

    def add_eb(self, iid: str, x: float | None = None, y: float | None = None):
        """Open the image in the viewer with the EB marks layer in add mode (centred on x, y: ImageJ px)."""
        from .widget import MARKS

        main = self.main
        d = self.image_data(iid)
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve():
            main.load(d.path)
        layer = main._layer(MARKS)
        if layer is None:
            return self.status.setText("This image has no EB marks layer.")
        self._added_from[iid] = len(main.marks())
        main.viewer.layers.selection.active = layer
        layer.mode = "add"
        if x is not None and y is not None:
            _, py, px = main._scale()
            main.viewer.camera.center = (main.viewer.camera.center[0], (y - 0.5) * py, (x - 0.5) * px)
        self.status.setText(f"{iid}: click each missed EB in the viewer (on its brightest slice), then "
                            "'Measure added EBs'. Existing marks keep their numbers.")

    def measure_added(self, iid: str):
        """Measure the image again with the new marks; log the new EBs and recount the cells."""
        main = self.main
        d = self.image_data(iid)
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve():
            return self.status.setText("Click 'Add missed EB…' first, then mark the EB in the viewer.")
        before = self._added_from.get(iid)
        n = len(main.marks())
        if before is None or n <= before:
            return self.status.setText("No new marks on this image yet: click the EB in the viewer first.")
        main._then = lambda: self._after_added(iid, before, n)
        main.measure()
        if main._job is None:  # it said why it could not measure; nothing queued
            main._then = None

    def _after_added(self, iid: str, before: int, n: int):
        from .widget import CELLS

        for mark in range(before + 1, n + 1):
            self.review.set_eb(iid, mark, "note", "added in review")
        if self.main._layer(CELLS) is not None:
            self.main.save_cells()  # recount EBs per cell with the new marks and results
        self._data.pop(iid, None)
        self._added_from.pop(iid, None)
        self.reload()
        self.show_cells()
        self.status.setText(f"{iid}: measured {n - before} added EB(s) (marks {before + 1}-{n}); they are in the "
                            "audit log and counted in their cells.")

    def save_cell_fix(self, row: CellRow):
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve() or main._layer("Cells") is None:
            row.o_done.setChecked(False)
            return self.status.setText("Open the cell with 'Fix in viewer' first.")
        labels = np.asarray(main._layer("Cells").data)
        main.save_marks()
        cfg = main._cells_cfg()
        main.ws.save_cells(d.path, labels, d.pixel_um, main.marks(), d.projection, cfg, relabel=False)  # numbers kept
        row.set("outline", "fixed")
        d.cells_changed()
        self._cells_saved(str(row.row["image_id"]), d)

    # -------------------------------------------------------------- sample and outputs
    def make_sample_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Make a review sample")
        form = QFormLayout(dlg)
        n, seed, cap = QSpinBox(), QSpinBox(), QSpinBox()
        n.setRange(10, 100000)
        n.setValue(300)
        seed.setRange(0, 10**6)
        cap.setRange(1, 1000)
        cap.setValue(10)
        form.addRow("EBs", n)
        form.addRow("At most per image", cap)
        form.addRow("Random seed", seed)
        note = QLabel("Spread evenly over the groups the images are in (strain, replicate), or their folders. "
                      "Making a new sample replaces the old list; reviews already done are kept.")
        note.setWordWrap(True)
        form.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec_() != QDialog.Accepted:
            return None
        return self.make_sample(n.value(), seed.value(), cap.value())

    def make_sample(self, n=300, seed=0, max_per_image=10):
        try:
            s = make_sample(self.main.ws, n, seed, max_per_image, reviewer=self.review.reviewer)
        except ValueError as e:
            self.status.setText(str(e))
            return None
        self.scope.setCurrentIndex(0)
        self.reload()
        per = s["stratum"].value_counts().sort_index()
        self.status.setText(f"Sample of {len(s)} EBs: " + ", ".join(f"{k} {v}" for k, v in per.items()) + ".")
        return s

    def export_labels(self, dst: str | None = None):
        if dst is None:
            dst, _ = QFileDialog.getSaveFileName(self, "Answer key for ebmn tune", str(self.review.dir / "labels.csv"),
                                                 "CSV (*.csv)")
            if not dst:
                return None
        try:
            p = self.review.export_labels(dst)
        except ValueError as e:
            self.status.setText(str(e))
            return None
        self.status.setText(f"Saved {p}. Use it with: ebmn tune fijidtacc --labels \"{p}\"")
        return p

    def save_tables(self):
        r = self.review.reviewed_results()
        c = self.review.reviewed_cells()
        self.status.setText(f"Saved results/reviewed_results.csv ({len(r)} EBs) and results/reviewed_cells.csv "
                            f"({len(c)} cells). " + self.review.summary_text())
        return r, c
