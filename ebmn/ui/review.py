"""The "Review" window: look at every EB and cell, and correct what the automatic steps got wrong.

EBs tab, one row per EB: the measured slice with FIJIDTAcc's outline, the slices it searched (the
``z_search_um`` range), and the MIC channel at the same spot. Three separate reviews per EB: quality
(G / B / S), the MIC check (MIC / not MIC) and the selection (OK, or Fix: a new threshold or an outline drawn
in the viewer). Keys: G, B, S, M (MIC), N (not MIC), O (selection OK), ↓ / ↑ to move; every key has a button and is
listed at the top of its tab. Cells tab: D / I / X drag, add and remove outline points.

Cells tab, one row per cell: the cell's outline, its macronuclei (MAC) and micronuclei (yellow circles)
and the EB marks (red when over a MAC). Reviews: keep / exclude the cell, its outline (OK, or fix it in
the viewer), and the MAC and MIC counts.

Every change is saved at once with the reviewer's name and the time (:mod:`ebmn.review`).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QImage, QKeySequence, QPixmap
from qtpy.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QGroupBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QScrollArea, QShortcut, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .. import masks, stack
from ..review import EDGE_FLAG, MIC, QUALITY, Review, make_sample
from ..review_pictures import (
    CELL_KEY, CELL_KEYS, EB_KEY, EB_KEYS, LINE_SHAPES, POINT_SHAPES, STYLE, SYMBOL, key, style_of,
)
from . import loading, outline
from .hover import hover


def _key_label(key) -> QLabel:
    """The colour key: symbol in its colour, then what it means."""
    parts = [f"<span style='color:rgb{c}; font-weight:bold'>{sym}</span> {what}" for sym, c, what in key]
    lab = QLabel("Markers: " + " &nbsp; ".join(parts))
    lab.setTextFormat(Qt.RichText)
    lab.setWordWrap(True)  # wraps on a narrow screen instead of widening the window
    return lab


def _key_text(k) -> str:
    return "Markers: " + " &nbsp; ".join(f"<span style='color:rgb{c}; font-weight:bold'>{sym}</span> {what}"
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
            shape = ChoiceBox()
            shapes = LINE_SHAPES if STYLE[k]["shape"] in LINE_SHAPES else POINT_SHAPES
            if k == "measured":
                shapes = ("square",)
            shape.addItems(list(shapes))
            shape.setCurrentText(spec["shape"])
            shape.currentTextChanged.connect(lambda t, k=k: self.set(k, shape=t))
            grid.addWidget(shape, i, 2)
            size = CountBox()
            size.setRange(2, 30)
            size.setValue(int(spec.get("size", 5)))
            size.setEnabled("size" in STYLE[k])
            size.valueChanged.connect(lambda v, k=k: self.set(k, size=v))
            grid.addWidget(size, i, 3)
            width = CountBox()
            width.setRange(1, 6)
            width.setValue(int(spec.get("width", 1)))
            width.valueChanged.connect(lambda v, k=k: self.set(k, width=v))
            grid.addWidget(width, i, 4)
            for w, tip in ((col, "Click to pick the colour."), (shape, "Shape of this marker or line."),
                           (size, "Size of this marker."), (width, "How thick its line is.")):
                w.setToolTip(tip)
            self.widgets[k] = (col, shape, size, width)
        lay.addLayout(grid)
        row = QHBoxLayout()
        reset = QPushButton("Back to defaults")
        reset.clicked.connect(lambda _c=False: self.reset())
        row.addWidget(reset)
        row.addStretch(1)
        done = QPushButton("Done")
        done.setToolTip("Close. The markers are already changed.")
        done.clicked.connect(self.accept)
        row.addWidget(done)
        lay.addLayout(row)
        hover(self)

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
EDIT_LAYER = "EB selection (edit)"
DRAW_LAYER = "Draw cell outline"
GOOD, BAD, ACCENT = "#5fd068", "#ff6b6b", "#6ab0ff"
CHANNELS_PER_LINE = 3
SATURATED = "#ffd84a"  # FIJIDTAcc's S, yellow as on the overview
WARN = "#f0a030"  # something to look at again (as "over a MAC")


def to_pixmap(img) -> QPixmap:
    a = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    h, w, _ = a.shape
    return QPixmap.fromImage(QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class _NoStrayWheel:
    """The mouse wheel never changes the box: scrolling down the review list with the pointer over a box must
    not change (and save) what is in it, also right after a click into it (the box keeps the focus). Type a
    number, or use the arrows."""

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, ev):
        ev.ignore()  # the list scrolls instead


class CountBox(_NoStrayWheel, QSpinBox):
    """A number that is saved as soon as it changes (a cell's MACs, MICs, mitotic; a marker's size)."""


class ChoiceBox(_NoStrayWheel, QComboBox):
    """A drop-down that acts as soon as it changes (what to review, a colour, the cell to merge with)."""


def _clear_button(row: QHBoxLayout, slot) -> QPushButton:
    """Takes a call away again. A button of its own: clicking or pressing G twice must not undo the G."""
    b = QPushButton("✕")
    b.setFixedWidth(30)
    b.setToolTip("Clear this call (back to not reviewed).")
    b.clicked.connect(lambda _c=False: slot())
    row.addWidget(b)
    return b


def _pause(button: QPushButton, ms: int = 700):
    """The page under ``button`` just changed: a second click (a double click, or one made while the page was
    loading) must not act on the new page before it was looked at."""
    button.setEnabled(False)
    t = QTimer(button)
    t.setSingleShot(True)
    t.timeout.connect(lambda: button.setEnabled(True))
    t.start(ms)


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
        self.good_cache = None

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
        """Macronuclei (bool): FIJIDTA's outlines if they were measured (:mod:`ebmn.whole`), else the DAPI blobs."""
        if self._mac is None:
            from ..cells import macronuclei, settings

            fine = self.fijidta_outlines("macs")
            self._mac = fine if fine is not None else macronuclei(self.projection, self.pixel_um, settings(cfg))
        return self._mac

    def fijidta_outlines(self, name: str):
        """``macs`` or ``mics`` as FIJIDTA outlined them (bool), None if not measured."""
        import tifffile

        f = self.folder / f"{name}.tif"
        found = tifffile.imread(f) > 0 if f.exists() else None
        return found if found is not None and found.shape == self.projection.shape else None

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
        self.good_cache = None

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
        self.q_btns = _choice(r, QUALITY, [GOOD, BAD, SATURATED])
        for b, v in zip(self.q_btns, QUALITY):
            b.clicked.connect(lambda _c=False, v=v: self.set("quality", v))
            b.setToolTip(f"Key {v}. " + {"G": "Good: counted and measured.", "B": "Bad: not an EB, or not a right selection.",
                          "S": "Saturated: the EB itself reaches the camera's maximum, so its size and brightness can't "
                               "be trusted. Never counted as good, and counted apart from bad. FIJIDTAcc says S for any "
                               "such pixel in the box, also one of a MAC beside the EB: then G can be right."}[v])
        self.q_clear = _clear_button(r, lambda: self.set("quality", ""))
        side.addLayout(r)
        self.mic_row = QWidget()
        r = QHBoxLayout(self.mic_row)
        r.setContentsMargins(0, 0, 0, 0)
        r.addWidget(QLabel("MIC check"))
        self.m_btns = _choice(r, MIC, [BAD, GOOD])
        for b, v in zip(self.m_btns, MIC):
            b.clicked.connect(lambda _c=False, v=v: self.set("mic", v))
            key, tip = {"MIC": ("M", "This is a dividing micronucleus, not an EB: it does not count as good."),
                        "not MIC": ("N", "Not a micronucleus: the MIC check was wrong about this one.")}[v]
            b.setText(f"{v} ({key})")
            b.setToolTip(f"Key {key}. {tip}")
        self.m_clear = _clear_button(r, lambda: self.set("mic", ""))
        side.addWidget(self.mic_row)
        r = QHBoxLayout()
        r.addWidget(QLabel("Selection"))
        self.s_ok = QPushButton("OK (O)")
        self.s_ok.setToolTip("Key O. The selection (the outline that was measured) fits the EB.")
        self.s_ok.setCheckable(True)
        self.s_ok.setStyleSheet(f"QPushButton:checked {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        self.s_ok.clicked.connect(lambda _c=False: self.set("selection", "ok"))
        self.s_fix = QPushButton("Fix…")
        self.s_fix.setToolTip("Change the selection: another slice, threshold, a circle or points around the EB.")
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
        self.note.setToolTip("Anything worth remembering about this EB. Saved in the reviewed tables.")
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
        self.drawn = self.failed = False  # its picture: drawn when it comes into view
        self.check = None
        self.pic.setMinimumSize(420, 200)
        self.pic.setAlignment(Qt.AlignCenter)
        self.pic.setText("…")
        self.refresh()
        hover(self)
        _hold_buttons(holder, 300)  # after refresh: its texts and lists are filled in

    def draw(self):
        """The picture and the selection check, once (they read the image)."""
        if self.drawn:
            return
        self.drawn = True
        try:
            self.refresh(draw=True)
            self.pic.setMinimumSize(0, 0)
        except Exception as e:  # noqa: BLE001 - an unreadable image should not stop the review
            self.failed = True
            self.pic.setText(f"No picture: {e}")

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
        if field == "note" and value == cur:
            return  # the box was only clicked into
        if field == "selection" and value == "ok" and cur in ("threshold", "redrawn"):
            self.refresh()
            return self.win.status.setText(f"EB {mark}: its selection was fixed by hand and stays so. To undo the fix: "
                                           "Fix…, then 'Back to FIJIDTAcc's selection'.")
        if field == "quality" and value == "G" and cur != "G" and self.counts_twice() and not self.win.confirm_duplicate(
                mark, self.duplicate_of):
            return self.refresh()
        self.win.review.set_eb(iid, mark, field, value, data=data, row=self.row, **extra)
        self.refresh(draw=field == "selection")
        self.win.rows_changed()
        if advance and field in ("quality", "mic", "selection"):
            self.win.select_eb(self)  # the frame goes to the EB that was clicked...
            if value and field == "quality":
                self.win.next_in_page()  # ...and then to the one below it, never to another page

    @property
    def duplicate_of(self) -> int | None:
        d = self.row.get("duplicate_of")
        return int(float(d)) if d is not None and pd.notna(d) and str(d) != "" else None

    def counts_twice(self) -> bool:
        """Would this duplicate mark count its EB twice as G? Not when the first mark was called bad."""
        first = self.duplicate_of
        return first is not None and self.win.review.eb(self.key[0], first, self.key[2]).get("quality") not in ("B", "S")

    def refresh(self, draw: bool = False):
        iid, mark, data = self.key
        st = self.win.review.eb(iid, mark, data)
        _set_checked(self.q_btns, QUALITY, st.get("quality", ""))
        _set_checked(self.m_btns, MIC, st.get("mic", ""))
        self.q_clear.setEnabled(bool(st.get("quality")))
        self.m_clear.setEnabled(bool(st.get("mic")))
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
            f" · FIJIDTAcc: <b style='color:{ {'G': GOOD, 'S': SATURATED}.get(fq, BAD) }'>{fq}</b>")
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
            if st.get("slice", "") != "":
                fixed += f" at z{int(float(st['slice']))}"
        if draw:
            self.check = self.win.selection_check(r)
        dup = (f"<br><b style='color:{WARN}'>Duplicate of EB {self.duplicate_of}</b>: the same EB marked twice, "
               "so this one is not counted" if self.duplicate_of is not None else "")
        check = (f"<br><b style='color:{WARN}'>Selection looks wrong:</b> {self.check}" if self.check else "")
        self.title.setText(
            f"<b>EB {mark}</b> · {iid}<br><span style='color:#aaa'>{r.get('stratum', '')}</span><br>"
            f"Area {float(r['Area']):.2f} µm² · threshold {float(r.get('EB Threshold', np.nan)):.0f}"
            f" · z{int(float(r['Slice']))} · circ. {float(r.get('circularity', np.nan)):.2f}"
            f"{auto}{mic_txt}{where}{over_txt}{dup}{fixed}{check}")
        self.setToolTip("Selection looks wrong: " + self.check if self.check else "")
        if draw:
            _show_fitted(self, to_pixmap(self.win.strip(self.row)), self.win.eb_area)

    def set_current(self, on: bool, linked: bool = False):
        self.setStyleSheet(f"EBRow {{ border: 2px solid {ACCENT}; }}" if on else
                           f"EBRow {{ border: 2px dashed {ACCENT}; }}" if linked else "")


class FixCanvas(QLabel):
    """The picture in the Fix window: passes presses, drags and releases on to the dialog in view pixels."""

    def __init__(self, dlg):
        super().__init__()
        self.dlg = dlg
        self.setMouseTracking(False)
        self.setCursor(Qt.CrossCursor)

    def _xy(self, ev):
        p = ev.position() if hasattr(ev, "position") else ev.pos()
        s = self.dlg.view_px / self.dlg.view_n
        return float(p.x()) / s, float(p.y()) / s

    def mousePressEvent(self, ev):
        self.dlg.press(*self._xy(ev))

    def mouseMoveEvent(self, ev):
        self.dlg.drag(*self._xy(ev))

    def mouseReleaseEvent(self, ev):
        self.dlg.release(*self._xy(ev))


class SelectionDialog(QDialog):
    """Fix one EB's selection. Pick the slice and the brightness, then outline the EB one of three ways:
    a threshold (FIJIDTAcc's rules; a click moves the centre), a circle (press on the middle, drag out to its
    edge) or points clicked around it. The selection is measured where it is: on the chosen slice, in a box
    re-centred on it, so the EB's slice and centre in the reviewed tables follow it (FIJIDTAcc's stay
    beside them). The plot shows the intensity at the centre on every slice."""

    TOOLS = ("Threshold", "Circle", "Points")
    HELP: ClassVar[dict[str, str]] = {"Threshold": "Click the EB to centre the selection on it; change the threshold to grow or shrink it.",
            "Circle": "Press on the middle of the EB and drag out to its edge.",
            "Points": "Click around the EB's edge (3 or more points). Clear points to start again."}

    def __init__(self, win, ebrow: EBRow):
        super().__init__(win)
        from ..review import moved_row, reselect

        self.win, self.ebrow = win, ebrow
        self.row0 = ebrow.row
        iid, mark, data = ebrow.key
        self.st = win.review.eb(iid, mark, data)
        self.row = moved_row(self.row0, self.st) if self.st.get("selection") in ("threshold", "redrawn") else self.row0
        self.data = win.image_data(str(self.row0["image_id"]))
        self.dapi = self.data.dapi  # the whole stack: the EB may move off FIJIDTAcc's saved crop
        self._reselect = reselect
        d = self.data
        self.nz = int(d.dapi.shape[0])
        self.n = round(_settings_box_um(win.cfg) / d.pixel_um / 2) * 2
        self.view_n = 2 * self.n  # the view: twice FIJIDTAcc's box, around where FIJIDTAcc measured
        self.vcx, self.vcy = int(float(self.row0["Center X"])), int(float(self.row0["Center Y"]))
        self.v0 = (self.vcx - self.view_n // 2, self.vcy - self.view_n // 2)
        self.view_px = 440
        self.cx, self.cy = float(self.row["Center X"]), float(self.row["Center Y"])
        self.z = int(float(self.row["Slice"]))
        self.points: list[tuple[float, float]] = []
        self.circle = None
        self.mask_v = None  # the selection, view-sized
        self._planes: dict[int, np.ndarray] = {}
        self._profile = None
        self.setWindowTitle(f"Fix the selection of EB {int(mark)}")
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.canvas = FixCanvas(self)
        self.canvas.setFixedSize(self.view_px, self.view_px)
        left.addWidget(self.canvas)
        self.plot = QLabel()
        left.addWidget(self.plot)
        lay.addLayout(left)
        right = QVBoxLayout()
        form = QFormLayout()
        from qtpy.QtWidgets import QButtonGroup, QRadioButton, QSlider

        self.zs = QSlider(Qt.Horizontal)
        self.zs.setRange(1, self.nz)
        self.zs.setValue(self.z)
        self.zs.valueChanged.connect(self.set_slice)
        self.zlab = QLabel()
        self.zlab.setWordWrap(True)
        form.addRow("Slice", self.zs)
        form.addRow("", self.zlab)
        self.black = QSlider(Qt.Horizontal)
        self.white = QSlider(Qt.Horizontal)
        for sl, v in ((self.black, 0), (self.white, 1000)):
            sl.setRange(0, 1000)
            sl.setValue(v)
            sl.valueChanged.connect(self.redraw)
        form.addRow("Black", self.black)
        form.addRow("White", self.white)
        self.auto = QPushButton("Fit to the EB")
        self.auto.setToolTip("Brightness from the EB itself, not the bright macronucleus next to it.")
        self.auto.clicked.connect(self.fit_to_eb)
        form.addRow("", self.auto)
        trow = QVBoxLayout()
        self.tool_group = QButtonGroup(self)
        self.tool_btns = {}
        for t in self.TOOLS:
            b = QRadioButton(t)
            self.tool_group.addButton(b)
            self.tool_btns[t] = b
            trow.addWidget(b)
            b.toggled.connect(lambda on, t=t: on and self.set_tool(t))
        form.addRow("Outline with", trow)
        self.zs.setToolTip("Step through the slices. The selection is measured on the slice shown.")
        self.black.setToolTip("Everything darker than this looks black. Only for looking.")
        self.white.setToolTip("Everything brighter than this looks white. Only for looking.")
        self.thr = QDoubleSpinBox()
        self.thr.setToolTip("Pixels brighter than this are the EB. Higher = a smaller selection.")
        self.thr.setRange(0, 1e6)
        self.thr.setDecimals(1)
        thr0 = float(self.row0.get("EB Threshold", np.nan))
        cur = float(self.st["threshold"]) if str(self.st.get("threshold", "")) not in ("", "nan") else thr0
        self.thr.setValue(cur if np.isfinite(cur) else 0)
        self.thr.setSingleStep(max(abs(thr0) * 0.02, 1) if np.isfinite(thr0) else 10)
        self.thr.valueChanged.connect(lambda *_: self.tool == "Threshold" and self.select_threshold())
        form.addRow(f"Threshold (FIJIDTAcc's: {thr0:.0f})", self.thr)
        self.clear_btn = QPushButton("Clear points")
        self.clear_btn.clicked.connect(self.clear_points)
        form.addRow("", self.clear_btn)
        right.addLayout(form)
        self.help = QLabel()
        self.help.setWordWrap(True)
        right.addWidget(self.help)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        right.addWidget(self.info)
        right.addStretch(1)
        self.use_btn = QPushButton("Use this selection")
        self.use_btn.setStyleSheet(f"QPushButton {{ background-color: {ACCENT}; color: black; font-weight: bold; }}")
        self.use_btn.clicked.connect(self.use)
        right.addWidget(self.use_btn)
        brow = QHBoxLayout()
        self.draw_btn = QPushButton("Paint it in the viewer…")
        self.draw_btn.setToolTip("Paint the selection with a brush in the main viewer instead.")
        self.draw_btn.clicked.connect(self.draw)
        self.use_drawn = QPushButton("Use the painted one")
        self.use_drawn.setEnabled(False)
        self.use_drawn.clicked.connect(self.use_drawing)
        brow.addWidget(self.draw_btn)
        brow.addWidget(self.use_drawn)
        right.addLayout(brow)
        self.undo_btn = QPushButton("Back to FIJIDTAcc's selection")
        self.undo_btn.setToolTip("Take the fix away (the audit log keeps it).")
        self.undo_btn.setEnabled(self.st.get("selection") in ("threshold", "redrawn"))
        self.undo_btn.clicked.connect(self.undo_fix)
        right.addWidget(self.undo_btn)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.Cancel).setToolTip("Close without saving.")
        right.addWidget(bb)
        holder = QWidget()
        holder.setLayout(right)
        holder.setMinimumWidth(380)
        lay.addWidget(holder)
        self.kind = "threshold"
        if self.st.get("selection") == "redrawn":
            got = win.review.load_selection(iid, mark, data)
            if got is not None:
                self._set_box_mask(got[0], got[1])
                self.kind = "redrawn"
        self.tool = ""
        self.tool_btns["Threshold" if self.kind == "threshold" else "Points"].setChecked(True)
        if self.kind == "redrawn":
            self.points = []
        self.fit_to_eb()
        hover(self)

    # ---------------------------------------------------------------- what is shown
    def plane(self, z: int) -> np.ndarray:
        if z not in self._planes:
            from ..explain import stack_box

            self._planes[z] = stack_box(self.dapi, z - 1, self.vcx, self.vcy, self.view_n // 2)
        return self._planes[z]

    def at_row(self) -> pd.Series:
        r = self.row0.copy()
        r["Center X"], r["Center Y"], r["Slice"] = self.cx, self.cy, int(self.z)
        return r

    def box_xy(self) -> tuple[int, int]:
        """FIJIDTAcc-style box (n x n) at the current centre: its top-left in image pixels."""
        return int(self.cx) - self.n // 2, int(self.cy) - self.n // 2

    def _set_box_mask(self, mask, origin):
        m = np.zeros((self.view_n, self.view_n), bool)
        ox, oy = origin[0] - self.v0[0], origin[1] - self.v0[1]
        ys, xs = np.nonzero(mask)
        ys, xs = ys + oy, xs + ox
        ok = (ys >= 0) & (ys < self.view_n) & (xs >= 0) & (xs < self.view_n)
        m[ys[ok], xs[ok]] = True
        self.mask_v = m

    def set_slice(self, z: int):
        self.z = int(z)
        if self.tool == "Threshold":
            self.select_threshold()
        else:
            self.redraw()

    def range_(self):
        p = self.plane(self.z)
        lo, hi = float(p.min()), float(p.max())
        if not hi > lo:
            hi = lo + 1
        b, w = self.black.value() / 1000, self.white.value() / 1000
        if w <= b:
            w = min(b + 0.001, 1)
        return lo + b * (hi - lo), lo + w * (hi - lo)

    def fit_to_eb(self):
        """Black at the view's 1st percentile, white at the brightest pixel within 1.5 µm of the centre."""
        p = self.plane(self.z)
        lo, hi = float(p.min()), float(p.max())
        if not hi > lo:
            self.redraw()
            return
        yy, xx = np.mgrid[: self.view_n, : self.view_n]
        r = 1.5 / self.data.pixel_um
        near = (yy + 0.5 - (self.cy - self.v0[1])) ** 2 + (xx + 0.5 - (self.cx - self.v0[0])) ** 2 <= r * r
        top = float(p[near].max()) if near.any() else hi
        b = (float(np.percentile(p, 1)) - lo) / (hi - lo)
        w = (top - lo) / (hi - lo)
        for sl, v in ((self.black, b), (self.white, max(w, b + 0.01))):
            sl.blockSignals(True)
            sl.setValue(round(1000 * min(max(v, 0), 1)))
            sl.blockSignals(False)
        self.redraw()

    def profile(self) -> dict:
        """Mean intensity in a 0.75 µm disc at the centre, on every slice (read once per centre)."""
        key = (int(self.cx), int(self.cy))
        if self._profile is None or self._profile[0] != key:
            from ..explain import stack_box

            r = max(1, round(0.75 / self.data.pixel_um))
            yy, xx = np.mgrid[: 2 * r, : 2 * r]
            disc = (yy + 0.5 - r) ** 2 + (xx + 0.5 - r) ** 2 <= r * r
            vals = {z: float(np.asarray(stack_box(self.dapi, z - 1, key[0], key[1], r))[disc].mean())
                    for z in range(1, self.nz + 1)}
            self._profile = (key, vals)
        return self._profile[1]

    def fiji_profile(self) -> dict:
        """FIJIDTAcc's own per-slice mean intensity of its selection (``Intensity<z>``), where the table has it."""
        import re

        out = {}
        for z in range(1, self.nz + 1):
            v = self.row0.get(f"Intensity{z}")
            m = re.match(r"\s*(-?[\d.]+)", str(v)) if v is not None and pd.notna(v) else None
            if m:
                with contextlib.suppress(ValueError):
                    out[z] = float(m.group(1))
        return out

    def redraw(self, *_):
        from ..review_pictures import fix_view, slice_plot

        lo, hi = self.range_()
        x0, y0 = self.box_xy()
        fx, fy = int(float(self.row0["Center X"])) - self.n // 2, int(float(self.row0["Center Y"])) - self.n // 2
        ux, uy = self.row0.get("User X"), self.row0.get("User Y")
        mark = ((float(ux) - self.v0[0], float(uy) - self.v0[1]) if ux is not None and pd.notna(ux) else None)
        img = fix_view(self.plane(self.z), lo, hi, self.view_px, self.data.pixel_um, self.z, mask=self.mask_v,
                       box=(x0 - self.v0[0], y0 - self.v0[1], self.n), fiji_box=(fx - self.v0[0], fy - self.v0[1], self.n),
                       mark=mark, points=self.points, circle=self.circle, tint=self.win.color(self.data.dapi_channel),
                       style=self.win.style())
        self.canvas.setPixmap(to_pixmap(img))
        user = self.row0.get("User Slice")
        user = int(float(user)) if user is not None and pd.notna(user) else None
        self.plot.setPixmap(to_pixmap(slice_plot(self.profile(), self.z, int(float(self.row0["Slice"])), user,
                                                 self.fiji_profile(), width=self.view_px)))
        self.zlab.setText(f"<b>z{self.z}</b> of {self.nz} · FIJIDTAcc z{int(float(self.row0['Slice']))}"
                          + (f" · mark z{user}" if user else ""))
        self.measure()

    def measure(self):
        """Area and mean of the selection on the chosen slice, and whether it still looks wrong."""
        from ..review import check_text, selection_check

        m = self.box_mask()
        px = self.data.pixel_um
        a0 = float(self.row0["Area"])
        if m is None or not m.any():
            self.area, self.mean = 0.0, float("nan")
            self.info.setText(f"No selection yet. FIJIDTAcc: {a0:.2f} µm² at z{int(float(self.row0['Slice']))}.")
            self.use_btn.setEnabled(False)
            return
        from ..explain import stack_box

        box = np.asarray(stack_box(self.dapi, self.z - 1, int(self.cx), int(self.cy), self.n // 2), float)
        self.area, self.mean = float(m.sum() * px**2), float(box[m].mean())
        cut = self.mask_v is not None and int(self.mask_v.sum()) > int(m.sum())
        c = selection_check(self.dapi, self.at_row(), px, self.win.cfg, self.data.z_um, mask=m)
        txt = check_text(c)
        self.info.setText(
            f"<b>Area {self.area:.2f} µm²</b> · mean {self.mean:.0f} · z{self.z}<br>"
            f"FIJIDTAcc: {a0:.2f} µm² at z{int(float(self.row0['Slice']))}"
            + (f"<br><b style='color:{BAD}'>Part of it is outside the measuring box: draw it smaller or centre it.</b>" if cut else "")
            + (f"<br><b style='color:{WARN}'>Still looks wrong:</b> {txt}" if txt else ""))
        self.use_btn.setEnabled(True)

    def box_mask(self) -> np.ndarray | None:
        """The selection cut to the measuring box at the current centre (n x n), or None."""
        if self.mask_v is None:
            return None
        x0, y0 = self.box_xy()
        ox, oy = x0 - self.v0[0], y0 - self.v0[1]
        out = np.zeros((self.n, self.n), bool)
        ys, xs = np.nonzero(self.mask_v)
        ys, xs = ys - oy, xs - ox
        ok = (ys >= 0) & (ys < self.n) & (xs >= 0) & (xs < self.n)
        out[ys[ok], xs[ok]] = True
        return out

    # ---------------------------------------------------------------- outlining
    def set_tool(self, t: str):
        self.tool = t
        self.help.setText(self.HELP[t])
        self.thr.setEnabled(t == "Threshold")
        self.clear_btn.setVisible(t == "Points")
        self.points, self.circle = [], None
        if t == "Threshold":
            self.select_threshold()
        else:
            self.redraw()

    def select_threshold(self):
        mask, _, _, origin = self._reselect(self.dapi, self.at_row(), self.data.pixel_um, self.thr.value(),
                                            self.win.cfg, self.data.z_um)
        self._set_box_mask(mask, origin)
        self.kind = "threshold"
        self.redraw()

    def _recentre(self):
        """Move the measuring box onto the selection's middle."""
        if self.mask_v is None or not self.mask_v.any():
            return
        ys, xs = np.nonzero(self.mask_v)
        self.cx = int(self.v0[0] + xs.mean()) + 0.5
        self.cy = int(self.v0[1] + ys.mean()) + 0.5

    def press(self, x: float, y: float):
        if self.tool == "Threshold":
            self.cx, self.cy = int(self.v0[0] + x) + 0.5, int(self.v0[1] + y) + 0.5
            self.select_threshold()
        elif self.tool == "Circle":
            self.circle = (x, y, 0.0)
            self.redraw()
        else:
            self.points.append((x, y))
            self.points_mask()

    def drag(self, x: float, y: float):
        if self.tool == "Circle" and self.circle is not None:
            cx, cy, _ = self.circle
            self.circle = (cx, cy, float(np.hypot(x - cx, y - cy)))
            self._circle_mask()
            self.redraw()

    def release(self, x: float, y: float):
        if self.tool == "Circle" and self.circle is not None:
            self.drag(x, y)
            self.circle = None
            self._recentre()
            self.redraw()

    def _circle_mask(self):
        cx, cy, r = self.circle
        yy, xx = np.mgrid[: self.view_n, : self.view_n]
        self.mask_v = (yy + 0.5 - cy) ** 2 + (xx + 0.5 - cx) ** 2 <= max(r, 0.5) ** 2
        self.kind = "redrawn"

    def points_mask(self):
        if len(self.points) >= 3:
            from skimage.draw import polygon

            ys, xs = polygon([p[1] for p in self.points], [p[0] for p in self.points], (self.view_n, self.view_n))
            m = np.zeros((self.view_n, self.view_n), bool)
            m[ys, xs] = True
            self.mask_v = m
            self.kind = "redrawn"
            self._recentre()
        self.redraw()

    def clear_points(self):
        self.points = []
        self.mask_v = None
        self.redraw()

    # ---------------------------------------------------------------- saving
    def _moved(self) -> dict:
        return {"slice": int(self.z), "center_x": round(self.cx, 1), "center_y": round(self.cy, 1)}

    def use(self):
        m = self.box_mask()
        if m is None or not m.any():
            return
        iid, mark, data = self.ebrow.key
        if self.kind == "threshold":
            self.win.save_fix(self.ebrow, "threshold", threshold=round(self.thr.value(), 2),
                              area_um2=round(self.area, 4), mean=round(self.mean, 3), **self._moved())
        else:
            self.win.review.save_selection(iid, mark, m, self.box_xy(), int(self.z), data)
            self.win.save_fix(self.ebrow, "redrawn", threshold="", area_um2=round(self.area, 4),
                              mean=round(self.mean, 3), **self._moved())
        self.accept()

    def undo_fix(self):
        self.win.save_fix(self.ebrow, "")
        self.accept()

    def use_threshold(self):  # older name, kept for scripts
        self.tool_btns["Threshold"].setChecked(True)
        self.select_threshold()
        self.use()

    def draw(self):
        """Open the image in the viewer with the current selection as a labels layer to paint on."""
        main = self.win.main
        d = self.data
        if not self.win.open_in_viewer(d):
            return
        H, W = main.dapi.shape[1:]
        lab = np.zeros((H, W), np.uint8)
        if self.mask_v is not None:
            ys, xs = np.nonzero(self.mask_v)
            ys, xs = ys + self.v0[1], xs + self.v0[0]
            ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            lab[ys[ok], xs[ok]] = 1
        if EDIT_LAYER in main.viewer.layers:
            main.viewer.layers.remove(EDIT_LAYER)
        layer = main.viewer.add_labels(lab, name=EDIT_LAYER, scale=main._scale()[1:], opacity=0.6)
        layer.selected_label = 1
        layer.brush_size = 2
        layer.mode = "paint"
        main.viewer.layers.selection.active = layer
        z, py, px = main._scale()
        main.viewer.dims.set_point(0, (self.z - 1) * z)
        main.viewer.camera.center = (main.viewer.camera.center[0], self.cy * py, self.cx * px)
        main.viewer.camera.zoom = max(main.viewer.camera.zoom, 6.0)
        self.use_drawn.setEnabled(True)
        self.help.setText("Paint the EB in the viewer (brush = 1, eraser = 0), then 'Use the painted one'.")

    def use_drawing(self):
        main = self.win.main
        layer = main.viewer.layers[EDIT_LAYER] if EDIT_LAYER in main.viewer.layers else None
        if layer is None:
            return
        full = np.asarray(layer.data) > 0
        H, W = full.shape
        ys = np.clip(np.arange(self.v0[1], self.v0[1] + self.view_n), 0, H - 1)
        xs = np.clip(np.arange(self.v0[0], self.v0[0] + self.view_n), 0, W - 1)
        self.mask_v = full[np.ix_(ys, xs)].copy()
        self.kind = "redrawn"
        self._recentre()
        self.measure()
        main.viewer.layers.remove(EDIT_LAYER)
        self.use()


def _settings_box_um(cfg: dict | None) -> float:
    from ..explain import _settings

    return float(_settings(cfg)["box_um"])


class _ClickPic(QLabel):
    """A picture that reports clicks in picture pixels. With ``owner`` (a :class:`CellSlicesDialog`) it also
    reports the pointer (intensity read-out), left drags (line profile), right drags (pan) and the wheel (zoom):
    all of them only change the view."""

    def __init__(self, on_click, owner=None):
        super().__init__()
        self.on_click, self.owner = on_click, owner
        self.setCursor(Qt.CrossCursor)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setMouseTracking(owner is not None)

    @staticmethod
    def _xy(ev):
        p = ev.position() if hasattr(ev, "position") else ev.pos()
        return float(p.x()), float(p.y())

    def mousePressEvent(self, ev):
        x, y = self._xy(ev)
        if self.owner is not None and self.owner.press(x, y, ev.button() == Qt.LeftButton):
            return
        if ev.button() == Qt.LeftButton:
            self.on_click(x, y)

    def mouseMoveEvent(self, ev):
        if self.owner is not None:
            self.owner.move(*self._xy(ev))

    def mouseReleaseEvent(self, ev):
        if self.owner is not None:
            self.owner.release(*self._xy(ev))

    def wheelEvent(self, ev):
        if self.owner is None:
            return super().wheelEvent(ev)
        x, y = self._xy(ev)
        self.owner.zoom_at(x, y, ev.angleDelta().y())
        ev.accept()

    def leaveEvent(self, ev):
        if self.owner is not None:
            self.owner.readout.setText(self.owner.READOUT_HINT)
        super().leaveEvent(ev)


class CellSlicesDialog(QDialog):
    """Look at one cell's signal slice by slice and mark its MICs where they show. DAPI and a second channel
    (the MIC-check channel by default; any channel can be picked) side by side, each with its own black and white
    levels; the wheel zooms at the pointer, a right drag pans, the pointer reads the intensity of both channels, and
    in *Look* mode a drag draws a line profile. None of that changes a review: only a click in *Mark MICs* mode
    changes the marks, and only **Save** stores them.
    The automatic MIC search looks at the max projection, where a MIC above or below the bright MAC is hidden; here
    each slice is shown on its own. A click marks a MIC (or a mitotic one), a click on a mark takes it away. Save
    sets the cell's MIC and mitotic counts to what is marked (logged as reviews)."""

    SIZE = 360
    READOUT_HINT = "Point at the picture to read the intensity · wheel: zoom · right drag: move"

    def __init__(self, win, cellrow: CellRow):
        super().__init__(win)
        from qtpy.QtWidgets import QButtonGroup, QRadioButton, QSlider

        from ..review import mic_points
        from ..review_pictures import cell_box

        self.win, self.cellrow = win, cellrow
        self.iid, self.cell = cellrow.key
        d = self.data = win.image_data(self.iid)
        self.labels, nuc, _ = d.cells()
        self.mac = d.mac(win.main._cells_cfg())
        self.box = cell_box(self.labels, self.cell, d.pixel_um)
        self.view = list(self.box)
        self.line = None
        self._drag = None
        self.nz = int(d.dapi.shape[0])
        self.check = d.check_channel
        others = [c for c in range(1, d.n_channels + 1) if c != d.dapi_channel]
        self.second = self.check or (others[0] if others else None)
        scr = win.screen() or QApplication.primaryScreen()
        g = scr.availableGeometry() if scr is not None else None
        if g is not None:  # two pictures side by side, the controls below: as big as the screen allows
            self.SIZE = int(max(300, min(560, (g.width() - 120) // 2, g.height() - 470)))

        def brightest(x, y) -> int:
            xi, yi = int(x), int(y)
            return int(np.argmax([float(d.dapi[z][yi, xi]) for z in range(self.nz)])) + 1

        # MIC-like spots on an EB mark (not counted automatically): the reviewer says EB or MIC
        self.candidates = pd.DataFrame(columns=["x", "y", "slice", "kind"])
        if nuc is not None and len(nuc):
            c = nuc[(nuc["kind"] == "MIC") & ~nuc["counted"].astype(bool) & (nuc["cell"] == self.cell)
                    & nuc["note"].astype(str).str.contains("EB mark")]
            self.candidates = pd.DataFrame([{"x": float(p.x), "y": float(p.y), "slice": brightest(p.x, p.y),
                                             "kind": "EB or MIC?"} for p in c.itertuples()],
                                           columns=["x", "y", "slice", "kind"])
        saved = mic_points(win.main.ws, self.iid, self.cell)
        if len(saved):
            self.points = saved[["x", "y", "slice", "kind"]].copy()
            self.source = "your marks"
        else:  # start from the automatic MICs, each on the slice where it is brightest
            rows = []
            if nuc is not None and len(nuc):
                n = nuc[(nuc["kind"] == "MIC") & nuc["counted"].astype(bool) & (nuc["cell"] == self.cell)]
                for p in n.itertuples():
                    rows.append({"x": float(p.x), "y": float(p.y), "slice": brightest(p.x, p.y),
                                 "kind": "mitotic" if "away" in str(p.where) or "EB mark" in str(p.where) else "MIC"})
            self.points = pd.DataFrame(rows, columns=["x", "y", "slice", "kind"])
            self.source = "found automatically"
        self.z = self._brightest_slice()
        self.setWindowTitle(f"Cell {self.cell}: look at the signal and find the MICs, slice by slice")
        lay = QVBoxLayout(self)
        pics = QHBoxLayout()
        self.pic = _ClickPic(self.click, self)
        self.pic.setFixedSize(self.SIZE, self.SIZE)
        pics.addWidget(self.pic)
        self.pic_check = _ClickPic(self.click, self) if self.second else None
        if self.pic_check is not None:
            self.pic_check.setFixedSize(self.SIZE, self.SIZE)
            pics.addWidget(self.pic_check)
        lay.addLayout(pics)
        self.readout = QLabel(self.READOUT_HINT)
        self.readout.setStyleSheet("QLabel { font-family: monospace; }")
        lay.addWidget(self.readout)
        self.profile = QLabel()
        self.profile.setVisible(False)
        lay.addWidget(self.profile)
        form = QFormLayout()
        self.zs = QSlider(Qt.Horizontal)
        self.zs.setRange(1, self.nz)
        self.zs.setValue(self.z)
        self.zs.valueChanged.connect(self.set_slice)
        self.zs.setToolTip("Step through the slices of this cell.")
        form.addRow("Slice", self.zs)

        def levels(name):
            row = QHBoxLayout()
            sl = []
            for text, v in (("black", 0), ("white", 1000)):
                q = QSlider(Qt.Horizontal)
                q.setRange(0, 1000)
                q.setValue(v)
                q.valueChanged.connect(self.redraw)
                q.setToolTip(f"Everything {'darker' if v == 0 else 'brighter'} than this looks {text}. Only for looking.")
                row.addWidget(QLabel(text))
                row.addWidget(q, 1)
                sl.append(q)
            form.addRow(name, row)
            return sl

        self.black, self.white = levels("DAPI")
        if self.second:
            crow = QHBoxLayout()
            self.chan = QComboBox()
            self.chan.setToolTip("Which channel the right picture shows.")
            for c in others:
                self.chan.addItem(win.channel_label(c), c)
            self.chan.setCurrentIndex(others.index(self.second))
            self.chan.currentIndexChanged.connect(self.set_second)
            crow.addWidget(self.chan)
            crow.addStretch(1)
            form.addRow("Right picture", crow)
            self.black2, self.white2 = levels("Its levels")
        vrow = QHBoxLayout()
        auto = QPushButton("Auto levels")
        auto.setToolTip("Black and white back to the darkest and brightest pixel of the cell on this slice.")
        auto.clicked.connect(self.auto_levels)
        vrow.addWidget(auto)
        reset = QPushButton("Whole cell")
        reset.setToolTip("Zoom back out to the whole cell.")
        reset.clicked.connect(self.reset_view)
        vrow.addWidget(reset)
        vrow.addStretch(1)
        form.addRow("View", vrow)
        trow = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.kind_btns = {}
        for k, text in (("MIC", "Mark MIC"), ("mitotic", "Mark mitotic MIC (ch3)"), ("look", "Look only: line profile")):
            b = QRadioButton(text)
            self.mode_group.addButton(b)
            self.kind_btns[k] = b
            trow.addWidget(b)
        self.kind_btns["look"].setToolTip("A drag draws a line; the intensity along it is plotted for both pictures. "
                                          "Nothing is marked in this mode.")
        self.kind_btns["MIC"].setChecked(True)
        trow.addStretch(1)
        form.addRow("A click", trow)
        lay.addLayout(form)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        lay.addWidget(self.info)
        brow = QHBoxLayout()
        clear = QPushButton("Clear marks")
        clear.clicked.connect(self.clear)
        brow.addWidget(clear)
        brow.addStretch(1)
        self.save_btn = QPushButton("Save")
        self.save_btn.setToolTip("Save the marks; this cell's MIC and mitotic counts follow them.")
        self.save_btn.setStyleSheet(f"QPushButton {{ background-color: {ACCENT}; color: black; font-weight: bold; }}")
        self.save_btn.clicked.connect(self.save)
        brow.addWidget(self.save_btn)
        cancel = QPushButton("Cancel")
        cancel.setToolTip("Close without saving.")
        cancel.clicked.connect(self.reject)
        brow.addWidget(cancel)
        lay.addLayout(brow)
        hover(self)
        self.redraw()

    def _cut(self, img):
        from ..review_pictures import _cut

        return _cut(np.asarray(img, np.float32), self.box)

    def _brightest_slice(self) -> int:
        """The slice where the cell's DAPI is brightest (its MAC in focus)."""
        m = self._cut(self.labels) == self.cell
        if not m.any():
            return max(1, self.nz // 2)
        return int(np.argmax([float(self._cut(self.data.dapi[z])[m].mean()) for z in range(self.nz)])) + 1

    # ------------------------------------------------------------------ view only (never changes a review)
    def _image_xy(self, px: float, py: float) -> tuple[float, float]:
        x0, y0, side = self.view
        s = self.SIZE / side
        return x0 + px / s, y0 + py / s

    def _plane(self, c: int) -> np.ndarray:
        return np.asarray(self.data.stack(c)[self.z - 1], np.float32)

    def _levels(self, plane, black, white) -> tuple[float, float]:
        """Black and white from the sliders, as fractions of the cell's darkest to brightest pixel."""
        crop = self._cut(plane)
        lo, top = float(crop.min()), float(crop.max())
        span = max(top - lo, 1.0)
        b, w = lo + span * black.value() / 1000, lo + span * white.value() / 1000
        return b, max(w, b + 1)

    def set_second(self, *_):
        self.second = int(self.chan.currentData())
        self.redraw()

    def auto_levels(self):
        for q in (self.black, getattr(self, "black2", None)):
            if q is not None:
                q.setValue(0)
        for q in (self.white, getattr(self, "white2", None)):
            if q is not None:
                q.setValue(1000)

    def reset_view(self):
        self.view = list(self.box)
        self.redraw()

    def zoom_at(self, px: float, py: float, delta: int):
        """Zoom in (wheel up) or out around the pointer; from 12 px across to twice the cell's box."""
        if not delta:
            return
        ix, iy = self._image_xy(px, py)
        H, W = self.labels.shape
        side = self.view[2] * (0.8 if delta > 0 else 1.25)
        side = round(min(max(side, 12), min(max(H, W), 2 * self.box[2])))
        self.view = [round(ix - px / self.SIZE * side), round(iy - py / self.SIZE * side), side]
        self.redraw()

    def press(self, px: float, py: float, left: bool) -> bool:
        """Start a pan (right button) or a line profile (left button in Look mode). True = handled here."""
        if not left:
            self._drag = ("pan", px, py, list(self.view))
            return True
        if self.kind_btns["look"].isChecked():
            x, y = self._image_xy(px, py)
            self._drag = ("line", x, y)
            self.line = (x, y, x, y)
            return True
        return False

    def move(self, px: float, py: float):
        x, y = self._image_xy(px, py)
        if self._drag and self._drag[0] == "pan":
            _, sx, sy, v = self._drag
            s = self.SIZE / v[2]
            self.view = [round(v[0] - (px - sx) / s), round(v[1] - (py - sy) / s), v[2]]
            self.redraw()
        elif self._drag and self._drag[0] == "line":
            self.line = (self._drag[1], self._drag[2], x, y)
            self.redraw()
        self.read_at(x, y)

    def release(self, px: float, py: float):
        self._drag = None

    def read_at(self, x: float, y: float):
        """The intensity of both channels at image pixel (x, y) on the slice shown."""
        H, W = self.labels.shape
        xi, yi = int(np.floor(x)), int(np.floor(y))
        if not (0 <= xi < W and 0 <= yi < H):
            self.readout.setText(self.READOUT_HINT)
            return
        d = self.data
        parts = [f"x {xi}  y {yi}  z {self.z}", f"DAPI {float(d.dapi[self.z - 1][yi, xi]):.0f}"]
        if self.second:
            parts.append(f"{self.win.channel_label(self.second)} {float(self.data.stack(self.second)[self.z - 1][yi, xi]):.0f}")
        lab = int(self.labels[yi, xi])
        parts.append(f"cell {lab}" if lab else "outside the cells")
        self.readout.setText(" · ".join(parts))

    def set_slice(self, z: int):
        self.z = int(z)
        self.redraw()

    def redraw(self, *_):
        from ..review_pictures import cell_slice, profile_plot, sample_line

        d = self.data
        plane = self._plane(d.dapi_channel)
        lo, hi = self._levels(plane, self.black, self.white)
        st = self.win.style()
        shown = self._shown()
        view = tuple(self.view)
        self.pic.setPixmap(to_pixmap(cell_slice(plane, self.labels, self.cell, view, lo, hi, self.SIZE,
                                                d.pixel_um, self.z, self.mac, shown,
                                                self.win.color(d.dapi_channel), "DAPI", st, self.line)))
        curves = []
        if self.line is not None:
            u, v = sample_line(plane, self.line, d.pixel_um)
            curves.append(("DAPI", u, v, self.win.color(d.dapi_channel)))
        if self.pic_check is not None:
            cp = self._plane(self.second)
            clo, chi = self._levels(cp, self.black2, self.white2)
            self.pic_check.setPixmap(to_pixmap(cell_slice(cp, self.labels, self.cell, view, clo, chi,
                                                          self.SIZE, d.pixel_um, self.z, self.mac, shown,
                                                          self.win.color(self.second),
                                                          self.win.channel_label(self.second), st, self.line)))
            if self.line is not None:
                u, v = sample_line(cp, self.line, d.pixel_um)
                curves.append((self.win.channel_label(self.second), u, v, self.win.color(self.second)))
        has_line = self.line is not None and self.line[:2] != self.line[2:]
        if has_line:
            self.profile.setPixmap(to_pixmap(profile_plot(curves, width=self.SIZE * (2 if self.pic_check else 1))))
        self.profile.setVisible(has_line)
        n = len(self.points)
        n_mit = int((self.points["kind"].astype(str) == "mitotic").sum()) if n else 0
        here = int((self.points["slice"].astype(int) == self.z).sum()) if n else 0
        auto = self.cellrow.row.get("micronuclei")
        auto = int(float(auto)) if auto is not None and pd.notna(auto) else 0
        self.info.setText(
            f"<b>{n} MIC{'s' if n != 1 else ''} marked</b> ({n_mit} mitotic; {here} on this slice) · start: {self.source}"
            f" · found automatically: {auto}"
            + (f"<br><b style='color:{WARN}'>No MIC yet:</b> move through the slices; a MIC often sits just above or "
               "below the MAC, where the max projection hides it." if n == 0 else "")
            + (f"<br><b style='color:{WARN}'>EB or MIC?</b> {len(self._open())} spot(s) on an EB mark look like a MIC "
               "(blue, dashed). Click one to count it as a MIC. The EB's own call stays yours, on the EBs tab "
               "(<b>Its EBs</b>)." if len(self._open()) else ""))
        self.save_btn.setText(f"Save: {n} MIC{'s' if n != 1 else ''}")

    def _open(self) -> pd.DataFrame:
        """"EB or MIC?" spots not yet counted as a MIC."""
        c = self.candidates
        if not len(c) or not len(self.points):
            return c
        r = max(1.0, 0.8 / self.data.pixel_um)
        taken = [bool((np.hypot(self.points["x"].astype(float) - p.x, self.points["y"].astype(float) - p.y) <= r).any())
                 for p in c.itertuples()]
        return c[~np.array(taken)]

    def _shown(self) -> pd.DataFrame:
        o = self._open()
        return pd.concat([self.points, o], ignore_index=True) if len(o) else self.points

    def click(self, px: float, py: float):
        if self.kind_btns["look"].isChecked():
            return  # looking only: nothing is marked
        x, y = self._image_xy(px, py)
        r = max(1.0, 0.8 / self.data.pixel_um)
        o = self._open()
        if len(o):
            dist = np.hypot(o["x"].astype(float) - x, o["y"].astype(float) - y)
            if (dist <= r).any():  # "EB or MIC?" -> the reviewer says MIC: counted, on its own slice
                p = o[dist <= r].iloc[0]
                kind = "mitotic" if self.kind_btns["mitotic"].isChecked() else "MIC"
                new = pd.DataFrame([{"x": p["x"], "y": p["y"], "slice": int(p["slice"]), "kind": kind}])
                self.points = pd.concat([self.points, new], ignore_index=True) if len(self.points) else new
                self.redraw()
                return
        if len(self.points):
            dist = np.hypot(self.points["x"].astype(float) - x, self.points["y"].astype(float) - y)
            near = (dist <= r) & (self.points["slice"].astype(int) == self.z)
            if near.any():  # a click on a mark takes it away
                self.points = self.points[~near].reset_index(drop=True)
                self.redraw()
                return
        kind = "mitotic" if self.kind_btns["mitotic"].isChecked() else "MIC"
        new = pd.DataFrame([{"x": round(x, 1), "y": round(y, 1), "slice": self.z, "kind": kind}])
        self.points = pd.concat([self.points, new], ignore_index=True) if len(self.points) else new
        self.redraw()

    def clear(self):
        self.points = self.points.iloc[0:0]
        self.redraw()

    def save(self):
        from ..review import save_mic_points

        save_mic_points(self.win.review, self.iid, self.cell, self.points)
        for r in self.win.cell_rows:  # its row, if still on screen
            if r.key == (self.iid, self.cell):
                r.refresh()
        self.win.rows_changed()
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
        self.k_clear = _clear_button(r, lambda: self.set("keep", ""))
        side.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(QLabel("Outline"))
        self.o_ok = QPushButton("OK")
        self.o_ok.setToolTip("The outline fits this cell.")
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
        self.merge_with = ChoiceBox()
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
                                   "Buttons to add or remove points, and how many there are, show below.")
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
        self.point_tools = outline.PointTools(self.win.main)
        side.addWidget(self.point_tools)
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
        self.macs, self.mics, self.mitotic = CountBox(), CountBox(), CountBox()
        self.macs.setToolTip("How many macronuclei (MACs) this cell has. Orange: you changed what was found.")
        self.mics.setToolTip("How many micronuclei (MICs) this cell has, the mitotic ones too.")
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
        self.slices_btn = QPushButton("Find MICs slice by slice…")
        self.slices_btn.setToolTip("Step through this cell's z slices in DAPI and channel 3 and click each MIC where "
                                   "it shows (one hidden above or below the MAC in the max projection too). The MIC "
                                   "and mitotic counts follow what you mark.")
        self.slices_btn.clicked.connect(lambda _c=False: self.win.find_mics(self))
        side.addWidget(self.slices_btn)
        self.note = QLineEdit()
        self.note.setToolTip("Anything worth remembering about this cell. Saved in the reviewed tables.")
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
        hover(self)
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
        if field == "note" and value == cur:
            return  # the box was only clicked into
        if field in ("macronuclei", "micronuclei", "mitotic_mics"):
            auto = self.row.get(field)
            if pd.notna(auto) and int(value) == int(float(auto)) and cur == "":
                return  # unchanged from the automatic count
        if field == "outline" and value == "ok":  # OK is for the outline on screen
            if not self.win.outlines_kept(iid):
                return self.refresh()
            row = next((r for r in self.win.cell_rows if r.key == (iid, cell)), None)
            if row is not self:  # outlines were saved just now, so the rows are new ones
                if row is not None and self.win.review.cell(iid, cell).get("outline", "") != "fixed":
                    row.set(field, value)
                return
        self.win.review.set_cell(iid, cell, field, value)
        self.refresh()
        self.win.rows_changed()

    def refresh(self, draw: bool = False):
        iid, cell = self.key
        st = self.win.review.cell(iid, cell)
        _set_checked(self.k_btns, ("keep", "exclude"), st.get("keep", ""))
        self.k_clear.setEnabled(bool(st.get("keep")))
        self.o_ok.setChecked(st.get("outline", "") == "ok")
        self.o_done.setChecked(st.get("outline", "") == "fixed")
        r = self.row
        final, changed, autos = {}, {}, {}
        for sp, field in ((self.macs, "macronuclei"), (self.mics, "micronuclei"), (self.mitotic, "mitotic_mics")):
            auto = r.get(field)
            auto = int(float(auto)) if auto is not None and pd.notna(auto) and str(auto) not in ("", "nan") else 0
            v = st.get(field, "")
            final[field] = int(float(v)) if v != "" and str(v) != "nan" else auto
            changed[field] = final[field] != auto
            autos[field] = auto
            sp.blockSignals(True)
            sp.setValue(final[field])
            sp.blockSignals(False)
        n_eb = int(r.get("ebs_marked", 0) or 0)
        good = self.win.good_in_cell(iid, cell, r.get("ebs_good"))
        big = "font-size:15px; font-weight:bold"
        n_ask = 0
        with contextlib.suppress(Exception):  # MIC-like spots on an EB mark: the reviewer says EB or MIC
            nuc = self.win.image_data(iid).cells()[1]
            if nuc is not None and len(nuc):
                n_ask = int(((nuc["kind"] == "MIC") & ~nuc["counted"].astype(bool) & (nuc["cell"] == cell)
                             & nuc["note"].astype(str).str.contains("EB mark")).sum())
        self.n_ask = n_ask

        def count(label, field, color=""):
            """A count; orange, with the automatic one beside it, when the reviewer changed it."""
            if changed[field]:
                return (f"<span style='{big}; color:{WARN}'>{label} {final[field]}</span>"
                        f" <span style='color:{WARN}'>(found {autos[field]})</span>")
            return f"<span style='{big}{'; color:' + color if color else ''}'>{label} {final[field]}</span>"

        self.counts.setText(
            f"<span style='{big}'>EBs {n_eb}</span>"
            + (f" <span style='color:#aaa'>({int(good)} good)</span>" if pd.notna(good) else "")
            + " &nbsp;·&nbsp; " + count("MAC", "macronuclei")
            + " &nbsp;·&nbsp; " + count("MIC", "micronuclei")
            + " &nbsp;·&nbsp; " + count("mitotic", "mitotic_mics", "#e05050")
            + (f"<br><b style='color:{WARN}'>⚑ No MAC: every cell needs one.</b> Fix the outline, or set MACs to "
               "the number you see." if final["macronuclei"] == 0 else "")
            + (f"<br><b style='color:{WARN}'>⚑ No MIC: every cell has one.</b> It may be on another slice: "
               "<b>Find MICs slice by slice…</b>" if final["micronuclei"] == 0 else "")
            + (f"<br><b style='color:{WARN}'>⚑ EB or MIC?</b> {n_ask} MIC-like spot{'s' if n_ask > 1 else ''} on an EB "
               "mark, not counted as a MIC: look in <b>Find MICs slice by slice…</b>" if n_ask else ""))
        self.slices_btn.setStyleSheet("QPushButton { background-color: #f0a030; color: black; font-weight: bold; }"
                                      if final["micronuclei"] == 0 or n_ask else "")
        self.note.setText(str(st.get("note", "")))
        flag = str(r.get("flag", "") or "")
        flag = "" if flag == "nan" else flag
        self.title.setText(
            f"<b>Cell {cell}</b> · {iid}<br>{float(r['area_um2']):.0f} µm² · EBs marked {int(r['ebs_marked'])}"
            + (f", good {int(good)}" if pd.notna(good) else "")
            + (f" · over a MAC: {int(r['ebs_over_mac'])}" if pd.notna(r.get("ebs_over_mac")) and int(r["ebs_over_mac"]) else "")
            + (f"<br><b style='color:#f0a030'>⚑ {flag}</b>" if flag else "")
            + ("<br><span style='color:#f0a030'>Not a whole cell: left out of EBs per cell (All good excludes it). "
               "Its EBs still count.</span>" if flag.startswith(EDGE_FLAG) else "")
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
        self._seen: set[tuple] = set()  # EBs that were in view with their picture, since the list was read
        self._drawing = self._filled = None
        self._still = QTimer(self)
        self._still.setSingleShot(True)
        self._still.setInterval(250)
        self._still.timeout.connect(self._note_seen)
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
        self.scope = ChoiceBox()
        self.scope.addItem("the review sample", "sample")
        self.scope.addItem("this image", "image")
        self.scope.addItem("images selected in the list", "selected")
        self.scope.addItem("cell model images", "cell_model")
        self.scope.setToolTip("Which images' EBs and cells are listed here.")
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
        # outlines changed in the viewer and not saved: always in sight, whatever tab, page or row is shown
        self.unsaved = QFrame()
        self.unsaved.setStyleSheet("QFrame { background-color: #f0a030; } QLabel { color: black; font-weight: bold; }")
        r = QHBoxLayout(self.unsaved)
        r.setContentsMargins(8, 4, 8, 4)
        self.unsaved_text = QLabel()
        self.unsaved_text.setWordWrap(True)
        r.addWidget(self.unsaved_text, 1)
        self.unsaved_save = QPushButton("Save outlines")
        self.unsaved_save.clicked.connect(lambda _c=False: self.save_unsaved())
        r.addWidget(self.unsaved_save)
        self.unsaved_drop = QPushButton("Undo changes")
        self.unsaved_drop.setToolTip("Put every outline of this image back as it was last saved.")
        self.unsaved_drop.clicked.connect(lambda _c=False: self.drop_unsaved())
        r.addWidget(self.unsaved_drop)
        self.unsaved.hide()
        lay.addWidget(self.unsaved)
        self._watch = QTimer(self)
        self._watch.setInterval(500)
        self._watch.timeout.connect(self.show_unsaved)
        self._watch.start()
        self.channel_box = QGroupBox("Channels shown (tick) and their colours")
        self.channel_row = QGridLayout(self.channel_box)  # 3 channels a line: 6 channels fit a laptop screen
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
            b.setToolTip({"◀ Previous": "The image before this one.", "Next ▶": "The next image. No calls are made."}.get(
                text, "The next EB with no G, B or S yet, on this image or another (after the last image it starts at "
                      "the first again)."))
        b = QPushButton("✓ EBs all good, next image")
        b.setStyleSheet(f"QPushButton {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        b.setToolTip("Every EB of this image you have scrolled to: FIJIDTAcc's call and its selection are right (the MIC check too, "
                     "where it flagged one). Calls you already made are kept. Logged as 'All good'. EBs further down are shown first, then the next image. "
                     "An EB FIJIDTAcc called S (saturated) needs your own G, B or S first.")
        b.clicked.connect(lambda _c=False: self.all_good_ebs())
        self.good_ebs_btn = b
        pager.addWidget(b)
        self.page_label = QLabel()
        pager.addWidget(self.page_label)
        pager.addStretch(1)
        wl.addLayout(pager)
        wl.addLayout(self._keys("EB", (("G", "good"), ("B", "bad"), ("S", "saturated"), ("M", "MIC"), ("N", "not MIC"),
                                       ("O", "selection OK"), ("↑ ↓", "EB above / below"))))
        r = QHBoxLayout()
        lab = _key_label(EB_KEY)
        self._key_labels.append((lab, EB_KEYS))
        r.addWidget(lab, 1)
        b = QPushButton("Markers…")
        b.setToolTip("Change the colour, shape and size of every marker and outline.")
        b.clicked.connect(lambda _c=False: self.edit_markers())
        r.addWidget(b)
        wl.addLayout(r)
        self.eb_area = QScrollArea()
        self.eb_area.setWidgetResizable(True)
        self.eb_area.verticalScrollBar().valueChanged.connect(self._draw_visible)
        wl.addWidget(self.eb_area, 1)
        self.tabs.addTab(w, "EBs")
        # cells
        w = QWidget()
        wl = QVBoxLayout(w)
        pager = QHBoxLayout()
        for text, d in (("◀ Previous", -1), ("Next ▶", 1)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, d=d: self.turn_cells(d))
            b.setToolTip("The image before this one." if d < 0 else "The next image. No calls are made.")
            pager.addWidget(b)
        b = QPushButton("✓ Cells all good, next image")
        b.setStyleSheet(f"QPushButton {{ background-color: {GOOD}; color: black; font-weight: bold; }}")
        b.setToolTip("Every cell of this image without a flag: keep it, outline OK. Cells touching the image edge: "
                     "exclude them (not whole cells; their EBs still count). Other flagged cells (orange) are left "
                     "for you. Calls you already made are kept. Logged as 'All good'. Then the next image. Cells only: "
                     "it says so if EBs of this image have no call yet.")
        b.clicked.connect(lambda _c=False: self.all_good_cells())
        self.good_cells_btn = b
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
        wl.addLayout(self._keys("cell", (("↑ ↓", "cell above / below"), ("D", "drag points"), ("I", "add a point"),
                                         ("X", "remove a point")), " (D, I and X once Drag points… is on)"))
        pager = QHBoxLayout()
        lab = _key_label(CELL_KEY)
        self._key_labels.append((lab, CELL_KEYS))
        pager.addWidget(lab, 1)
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
                        ("S", lambda: self._key("quality", "S")),
                        ("M", lambda: self._key("mic", "MIC")), ("N", lambda: self._key("mic", "not MIC")),
                        ("O", lambda: self._key("selection", "ok")), ("D", lambda: self._point_key("direct")),
                        ("I", lambda: self._point_key("vertex_insert")),
                        ("X", lambda: self._point_key("vertex_remove")), ("Down", lambda: self._arrow(1)),
                        ("Up", lambda: self._arrow(-1))):
            sc = QShortcut(QKeySequence(key), self)
            sc.setAutoRepeat(key in ("Down", "Up"))  # a key held down makes one call, not one per EB
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)
        hover(self)
        self.reload()

    def _keys(self, what: str, keys, after: str = "") -> QHBoxLayout:
        """The key: what each shortcut does, then buttons for the arrows (the other shortcuts' buttons are in each
        row, with their letter)."""
        r = QHBoxLayout()
        lab = QLabel("<b>Keys</b> &nbsp;" + " &nbsp; ".join(
            f"<span style='background-color:#e8e8e8; color:black; font-weight:bold'>&nbsp;{k}&nbsp;</span>&nbsp;"
            f"{t.replace(' ', '&nbsp;')}" for k, t in keys) + after)
        lab.setTextFormat(Qt.RichText)
        lab.setWordWrap(True)
        r.addWidget(lab, 1)
        for text, d, name in (("▲ (↑)", -1, "above"), ("▼ (↓)", 1, "below")):
            b = QPushButton(text)
            b.setToolTip(f"Key {text[3]}. Go to the {what} {name}.")
            b.clicked.connect(lambda _c=False, d=d: self._arrow(d))
            r.addWidget(b)
        return r

    def _point_key(self, mode: str):
        """D / I / X here do the same as in the viewer, while a cell's points are up."""
        if self.tabs.currentIndex() == 1:
            outline.set_mode(self.main, mode)

    def showEvent(self, ev):
        super().showEvent(ev)
        _fit_rows(self.rows, self.eb_area)
        _fit_rows(self.cell_rows, self.cell_area)
        QTimer.singleShot(0, self._draw_visible)  # once the new size is in place

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        _fit_rows(self.rows, self.eb_area)
        _fit_rows(self.cell_rows, self.cell_area)
        QTimer.singleShot(0, self._draw_visible)  # once the new size is in place

    def closeEvent(self, ev):  # noqa: N802 - Qt name
        if not self.main.keep_outlines():
            return ev.ignore()
        super().closeEvent(ev)

    # -------------------------------------------------------------- outlines not saved yet
    def show_unsaved(self):
        """The orange bar: shown as long as the viewer has outline changes that are not on disk."""
        if not self.isVisible():
            return
        on = self.main.outlines_changed()
        if on:
            self.unsaved_text.setText(f"Cell outlines changed on {self.main.path.name} and NOT saved yet.")
        self.unsaved.setVisible(on)

    def save_unsaved(self):
        name = self.main.path.name
        self.main.save_cells()
        self.show_unsaved()
        if not self.main.outlines_changed():
            self.status.setText(f"Outlines of {name} saved and recounted.")

    def drop_unsaved(self):
        self.main.drop_outlines()
        self._outline_buttons()
        self.show_unsaved()
        self.status.setText("Outlines put back as they were last saved.")

    def outlines_kept(self, iid: str) -> bool:
        """Before outlines of image ``iid`` are called right: changes on screen are saved (or dropped) first."""
        main = self.main
        if main.path is None or main.ws.image_id(main.path) != iid or main.keep_outlines():
            return True
        self.status.setText("Still on the outlines that are not saved.")
        return False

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
                # an open Fix or slice window still reads its image
                used = [w.data for w in self.findChildren((SelectionDialog, CellSlicesDialog)) if w.isVisible()]
                old = next((k for k, d in self._data.items() if not any(d is u for u in used)), None)
                if old is not None:
                    self._data.pop(old).close()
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

    def fixed(self, row: pd.Series):
        """(row moved to where the reviewer put the selection, its fixed mask or None, the DAPI stack to cut
        from, FIJIDTAcc's saved crop or None) for one EB row."""
        d = self.image_data(str(row["image_id"]))
        iid, mark, data = str(row["image_id"]), int(row["Mark"]), str(row.get("data", "raw"))
        raw = data == "raw"  # saved EB stacks are of the raw image
        st = self.review.eb(iid, mark, data)
        from ..review import moved_row, reselect

        r = moved_row(row, st) if st.get("selection") in ("threshold", "redrawn") else row
        crop = d.crop(r) if raw else None  # None once moved: the saved crop is of FIJIDTAcc's selection
        dapi = d.for_row(r, d.dapi_channel) if raw else d.dapi
        mask = None
        if st.get("selection") == "redrawn":
            got = self.review.load_selection(iid, mark, data)
            mask = got[0] if got else None
        elif st.get("selection") == "threshold" and st.get("threshold", "") != "":
            mask = reselect(dapi, r, d.pixel_um, float(st["threshold"]), self.cfg, d.z_um)[0]
        return r, mask, dapi, crop

    def selection_check(self, row: pd.Series) -> str:
        """What looks wrong with this EB's (fixed) selection, as one line; "" = looks fine (:func:`ebmn.review.selection_check`)."""
        from ..review import check_text, other_selections, selection_check

        iid = str(row["image_id"])
        d = self.image_data(iid)
        try:
            r, mask, dapi, _ = self.fixed(row)
            near = []
            if pd.isna(row.get("duplicate_of", pd.NA)):  # an exact duplicate has its own line
                near = other_selections(self.review, row, self.review._image_results(iid, str(row.get("data", "raw"))),
                                        self.fixed, d.pixel_um, self.cfg, d.z_um)
            return check_text(selection_check(dapi, r, d.pixel_um, self.cfg, d.z_um, mask=mask, others=near))
        except Exception:  # noqa: BLE001 - a check must never stop the review
            return ""

    def strip(self, row: pd.Series, mask=None, checks: bool = True, at: pd.Series | None = None):
        """One EB's review picture. ``mask`` (with ``at``, the row moved to where it was drawn): a selection
        being fixed, instead of the saved one."""
        from ..review_pictures import eb_strip

        d = self.image_data(str(row["image_id"]))
        mark, data = int(row["Mark"]), str(row.get("data", "raw"))
        raw = data == "raw"
        if mask is None:
            row, mask, dapi, crop = self.fixed(row)
        else:
            row = at if at is not None else row
            crop = d.crop(row) if raw else None
            dapi = d.for_row(row, d.dapi_channel) if raw else d.dapi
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

    def _build_channels(self, per_line: int = CHANNELS_PER_LINE):
        """A tick box and a colour per channel, ``per_line`` channels a line; fewer a line when long channel names
        would make the window wider than the screen (Patrick's 6 named channels pushed it past 1536 px)."""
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
            box.setToolTip("DAPI is always shown." if c == d.dapi_channel else "Show this channel in the pictures below.")
            col = ChoiceBox()
            col.setToolTip("Colour of this channel in the pictures. Only for looking.")
            for name in COLORS:
                col.addItem(name)
            cur = self.color(c)
            if col.findText(cur) < 0:
                col.addItem(cur)
            col.setCurrentText(cur)
            col.currentTextChanged.connect(lambda _t: self._channels_changed())
            k = c - 1
            self.channel_row.addWidget(box, k // per_line, 2 * (k % per_line))
            self.channel_row.addWidget(col, k // per_line, 2 * (k % per_line) + 1)
            self._channel_widgets[c] = (box, col)
        for j in range(2 * CHANNELS_PER_LINE + 1):
            self.channel_row.setColumnStretch(j, 1 if j == 2 * per_line else 0)
        if per_line > 1 and self._channels_width(per_line) > 0.6 * self._screen_width():
            self._build_channels(per_line - 1)

    def _channels_width(self, per_line: int) -> int:
        """Width of the widest line of channel boxes (each tick box + colour, styled)."""
        widths = []
        for box, col in self._channel_widgets.values():
            box.ensurePolished()
            col.ensurePolished()
            widths.append(box.sizeHint().width() + col.sizeHint().width() + 2 * self.channel_row.horizontalSpacing())
        return max((sum(widths[i:i + per_line]) for i in range(0, len(widths), per_line)), default=0) + 24

    def _screen_width(self) -> int:
        scr = self.screen() or QApplication.primaryScreen()
        return scr.availableGeometry().width() if scr is not None else 1536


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
    def reload(self, keep_place: bool = False):
        """Read everything again. ``keep_place``: stay at the image and EB on screen (something was measured or
        saved in the main panel)."""
        if keep_place and getattr(self, "_quiet", False):
            return  # the caller reloads itself
        at = self._place() if keep_place else None
        for d in self._data.values():
            d.cells_changed()
            d.reload_saved()
        self.review = Review(self.main.ws, self.reviewer.text() if hasattr(self, "reviewer") else None)
        scope = self.scope_ids()
        if scope == "sample" and self.review.sample().empty:
            self.queue = pd.DataFrame()
            self.cells = pd.DataFrame()
            if self.tabs.currentIndex() == 1:
                self._fill_cells()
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
        self._seen = set()
        if at is not None:
            self._go_to_place(at)
        self._fill_rows()
        self.rows_changed()
        if self.tabs.currentIndex() == 1:
            self.show_cells()

    def _place(self) -> tuple[str, int] | None:
        pages = self._pages()
        if not pages or self.page >= len(pages):
            return None
        iid, idx = pages[self.page]
        return iid, int(self.queue.iloc[idx[min(self.current, len(idx) - 1)]]["Mark"])

    def _go_to_place(self, at: tuple[str, int]):
        for p, (iid, idx) in enumerate(self._pages()):
            if iid != at[0]:
                continue
            marks = [int(m) for m in self.queue.iloc[idx]["Mark"]]
            if at[1] in marks:
                self.page, self.current = p, marks.index(at[1])
                return
            if self._pages()[self.page][0] != iid:
                self.page = p  # that EB is gone: its image

    # -------------------------------------------------------------- EBs, one image per page
    def _pages(self) -> list[tuple[str, list[int]]]:
        """(image id, queue rows) per page: all of an image's EBs together, images in review order."""
        if not len(self.queue):
            return []
        if getattr(self, "_pages_of", None) is not None and self._pages_of[0] is self.queue:
            return self._pages_of[1]
        by: dict[str, list[int]] = {}
        for i, iid in enumerate(self.queue["image_id"].astype(str)):
            by.setdefault(iid, []).append(i)
        pages = list(by.items())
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
        hover(w)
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
                                "mark": t["Mark"].astype(int), "quality": q,
                                "slice": pd.to_numeric(t["Final Slice"] if "Final Slice" in t else t.get("Slice"), errors="coerce")})
            ebs["mitotic"] = self._mitotic(iid, ebs)
            title = (f"{len(t)} EBs: {int((q == 'G').sum())} G, {int((q == 'B').sum())} B"
                     + (f", {int((q == 'S').sum())} S" if (q == "S").any() else "")
                     + (f" ({int(t['reviewed'].sum())} reviewed)" if t["reviewed"].any() else ""))
        else:
            mf = folder / "marks.csv"
            if mf.exists():
                m = pd.read_csv(mf)
                ebs = pd.DataFrame({"x": m["x"], "y": m["y"], "mark": range(1, len(m) + 1)})
                if "slice" in m:
                    ebs["slice"] = pd.to_numeric(m["slice"], errors="coerce")
                title = f"{len(m)} EBs marked, not measured yet"
        labels, nuc, _ = d.cells()
        if labels is not None:
            cq = self.review.cells_queue([iid])
            kept = cq[cq["counted"].astype(bool)] if len(cq) else cq
            good = pd.Series([self.good_in_cell(iid, c, g) for c, g in
                              zip(kept["cell"], kept.get("ebs_good", pd.Series(np.nan, index=kept.index)))]
                             if len(kept) else [], dtype=float)
            title += f" · {int(labels.max())} cells ({len(kept)} counted)"
            if len(kept) and good.notna().any():
                title += f" · {good.mean():.2f} good EBs per cell"
        return overview(d.projection, d.pixel_um, ebs, labels, nuc, d.mac(self.main._cells_cfg()), width=620,
                        dapi_color=self.color(d.dapi_channel), style=self.style(), title=title,
                        n_slices=d.dapi.shape[0])

    @loading.while_("Drawing the EBs…")
    def _fill_rows(self, show: bool = False):
        """The page's image: its overview and a row per EB. Pictures are drawn as rows come into view, the rest
        when the app is idle. ``show``: scroll to the current EB (else the same image stays where it was, and
        another one starts at its overview)."""
        bar = self.eb_area.verticalScrollBar()
        was = (getattr(self, "_filled", None), bar.value())
        box = QWidget()
        bl = QVBoxLayout(box)
        self.rows = []
        self._drawing = object()  # stops the drawing of the page before
        pages = self._pages()
        self.page = min(self.page, max(len(pages) - 1, 0))
        self._filled = pages[self.page][0] if pages else None
        if pages:
            iid, idx = pages[self.page]
            with contextlib.suppress(Exception):  # shown as it is
                self._ensure_whole(iid)
            stratum = str(self.queue.iloc[idx[0]].get("stratum", ""))
            bl.addWidget(self._image_header(iid, f"· {stratum} · {len(idx)} EB{'s' if len(idx) != 1 else ''}"))
            for i in idx:
                r = EBRow(self, self.queue.iloc[i])
                bl.addWidget(r)
                self.rows.append(r)
            self.page_label.setText(f"Image {self.page + 1} of {len(pages)} · all {len(idx)} EBs of this image · "
                                    f"{len(self.queue)} EBs in all")
        else:
            self.page_label.setText("No EBs to review here.")
        bl.addStretch(1)
        self.eb_area.setWidget(box)
        _fit_rows(self.rows, self.eb_area)
        self.current = min(self.current, max(len(self.rows) - 1, 0))
        for k, r in enumerate(self.rows):
            r.set_current(k == self.current)
        self._focus_eb()
        self._lay_out_rows()
        if show:
            self._scroll_to(self.current)
        else:
            bar.setValue(was[1] if was[0] == self._filled else 0)
        self._draw_visible()
        self._draw_rest()
        if pages:
            self._preload(pages[self.page + 1][0] if self.page + 1 < len(pages) else None)

    # -------------------------------------------------------------- pictures drawn as they come into view
    def _lay_out_rows(self):
        """Give the rows their places now (Qt would do it later), so scrolling to one goes to the right place."""
        box, area = self.eb_area.widget(), self.eb_area.viewport()
        if box is None:
            return
        box.layout().activate()
        w = max(area.width(), box.minimumSizeHint().width())
        box.resize(w, max(box.sizeHint().height(), area.height()))
        self.eb_area.verticalScrollBar().setRange(0, max(box.height() - area.height(), 0))

    def _scroll_to(self, k: int):
        """EB row ``k`` in view, drawn."""
        if not 0 <= k < len(self.rows):
            return
        self.rows[k].draw()
        self._lay_out_rows()
        self.eb_area.ensureWidgetVisible(self.rows[k], 0, 20)
        self.eb_area.horizontalScrollBar().setValue(0)  # a wide row must not scroll its pictures out of view

    def _in_view(self, row: EBRow) -> float:
        """How much of the row is in view (0 to 1; a row taller than the window: of the window)."""
        if not self.eb_area.isVisible():
            return 0.0
        top = self.eb_area.verticalScrollBar().value()
        h = self.eb_area.viewport().height()
        shown = min(row.y() + row.height(), top + h) - max(row.y(), top)
        return max(shown, 0) / max(min(row.height(), h), 1)

    def _draw_visible(self, *_):
        """Draw the rows in view; once scrolling has stopped they count as seen."""
        for _k in range(4):  # drawing can make a row higher and move the next ones
            todo = [r for r in self.rows if not r.drawn and self._in_view(r) > 0]
            if not todo:
                break
            for r in todo:
                r.draw()
            self._lay_out_rows()
        self._still.start()

    def _note_seen(self):
        """Rows mostly in view, with their picture, were looked at: 'All good' may confirm them."""
        self._seen |= {r.key for r in self.rows if r.drawn and not r.failed and self._in_view(r) >= 0.6}

    def _draw_rest(self):
        """The rows not in view yet, one at a time when the app is idle, so scrolling finds them ready."""
        token = self._drawing

        def run():
            if self._drawing is not token:  # another page
                return
            r = next((r for r in self.rows if not r.drawn), None)
            if r is None:
                return
            if self.eb_area.isVisible() and not loading.busy():
                bar = self.eb_area.verticalScrollBar()
                above = r.y() < bar.value()
                h = r.height()
                r.draw()
                self._lay_out_rows()
                if above:  # what is on screen stays where it is
                    bar.setValue(bar.value() + r.height() - h)
            QTimer.singleShot(40, run)

        QTimer.singleShot(250, run)

    def _focus_eb(self):
        """The other tab opens where this one is: the current EB (after Next, All good, paging, a click)."""
        if self.rows and self.current < len(self.rows):
            r = self.rows[self.current]
            iid, mark, _ = r.key
            self.focus = {"image": iid, "cell": r.cell, "mark": mark, "from": "eb"}

    def turn(self, d: int, last: bool = False):
        """The next or previous image, from its overview (``last``: at its last EB, coming up from below)."""
        pages = max(len(self._pages()), 1)
        new = min(max(self.page + d, 0), pages - 1)
        if new != self.page:
            self.page = new
            self.current = 10**6 if last else 0
            self._fill_rows(show=last)

    def move(self, d: int):
        if not self.rows:
            return
        k = self.current + d
        if k >= len(self.rows):
            return self.turn(1)
        if k < 0:
            return self.turn(-1, last=True)
        self.rows[self.current].set_current(False)
        self.current = k
        self.rows[k].set_current(True)
        self._focus_eb()
        self._scroll_to(k)

    def next_in_page(self):
        """After a G or B: the EB below. At the last one of the page it stays, so the next image never opens by
        itself."""
        if self.current + 1 < len(self.rows):
            return self.move(1)
        self.status.setText("Last EB of this image: 'Next ▶' goes on. " + self.quick_status())

    def _arrow(self, d: int):
        """↑ / ↓: the EB, or on the Cells tab the cell, above or below."""
        if self.tabs.currentIndex() == 0:
            return self.move(d)
        if not self.cell_rows:
            return
        f = self.focus
        keys = [r.key for r in self.cell_rows]
        at = (f.get("image"), f.get("cell"))
        k = keys.index(at) + d if at in keys else 0
        if 0 <= k < len(keys):
            self.select_cell(self.cell_rows[k])
            self.cell_area.ensureWidgetVisible(self.cell_rows[k])
            self.cell_area.horizontalScrollBar().setValue(0)

    def confirm_duplicate(self, mark: int, first: int) -> bool:
        from qtpy.QtWidgets import QMessageBox

        return QMessageBox.question(
            self, "The same EB twice", f"EB {mark} is the same EB as EB {first}, marked twice. Calling it G too counts "
            "this EB twice. Call it G anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def save_fix(self, ebrow: EBRow, how: str, **values):
        """Save a fixed selection from the Fix window, also when its row is no longer on screen."""
        iid, mark, data = ebrow.key
        self.review.set_eb(iid, mark, "selection", how, data=data, row=ebrow.row, **values)
        for r in self.rows:
            if r.key == ebrow.key:
                r.refresh(draw=True)
        self.rows_changed()

    def good_in_cell(self, iid: str, cell: int, saved=np.nan):
        """Good EBs in a cell by the reviewed calls (``saved``: FIJIDTAcc's count, if they can't be counted)."""
        try:
            d = self.image_data(iid)
            if d.good_cache is None:
                labels = d.cells()[0]
                n = self.review.good_per_cell(iid, labels) if labels is not None else None
                d.good_cache = n if n is not None else {}
            return int(d.good_cache[int(cell)]) if len(d.good_cache) > int(cell) else saved
        except Exception:  # noqa: BLE001 - an unreadable image: what was saved
            return saved

    def open_in_viewer(self, d: ImageData) -> bool:
        """This image in the main viewer. False: the user went back to outlines not saved yet."""
        main = self.main
        if main.path is not None and Path(main.path).resolve() == Path(d.path).resolve():
            return True
        if not main.keep_outlines():
            self.status.setText("Still on the outlines that are not saved.")
            return False
        main.load(d.path)
        return True

    def _in_viewer(self, d: ImageData) -> bool:
        return self.main.path is not None and Path(self.main.path).resolve() == Path(d.path).resolve()

    def next_open(self):
        """The next EB with no call, on this image or a later one, then from the first image again."""
        todo = self.open_ebs()
        if not todo:
            return self.status.setText("Every EB in this list has a call. " + self.quick_status())
        order = [i for _, idx in self._pages() for i in idx]
        at = {i: k for k, i in enumerate(order)}
        idx = self._pages()[self.page][1]
        here = at[idx[min(self.current, len(idx) - 1)]]
        i = min(todo, key=lambda i: (at[i] <= here, at[i]))  # after this one first, this one itself last
        around = at[i] <= here
        self._show_eb(i)
        iid, mark, _ = self._eb_key(i)
        self.status.setText(f"EB {mark} of {iid} has no call yet ({len(todo)} left in this list)."
                            + (" It is the only one left." if len(todo) == 1 else
                               " Back at the first ones: none left further on." if around else ""))

    def _show_eb(self, i: int):
        """The EBs tab at queue row ``i``, scrolled to it."""
        for p, (_, idx) in enumerate(self._pages()):
            if i in idx:
                self.current = idx.index(i)
                if p == self.page and len(self.rows) == len(idx) and self._filled == self._pages()[p][0]:
                    for k, r in enumerate(self.rows):  # already on screen: only move
                        r.set_current(k == self.current)
                    self._focus_eb()
                    self._scroll_to(self.current)
                else:
                    self.page = p
                    self._fill_rows(show=True)
                return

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
            d.good_cache = None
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
            if (m["q"] == "S").any():
                parts.append(f"{int((m['q'] == 'S').sum())} saturated (S).")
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
        self.main.ws.save_cells(d.path, tifffile.imread(cf), d.pixel_um, None, d.projection, self.main._cells_cfg(),
                                relabel=False, follow=False)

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
                                collect=False, relabel=False, follow=False)  # save_cells fills the holes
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
        self._outline_buttons()

    # -------------------------------------------------------------- the two tabs follow each other
    def _tab_changed(self, i: int):
        QTimer.singleShot(0, self._draw_visible)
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
        self._fill_rows(show=True)
        page_idx = pages[self.page][1]
        for k, r in enumerate(self.rows):
            r.set_current(k == self.current, linked=page_idx[k] in hits)

    # -------------------------------------------------------------- All good
    def all_good_ebs(self):
        """Confirm the EBs of this image that were in view, then the next image. EBs further down that were not
        looked at yet, and those that need the reviewer's own call (S), are shown first."""
        pages = self._pages()
        if not pages:
            return
        idx = pages[self.page][1]
        self._note_seen()  # what is on screen now
        n = self.review.accept_ebs(self.queue.iloc[[i for i in idx if self._eb_key(i) in self._seen]])
        for r in self.rows:
            r.refresh()
        self.rows_changed()
        msg = f"All good: {n} EB(s) confirmed."
        left = self.open_ebs(idx)
        failed = {r.key for r in self.rows if r.failed}
        below = [i for i in left if self._eb_key(i) not in self._seen and self._eb_key(i) not in failed]
        own = [i for i in left if i not in below]
        _pause(self.good_ebs_btn)
        if own:  # stay: these need the reviewer's own G, B or S, then this button goes on
            self._mark_open(own)
            return self.status.setText(
                f"{msg} {self._name_open(own)} left for you: 'All good' only confirms a G or B from FIJIDTAcc "
                "(S = saturated) with its picture. Press G, B or S for the orange one(s), then this button again."
                + (f" {len(below)} more EB(s) not looked at yet." if below else ""))
        if below:
            self._mark_open(below[:1], top=True)
            return self.status.setText(f"{msg} {len(below)} more of this image not looked at yet: {self._name_open(below)}. "
                                       "Here they are; press 'All good' again when they are right.")
        if self.page < len(pages) - 1:
            self.turn(1)
        elif self.open_ebs():
            msg += f" Last image, but {len(self.open_ebs())} EB(s) before it have no call yet: press 'Next not reviewed'."
        self.status.setText(msg + " " + self.quick_status())

    # -------------------------------------------------------------- EBs with no call yet
    def _eb_key(self, i: int) -> tuple[str, int, str]:
        r = self.queue.iloc[i]
        return str(r["image_id"]), int(r["Mark"]), str(r.get("data", "raw"))

    def open_ebs(self, idx=None, image: str | None = None) -> list[int]:
        """Queue rows (of ``idx``, or of ``image``, or all) that the reviewer has not called G, B or S."""
        if not len(self.queue):
            return []
        if idx is None:
            ids = self.queue["image_id"].astype(str)
            idx = [i for i, iid in enumerate(ids) if image is None or iid == image]
        self.review._sync()
        r = self.review.ebs
        r = r[r["quality"].isin(QUALITY)]
        called = set(zip(r["image_id"].astype(str), pd.to_numeric(r["mark"], errors="coerce"), r["data"].astype(str)))
        return [i for i in idx if self._eb_key(i) not in called]

    def _name_open(self, rows: list[int]) -> str:
        """'EB 6 (S), EB 8' for these queue rows."""
        def call(i):
            q = str(self.queue.iloc[i].get("Quality", ""))
            return " (S)" if q == "S" else ""

        names = [f"EB {self._eb_key(i)[1]}{call(i)}" for i in rows]
        return ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")

    def _mark_open(self, rows: list[int], top: bool = False):
        """The first of these EBs is current and in view (``top``: at the top, so the ones below it show too),
        the others get an orange frame."""
        keys = {self._eb_key(i) for i in rows}
        todo = [r for r in self.rows if r.key in keys]
        if todo:
            self.select_eb(todo[0])
            self._scroll_to(self.current)
            if top:
                self.eb_area.verticalScrollBar().setValue(max(todo[0].y() - 6, 0))
                self._draw_visible()
        for r in todo[1:]:
            r.setStyleSheet("EBRow { border: 3px solid #f0a030; }")

    def ask_open_ebs(self, iid: str, rows: list[int]) -> str:
        """The cells of ``iid`` are done but some of its EBs are not: ``ebs`` (go to them), ``next`` or ``stay``."""
        from qtpy.QtWidgets import QMessageBox

        box = QMessageBox(QMessageBox.Warning, "EBs without a call",
                          f"{len(rows)} EB(s) of {iid} have no G, B or S yet: {self._name_open(rows)}.", parent=self)
        box.setInformativeText("The cells are saved. 'All good' here is for cells only. The EBs have their own "
                               "'All good' on the EBs tab.")
        ebs = box.addButton("Go to these EBs", QMessageBox.AcceptRole)
        on = box.addButton("Next image anyway", QMessageBox.DestructiveRole)
        box.addButton("Stay here", QMessageBox.RejectRole)
        box.setDefaultButton(ebs)
        (box.exec_ if hasattr(box, "exec_") else box.exec)()
        return {ebs: "ebs", on: "next"}.get(box.clickedButton(), "stay")

    def go_to_open(self, i: int):
        """EBs tab at queue row ``i``."""
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(0)
        self.tabs.blockSignals(False)
        self._show_eb(i)
        self._mark_open(self.open_ebs(self._pages()[self.page][1]))

    def all_good_cells(self):
        images = list(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else []
        if not images:
            return
        iid = images[self.cell_page]
        if not self.outlines_kept(iid):
            return
        n, left = self.review.accept_cells(self.cells[self.cells["image_id"].astype(str) == iid])
        for r in self.cell_rows:
            r.refresh()
        msg = f"All good: {n} cell(s) of {iid} kept." + (f" {left} flagged cell(s) left for you." if left else "")
        if left:  # stay: the flagged cells need a decision (keep or exclude), then this button goes on
            todo = [r for r in self.cell_rows
                    if (str(r.row.get("flag", "") or "") not in ("", "nan") or 0 in (r.macs.value(), r.mics.value()))
                    and not self.review.cell(*r.key).get("keep")]
            if todo:
                self.select_cell(todo[0])
            for r in todo[1:]:
                r.setStyleSheet("CellRow { border: 3px solid #f0a030; }")
            if todo:
                self.cell_area.ensureWidgetVisible(todo[0])
                self.cell_area.horizontalScrollBar().setValue(0)
            self.status.setText(msg + " Still on this image: decide Keep or Exclude for the orange one(s) "
                                "(⚑ 2+ MACs, size, no MAC or MIC), then press this button again.")
            return
        rows = self.open_ebs(image=iid)
        what = self.ask_open_ebs(iid, rows) if rows else "next"
        if what == "ebs":
            self.go_to_open(rows[0])
            return self.status.setText(f"{msg} Now its EBs: {self._name_open(rows)} without a G, B or S.")
        if what == "stay":
            return self.status.setText(f"{msg} Still on this image: {len(rows)} EB(s) have no G, B or S yet.")
        self.turn_cells(1)
        _pause(self.good_cells_btn)
        self.status.setText(msg + " " + self.quick_status())

    def _tick_finished(self, on: bool):
        self.finished.blockSignals(True)
        self.finished.setChecked(on)
        self.finished.blockSignals(False)

    def set_finished(self, on: bool):
        """The image on this page is (not) ready for the cell model's training set; logged like every review."""
        images = list(dict.fromkeys(self.cells["image_id"].astype(str))) if len(self.cells) else []
        if not images:
            return
        iid = images[self.cell_page]
        if on and not self.outlines_kept(iid):
            return self._tick_finished(False)
        self._tick_finished(on)  # saving outlines just now drew the page again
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
        if what != "polygon" and self._in_viewer(d):  # outline changes in the viewer that are not saved yet
            if not self.main.keep_outlines():
                return self.status.setText("Still on the outlines that are not saved.")
            d.cells_changed()
        labels = d.cells()[0]
        if labels is None:
            return self.status.setText("This image has no saved cells.")
        if not (labels == cell).any():
            return self.status.setText(f"Cell {cell} is gone.")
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
            if pts is None and outline.cell(self.main) == cell and self._in_viewer(d):
                pts = outline.points(self.main)
                outline.stop(self.main)
            if pts is None:
                return self.status.setText("Move the points (Drag points…) or draw the outline (Redraw…) first.")
            self._outline_buttons()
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
        try:
            self.main.ws.save_cells(d.path, out, d.pixel_um, marks, d.projection, cfg, relabel=False, follow=False)
        except OSError as e:
            if self._in_viewer(d) and self.main._layer("Cells") is not None:
                self.main._layer("Cells").data = out.astype(np.int32)  # the new outline stays, to save again
            self.show_unsaved()
            self.status.setText(f"Cell {cell}: NOT saved ({e}).")
            return self.main.outlines_failed(e)
        verb = {"grow": "grown", "shrink": "shrunk", "merge": "merged", "delete": "deleted", "split": "split",
                "polygon": "redrawn"}[what]
        self.review.cell_edited(iid, cell, verb, other=other, new=new)
        d.cells_changed()
        self._cells_saved(iid, d, cell)
        self.status.setText(f"Cell {cell} {verb}" + (f" ({how}; the other half is cell {new})" if new else "")
                            + (f" with cell {other}" if what == "merge" else "") + ". Saved and recounted.")

    def _cells_saved(self, iid: str, d: "ImageData", cell: int | None = None):
        """After an outline edit: cell rows, the EBs' cells and the open viewer follow. The list stays where it
        was, with ``cell``'s row under the pointer."""
        bar = self.cell_area.verticalScrollBar()
        was = bar.value()
        offset = next((r.y() - was for r in self.cell_rows if r.key == (iid, cell)), None)
        self.cells = self.review.cells_queue(self.cell_image_ids())
        self._fill_cells()
        box = self.cell_area.widget()
        box.layout().activate()
        box.resize(max(box.width(), box.minimumSizeHint().width()), max(box.sizeHint().height(), self.cell_area.viewport().height()))
        row = next((r for r in self.cell_rows if r.key == (iid, cell)), None)
        to = row.y() - offset if row is not None and offset is not None else was
        bar.setRange(0, max(box.height() - self.cell_area.viewport().height(), 0))
        bar.setValue(to)
        if row is not None:
            self.select_cell(row)
        self._requeue_cells(iid)
        main = self.main
        if main.path is not None and Path(main.path).resolve() == Path(d.path).resolve() and main._layer("Cells") is not None:
            main.cells_now_saved(d.cells()[0])
            main._update_cell_counts()

    def _outline_buttons(self):
        """'Save outline' and 'Cancel' on the cell whose outline is open in the viewer (also after paging away
        and back)."""
        main = self.main
        cell = outline.cell(main)
        if cell is None and DRAW_LAYER in main.viewer.layers:
            cell = main.viewer.layers[DRAW_LAYER].metadata.get("ebmn_cell")
        iid = main.ws.image_id(main.path) if main.path is not None and cell else None
        for r in self.cell_rows:
            on = r.key == (iid, cell)
            r.use_drawn.setEnabled(on)
            r.cancel_drawn.setEnabled(on)
            r.point_tools.show_tools(main._layer(outline.POINTS_LAYER) if on else None)

    def _start_points(self, row: CellRow):
        """The cell's outline as points in the viewer; dragging them reshapes the cell ('Save outline' keeps it)."""
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if not self.open_in_viewer(d):
            return
        if DRAW_LAYER in main.viewer.layers:
            main.viewer.layers.remove(DRAW_LAYER)
        outline.stop(main, undo=True)
        cell = int(row.row["cell"])
        if outline.start(main, cell) is None:
            return self.status.setText(f"Cell {cell} is not on the 'Cells' layer of this image.")
        _, py, px = main._scale()
        main.viewer.camera.center = (main.viewer.camera.center[0], (float(row.row["y"]) - 0.5) * py,
                                     (float(row.row["x"]) - 0.5) * px)
        self._outline_buttons()
        self.status.setText(f"Cell {cell}: {outline.HELP} Then 'Save outline' (or Cancel).")

    def cancel_outline(self):
        if DRAW_LAYER in self.main.viewer.layers:
            self.main.viewer.layers.remove(DRAW_LAYER)
        outline.stop(self.main, undo=True)
        self._outline_buttons()
        self.status.setText("Outline left as it was.")

    def _start_drawing(self, row: "CellRow"):
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if not self.open_in_viewer(d):
            return
        if DRAW_LAYER in main.viewer.layers:
            main.viewer.layers.remove(DRAW_LAYER)
        outline.stop(main, undo=True)
        layer = main.viewer.add_shapes(name=DRAW_LAYER, scale=main._scale()[1:], edge_color="yellow",
                                       face_color="transparent", edge_width=0.4, blending=outline.ON_TOP)
        layer.metadata["ebmn_cell"] = int(row.row["cell"])
        layer.mode = "add_polygon"
        main.viewer.layers.selection.active = layer
        _, py, px = main._scale()
        main.viewer.camera.center = (main.viewer.camera.center[0], (float(row.row["y"]) - 0.5) * py,
                                     (float(row.row["x"]) - 0.5) * px)
        self._outline_buttons()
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
                         extra=extra, dapi_color=self.color(d.dapi_channel), style=self.style(),
                         mic=d.fijidta_outlines("mics"))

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

    def find_mics(self, row: CellRow):
        """Mark this cell's MICs slice by slice (:class:`CellSlicesDialog`)."""
        dlg = CellSlicesDialog(self, row)
        dlg.setModal(False)
        dlg.show()
        self._dialog = dlg
        return dlg

    def fix_cell(self, row: CellRow):
        """Open the image with its cells, select the cell's number for painting and centre on it."""
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if not self.open_in_viewer(d):
            return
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
        if not self.open_in_viewer(d):
            return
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

        t = self.review._image_results(iid)
        by_mark = {int(m): t.iloc[k] for k, m in enumerate(t["Mark"])} if len(t) else {}
        for mark in range(before + 1, n + 1):
            self.review.set_eb(iid, mark, "note", "added in review", row=by_mark.get(mark))
        if self.main._layer(CELLS) is not None:
            self._quiet = True
            try:
                self.main.save_cells()  # recount EBs per cell with the new marks and results
            finally:
                self._quiet = False
        old = self._data.pop(iid, None)
        if old is not None:
            old.close()
        self._added_from.pop(iid, None)
        self.reload(keep_place=True)
        self.show_cells()
        self.status.setText(f"{iid}: measured {n - before} added EB(s) (marks {before + 1}-{n}); they are in the "
                            "audit log and counted in their cells.")

    def save_cell_fix(self, row: CellRow):
        main = self.main
        d = self.image_data(str(row.row["image_id"]))
        if main.path is None or Path(main.path).resolve() != Path(d.path).resolve() or main._layer("Cells") is None:
            row.o_done.setChecked(False)
            return self.status.setText("Open the cell with 'Fix in viewer' first.")
        iid, cell = row.key
        self._quiet = True
        try:
            saved = main.save_cells()  # cell numbers kept; every cell painted on is logged
        finally:
            self._quiet = False
        if saved is None:  # it said why
            row.refresh()
            self.show_unsaved()
            return self.status.setText("Outlines NOT saved.")
        d.cells_changed()
        if (d.cells()[0] == cell).any():
            self.review.set_cell(iid, cell, "outline", "fixed")
        self._cells_saved(iid, d, cell)
        self.rows_changed()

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
        n.setToolTip("How many EBs to review in all.")
        cap.setToolTip("No more than this many EBs from one image, so one image can't fill the sample.")
        seed.setToolTip("The same number picks the same EBs again.")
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
        bb.button(QDialogButtonBox.Ok).setToolTip("Make the sample.")
        bb.button(QDialogButtonBox.Cancel).setToolTip("Close; the old sample stays.")
        hover(dlg)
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
        c = self.review.reviewed_cells(r)
        self.review.counts(r, c)
        self.status.setText(f"Saved results/reviewed_results.csv ({len(r)} EBs), results/reviewed_cells.csv "
                            f"({len(c)} cells) and the counts per image and group (results/review_counts_*.csv). "
                            + self.review.summary_text())
        return r, c
