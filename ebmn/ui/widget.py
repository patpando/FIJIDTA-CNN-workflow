"""The ebmn dock widget: data folder -> CNN candidates -> review -> FIJIDTAcc -> results.

Stacks are read in place (a synced SharePoint/OneDrive folder or a network drive works like a
local folder) and only the DAPI channel is loaded. Everything the app produces goes into a
workspace folder with one subfolder per image; see :mod:`ebmn.workspace`.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel,
    QAbstractItemView, QLineEdit, QListWidget, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from qtpy.QtCore import QEvent, QObject, Qt, QTimer, Signal

from .. import io, overlay, stack
from ..fiji_bridge import clean_exe
from ..jobs import Cancelled
from ..psf import IMMERSION, PSFSettings
from ..workspace import Workspace
from ..config import CONFIG_DIR, DEFAULTS, PARTS, choices, compose
from ..groups import Groups
from . import convert, loading, outline
from .hover import hover
from .help import HelpDialog, LearnWindow, tooltip

MARKS = "EB marks"
CANDIDATES = "CNN candidates"
RESULTS = "FIJIDTAcc results"
CELLS = "Cells"
CELL_SIGNAL = "Cells: DAPI stretched"
CELL_COUNTS = "EBs per cell"
NUCLEI = {"macs": ("MACs (FIJIDTA)", "#3dff8b"), "mics": ("MICs (FIJIDTA)", "#ff5adc")}  # ebmn.whole
DECON = "DAPI deconvolved"
MIRROR = "EB marks (deconvolved side)"
DEFAULT_TRAINING = CONFIG_DIR.parent / "training" / "training_set.csv"
OUTPUT_FOLDER = "ebmn_output"   # default workspace name, inside the data folder
LAZY_GB = 1.0                   # DAPI channels bigger than this are read slice by slice
PANEL_WIDTH = 480               # px; the dock is never narrower than this
UNDO_LIMIT = 200                # mark edits kept for Ctrl+Z
CHANNEL_NAMES = ["", "DIC", "DAPI", "autofluorescence", "brightfield", "GFP", "mCherry", "Hoechst", "CFP", "YFP"]
PLAIN_COLORS = ("gray", "cyan", "red", "magenta", "yellow", "green", "blue")
LUTS = ["gray", "fire", "HiLo", "ice", "inferno", "magma", "viridis", "turbo", "green", "magenta", "cyan",
        "yellow", "red", "blue", "I Orange", "I Purple", "I Forest", "I Blue", "I Bordeaux"]
STATUS_MARK = {"new": "○", "candidates": "◔", "reviewed": "◑", "measured": "●", "in_training": "★"}


class _JobSignals(QObject):
    progress = Signal(int, int)  # emitted from the worker thread, handled in the Qt thread


def explain_defaults() -> dict:
    from ..explain import DEFAULTS  # imported late: it sets matplotlib's Agg backend

    return dict(DEFAULTS)


class InfoRow(QWidget):
    """One image or objective property: "known: 0.1705 µm (from the file) · change" or
    "unknown: set". The link opens an editor next to it."""

    def __init__(self, editor, unit: str = "", on_done=None):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.unit = unit
        self.label = QLabel()
        self.label.setTextFormat(Qt.RichText)
        self.label.linkActivated.connect(self.edit)
        self.editor = editor
        self.ok = QPushButton("OK")
        self.ok.setMaximumWidth(48)
        self.ok.clicked.connect(self.finish)
        self.on_done = on_done
        lay.addWidget(self.label, 1)
        lay.addWidget(editor)
        lay.addWidget(self.ok)
        editor.hide()
        self.ok.hide()
        self.known = False

    def set_state(self, value, source: str = ""):
        """``value`` None: unknown."""
        self.known = value is not None
        link = '<a href="set" style="color:#6ab0ff">{}</a>'
        if value is None:
            self.label.setText('<b style="color:#f0a030">unknown:</b> ' + link.format("set"))
        else:
            src = f" <span style='color:gray'>({source})</span>" if source else ""
            self.label.setText(f"<b>known:</b> {value}{self.unit}{src} · " + link.format("change"))

    def edit(self, *_):
        self.editor.show()
        self.ok.show()
        self.editor.setFocus()

    def finish(self):
        self.editor.hide()
        self.ok.hide()
        if self.on_done is not None:
            self.on_done(self.editor.value())


class _BeforeClosing(QObject):
    """Asks about outlines that are not saved before the napari window closes (closing drops them)."""

    def __init__(self, panel, window):
        super().__init__(panel)
        self.panel = panel
        window.installEventFilter(self)

    def eventFilter(self, obj, ev):  # noqa: N802 - Qt name
        if ev.type() == QEvent.Close and not self.panel.keep_outlines():
            ev.ignore()
            return True
        return False


class EBMNWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.path: Path | None = None
        self.info: dict = {}
        self.results = pd.DataFrame()
        self._channel_check = None
        self.reviewed_suggestions = io.empty_points()  # CNN suggestions the user saw and accepted
        self.dapi = None            # DAPI channel (Z, Y, X): numpy, or dask when big
        self.ws: Workspace | None = None
        self._auto_ws = False
        self._loaded_marks = io.empty_points()
        self.images: list[Path] = []
        self._undo: list[np.ndarray] = []   # earlier states of the EB marks layer (Ctrl+Z)
        self._redo: list[np.ndarray] = []
        self._committed = np.empty((0, 3))  # marks as of the last finished edit
        self._restoring = False
        self.decon = None           # deconvolved DAPI (Z, Y, X) float32, if made
        self._job = None            # the running long step: (label, start time, cancel event)
        self._job_signals = _JobSignals()
        self._job_signals.progress.connect(self._job_progress)
        self._job_timer = QTimer(self)
        self._job_timer.timeout.connect(self._job_tick)
        self.result_variant = "raw"
        self.calib: dict = {}       # pixel_um / z_um -> (value or None, where it came from)
        self.groups: Groups | None = None
        self.compare_window = None
        self.review_window = None
        self._closing = None
        with contextlib.suppress(Exception):  # no window (a viewer without one)
            self._closing = _BeforeClosing(self, napari_viewer.window._qt_window)
        self._preview_dialog = None
        self._then = None           # run after the current job ends

        # Everything sits in a scroll area, so a short screen scrolls the panel instead of
        # squeezing napari's canvas (which hid its slice slider).
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        self.job_box = QFrame()
        jl = QHBoxLayout(self.job_box)
        jl.setContentsMargins(6, 4, 6, 4)
        self.job_label = QLabel("")
        self.job_bar = QProgressBar()
        self.job_bar.setTextVisible(False)
        self.job_bar.setMaximumHeight(14)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Stop this job. What is finished is kept.")
        self.cancel_btn.clicked.connect(self.cancel_job)
        jl.addWidget(self.job_label)
        jl.addWidget(self.job_bar, 1)
        jl.addWidget(self.cancel_btn)
        self.job_box.setStyleSheet("QFrame { background: #2b4f81; border-radius: 4px; }")
        self.job_box.hide()
        outer.addWidget(self.job_box)  # outside the scroll area, so it is always visible
        outer.addWidget(scroll)
        self.setMinimumWidth(PANEL_WIDTH)
        lay = QVBoxLayout(inner)
        self.learn_btn = QPushButton("Learn: how it works (animations)…")
        self.learn_btn.setToolTip(tooltip("learn"))
        self.learn_btn.clicked.connect(lambda _checked=False: self.open_learn())
        lay.addWidget(self.learn_btn)

        # --- settings
        box = self._box("Settings", "body")
        form = QFormLayout(box)
        # three independent choices (configs/bodies, objectives, microscopes)
        self.part_boxes = {}
        for part, label in (("body", "Body type"), ("objective", "Objective"), ("microscope", "Microscope")):
            box_ = QComboBox()
            for name, text in choices(part).items():
                box_.addItem(text, name)
            box_.setCurrentIndex(max(box_.findData(DEFAULTS[part]), 0))
            box_.currentIndexChanged.connect(self._config_changed)
            form.addRow(self._label(label, part), box_)
            self.part_boxes[part] = box_
        self.body, self.objective, self.microscope = (self.part_boxes[p] for p in PARTS)
        self.channel = QSpinBox(minimum=1, maximum=8)
        form.addRow(self._label("DAPI channel", "channel"), self.channel)
        self.channel.valueChanged.connect(self._channel_changed)
        self.min_pixels = QSpinBox(minimum=1, maximum=9999, suffix=" pixels")
        self.min_pixels.valueChanged.connect(self._min_pixels_changed)
        form.addRow(self._label("Smallest EB", "min_pixels"), self.min_pixels)
        self.weights = self._path_row(form, self._label("CNN weights", "weights"), "Model weights (*.pth *.pt)")
        self.engine = QComboBox()
        self.engine.addItem("Python (fast, same results)", "python")
        self.engine.addItem("Fiji (runs the macro in Fiji)", "fiji")
        self.engine.currentIndexChanged.connect(
            lambda *_: self.ws is not None and self.ws.save_settings(engine=self.engine.currentData()))
        form.addRow(self._label("Measure with", "engine"), self.engine)
        self.saturation = QComboBox()
        self.saturation.addItem("EB box (as FIJIDTAcc does)", "box")
        self.saturation.addItem("EB's selection only", "selection")
        self.saturation.currentIndexChanged.connect(self._saturation_changed)
        form.addRow(self._label("Saturated pixels in", "saturation"), self.saturation)
        self.fiji = self._path_row(form, self._label("Fiji launcher", "fiji"), "Fiji (*)")
        self.fiji.setText(clean_exe(os.environ.get("FIJI_EXE", "")))
        self.training_csv = self._path_row(form, self._label("Training set", "training_set"), "CSV (*.csv)")
        self.training_csv.setText(str(DEFAULT_TRAINING))
        lay.addWidget(box)

        # --- what is known about the image and objective: from the file, set by the user, or unknown
        box = self._box("Image info", "pixel_size")
        form = QFormLayout(box)
        self.dims_label = QLabel("<span style='color:gray'>– (open an image)</span>")
        self.dims_label.setWordWrap(True)
        form.addRow(self._label("Size", "dims"), self.dims_label)
        self.pixel_edit = QDoubleSpinBox(minimum=0.0, maximum=100.0, singleStep=0.01, decimals=4, suffix=" µm")
        self.pixel_edit.setSpecialValueText("forget")
        self.pixel_row = InfoRow(self.pixel_edit, " µm", lambda v: self.set_calibration("pixel_um", v))
        form.addRow(self._label("Pixel size", "pixel_size"), self.pixel_row)
        self.z_edit = QDoubleSpinBox(minimum=0.0, maximum=100.0, singleStep=0.1, decimals=3, suffix=" µm")
        self.z_edit.setSpecialValueText("forget")
        self.z_row = InfoRow(self.z_edit, " µm", lambda v: self.set_calibration("z_um", v))
        form.addRow(self._label("Z step", "z_step"), self.z_row)
        self.psf_na = QDoubleSpinBox(minimum=0.0, maximum=1.7, singleStep=0.01, decimals=2)
        self.psf_na.setSpecialValueText("not set")
        self.na_row = InfoRow(self.psf_na, "", lambda _v: self._show_info())
        form.addRow(self._label("Objective NA", "na"), self.na_row)
        self.psf_immersion = QComboBox()
        self.psf_immersion.addItems(list(IMMERSION))
        self.psf_immersion.setCurrentText("oil")
        form.addRow(self._label("Immersion", "immersion"), self.psf_immersion)
        lay.addWidget(box)

        # --- point spread function / deconvolution
        # --- filters: what the CNN sees (preprocessing), shown as layers; optional settings for new models
        box = self._box("Filters (what the CNN sees)", "filters")
        form = QFormLayout(box)
        self.f_tophat = QCheckBox("Top-hat")
        self.f_tophat_size = QSpinBox(minimum=3, maximum=101, singleStep=2, suffix=" px")
        self.f_dog = QCheckBox("Difference of Gaussians")
        self.f_dog_s1 = QDoubleSpinBox(minimum=0.3, maximum=20, singleStep=0.5, decimals=1, prefix="σ1 ")
        self.f_dog_s2 = QDoubleSpinBox(minimum=0.5, maximum=50, singleStep=0.5, decimals=1, prefix="σ2 ")
        self.f_clahe = QCheckBox("CLAHE")
        self.f_clahe_clip = QDoubleSpinBox(minimum=0.5, maximum=40, singleStep=0.5, decimals=1, prefix="clip ")
        self.f_gauss = QCheckBox("Gaussian blur")
        self.f_gauss_sigma = QDoubleSpinBox(minimum=0.1, maximum=10, singleStep=0.1, decimals=1, prefix="σ ")
        for check, *params in ((self.f_tophat, self.f_tophat_size), (self.f_dog, self.f_dog_s1, self.f_dog_s2),
                               (self.f_clahe, self.f_clahe_clip), (self.f_gauss, self.f_gauss_sigma)):
            row = QHBoxLayout()
            for w in params:
                row.addWidget(w)
            form.addRow(check, row)
        row = QHBoxLayout()
        self.f_extra = QComboBox()
        for text, key in (("none", None), ("median", "median"), ("Laplacian of Gaussian (round spots)", "log")):
            self.f_extra.addItem(text, key)
        self.f_extra_size = QDoubleSpinBox(minimum=0.5, maximum=25, value=2.0, singleStep=0.5, decimals=1, suffix=" px")
        row.addWidget(self.f_extra, 1)
        self.f_extra_size.setMinimumWidth(90)
        row.addWidget(self.f_extra_size)
        form.addRow(self._label("Look-only filter", "filters"), row)
        row = QHBoxLayout()
        self._button(row, "Show filtered", lambda: self.show_filtered(steps=False))
        self._button(row, "Show each step", lambda: self.show_filtered(steps=True))
        self.f_for_training = QCheckBox("Use for new CNN training")
        row.addWidget(self.f_for_training)
        form.addRow(row)
        self._set_filters((self._base_preprocess()))
        for w in (self.f_tophat, self.f_dog, self.f_clahe, self.f_gauss, self.f_for_training):
            w.toggled.connect(self._filters_changed)
        for w in (self.f_tophat_size, self.f_dog_s1, self.f_dog_s2, self.f_clahe_clip, self.f_gauss_sigma):
            w.valueChanged.connect(self._filters_changed)
        lay.addWidget(box)

        box = self._box("PSF / deconvolution (optional)", "psf")
        form = QFormLayout(box)
        self.psf_emission = QSpinBox(minimum=350, maximum=800, value=461, suffix=" nm")
        form.addRow("Emission", self.psf_emission)
        self.psf_iter = QSpinBox(minimum=1, maximum=200, value=20)
        form.addRow("Iterations", self.psf_iter)
        self.psf_bead = self._path_row(form, "Bead PSF (optional)", "TIFF (*.tif *.tiff)")
        row = QHBoxLayout()
        self.decon_btn = self._button(row, "Deconvolve DAPI", self.deconvolve)
        self.use_decon = QCheckBox("Use for CNN + measuring")
        self.use_decon.toggled.connect(self._decon_display)
        row.addWidget(self.use_decon)
        self.side_by_side = QCheckBox("Side by side")
        self.side_by_side.toggled.connect(self._decon_display)
        row.addWidget(self.side_by_side)
        form.addRow(row)
        for w in (self.psf_na, self.psf_emission, self.psf_iter):
            w.valueChanged.connect(self._psf_changed)
        self.psf_immersion.currentTextChanged.connect(self._psf_changed)
        self.psf_bead.textChanged.connect(self._psf_changed)
        lay.addWidget(box)

        # --- what is written to disk besides marks and result tables
        box = self._box("Saving", "saving")
        vb = QVBoxLayout(box)
        self.keep_decon = QCheckBox("Keep deconvolved stacks on disk (about one channel's size each)")
        self.keep_fiji_images = QCheckBox("Keep FIJIDTAcc's EB images (needed later for U-Net training)")
        self.make_gallery = QCheckBox("Make an EB gallery after measuring (one picture)")
        self.explain_all = QCheckBox("Make a 'how it was measured' animation for every EB (slower)")
        self.show_while_measuring = QCheckBox("Show the algorithm on my first mark while measuring")
        for c in (self.keep_decon, self.keep_fiji_images, self.make_gallery, self.explain_all,
                  self.show_while_measuring):
            c.toggled.connect(self._saving_changed)
            vb.addWidget(c)
        lay.addWidget(box)

        # --- data and outputs
        box = self._box("Data", "data_folder")
        form = QFormLayout(box)
        self.data_dir = self._dir_row(form, self._label("Data folder", "data_folder"), self.open_folder)
        self.workspace_dir = self._dir_row(form, self._label("Save outputs in", "outputs"), self.set_workspace)
        self.recursive = QCheckBox("Include subfolders")
        self.recursive.setChecked(True)
        row = QHBoxLayout()
        row.addWidget(self.recursive)
        self._button(row, "Add another folder…", self.add_folder)
        form.addRow(row)
        self.list_filter = QLineEdit()
        self.list_filter.setPlaceholderText("Filter: part of a name, a status (measured) or a group (N2KO)")
        self.list_filter.setClearButtonEnabled(True)
        self.list_filter.textChanged.connect(self._apply_filter)
        form.addRow(self.list_filter)
        self.image_list = QListWidget()
        self.image_list.setToolTip(tooltip("image_list"))
        self.list_filter.setToolTip(tooltip("filter"))
        self.image_list.setMinimumHeight(150)
        self.image_list.setSelectionMode(QAbstractItemView.ExtendedSelection)  # Ctrl/Shift-click to group
        self.image_list.currentRowChanged.connect(self._pick_image)
        form.addRow(self.image_list)
        row = QHBoxLayout()
        self._button(row, "◀ Previous", lambda: self.step_image(-1))
        self._button(row, "Next ▶", lambda: self.step_image(1))
        self._button(row, "Package outputs (.zip)", self.package)
        form.addRow(row)
        row = QHBoxLayout()
        self.batch_scope = QComboBox()
        self.batch_scope.addItem("Selected images", "selected")
        self.batch_scope.addItem("All images shown", "shown")
        row.addWidget(self.batch_scope)
        self.batch_detect_btn = self._button(row, "Find candidates", self.batch_detect)
        self.batch_measure_btn = self._button(row, "Measure all marked", self.batch_measure)
        form.addRow(self._label("Batch", "batch"), row)
        lay.addWidget(box)

        # --- groups (strains, conditions, working sets) and groups of groups
        box = self._box("Groups (strains, working sets)", "groups")
        vb = QVBoxLayout(box)
        self.group_label = QLabel("This image is in: –")
        self.group_label.setWordWrap(True)
        vb.addWidget(self.group_label)
        row = QHBoxLayout()
        self.group_pick = QComboBox()
        self.group_pick.setEditable(True)
        self.group_pick.lineEdit().setPlaceholderText("group, e.g. WT or WT/replicate 1")
        row.addWidget(self.group_pick, 1)
        self._button(row, "Add selected images", self.add_to_group)
        vb.addLayout(row)
        row = QHBoxLayout()
        self._button(row, "Compare groups…", self.open_compare)
        self.review_btn = self._button(row, "Review EBs and cells…", self.open_review)
        row.addWidget(self._info("review", "Review EBs and cells"))
        vb.addLayout(row)
        lay.addWidget(box)

        # --- view: always-visible slice slider, 2D/3D, reset, undo
        box = self._box("View", "view")
        vlay = QVBoxLayout(box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Slice"))
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setMinimum(1)
        self.slice_slider.setMaximum(1)
        self.slice_slider.valueChanged.connect(self._slider_moved)
        row.addWidget(self.slice_slider, 1)
        self.slice_label = QLabel("– / –")
        self.slice_label.setMinimumWidth(60)
        row.addWidget(self.slice_label)
        vlay.addLayout(row)
        row = QHBoxLayout()
        self.ndisplay_btn = self._button(row, "3D view", self.toggle_3d)
        self._button(row, "Reset view", self.reset_view)
        self.undo_btn = self._button(row, "Undo (Ctrl+Z)", self.undo)
        self.redo_btn = self._button(row, "Redo (Ctrl+Y)", self.redo)
        vlay.addLayout(row)
        row = QHBoxLayout()
        self.other_channels_btn = QPushButton("Load other channels")
        self.other_channels_btn.setCheckable(True)
        self.other_channels_btn.setToolTip(tooltip("channels"))
        self.other_channels_btn.toggled.connect(self.show_other_channels)
        row.addWidget(self.other_channels_btn)
        row.addWidget(self._label("Color (LUT)", "lut"))
        self.lut_layer = QComboBox()
        self.lut_layer.setMinimumWidth(110)
        self.lut_layer.currentIndexChanged.connect(self._lut_layer_picked)
        row.addWidget(self.lut_layer, 1)
        self.lut = QComboBox()
        self.lut.addItems(LUTS)
        self.lut.currentTextChanged.connect(self.set_lut)
        row.addWidget(self.lut)
        vlay.addLayout(row)
        row = QHBoxLayout()
        self.channels_btn = self._button(row, "Channels…", self.edit_channels)
        self.channels_btn.setToolTip(tooltip("channel_names"))
        self.panel_btn = self._button(row, "Channels side by side", self.channel_panel)
        self.panel_btn.setToolTip(tooltip("channel_panel"))
        vlay.addLayout(row)
        lay.addWidget(box)
        self.viewer.layers.events.inserted.connect(self._refresh_lut_layers)
        self.viewer.layers.events.removed.connect(self._refresh_lut_layers)
        self.viewer.dims.events.current_step.connect(self._sync_slider)
        self.viewer.dims.events.ndisplay.connect(self._sync_slider)
        for key, slot in (("Control-Z", self.undo), ("Control-Shift-Z", self.redo), ("Control-Y", self.redo)):
            self.viewer.bind_key(key, lambda _v, f=slot: f(), overwrite=True)

        # --- workflow buttons
        self.open_btn = self._button(lay, "1. Open one stack…", self.open_stack)
        row = QHBoxLayout()
        self.detect_btn = self._button(row, "2. Find candidates (CNN)", self.detect)
        row.addWidget(self._info("detect", "Find candidates (CNN)"))
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self._label("Min confidence", "min_conf"))
        self.min_conf = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, value=0.5)
        self.min_conf.valueChanged.connect(self._filter_candidates)
        row.addWidget(self.min_conf)
        self.accept_btn = QPushButton("Accept shown")
        self.accept_btn.clicked.connect(self.accept_candidates)
        row.addWidget(self.accept_btn)
        lay.addLayout(row)
        lay.addWidget(QLabel("3. Review: add/delete points on the 'EB marks' layer (on each EB's slice)."))
        row = QHBoxLayout()
        self.measure_btn = self._button(row, "4. Measure with FIJIDTAcc", self.measure)
        row.addWidget(self._info("measure", "Measure with FIJIDTAcc"))
        lay.addLayout(row)
        row = QHBoxLayout()
        self._button(row, "Save premarked TIFF…", self.save_premarked)
        self._button(row, "Export marks CSV…", self.export_marks)
        self._button(row, "Export results CSV…", self.export_results)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.eb_boxes_btn = self._button(row, "Show EB boxes, stacks and masks", self.show_eb_boxes)
        row.addWidget(self._info("eb_boxes", "EB boxes, stacks and masks"))
        lay.addLayout(row)

        # --- cells: which cell each EB is in (EBs per cell, cells with none)
        box = self._box("Cells (EBs per cell)", "cells")
        vb = QVBoxLayout(box)
        row = QHBoxLayout()
        row.addWidget(self._label("Outline on", "cells"))
        self.cell_source = QComboBox()
        self.cell_source.setToolTip("What the cells are outlined on. Whole cells: along the dark edge in the DIC, one cell "
                                    "per MAC. DAPI (stretched) works without other channels.")
        self._cell_source_picked = False
        self.cell_source.activated.connect(lambda *_: setattr(self, "_cell_source_picked", True))
        self.cell_source.addItem("DAPI (stretched)", ("dapi", None))
        row.addWidget(self.cell_source, 1)
        vb.addLayout(row)
        row = QHBoxLayout()
        self.find_cells_btn = self._button(row, "Find cells", self.find_cells)
        self.save_cells_btn = self._button(row, "Save cells + count EBs", self.save_cells)
        self.batch_cells_btn = self._button(row, "Find cells in batch", self.batch_cells)
        vb.addLayout(row)
        row = QHBoxLayout()
        self.whole_btn = self._button(row, "Measure cells, MACs, MICs and EBs in batch", self.batch_whole)
        self.whole_btn.setToolTip(tooltip("whole"))
        row.addWidget(self._info("whole", "Whole-cell measurements"))
        vb.addLayout(row)
        row = QHBoxLayout()
        self.cell_points_btn = self._button(row, "Drag points on a cell", self.cell_points)
        self.cell_points_btn.setToolTip("Points around the outline of the cell picked on the 'Cells' layer (its "
                                        "label number): drag them and the cell follows.")
        self.cell_points_done_btn = self._button(row, "Done", lambda: self.cell_points(done=True))
        self.cell_points_done_btn.setToolTip("Take the points away and keep the shape. Save cells + count EBs saves it.")
        vb.addLayout(row)
        self.cell_point_tools = outline.PointTools(self)
        vb.addWidget(self.cell_point_tools)
        self.cells_note = QLabel("Outline the cells, fix them on the 'Cells' layer (paint, erase, fill), then save. "
                                 "Every cell counts, also cells with no EB.")
        self.cells_note.setWordWrap(True)
        vb.addWidget(self.cells_note)
        lay.addWidget(box)

        # --- teach the CNN
        row = QHBoxLayout()
        self.add_train_btn = self._button(row, "5. Add this image to the training set", self.add_to_training)
        row.addWidget(self._info("train", "Teaching the CNN"))
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Epochs"))
        self.epochs = QSpinBox(minimum=1, maximum=500, value=30)
        row.addWidget(self.epochs)
        self.train_btn = self._button(row, "6. Train CNN on the training set", self.train_cnn)
        lay.addLayout(row)

        # --- results
        self.status = QLabel("Open a stack to start.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Mark", "Quality", "Area µm²", "Circularity", "Slice"])
        self.table.cellClicked.connect(self._jump_to_row)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)  # Ctrl/Shift-click: several EBs
        self.table.setMinimumHeight(180)
        row = QHBoxLayout()
        self.explain_btn = self._button(row, "Explain selected EB", self.explain_selected)
        self.gallery_btn = self._button(row, "EB gallery", self.show_gallery)
        self.figure_btn = self._button(row, "EB figure", self.eb_figure)
        self.figure_btn.setToolTip(tooltip("eb_figure"))
        self.figure_color = QComboBox()
        self.figure_color.addItems(["B/W", "color"])
        self.figure_color.setToolTip("EB figure: each channel's row in black and white, or in its own color")
        self.figure_color.currentIndexChanged.connect(
            lambda *_: self.ws is not None and self.ws.save_settings(figure_colored=self.figure_color.currentIndex() == 1))
        row.addWidget(self.figure_color)
        self.gallery_context = QComboBox()
        for label, um in (("EB box", 0.0), ("20 µm", 20.0), ("50 µm", 50.0)):
            self.gallery_context.addItem(label, um)
        self.gallery_context.setToolTip("How much around each EB the gallery shows. Bigger boxes show neighbours "
                                        "(macronucleus, other EBs); FIJIDTAcc's EB box is dashed.")
        self.gallery_context.currentIndexChanged.connect(self._gallery_context_changed)
        row.addWidget(self.gallery_context)
        row.addWidget(self._info("explain", "Pictures from your own data"))
        lay.addLayout(row)
        row = QHBoxLayout()  # every EB in the other channels: compare, and check one for a signal
        self.channels_eb_btn = self._button(row, "EBs in all channels", self.eb_channels)
        self.channels_eb_btn.setToolTip(tooltip("eb_channels"))
        row.addWidget(QLabel("check"))
        self.check_channel = QComboBox()
        self.check_channel.setToolTip("A channel where an EB should show nothing (e.g. α-pH3S10: a signal there "
                                      "means a mitotic micronucleus, not an EB). EBs with a signal are listed in red.")
        self.check_channel.currentIndexChanged.connect(self._check_settings_changed)
        row.addWidget(self.check_channel)
        row.addWidget(QLabel("signal ≥"))
        self.check_ratio = QDoubleSpinBox()
        self.check_ratio.setRange(1.0, 20.0)
        self.check_ratio.setSingleStep(0.1)
        self.check_ratio.setValue(1.5)
        self.check_ratio.setSuffix("× around")
        self.check_ratio.setToolTip("Mean inside FIJIDTAcc's outline divided by the box around it, on the EB's slice")
        self.check_ratio.valueChanged.connect(self._check_settings_changed)
        row.addWidget(self.check_ratio)
        row.addWidget(self._info("eb_channels", "EBs in all channels"))
        lay.addLayout(row)
        self.mic_check = QCheckBox("Mitotic MIC check when measuring: a signal in this channel = bad EB")
        self.mic_check.setToolTip(tooltip("mic_check"))
        self.mic_check.setChecked(True)
        self.mic_check.toggled.connect(self._mic_check_toggled)
        lay.addWidget(self.mic_check)
        self.table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.table, 1)

        for w, key in ((self.detect_btn, "detect"), (self.measure_btn, "measure"), (self.add_train_btn, "train"),
                       (self.train_btn, "train"), (self.min_conf, "min_conf"), (self.batch_detect_btn, "batch"),
                       (self.batch_measure_btn, "batch"), (self.decon_btn, "psf"), (self.group_pick, "groups"),
                       (self.find_cells_btn, "cells"), (self.save_cells_btn, "cells"), (self.batch_cells_btn, "batch")):
            w.setToolTip(tooltip(key))
        for w, tip in ((self.psf_emission, "Colour of the light DAPI gives off (461 nm)."),
                       (self.psf_iter, "Rounds of deconvolution: more is sharper, but also noisier."),
                       (self.psf_bead, "A stack of one tiny bead from your microscope. Empty: the blur is calculated."),
                       (self.batch_scope, "Which images the two buttons beside it work on."),
                       (self.slice_slider, "Step through the slices."), (self.lut_layer, "Which layer to recolour."),
                       (self.lut, "Its colour. Only for looking."),
                       (self.epochs, "How many times training goes over the training set."),
                       (self.f_tophat_size, "Bigger than the biggest spot to keep."),
                       (self.f_dog_s1, "Width of the narrow blur."), (self.f_dog_s2, "Width of the wide blur."),
                       (self.f_clahe_clip, "Higher = more contrast (and more noise)."),
                       (self.f_gauss_sigma, "Width of the blur."), (self.f_extra_size, "Size of the look-only filter."),
                       (self.table, "The measurements. Click a row to go to that EB.")):
            w.setToolTip(tip)
        for text, tip in (("◀ Previous", "Open the image before this one in the list."),
                          ("Next ▶", "Open the next image in the list.")):
            next(b for b in self.image_list.parentWidget().findChildren(QPushButton) if b.text() == text).setToolTip(tip)
        for r in (self.pixel_row, self.z_row, self.na_row):
            r.ok.setToolTip("Use this value.")
        hover(self)
        self._config_changed()
        self._show_info()

    # ------------------------------------------------------------------ helpers
    def _button(self, layout, text, slot):
        b = QPushButton(text)
        # clicked(bool) would pass `checked` (False) as the slot's first optional argument
        b.clicked.connect(lambda _checked=False: slot())
        layout.addWidget(b)
        return b

    # ------------------------------------------------------------------ help: tooltips and ⓘ windows
    def _label(self, text: str, key: str) -> QLabel:
        """A form label with an ⓘ link: hover for a short tip, click for the explanation (and animation)."""
        lab = QLabel(f'{text} <a href="{key}" style="color:#6ab0ff; text-decoration:none">ⓘ</a>')
        lab.setTextFormat(Qt.RichText)
        lab.setToolTip(tooltip(key))
        lab.linkActivated.connect(lambda _k, k=key, t=text: self.show_help(k, t))
        return lab

    def _info(self, key: str, title: str) -> QPushButton:
        b = QPushButton("ⓘ")
        b.setMaximumWidth(30)
        b.setToolTip(tooltip(key))
        b.clicked.connect(lambda: self.show_help(key, title))
        return b

    def _box(self, title: str, key: str) -> QGroupBox:
        box = QGroupBox(title)
        box.setToolTip(tooltip(key))
        return box

    def open_learn(self, topic: int = 0):
        """The gallery of every explainer animation."""
        win = LearnWindow(self)
        try:  # match napari's theme, as the Compare window does
            from napari.qt import get_stylesheet

            win.setStyleSheet(get_stylesheet(str(self.viewer.theme)))
        except Exception:  # noqa: BLE001
            pass
        win.show_topic(topic)
        win.show()
        self._learn_window = win
        return win

    def show_help(self, key: str, title: str):
        dlg = HelpDialog(key, title, self)
        dlg.show()
        self._help_dialog = dlg  # keep a reference while it is open
        return dlg

    def _path_row(self, form, label, filt):
        edit = QLineEdit()
        btn = QPushButton("…")
        btn.setMaximumWidth(30)
        btn.clicked.connect(lambda: self._browse(edit, filt))
        row = QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _dir_row(self, form, label, on_choose):
        edit = QLineEdit()
        edit.returnPressed.connect(lambda: on_choose(edit.text()))
        btn = QPushButton("…")
        btn.setMaximumWidth(30)
        btn.clicked.connect(lambda: on_choose(None))
        row = QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _browse(self, edit, filt):
        path, _ = QFileDialog.getOpenFileName(self, "Choose file", edit.text(), filt)
        if path:
            edit.setText(path)

    def uses(self) -> dict[str, str]:
        """The chosen body type, objective and microscope (names of files in configs/)."""
        return {part: self.part_boxes[part].currentData() for part in PARTS}

    def settings_name(self) -> str:
        u = self.uses()
        return f"{u['body']}/{u['objective']}/{u['microscope']}"

    def set_uses(self, uses: dict):
        for part, name in (uses or {}).items():
            box_ = self.part_boxes.get(part)
            if box_ is not None and box_.findData(name) >= 0:
                box_.blockSignals(True)
                box_.setCurrentIndex(box_.findData(name))
                box_.blockSignals(False)
        self._config_changed()

    def _config_changed(self, *_):
        """Body type, objective or microscope changed: rebuild the settings from the three parts."""
        first = not hasattr(self, "cfg")
        self.cfg = compose(**self.uses())
        if first:  # afterwards the DAPI channel is the user's choice, whatever else changes
            self.channel.setValue(int(self.cfg["image"]["dapi_channel"]))
        w = self.cfg["detect"].get("weights")
        if w:
            w = Path(w)
            self.weights.setText(str(w if w.is_absolute() else CONFIG_DIR.parent / w))
        if first and self.cfg.get("psf"):  # later the PSF fields (NA, immersion, ...) are the user's
            self._apply_psf(PSFSettings.from_dict(self.cfg["psf"]))
        if getattr(self, "ws", None) is not None:
            self.ws.save_settings(uses=self.uses(), config=self.settings_name())
            self._psf_changed()
        self._show_min_pixels()

    def _show_min_pixels(self):
        """The smallest EB of this output folder and body type (else the body type's own), in the box and the settings."""
        saved = (self.ws.settings.get("min_pixels") or {}) if getattr(self, "ws", None) is not None else {}
        body = self.uses()["body"]
        n = int(saved.get(body, compose(**self.uses())["fijidtacc"]["min_pixels"]))
        self.cfg["fijidtacc"]["min_pixels"] = n
        self.min_pixels.blockSignals(True)
        self.min_pixels.setValue(n)
        self.min_pixels.blockSignals(False)
        self._show_min_area()

    def _show_min_area(self):
        px = (getattr(self, "calib", None) or {}).get("pixel_um", (None,))[0]
        area = f" = {self.min_pixels.value() * px * px:.2f} µm²" if px else ""
        self.min_pixels.setSuffix(" pixels" + area)

    def _min_pixels_changed(self, n: int):
        """Used by the next measurement; results already made keep the calls they were made with."""
        self.cfg["fijidtacc"]["min_pixels"] = n
        self._show_min_area()
        if self.ws is not None:
            self.ws.save_settings(min_pixels={**(self.ws.settings.get("min_pixels") or {}), self.uses()["body"]: n})
        if self.results is not None and len(self.results):
            self._say("Saved. Measure again to use it: the results shown were made with the size before.")

    def _channel_changed(self, _):
        if self.ws is not None:
            self.ws.save_settings(dapi_channel=self.channel.value())
        if self.path is not None and self.dapi is not None:
            self.save_marks()
            self.load(self.path)

    def _say(self, text):
        self.status.setText(text)

    def _layer(self, name):
        return self.viewer.layers[name] if name in self.viewer.layers else None

    def _scale(self):
        return (self.info.get("z_um", 1.0), self.info.get("pixel_um_y", 1.0), self.info.get("pixel_um", 1.0))

    def marks(self) -> pd.DataFrame:
        layer = self._layer(MARKS)
        if layer is None or self.path is None:
            return io.empty_points()
        return convert.layer_to_points(layer.data, self.path.name, self.channel.value())

    # ------------------------------------------------------------------ steps
    def open_stack(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open DAPI stack", "", "TIFF (*.tif *.tiff)")
            if not path:
                return
        self.load(path)

    # ------------------------------------------------------------------ data folder / workspace
    def open_folder(self, folder: str | None = None):
        """List every stack in a folder (local, network drive or synced SharePoint/OneDrive)."""
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Data folder (stays unchanged)", self.data_dir.text())
            if not folder:
                return
        folder = Path(folder)
        self.data_dir.setText(str(folder))
        chosen = self.ws is not None and not self._auto_ws and self.ws.data_dir in (None, folder.resolve())
        self.set_workspace(str(self.ws.root) if chosen else str(folder / OUTPUT_FOLDER))
        self._list_all_images()
        extra = f" and {len(self.ws.extra_data_dirs)} more folder(s)" if self.ws.extra_data_dirs else ""
        self._say(f"{len(self.images)} stacks in {folder}{extra}. Outputs go to {self.ws.root}.")
        if self.images:
            self.image_list.setCurrentRow(0)

    def add_folder(self, folder: str | None = None):
        """Take images from another folder as well (same outputs, same groups)."""
        if self.ws is None or self.ws.data_dir is None:
            return self.open_folder(folder)
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Another data folder (stays unchanged)", self.data_dir.text())
            if not folder:
                return
        self.ws.add_data_dir(folder)
        n = len(self.images)
        self._list_all_images()
        self._say(f"Added {len(self.images) - n} stacks from {folder}; {len(self.images)} in all.")

    def _list_all_images(self):
        """Every stack in the data folder(s); new ones are registered and grouped by the name rules."""
        seen, images = set(), []
        for d in self.ws.data_dirs:
            if d.exists():
                for p in stack.list_images(d, self.recursive.isChecked()):
                    if p.resolve() not in seen:
                        seen.add(p.resolve())
                        images.append(p)
        self.images = images
        known = set(self.ws.manifest()["image_id"])
        self.ws.register(self.images)
        new = [self.ws.image_id(p) for p in self.images if self.ws.image_id(p) not in known]
        if new and self.groups is not None and self.groups.rules:
            before = set(self.groups.children(None))
            self.groups.apply_rules(new)
            for top in set(self.groups.children(None)) - before:  # a new strain: ticked for comparing
                self.groups.hold(top)
            self._groups_changed()
        self._refresh_list()

    def set_workspace(self, folder: str | None = None, auto: bool = False):
        """Folder for all outputs (one subfolder per image). Default: ``ebmn_output`` in the data folder."""
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, "Save outputs in", self.workspace_dir.text())
            if not folder:
                return
        data = self.data_dir.text() or None
        self._auto_ws = auto
        old = {str(DEFAULT_TRAINING), str(self.ws.training_csv) if self.ws is not None else ""}
        self.ws = Workspace(folder, data_dir=data)
        if self.ws.existed and self.ws.settings.get("dapi_channel"):  # this output folder's own channel
            self.channel.blockSignals(True)
            self.channel.setValue(int(self.ws.settings["dapi_channel"]))
            self.channel.blockSignals(False)
        else:
            self.ws.save_settings(dapi_channel=self.channel.value())
        saved_psf = self.ws.settings.get("psf")
        if self.ws.settings.get("uses"):
            self.set_uses(self.ws.settings["uses"])  # this output folder's body type, objective, microscope
        else:
            self.ws.save_settings(uses=self.uses(), config=self.settings_name())
        self._show_min_pixels()
        self.workspace_dir.setText(str(self.ws.root))
        self.groups = Groups(self.ws.root)
        self._groups_changed()
        if self.training_csv.text() in old:  # keep a training set the user picked themselves
            self.training_csv.setText(str(self.ws.training_csv))
        if saved_psf:
            self._apply_psf(PSFSettings.from_dict(saved_psf))
            self._psf_changed()
        if self.ws.settings.get("filters"):
            self._set_filters(self.ws.settings["filters"].get("preprocess", self._base_preprocess()))
            self.f_for_training.blockSignals(True)
            self.f_for_training.setChecked(bool(self.ws.settings["filters"].get("for_training")))
            self.f_for_training.blockSignals(False)
        saving = self.ws.settings.get("saving", {})
        self.engine.blockSignals(True)
        self.engine.setCurrentIndex(max(self.engine.findData(self.ws.settings.get("engine", "python")), 0))
        self.engine.blockSignals(False)
        self.saturation.blockSignals(True)
        self.saturation.setCurrentIndex(max(self.saturation.findData(self.ws.settings.get("saturation_check", "box")), 0))
        self.saturation.blockSignals(False)
        k = self.gallery_context.findData(float(self.ws.settings.get("gallery_context_um", 0.0) or 0.0))
        self.gallery_context.blockSignals(True)
        self.gallery_context.setCurrentIndex(max(k, 0))
        self.gallery_context.blockSignals(False)
        self.figure_color.blockSignals(True)
        self.figure_color.setCurrentIndex(1 if self.ws.settings.get("figure_colored") else 0)
        self.figure_color.blockSignals(False)
        for c, key, default in ((self.keep_decon, "deconvolved_stacks", False),
                                (self.keep_fiji_images, "fijidtacc_images", False),
                                (self.make_gallery, "gallery", True), (self.explain_all, "explain_all", False),
                                (self.show_while_measuring, "show_while_measuring", True)):
            c.blockSignals(True)
            c.setChecked(bool(saving.get(key, default)))
            c.blockSignals(False)
        if self.images:
            self._refresh_list()

    def _ensure_workspace(self):
        if self.ws is None and self.path is not None:
            self.set_workspace(str(self.path.parent / OUTPUT_FOLDER), auto=True)
        return self.ws

    def _refresh_list(self):
        status, dims = {}, {}
        if self.ws is not None:
            m = self.ws.manifest()
            status = dict(zip(m["image_id"], m["status"]))
            if {"size", "slices", "channels"} <= set(m.columns):
                dims = {i: f"{sz} px, {int(zs)} slices, {int(cs)} channels"
                        for i, sz, zs, cs in zip(m["image_id"], m["size"], m["slices"], m["channels"])
                        if isinstance(sz, str) and zs == zs and cs == cs}
        groups_of = {}
        if self.groups is not None:
            for g, ids in self.groups.members.items():
                for i in ids:
                    groups_of.setdefault(i, []).append(g)
        self.image_list.blockSignals(True)
        if self.image_list.count() != len(self.images):  # new list; otherwise texts change in place
            self.image_list.clear()
            self.image_list.addItems([""] * len(self.images))
        for row, p in enumerate(self.images):
            iid = self.ws.image_id(p) if self.ws else p.name
            st = status.get(iid, "new")
            gs = groups_of.get(iid)
            item = self.image_list.item(row)
            item.setText(f"{STATUS_MARK.get(st, '○')} {iid}  ({st})" + (f"  [{', '.join(sorted(gs))}]" if gs else ""))
            d = dims.get(iid)
            item.setToolTip(f"{iid}: {d}" if d else f"{iid}: open it once to see its size, slices and channels")
        self.image_list.blockSignals(False)
        self._apply_filter()

    def _apply_filter(self, *_):
        words = self.list_filter.text().lower().split()
        for row in range(self.image_list.count()):
            text = self.image_list.item(row).text().lower()
            self.image_list.setRowHidden(row, not all(w in text for w in words))

    def shown_images(self) -> list[Path]:
        return [p for row, p in enumerate(self.images) if not self.image_list.isRowHidden(row)]

    def _pick_image(self, row):
        if 0 <= row < len(self.images) and self.images[row] != self.path:
            if not self.keep_outlines():  # stay on this image
                if self.path in self.images:
                    self.image_list.blockSignals(True)
                    self.image_list.setCurrentRow(self.images.index(self.path))
                    self.image_list.blockSignals(False)
                return
            self.save_marks()
            self.load(self.images[row])

    def step_image(self, d):
        """Previous / next image among those shown (the filter hides the others)."""
        if not self.images or self._job is not None:
            return
        rows = [r for r in range(len(self.images)) if not self.image_list.isRowHidden(r)]
        if not rows:
            return
        cur = self.image_list.currentRow()
        later = [r for r in rows if (r > cur if d > 0 else r < cur)]
        if d == 0:
            later = [cur] if cur in rows else rows[:1]
        if later:
            self.image_list.setCurrentRow(later[0] if d >= 0 else later[-1])

    def save_marks(self):
        """Write the current marks to the workspace (also done before switching images)."""
        if self.path is None or self._layer(MARKS) is None or self._ensure_workspace() is None:
            return
        before = self.ws.load_marks(self.path)
        if before is None:
            before = self._loaded_marks  # e.g. the TIFF's own overlay: unchanged means not reviewed yet
        marks = self.marks()
        if len(before) == len(marks) and np.allclose(before[["x", "y"]].to_numpy(float),
                                                     marks[["x", "y"]].to_numpy(float)):
            return
        self.ws.save_marks(self.path, marks, n_channels=self.info.get("n_channels"))
        self._refresh_list()

    def package(self):
        if self._ensure_workspace() is None:
            return self._say("Choose a data folder or open a stack first.")
        self.save_marks()
        dst = self.ws.package()
        self._say(f"Packaged outputs (no raw images, no .pth) into {dst}")

    # ------------------------------------------------------------------ one image
    @loading.while_("Opening the image…")
    def load(self, path):
        self.path = Path(path)
        si = stack.stack_info(self.path)
        self.info = {**si.as_dict(), "n_channels": si.shape[1], "n_slices": si.shape[0], "dtype": si.dtype}
        self._ensure_workspace()
        self.calib = self._calibration(si)
        px, z = self.calib["pixel_um"][0], self.calib["z_um"][0]
        if px:
            self.info.update(pixel_um=px, pixel_um_y=px if self.calib["pixel_um"][1] != "from the file" else si.pixel_um_y)
        if z:
            self.info["z_um"] = z
        for name in [l.name for l in self.viewer.layers]:
            self.viewer.layers.remove(name)
        ch = self.channel.value()
        big = si.gigabytes / si.shape[1] > LAZY_GB
        self.dapi = stack.lazy_dapi(self.path, ch) if big else stack.read_dapi(self.path, ch)
        self.viewer.add_image(self.dapi, name=f"DAPI ({self.path.name})", scale=self._scale(),
                              colormap=self._saved_lut("DAPI", "gray"),
                              contrast_limits=None if not big else _limits(self.dapi))
        if self.other_channels_btn.isChecked():
            self._add_other_channels(big)
        saved = self.ws.load_marks(self.path)
        pts = saved if saved is not None else stack.read_marks(self.path)
        no_slice = int(pts["slice"].isna().sum())
        if no_slice:
            pts = io.fill_brightest_slice(pts, self.dapi)
        self.viewer.add_points(convert.points_to_layer(pts), name=MARKS, scale=self._scale(), size=12,
                               face_color="transparent", border_color="cyan", border_width=0.15,
                               out_of_slice_display=False, ndim=3)
        self.viewer.layers.selection.active = self.viewer.layers[MARKS]
        self._watch_marks()
        self._best_slice = int(np.argmax(self.dapi.reshape(self.dapi.shape[0], -1).mean(1))) if not big else self.dapi.shape[0] // 2
        self.reset_view()
        self.results = pd.DataFrame()
        self._channel_check = None
        self.reviewed_suggestions = io.empty_points()
        self.table.setRowCount(0)
        self.decon = self.ws.load_deconvolved(self.path)
        if self.decon is not None and self.decon.shape != tuple(self.dapi.shape):
            self.decon = None
        self._decon_display()
        for variant in ("raw", "deconvolved"):
            prev = self.ws.load_results(self.path, variant)
            if prev is not None and (variant == "raw" or self.variant() == "deconvolved"):
                self.show_results(prev, save=False, variant=variant)
        self._loaded_marks = pts
        self._fill_check_channels()
        self._fill_cell_sources()
        self._show_saved_cells()
        self.ws.update(self.path, n_marks=len(pts), slices=si.shape[0], channels=si.shape[1],
                       size=f"{si.shape[3]}x{si.shape[2]}")
        self._refresh_list()
        self._show_info()
        self._groups_changed()
        guessed = (f" {no_slice} mark{'s have' if no_slice != 1 else ' has'} no slice in the file: put on the brightest "
                   "slice there, please check." if no_slice else "")
        if px is None:
            self._say(f"{self.path.name} has no pixel size in the file: set it under Image info "
                      "(FIJIDTAcc's sizes and areas are in µm). Shown as 1 px = 1 µm until then." + guessed)
            return
        self._say(f"{self.path.name}: {si.shape[0]} slices, {si.shape[1]} channels ({si.gigabytes:.2f} GB, "
                  f"DAPI only loaded{', slice by slice' if big else ''}), {self.info['pixel_um']:.4f} µm/px, "
                  f"{len(pts)} {'saved' if saved is not None else 'existing'} marks.{guessed}")

    # ------------------------------------------------------------------ other channels and colors
    def _channel_layers(self):
        return [l for l in self.viewer.layers if l.name.startswith(("Ch ", "DAPI − "))]

    def channel_names(self) -> dict[int, str]:
        """What each channel is (e.g. {1: "DIC", 4: "autofluorescence"}), set once per output folder."""
        names = (self.ws.settings.get("channel_names") or {}) if self.ws is not None else {}
        return {int(k): str(v) for k, v in names.items() if v}

    def hidden_channels(self) -> set[int]:
        """Channels left out of the merge (still in the side-by-side picture)."""
        return {int(c) for c in ((self.ws.settings.get("channels_hidden") or []) if self.ws is not None else [])}

    def subtract_channel(self) -> int | None:
        c = self.ws.settings.get("subtract_channel") if self.ws is not None else None
        n = int(self.info.get("n_channels", 0) or 0)
        return int(c) if c and (not n or int(c) <= n) and int(c) != self.channel.value() else None

    def _channel_layer_name(self, c: int, minus: int | None = None) -> str:
        name = self.channel_names().get(c)
        base = f"Ch {c}: {name}" if name else f"Ch {c}"
        return f"{base} − Ch {minus}" if minus else base

    def channel_colors(self) -> dict[int, str]:
        """Every channel's color: what you picked, else colorblind-friendly defaults (DAPI cyan, DIC black
        and white, the others red, magenta or yellow, using the file's own color when it is one of those)."""
        from ..channels import default_colors

        n = int(self.info.get("n_channels", 1) or 1)
        file_colors = stack.file_channel_colors(stack.stack_info(self.path)) if self.path is not None else []
        out = default_colors(n, self.channel.value(), self.channel_names(), file_colors)
        dapi = self.channel.value()
        return {c: self._saved_lut("DAPI" if c == dapi else f"Ch {c}", col) for c, col in out.items()}

    def _subtraction(self, signal_c: int, auto_c: int):
        """(factor, background) for showing channel signal_c minus the autofluorescence channel, estimated
        on the middle slice, or the factor you set."""
        from ..channels import plan_subtraction

        z = int(self.info.get("n_slices") or stack.stack_info(self.path).shape[0]) // 2
        sig = np.asarray(stack.lazy_dapi(self.path, signal_c)[z])
        auto = np.asarray(stack.lazy_dapi(self.path, auto_c)[z])
        k, bg = plan_subtraction(sig, auto, np.asarray(self.dapi[z]) if self.dapi is not None else None)
        fixed = self.ws.settings.get("subtract_factor") if self.ws is not None else None
        return (float(fixed) if fixed else k), bg

    def _add_other_channels(self, big: bool):
        """Every channel except DAPI as its own layer. Fluorescence channels in the merge add up; DIC and
        other transmitted-light channels go underneath in black and white; channels left out of the merge
        are loaded but switched off. With an autofluorescence channel to subtract, the other fluorescence
        channels are shown minus it, and DAPI gets an extra (switched off) look-only layer. DAPI itself
        stays what is analysed."""
        from ..channels import is_transmitted, subtract

        n = int(self.info.get("n_channels", 1))
        dapi_c = self.channel.value()
        others = [c for c in range(1, n + 1) if c != dapi_c]
        names, hidden, colors, auto_c = self.channel_names(), self.hidden_channels(), self.channel_colors(), \
            self.subtract_channel()
        read = (lambda c: stack.lazy_dapi(self.path, c)) if big else (lambda c: stack.read_dapi(self.path, c))
        auto = read(auto_c) if auto_c else None
        self._subtracted = {}
        for c in others:
            under = is_transmitted(names.get(c, ""))
            data, minus = read(c), None
            if auto is not None and c != auto_c and not under:
                k, bg = self._subtraction(c, auto_c)
                data, minus = subtract(data, auto, k, bg), auto_c
                self._subtracted[c] = k
            layer = self.viewer.add_image(data, name=self._channel_layer_name(c, minus), scale=self._scale(),
                                          blending="opaque" if under else "additive", colormap=colors[c],
                                          visible=c not in hidden and c != auto_c,
                                          contrast_limits=None if not big and minus is None else _limits(data))
            if under:  # transmitted light is the backdrop
                self.viewer.layers.move(self.viewer.layers.index(layer), 0)
        dapi = self._dapi_layer()
        if dapi is not None:
            dapi.blending = "additive" if others else "translucent"
            dapi.colormap = colors[dapi_c] if others else self._saved_lut("DAPI", "gray")
            dapi.visible = dapi_c not in hidden
        if auto is not None and self.dapi is not None:
            k, bg = self._subtraction(dapi_c, auto_c)
            self._subtracted[dapi_c] = k
            data = subtract(self.dapi, auto, k, bg)
            self.viewer.add_image(data, name=f"DAPI − Ch {auto_c} (look only)", scale=self._scale(),
                                  blending="additive", colormap=colors[dapi_c], visible=False,
                                  contrast_limits=_limits(data))
        for name in (RESULTS, MARKS):  # points stay on top
            if name in self.viewer.layers:
                self.viewer.layers.move(self.viewer.layers.index(name), len(self.viewer.layers))
        if MARKS in self.viewer.layers:
            self.viewer.layers.selection.active = self.viewer.layers[MARKS]
        return len(others)

    def _dapi_layer(self):
        return next((l for l in self.viewer.layers if l.name.startswith("DAPI (")), None)

    def show_other_channels(self, on: bool = True):
        """Load (or hide) the image's other channels, now and for each image opened afterwards."""
        for l in self._channel_layers():
            self.viewer.layers.remove(l)
        dapi = self._dapi_layer()
        if dapi is not None:
            dapi.blending, dapi.visible = "translucent", True
            dapi.colormap = self._saved_lut("DAPI", "gray")
        if not on or self.path is None:
            return
        n = self._add_other_channels(self.dapi is not None and not isinstance(self.dapi, np.ndarray))
        dapi = self.channel.value()
        note = ""
        if self._subtracted:
            note = (f" Shown minus channel {self.subtract_channel()} (autofluorescence, factor "
                    + ", ".join(f"ch {c}: {k:.2f}" for c, k in self._subtracted.items()) + "), for looking only.")
        self._say(f"Loaded {n} more channel{'s' if n != 1 else ''} as colored layers. DAPI (channel {dapi}) is still "
                  "the one the CNN and FIJIDTAcc use, raw." + note if n else "This image has only the DAPI channel.")

    def set_channel_names(self, names: dict[int, str], hidden=(), colors: dict[int, str] | None = None,
                          subtract: int | None = None, factor: float | None = None):
        """Name the channels (e.g. 1: DIC, 4: autofluorescence), choose which go in the merge, their colors,
        and optionally a channel to subtract from the others (look only). Saved with the output folder, so
        every image in it is shown the same way. DAPI is still the analysed channel, always raw."""
        ws = self._ensure_workspace()
        if ws is None:
            return
        values = dict(channel_names={int(c): str(v).strip() for c, v in names.items() if str(v).strip()},
                      channels_hidden=sorted(int(c) for c in hidden),
                      subtract_channel=int(subtract) if subtract else None,
                      subtract_factor=float(factor) if factor else None)
        if colors:
            luts = dict(ws.settings.get("luts") or {})
            for c, col in colors.items():
                luts["DAPI" if int(c) == self.channel.value() else f"Ch {int(c)}"] = col
            values["luts"] = luts
        ws.save_settings(**values)
        if self.path is not None:
            self._fill_check_channels()
        if self.path is not None and self.other_channels_btn.isChecked():
            self.show_other_channels(True)
        if self.path is not None:
            self._show_info()

    def edit_channels(self):
        """Small window: one row per channel with its name, color and 'in merge' box, plus the
        autofluorescence channel to subtract."""
        n = int(self.info.get("n_channels", 0) or 0) if self.path is not None else 0
        n = max(n, max(self.channel_names(), default=0), 1)
        names, hidden, colors = self.channel_names(), self.hidden_channels(), self.channel_colors()
        dapi = self.channel.value()
        dlg = QDialog(self)
        dlg.setWindowTitle("Channels")
        form = QFormLayout(dlg)
        form.addRow(QLabel("What each channel is, its color and whether it goes in the merge.\nSame for every "
                           "image in this output folder. DIC, brightfield or phase: black and white, underneath."))
        rows = {}
        for c in range(1, n + 1):
            name = QComboBox()
            name.setEditable(True)
            name.addItems(CHANNEL_NAMES)
            name.setCurrentText(names.get(c, ""))
            color = QComboBox()
            color.addItems(list(PLAIN_COLORS))
            color.setCurrentText(colors.get(c, "gray") if colors.get(c, "gray") in PLAIN_COLORS else "gray")
            merge = QCheckBox("in merge")
            merge.setChecked(c not in hidden)
            line = QHBoxLayout()
            line.addWidget(name, 1)
            line.addWidget(color)
            line.addWidget(merge)
            form.addRow(f"Channel {c}" + (" (DAPI, measured)" if c == dapi else ""), line)
            rows[c] = (name, color, merge)
        sub = QComboBox()
        sub.addItem("none", None)
        for c in range(1, n + 1):
            if c != dapi:
                sub.addItem(f"channel {c}" + (f" ({names[c]})" if c in names else ""), c)
        cur = self.subtract_channel()
        if cur:
            sub.setCurrentIndex(max(sub.findData(cur), 0))
        factor = QDoubleSpinBox(minimum=0.0, maximum=50.0, singleStep=0.05, decimals=2)
        factor.setSpecialValueText("auto")
        factor.setValue(float((self.ws.settings.get("subtract_factor") if self.ws is not None else 0) or 0))
        line = QHBoxLayout()
        line.addWidget(sub, 1)
        line.addWidget(QLabel("factor"))
        line.addWidget(factor)
        form.addRow(self._label("Subtract (look only)", "subtract"), line)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        def save():
            self.set_channel_names({c: w[0].currentText() for c, w in rows.items()},
                                   [c for c, w in rows.items() if not w[2].isChecked()],
                                   {c: w[1].currentText() for c, w in rows.items()},
                                   sub.currentData(), factor.value() or None)
            self._say("Channels saved: " + (", ".join(f"{c} = {v}" for c, v in self.channel_names().items())
                                             or "no names") + ".")

        dlg.accepted.connect(save)
        dlg.show()
        self._channels_dialog = dlg
        return dlg

    def channel_panel(self, z: int | None = None, show: bool = True):
        """Every channel of the current slice side by side plus a merge of the channels marked 'in merge',
        with the marks circled. Saved as images/<image>/channels_slice<z>.png; for looking (each panel's
        contrast is stretched on its own)."""
        if self.path is None:
            return self._say("Open a stack first.")
        from ..channels import is_transmitted, plan_subtraction, subtract
        from ..explain import channel_panel

        if z is None:
            z = int(self.viewer.dims.current_step[0]) + 1 if self.viewer.dims.ndim >= 3 else 1
        n = int(self.info.get("n_channels", 1))
        names, dapi, colors, hidden = self.channel_names(), self.channel.value(), self.channel_colors(), \
            self.hidden_channels()
        auto_c = self.subtract_channel()
        raw = {c: np.asarray(stack.lazy_dapi(self.path, c)[z - 1]) for c in range(1, n + 1)}
        fixed = self.ws.settings.get("subtract_factor") if self.ws is not None else None
        planes = []
        for c in range(1, n + 1):
            name = names.get(c) or ("DAPI" if c == dapi else "")
            plane, title = raw[c], None
            if auto_c and c != auto_c and not is_transmitted(name):
                k, bg = plan_subtraction(raw[c], raw[auto_c], raw[dapi])
                k = float(fixed) if fixed else k
                plane = subtract(raw[c], raw[auto_c], k, bg)
                title = f"Ch {c}" + (f": {name}" if name else "") + f" − {k:.2f}× ch {auto_c}"
            color = colors.get(c, "gray")
            planes.append({"channel": c, "name": name, "plane": plane, "title": title,
                           "color": color if color in PLAIN_COLORS else "gray",
                           "merge": c not in hidden and c != auto_c})
        marks = self.marks()
        here = marks[(marks["slice"].astype("Int64").fillna(-1) == z).to_numpy(bool)] if len(marks) else marks
        ws = self._ensure_workspace()
        dst = ws.image_dir(self.path) / f"channels_slice{z}.png"
        channel_panel(planes, dst, self.info.get("pixel_um"), f"{self.path.name}, slice {z}", here)
        if show:
            self._media(dst, "Channels side by side",
                        f"Slice {z}, each channel with its own contrast, then the merge of the channels marked "
                        f"'in merge'. Circles: marks on this slice. Saved to {dst}.")
        return dst

    @staticmethod
    def _lut_key(name: str) -> str:
        if name.startswith("DAPI"):
            return "DAPI"
        m = re.match(r"Ch (\d+)", name)
        return f"Ch {m.group(1)}" if m else name

    def _saved_lut(self, key: str, default: str) -> str:
        luts = (self.ws.settings.get("luts") or {}) if self.ws is not None else {}
        return luts.get(key, default)

    def _refresh_lut_layers(self, *_):
        names = [l.name for l in self.viewer.layers if l.__class__.__name__ == "Image"]
        current = self.lut_layer.currentText()
        self.lut_layer.blockSignals(True)
        self.lut_layer.clear()
        self.lut_layer.addItems(names)
        if current in names:
            self.lut_layer.setCurrentText(current)
        self.lut_layer.blockSignals(False)
        self._lut_layer_picked()

    def _lut_layer_picked(self, *_):
        name = self.lut_layer.currentText()
        if name in self.viewer.layers:
            self.lut.blockSignals(True)
            self.lut.setCurrentText(self.viewer.layers[name].colormap.name)
            self.lut.blockSignals(False)

    def set_lut(self, lut: str, layer: str | None = None):
        """Color lookup table (e.g. fire) for an image layer; remembered per channel in this output folder."""
        name = layer or self.lut_layer.currentText()
        if name not in self.viewer.layers or not lut:
            return
        self.viewer.layers[name].colormap = lut
        if self.ws is not None and not name.startswith(("Filtered: ",)):
            luts = dict(self.ws.settings.get("luts") or {})
            luts[self._lut_key(name)] = lut
            self.ws.save_settings(luts=luts)
        self._lut_layer_picked()

    # ------------------------------------------------------------------ image info
    def _calibration(self, si, path=None) -> dict:
        """Pixel size and z step: set by the user for this image, else from the file, else the
        value the user set for images without one, else unknown (None)."""
        path = path or self.path
        own = self.ws.image_info(path) if self.ws is not None else {}
        default = (self.ws.settings.get("image_defaults") or {}) if self.ws is not None else {}
        in_file = self._file_calibration(si, path)
        out = {}
        for key in ("pixel_um", "z_um"):
            if own.get(key):
                out[key] = (float(own[key]), "set by you")
            elif in_file[key]:
                out[key] = (float(in_file[key]), "from the file")
            elif default.get(key):
                out[key] = (float(default[key]), "set by you for images without one")
            else:
                out[key] = (None, "")
        return out

    def dims_text(self) -> str:
        """e.g. '1296 × 966 px (220 × 164 µm), 22 slices, 4 channels: 1 DIC, 2 DAPI*, 3, 4 autofluorescence; 16-bit'."""
        if self.path is None:
            return ""
        z, c = int(self.info.get("n_slices", 1)), int(self.info.get("n_channels", 1))
        h, w = (self.dapi.shape[1], self.dapi.shape[2]) if self.dapi is not None else (0, 0)
        px = self.calib.get("pixel_um", (None, ""))[0] if getattr(self, "calib", None) else None
        dz = self.calib.get("z_um", (None, ""))[0] if getattr(self, "calib", None) else None
        names, dapi = self.channel_names(), self.channel.value()
        chans = ", ".join(f"{i}" + (f" {names[i]}" if i in names else "") + (" (DAPI, measured)" if i == dapi else "")
                          for i in range(1, c + 1))
        size = f"{w} × {h} px" + (f" ({w * px:.0f} × {h * px:.0f} µm)" if px else "")
        depth = f"{z} slice{'s' if z != 1 else ''}" + (f" × {dz:g} µm = {z * dz:.1f} µm deep" if dz and z > 1 else "")
        bits = np.dtype(self.info.get("dtype", "uint16")).itemsize * 8
        return f"{size}, {depth}, {c} channel{'s' if c != 1 else ''}: {chans}; {bits}-bit"

    def _show_info(self):
        self.dims_label.setText(self.dims_text() or "<span style='color:gray'>– (open an image)</span>")
        for key, row, edit in (("pixel_um", self.pixel_row, self.pixel_edit), ("z_um", self.z_row, self.z_edit)):
            value, src = self.calib.get(key, (None, ""))
            if self.path is None:
                row.label.setText("<span style='color:gray'>– (open an image)</span>")
                continue
            row.set_state(None if value is None else f"{value:.4g}", src)
            edit.blockSignals(True)
            edit.setValue(value or 0.0)
            edit.blockSignals(False)
        self._show_min_area()
        na = self.psf_na.value()
        self.na_row.set_state(f"{na:.2f}" if na else None, "set by you" if na else "")

    def set_calibration(self, key: str, value: float | None):
        """Set (value > 0) or forget (0 / None) this image's pixel size or z step. If the file has
        none, the value is also used for other images without one in this output folder."""
        if self.path is None or self._ensure_workspace() is None:
            return self._say("Open a stack first.")
        value = float(value) if value else None
        si = stack.stack_info(self.path)
        file_has = self._file_calibration(si)[key] is not None
        self.ws.save_image_info(self.path, **{key: None if file_has and value is None else value})
        if not file_has:
            defaults = dict(self.ws.settings.get("image_defaults") or {})
            if value is None:
                defaults.pop(key, None)
            else:
                defaults[key] = value
            self.ws.save_settings(image_defaults=defaults)
        self.save_marks()
        self.load(self.path)

    def _file_calibration(self, si, path=None) -> dict:
        """What the file itself says (None where it says nothing)."""
        no_unit = str(si.unit).lower() in ("pixel", "pixels", "")
        return {"pixel_um": None if no_unit and si.pixel_um == 1.0 else si.pixel_um,
                "z_um": si.z_um if ("spacing" in si.imagej or (stack.is_zarr(path or self.path) and si.z_um != 1.0)) else None}

    def _calibration_overrides(self) -> dict:
        """Pixel size / z step to write into the copy FIJIDTAcc measures, when the file lacks them."""
        return {k: v for k, (v, src) in self.calib.items() if v is not None and src != "from the file"}

    # ------------------------------------------------------------------ batch (many images)
    def batch_images(self) -> list[Path]:
        if self.batch_scope.currentData() == "shown":
            return self.shown_images()
        rows = sorted({i.row() for i in self.image_list.selectedIndexes()})
        return [self.images[r] for r in rows if r < len(self.images)]

    def batch_detect(self):
        """CNN candidates for many images; review them one by one afterwards."""
        paths = self.batch_images()
        if not paths or self._ensure_workspace() is None:
            return self._say("Select images in the list (or choose 'All images shown') first.")
        weights = Path(self.weights.text())
        if not weights.exists():
            return self._say(f"Weights not found: {weights}")
        from ..batch import detect_images

        self.save_marks()
        ws, cfg, ch = self.ws, self.cfg, self.channel.value()
        self._start_job(f"Finding candidates in {len(paths)} images (CNN)",
                        lambda progress: detect_images(ws, paths, weights, cfg, ch, progress),
                        lambda r: self._batch_done(r, "Found candidates in"),
                        cancelled_note="Images finished before the cancel are saved.")

    def batch_measure(self):
        """FIJIDTAcc on the reviewed marks of many images, a chunk of images per Fiji run."""
        paths = self.batch_images()
        if not paths or self._ensure_workspace() is None:
            return self._say("Select images in the list (or choose 'All images shown') first.")
        from ..batch import measure_images

        keep = self.keep_fiji_images.isChecked()
        chosen = self._measure_engine(keep)
        if chosen is None:
            return
        engine, fiji, note = chosen
        if note:
            self._say(note)
        self.save_marks()
        ws = self.ws
        cfg = {**self.cfg, "image": {**self.cfg["image"], "dapi_channel": self.channel.value()},
               "fijidtacc": {**self.cfg.get("fijidtacc", {}), "engine": engine,
                             "saturation_check": self.saturation.currentData()}}

        cals = {p: self._calibration(stack.stack_info(p), p) for p in paths}  # main thread
        mic = self._mic_for_measure(cals=cals)

        def calibration(p):
            c = cals[p]
            if c["pixel_um"][0] is None:
                raise ValueError("pixel size unknown")
            return {k: v for k, (v, src) in c.items() if v is not None and src != "from the file"}

        self._start_job(f"Measuring {len(paths)} images with FIJIDTAcc",
                        lambda progress: measure_images(ws, paths, cfg, fiji, calibration, keep, progress=progress,
                                                        after=mic),
                        lambda r: self._batch_done(r, "Measured"),
                        cancelled_note="Chunks of images finished before the cancel are saved.")

    def _batch_done(self, report, what):
        self._refresh_list()
        if self.path is not None:
            for variant in ("raw",):
                prev = self.ws.load_results(self.path, variant)
                if prev is not None and self.ws.image_id(self.path) in report.done and what == "Measured":
                    self.show_results(prev, save=False, variant=variant)
        if self.compare_window is not None and self.compare_window.isVisible():
            self.compare_window.reload()
        self._say(report.text(what))

    # ------------------------------------------------------------------ groups
    def selected_image_ids(self) -> list[str]:
        rows = sorted({i.row() for i in self.image_list.selectedIndexes()})
        if not rows and self.path is not None:
            return [self.ws.image_id(self.path)] if self.ws is not None else []
        return [self.ws.image_id(self.images[r]) for r in rows if r < len(self.images)] if self.ws else []

    def add_to_group(self, name: str | None = None):
        """Put the selected images (or the open one) into the group typed or picked above."""
        if self._ensure_workspace() is None:
            return self._say("Choose a data folder or open a stack first.")
        name = (name or self.group_pick.currentText()).strip()
        if not name:
            return self._say("Type a group name first, e.g. WT, or WT/replicate 1 for a subgroup.")
        ids = self.selected_image_ids()
        if not ids:
            return self._say("Select images in the list first.")
        try:
            path = self.groups.assign(name, ids)
        except ValueError as e:
            return self._say(str(e))
        self.groups.hold(path)
        self._groups_changed()
        self._say(f"Added {len(ids)} image{'s' if len(ids) != 1 else ''} to {path}.")

    def open_compare(self):
        from .compare import CompareWindow

        self._ensure_workspace()
        if self.compare_window is None:
            self.compare_window = CompareWindow(self)
        else:
            self.compare_window.reload()
        self.compare_window.show()
        self.compare_window.raise_()
        return self.compare_window

    @loading.while_("Opening the review…")
    def open_review(self):
        """The review window: quality, MIC check and selection of each EB; cells and their nuclei."""
        if self._ensure_workspace() is None:
            return self._say("Choose where to save outputs first (the reviews are saved there).")
        from .review import ReviewWindow

        self.save_marks()
        if self.review_window is None:
            self.review_window = ReviewWindow(self)
        else:
            self.review_window.reload()
        self.review_window.show()
        self.review_window.raise_()
        return self.review_window

    def _groups_changed(self):
        """Groups were edited (here or in the compare window): update the picker and label."""
        g = self.groups
        text = self.group_pick.currentText()
        self.group_pick.blockSignals(True)
        self.group_pick.clear()
        if g is not None:
            self.group_pick.addItems(g.paths)
        self.group_pick.setEditText(text)
        self.group_pick.blockSignals(False)
        mine = g.groups_of(self.ws.image_id(self.path)) if g is not None and self.path is not None else []
        self.group_label.setText("This image is in: " + (", ".join(mine) if mine else "–"))
        if self.images and self.ws is not None:
            self._refresh_list()
        if self.compare_window is not None and self.compare_window.isVisible():
            self.compare_window.reload()

    def detect(self):
        if self.path is None:
            return self._say("Open a stack first.")
        weights = Path(self.weights.text())
        if not weights.exists():
            return self._say(f"Weights not found: {weights}")
        from ..detect_cnn import detect_image, load_model, settings_for
        from ..preprocess import dapi_2d, load_dapi_2d, preprocess
        from ..psf import to_camera_dtype

        base, path, ch = self.cfg, self.path, self.channel.value()
        arr = to_camera_dtype(self.decon, self.dapi.dtype) if self.variant() == "deconvolved" else None

        def run(progress):
            model = load_model(weights, int(base["detect"]["patch_size"]))
            cfg = settings_for(model, base)  # a model trained here brings its own preprocessing
            d = cfg["detect"]
            if arr is not None:
                img, _ = dapi_2d(arr, d.get("z_projection", "max"), scaling=d.get("scaling", "legacy"))
            else:
                img, _ = load_dapi_2d(str(path), ch, d.get("z_projection", "max"), scaling=d.get("scaling", "legacy"))
            return detect_image(model, preprocess(img, cfg["preprocess"]), {**cfg, "detect": {**d, "threshold": 0.0}},
                                progress=progress)

        self._weights_used = weights
        self._start_job("Finding candidates (CNN" + (", deconvolved" if arr is not None else "") + ")", run,
                        self._show_candidates)

    def _show_candidates(self, found: pd.DataFrame):
        pts = convert.layer_to_points(np.empty((0, 3)), self.path.name, self.channel.value())
        if len(found):
            pts = pd.DataFrame({"image": self.path.name, "x": found["x"], "y": found["y"],
                                "slice": pd.array([pd.NA] * len(found), dtype="Int64"),
                                "channel": self.channel.value(), "source": "cnn",
                                "confidence": found["confidence"]})
            pts = io.fill_brightest_slice(io.validate_points(pts), np.asarray(self.dapi))
            if self._ensure_workspace() is not None:
                self.ws.save_candidates(self.path, pts, getattr(self, "_weights_used", None))
                self._refresh_list()
        if CANDIDATES in self.viewer.layers:
            self.viewer.layers.remove(CANDIDATES)
        self.viewer.add_points(convert.points_to_layer(pts), name=CANDIDATES, scale=self._scale(), size=14,
                               features=pd.DataFrame({"confidence": pts["confidence"].to_numpy()}),
                               face_color="transparent", border_color="confidence", border_colormap="plasma",
                               border_width=0.15, out_of_slice_display=True, ndim=3)
        self.viewer.layers.selection.active = self.viewer.layers[MARKS]
        self._filter_candidates()

    def _filter_candidates(self):
        layer = self._layer(CANDIDATES)
        if layer is None:
            return
        conf = layer.features["confidence"].to_numpy()
        layer.shown = conf >= self.min_conf.value()
        self._say(f"{int(layer.shown.sum())} of {len(conf)} candidates ≥ {self.min_conf.value():.2f}. "
                  "Accept them, then fix the marks by hand.")

    def accept_candidates(self):
        cand, marks = self._layer(CANDIDATES), self._layer(MARKS)
        if cand is None or marks is None:
            return
        marks.data = np.vstack([marks.data, cand.data[cand.shown]])
        accepted = convert.layer_to_points(cand.data[cand.shown], self.path.name, self.channel.value(), "cnn",
                                           cand.features["confidence"].to_numpy()[cand.shown])
        self.reviewed_suggestions = io.validate_points(pd.concat([self.reviewed_suggestions, accepted], ignore_index=True))
        self.viewer.layers.remove(CANDIDATES)
        self._say(f"{len(marks.data)} marks. Review them, then measure.")

    def _measure_engine(self, keep_images: bool):
        """(engine, Fiji launcher or None, note) for a measurement, or None after telling the user why not."""
        from ..fiji_bridge import engine_for

        fiji = clean_exe(self.fiji.text()) or None  # pasted paths can carry quotes
        engine, note = engine_for(self.cfg, self.engine.currentData(), fiji, keep_images)
        if engine == "fiji" and not fiji:
            self._say("Set the Fiji launcher (ImageJ-win64.exe / ImageJ-linux64) first, or measure with Python.")
            return None
        if engine == "fiji" and self.saturation.currentData() != "box":
            self._say("Fiji can only look for saturated pixels in the whole EB box. Set 'Saturated pixels in' to EB box, "
                      "or measure with Python"
                      + (" and untick Keep FIJIDTAcc's EB images." if keep_images else "."))
            return None
        return engine, fiji, note

    def _saturation_changed(self, *_):
        """Used by the next measurement; results already made keep the check they were made with."""
        if self.ws is not None:
            self.ws.save_settings(saturation_check=self.saturation.currentData())
        if self.results is not None and len(self.results):
            self._say("Saved. Measure again to use it: the results shown were made with the choice before.")

    def save_premarked(self, dst: str | None = None):
        if self.path is None:
            return
        if not dst:
            dst, _ = QFileDialog.getSaveFileName(self, "Save premarked TIFF", str(self.path.with_name(self.path.stem + "_marked.tif")), "TIFF (*.tif)")
            if not dst:
                return
        overlay.write_premarked(self.path, dst, self.marks(), self.channel.value(), **self._calibration_overrides())
        self._say(f"Saved {len(self.marks())} marks into {dst}. FIJIDTAcc can open it as a premarked image.")

    def measure(self):
        if self.path is None:
            return self._say("Open a stack first.")
        if self.calib.get("pixel_um", (None,))[0] is None:
            return self._say("Pixel size is unknown: set it under Image info first (FIJIDTAcc measures in µm).")
        marks = self.marks()
        if marks.empty:
            return self._say("No marks to measure.")
        from ..fiji_bridge import measured_copy, run_measure

        chosen = self._measure_engine(self.keep_fiji_images.isChecked())
        if chosen is None:
            return
        engine, fiji, note = chosen
        self.save_marks()
        name = self.path.name if not stack.is_zarr(self.path) else self.path.name.split(".")[0] + ".tif"
        variant = self.variant()
        cfg = {**self.cfg, "image": {**self.cfg["image"], "dapi_channel": self.channel.value()},
               "fijidtacc": {**self.cfg.get("fijidtacc", {}), "saturation_check": self.saturation.currentData()}}
        if variant == "deconvolved":
            # deconvolution makes peaks brighter than the camera's limit; saturation is a property of
            # the raw data, so it is not flagged again here
            cfg["fijidtacc"]["saturated_value"] = 65535
        ws, src, ch, decon = self.ws, self.path, self.channel.value(), self.decon
        keep_images = self.keep_fiji_images.isChecked()
        calib = self._calibration_overrides()  # a pixel size the user set goes into the measured copy
        self._ensure_workspace()
        ws = self.ws
        mic = self._mic_for_measure(decon if variant == "deconvolved" else None)

        def run(progress):
            work = Path(tempfile.mkdtemp(prefix="ebmn_"))  # local temp: Fiji never writes to the network drive
            try:
                img_dir, out_dir = work / "images", work / "results"
                cfg_run = cfg
                if variant == "deconvolved":
                    from ..psf import write_stack_with_dapi

                    write_stack_with_dapi(src, img_dir / name, decon, ch, marks, **calib)
                else:
                    cfg_run = measured_copy(cfg, engine, src, img_dir / name, marks, **calib)
                r = run_measure(cfg_run, img_dir, out_dir, fiji, engine=engine, keep_images=keep_images,
                                progress=progress)
                tables = sorted(out_dir.glob("*.csv"))
                if not tables:
                    raise RuntimeError(f"FIJIDTAcc wrote no table.\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
                table = io.read_fijidtacc_table(tables[0])
                dst = ws.fijidtacc_dir(src, variant)
                skip = None if keep_images else shutil.ignore_patterns("*.tif", "*.tiff")
                shutil.copytree(out_dir, dst, dirs_exist_ok=True, ignore=skip)
                for d in sorted(dst.rglob("*"), reverse=True):  # folders left empty by skipped images
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                (dst / "fiji_log.txt").write_text(r.stdout + "\n" + r.stderr)
                if mic is not None:  # mitotic micronuclei: a signal in the check channel = bad EB
                    table = mic(src, table)
                if variant == "raw":  # every EB's box, slices, channels and selection mask (images/<id>/eb_stacks)
                    from ..batch import save_eb_stacks

                    why = save_eb_stacks(ws, src, table, cfg, calib)
                    if why:
                        print(why)
                return table
            finally:
                shutil.rmtree(work, ignore_errors=True)  # also after an error or Cancel

        if note:
            self._say(note)
        how = "in Python" if engine == "python" else "in Fiji"
        self._start_job(f"Measuring {len(marks)} marks with FIJIDTAcc {how} ({variant})", run,
                        lambda t: self._measured(t, variant), indeterminate=True)
        if self.show_while_measuring.isChecked() and self._job is not None:
            self._preview_while_measuring(marks)

    def _measured(self, table: pd.DataFrame, variant: str):
        self.show_results(table, variant=variant)
        if self._preview_dialog is not None:
            self._preview_dialog.close()
            self._preview_dialog = None
        if not table.empty and (self.make_gallery.isChecked() or self.explain_all.isChecked()):
            every = self.explain_all.isChecked()
            before = self._then  # a step someone queued after this measurement (e.g. the review window) runs first

            def then():
                if before is not None:
                    before()
                self.make_eb_pictures(every_eb=every)

            self._then = then

    def show_results(self, table: pd.DataFrame, save: bool = True, variant: str = "raw"):
        self.results = table
        self.result_variant = variant
        if save and self.path is not None and self._ensure_workspace() is not None:
            self.ws.save_results(self.path, table, variant)
            self._refresh_list()
            self._review_follows()
        data, features, colors, sizes = convert.results_layer(table, self.info.get("pixel_um", 1.0))
        if RESULTS in self.viewer.layers:
            self.viewer.layers.remove(RESULTS)
        self.viewer.add_points(data, name=RESULTS, scale=self._scale(), size=sizes, features=features,
                               face_color="transparent", border_color=colors, border_width=0.1,
                               out_of_slice_display=False, ndim=3)
        self.table.setRowCount(len(table))
        for i, r in enumerate(table.itertuples(index=False)):
            row = table.iloc[i]
            vals = [row["Mark"], row["Quality"], f"{float(row['Area']):.3f}",
                    f"{float(row['circularity']):.3f}" if "circularity" in table else "", row["Slice"]]
            for j, v in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(str(v)))
        check = self.ws.image_dir(self.path) / "channel_check.csv" if self.ws is not None and self.path is not None else None
        if save and "MIC check" not in table:
            self._channel_check = None  # new measurement: the old check no longer matches
            if check is not None and check.exists():
                check.unlink()
        elif check is not None and check.exists():
            self._channel_check = pd.read_csv(check)
        self._mark_flagged_rows()
        text = convert.summary(table)
        other = "deconvolved" if variant == "raw" else "raw"
        prev = self.ws.load_results(self.path, other) if self.ws is not None and self.path is not None else None
        if variant == "deconvolved" or prev is not None:
            text = f"[{variant}] {text}" + (f"\n[{other}] {convert.summary(prev)}" if prev is not None else "")
        self._say(text)

    # ------------------------------------------------------------------ cells: EBs per cell
    def _fill_cell_sources(self):
        """Whole cells (with a DIC channel; the default then), DAPI (stretched), then the image's other channels
        (DIC by its texture, others as fluorescence)."""
        from ..channels import dic_channel, is_transmitted

        keep = self.cell_source.currentData() if self._cell_source_picked else None
        self.cell_source.blockSignals(True)
        self.cell_source.clear()
        names = self.channel_names()
        if dic_channel(names, int(self.info.get("n_channels", 1) or 1), self.channel.value()):
            self.cell_source.addItem("Whole cells (DIC edge, one per MAC)", ("whole", None))
        self.cell_source.addItem("DAPI (stretched)", ("dapi", None))
        for c in range(1, int(self.info.get("n_channels", 1) or 1) + 1):
            if c == self.channel.value():
                continue
            name = names.get(c, "")
            mode = "dic" if is_transmitted(name) else "fluorescence"
            self.cell_source.addItem(f"Ch {c}{': ' + name if name else ''} ({'DIC texture' if mode == 'dic' else 'fluorescence'})",
                                     (mode, c))
        if self.ws is not None:
            from ..masks import is_idmodel

            for f in sorted(self.ws.models_dir.glob("*.pth"), reverse=True):
                if is_idmodel(f, "cell"):
                    self.cell_source.addItem(f"Trained cell model: {f.stem}", ("model", str(f)))
        i = self.cell_source.findData(keep) if keep else 0
        self.cell_source.setCurrentIndex(max(i, 0))
        self.cell_source.blockSignals(False)

    def _cells_cfg(self) -> dict:
        mode, c = self.cell_source.currentData() or ("dapi", None)
        return {**self.cfg, "cells": {**(self.cfg.get("cells") or {}), "outline": mode,
                                      "outline_model" if mode == "model" else "outline_channel": c}}

    def find_cells(self):
        """Outline the cells of the open image (a background job); fix them, then Save cells."""
        if self.path is None:
            return self._say("Open a stack first.")
        if not self.keep_outlines():
            return
        px = self.info.get("pixel_um")
        if not px or self.calib.get("pixel_um", (None,))[0] is None:
            return self._say("Set the pixel size under Image info first (cell sizes are in µm).")
        from .. import cells

        cfg, dapi, path = self._cells_cfg(), self.dapi, self.path
        c = cells.outline_channel(cfg, self.channel_names(), int(self.info.get("n_channels", 1) or 1), self.channel.value())

        def run(progress):
            other = stack.read_dapi(path, int(c)) if c else None
            return cells.find_cells(dapi, px, cfg, other, return_signal=True)

        self._start_job("Finding cells", run, self._show_cells, indeterminate=True)

    def _show_cells(self, found, saved: bool = False):
        labels, signal = found if isinstance(found, tuple) else (found, None)
        for name in (CELLS, CELL_SIGNAL, CELL_COUNTS, *(n for n, _ in NUCLEI.values())):
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        sc = self._scale()[1:]
        if signal is not None:
            self.viewer.add_image(signal, name=CELL_SIGNAL, scale=sc, colormap="gray", opacity=0.6, visible=False)
        lay = self.viewer.add_labels(np.asarray(labels).astype(np.int32), name=CELLS, scale=sc, opacity=0.5)
        self._cells_base = np.array(lay.data, copy=True)  # to see what was changed by hand since
        self._cells_new = not saved  # found just now: numbers may differ from the saved cells'
        lay.contour = 2  # outlines only, so the EBs inside stay visible
        lay.brush_size = 15
        self._update_cell_counts()
        if MARKS in self.viewer.layers:  # keep the marks on top and active
            self.viewer.layers.move(self.viewer.layers.index(MARKS), len(self.viewer.layers) - 1)
            self.viewer.layers.selection.active = self.viewer.layers[MARKS]
        n = int(np.asarray(labels).max())
        self.cells_note.setText(
            f"{n} cells{' (saved)' if saved else ''}. To fix: select the 'Cells' layer; paint (brush) adds to the "
            f"selected cell number, fill (bucket) recolours a cell, 0 erases; a new number makes a new cell. "
            f"Then Save cells + count EBs.")

    def cell_points(self, done: bool = False):
        """Points around the outline of the cell picked on the Cells layer (its selected label); dragging them
        reshapes it on the layer. Done takes the points away and keeps the shape (Save cells saves it)."""
        lay = self._layer(CELLS)
        if lay is None:
            return self._say("Find cells first.")
        if done:
            outline.stop(self)
            self._update_cell_counts()
            return self.cells_note.setText("Outline kept on the 'Cells' layer. Save cells + count EBs saves it.")
        cell = int(lay.selected_label)
        if outline.start(self, cell) is None:
            return self._say(f"Cell {cell} is not on the 'Cells' layer: select the Cells layer and pick the cell's "
                             "number (or click it with the colour picker), then try again.")
        self.cells_note.setText(f"Cell {cell}: {outline.HELP} Then Done, and Save cells + count EBs.")

    def outlines_changed(self) -> bool:
        """Were cell outlines changed by hand (painted, dragged, drawn) and not saved yet?"""
        from .review import DRAW_LAYER

        lay, drawn = self._layer(CELLS), self._layer(DRAW_LAYER)
        if lay is None:
            return False
        base = getattr(self, "_cells_base", None)
        return (drawn is not None and len(drawn.data) > 0) or (base is not None and not np.array_equal(lay.data, base))

    def ask_outlines(self) -> str:
        """Unsaved outline changes are about to be lost: ``save``, ``discard`` or ``cancel``."""
        from qtpy.QtWidgets import QMessageBox

        box = QMessageBox(QMessageBox.Warning, "Outlines not saved",
                          f"You changed cell outlines on {self.path.name} and have not saved them.",
                          QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, self.review_window or self)
        box.setInformativeText("Save them, throw them away, or cancel and go back to them?")
        box.setDefaultButton(QMessageBox.Save)
        r = box.exec_() if hasattr(box, "exec_") else box.exec()
        return {QMessageBox.Save: "save", QMessageBox.Discard: "discard"}.get(r, "cancel")

    def keep_outlines(self) -> bool:
        """Before anything that would drop unsaved outline changes, or call them right: ask. False = cancelled,
        or they could not be saved: do nothing."""
        if not self.outlines_changed():
            return True
        what = self.ask_outlines()
        if what == "cancel":
            return False
        if what == "save":
            self.save_cells()
            return not self.outlines_changed()
        self.drop_outlines()
        return True

    def drop_outlines(self):
        """The outlines as they were last saved."""
        from .review import DRAW_LAYER

        outline.stop(self, undo=True)
        if self._layer(DRAW_LAYER) is not None:
            self.viewer.layers.remove(DRAW_LAYER)
        if self._layer(CELLS) is not None and getattr(self, "_cells_base", None) is not None:
            self._layer(CELLS).data = self._cells_base.copy()

    def outlines_failed(self, error: Exception):
        """Saving outlines did not work: say so in front of everything. They stay on the Cells layer."""
        from qtpy.QtWidgets import QMessageBox

        QMessageBox.critical(self.review_window or self, "Outlines NOT saved",
                             f"The cell outlines of {self.path.name if self.path else 'this image'} could not be "
                             f"saved:\n{error}\n\nThey are still on screen. Close any other program that has cells.tif or "
                             "cells.csv open (Fiji, Excel), then save again.")

    def cells_now_saved(self, labels):
        """The Cells layer shows ``labels`` as they are on disk: nothing unsaved."""
        lay = self._layer(CELLS)
        if lay is not None:
            lay.data = np.asarray(labels).astype(np.int32)
            self._cells_base = np.array(lay.data, copy=True)
            self._cells_new = False

    def _update_cell_counts(self, table: pd.DataFrame | None = None):
        """A text label on each cell: how many marks are in it (flagged cells in orange)."""
        from .. import cells

        lay = self._layer(CELLS)
        if lay is None:
            return None
        labels = np.asarray(lay.data)
        if table is None:
            table = cells.cell_table(labels, self.info.get("pixel_um", 1.0), self.marks())
        if CELL_COUNTS in self.viewer.layers:
            self.viewer.layers.remove(CELL_COUNTS)
        if not len(table):
            return table
        pts = np.c_[table["y"].to_numpy(float) - 0.5, table["x"].to_numpy(float) - 0.5]
        n = table["ebs_good"].where(table["ebs_good"].notna(), table["ebs_marked"]) if "ebs_good" in table else table["ebs_marked"]
        flag = table["flag"].fillna("").astype(str)
        text = [f"{int(c)}: {int(k)} EB" + (" ⚑" if f else "") for c, k, f in zip(table["cell"], n, flag)]
        self.viewer.add_points(pts, name=CELL_COUNTS, scale=self._scale()[1:], size=1, face_color="transparent",
                               border_width=0, features={"text": text, "flagged": flag != ""},
                               text={"string": "{text}", "color": "yellow", "size": 10},
                               blending=outline.ON_TOP)
        return table

    def save_cells(self):
        """Save the (fixed) outlines and count each cell's EBs: marks, and FIJIDTAcc's good EBs if measured."""
        lay = self._layer(CELLS)
        if self.path is None or lay is None:
            return self._say("Find cells first.")
        if self._ensure_workspace() is None:
            return self._say("Choose where to save outputs first.")
        from .. import cells
        from .review import DRAW_LAYER

        outline.stop(self)  # the cell numbers can change below; the points' cell would be stale
        drawn = self._layer(DRAW_LAYER)
        if drawn is not None:  # 'Redraw…' in the review window: the drawing is that cell's outline
            c = drawn.metadata.get("ebmn_cell")
            if len(drawn.data) and c:
                lay.data = cells.polygon(np.asarray(lay.data), int(c), np.asarray(drawn.data[-1])[:, -2:]).astype(np.int32)
            self.viewer.layers.remove(DRAW_LAYER)
        self.save_marks()
        px = self.info.get("pixel_um", 1.0)
        labels = np.asarray(lay.data)
        dapi = self.dapi if not hasattr(self.dapi, "compute") else cells.projection(self.dapi, "max")
        before, _ = self.ws.load_cells(self.path)
        fresh = before is None or getattr(self, "_cells_new", True)
        # saved cells keep their numbers, so their reviews stay theirs; cells found again get 1..n and the
        # reviews go with them
        try:
            table = self.ws.save_cells(self.path, labels, px, self.marks(), dapi, self._cells_cfg(), relabel=fresh,
                                       follow=fresh)
        except OSError as e:  # a full disk, or the file is open in another program
            return self.outlines_failed(e)
        saved, _ = self.ws.load_cells(self.path)
        if before is not None and not fresh:
            from ..review import Review

            Review(self.ws).cells_painted(self.ws.image_id(self.path), before, saved)
        self.cells_now_saved(saved)
        self._update_cell_counts(table)
        sm = cells.summary(table)
        counted = "good EBs (FIJIDTAcc)" if sm["counted"] == "ebs_good" else "marked EBs"
        outside = table.attrs.get("ebs_in_no_cell", 0)
        self.cells_note.setText(
            f"Saved {len(table)} cells ({sm['cells_flagged']} flagged: edge, merged or odd size; left out of stats). "
            f"{sm['ebs_per_cell']:.2f} {counted} per cell, {sm['pct_cells_with_eb']:.0f}% of cells have one, "
            f"at most {sm['max_ebs_in_a_cell']} in a cell." + (f" {outside} marks are in no cell." if outside else ""))
        self._refresh_list()
        if self.compare_window is not None and self.compare_window.isVisible():
            self.compare_window.refresh(recollect=True)
        self._review_follows()
        return table

    def _review_follows(self):
        """The open review window shows what was measured or saved here."""
        if self.review_window is not None and self.review_window.isVisible() and self._then is None:
            self.review_window.reload(keep_place=True)

    def _show_saved_cells(self):
        if self.ws is None or self.path is None:
            return
        labels, table = self.ws.load_cells(self.path)
        for name in (CELLS, CELL_SIGNAL, CELL_COUNTS, *(n for n, _ in NUCLEI.values())):
            if labels is None and name in self.viewer.layers:
                self.viewer.layers.remove(name)
        if labels is not None and labels.shape == tuple(self.dapi.shape[1:]):
            self._show_cells(labels, saved=True)
            if table is not None:
                self._update_cell_counts(table)
            self._show_nuclei()

    def _show_nuclei(self):
        """The MACs and MICs FIJIDTA outlined (:mod:`ebmn.whole`), if this image has them: outlines, only to look at."""
        from napari.utils.colormaps import DirectLabelColormap

        from ..whole import load_labels

        for key, (name, color) in NUCLEI.items():
            found = load_labels(self.ws, self.path, key, self.dapi.shape[1:])
            if found is None:
                continue
            lay = self.viewer.add_labels(found.astype(np.int32), name=name, scale=self._scale()[1:],
                                         colormap=DirectLabelColormap(color_dict={None: color, 0: "transparent"}))
            lay.contour, lay.editable = 1, False
        for top in (CELLS, MARKS):  # what is painted on or clicked stays the active one
            if top in self.viewer.layers:
                self.viewer.layers.selection.active = self.viewer.layers[top]

    def batch_whole(self):
        """Measure every saved cell with its MAC, MICs and EBs in many images (outlines are only read)."""
        paths = self.batch_images()
        if not paths or self._ensure_workspace() is None:
            return self._say("Select images in the list (or choose 'All images shown') first.")
        if not self.keep_outlines():
            return
        from ..batch import whole_images

        self.save_marks()
        ws, cfg, ch = self.ws, self._cells_cfg(), self.channel.value()
        cals = {p: self._calibration(stack.stack_info(p), p) for p in paths}  # main thread

        def done(r):
            self._batch_done(r, "Measured the cells, MACs, MICs and EBs of")
            self._show_saved_cells()
            self._review_follows()
            self.cells_note.setText(f"One row per cell, with its MAC, MICs and EBs: {ws.results_dir / 'whole_cells.csv'}")

        self._start_job(f"Measuring whole cells in {len(paths)} images",
                        lambda progress: whole_images(ws, paths, cfg, ch, lambda p: cals[p]["pixel_um"][0], progress=progress),
                        done, cancelled_note="Images finished before the cancel are saved.")

    def batch_cells(self):
        """Outline cells and count EBs per cell in many images (images with saved cells are kept)."""
        paths = self.batch_images()
        if not paths or self._ensure_workspace() is None:
            return self._say("Select images in the list (or choose 'All images shown') first.")
        from ..batch import cells_images

        self.save_marks()
        ws, cfg, ch = self.ws, self._cells_cfg(), self.channel.value()
        cals = {p: self._calibration(stack.stack_info(p), p) for p in paths}  # main thread

        def done(r):
            self._batch_done(r, "Outlined cells in")
            self._show_saved_cells()

        self._start_job(f"Finding cells in {len(paths)} images",
                        lambda progress: cells_images(ws, paths, cfg, ch, lambda p: cals[p]["pixel_um"][0],
                                                      progress=progress),
                        done, cancelled_note="Images finished before the cancel are saved.")

    # ------------------------------------------------------------------ pictures from the user's own data
    def _explain_inputs(self):
        """(DAPI stack of the measured variant, pixel µm, z µm, output folder) or None with a message."""
        if self.results.empty or self.path is None:
            self._say("Measure first: these pictures show FIJIDTAcc's results.")
            return None
        px = self.calib.get("pixel_um", (None,))[0]
        if px is None:
            self._say("Pixel size is unknown: set it under Image info first.")
            return None
        dapi = self.decon if self.result_variant == "deconvolved" and self.decon is not None else self.dapi
        out = (self.ws.image_dir(self.path) if self._ensure_workspace() is not None else
               Path(tempfile.mkdtemp(prefix="ebmn_explain_"))) / "explain"
        return dapi, float(px), self.calib.get("z_um", (None,))[0], out

    def _mic_gif_args(self) -> dict:
        """explain_gif's extra step for the mitotic-MIC channel, when the check is on and the image has it."""
        mic = self.mic_settings()
        if mic is None or self.path is None or mic[0] > int(self.info.get("n_channels", 1) or 1):
            return {}
        c, ratio = mic
        return {"check_stack": stack.lazy_dapi(self.path, c), "check_channel": c,
                "check_name": self.channel_names().get(c, ""), "ratio": ratio}

    def _explain_cfg(self):
        return {"fijidtacc": {**explain_defaults(), **self.cfg.get("fijidtacc", {})}}

    def explain_selected(self, row: int | None = None):
        """Animate how FIJIDTAcc measured the EB selected in the table (or the first one)."""
        inputs = self._explain_inputs()
        if inputs is None:
            return None
        from .. import explain

        dapi, px, z_um, out = inputs
        if row is None:
            sel = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
            row = sel[0].row() if sel else max(self.table.currentRow(), 0)
        r = self.results.iloc[row]
        suffix = "_deconvolved" if self.result_variant == "deconvolved" else ""
        dst = out / f"EB{int(r['Mark'])}{suffix}.gif"
        cfg, mic = self._explain_cfg(), self._mic_gif_args()

        def run(progress):
            return explain.explain_gif(dapi, r, px, dst, cfg, z_um, stack_3d=True, **mic)

        def done(path):
            self._say(f"How EB #{int(r['Mark'])} was measured: {path}")
            self._media(path, f"EB #{int(r['Mark'])}: how FIJIDTAcc measured it",
                        "Slices searched, the z-stack in 3D, the 8 derivative lines, the threshold as a plane, the quality "
                        "check" + (", the mitotic micronucleus check" if mic else "") + " and the result. "
                        "Numbers are FIJIDTAcc's own.")

        self._start_job(f"Drawing EB #{int(r['Mark'])}", run, done, indeterminate=True)
        return dst

    def figure_rows(self) -> pd.DataFrame:
        """The EBs for a figure: the rows selected in the table, else up to 4 good EBs in mark order."""
        sel = sorted({i.row() for i in self.table.selectionModel().selectedRows()}) if self.table.selectionModel() else []
        if sel:
            return self.results.iloc[sel]
        good = self.results[self.results["Quality"].astype(str).str[:1] == "G"]
        return (good if len(good) else self.results).head(4)

    def eb_figure(self, show: bool = True):
        """Figure in the style of a paper panel: one column per EB (selected rows, else up to 4 good ones),
        a row per channel in the merge in black and white, then the merge, each with an enlarged inset.
        Saved as images/<image>/explain/eb_figure.png (PNG, 200 dpi)."""
        inputs = self._explain_inputs()
        if inputs is None:
            return None
        from ..channels import is_transmitted
        from ..explain import eb_figure

        _, px, _, out = inputs
        rows = self.figure_rows()
        dapi_c, names, colors, hidden = self.channel.value(), self.channel_names(), self.channel_colors(), \
            self.hidden_channels()
        n = int(self.info.get("n_channels", 1))
        chans = [dapi_c] + [c for c in range(1, n + 1) if c != dapi_c and c not in hidden
                            and not is_transmitted(names.get(c, "")) and c != self.subtract_channel()]
        channels = [{"channel": c, "name": names.get(c) or ("DAPI" if c == dapi_c else f"Ch {c}"),
                     "color": colors.get(c, "gray") if colors.get(c) in PLAIN_COLORS else "gray"} for c in chans]
        columns = []
        for _, r in rows.iterrows():
            z = min(max(int(r["Slice"]), 1), int(self.dapi.shape[0]))
            planes = {c: (np.asarray(self.dapi[z - 1]) if c == dapi_c else np.asarray(stack.lazy_dapi(self.path, c)[z - 1]))
                      for c in chans}
            others = self.results[(self.results["Mark"] != r["Mark"])]
            columns.append({"planes": planes, "x": r["Center X"], "y": r["Center Y"],
                            "label": f"EB #{int(r['Mark'])}, {float(r['Area']):.2f} µm²",
                            "arrows": list(zip(others["Center X"].astype(float), others["Center Y"].astype(float)))})
        dst = out / "eb_figure.png"
        eb_figure(columns, channels, dst, px, context_um=self.context_um() or 20.0, title=self.path.name,
                  colored=self.figure_color.currentIndex() == 1)
        self._say(f"EB figure ({len(columns)} EBs, channels {', '.join(str(c) for c in chans)}): {dst}")
        if show:
            self._media(dst, "EB figure", "One column per EB, each channel in black and white, then the merge. "
                        "Arrowheads: other measured EBs in view. Same display range for every column of a channel.")
        return dst

    def _gallery_context_changed(self, *_):
        if self.ws is not None:
            self.ws.save_settings(gallery_context_um=self.gallery_context.currentData())

    def context_um(self) -> float | None:
        return self.gallery_context.currentData() or None

    def show_gallery(self):
        """Measured: every EB as tiles, largest first, with FIJIDTAcc's outline and area. Not measured
        yet: every mark on its slice, for review."""
        if self.results.empty:
            return self.marks_gallery()
        return self.make_eb_pictures(every_eb=False)

    def marks_gallery(self):
        """Every mark as a tile on its own slice (with context if chosen), to review them side by side."""
        if self.path is None or self.dapi is None:
            return self._say("Open a stack first.")
        marks = self.marks()
        if marks.empty:
            return self._say("No marks yet.")
        px = self.calib.get("pixel_um", (None,))[0]
        if px is None:
            return self._say("Pixel size is unknown: set it under Image info first.")
        from .. import explain

        out = (self.ws.image_dir(self.path) if self._ensure_workspace() is not None else
               Path(tempfile.mkdtemp(prefix="ebmn_explain_"))) / "explain" / "marks_gallery.png"
        dapi, cfg, ctx, title = self.dapi, self._explain_cfg(), self.context_um(), self.path.stem

        def run(progress):
            return explain.marks_gallery(dapi, marks, float(px), out, cfg, title, ctx)

        self._start_job("Drawing the marks", run, lambda p: self._media(
            p, f"Marks: {title}", "Every mark on its slice, for review. Measure to see FIJIDTAcc's outlines."),
            indeterminate=True)
        return out

    def make_eb_pictures(self, every_eb: bool = False):
        inputs = self._explain_inputs()
        if inputs is None:
            return None
        from .. import explain

        dapi, px, z_um, out = inputs
        table, cfg = self.results.copy(), self._explain_cfg()
        suffix = "_deconvolved" if self.result_variant == "deconvolved" else ""
        dst = out / f"eb_gallery{suffix}.png"
        title = self.path.stem
        ctx, mic = self.context_um(), self._mic_gif_args()

        def run(progress):
            explain.gallery({None: dapi}, table, px, dst, cfg, title=title, z_um=z_um, context_um=ctx)
            if every_eb:
                for i, (_, r) in enumerate(table.iterrows()):
                    progress(i, len(table))
                    explain.explain_gif(dapi, r, px, out / f"EB{int(r['Mark'])}{suffix}.gif", cfg, z_um, **mic)
            return dst

        def done(path):
            more = f" and {len(table)} animations" if every_eb else ""
            self._say(f"EB gallery{more} saved in {path.parent}")
            self._media(path, f"EB gallery: {title}", "Every measured EB, largest first. Click a row and "
                        "<b>Explain selected EB</b> to see how one was measured.")

        self._start_job("Drawing the EB gallery" + (" and every EB" if every_eb else ""), run, done,
                        indeterminate=not every_eb)
        return dst

    # ------------------------------------------------------------------ EBs in the other channels
    def default_check_channel(self) -> int | None:
        """The channel to check EBs in: what was picked for this output folder, else the first fluorescence
        channel that is not DAPI, autofluorescence or transmitted light (channel 3 in Lee lab stacks)."""
        from ..channels import is_autofluorescence, is_transmitted

        n = int(self.info.get("n_channels", 1) or 1)
        saved = self.ws.settings.get("check_channel", "auto") if self.ws is not None else "auto"
        if saved != "auto":
            return int(saved) if saved and 1 <= int(saved) <= n else None
        names, dapi = self.channel_names(), self.channel.value()
        for c in range(1, n + 1):
            nm = names.get(c, "")
            if c != dapi and not is_transmitted(nm) and not is_autofluorescence(nm) and c != self.subtract_channel():
                if c == 1 and not nm and n >= 3:  # Lee lab: channel 1 is DIC even when unnamed
                    continue
                return c
        return None

    def _fill_check_channels(self):
        n = int(self.info.get("n_channels", 1) or 1)
        self.check_channel.blockSignals(True)
        self.check_channel.clear()
        self.check_channel.addItem("none", 0)
        names = self.channel_names()
        for c in range(1, n + 1):
            if c != self.channel.value():
                self.check_channel.addItem(f"ch {c}" + (f": {names[c]}" if c in names else ""), c)
        cur = self.default_check_channel() or 0
        self.check_channel.setCurrentIndex(max(self.check_channel.findData(cur), 0))
        if self.ws is not None:
            self.check_ratio.blockSignals(True)
            self.check_ratio.setValue(float(self.ws.settings.get("check_ratio", 1.5)))
            self.check_ratio.blockSignals(False)
            self.mic_check.blockSignals(True)
            self.mic_check.setChecked(bool(self.ws.settings.get("mic_check", True)))
            self.mic_check.blockSignals(False)
        self.check_channel.blockSignals(False)
        self._mark_flagged_rows()

    def _check_settings_changed(self, *_):
        if self.ws is not None and self.check_channel.count():
            self.ws.save_settings(check_channel=int(self.check_channel.currentData() or 0),
                                  check_ratio=float(self.check_ratio.value()))
            self._reapply_mic_check()
        self._mark_flagged_rows()

    def mic_settings(self) -> tuple[int, float] | None:
        """(channel, ratio) when the mitotic-MIC check is used when measuring, else None."""
        c = int(self.check_channel.currentData() or 0) if self.check_channel.count() else 0
        if not self.mic_check.isChecked() or not c or c == self.channel.value():
            return None
        return c, float(self.check_ratio.value())

    def _mic_check_toggled(self, on: bool):
        if self.ws is not None:
            self.ws.save_settings(mic_check=bool(on))
        self._reapply_mic_check()

    def _reapply_mic_check(self):
        """Channel, ratio or the option changed: redo (or undo) the MIC check on the shown results from the saved
        channel check, starting from FIJIDTAcc's own verdicts. Without a channel check the table stays as it is."""
        from .. import explain

        if self.results is None or self.results.empty:
            return self._mark_flagged_rows()
        mic = self.mic_settings()
        had = "MIC check" in self.results
        if mic is not None and self._channel_check is not None and not self._channel_check.empty:
            t = explain.apply_mic_check(self.results, self._channel_check, *mic)
        elif had:
            t = explain.undo_mic_check(self.results)
        else:
            return self._mark_flagged_rows()
        if self.ws is not None and self.path is not None:
            self.ws.save_results(self.path, t, self.result_variant)
        self.show_results(t, save=False, variant=self.result_variant)

    def _mic_for_measure(self, dapi=None, cals: dict | None = None):
        """A function (path, table) -> table that runs the mitotic-MIC check after FIJIDTAcc, or None."""
        mic = self.mic_settings()
        if mic is None or int(self.info.get("n_channels", 1) or 1) < 2:
            return None
        from ..batch import mic_check_image

        ws, cfg, d, here = self.ws, self._explain_cfg(), self.channel.value(), self.path
        cal = dict(cals or {})

        def run(path, table):
            c = cal.get(path) or self._calibration(stack.stack_info(path), path)
            px, z = c["pixel_um"][0], c["z_um"][0]
            if px is None:
                return table
            save = ws.image_dir(path) / "channel_check.csv" if ws is not None else None
            return mic_check_image(path, table, mic[0], mic[1], float(px), z, d, cfg,
                                   dapi=dapi if path == here else None, save_to=save)

        if here is not None and here not in cal:  # read on the main thread; the job runs elsewhere
            cal[here] = self._calibration(stack.stack_info(here), here)
        return run

    def _mark_flagged_rows(self):
        """EBs with a signal in the checked channel get red text in the table."""
        from qtpy.QtGui import QColor

        flags = self.flagged_marks()
        for i in range(self.table.rowCount()):
            mark = self.table.item(i, 0).text() if self.table.item(i, 0) else ""
            for j in range(self.table.columnCount()):
                it = self.table.item(i, j)
                if it is not None:
                    it.setForeground(QColor("#ff6b6b") if mark in flags else QColor(Qt.white))
                    it.setToolTip((f"Signal in channel {self.check_channel.currentData()}: a mitotic micronucleus, "
                                   "counted as a bad EB (FIJIDTAcc's own verdict is in 'FIJIDTAcc Quality')"
                                   if self.mic_settings() is not None else
                                   f"Signal in channel {self.check_channel.currentData()}: check it")
                                  if mark in flags else "")

    def flagged_marks(self) -> set[str]:
        from .. import explain

        c = int(self.check_channel.currentData() or 0) if self.check_channel.count() else 0
        if not c or self._channel_check is None or self._channel_check.empty:
            return set()
        f = explain.flag_signal(self._channel_check, c, float(self.check_ratio.value()))
        return {str(int(m)) for m in self._channel_check.loc[f, "Mark"]}

    def eb_channels(self, show: bool = True):
        """Every measured EB in every channel on its own slice (images/<image>/explain/eb_channels.png), and
        each channel's signal inside FIJIDTAcc's outline (channel_check.csv). FIJIDTAcc's numbers stay as they are."""
        inputs = self._explain_inputs()
        if inputs is None:
            return None
        from .. import explain

        dapi_stack, px, z_um, out = inputs
        n = int(self.info.get("n_channels", 1) or 1)
        if n < 2:
            return self._say("This image has one channel only.")
        d = self.channel.value()
        hidden, names = self.hidden_channels(), self.channel_names()
        table, cfg, path, ctx = self.results.copy(), self._explain_cfg(), self.path, self.context_um() or 20.0
        chk = int(self.check_channel.currentData() or 0) or None
        ratio = float(self.check_ratio.value())
        show_chs = [c for c in range(1, n + 1) if c != d and (c not in hidden or c == chk)]
        names = {**names, d: names.get(d, "DAPI")}
        dst, csv = out / "eb_channels.png", out.parent / "channel_check.csv"
        title = path.stem

        def run(progress):
            stacks = {c: stack.lazy_dapi(path, c) for c in range(1, n + 1) if c != d}
            stacks[d] = dapi_stack
            check = explain.channel_check(stacks, table, px, cfg, z_um, dapi=d)
            check.to_csv(csv, index=False)
            explain.channel_gallery(stacks, table, px, dst, show_chs, names, check, chk, ratio, cfg, z_um, d,
                                    ctx, title)
            return check

        def done(check):
            self._channel_check = check
            self._reapply_mic_check()
            flags = sorted(self.flagged_marks(), key=int)
            used = self.mic_settings() is not None
            msg = (f"Signal in channel {chk} at EB {', '.join(flags)}: " + (
                   "counted as bad EBs (mitotic micronuclei)." if used else
                   "check these (not an EB if it is a mitotic micronucleus).") if flags else (f"No EB shows a signal in channel {chk}." if chk else ""))
            self._say(f"{msg} Per-channel numbers: {csv}".strip())
            if show:
                self._media(dst, f"EBs in all channels: {title}", "Each EB on its own slice in every channel, "
                            "with FIJIDTAcc's outline. " + msg)

        self._start_job("Looking at every EB in the other channels", run, done, indeterminate=True)
        return dst

    def _preview_while_measuring(self, marks: pd.DataFrame):
        """While Fiji runs, play the algorithm on the first mark that looks like a good EB, recomputed in the
        app (labelled preview)."""
        px = self.calib.get("pixel_um", (None,))[0]
        if px is None or self.dapi is None:
            return
        from .. import explain

        try:
            z_um = self.calib.get("z_um", (None,))[0]
            cfg = self._explain_cfg()
            row = explain.preview_pick(self.dapi, marks, float(px), cfg, z_um)
            if row is None:
                return
            out = Path(tempfile.mkdtemp(prefix="ebmn_preview_")) / "preview.gif"
            explain.explain_gif(self.dapi, row, float(px), out, cfg, z_um)
        except Exception as e:  # noqa: BLE001 - a preview must never stop a measurement
            self._say(f"(No preview: {e})")
            return
        self._preview_dialog = self._media(out, "While FIJIDTAcc measures…",
                                           f"A preview on mark {int(row['Mark'])}, picked to show a good EB, "
                                           "recomputed in the app. FIJIDTAcc's own numbers appear in the table when it finishes.")

    def _media(self, path, title: str, caption: str):
        from .help import MediaDialog

        dlg = MediaDialog(path, title, caption, self)
        dlg.show()
        self._media_dialog = dlg
        return dlg

    def _jump_to_row(self, row, _col):
        if self.results.empty:
            return
        r = self.results.iloc[row]
        z, py, px = self._scale()
        self.viewer.dims.set_point(0, (float(r["Slice"]) - 1) * z)
        self.viewer.camera.center = (self.viewer.camera.center[0], (float(r["Center Y"]) - 0.5) * py, (float(r["Center X"]) - 0.5) * px)
        self.viewer.camera.zoom = max(self.viewer.camera.zoom, 8 / max(px, 1e-6) / 100)

    def export_marks(self, dst: str | None = None):
        if not dst:
            dst, _ = QFileDialog.getSaveFileName(self, "Export marks", "marks.csv", "CSV (*.csv)")
            if not dst:
                return
        io.write_points(self.marks(), dst)
        self._say(f"Wrote {len(self.marks())} marks to {dst}")

    def export_results(self, dst: str | None = None):
        if self.results.empty:
            return self._say("Measure first.")
        if not dst:
            dst, _ = QFileDialog.getSaveFileName(self, "Export results", "results.csv", "CSV (*.csv)")
            if not dst:
                return
        self.results.to_csv(dst, index=False)
        self._say(f"Wrote results to {dst}")

    # ------------------------------------------------------------------ teaching the CNN
    def rejected_suggestions(self, radius_px: float = 8.0) -> pd.DataFrame:
        """CNN suggestions the user accepted for review and then deleted (no mark left nearby)."""
        sug, marks = self.reviewed_suggestions, self.marks()
        if sug.empty:
            return sug
        if marks.empty:
            return sug
        d = np.hypot(sug["x"].to_numpy()[:, None] - marks["x"].to_numpy()[None],
                     sug["y"].to_numpy()[:, None] - marks["y"].to_numpy()[None])
        return sug[d.min(1) > radius_px].reset_index(drop=True)

    def add_to_training(self):
        if self.path is None:
            return self._say("Open a stack first.")
        from ..train import add_to_training_set, training_rows

        marks, rejected = self.marks(), self.rejected_suggestions()
        rows = training_rows(self.path, marks, self.results if not self.results.empty else None, rejected)
        self.save_marks()
        table = add_to_training_set(self.training_csv.text(), rows)
        if self.ws is not None:
            self.ws.mark_in_training(self.path)
            self._refresh_list()
        n_img = table["image_path"].nunique()
        self._say(f"Added {int(rows['label'].sum())} EBs and {int((rows['label'] == 0).sum())} deleted suggestions "
                  f"from {self.path.name}" + (" (FIJIDTAcc-good EBs only)" if not self.results.empty else " (not measured: all marks used)")
                  + f". Training set: {int(table['label'].sum())} EBs from {n_img} image(s).")

    def train_cnn(self):
        from ..train import read_training_set, train

        csv = Path(self.training_csv.text())
        if not csv.exists():
            return self._say("The training set is empty. Review an image and add it first.")
        table = read_training_set(csv)
        ws = self.ws if self.ws is not None and Path(csv).resolve() == self.ws.training_csv.resolve() else None
        out = ws.new_model_path() if ws else csv.parent / f"ebmn_cnn_{pd.Timestamp.now():%Y%m%d_%H%M%S}.pth"
        cfg, epochs = self.cfg, self.epochs.value()
        if self.f_for_training.isChecked():  # stored in the new model, so detection uses the same filters
            cfg = {**cfg, "preprocess": self.filter_settings()}

        def run(progress):
            return train(table, cfg, out, epochs=epochs, log=lambda m: None, progress=progress)

        def done(r):
            self.weights.setText(str(r["path"]))
            if ws is not None:
                ws.write_model_card(r["path"], {
                    "config": self.settings_name(), "epochs": epochs, "training_set": str(csv),
                    "images": sorted(table["image_path"].unique()), "eb_marks": int(table["label"].sum()),
                    "deleted_suggestions": int((table["label"] == 0).sum()),
                    "final_loss": r["history"][-1]["loss"] if r["history"] else None,
                    "held_out_check": r["val_metrics"]})
            val = "; ".join(f"{k}: found {v['found']}/{v['marks']} EBs, {v['detections']} suggestions"
                            for k, v in r["val_metrics"].items())
            self._say(f"New CNN saved to {r['path']} and selected. " + (f"Held-out check: {val}." if val else
                      "Add 3 or more images to get a held-out check."))

        self._start_job(f"Training on {int(table['label'].sum())} EBs from {table['image_path'].nunique()} image(s), "
                        f"{epochs} epochs", run, done)

    # ------------------------------------------------------------------ long steps: progress and Cancel
    def _start_job(self, label: str, fn, on_done, indeterminate: bool = False,
                   cancelled_note: str = "Nothing was saved."):
        """Run ``fn(progress)`` in a background thread with a progress bar and a Cancel button."""
        if self._job is not None:
            return self._say(f"Wait for '{self._job[0]}' to finish, or cancel it.")
        from napari.qt.threading import thread_worker

        cancel = threading.Event()
        signals = self._job_signals

        def progress(done, total):
            if cancel.is_set():
                raise Cancelled()
            signals.progress.emit(int(done), int(total))

        def body():
            try:
                return fn(progress)
            except Cancelled:
                return Cancelled  # a normal outcome, not an error

        worker = thread_worker(body)()
        self._job = (label, time.monotonic(), cancel)
        self.job_bar.setRange(0, 0 if indeterminate else 100)
        self.job_bar.setValue(0)
        self.cancel_btn.setEnabled(True)
        self.job_box.show()
        self._lock(True)
        self._job_tick()
        self._job_timer.start(1000)

        def ok(result):
            if result is Cancelled:
                self._say(f"Cancelled: {label}. {cancelled_note}")
                if cancelled_note != "Nothing was saved.":
                    self._refresh_list()
            else:
                on_done(result)

        def failed(e):
            self._say(f"{label} failed: {e}")

        worker.returned.connect(ok)
        worker.errored.connect(failed)
        worker.finished.connect(self._end_job)
        self._say(f"{label}…")
        self._worker = worker
        worker.start()

    def cancel_job(self):
        if self._job is not None:
            self._job[2].set()
            self.cancel_btn.setEnabled(False)
            self.job_label.setText(f"Cancelling {self._job[0].lower()}…")

    def _job_progress(self, done, total):
        if total > 0:
            self.job_bar.setRange(0, 100)
            self.job_bar.setValue(int(100 * done / total))

    def _job_tick(self):
        if self._job is None:
            return
        label, start, cancel = self._job
        if not cancel.is_set():
            self.job_label.setText(f"{label}… {int(time.monotonic() - start)} s")

    def _end_job(self):
        self._job = None
        self._worker = None
        self._job_timer.stop()
        self.job_box.hide()
        self._lock(False)
        then, self._then = self._then, None
        if then is not None:  # a follow-up step queued by the job that just ended
            then()

    def _lock(self, busy: bool):
        """While a long step runs, steps that would clash with it are greyed out."""
        for w in (self.detect_btn, self.measure_btn, self.train_btn, self.decon_btn, self.add_train_btn,
                  self.open_btn, self.image_list, self.batch_detect_btn, self.batch_measure_btn, self.channel,
                  self.find_cells_btn, self.save_cells_btn, self.batch_cells_btn, self.whole_btn, self.explain_btn, self.gallery_btn, self.figure_btn, self.channels_eb_btn, self.gallery_context,
                  *self.part_boxes.values()):
            w.setEnabled(not busy)

    # ------------------------------------------------------------------ filters (CNN preprocessing)
    def _base_preprocess(self) -> dict:
        from ..config import load_config

        return load_config("tetrahymena_eb_40x")["preprocess"] if not hasattr(self, "cfg") else self.cfg["preprocess"]

    def _set_filters(self, p: dict):
        widgets = (self.f_tophat, self.f_tophat_size, self.f_dog, self.f_dog_s1, self.f_dog_s2, self.f_clahe,
                   self.f_clahe_clip, self.f_gauss, self.f_gauss_sigma)
        for w in widgets:
            w.blockSignals(True)
        self.f_tophat.setChecked(bool(p["tophat"]["enabled"]))
        self.f_tophat_size.setValue(int(p["tophat"]["se_size"]))
        self.f_dog.setChecked(bool(p["dog"]["enabled"]))
        self.f_dog_s1.setValue(float(p["dog"]["sigma1"]))
        self.f_dog_s2.setValue(float(p["dog"]["sigma2"]))
        self.f_clahe.setChecked(bool(p["clahe"]["enabled"]))
        self.f_clahe_clip.setValue(float(p["clahe"]["clip_limit"]))
        self.f_gauss.setChecked(bool(p["gaussian"]["enabled"]))
        self.f_gauss_sigma.setValue(float(p["gaussian"]["sigma"]))
        self._filter_extra = {k: p[k] for k in p if k not in ("tophat", "dog", "clahe", "gaussian")}
        self._filter_rest = {"clahe": p["clahe"].get("tile_grid_size", [4, 4]), "gaussian": p["gaussian"].get("ksize", 3)}
        for w in widgets:
            w.blockSignals(False)

    def filter_settings(self) -> dict:
        """The Filters box as a ``preprocess`` config section (same format as configs/base.yaml)."""
        return {**self._filter_extra, "enabled": True,
                "tophat": {"enabled": self.f_tophat.isChecked(), "se_size": self.f_tophat_size.value()},
                "dog": {"enabled": self.f_dog.isChecked(), "sigma1": self.f_dog_s1.value(), "sigma2": self.f_dog_s2.value()},
                "clahe": {"enabled": self.f_clahe.isChecked(), "clip_limit": self.f_clahe_clip.value(),
                          "tile_grid_size": list(self._filter_rest["clahe"])},
                "gaussian": {"enabled": self.f_gauss.isChecked(), "ksize": int(self._filter_rest["gaussian"]),
                             "sigma": self.f_gauss_sigma.value()}}

    def _filters_changed(self, *_):
        if self.ws is not None:
            self.ws.save_settings(filters={"preprocess": self.filter_settings(),
                                           "for_training": self.f_for_training.isChecked()})

    def show_filtered(self, steps: bool = False):
        """Show the max projection after the filters as image layers (on top of the stack, all slices).

        Only for looking: the CNN model in use keeps the filters it was trained with. Tick
        'Use for new CNN training' to train the next model with these.
        """
        if self.dapi is None:
            return self._say("Open a stack first.")
        from ..preprocess import dapi_2d, extra_filter, preprocess_steps

        img, _ = dapi_2d(np.asarray(self.dapi), "max", scaling="percentile")
        layers = preprocess_steps(img, self.filter_settings())
        if not steps:
            layers = layers[-1:]
        key = self.f_extra.currentData()
        if key:
            layers.append((self.f_extra.currentText().split(" (")[0], extra_filter(img, key, self.f_extra_size.value())))
        for name in [l.name for l in self.viewer.layers if l.name.startswith("Filtered: ")]:
            self.viewer.layers.remove(name)
        z, py, px = self._scale()
        for i, (name, im) in enumerate(layers):
            self.viewer.add_image(im, name=f"Filtered: {name}", scale=(py, px), colormap="gray",
                                  visible=i == len(layers) - 1, contrast_limits=(0, 255))
        if MARKS in self.viewer.layers:  # keep the marks on top and selected
            self.viewer.layers.move(self.viewer.layers.index(MARKS), len(self.viewer.layers))
            self.viewer.layers.selection.active = self.viewer.layers[MARKS]
        self._say(f"Showing {', '.join(n for n, _ in layers)} (max projection). Toggle the 'Filtered:' layers' eye "
                  "icons to compare. The CNN in use keeps the filters it was trained with.")

    # ------------------------------------------------------------------ FIJIDTAcc's EB boxes and masks
    def eb_box_files(self) -> list[tuple[Path, Path | None]]:
        """FIJIDTAcc's EB box stacks (``*smallStack.tif``) for this image, each with its mask (``*_BW.tif``)."""
        if self.path is None or self.ws is None:
            return []
        out = []
        for variant in ("raw", "deconvolved"):
            d = self.ws.root / "images" / self.ws.image_id(self.path) / ("fijidtacc" if variant == "raw" else "fijidtacc_deconvolved")
            if not d.exists():
                continue
            masks = {m.name[:-len("_BW.tif")]: m for m in d.rglob("*smallStack_BW.tif")}
            for s in sorted(d.rglob("*smallStack.tif")):
                out.append((s, masks.get(s.stem)))
        return out

    def show_eb_boxes(self):
        """Open FIJIDTAcc's EB boxes (one slice per EB), the big context stack and the masks in a second
        window: this is the ground truth CNN2 (U-Net) learns from."""
        found = self.eb_box_files()
        if not found:
            return self._say("No EB boxes for this image. Tick 'Keep FIJIDTAcc's EB images' under Saving and measure "
                             "again: FIJIDTAcc's EB boxes, stacks and masks (the U-Net training data) are then kept "
                             "and shown here.")
        import napari
        import tifffile

        v = napari.Viewer(title=f"EB boxes and masks: {self.path.name}", show=self.isVisible())
        for stack_file, mask_file in found:
            data = tifffile.imread(stack_file)
            v.add_image(data, name=stack_file.stem, colormap="gray")
            if mask_file is not None:
                m = tifffile.imread(mask_file)
                v.add_image((m > 0).astype(np.uint8), name=mask_file.stem, colormap="green", blending="additive",
                            opacity=0.45, contrast_limits=(0, 1))
            big = list(stack_file.parent.parent.rglob(stack_file.name.replace("smallStack", "bigStack")))
            if big:
                v.add_image(tifffile.imread(big[0]), name=big[0].stem, colormap="gray", visible=False)
        self.eb_viewer = v
        self._say(f"Opened {len(found)} EB box stack(s) in a new window: one slice per EB, mask in green. Scroll the "
                  "slider to step through EBs.")
        return v

    def _saving_changed(self, *_):
        if self.ws is not None:
            self.ws.save_settings(saving={"deconvolved_stacks": self.keep_decon.isChecked(),
                                          "fijidtacc_images": self.keep_fiji_images.isChecked(),
                                          "gallery": self.make_gallery.isChecked(),
                                          "explain_all": self.explain_all.isChecked(),
                                          "show_while_measuring": self.show_while_measuring.isChecked()})

    # ------------------------------------------------------------------ PSF / deconvolution
    def psf_settings(self) -> PSFSettings:
        psf = self.cfg.get("psf", {})
        return PSFSettings(na=self.psf_na.value() or None, immersion_index=IMMERSION[self.psf_immersion.currentText()],
                           emission_um=self.psf_emission.value() / 1000.0, iterations=self.psf_iter.value(),
                           bead_psf=self.psf_bead.text() or None, model=psf.get("model", "widefield"),
                           excitation_um=float(psf.get("excitation_um", 0.405)))

    def _apply_psf(self, ps: PSFSettings):
        widgets = (self.psf_na, self.psf_immersion, self.psf_emission, self.psf_iter, self.psf_bead)
        for w in widgets:
            w.blockSignals(True)
        self.psf_na.setValue(ps.na or 0.0)
        self.psf_immersion.setCurrentText(min(IMMERSION, key=lambda k: abs(IMMERSION[k] - ps.immersion_index)))
        self.psf_emission.setValue(int(round(ps.emission_um * 1000)))
        self.psf_iter.setValue(int(ps.iterations))
        self.psf_bead.setText(ps.bead_psf or "")
        for w in widgets:
            w.blockSignals(False)

    def _psf_changed(self, *_):
        self._show_info()
        if self.ws is not None:
            d = self.psf_settings().as_dict()
            d.pop("immersion_index")
            d.pop("model")  # comes from the Microscope choice
            d["immersion"] = self.psf_immersion.currentText()
            self.ws.save_settings(psf=d)

    def variant(self) -> str:
        """Which DAPI data the CNN and FIJIDTAcc use: raw unless deconvolved data is chosen."""
        return "deconvolved" if self.use_decon.isChecked() and self.decon is not None else "raw"

    def deconvolve(self):
        if self.path is None:
            return self._say("Open a stack first.")
        missing = [n for k, n in (("pixel_um", "pixel size"), ("z_um", "z step")) if self.calib.get(k, (None,))[0] is None]
        if missing:
            return self._say(f"The PSF needs the {' and '.join(missing)}: set {'them' if len(missing) > 1 else 'it'} under Image info.")
        ps = self.psf_settings()
        try:
            ps.check()
        except ValueError as e:
            return self._say(str(e))
        from ..psf import deconvolve_dapi

        path, ch, ws, info = self.path, self.channel.value(), self._ensure_workspace(), dict(self.info)
        settings = {**ps.as_dict(), "immersion": self.psf_immersion.currentText(), "channel": ch}
        keep = self.keep_decon.isChecked()
        dtype = self.dapi.dtype

        def run(progress):
            decon, psf = deconvolve_dapi(path, ch, ps, progress)
            ws.save_deconvolved(path, decon, psf, settings, info.get("pixel_um", 1.0), info.get("z_um", 1.0),
                                keep_stack=keep, dtype=dtype)
            return path, decon

        def done(r):
            if r[0] != self.path:
                return
            self.decon = r[1]
            self.side_by_side.setChecked(True)
            self._decon_display()
            src = (f"bead PSF {Path(ps.bead_psf).name}" if ps.bead_psf else
                   f"NA {ps.na}, {self.psf_immersion.currentText()}, {self.psf_emission.value()} nm")
            self._say(f"Deconvolved {self.path.name} ({ps.iterations} iterations, {src}). Raw is on the left, "
                      "deconvolved on the right. Tick 'Use for CNN + measuring' to analyse it; raw stays the default."
                      + ("" if keep else " Not saved to disk (see Saving); it is redone if you reopen the image."))

        self._start_job(f"Deconvolving {self.path.name}", run, done)

    def _decon_display(self, *_):
        """Deconvolved DAPI on top of the raw (when it is used) or to the right of it (side by side)."""
        for name in (DECON, MIRROR):
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        marks = self._layer(MARKS)
        if self.decon is None or self.path is None or marks is None:
            return
        side = self.side_by_side.isChecked()
        if not side and not self.use_decon.isChecked():
            return
        sx = self._scale()[2]
        shift = (0.0, 0.0, (self.decon.shape[2] + 20) * sx) if side else (0.0, 0.0, 0.0)
        raw = self.viewer.layers[0]
        layer = self.viewer.add_image(self.decon, name=DECON, scale=self._scale(), translate=shift, colormap="gray")
        lo, hi = raw.contrast_limits
        gain = float(self.decon.max()) / max(float(np.asarray(raw.data).max()), 1.0)
        layer.contrast_limits = (lo, max(hi * gain, lo + 1))
        self.viewer.layers.move(self.viewer.layers.index(layer), 1)  # just above the raw image
        if side:
            mirror = self.viewer.add_points(marks.data, name=MIRROR, scale=self._scale(), translate=shift, size=12,
                                            face_color="transparent", border_color="cyan", border_width=0.15,
                                            out_of_slice_display=False, ndim=3)
            mirror.editable = False
            marks.events.data.connect(self._update_mirror)
            self.viewer.reset_view()
        self.viewer.layers.selection.active = marks

    def _update_mirror(self, _event=None):
        mirror, marks = self._layer(MIRROR), self._layer(MARKS)
        if mirror is not None and marks is not None:
            mirror.data = marks.data

    # ------------------------------------------------------------------ view and undo
    def _watch_marks(self):
        """Start a fresh undo history for the marks layer of the image just opened."""
        layer = self._layer(MARKS)
        self._undo.clear()
        self._redo.clear()
        self._committed = np.array(layer.data, copy=True)
        layer.events.data.connect(self._marks_changed)
        self._update_undo_buttons()


    def _marks_changed(self, event):
        if self._restoring or getattr(event, "action", "added") in ("adding", "removing", "changing"):
            return  # wait for the edit to finish; a drag is one step, not hundreds
        layer = self._layer(MARKS)
        now = np.array(layer.data, copy=True)
        if now.shape == self._committed.shape and np.allclose(now, self._committed):
            return
        self._undo.append(self._committed)
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._committed = now
        self._update_undo_buttons()


    def _restore(self, data):
        layer = self._layer(MARKS)
        self._restoring = True
        try:
            layer.data = data
            layer.selected_data = set()
        finally:
            self._restoring = False
        self._committed = np.array(data, copy=True)
        self._update_undo_buttons()


    def undo(self):
        if self._layer(MARKS) is None or not self._undo:
            return self._say("Nothing to undo.")
        self._redo.append(self._committed)
        self._restore(self._undo.pop())
        self._say(f"Undone. {len(self._committed)} marks.")


    def redo(self):
        if self._layer(MARKS) is None or not self._redo:
            return self._say("Nothing to redo.")
        self._undo.append(self._committed)
        self._restore(self._redo.pop())
        self._say(f"Redone. {len(self._committed)} marks.")


    def _update_undo_buttons(self):
        self.undo_btn.setEnabled(bool(self._undo))
        self.redo_btn.setEnabled(bool(self._redo))


    def _sync_slider(self, _event=None):
        """Keep the panel's slice slider in step with napari (and greyed out in 3D)."""
        nz = int(self.dapi.shape[0]) if self.dapi is not None else 1
        z = int(self.viewer.dims.current_step[0]) if self.viewer.dims.ndim >= 3 else 0
        is3d = self.viewer.dims.ndisplay == 3
        self.slice_slider.blockSignals(True)
        self.slice_slider.setMaximum(max(nz, 1))
        self.slice_slider.setValue(z + 1)
        self.slice_slider.blockSignals(False)
        self.slice_slider.setEnabled(not is3d and nz > 1)
        self.slice_label.setText("3D" if is3d else f"{z + 1} / {nz}")
        self.ndisplay_btn.setText("2D view" if is3d else "3D view")


    def _slider_moved(self, value):
        if self.viewer.dims.ndim >= 3:
            self.viewer.dims.set_current_step(0, int(value) - 1)


    def toggle_3d(self):
        self.viewer.dims.ndisplay = 2 if self.viewer.dims.ndisplay == 3 else 3


    def reset_view(self):
        """Back to the starting view: 2D, normal axis order, whole image, brightest slice."""
        self.viewer.dims.ndisplay = 2
        self.viewer.dims.order = tuple(range(self.viewer.dims.ndim))
        self.viewer.reset_view()
        if self.dapi is not None and self.viewer.dims.ndim >= 3:
            self.viewer.dims.set_current_step(0, getattr(self, "_best_slice", 0))
        self._sync_slider()

def _limits(lazy) -> tuple[float, float]:
    """Contrast limits from the middle slice, so napari doesn't read the whole lazy stack."""
    mid = np.asarray(lazy[lazy.shape[0] // 2])
    lo, hi = np.percentile(mid, [0.5, 99.9])
    return float(lo), float(max(hi, lo + 1))

