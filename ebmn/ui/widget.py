"""The ebmn dock widget: open stack -> CNN candidates -> review -> FIJIDTAcc -> results."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from qtpy.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .. import io, overlay
from ..config import CONFIG_DIR, load_config
from . import convert

MARKS = "EB marks"
CANDIDATES = "CNN candidates"
RESULTS = "FIJIDTAcc results"
DEFAULT_CONFIG = "tetrahymena_eb_40x"


class EBMNWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.path: Path | None = None
        self.info: dict = {}
        self.results = pd.DataFrame()
        self.reviewed_suggestions = io.empty_points()  # CNN suggestions the user saw and accepted

        lay = QVBoxLayout(self)

        # --- settings
        box = QGroupBox("Settings")
        form = QFormLayout(box)
        self.config = QComboBox()
        self.config.addItems(sorted(p.stem for p in CONFIG_DIR.glob("*.yaml")))
        self.config.setCurrentText(DEFAULT_CONFIG)
        self.config.currentTextChanged.connect(self._config_changed)
        form.addRow("Config", self.config)
        self.channel = QSpinBox(minimum=1, maximum=8)
        form.addRow("DAPI channel", self.channel)
        self.weights = self._path_row(form, "CNN weights", "Model weights (*.pth *.pt)")
        self.fiji = self._path_row(form, "Fiji launcher", "Fiji (*)")
        self.fiji.setText(os.environ.get("FIJI_EXE", ""))
        self.training_csv = self._path_row(form, "Training set", "CSV (*.csv)")
        self.training_csv.setText(str(CONFIG_DIR.parent / "training" / "training_set.csv"))
        lay.addWidget(box)

        # --- workflow buttons
        self.open_btn = self._button(lay, "1. Open DAPI stack…", self.open_stack)
        self.detect_btn = self._button(lay, "2. Find candidates (CNN)", self.detect)
        row = QHBoxLayout()
        row.addWidget(QLabel("Min confidence"))
        self.min_conf = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, value=0.5)
        self.min_conf.valueChanged.connect(self._filter_candidates)
        row.addWidget(self.min_conf)
        self.accept_btn = QPushButton("Accept shown")
        self.accept_btn.clicked.connect(self.accept_candidates)
        row.addWidget(self.accept_btn)
        lay.addLayout(row)
        lay.addWidget(QLabel("3. Review: add/delete points on the 'EB marks' layer (on each EB's slice)."))
        self.measure_btn = self._button(lay, "4. Measure with FIJIDTAcc", self.measure)
        row = QHBoxLayout()
        self._button(row, "Save premarked TIFF…", self.save_premarked)
        self._button(row, "Export marks CSV…", self.export_marks)
        self._button(row, "Export results CSV…", self.export_results)
        lay.addLayout(row)

        # --- teach the CNN
        self.add_train_btn = self._button(lay, "5. Add this image to the training set", self.add_to_training)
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
        lay.addWidget(self.table)

        self._config_changed(self.config.currentText())

    # ------------------------------------------------------------------ helpers
    def _button(self, layout, text, slot):
        b = QPushButton(text)
        b.clicked.connect(slot)
        layout.addWidget(b)
        return b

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

    def _browse(self, edit, filt):
        path, _ = QFileDialog.getOpenFileName(self, "Choose file", edit.text(), filt)
        if path:
            edit.setText(path)

    def _config_changed(self, name):
        if not name:
            return
        self.cfg = load_config(name)
        self.channel.setValue(int(self.cfg["image"]["dapi_channel"]))
        w = Path(self.cfg["detect"].get("weights", ""))
        if not w.is_absolute():
            w = CONFIG_DIR.parent / w
        self.weights.setText(str(w))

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

    def load(self, path):
        self.path = Path(path)
        data, self.info = overlay.read_stack(self.path)
        for name in [l.name for l in self.viewer.layers]:
            self.viewer.layers.remove(name)
        c = self.channel.value() - 1
        self.viewer.add_image(data[:, c], name=f"DAPI ({self.path.name})", scale=self._scale(), colormap="gray")
        pts = overlay.read_points(self.path)
        self.viewer.add_points(convert.points_to_layer(pts), name=MARKS, scale=self._scale(), size=12,
                               face_color="transparent", border_color="cyan", border_width=0.15,
                               out_of_slice_display=False, ndim=3)
        self.viewer.layers.selection.active = self.viewer.layers[MARKS]
        self.viewer.dims.set_point(0, (np.argmax(data[:, c].reshape(data.shape[0], -1).mean(1))) * self._scale()[0])
        self.results = pd.DataFrame()
        self.reviewed_suggestions = io.empty_points()
        self.table.setRowCount(0)
        self._say(f"{self.path.name}: {data.shape[0]} slices, {self.info['pixel_um']:.4f} µm/px, "
                  f"{len(pts)} existing marks.")

    def detect(self):
        if self.path is None:
            return self._say("Open a stack first.")
        weights = Path(self.weights.text())
        if not weights.exists():
            return self._say(f"Weights not found: {weights}")
        from napari.qt.threading import thread_worker

        from ..detect_cnn import detect_image, load_model, settings_for
        from ..preprocess import load_dapi_2d, preprocess

        base, path, ch = self.cfg, self.path, self.channel.value()

        @thread_worker
        def run():
            model = load_model(weights, int(base["detect"]["patch_size"]))
            cfg = settings_for(model, base)  # a model trained here brings its own preprocessing
            d = cfg["detect"]
            img, _ = load_dapi_2d(str(path), ch, d.get("z_projection", "max"), scaling=d.get("scaling", "legacy"))
            found = detect_image(model, preprocess(img, cfg["preprocess"]), {**cfg, "detect": {**d, "threshold": 0.0}})
            return found

        worker = run()
        worker.returned.connect(self._show_candidates)
        worker.errored.connect(lambda e: self._say(f"CNN failed: {e}"))
        self._say("Running CNN…")
        worker.start()

    def _show_candidates(self, found: pd.DataFrame):
        data, _ = overlay.read_stack(self.path)
        pts = convert.layer_to_points(np.empty((0, 3)), self.path.name, self.channel.value())
        if len(found):
            pts = pd.DataFrame({"image": self.path.name, "x": found["x"], "y": found["y"],
                                "slice": pd.array([pd.NA] * len(found), dtype="Int64"),
                                "channel": self.channel.value(), "source": "cnn",
                                "confidence": found["confidence"]})
            pts = io.fill_brightest_slice(io.validate_points(pts), data[:, self.channel.value() - 1])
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

    def save_premarked(self, dst: str | None = None):
        if self.path is None:
            return
        if not dst:
            dst, _ = QFileDialog.getSaveFileName(self, "Save premarked TIFF", str(self.path.with_name(self.path.stem + "_marked.tif")), "TIFF (*.tif)")
            if not dst:
                return
        overlay.write_premarked(self.path, dst, self.marks(), self.channel.value())
        self._say(f"Saved {len(self.marks())} marks into {dst}. FIJIDTAcc can open it as a premarked image.")

    def measure(self):
        if self.path is None:
            return self._say("Open a stack first.")
        if not self.fiji.text():
            return self._say("Set the Fiji launcher (ImageJ-win64.exe / ImageJ-linux64) first.")
        marks = self.marks()
        if marks.empty:
            return self._say("No marks to measure.")
        from napari.qt.threading import thread_worker

        from ..fiji_bridge import run_fijidtacc

        work = Path(tempfile.mkdtemp(prefix="ebmn_"))
        img_dir, out_dir = work / "images", work / "results"
        overlay.write_premarked(self.path, img_dir / self.path.name, marks, self.channel.value())
        cfg = {**self.cfg, "image": {**self.cfg["image"], "dapi_channel": self.channel.value()}}
        fiji = self.fiji.text()

        @thread_worker
        def run():
            r = run_fijidtacc(cfg, img_dir, out_dir, fiji)
            tables = sorted(out_dir.glob("*.csv"))
            if not tables:
                raise RuntimeError(f"FIJIDTAcc wrote no table.\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            return io.read_fijidtacc_table(tables[0])

        worker = run()
        worker.returned.connect(self.show_results)
        worker.errored.connect(lambda e: self._say(f"FIJIDTAcc failed: {e}"))
        self._say(f"Running FIJIDTAcc on {len(marks)} marks… (output in {out_dir})")
        worker.start()

    def show_results(self, table: pd.DataFrame):
        self.results = table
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
        self._say(convert.summary(table))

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
        table = add_to_training_set(self.training_csv.text(), rows)
        n_img = table["image_path"].nunique()
        self._say(f"Added {int(rows['label'].sum())} EBs and {int((rows['label'] == 0).sum())} deleted suggestions "
                  f"from {self.path.name}" + (" (FIJIDTAcc-good EBs only)" if not self.results.empty else " (not measured: all marks used)")
                  + f". Training set: {int(table['label'].sum())} EBs from {n_img} image(s).")

    def train_cnn(self):
        from napari.qt.threading import thread_worker

        from ..train import read_training_set, train

        csv = Path(self.training_csv.text())
        if not csv.exists():
            return self._say("The training set is empty. Review an image and add it first.")
        table = read_training_set(csv)
        out = csv.parent / f"ebmn_cnn_{pd.Timestamp.now():%Y%m%d_%H%M%S}.pth"
        cfg, epochs = self.cfg, self.epochs.value()

        @thread_worker
        def run():
            return train(table, cfg, out, epochs=epochs, log=lambda m: None)

        def done(r):
            self.weights.setText(str(r["path"]))
            val = "; ".join(f"{k}: found {v['found']}/{v['marks']} EBs, {v['detections']} suggestions"
                            for k, v in r["val_metrics"].items())
            self._say(f"New CNN saved to {r['path']} and selected. " + (f"Held-out check: {val}." if val else
                      "Add 3 or more images to get a held-out check."))

        worker = run()
        worker.returned.connect(done)
        worker.errored.connect(lambda e: self._say(f"Training failed: {e}"))
        self._say(f"Training on {int(table['label'].sum())} EBs from {table['image_path'].nunique()} image(s) for {epochs} epochs…")
        worker.start()
