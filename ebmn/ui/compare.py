"""The "Compare groups" window: organize images into groups (and groups of groups) and compare them.

Groups live in the workspace (``groups.yaml``, see :mod:`ebmn.groups`). Ticking a group puts it
on the compare list ("held"); the table on the right shows one row per held group, from the
FIJIDTAcc results saved so far.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..groups import Groups, compare, leaf

PATH_ROLE = Qt.UserRole
KIND_ROLE = Qt.UserRole + 1
MEASURES = {"Area": "Area µm²", "Mean": "Mean intensity", "IntDen": "Integrated density",
            "circularity": "Circularity"}
COLUMNS = [("group", "Group"), ("images", "Images"), ("images_measured", "Measured"),
           ("EBs_measured", "EBs"), ("pct_good", "% good"), ("EBs_per_image", "EBs / image"),
           ("n_{m}", "n"), ("mean_{m}", "Mean"), ("sd_{m}", "SD"), ("sem_{m}", "SEM"),
           ("median_{m}", "Median"), ("p_vs_first", "p vs first")]


class CompareWindow(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main  # the EBMNWidget: its workspace and image list
        self.setWindowTitle("Compare groups")
        self.resize(980, 560)
        self.summary = pd.DataFrame()
        self.ebs = pd.DataFrame()
        try:  # same look as napari's own windows
            from napari.qt import get_stylesheet

            self.setStyleSheet(get_stylesheet(str(main.viewer.theme)))
        except Exception:  # noqa: BLE001 - only cosmetic
            pass

        lay = QVBoxLayout(self)
        hint = QLabel("Make groups (strains, conditions, working sets) and subgroups, add images to them, and tick "
                      "the groups to compare. A group includes the images of its subgroups.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Groups and images (tick to compare)"])
        self.tree.itemChanged.connect(self._item_changed)
        ll.addWidget(self.tree, 1)
        row = QHBoxLayout()
        self.new_btn = self._button(row, "New group…", lambda: self.new_group())
        self.sub_btn = self._button(row, "New subgroup…", lambda: self.new_group(sub=True))
        self.rename_btn = self._button(row, "Rename / move…", lambda: self.rename_group())
        ll.addLayout(row)
        row = QHBoxLayout()
        self._button(row, "Add selected images", lambda: self.add_images())
        self._button(row, "Remove from group", lambda: self.remove_selected())
        self._button(row, "Delete group", lambda: self.delete_group())
        ll.addLayout(row)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Data"))
        self.data = QComboBox()
        self.data.addItems(["raw", "deconvolved"])
        row.addWidget(self.data)
        row.addWidget(QLabel("EBs"))
        self.which = QComboBox()
        self.which.addItem("good only (G)", True)
        self.which.addItem("all measured", False)
        row.addWidget(self.which)
        row.addWidget(QLabel("Measure"))
        self.measure = QComboBox()
        for k, v in MEASURES.items():
            self.measure.addItem(v, k)
        row.addWidget(self.measure)
        row.addStretch(1)
        for w in (self.data, self.which, self.measure):
            w.currentIndexChanged.connect(lambda *_: self.refresh())
        rl.addLayout(row)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        rl.addWidget(self.table, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        rl.addWidget(self.note)
        row = QHBoxLayout()
        self._button(row, "Refresh", lambda: self.refresh())
        self._button(row, "Export CSV…", lambda: self.export())
        rl.addLayout(row)
        split.addWidget(right)
        split.setSizes([380, 600])

        self.reload()

    def _button(self, layout, text, slot):
        b = QPushButton(text)
        b.clicked.connect(slot)
        layout.addWidget(b)
        return b

    # ------------------------------------------------------------------ data
    @property
    def ws(self):
        return self.main.ws

    @property
    def groups(self) -> Groups | None:
        return self.main.groups

    def reload(self):
        """Rebuild the tree from groups.yaml and refresh the table."""
        self.tree.blockSignals(True)
        self.tree.clear()
        g = self.groups
        if g is not None:
            def add(parent_item, path):
                it = QTreeWidgetItem([leaf(path)])
                it.setData(0, PATH_ROLE, path)
                it.setData(0, KIND_ROLE, "group")
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(0, Qt.Checked if path in g.held else Qt.Unchecked)
                n = len(g.images(path))
                it.setToolTip(0, f"{path}: {n} images (with subgroups)")
                (parent_item.addChild if parent_item else self.tree.addTopLevelItem)(it)
                for child in g.children(path):
                    add(it, child)
                for iid in g.members.get(path, []):
                    im = QTreeWidgetItem([iid])
                    im.setData(0, PATH_ROLE, path)
                    im.setData(0, KIND_ROLE, "image")
                    im.setForeground(0, Qt.gray)
                    it.addChild(im)

            for top in g.children(None):
                add(None, top)
            self.tree.expandAll()
        self.tree.blockSignals(False)
        self.refresh()

    def _selected(self, kind: str | None = None):
        it = self.tree.currentItem()
        if it is None or (kind and it.data(0, KIND_ROLE) != kind):
            return None
        return it

    def selected_group(self) -> str | None:
        it = self.tree.currentItem()
        return it.data(0, PATH_ROLE) if it is not None else None

    def select(self, path: str):
        for it in self._items():
            if it.data(0, KIND_ROLE) == "group" and it.data(0, PATH_ROLE) == path:
                self.tree.setCurrentItem(it)

    def _items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            it = stack.pop()
            yield it
            stack += [it.child(i) for i in range(it.childCount())]

    # ------------------------------------------------------------------ editing
    def _ask(self, title, label, text=""):
        name, ok = QInputDialog.getText(self, title, label, text=text)
        return name.strip() if ok and name.strip() else None

    def _need_ws(self) -> bool:
        if self.groups is None:
            self.note.setText("Choose a data folder or open a stack first: groups are saved with its outputs.")
            return False
        return True

    def new_group(self, name: str | None = None, sub: bool = False):
        if not self._need_ws():
            return None
        base = self.selected_group() if sub else None
        if sub and base is None:
            self.note.setText("Select the group to put the subgroup in.")
            return None
        name = name or self._ask("New subgroup" if sub else "New group",
                                 f"Name (inside {base})" if sub else "Name (e.g. a strain)")
        if not name:
            return None
        path = self.groups.add(f"{base}/{name}" if base else name)
        self.groups.hold(path)
        self.reload()
        self.select(path)
        self.main._groups_changed()
        return path

    def rename_group(self, new: str | None = None):
        old = self.selected_group()
        if old is None or not self._need_ws():
            return
        new = new or self._ask("Rename or move group", "New path (use / for subgroups)", old)
        if not new:
            return
        try:
            path = self.groups.rename(old, new)
        except (ValueError, KeyError) as e:
            return self.note.setText(str(e))
        self.reload()
        self.select(path)
        self.main._groups_changed()

    def delete_group(self):
        path = self.selected_group()
        if path is None or not self._need_ws():
            return
        self.groups.remove(path)
        self.reload()
        self.main._groups_changed()

    def add_images(self, image_ids: list[str] | None = None, path: str | None = None):
        """Put the images selected in the main panel's list into the selected group."""
        if not self._need_ws():
            return
        path = path or self.selected_group()
        if path is None:
            return self.note.setText("Select or make a group first.")
        ids = image_ids if image_ids is not None else self.main.selected_image_ids()
        if not ids:
            return self.note.setText("Select images in the main panel's list first (Ctrl/Shift-click for several).")
        self.groups.assign(path, ids)
        self.reload()
        self.select(path)
        self.main._groups_changed()

    def remove_selected(self):
        it = self._selected("image")
        if it is None:
            return self.note.setText("Select an image under a group to take it out of that group.")
        self.groups.unassign(it.data(0, PATH_ROLE), [it.text(0)])
        self.reload()
        self.main._groups_changed()

    def _item_changed(self, it, _col):
        if it.data(0, KIND_ROLE) == "group" and self.groups is not None:
            self.groups.hold(it.data(0, PATH_ROLE), it.checkState(0) == Qt.Checked)
            self.refresh()

    # ------------------------------------------------------------------ comparing
    def refresh(self):
        g = self.groups
        self.table.setRowCount(0)
        if g is None:
            self.summary = self.ebs = pd.DataFrame()
            return
        results = self.ws.collect_results()
        m = self.measure.currentData()
        self.summary, self.ebs = compare(results, g, list(g.held), data=self.data.currentText(),
                                         good_only=self.which.currentData(), measure=m)
        self.table.setRowCount(len(self.summary))
        for i, row in self.summary.iterrows():
            for j, (key, _) in enumerate(COLUMNS):
                v = row.get(key.format(m=m), "")
                self.table.setItem(i, j, QTableWidgetItem(_fmt(v)))
        self.table.resizeColumnsToContents()
        if not g.held:
            self.note.setText("Tick groups on the left to compare them.")
        else:
            self.note.setText(f"{MEASURES[m]} of {'good' if self.which.currentData() else 'all measured'} EBs, "
                              f"{self.data.currentText()} data, EBs pooled per group. p: two-sided Mann-Whitney U "
                              "against the first group. Export for per-image or other statistics.")

    def export(self, dst: str | None = None) -> Path | None:
        """Write ``compare_summary.csv`` (one row per group) and ``compare_ebs.csv`` (every EB with its group)."""
        if self.summary.empty:
            self.note.setText("Nothing to export: tick groups that have measured images.")
            return None
        if not dst:
            start = str(self.ws.results_dir / "compare_summary.csv")
            dst, _ = QFileDialog.getSaveFileName(self, "Export comparison", start, "CSV (*.csv)")
            if not dst:
                return None
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        stem = dst.stem.replace("_summary", "")
        self.summary.to_csv(dst, index=False)
        ebs = dst.with_name(f"{stem}_ebs.csv")
        self.ebs.to_csv(ebs, index=False)
        self.note.setText(f"Wrote {dst.name} and {ebs.name} in {dst.parent}")
        return dst


def _fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.3g}" if abs(v) < 0.01 else f"{v:.3f}"
    return str(v)
