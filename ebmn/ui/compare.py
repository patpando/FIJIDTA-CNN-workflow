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
    QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..groups import RULE_PRESETS, Groups, compare, compare_cells, leaf
from ..mixed import RANDOM_LABELS

PATH_ROLE = Qt.UserRole
KIND_ROLE = Qt.UserRole + 1
MEASURES = {"Area": "Area µm²", "Mean": "Mean intensity", "IntDen": "Integrated density",
            "circularity": "Circularity"}
COLUMNS = [("group", "Group"), ("images", "Images"), ("images_measured", "Measured"),
           ("EBs_measured", "EBs"), ("pct_good", "% good"), ("EBs_per_image", "EBs / image"),
           ("n_{m}", "n"), ("mean_{m}", "Mean"), ("sd_{m}", "SD"), ("sem_{m}", "SEM"),
           ("median_{m}", "Median"), ("p_vs_first", "p vs reference"),
           ("cells", "Cells"), ("EBs_per_cell", "EBs / cell"), ("sem_EBs_per_cell", "SEM / cell"),
           ("pct_cells_with_EB", "% cells with EB"), ("p_cells_vs_first", "p / cell vs reference")]

MIXED_COLUMNS = [("group", "Group"), ("EBs", "EBs"), ("cells", "Cells"), ("images", "Images"),
                 ("model_mean", "Model mean"), ("ratio", "Ratio to ref."), ("lower", "95% CI low"),
                 ("upper", "95% CI high"), ("p_dunnett", "p (Dunnett)"), ("EBs_per_cell_model", "EBs / cell (model)"),
                 ("p_dunnett_per_cell", "p / cell (Dunnett)")]


class CompareWindow(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main  # the EBMNWidget: its workspace and image list
        self.setWindowTitle("Compare groups")
        self.resize(980, 560)
        self.summary = pd.DataFrame()
        self.ebs = pd.DataFrame()
        self._recollect = True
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

        # group by file name: a rule makes groups for hundreds of images at once, and for new ones later
        rb = QGroupBox("Group by file name")
        rl_ = QVBoxLayout(rb)
        self.rule_preset = QComboBox()
        self.rule_preset.addItem("Pick a ready-made rule, or write your own below", None)
        for label, pat, grp in RULE_PRESETS:
            self.rule_preset.addItem(label, (pat, grp))
        self.rule_preset.currentIndexChanged.connect(self._preset_picked)
        rl_.addWidget(self.rule_preset)
        row = QHBoxLayout()
        row.addWidget(QLabel("Pattern"))
        self.rule_pattern = QLineEdit()
        self.rule_pattern.setPlaceholderText(r"regular expression, e.g. ^[^_]+_([^_]+)")
        row.addWidget(self.rule_pattern, 1)
        row.addWidget(QLabel("Group"))
        self.rule_group = QLineEdit()
        self.rule_group.setPlaceholderText("{1} or {1}/{2}")
        self.rule_group.setMaximumWidth(110)
        row.addWidget(self.rule_group)
        rl_.addLayout(row)
        row = QHBoxLayout()
        self._button(row, "Preview", lambda: self.preview_rule())
        self._button(row, "Apply (and to new images)", lambda: self.apply_rule())
        self.rules_label = QLabel("")
        self.rules_label.setWordWrap(True)
        rl_.addLayout(row)
        rl_.addWidget(self.rules_label)
        self.rule_pattern.setToolTip("<p style='white-space:normal'>A regular expression searched in each file name. "
                                     "Parts in ( ) are numbered {1}, {2}, ... Use __ in the pattern to match "
                                     "subfolder names too.</p>")
        self.rule_group.setToolTip("<p style='white-space:normal'>The group name, built from the matched parts: "
                                   "{1} for strain, {1}/{2} for strain and set as a subgroup.</p>")
        self.tree.setToolTip("<p style='white-space:normal'>Tick a group to compare it. A group includes its "
                             "subgroups' images. Select a group, then use the buttons below.</p>")
        ll.addWidget(rb)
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
        tips = {"Measured": "images with FIJIDTAcc results", "EBs": "EBs measured (all qualities)",
                "% good": "share FIJIDTAcc rated G", "n": "EBs used for Mean/SD/SEM/Median",
                "SEM": "standard error of the mean = SD / √n",
                "p vs reference": "two-sided Mann-Whitney U test against the first row's group"}
        for j, (_, head) in enumerate(COLUMNS):
            if head in tips:
                self.table.horizontalHeaderItem(j).setToolTip(tips[head])
        rl.addWidget(self.table, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        rl.addWidget(self.note)
        row = QHBoxLayout()
        self._button(row, "Refresh", lambda: self.refresh(recollect=True))
        self._button(row, "Make selected group the reference", lambda: self.make_reference())
        self._button(row, "Export CSV…", lambda: self.export())
        rl.addLayout(row)
        row = QHBoxLayout()
        self.gallery_btn = self._button(row, "EB gallery by group", lambda: self.group_gallery())
        self.gallery_pick = QComboBox()
        self.gallery_pick.addItem("EBs across the size range", "spread")
        self.gallery_pick.addItem("largest EBs", "largest")
        self.gallery_pick.setToolTip("Which EBs each group shows (up to 16): evenly across the sorted sizes, which "
                                     "shows the spread, or the largest. Box size: as set next to EB gallery in the panel.")
        row.addWidget(self.gallery_pick)
        rl.addLayout(row)

        # mixed-effects model: EBs of one cell are not independent; Dunnett corrects for many strains
        mb = QGroupBox("Mixed model (EBs of one cell together; Dunnett vs reference)")
        ml = QVBoxLayout(mb)
        row = QHBoxLayout()
        row.addWidget(QLabel("Random effects"))
        self.random = QComboBox()
        for key, label in RANDOM_LABELS.items():
            self.random.addItem(label, key)
        self.random.setToolTip("<p style='white-space:normal'>What EBs share. Cell: EBs of one cell are alike "
                               "(Gamma GLMM, measure ~ group + (1 | cell)). Image and date add the image and the "
                               "imaging day (date = the 8 digits at the start of the file name; "
                               "a typo there is corrected in dates.csv in the output folder).</p>")
        row.addWidget(self.random, 1)
        self.mixed_btn = self._button(row, "Run mixed model", lambda: self.run_mixed())
        self.mixed_btn.setToolTip("<p style='white-space:normal'>Runs in R (glmmTMB, emmeans). Needs cells "
                                  "outlined (Cells box) in the images. Writes a report, tables and model checks "
                                  "to results/mixed_model/.</p>")
        self.stats_btn = self._button(row, "All stats + animation", lambda: self.run_stats())
        self.stats_btn.setToolTip("<p style='white-space:normal'>Uses your hand review (reviewed G/B, fixed "
                                  "areas, cells kept or excluded). Mixed model (if R is installed) plus Welch "
                                  "t-test and Mann-Whitney U vs the reference, per EB and per cell, Holm-corrected; "
                                  "EBs per cell too. Shows the EBs dropping from strain bins into the plot. Writes "
                                  "report.md, classic_tests.csv and the GIFs to results/stats/.</p>")
        self.save_graphs_btn = self._button(row, "Save graphs…", lambda: self.save_graphs())
        self.save_graphs_btn.setToolTip("Copy the graphs (300 dpi PNG and editable SVG: strip plots with p-values, "
                                        "histograms) and the animations to a folder you choose.")
        self.save_graphs_btn.setEnabled(False)
        ml.addLayout(row)
        self.mixed_table = QTableWidget(0, len(MIXED_COLUMNS))
        self.mixed_table.setHorizontalHeaderLabels([c[1] for c in MIXED_COLUMNS])
        self.mixed_table.setMaximumHeight(170)
        ml.addWidget(self.mixed_table)
        self.mixed_note = QLabel("")
        self.mixed_note.setWordWrap(True)
        ml.addWidget(self.mixed_note)
        rl.addWidget(mb)
        self.mixed = None
        self.stats = None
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
                it.setText(0, f"{leaf(path)}  ({n})")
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
            for it in self._items():  # groups open, image lists closed (hundreds of images)
                it.setExpanded(it.data(0, KIND_ROLE) == "group" and any(
                    it.child(i).data(0, KIND_ROLE) == "group" for i in range(it.childCount())))
            rules = "; ".join(f"{r['pattern']} → {r['group']}" for r in g.rules)
            self.rules_label.setText(f"Saved rules (applied to new images): {rules}" if rules else "")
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

    def make_reference(self, path: str | None = None):
        path = path or self.selected_group()
        if path is None or not self._need_ws():
            return self.note.setText("Select a group (e.g. WT) to compare the others against.")
        self.groups.set_reference(path)
        self.reload()

    def _item_changed(self, it, _col):
        if it.data(0, KIND_ROLE) == "group" and self.groups is not None:
            self.groups.hold(it.data(0, PATH_ROLE), it.checkState(0) == Qt.Checked)
            self.refresh()

    # ------------------------------------------------------------------ rules
    def _preset_picked(self, _i):
        d = self.rule_preset.currentData()
        if d:
            self.rule_pattern.setText(d[0])
            self.rule_group.setText(d[1])
            self.preview_rule()

    def _rule(self):
        pat, grp = self.rule_pattern.text().strip(), self.rule_group.text().strip()
        if not pat or not grp:
            self.note.setText("Enter a pattern and a group name (e.g. {1}).")
            return None
        return pat, grp

    def preview_rule(self) -> dict | None:
        """Show which groups a rule would make, without changing anything."""
        r = self._rule()
        if r is None or not self._need_ws():
            return None
        import re

        ids = [self.ws.image_id(p) for p in self.main.images]
        try:
            found = Groups.preview_rule(ids, *r)
        except re.error as e:
            self.note.setText(f"Pattern error: {e}")
            return None
        n = sum(len(v) for v in found.values())
        listing = ", ".join(f"{g} ({len(v)})" for g, v in list(found.items())[:12])
        more = f" and {len(found) - 12} more" if len(found) > 12 else ""
        self.note.setText(f"Preview: {n} of {len(ids)} images into {len(found)} groups: {listing}{more}."
                          + (f" {len(ids) - n} don't match." if len(ids) - n else ""))
        return found

    def apply_rule(self):
        r = self._rule()
        if r is None or not self._need_ws() or self.preview_rule() is None:
            return None
        found = self.groups.add_rule(*r, image_ids=[self.ws.image_id(p) for p in self.main.images])
        for top in sorted({g.split("/")[0] for g in found}):  # tick the strains for comparing
            self.groups.hold(top)
        if "WT" in self.groups.held:  # wild type is the usual reference
            self.groups.set_reference("WT")
        self.reload()
        self.main._groups_changed()
        return found

    # ------------------------------------------------------------------ comparing
    def refresh(self, recollect: bool = False):
        """Update the table; ``recollect`` re-reads every image's results first."""
        self._recollect = recollect
        g = self.groups
        self.table.setRowCount(0)
        if g is None:
            self.summary = self.ebs = self.cells = pd.DataFrame()
            return
        results = self.ws.all_results() if not self._recollect else self.ws.collect_results()
        self._recollect = False
        m = self.measure.currentData()
        cells = self.ws.all_cells() if not recollect else self.ws.collect_cells()
        self.summary, self.ebs = compare(results, g, list(g.held), data=self.data.currentText(),
                                         good_only=self.which.currentData(), measure=m,
                                         cells=cells if len(cells) else None)
        self.cells = compare_cells(cells, g, list(g.held),
                                   count="ebs_good" if self.which.currentData() else "ebs_marked")[1] \
            if len(cells) else pd.DataFrame()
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
                              f"against the reference ({g.held[0]}, first row). EBs / cell: every cell outlined under Cells counts, "
                              f"also cells with none; cells cut by the image edge or flagged are left out. Export for "
                              f"per-image or other statistics.")

    def group_gallery(self):
        """Held groups side by side: overviews of each image with its EBs, and EB tiles tagged by image."""
        if self.ebs.empty:
            self.refresh(recollect=True)
        if self.ebs.empty:
            self.note.setText("No measured EBs in the ticked groups.")
            return None
        from .. import explain, stack

        main, ws = self.main, self.ws
        ebs = self.ebs.copy()
        sections = [{"group": g, "ebs": ebs[ebs["group"] == g]} for g in dict.fromkeys(ebs["group"])]
        m = ws.manifest()
        paths = dict(zip(m["image_id"].astype(str), m["image_path"]))
        channel, cfg, ctx = main.channel.value(), main._explain_cfg(), main.context_um()
        pick = self.gallery_pick.currentData()
        dst = ws.results_dir / "eb_gallery_groups.png"

        def load(iid):
            path = paths[iid]
            si = stack.stack_info(path)
            own = ws.image_info(path)
            px = own.get("pixel_um") or si.pixel_um or (ws.settings.get("image_defaults") or {}).get("pixel_um")
            if not px:
                raise ValueError(f"pixel size unknown for {iid}: set it under Image info")
            z = own.get("z_um") or si.z_um
            return stack.lazy_dapi(path, channel), float(px), z, Path(path).stem

        def run(progress):
            return explain.group_gallery(sections, load, dst, cfg, pick=pick, context_um=ctx)

        main._start_job("Drawing EBs by group", run, lambda p: main._media(
            p, "EBs by group", "Each group: its images with EBs circled (letters), then EB tiles tagged with the "
            "image letter and mark. One intensity scale for all groups."), indeterminate=True)
        return dst

    def run_mixed(self, wait: bool = False):
        """Fit the mixed model on the ticked groups (reference = first) in R, in the background."""
        g = self.groups
        if g is None or len(g.held) < 2:
            self.mixed_note.setText("Tick at least two groups; the first is the reference (control).")
            return None
        from .. import mixed

        ws, paths = self.ws, list(g.held)
        kw = dict(data=self.data.currentText(), good_only=self.which.currentData(),
                  measure=self.measure.currentData(), random=self.random.currentData())

        def run(progress=None):
            try:
                return mixed.from_workspace(ws, g, paths, **kw)
            except Exception as e:  # noqa: BLE001 - shown in the window
                return e

        if wait:
            return self._mixed_done(run())
        self.mixed_note.setText("Running the mixed model in R…")
        self.main._start_job("Mixed model", run, self._mixed_done, indeterminate=True)
        return None

    def run_stats(self, wait: bool = False, animation: bool = True):
        """Mixed model + classic tests + animation on the ticked groups, using the hand review."""
        g = self.groups
        if g is None or len(g.held) < 2:
            self.mixed_note.setText("Tick at least two groups; the first is the reference (control).")
            return None
        from .. import stats

        ws, paths = self.ws, list(g.held)
        kw = dict(data=self.data.currentText(), measure=self.measure.currentData(),
                  random=self.random.currentData(), animation=animation)

        def run(progress=None):
            try:
                return stats.run_all(ws, g, paths, **kw)
            except Exception as e:  # noqa: BLE001 - shown in the window
                return e

        if wait:
            return self._stats_done(run())
        self.mixed_note.setText("Running the statistics (the mixed model runs in R)…")
        self.main._start_job("Statistics", run, self._stats_done, indeterminate=True)
        return None

    def _stats_done(self, res):
        if isinstance(res, Exception):
            self.mixed_note.setText(f"Statistics failed: {res}")
            return res
        self.stats = res
        self.save_graphs_btn.setEnabled(True)
        if res.mixed is not None:
            self._mixed_done(res.mixed)
        c = res.classic
        lines = []
        for g in pd.unique(c["group"]):
            parts = []
            for unit, name in (("cell mean", "per cell"), ("cell count", "EBs per cell")):
                for test, short in (("Welch t-test", "t"), ("Mann-Whitney U", "MWU")):
                    x = c[(c["group"] == g) & (c["unit"] == unit) & (c["test"] == test)]
                    if len(x):
                        parts.append(f"{short} {name} p={_fmt_p(x['p_holm'].iloc[0])}")
            lines.append(f"{g}: " + ", ".join(parts))
        head = (self.mixed_note.text() + "\n") if res.mixed is not None else (
            f"Mixed model not run: {res.mixed_error}\n" if res.mixed_error else "")
        self.mixed_note.setText(head + "Classic tests vs " + res.control + " (Holm): " + "; ".join(lines)
                                + f". Report: {res.report_md}")
        for key, title, cap in (
                ("cells", "EBs per cell by strain", "Each dot is one cell (cells with no EB count). "
                 "Line = median, box = middle half. p-values vs the reference: mixed model (Dunnett), t-test, MWU."),
                ("EB", f"Good EBs by strain: {res.measure}", "Each dot is one Good EB (your reviewed calls). "
                 "They start in one bin per strain, then drop to their value. Line = median, box = middle half. "
                 "p-values vs the reference: mixed model (Dunnett, the one to report), and t-test / MWU on cell means "
                 "(Holm). Every test is in report.md.")):
            if key in res.gifs:
                self.main._media(res.gifs[key], title, cap)
        hist = [f for f in res.graphs if f.name.endswith("_histogram.png")]
        if hist:
            self.main._media(hist[0], f"{res.measure}: histogram per strain",
                             "One panel per strain, same bins; y = % of that strain's EBs, dashed line = median. "
                             "The long right tail is why the mixed model uses a Gamma family. Save graphs… copies "
                             "every graph as PNG and SVG.")
        return res

    def save_graphs(self, dst: str | None = None):
        """Copy the last statistics run's graphs and animations to a folder."""
        if self.stats is None:
            return None
        if not dst:
            dst = QFileDialog.getExistingDirectory(self, "Save graphs to", str(self.stats.folder))
            if not dst:
                return None
        from .. import stats

        files = stats.save_graphs(self.stats, dst)
        self.mixed_note.setText(f"Saved {len(files)} graphs and animations to {dst}")
        return files

    def _mixed_done(self, res):
        from ..mixed import RNotAvailable

        self.mixed_table.setRowCount(0)
        if isinstance(res, RNotAvailable):
            self.mixed_note.setText(str(res))
            return res
        if isinstance(res, Exception):
            self.mixed_note.setText(f"Mixed model failed: {res}")
            return res
        self.mixed = res
        t = res.table()
        self.mixed_table.setRowCount(len(t))
        for i, row in t.iterrows():
            for j, (key, _) in enumerate(MIXED_COLUMNS):
                v = row.get(key, "")
                txt = "" if pd.isna(v) else (_fmt_p(v) if key.startswith("p_") else _fmt(v))
                self.mixed_table.setItem(i, j, QTableWidgetItem(txt))
        self.mixed_table.resizeColumnsToContents()
        bad = res.diagnostics[~res.diagnostics["ok"].astype(bool)]["check"].tolist()
        i = res.info
        left = i.get("EBs", 0) - i.get("used", 0)
        self.mixed_note.setText(
            f"{MEASURES.get(res.measure, res.measure)}: Gamma GLMM, random effect {RANDOM_LABELS[res.random]}; "
            f"ratio = group mean / {res.control}. {i.get('used', '?')} EBs used"
            + (f", {left} left out (in no cell or images without cells)" if left else "") + ". "
            + ("Model checks: all OK." if not bad else f"Model checks to look at: {', '.join(bad)}.")
            + f" Report and plots: {res.folder}")
        self.main._media(res.diagnostics_png, "Mixed model checks",
                         "Top left: residuals on the line = the Gamma model fits. Top right: residuals alike in "
                         "every group. Bottom left: cell effects on the line. Bottom right: the red line inside "
                         "the grey = spread as expected. Full report: report.md in the same folder.")
        return res

    def export(self, dst: str | None = None) -> Path | None:
        """Write ``compare_summary.csv`` (one row per group), ``compare_ebs.csv`` (every EB with its group)
        and, when cells were outlined, ``compare_cells.csv`` (every cell with its group and EB count)."""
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
        written = [dst.name, ebs.name]
        if getattr(self, "cells", None) is not None and len(self.cells):
            cf = dst.with_name(f"{stem}_cells.csv")
            self.cells.to_csv(cf, index=False)
            written.append(cf.name)
        self.note.setText(f"Wrote {', '.join(written)} in {dst.parent}")
        return dst


def _fmt_p(p) -> str:
    """A p value as the reports print it: a p of 0 from R is "< 0.0001", never "0"."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return str(p)
    return "" if math.isnan(p) else ("< 0.0001" if p < 1e-4 else f"{p:.4f}")


def _fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.3g}" if abs(v) < 0.01 else f"{v:.3f}"
    return str(v)
