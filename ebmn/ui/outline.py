"""Drag points on a cell's outline: the cell follows them.

The points go on a shapes layer in napari's 'direct' mode (drag a point to move it). They are handles on the
cell's full outline (``cells.Outline``), so there can be few or many of them (``set_count``)
without changing the cell. A yellow line follows while dragging; the 'Cells' labels layer is redrawn each time a
point is let go, so the outline shown is the one that will be saved. Saving stays with the caller: the
review window's 'Save outline' (``cells.polygon`` on the saved cells) or the panel's 'Save cells + count EBs'.
"""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QHBoxLayout, QPushButton, QSpinBox, QWidget

POINTS_LAYER = "Cell outline (drag points)"
LINE_LAYER = "Cell outline (line)"  # look only: the full outline while a point is dragged
ON_TOP = "translucent_no_depth"  # else napari can hide flat (2D) layers behind the image stack
SPACING_UM = 3.0  # one point every 3 µm along the outline, until another number is asked for
MIN_POINTS, MAX_POINTS = 4, 120

HELP = ("Drag the white points to move the outline; the cell follows. The buttons add or remove a point (keys I "
        "and X; D drags again), the box sets how many there are. The cell's shape stays until you drag.")


class CountOfPoints(QSpinBox):
    """How many points there are. The mouse wheel never changes it."""

    def __init__(self):
        super().__init__()
        self.setSuffix(" points")
        self.setRange(MIN_POINTS, MAX_POINTS)
        self.setKeyboardTracking(False)  # typing 12 is 12, not 1 and then 12
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip("How many points are around the outline: a few for a plain oval, more for a cell squeezed "
                        "between others. Changing it keeps the cell's shape. The next cell starts with the number "
                        "you chose.")

    def wheelEvent(self, ev):
        ev.ignore()


class PointTools(QWidget):
    """What a click on the points does (drag, add or remove one; the active one is lit) and how many there are.
    Only there while a cell's points are in the viewer (``show_tools``)."""

    def __init__(self, main):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.modes = {}
        for mode, text, tip in (("direct", "Drag (D)", "Key D. Drag a point to move the outline."),
                                ("vertex_insert", "Add (I)", "Key I. Click on the outline to add a point there."),
                                ("vertex_remove", "Remove (X)", "Key X. Click a point to take it away; the cell's "
                                                                 "shape stays.")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setStyleSheet("QPushButton:checked { background-color: #f0e442; color: black; font-weight: bold; }")
            b.clicked.connect(lambda _c=False, m=mode: set_mode(main, m))
            row.addWidget(b)
            self.modes[mode] = b
        self.count = CountOfPoints()
        self.count.valueChanged.connect(lambda n: set_count(main, n))
        row.addWidget(self.count)
        self.hide()

    def show_tools(self, layer):
        """Follow ``layer``, the points in the viewer (None: hide)."""
        on = layer is not None and len(layer.data) > 0
        if on:
            n = len(layer.data[-1])
            was = self.count.blockSignals(True)
            self.count.setRange(min(MIN_POINTS, n), max(MAX_POINTS, n))
            self.count.setValue(n)
            self.count.blockSignals(was)
            for mode, b in self.modes.items():
                b.setChecked(str(layer.mode) == mode)
        self.setVisible(on)


def start(main, cell: int, spacing_um: float = SPACING_UM):
    """Put cell ``cell``'s outline points on the viewer (``main`` is the panel, with its 'Cells' layer).
    Returns the shapes layer, or None if the cell is not on the layer."""
    from .. import cells as cm
    from .widget import CELLS

    cells_layer = main._layer(CELLS)
    if cells_layer is None:
        return None
    before = np.asarray(cells_layer.data).copy()
    if not (before == int(cell)).any():
        return None
    px = float(main.info.get("pixel_um", 1.0)) or 1.0
    shape = cm.Outline(before, int(cell), getattr(main, "outline_count", None), spacing_um / px)
    stop(main)
    line = main.viewer.add_shapes([_closed(shape.line)], shape_type="path", name=LINE_LAYER, scale=cells_layer.scale,
                                  edge_color="yellow", face_color="transparent", edge_width=0.5, blending=ON_TOP)
    layer = main.viewer.add_shapes([shape.points], shape_type="polygon", name=POINTS_LAYER, scale=cells_layer.scale,
                                   edge_color="transparent", face_color="transparent", edge_width=0.5, blending=ON_TOP)
    layer.metadata.update(ebmn_cell=int(cell), ebmn_before=before, ebmn_outline=shape)
    _ready(main, layer)

    def follow(event=None):
        action = str(getattr(event, "action", "changed") or "changed").lower()
        if not action.endswith(("changed", "added", "removed")):
            return  # still dragging: redraw once the point is let go
        if len(layer.data):
            if shape.update(_drawn(layer)):
                cells_layer.data = preview(layer).astype(np.int32)
                line.data = [_closed(shape.line)]
        else:  # napari takes the whole outline away with one of its last three points: put them back
            layer.add(shape.points, shape_type="polygon", edge_color="transparent", face_color="transparent")
            layer.selected_data = {0}
        _show_tools(main)

    def drag(_layer, event):
        yield
        while event.type == "mouse_move":
            now = _drawn(layer) if len(layer.data) else shape.points
            if len(now) == len(shape.points) and not np.allclose(now, shape.points, atol=1e-3):
                line.data = [_closed(shape.pulled(now)[0])]
            yield

    layer.events.data.connect(follow)
    layer.events.mode.connect(lambda _e=None: _show_tools(main))
    layer.mouse_drag_callbacks.append(drag)
    _show_tools(main)
    return layer


def set_count(main, n: int):
    """``n`` points around the outline as it is now (also after dragging); the cell does not change. The next
    cell starts with ``n`` too."""
    layer = main._layer(POINTS_LAYER)
    if layer is None or not len(layer.data):
        return
    main.outline_count = int(n)
    layer.data = [layer.metadata["ebmn_outline"].set_count(n)]
    _ready(main, layer)


def _ready(main, layer):
    layer.selected_data = {0}  # its points show and can be dragged straight away
    layer.mode = "direct"
    main.viewer.layers.selection.active = layer


def set_mode(main, mode: str):
    """What a click does: ``direct`` (drag), ``vertex_insert`` or ``vertex_remove``."""
    layer = main._layer(POINTS_LAYER)
    if layer is not None:
        layer.selected_data = {0}
        layer.mode = mode
        main.viewer.layers.selection.active = layer
    _show_tools(main)


def _show_tools(main):
    """The point tools (panel and review window) show what is on now."""
    main.cell_point_tools.show_tools(main._layer(POINTS_LAYER))
    if main.review_window is not None:
        main.review_window._outline_buttons()


def _drawn(layer) -> np.ndarray:
    return np.asarray(layer.data[-1])[:, -2:]


def _closed(line: np.ndarray) -> np.ndarray:
    from skimage.measure import approximate_polygon

    return approximate_polygon(np.vstack([line, line[:1]]), 0.3)  # fewer corners: quick to draw


def points(main) -> np.ndarray | None:
    """The full outline as it is now (row, column in pixels), or None if there is no outline layer."""
    layer = main._layer(POINTS_LAYER)
    if layer is None or not len(layer.data):
        return None
    return layer.metadata["ebmn_outline"].line


def preview(layer) -> np.ndarray:
    """The cells as they were when the points were put down, with the cell redrawn if its outline moved."""
    from .. import cells as cm

    before, shape = layer.metadata["ebmn_before"], layer.metadata["ebmn_outline"]
    if not len(layer.data) or not shape.moved:
        return before
    return cm.polygon(before, layer.metadata["ebmn_cell"], shape.line)


def cell(main) -> int | None:
    layer = main._layer(POINTS_LAYER)
    return None if layer is None else int(layer.metadata.get("ebmn_cell", 0)) or None


def stop(main, undo: bool = False):
    """Take the points off the viewer; ``undo`` puts the cell back as it was before."""
    from .widget import CELLS

    layer = main._layer(POINTS_LAYER)
    if layer is not None:
        if undo and main._layer(CELLS) is not None:
            main._layer(CELLS).data = np.asarray(layer.metadata["ebmn_before"]).astype(np.int32)
        main.viewer.layers.remove(POINTS_LAYER)
    if main._layer(LINE_LAYER) is not None:
        main.viewer.layers.remove(LINE_LAYER)
    _show_tools(main)
