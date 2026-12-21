"""Drag points on a cell's outline: the cell follows them.

The cell's outline goes on a shapes layer as one polygon with a point every few microns, in napari's
'direct' mode (drag a point to move it). The 'Cells' labels layer is redrawn from the polygon each time a
point is let go, so the outline shown is the one that will be saved. Saving stays with the caller: the
review window's 'Save outline' (``cells.polygon`` on the saved cells) or the panel's 'Save cells + count EBs'.
"""

from __future__ import annotations

import numpy as np

POINTS_LAYER = "Cell outline (drag points)"
SPACING_UM = 3.0  # one point every 3 µm along the outline (a Tetrahymena cell gets ~30-60)

HELP = ("Drag the white points to move the outline; the cell follows. "
        "Add a point: press I, click on the line. Remove one: press X, click it. Back to dragging: press D.")


def start(main, cell: int, spacing_um: float = SPACING_UM):
    """Put cell ``cell``'s outline points on the viewer (``main`` is the panel, with its 'Cells' layer).
    Returns the shapes layer, or None if the cell is not on the layer."""
    from .. import cells as cm
    from .widget import CELLS

    cells_layer = main._layer(CELLS)
    if cells_layer is None:
        return None
    before = np.asarray(cells_layer.data).copy()
    px = float(main.info.get("pixel_um", 1.0)) or 1.0
    pts = cm.outline_points(before, int(cell), spacing_um / px)
    if pts is None:
        return None
    stop(main)
    layer = main.viewer.add_shapes([pts], shape_type="polygon", name=POINTS_LAYER, scale=cells_layer.scale,
                                   edge_color="yellow", face_color="transparent", edge_width=0.5)
    layer.metadata.update(ebmn_cell=int(cell), ebmn_before=before)
    layer.selected_data = {0}  # its points show and can be dragged straight away
    layer.mode = "direct"
    main.viewer.layers.selection.active = layer

    def follow(event=None):
        action = str(getattr(event, "action", "changed") or "changed").lower()
        if not action.endswith(("changed", "added", "removed")):
            return  # still dragging: redraw once the point is let go
        cells_layer.data = preview(layer).astype(np.int32)

    layer.events.data.connect(follow)
    return layer


def points(main) -> np.ndarray | None:
    """The outline as it is now (row, column in pixels), or None if there is no outline layer."""
    layer = main._layer(POINTS_LAYER)
    if layer is None or not len(layer.data):
        return None
    return np.asarray(layer.data[-1])[:, -2:]


def preview(layer) -> np.ndarray:
    """The cells as they were when the points were put down, with the cell redrawn from the points."""
    from .. import cells as cm

    before = layer.metadata["ebmn_before"]
    if not len(layer.data):
        return before
    return cm.polygon(before, layer.metadata["ebmn_cell"], np.asarray(layer.data[-1])[:, -2:])


def cell(main) -> int | None:
    layer = main._layer(POINTS_LAYER)
    return None if layer is None else int(layer.metadata.get("ebmn_cell", 0)) or None


def stop(main, undo: bool = False):
    """Take the points off the viewer; ``undo`` puts the cell back as it was before."""
    from .widget import CELLS

    layer = main._layer(POINTS_LAYER)
    if layer is None:
        return
    if undo and main._layer(CELLS) is not None:
        main._layer(CELLS).data = np.asarray(layer.metadata["ebmn_before"]).astype(np.int32)
    main.viewer.layers.remove(POINTS_LAYER)
