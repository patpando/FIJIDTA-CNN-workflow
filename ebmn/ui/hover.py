"""Hover help: what a button or box does, and its key, in plain words.

``hover(window)`` gives every control below ``window`` that has no tip of its own one: from ``TIPS`` by its text, or
from the label beside it in a form. It also makes long tips wrap (Qt shows a plain one as a single line, wider than
a laptop screen). Buttons whose text means different things in different places (OK, Save) set their tip where they
are made. ``missing(window)`` lists controls without help; a test keeps it empty."""

from __future__ import annotations

from html import escape

from qtpy.QtWidgets import (
    QAbstractButton, QAbstractSlider, QAbstractSpinBox, QComboBox, QFormLayout, QLineEdit, QScrollBar, QTabBar, QWidget,
)

TIPS = {
    # review window: top
    "only not reviewed": "On the EBs tab, list only the EBs without a G, B or S.",
    "Export answer key (ebmn tune)…": "Save your G and B calls as the right answers for tuning the settings "
                                      "(ebmn tune). S calls are left out.",
    "Save outlines": "Save the outlines you changed on this image and count its EBs and MICs again.",
    "Hide overview": "Hide or show the picture of the whole image.",
    "Show overview": "Hide or show the picture of the whole image.",
    "Markers…": "Change the colour, shape and size of every marker and outline.",
    # one cell
    "keep": "A whole, real cell: it counts in EBs per cell. Click ✕ to take the call away.",
    "exclude": "Leave this cell out of EBs per cell (cut off by the image edge, or not a cell).",
    "Fix in viewer": "Open this image in the viewer to paint or erase the outline with the brush. Then click "
                     "'Save fixed outline'.",
    "Save fixed outline": "Save the outline you painted in the viewer.",
    "Merge": "Join this cell with the one picked on the left. Saved at once.",
    # the fix window
    "Threshold": "Select everything brighter than a number you set.",
    "Circle": "Draw the selection as a circle.",
    "Points": "Click points around the EB.",
    "Clear points": "Take away the points you clicked and start again.",
    "Use this selection": "Save this as the EB's selection. FIJIDTAcc's own is kept in its table.",
    "Use the painted one": "Save what you painted in the viewer as the EB's selection.",
    # MICs slice by slice
    "Mark MIC": "A click marks a MIC on this slice; a click on a mark takes it away.",
    "Mark mitotic MIC (ch3)": "A click marks a dividing MIC on this slice; a click on a mark takes it away.",
    "Clear marks": "Take every MIC mark of this cell away. Nothing is saved until you click Save.",
    # markers
    "Back to defaults": "All colours, shapes and sizes back to how they came.",
    # panel
    "…": "Pick the file or folder.",
    "Top-hat": "Removes the slowly changing background and keeps small bright spots.",
    "Difference of Gaussians": "Brings out spots between two sizes: one blur minus a wider one.",
    "CLAHE": "Raises the contrast in each small area of the image.",
    "Gaussian blur": "Smooths out pixel noise.",
    "Show filtered": "Show the image as the CNN sees it, as a layer. Only to look at.",
    "Show each step": "Show the image after each filter, as layers. Only to look at.",
    "Use for new CNN training": "Train new models with these filters. Models you already have keep their own.",
    "Use for CNN + measuring": "Find and measure EBs on the deconvolved copy. Its results are saved apart from the "
                               "raw ones.",
    "Side by side": "Show the raw and the deconvolved image next to each other.",
    "Keep deconvolved stacks on disk (about one channel's size each)": "Off: they are made again when needed.",
    "Keep FIJIDTAcc's EB images (needed later for U-Net training)": "Only measuring with Fiji makes these images, "
                                                                    "so it is used when a launcher is set.",
    "Make an EB gallery after measuring (one picture)": "One picture with every EB and its selection.",
    "Make a 'how it was measured' animation for every EB (slower)": "One GIF per EB showing FIJIDTAcc's steps.",
    "Show the algorithm on my first mark while measuring": "Something to watch while it measures. Results stay the "
                                                          "same.",
    "Include subfolders": "Also list the images in folders inside the data folder.",
    "Add another folder…": "List the images of one more folder too.",
    "Package outputs (.zip)": "One zip with marks, results and settings to share. No raw images or models in it.",
    "Add selected images": "Put the images selected in the list into the group named on the left.",
    "Compare groups…": "Tables, plots and statistics for each group (strain, replicate).",
    "Review EBs and cells…": "Check EBs and cells by hand: calls, selections, outlines and counts.",
    "3D view": "Turn the stack in 3D. Click again for slices.",
    "Reset view": "Back to the whole image.",
    "Undo (Ctrl+Z)": "Take back the last change to the marks. Key: Ctrl+Z.",
    "Redo (Ctrl+Y)": "Do the change you took back again. Key: Ctrl+Y.",
    "1. Open one stack…": "Open one image file.",
    "Accept shown": "Turn the CNN's suggestions that are shown into EB marks.",
    "Save premarked TIFF…": "A copy of the image with your marks on it, as Fiji and FIJIDTAcc read them.",
    "Export marks CSV…": "Save this image's marks as a table.",
    "Export results CSV…": "Save this image's measurements as a table.",
    "Show EB boxes, stacks and masks": "Show the boxes and masks FIJIDTAcc made for each EB, as layers.",
    "Explain selected EB": "Pictures and an animation of how the EB picked in the table was measured.",
    "EB gallery": "One picture with every EB of this image and its selection.",
}


def _wrapped(tip: str) -> str:
    return tip if tip.lstrip().startswith("<") else f"<p style='white-space:normal'>{escape(tip, quote=False)}</p>"


def _controls(window: QWidget):
    for w in window.findChildren(QWidget):
        if not isinstance(w, (QAbstractButton, QAbstractSpinBox, QAbstractSlider, QComboBox, QLineEdit)):
            continue
        inside = isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox, QLineEdit, QTabBar))  # Qt's own parts
        if not inside and not isinstance(w, QScrollBar) and not w.objectName().startswith("qt_"):
            yield w


def hover(window: QWidget):
    for form in window.findChildren(QFormLayout):
        for i in range(form.rowCount()):
            label, field = form.itemAt(i, QFormLayout.LabelRole), form.itemAt(i, QFormLayout.FieldRole)
            tip = label.widget().toolTip() if label is not None and label.widget() is not None else ""
            if not tip or field is None:
                continue
            for w in ([field.widget()] if field.widget() is not None else
                      [field.layout().itemAt(k).widget() for k in range(field.layout().count())]):
                if w is not None and not w.toolTip() and not (hasattr(w, "text") and w.text() in TIPS):
                    w.setToolTip(tip)
    for w in _controls(window):
        if not w.toolTip() and isinstance(w, QAbstractButton):
            w.setToolTip(TIPS.get(w.text().replace("&", ""), ""))
    for w in window.findChildren(QWidget):
        if w.toolTip():
            w.setToolTip(_wrapped(w.toolTip()))


def missing(window: QWidget) -> list[str]:
    """Controls nobody explains: no tip of their own, nor from the box they are in (Qt shows that one then)."""
    out = []
    for w in _controls(window):
        p = w
        while p is not None and p is not window and not p.toolTip():
            p = p.parentWidget()
        if p is None or not p.toolTip():
            out.append(f"{type(w).__name__} {w.text() if hasattr(w, 'text') else ''!r}")
    return out
