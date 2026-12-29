"""Hand work in the review is never lost, moved to another EB or cell, or changed without a deliberate click."""

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("napari")

import tifffile  # noqa: E402
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from qtpy.QtGui import QKeyEvent, QWheelEvent  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QPushButton  # noqa: E402

from ebmn.review import Review, duplicates, renumbered  # noqa: E402
from ebmn.ui import outline  # noqa: E402
from ebmn.ui.widget import CELLS, MARKS, EBMNWidget  # noqa: E402
from ebmn.workspace import Workspace  # noqa: E402
from test_cells import PX, made_up_cells  # noqa: E402


def table(pts, quality=("G", "G", "G", "B")):
    """A FIJIDTAcc table of these marks, each measured where it was marked."""
    return pd.DataFrame([{"Label": "a", "Mark": k, "Quality": q, "Area": 1.0 + k / 10, "Mean": 900.0, "EB Threshold": 400.0,
                          "watershed": 0, "circularity": 0.9, "Center X": p.x, "Center Y": p.y, "Slice": 3,
                          "User X": p.x, "User Y": p.y, "User Slice": 3}
                         for k, (p, q) in enumerate(zip(pts.itertuples(), quality), 1)])


@pytest.fixture
def app(make_napari_viewer, tmp_path, qtbot):
    """(panel, review window, image a, image b): two images with 4 measured EBs in 3 cells, review open."""
    widget = EBMNWidget(make_napari_viewer())
    widget.viewer.window.add_dock_widget(widget)
    dapi, pts, truth = made_up_cells()
    data = tmp_path / "data"
    data.mkdir()
    widget.channel.setValue(1)
    for n in "ab":
        tifffile.imwrite(data / f"{n}.tif", dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                         metadata={"axes": "ZCYX", "unit": "micron", "spacing": 1.0})
    widget.open_folder(str(data))
    for n in "ab":
        p = data / f"{n}.tif"
        widget.ws.save_marks(p, pts)
        widget.ws.save_results(p, table(pts))
        widget.ws.save_cells(p, truth, PX, pts, dapi, widget._cells_cfg())
    widget.load(str(data / "a.tif"))
    win = widget.open_review()
    win.scope_ids = lambda: ["a.tif", "b.tif"]
    win.reload()
    win.resize(1300, 850)
    win.show()
    win.activateWindow()
    QApplication.processEvents()
    widget.ask_outlines = lambda: pytest.fail("asked about outlines without a reason")
    return widget, win, data / "a.tif", data / "b.tif"


def all_seen(win):
    """Scroll through the image's EBs, as a reviewer does."""
    for k in range(len(win.rows)):
        win._scroll_to(k)
        win._note_seen()


def seven(pts):
    """7 marks (3 of them a few pixels from another one)."""
    return pd.concat([pts, pts.assign(x=pts["x"] + 4)], ignore_index=True)[:7]


def on_cells(win):
    win.tabs.setCurrentIndex(1)
    QApplication.processEvents()


def row_of(win, cell):
    return next(r for r in win.cell_rows if r.key[1] == cell)


# ---------------------------------------------------------------- reviews stay with their cell and EB
def test_cell_reviews_stay_with_their_cell(app):
    widget, win, a, _ = app
    on_cells(win)
    win.edit_cell(row_of(win, 1), "delete")
    at = row_of(win, 2).row["x"]
    row_of(win, 2).set("keep", "exclude")
    widget.save_cells()  # the panel's 'Save cells + count EBs': numbers stay
    c = Review(widget.ws).cells_queue(["a.tif"])
    assert c["cell"].tolist() == [2, 3] and c.loc[c["Keep review"] == "exclude", "x"].tolist() == [at]
    # cells found again get new numbers: the review goes with the cell
    labels, _ = widget.ws.load_cells(a)
    widget._show_cells(np.where(labels == 2, 1, np.where(labels == 3, 2, 0)))
    widget.save_cells()
    c = Review(widget.ws).cells_queue(["a.tif"])
    assert c["cell"].tolist() == [1, 2] and c.loc[c["Keep review"] == "exclude", "x"].tolist() == [at]
    assert "the review follows" in " ".join(Review(widget.ws).audit_log()["note"])


def test_eb_reviews_follow_their_mark(app):
    widget, win, a, _ = app
    rv = win.review
    q = win.queue[win.queue["image_id"] == "a.tif"].set_index("Mark")
    rv.set_eb("a.tif", 1, "quality", "B", row=q.loc[1])
    rv.set_eb("a.tif", 2, "quality", "B", row=q.loc[2])
    rv.save_selection("a.tif", 2, np.ones((4, 4), bool), (3, 5), 3)
    _, pts, _ = made_up_cells()
    fewer = pts.drop(index=0).reset_index(drop=True)  # mark 1 deleted: 2 is now 1
    widget.ws.save_results(a, table(fewer, ("G", "G", "B")))
    rv = Review(widget.ws)
    t = rv.with_reviews(widget.ws.load_results(a).assign(image_id="a.tif"))
    assert t["Quality review"].tolist() == ["B", "", ""] and t["User X"].iloc[0] == pts["x"].iloc[1]
    assert rv.load_selection("a.tif", 1)[1] == (3, 5) and rv.load_selection("a.tif", 2) is None
    assert "its review dropped" in " ".join(rv.audit_log()["note"])
    # the open window's next change does not write its older copy back
    win.review.set_eb("a.tif", 3, "quality", "B")
    e = Review(widget.ws).ebs
    assert sorted(e.loc[e["image_id"] == "a.tif", "mark"]) == ["1", "3"]


def test_renumbered_marks():
    old = pd.DataFrame({"Mark": [1, 2, 3, 4], "User X": [10, 50, 50, 90], "User Y": 5.0, "User Slice": [1, 2, 3, 4]})
    new = pd.DataFrame({"Mark": [1, 2, 3], "User X": [50, 50, 96], "User Y": 5.0, "User Slice": [2, 3, 4]})
    assert renumbered(old, new) == {1: None, 2: 1, 3: 2, 4: None}
    assert renumbered(old, old.assign(**{"User X": old["User X"] + 6})) == {1: 1, 2: 2, 3: 3, 4: 4}  # only nudged


def test_a_review_of_another_eb_is_not_used(app):
    widget, win, a, _ = app
    q = win.queue[win.queue["image_id"] == "a.tif"].set_index("Mark")
    win.review.set_eb("a.tif", 1, "quality", "B", row=q.loc[1])
    t = widget.ws.load_results(a).assign(image_id="a.tif")
    t.loc[0, "User X"] += 60  # a workspace renumbered before reviews followed
    t = win.review.with_reviews(t)
    assert t["Reviewed Quality"].iloc[0] == "G" and "another EB" in t["Review note"].iloc[0]


def test_reviews_reset_on_disk_are_not_written_back(app):
    widget, win, *_ = app
    win.review.set_eb("a.tif", 1, "quality", "B")
    (win.review.dir / "ebs.csv").unlink()
    win.review.set_eb("a.tif", 2, "quality", "G")
    assert Review(widget.ws).ebs["mark"].tolist() == ["2"]


# ---------------------------------------------------------------- nothing without a deliberate click
def test_all_good_twice_leaves_the_next_page_alone(app, qtbot):
    widget, win, *_ = app
    all_seen(win)
    for _ in range(3):
        QTest.mouseClick(win.good_ebs_btn, Qt.LeftButton)
    assert set(Review(widget.ws).ebs["image_id"]) == {"a.tif"} and win.page == 1
    qtbot.waitUntil(win.good_ebs_btn.isEnabled, timeout=3000)
    on_cells(win)
    win.cell_page = 0
    win._fill_cells()
    for _ in range(3):
        QTest.mouseClick(win.good_cells_btn, Qt.LeftButton)
    assert set(Review(widget.ws).cells["image_id"]) == {"a.tif"} and win.cell_page == 1


@pytest.mark.parametrize("answer", ["ebs", "next", "stay"])
def test_cells_all_good_names_ebs_without_a_call(app, answer):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    widget.ws.save_results(a, table(seven(pts), "GGGBGGG"))
    win.reload()
    for r in win.rows[:5]:
        r.set("quality", "G")
    on_cells(win)
    win.cell_page = 0
    win._fill_cells()
    asked = []
    win.ask_open_ebs = lambda iid, rows: asked.append((iid, win._name_open(rows))) or answer
    before = len(Review(widget.ws).ebs)
    win.all_good_cells()
    assert asked == [("a.tif", "EB 6, EB 7")]
    assert len(Review(widget.ws).ebs) == before  # never called for the reviewer
    assert Review(widget.ws).cell("a.tif", 1)["keep"] == "keep"
    if answer == "ebs":
        assert win.tabs.currentIndex() == 0 and win.rows[win.current].key[:2] == ("a.tif", 6)
        all_seen(win)
        win.all_good_ebs()
        assert not win.open_ebs(image="a.tif")
        on_cells(win)
        win.cell_page = 0
        win._fill_cells()
        win.all_good_cells()
        assert len(asked) == 1 and win.cell_page == 1  # every EB called: straight on
    else:
        assert win.tabs.currentIndex() == 1 and win.cell_page == (answer == "next")


def test_all_good_stays_for_an_s(app, qtbot):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    widget.ws.save_results(a, table(pts, "GSGB"))
    win.reload()
    all_seen(win)
    win.all_good_ebs()
    r = Review(widget.ws)
    assert [r.eb("a.tif", k).get("quality", "") for k in (1, 2, 3, 4)] == ["G", "", "G", "B"]
    assert win.page == 0 and win.rows[win.current].key[1] == 2 and "EB 2 (S) left for you" in win.status.text()
    win.rows[1].set("quality", "B")
    win.all_good_ebs()
    assert win.page == 1 and Review(widget.ws).eb("a.tif", 2)["quality"] == "B"


def test_saturated_is_a_call_of_its_own(app):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    widget.ws.save_results(a, table(pts, "GSSB"))
    win.reload()
    all_seen(win)
    win.all_good_ebs()
    assert win.page == 0 and win.rows[win.current].key[1] == 2
    win._key("quality", "S")  # the key
    win.rows[0].q_btns[2].click()  # the button, on one FIJIDTAcc called G
    win.rows[2].q_btns[0].click()  # S only from the MAC beside it: G
    assert win.rows[1].q_btns[2].isChecked() and "2 saturated (S)" in win.status.text()
    win.all_good_ebs()
    assert win.page == 1 and not win.open_ebs(image="a.tif")
    r = Review(widget.ws)
    t = r.reviewed_results()
    t = t[t["image_id"] == "a.tif"].set_index("Mark")
    assert t["Reviewed Quality"].tolist() == ["S", "S", "G", "B"] and t["reviewed"].all()
    log = r.audit_log()
    assert (log["new"] == "S").sum() == 2
    img, _ = r.counts()
    c = img.set_index("image_id").loc["a.tif"]
    assert (c["ebs_G"], c["ebs_B"], c["ebs_S"], c["ebs_reviewed"], c["ebs_call_changed"]) == (1, 1, 2, 4, 2)
    assert r.summary()["called_S"] == 2 and "2 saturated (S)" in r.summary_text()
    lab = pd.read_csv(r.export_labels())
    assert dict(zip(lab["mark"], lab["quality"])) == {3: "G", 4: "B"}  # nothing to tune on a saturated EB
    from ebmn.stats import reviewed_inputs

    res, cells = reviewed_inputs(widget.ws)
    assert (res[res["image_id"] == "a.tif"]["Quality"] == "G").sum() == 1
    assert cells[cells["image_id"] == "a.tif"]["ebs_good"].sum() == 1
    win.page = 0
    win._fill_rows()
    win.rows[0].q_clear.click()  # and taken away again
    assert win.open_ebs(image="a.tif") == [0]


def test_all_ebs_of_an_image_are_on_one_page(app, qtbot):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    widget.ws.save_results(a, table(seven(pts), "GGGBGGG"))
    win.reload()
    assert [r.key for r in win.rows] == [("a.tif", k, "raw") for k in range(1, 8)] and len(win._pages()) == 2
    assert not all(r.drawn for r in win.rows)  # pictures as they come into view...
    called = lambda: sorted(int(m) for m in Review(widget.ws).ebs["mark"])  # noqa: E731
    presses = 0
    while win.page == 0:
        before = called()
        win.all_good_ebs()
        presses += 1
        assert set(called()) <= {k for i, k, _ in win._seen if i == "a.tif"}  # never one that was not looked at
        if win.page == 0:
            assert "not looked at yet" in win.status.text() and called() != before or presses == 1
            assert win._in_view(win.rows[win.current]) > 0.6 and win.rows[win.current].drawn
        assert presses < 9
    assert presses > 1 and called() == list(range(1, 8))
    win.turn(-1)
    assert win.eb_area.verticalScrollBar().value() == 0 and win.current == 0  # from its overview
    qtbot.waitUntil(lambda: all(r.drawn for r in win.rows), timeout=10000)  # ... and the rest when idle


def test_next_not_reviewed_finds_every_eb(app):
    widget, win, a, b = app
    _, pts, _ = made_up_cells()
    widget.ws.save_results(a, table(seven(pts), "GSGBGGG"))
    win.reload()
    button = next(x for x in win.findChildren(QPushButton) if x.text() == "Next not reviewed")
    at = lambda: win.rows[win.current].key[:2]  # noqa: E731

    def press():
        button.click()
        r = win.rows[win.current]
        assert win._in_view(r) > 0.9 and r.drawn and "border: 2px solid" in r.styleSheet()
        return at()

    every = [("a.tif", k) for k in range(1, 8)] + [("b.tif", k) for k in range(1, 5)]
    assert [press() for _ in every] == every[1:] + every[:1]  # across images, and from the last to the first
    for iid, k in every:
        if (iid, k) not in (("a.tif", 2), ("a.tif", 6), ("b.tif", 3)):
            win.review.set_eb(iid, k, "quality", "G")
    assert [press() for _ in range(4)] == [("a.tif", 2), ("a.tif", 6), ("b.tif", 3), ("a.tif", 2)]  # 2 = FIJIDTAcc's S
    assert "3 left" in win.status.text()
    win.rows[1].q_btns[2].click()  # S is a call
    win.rows[5].q_btns[0].click()
    assert press() == ("b.tif", 3) and press() == ("b.tif", 3) and "only one left" in win.status.text()
    win.rows[2].q_btns[1].click()
    where = at()
    button.click()
    assert at() == where and "Every EB in this list has a call" in win.status.text()
    win.rows[0].q_clear.click()  # ✕: open again, found from anywhere
    win.turn(-1)
    assert press() == ("b.tif", 1)


def test_a_first_mark_called_saturated_is_not_counted_twice(app):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    widget.ws.save_results(a, table(pd.concat([pts, pts.iloc[[0]]], ignore_index=True), "GGGBB"))
    win.reload()
    last = win.rows[4]
    assert last.duplicate_of == 1 and last.counts_twice()
    win.rows[0].set("quality", "S")
    assert not last.counts_twice()


def test_all_good_leaves_ebs_that_were_not_drawn(app, monkeypatch):
    from ebmn.ui import review as ui

    widget, win, *_ = app
    real = ui.ReviewWindow.strip

    def broken(self, row, *args, **kw):
        if int(row["Mark"]) == 3:
            raise OSError("cannot read this one")
        return real(self, row, *args, **kw)

    monkeypatch.setattr(ui.ReviewWindow, "strip", broken)
    win._fill_rows()
    all_seen(win)
    assert "cannot read this one" in win.rows[2].pic.text()
    win.all_good_ebs()
    r = Review(widget.ws)
    assert not r.eb("a.tif", 3).get("quality") and r.eb("a.tif", 4)["quality"] == "B"
    assert win.page == 0 and "EB 3 left for you" in win.status.text()


def test_g_and_b_never_open_the_next_page(app):
    widget, win, *_ = app
    win.setFocus()
    for k in range(4):  # one press and three repeats, as a held key sends
        QApplication.sendEvent(win.windowHandle(), QKeyEvent(QEvent.KeyPress, Qt.Key_G, Qt.NoModifier, "g", k > 0))
    assert Review(widget.ws).ebs["mark"].tolist() == ["1"] and win.current == 1
    QTest.mouseClick(win.rows[0].q_btns[0], Qt.LeftButton)  # G again on EB 1: still G; the frame moves on from EB 1
    assert Review(widget.ws).eb("a.tif", 1)["quality"] == "G" and win.current == 1
    QTest.mouseClick(win.rows[3].q_btns[1], Qt.LeftButton)  # the last EB: stays
    assert win.page == 0 and win.current == 3 and "Last EB of this image" in win.status.text()
    QTest.mouseClick(win.rows[0].q_clear, Qt.LeftButton)
    assert Review(widget.ws).eb("a.tif", 1)["quality"] == "" and win.page == 0


def test_the_wheel_changes_nothing(app):
    _, win, *_ = app
    scope, colour = win.scope, win._channel_widgets[1][1]
    before = scope.currentText(), colour.currentText()
    for w in (scope, colour):
        w.setFocus()
        QApplication.sendEvent(w, QWheelEvent(QPointF(5, 5), QPointF(w.mapToGlobal(QPoint(5, 5))), QPoint(0, 0),
                                              QPoint(0, -120), Qt.NoButton, Qt.NoModifier, Qt.ScrollEnd, False))
    assert (scope.currentText(), colour.currentText()) == before


def test_looking_into_a_note_is_not_a_review(app):
    widget, win, *_ = app
    on_cells(win)
    win.cell_rows[0].note.setFocus()
    win.cell_rows[1].note.setFocus()
    win.setFocus()
    assert Review(widget.ws).cells.empty and Review(widget.ws).ebs.empty
    win.cell_rows[0].note.setText("half a cell")
    win.cell_rows[0].note.editingFinished.emit()
    assert Review(widget.ws).cells["note"].tolist() == ["half a cell"]


def test_ok_keeps_a_fixed_selection_until_it_is_undone(app):
    widget, win, *_ = app
    dlg = win.fix_selection(win.rows[0])
    dlg.thr.setValue(dlg.thr.value() * 0.9)
    win.turn(1)  # its row is gone from the screen
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    dlg.use()
    assert not dlg.isVisible()
    st = Review(widget.ws).eb("a.tif", 1)
    assert st["selection"] == "threshold" and st["threshold"]
    win.page = win.current = 0
    win._fill_rows()
    win._key("selection", "ok")
    assert Review(widget.ws).eb("a.tif", 1)["threshold"] == st["threshold"] and "stays" in win.status.text()
    win.fix_selection(win.rows[0]).undo_btn.click()
    log = Review(widget.ws).audit_log()
    assert Review(widget.ws).eb("a.tif", 1)["selection"] == "" and st["threshold"] in log["old"].tolist()


# ---------------------------------------------------------------- outlines not saved yet
def paint(widget):
    lay = widget._layer(CELLS)
    a = np.asarray(lay.data).copy()
    a[0:10, 0:10] = 1
    lay.data = a


@pytest.mark.parametrize("answer", ["save", "discard", "cancel"])
def test_unsaved_outlines_are_asked_about(app, answer):
    widget, win, a, b = app
    on_cells(win)
    asked = []
    widget.ask_outlines = lambda: asked.append(1) or answer
    paint(widget)
    win.edit_cell(row_of(win, 3), "grow")
    painted = lambda: bool((widget.ws.load_cells(a)[0][0:10, 0:10] == 1).all())  # noqa: E731
    r = Review(widget.ws)
    assert asked == [1] and painted() == (answer == "save")
    assert (r.cell("a.tif", 3).get("outline") == "fixed") == (answer != "cancel")
    assert (r.cell("a.tif", 1).get("outline") == "fixed") == (answer == "save")
    if answer != "cancel":
        return
    assert (np.asarray(widget._layer(CELLS).data)[0:10, 0:10] == 1).all()  # still there
    win.turn_cells(1)
    win.fix_cell(win.cell_rows[0])  # another image: asked again, and nothing opened
    assert asked == [1, 1] and widget.path == a
    widget.image_list.setCurrentRow(1)
    assert asked == [1, 1, 1] and widget.path == a and widget.image_list.currentRow() == 0


def test_dragged_outline_can_be_saved_after_paging(app):
    widget, win, a, _ = app
    on_cells(win)
    win.edit_cell(row_of(win, 3), "points")
    lay = widget.viewer.layers[outline.POINTS_LAYER]
    p = np.asarray(lay.data[0]).copy()
    p[:, 0] += 6
    lay.data = [p]
    win.turn_cells(1)
    assert not any(r.use_drawn.isEnabled() for r in win.cell_rows)
    win.turn_cells(-1)
    assert [r.key[1] for r in win.cell_rows if r.use_drawn.isEnabled() and r.cancel_drawn.isEnabled()] == [3]
    before = (widget.ws.load_cells(a)[0] == 3).copy()
    row_of(win, 3).use_drawn.click()
    after = widget.ws.load_cells(a)[0] == 3
    assert np.nonzero(after)[0].mean() > np.nonzero(before)[0].mean() + 3
    assert outline.POINTS_LAYER not in widget.viewer.layers and not widget.outlines_changed()


@pytest.mark.parametrize("answer", ["save", "discard", "cancel"])
@pytest.mark.parametrize("button", ["ok", "all good", "finished", "close review", "close app"])
def test_outlines_on_screen_are_never_called_right_or_closed_unsaved(app, button, answer):
    widget, win, a, _ = app
    on_cells(win)
    paint(widget)
    asked = []
    widget.ask_outlines = lambda: asked.append(1) or answer
    if button == "ok":
        row_of(win, 1).o_ok.click()
    elif button == "all good":
        win.all_good_cells()
    elif button == "finished":
        win.finished.setChecked(True)
    elif button == "close review":
        assert win.close() == (answer != "cancel")
    else:
        ev = QEvent(QEvent.Close)
        assert widget._closing.eventFilter(None, ev) == (answer == "cancel")
    saved = bool((widget.ws.load_cells(a)[0][0:10, 0:10] == 1).all())
    r = Review(widget.ws)
    assert asked == [1] and saved == (answer == "save") and widget.outlines_changed() == (answer == "cancel")
    if button in ("ok", "all good"):
        assert r.cell("a.tif", 1).get("outline", "") == {"save": "fixed", "discard": "ok", "cancel": ""}[answer]
    if button == "finished":
        assert win.finished.isChecked() == (answer != "cancel")
    widget.ask_outlines = lambda: "discard"


def test_ok_on_one_cell_after_saving_another(app):
    widget, win, _, _ = app
    on_cells(win)
    paint(widget)
    widget.ask_outlines = lambda: "save"
    row_of(win, 3).o_ok.click()
    r = Review(widget.ws)
    assert (r.cell("a.tif", 1)["outline"], r.cell("a.tif", 3)["outline"]) == ("fixed", "ok") and row_of(win, 3).o_ok.isChecked()


def test_the_window_shows_outlines_that_are_not_saved(app, qtbot):
    widget, win, a, _ = app
    on_cells(win)
    qtbot.wait(700)
    assert not win.unsaved.isVisible()
    win.edit_cell(row_of(win, 3), "points")
    lay = widget.viewer.layers[outline.POINTS_LAYER]
    p = np.asarray(lay.data[0]).copy()
    p[:, 0] += 6
    lay.data = [p]
    qtbot.waitUntil(win.unsaved.isVisible, timeout=3000)
    win.tabs.setCurrentIndex(0)
    assert win.unsaved.isVisible() and "a.tif" in win.unsaved_text.text()
    before = widget.ws.load_cells(a)[0] == 3
    win.unsaved_save.click()
    assert not win.unsaved.isVisible() and outline.POINTS_LAYER not in widget.viewer.layers
    assert ((widget.ws.load_cells(a)[0] == 3) != before).any()
    assert Review(widget.ws).cell("a.tif", 3)["outline"] == "fixed"
    paint(widget)
    win.show_unsaved()
    win.unsaved_drop.click()
    assert not win.unsaved.isVisible() and not (widget.ws.load_cells(a)[0][0:10, 0:10] == 1).all()


@pytest.mark.parametrize("how", ["points", "painted"])
def test_a_failed_save_is_said_and_can_be_repeated(app, monkeypatch, how):
    widget, win, a, _ = app
    on_cells(win)
    said = []
    widget.outlines_failed = lambda e: said.append(str(e))
    f = widget.ws.cells_path(a)
    was = f.read_bytes()
    if how == "points":
        win.edit_cell(row_of(win, 3), "points")
        lay = widget.viewer.layers[outline.POINTS_LAYER]
        p = np.asarray(lay.data[0]).copy()
        p[:, 0] += 6
        lay.data = [p]
        button = row_of(win, 3).use_drawn
    else:
        paint(widget)
        button = row_of(win, 1).o_done
    with monkeypatch.context() as m:
        def locked(*_a):
            raise PermissionError(13, "cells.tif is open in another program")

        m.setattr("ebmn.workspace.os.replace", locked)
        button.click()
    assert len(said) == 1 and f.read_bytes() == was and not list(f.parent.glob("*.tmp"))
    assert widget.outlines_changed() and win.unsaved.isVisible() and "NOT saved" in win.status.text()
    assert not Review(widget.ws).cell("a.tif", 1).get("outline") and not Review(widget.ws).cell("a.tif", 3).get("outline")
    win.unsaved_save.click()
    assert f.read_bytes() != was and not widget.outlines_changed() and not win.unsaved.isVisible()


# ---------------------------------------------------------------- counts, duplicates, moving around
def test_good_ebs_of_a_cell_follow_the_review(app):
    _, win, *_ = app
    r = win.rows[0]
    cell = r.cell
    r.set("quality", "B")
    win.go_to_cell("a.tif", cell)
    assert "good 1" in row_of(win, cell).title.text() and "(1 good)" in row_of(win, cell).counts.text()


def test_split_and_merge_clear_counts_set_by_hand(app):
    widget, win, *_ = app
    on_cells(win)
    row = row_of(win, 1)
    row.macs.setValue(3)
    row.set("keep", "exclude")
    win.edit_cell(row, "split")
    st = Review(widget.ws).cell("a.tif", 1)
    assert st["macs"] == "" and st["keep"] == "" and st["outline"] == "fixed"


def test_duplicate_marks_are_named_and_g_asks(app):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    twice = pd.concat([pts, pts.iloc[[0]]], ignore_index=True)
    widget.ws.save_results(a, table(twice, ("G", "G", "G", "B", "B")))
    win.reload()
    row = next(r for r in win.rows if r.key == ("a.tif", 5, "raw"))
    assert "Duplicate of EB 1" in row.title.text() and "Duplicate" not in win.rows[0].title.text()
    asked = []
    win.confirm_duplicate = lambda mark, first: bool(asked.append((mark, first)))
    row.set("quality", "G")
    assert asked == [(5, 1)] and Review(widget.ws).eb("a.tif", 5).get("quality", "") == ""
    win.review.set_eb("a.tif", 1, "quality", "B")  # the first mark is bad: this one no longer counts twice
    row.set("quality", "G")
    assert len(asked) == 1 and Review(widget.ws).eb("a.tif", 5)["quality"] == "G"


def test_one_eb_measured_from_two_centres_warns_until_one_is_bad(app):
    widget, win, a, _ = app
    _, pts, _ = made_up_cells()
    near = pts.iloc[[0]].assign(x=pts["x"].iloc[0] + 1)  # not the same centre, so FIJIDTAcc counts both
    widget.ws.save_results(a, table(pd.concat([pts, near], ignore_index=True), ("G", "G", "G", "B", "G")))
    win.reload()
    row = next(r for r in win.rows if r.key == ("a.tif", 5, "raw"))
    row.refresh(draw=True)
    assert "Duplicate" not in row.title.text() and "same spot as EB 1: it counts twice" in row.title.text()
    win.review.set_eb("a.tif", 1, "quality", "B")
    row.refresh(draw=True)
    assert "counts twice" not in row.title.text()


def test_duplicates_need_the_same_centre():
    t = pd.DataFrame({"Mark": [2, 1, 3], "Center X": [5.5, 5.5, 6.5], "Center Y": 1.0})
    assert [None if pd.isna(x) else x for x in duplicates(t)] == [1, None, None]


def test_marked_mics_go_with_their_cell(app):
    from ebmn.review import mic_points, save_mic_points

    widget, win, a, _ = app
    on_cells(win)
    labels, _ = widget.ws.load_cells(a)
    ys, xs = np.nonzero(labels == 1)
    ends = [(float(xs[k]) + 0.5, float(ys[k]) + 0.5) for k in (0, -1)]  # one MIC at each end of cell 1
    dlg = win.find_mics(row_of(win, 1))
    dlg.points = pd.DataFrame([{"x": x, "y": y, "slice": 2, "kind": "MIC"} for x, y in ends])
    win.turn_cells(1)
    dlg.save()  # its row is gone from the screen
    assert not dlg.isVisible() and Review(widget.ws).cell("a.tif", 1)["mics"] == "2"
    win.turn_cells(-1)
    win.edit_cell(row_of(win, 1), "split")
    labels, _ = widget.ws.load_cells(a)
    p = mic_points(widget.ws, "a.tif")
    assert sorted(p["cell"]) == [1, 4]
    assert all(labels[int(y), int(x)] == c for x, y, c in zip(p["x"], p["y"], p["cell"]))
    save_mic_points(win.review, "a.tif", 3, pd.DataFrame([{"x": 0.5, "y": 0.5, "slice": 1, "kind": "MIC"}]))
    win.edit_cell(row_of(win, 1), "delete")
    assert sorted(mic_points(widget.ws, "a.tif")["cell"]) == [3, 4]
    widget._show_cells(np.where(labels == 3, 1, np.where(labels == 4, 2, 0)))  # found again, other numbers
    widget.save_cells()
    assert sorted(mic_points(widget.ws, "a.tif")["cell"]) == [1, 2]


def test_an_outline_edit_keeps_the_list_where_it_was(app):
    _, win, *_ = app
    on_cells(win)
    bar = win.cell_area.verticalScrollBar()
    bar.setValue(bar.maximum())
    QApplication.processEvents()
    row = row_of(win, 3)
    grow = next(b for b in row.findChildren(QPushButton) if b.text() == "Grow")
    at = grow.mapTo(win, QPoint(10, 10))
    QTest.mouseClick(grow, Qt.LeftButton)
    QApplication.processEvents()
    under = win.childAt(at)
    assert getattr(under, "text", str)() == "Grow" and row_of(win, 3).isAncestorOf(under)


def test_arrows_on_the_cells_tab_move_between_cells(app):
    _, win, *_ = app
    on_cells(win)
    win.select_cell(win.cell_rows[0])
    win._arrow(1)
    assert win.focus["cell"] == win.cell_rows[1].key[1] and (win.page, win.current) == (0, 0)


def test_marks_keep_over_mac_when_counts_are_refreshed(app):
    widget, _, a, _ = app
    f = widget.ws.image_dir(a) / "marks_cells.csv"
    before = pd.read_csv(f)
    widget.ws.save_marks(a, widget.marks().iloc[1:].reset_index(drop=True))
    after = pd.read_csv(f)
    assert after["over_mac"].tolist() == before["over_mac"].tolist()[1:]
    assert after["um_to_mac"].tolist() == before["um_to_mac"].tolist()[1:]


# ---------------------------------------------------------------- the workspace's own settings
def test_commands_keep_an_existing_workspace(app, tmp_path):
    from ebmn.cli import main

    widget, _, a, _ = app
    ws = Workspace(widget.ws.root)
    ws.save_settings(config="eb/63x/widefield")
    keep = {k: ws.settings[k] for k in ("data_dir", "config", "dapi_channel")}
    ids = ws.manifest()["image_id"].tolist()
    main(["cells", "-w", str(ws.root), str(a)])
    ws = Workspace(ws.root)
    assert {k: ws.settings[k] for k in keep} == keep and ws.manifest()["image_id"].tolist() == ids
    other = tmp_path / "other"
    other.mkdir()
    assert Workspace.for_images(ws.root, other).data_dirs == [ws.data_dir, other.resolve()]


def test_opening_a_workspace_takes_its_channel(app):
    widget, *_ = app
    root = str(widget.ws.root)
    widget.path = None
    widget.channel.blockSignals(True)
    widget.channel.setValue(2)
    widget.channel.blockSignals(False)
    widget.set_workspace(root)
    assert widget.channel.value() == 1 and Workspace(root).settings["dapi_channel"] == 1
    assert MARKS in widget.viewer.layers


def test_number_of_outline_points_and_their_buttons(app):
    """The number of points can change at any time without changing the cell or losing a drag; buttons for
    drag / add / remove follow the keys; the next cell starts with the number chosen."""
    widget, win, a, _ = app
    on_cells(win)
    assert not any(r.point_tools.isVisible() for r in win.cell_rows)
    win.edit_cell(row_of(win, 3), "points")
    tools = row_of(win, 3).point_tools
    # never hidden behind the image (seen with napari 0.10: 2D shapes over a stack)
    assert all(widget.viewer.layers[n].blending == "translucent_no_depth" for n in (outline.POINTS_LAYER, outline.LINE_LAYER))
    assert [r.key[1] for r in win.cell_rows if not r.point_tools.isHidden()] == [3]
    assert not widget.cell_point_tools.isHidden()
    lay = widget.viewer.layers[outline.POINTS_LAYER]
    cells = widget._layer(CELLS)
    saved = np.asarray(cells.data).copy()
    for n in (6, 40, 8):
        tools.count.setValue(n)
        assert len(lay.data[0]) == n == widget.cell_point_tools.count.value() and lay.selected_data == {0}
        assert (np.asarray(cells.data) == saved).all() and not widget.outlines_changed()
    # buttons and keys show the same mode
    lit = lambda: [m for m, b in tools.modes.items() if b.isChecked()]  # noqa: E731
    assert lit() == ["direct"]
    tools.modes["vertex_insert"].click()
    assert str(lay.mode) == "vertex_insert" and lit() == ["vertex_insert"]
    lay.mode = "vertex_remove"  # as the X key does
    assert lit() == ["vertex_remove"]
    lay.mode = "vertex_insert"
    p = np.asarray(lay.data[0])
    click(lay, (p[0] + p[1]) / 2)
    assert tools.count.value() == len(lay.data[0]) == 9 and not widget.outlines_changed()
    tools.modes["vertex_remove"].click()
    click(lay, np.asarray(lay.data[0])[4])
    assert tools.count.value() == len(lay.data[0]) == 8 and not widget.outlines_changed()
    # a drag, then another number of points: the drag stays, and Cancel still goes back to the saved cell
    tools.modes["direct"].click()
    p = np.asarray(lay.data[0])
    i = int(np.argmin(p[:, 0]))
    click(lay, p[i], to=p[i] - (5, 0))
    dragged = np.asarray(cells.data).copy()
    assert widget.outlines_changed() and (dragged == 3).sum() > (saved == 3).sum()
    tools.count.setValue(30)
    assert (np.asarray(cells.data) == dragged).all()
    row_of(win, 3).cancel_drawn.click()
    assert (np.asarray(cells.data) == saved).all() and not widget.outlines_changed()
    assert tools.isHidden() and outline.LINE_LAYER not in widget.viewer.layers
    # the next cell starts with 30; saving keeps the full outline, not a polygon through the few points
    win.edit_cell(row_of(win, 1), "points")
    tools = row_of(win, 1).point_tools
    assert tools.count.value() == 30
    tools.count.setValue(4)
    lay = widget.viewer.layers[outline.POINTS_LAYER]
    p = np.asarray(lay.data[0])
    i = int(np.argmin(p[:, 0]))
    click(lay, p[i], to=p[i] - (3, 0))
    shown = np.asarray(cells.data).copy()
    row_of(win, 1).use_drawn.click()
    assert (widget.ws.load_cells(a)[0] == shown).all() and not widget.outlines_changed()
    # taking points away one by one never takes the cell away
    win.edit_cell(row_of(win, 1), "points")
    lay = widget.viewer.layers[outline.POINTS_LAYER]
    row_of(win, 1).point_tools.modes["vertex_remove"].click()
    for _ in range(4):
        click(lay, np.asarray(lay.data[0])[0])
    assert len(lay.data) == 1 and len(lay.data[0]) == 3 and (np.asarray(cells.data) == shown).all()


def click(layer, at, to=None):
    """Press on ``at`` (row, column in pixels), drag to ``to`` if given, let go: as the viewer passes it on."""
    from napari.utils.interactions import mouse_move_callbacks, mouse_press_callbacks, mouse_release_callbacks
    from napari.utils._test_utils import read_only_mouse_event

    def event(kind, p):
        world = tuple(layer.data_to_world(tuple(p)))
        layer._value = layer.get_value(world, world=True)
        layer._moving_coordinates = tuple(p)
        return read_only_mouse_event(type=kind, position=world, is_dragging=kind != "mouse_press", dims_displayed=[0, 1],
                                     view_direction=None, up_direction=None, modifiers=[], pos=np.array([0, 0]))

    mouse_press_callbacks(layer, event("mouse_press", at))
    if to is not None:
        mouse_move_callbacks(layer, event("mouse_move", at))
        mouse_move_callbacks(layer, event("mouse_move", to))
    mouse_release_callbacks(layer, event("mouse_release", at if to is None else to))


def test_every_control_explains_itself_and_every_key_has_a_button(app, qtbot):
    from ebmn.ui.hover import missing
    from ebmn.ui.review import CellSlicesDialog, MarkersDialog, SelectionDialog

    widget, win, a, _ = app
    assert missing(widget) == []
    row = win.rows[0]
    row.mic_row.show()
    names = {b.text() for b in row.findChildren(QPushButton)}
    assert {"G", "B", "S", "MIC (M)", "not MIC (N)", "OK (O)"} <= names
    dialogs = [SelectionDialog(win, row), MarkersDialog(win)]
    down = [b for b in win.findChildren(QPushButton) if b.text() == "▼ (↓)"]
    assert len(down) == 2  # one a tab
    was = win.current
    down[0].click()
    assert win.current == was + 1
    on_cells(win)
    assert missing(win) == []
    dialogs.append(CellSlicesDialog(win, row_of(win, 3)))
    for d in dialogs:
        qtbot.addWidget(d)
        assert missing(d) == [], type(d).__name__
    # long tips wrap instead of running off the screen
    assert all(w.toolTip().startswith("<") for w in win.findChildren(QPushButton) if len(w.toolTip()) > 80)
    down[1].click()
    # D, I and X work in this window too, and do nothing without points
    win.setFocus()
    qtbot.keyClick(win, Qt.Key_I)
    win.edit_cell(row_of(win, 3), "points")
    lay = widget.viewer.layers[outline.POINTS_LAYER]
    win.activateWindow()
    win.setFocus()
    for key, mode in ((Qt.Key_I, "vertex_insert"), (Qt.Key_X, "vertex_remove"), (Qt.Key_D, "direct")):
        qtbot.keyClick(win, key)
        assert str(lay.mode) == mode
