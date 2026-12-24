"""Whole cells: outlines on the dark DIC edge (ebmn.cell_edge) and MACs, MICs and EBs per cell (ebmn.whole), on made-up images."""

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage as ndi

from ebmn import cell_edge, cells, whole
from ebmn.batch import cells_images, whole_images
from ebmn.config import load_config
from ebmn.workspace import Workspace

PX = 0.25


def picture(centres, half=(16.0, 10.0), size=(320, 400), seed=0):
    """Oval cells (µm: centre x, y) in DIC (texture, a dark edge line) and DAPI (MAC, a MIC on its edge, faint and
    lopsided glow). Returns (dic, dapi, truth), stacks of 3 slices."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size[0], :size[1]] * PX
    truth, far = np.zeros(size, int), np.full(size, np.inf)
    dapi = np.zeros(size)
    for i, (x, y) in enumerate(centres, 1):
        d = np.hypot((xx - x) / half[0], (yy - y) / half[1])
        truth[(d <= 1) & (d < far)] = i
        far = np.minimum(far, d)
        dapi += 2500 * (np.hypot(xx - x, yy - y) <= 4.5) + 3000 * (np.hypot(xx - x - 4.5, yy - y) <= 0.8)
        dapi += 60 * (d <= 1) + 90 * np.exp(-((xx - x - 5) ** 2 + (yy - y - 4) ** 2) / 2 / 6**2)
    dapi = 100 + ndi.gaussian_filter(dapi, 0.3 / PX)
    edge = (truth > 0) & (ndi.distance_transform_edt(truth > 0) * PX < 0.6)
    texture = ndi.gaussian_filter(rng.normal(0, 1, size), 0.35 / PX) * 900
    dic = 2000 + texture * (truth > 0) - 500 * ndi.gaussian_filter(edge.astype(float), 1)
    stack = [np.stack([ndi.gaussian_filter(a, b) for b in (2, 0, 2)]) + rng.normal(0, 8, (3, *size)) for a in (dic, dapi)]
    return (*(np.clip(a, 0, 65535).astype(np.uint16) for a in stack), truth)


def overlap(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def best(labels, truth):
    return [max(overlap(truth == t, labels == k) for k in np.unique(labels) if k) for t in range(1, truth.max() + 1)]


CFG = {"cells": {"outline": "whole"}}


def test_cells_follow_the_dic_edge_with_empty_space_between_them():
    dic, dapi, truth = picture([(30, 25), (65, 28), (45, 58)])
    before = cells.find_cells(dapi, PX)
    after = cells.find_cells(dapi, PX, CFG, dic)
    assert sorted(np.unique(after)) == [0, 1, 2, 3]
    assert min(best(after, truth)) > 0.93 and np.mean(best(after, truth)) > np.mean(best(before, truth))
    assert not cells.has_holes(after)
    assert (after[truth == 0] > 0).mean() < 0.05  # background and gaps stay empty


def test_without_dic_it_is_the_dapi_outline():
    _, dapi, _ = picture([(30, 25), (65, 28)])
    assert np.array_equal(cells.find_cells(dapi, PX, CFG), cells.find_cells(dapi, PX))


def test_a_crowd_is_one_soft_oval_per_mac_and_its_gap_stays_empty():
    macs, area = np.zeros((240, 240), int), np.zeros((240, 240), bool)
    area[20:220, 20:220] = True
    area[110:130, 110:130] = False  # a 25 µm² gap
    for k, (y, x) in enumerate([(70, 70), (70, 170), (170, 70), (170, 170)], 1):
        macs[y - 12:y + 12, x - 12:x + 12] = k
    out = cell_edge.soft_ovals(area, macs, [1, 2, 3, 4], np.random.default_rng(0).random(area.shape), PX)
    assert not out[~area].any() and (out[area] > 0).mean() > 0.98
    sizes = np.bincount(out.ravel())[1:]
    assert sizes.max() / sizes.min() < 1.2
    for k in range(1, 5):
        assert (out[macs == k] == k).all() and ndi.label(out == k)[1] == 1


def test_a_notch_with_a_dark_line_is_a_border():
    """Two flat cells on top of each other, the MACs side by side: only the dark line from the notch tells them apart."""
    area, dark, macs = np.zeros((200, 260), bool), np.full((200, 260), 0.2), np.zeros((200, 260), int)
    area[20:180, 20:240] = True
    for i in range(24):
        area[100 - (24 - i) // 2:101 + (24 - i) // 2, 20 + i] = False
    dark[99:102, 40:130] = 4
    macs[120:150, 100:130], macs[40:70, 180:210] = 1, 2
    walls = cell_edge.notch_walls(area, macs, dark, PX)
    assert len(walls) == 1 and np.ptp([p[1] for p in walls[0]]) <= 3 and walls[0][1][0] > walls[0][0][0] + 40
    out = cell_edge.soft_ovals(area, macs, [1, 2], np.zeros(area.shape), PX, walls=walls)
    assert (out[104:176, 50:95] == 1).mean() > 0.95 and (out[24:96, 50:95] == 2).mean() > 0.95


def test_macs_and_not_a_cluster_of_ebs():
    _, dapi, _ = picture([(30, 25)])
    yy, xx = np.mgrid[:dapi.shape[1], :dapi.shape[2]] * PX
    spots = sum(np.hypot(xx - x, yy - y) <= 1.4 for x, y in ((60, 60), (63, 60), (60, 63), (63, 63), (66, 62)))
    dapi = np.clip(dapi + 4000 * ndi.gaussian_filter(spots.astype(float), 1), 0, 65535).astype(np.uint16)
    assert ndi.label(cells.macronuclei(dapi, PX))[1] == 2  # the brightness alone sees two
    labels, table = whole.find_macs(dapi, PX)
    assert len(table) == 1 and table.loc[0, "quality"] == "G" and table.loc[0, "slice"] == 2
    assert table.loc[0, "area_um2"] == pytest.approx(np.pi * 4.5**2, rel=0.2)
    assert labels.max() == 1


@pytest.fixture
def lab(tmp_path):
    dic, dapi, truth = picture([(30, 25), (65, 28), (45, 58)])
    data = tmp_path / "data"
    data.mkdir()
    img = data / "a.tif"
    third = np.full_like(dapi, 50)
    tifffile.imwrite(img, np.stack([dic, dapi, third], 1), imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "micron", "spacing": 1.0})
    ws = Workspace(tmp_path / "ws", data_dir=data)
    cfg = load_config("tetrahymena_eb_40x")
    cfg["cells"]["outline"] = "whole"
    ws.save_marks(img, pd.DataFrame({"image": "a.tif", "x": [30 / PX], "y": [33 / PX], "slice": [2], "channel": [2],
                                     "source": "user", "confidence": 1.0}))
    ws.save_results(img, pd.DataFrame({"Mark": [1], "Quality": ["G"], "Area": [3.0], "User X": [30 / PX], "User Y": [33 / PX]}))
    return ws, img, cfg, truth


def test_batch_gives_one_row_per_cell(lab):
    ws, img, cfg, truth = lab
    rep = cells_images(ws, [img], cfg, 2, lambda p: PX)
    assert not rep.failed and len(rep.done) == 1
    t = pd.read_csv(ws.results_dir / "whole_cells.csv", keep_default_na=False)
    assert len(t) == 3 and (t["macs"] == 1).all() and (t["mics"] == 1).all() and (t["check"] == "").all()
    assert t["ebs_marked"].sum() == 1 and t["ebs_good"].sum() == 1
    assert [float(v) for v in t["eb_mean_area_um2"] if v != ""] == [3.0]
    labels, table = ws.load_cells(img)
    assert min(best(labels, truth)) > 0.93 and (table["macronuclei"] == 1).all()


def test_measuring_again_uses_hand_corrected_cells_and_never_changes_them(lab):
    ws, img, cfg, truth = lab
    cells_images(ws, [img], cfg, 2, lambda p: PX)
    fixed = np.where(truth == 1, 7, np.where(truth == 2, 3, 0))  # own numbers, one cell taken away
    ws.save_cells(img, fixed, PX, relabel=False)
    before = [(ws.image_dir(img) / f).read_bytes() for f in ("cells.tif", "cells.csv", "results.csv")]
    rep = whole_images(ws, [img], cfg, 2, lambda p: PX)
    assert not rep.failed
    assert before == [(ws.image_dir(img) / f).read_bytes() for f in ("cells.tif", "cells.csv", "results.csv")]
    t = pd.read_csv(ws.results_dir / "whole_cells.csv")
    assert sorted(t["cell"]) == [3, 7]
    assert t.set_index("cell").loc[7, "area_um2"] == pytest.approx((truth == 1).sum() * PX**2, abs=0.1)
    macs = pd.read_csv(ws.image_dir(img) / "macs.csv")
    assert (macs["cell"] == 0).sum() == 1 and macs["check"].fillna("").str.contains("in no cell").sum() == 1


def test_an_eb_mark_the_mic_check_flagged_can_be_the_mic(lab):
    ws, img, cfg, truth = lab
    at = {"User X": [(30 + 4.5) / PX], "User Y": [25 / PX]}  # the MIC of cell 1, marked as an EB
    ws.save_marks(img, pd.DataFrame({"image": "a.tif", "x": at["User X"], "y": at["User Y"], "slice": [2], "channel": [2],
                                     "source": "user", "confidence": 1.0}))
    ws.save_cells(img, truth, PX, relabel=False)
    found = []
    for check in ("", "MIC (Ch3 2.0x)"):
        ws.save_results(img, pd.DataFrame({"Mark": [1], "Quality": ["B"], "Area": [3.0], **at, "MIC check": [check]}))
        whole_images(ws, [img], cfg, 2, lambda p: PX)
        t = pd.read_csv(ws.results_dir / "whole_cells.csv").set_index("cell")
        found.append(int(t.loc[1, "mics"]))
    assert found == [0, 1]


def test_no_cells_saved_is_skipped(lab):
    ws, img, cfg, _ = lab
    assert list(whole_images(ws, [img], cfg, 2, lambda p: PX).skipped.values()) == ["no cells saved yet"]


def ellipse(shape, x, y, a, b, turn=0.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]] * PX
    u, v = (xx - x) * np.cos(turn) + (yy - y) * np.sin(turn), (yy - y) * np.cos(turn) - (xx - x) * np.sin(turn)
    return np.hypot(u / a, v / b) <= 1


def flat_pictures(shape, dark=None):
    zero = np.zeros(shape, np.float32)
    return cell_edge.Pictures(zero, zero, zero if dark is None else dark.astype(np.float32), zero, zero, 1)


def test_spikes_come_off_and_a_piece_cut_by_the_image_border_is_its_own_cell():
    shape = (320, 400)
    oval = ellipse(shape, 50, 40, 18, 11)
    labels = np.where(oval, 1, 0)
    labels[158:163, 270:330] = 1                    # a spike, 1.2 µm thin
    labels[ellipse(shape, 50, 14, 14, 16) & ~oval] = 1  # the end of a cell whose MAC is outside the image
    macs = np.where(ellipse(shape, 50, 40, 4, 4), 1, 0)
    out = cell_edge.ovals(labels, macs, flat_pictures(shape), PX)
    assert sorted(np.unique(out)) == [0, 1, 2] and not (out[158:163, 300:330] > 0).any()
    assert overlap(out == 1, oval) > 0.93 and out[0].any() and set(np.unique(out[0])) == {0, 2}
    assert (out[macs == 1] == 1).all()


def test_the_tail_of_a_cell_under_another_is_cut_off_at_the_dark_line():
    shape = (320, 400)
    top, right, under = (ellipse(shape, *a) for a in ((40, 40, 18, 11), (70, 46, 11, 18), (55, 51, 10, 7)))
    tail = under & ~top & ~right
    labels = np.where(right, 2, np.where(top | tail, 1, 0))
    macs = np.where(ellipse(shape, 36, 40, 4, 4), 1, np.where(ellipse(shape, 70, 46, 4, 4), 2, 0))
    rim = top & ~ndi.binary_erosion(top, iterations=3)
    pic = flat_pictures(shape, 4 * rim)
    pic.texture = (labels > 0).astype(np.float32)
    pic.plane = np.random.default_rng(0).normal(0, 1, shape).astype(np.float32)
    out = cell_edge.ovals(labels, macs, pic, PX)
    assert overlap(out == 1, top) > 0.95 and (out[ndi.binary_erosion(tail, iterations=6)] == 0).mean() > 0.8
    t = cell_edge.tails(out, pic, PX)
    assert t.max() and cell_edge._beside(t > 0, out, PX) == [1, 2]
    assert not cell_edge.tails(labels, pic, PX).any()  # nothing left over: not stacked
    pic.plane = np.where(out > 0, pic.plane, 0.2 * pic.plane)
    assert not cell_edge.tails(out, pic, PX).any()  # an empty corner with some haze: side by side, not stacked


def test_a_whole_cell_is_cut_from_one_that_the_image_border_cuts():
    shape = (320, 400)
    cell, other = ellipse(shape, 50, 24, 18, 11), ellipse(shape, 52, 2, 20, 12)
    labels = np.where(cell | other, 1, 0)
    macs = np.where(ellipse(shape, 50, 24, 4, 4), 1, 0)
    rim = cell & ~ndi.binary_erosion(cell, iterations=3)
    off = cell_edge.cut_by_border(labels == 1, macs == 1, 4.0 * rim, PX)
    assert overlap((labels == 1) & ~off, cell) > 0.93 and off[0].any()
    assert not cell_edge.cut_by_border(labels == 1, macs == 1, np.zeros(shape), PX).any()  # no dark line, no cut
    out = cell_edge.ovals(labels, macs, flat_pictures(shape, 4 * rim), PX)
    assert not (out[0] == 1).any() and overlap(out == 1, cell) > 0.93


def dividing_cell(mics=((36, 32), (64, 32))):
    """A long bent MAC, brighter on one side, with a MIC towards each end."""
    shape = (320, 400)
    yy, xx = np.mgrid[:shape[0], :shape[1]] * PX
    mac = (np.abs(yy - 40 - 0.012 * -(xx - 50) ** 2) <= 3.6) & (np.abs(xx - 50) <= 13)
    img = 60 * ellipse(shape, 50, 40, 22, 15) + mac * np.where(xx > 50, 2600.0, 1500.0)
    for x, y in mics:
        img = img + 2500 * (np.hypot(xx - x, yy - y) <= 1.0)
    img = 100 + ndi.gaussian_filter(img, 0.4 / PX)
    dapi = np.stack([ndi.gaussian_filter(img, b) for b in (3, 0, 3)]).astype(np.uint16)
    return dapi, mac, np.where(ellipse(shape, 50, 40, 22, 15), 1, 0)


@pytest.mark.parametrize("mics, phase", [(((36, 32), (64, 32)), "yes"), (((36, 32),), "maybe")])
def test_a_happy_face_is_one_dividing_cell_with_its_whole_long_mac(mics, phase):
    dapi, mac, labels = dividing_cell(mics)
    found, table = whole.find_macs(dapi, PX)
    assert len(table) == 1 and overlap(found > 0, mac) > 0.85
    table["cell"] = 1
    _, spots = whole.find_mics(dapi, PX, labels, None, found)
    row = whole.cell_rows(labels, PX, table, spots, None, None).iloc[0]
    assert row["dividing"] == phase and row["macs"] == 1 and row["area_ok"]


def test_a_round_mac_is_not_dividing():
    _, dapi, truth = picture([(30, 25)])
    _, table = whole.find_macs(dapi, PX)
    assert whole.dividing(table, pd.DataFrame({"x": [80.0, 160.0], "y": [100.0, 100.0], "um_to_mac": 3.0}), PX) == ""


def test_stacked_cells_are_left_out_of_the_areas(lab):
    labels = np.where(lab[3] > 0, lab[3], 0)
    macs = pd.DataFrame({"cell": [1, 2, 3], "check": "", "area_um2": 60.0, "length_um": 9.0, "width_um": 8.5, "x": 1, "y": 1,
                         "angle": 0.0})
    t = whole.cell_rows(labels, PX, macs, pd.DataFrame(columns=whole.MIC_COLUMNS), None, None, {2}).set_index("cell")
    assert list(t["area_ok"]) == [True, False, True] and "stacked" in t.loc[2, "check"]


def test_a_cell_gets_its_own_cut_off_end_back_but_not_one_beyond_a_dark_line():
    shape = (320, 400)
    cell = ellipse(shape, 40, 27, 22, 11)
    labels = np.where(cell & (np.mgrid[:320, :400][1] * PX < 52), 1, 0)
    pic = flat_pictures(shape)
    pic.dark = np.where(cell & ~ndi.binary_erosion(cell, iterations=3), 1.5, 0.5).astype(np.float32)
    pic.dark[ellipse(shape, 27, 27, 4, 4)] = 2.0  # a dark spot in the cell
    pic.texture = cell.astype(np.float32)
    pic.plane = np.random.default_rng(0).normal(0, 1, shape).astype(np.float32)
    assert overlap(cell_edge.own_tips(labels, pic, PX) == 1, cell) > 0.95
    pic.dark[:, int(51 / PX):int(53 / PX)] = 3.0
    assert (cell_edge.own_tips(labels, pic, PX) == labels).all()


def test_a_mac_at_the_border_of_another_cell_means_the_two_overlap():
    shape = (320, 400)
    left, right = ellipse(shape, 20, 27, 16, 10), ellipse(shape, 51, 27, 16, 10)
    labels = np.where(left, 1, np.where(right, 2, 0))
    inside = np.where(ellipse(shape, 18, 27, 4, 4), 7, np.where(ellipse(shape, 53, 27, 4, 4), 9, 0))
    assert cell_edge.overlapping(labels, inside, PX) == set()
    pressed = np.where(ellipse(shape, 31, 27, 4, 4), 7, np.where(ellipse(shape, 53, 27, 4, 4), 9, 0))
    assert cell_edge.overlapping(labels, pressed, PX) == {1, 2}


def test_a_cell_that_only_touches_a_leftover_piece_is_not_stacked():
    shape = (320, 400)
    left, right, under = (ellipse(shape, *a) for a in ((25, 27, 12, 16), (55, 27, 12, 16), (40, 30, 7, 9)))
    labels = np.where(left, 1, np.where(right, 2, 0))
    piece = under & (labels == 0)
    rim = right & ~ndi.binary_erosion(right, iterations=3)
    pic = flat_pictures(shape, 0.5 + 4 * rim)
    assert cell_edge._missing_part(piece, labels, pic, PX) == [1]  # a dark line all along cell 2
    both = rim | (left & ~ndi.binary_erosion(left, iterations=3))
    assert cell_edge._missing_part(piece, labels, flat_pictures(shape, 0.5 + 4 * both), PX) == []


def grainy_pictures(shape, areas, px=PX):
    """DIC pictures with camera noise everywhere and granules of the given strength in each (mask, strength)."""
    rng = np.random.default_rng(1)
    fine = ndi.gaussian_filter(rng.normal(0, 1, shape), 0.3 / px)
    fine /= fine.std()
    dic = 1000 + rng.normal(0, 3, shape)
    for mask, strength in areas:
        dic[mask] += strength * fine[mask]
    return cell_edge.pictures(dic.astype(np.float32), np.full(shape, 100.0, np.float32), px)


def test_a_grainy_cell_squeezed_in_between_others_is_drawn_whole():
    shape, px = (300, 420), PX
    jammed = ellipse(shape, 42, 30, 15, 10)
    left = ellipse(shape, 18, 30, 13, 11) & ~jammed
    pic = grainy_pictures(shape, [(left, 60), (jammed, 160)], px)
    labels = np.where(left, 1, 0) + 2 * jammed
    labels[:, :165][jammed[:, :165]] = 1  # its left end was given to the cell beside it
    macs = np.where(ellipse(shape, 18, 30, 3.2, 3.2), 1, 0) + 2 * ellipse(shape, 43, 30, 3.2, 3.2)
    out = cell_edge.grainy_cells(labels, macs, pic, px)
    assert overlap(labels == 2, jammed) < 0.87 < 0.93 < overlap(out == 2, jammed)
    assert overlap(out == 1, left) > 0.9
    # as grainy as the cell beside it: nothing to tell them apart by, nothing changes
    same = grainy_pictures(shape, [(left, 60), (jammed, 60)], px)
    assert np.array_equal(cell_edge.grainy_cells(labels, macs, same, px), labels)


def test_empty_slide_is_taken_out_of_an_outline_but_a_smooth_spot_in_the_cell_is_not():
    shape, px = (300, 420), PX
    cell, spot = ellipse(shape, 30, 30, 16, 10), ellipse(shape, 37, 30, 2.4, 2.4)
    pic = grainy_pictures(shape, [(cell & ~spot, 100)], px)
    outline = cell | (ellipse(shape, 47, 38, 8, 7) & ~cell)
    macs = ellipse(shape, 26, 30, 3.2, 3.2).astype(np.int32)
    out = cell_edge.without_gaps(outline.astype(np.int32), macs, pic, px) == 1
    assert overlap(outline, cell) < 0.9 < 0.95 < overlap(out, cell)
    assert out[spot].all()
    right = cell_edge.without_gaps(cell.astype(np.int32), macs, pic, px) == 1
    assert overlap(right, cell) > 0.98
