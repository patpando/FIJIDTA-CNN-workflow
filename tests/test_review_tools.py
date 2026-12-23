"""Saved EB stacks (ebmn.eb_stacks), fast stack reading, the cell outline tools, mitotic MICs, "All good"
and the slim reviewed tables. Made-up data only."""

import numpy as np
import pandas as pd
import pytest
import tifffile

from ebmn import cells, eb_stacks, explain, fijidtacc, review, stack
from ebmn.config import load_config
from ebmn.workspace import Workspace

PX = 0.17


def _eb_image(tmp_path, n_channels=3):
    """ZCYX stack: DAPI (channel 2) with 3 EB-like blobs on different slices; channel 3 lights up at one."""
    Z, H, W = 7, 120, 140
    zz, yy, xx = np.mgrid[:Z, :H, :W]
    spot = lambda x, y, z, s=6.0: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s) - (zz - z) ** 2 / 2)  # noqa: E731
    data = np.zeros((Z, n_channels, H, W), np.float64)
    data[:, 0] = 1200 + 3 * xx
    data[:, 1] = 100 + 3000 * (spot(30, 40, 2) + spot(90, 60, 3) + spot(10, 100, 5))  # one near the image edge
    data[:, 2] = 200 + 1500 * spot(90, 60, 3)
    rng = np.random.default_rng(0)
    data += rng.normal(0, 5, data.shape)
    src = tmp_path / "ebs.tif"
    tifffile.imwrite(src, np.clip(data, 0, 65535).astype(np.uint16), imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    marks = pd.DataFrame({"x": [30.5, 90.5, 10.5], "y": [40.5, 60.5, 100.5],
                          "slice": pd.array([2, 4, 6], dtype="Int64")})
    return src, marks


def _measure(src, marks):
    cfg = load_config("tetrahymena_eb_40x")
    img = fijidtacc.load_image(src, 2, marks)
    rows = fijidtacc.measure_image(img, cfg)
    t = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    return t, cfg


def test_eb_stacks_hold_every_slice_channel_and_fijidtaccs_own_selection(tmp_path):
    src, marks = _eb_image(tmp_path)
    t, cfg = _measure(src, marks)
    dst = eb_stacks.save(src, t, tmp_path / "eb_stacks", cfg, 2)
    saved = eb_stacks.Saved.of(dst)
    idx = saved.index
    assert len(idx) == 3 and idx["mask_exact"].all()
    assert np.allclose(idx["mask_area_um2"], t["Area"], atol=PX * PX)
    with tifffile.TiffFile(dst / eb_stacks.STACK) as tf:  # ImageJ hyperstack: T = EBs, Z, C (+ mask)
        assert tf.is_imagej and tf.series[0].axes == "TZCYX" and tf.series[0].shape[:3] == (3, 7, 4)
        assert tf.pages[0].compression == 8  # zlib (deflate): ImageJ reads it
        assert len(tf.imagej_metadata["Overlays"]) == 3  # one outline per EB, on its slice
        assert "measured" in " ".join(tf.imagej_metadata["Labels"])
    with tifffile.TiffFile(dst / eb_stacks.CONTEXT) as tf:
        assert tf.series[0].shape[0] == 3 and tf.series[0].shape[1] >= 290  # 50 µm around each EB
    full = {c: stack.read_dapi(src, c) for c in (1, 2, 3)}
    for _, row in t.iterrows():
        crop = saved.crop(row)
        assert crop.mask.sum() * PX * PX == pytest.approx(row["Area"], abs=PX * PX)
        cx, cy, half = int(row["Center X"]), int(row["Center Y"]), 25
        for c in (1, 2, 3):
            for z in range(7):  # same pixels as cutting the box out of the big stack, every slice and channel
                assert np.array_equal(crop.box(c, z, cx, cy, half), explain._box_at(full[c][z], cx, cy, half))
        ctx = crop.box(2, int(row["Slice"]) - 1, cx, cy, 35)  # a wider view: from the 50 µm context
        assert np.array_equal(ctx, explain._box_at(full[2][int(row["Slice"]) - 1], cx, cy, 35))
        assert crop.box(1, 0, cx, cy, 35) is None  # not saved: falls back to the big stack
    moved = t.iloc[0].copy()
    moved["Slice"] = 5
    assert saved.crop(moved) is None  # measured again since: the saved crop is not used


def test_review_strip_is_the_same_from_saved_stacks(tmp_path):
    from ebmn.review_pictures import eb_strip

    src, marks = _eb_image(tmp_path)
    t, cfg = _measure(src, marks)
    saved = eb_stacks.Saved.of(eb_stacks.save(src, t, tmp_path / "s", cfg, 2))
    row = t.iloc[1]
    big = {c: stack.PlaneReader(src, c) for c in (2, 3)}
    crop = saved.crop(row)
    small = {c: stack.CropStack(big[c], crop, c) for c in (2, 3)}
    a = eb_strip(big[2], row, PX, cfg, 1.0, extra=[{"stack": big[3], "label": "ch3"}])
    b = eb_strip(small[2], row, PX, cfg, 1.0, extra=[{"stack": small[3], "label": "ch3"}], auto_mask=crop.mask)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    calls = []
    big[2].plane = lambda z, f=big[2].plane: calls.append(z) or f(z)  # the big image is not read at all
    eb_strip(small[2], row, PX, cfg, 1.0, auto_mask=crop.mask)
    assert calls == []


def test_plane_reader(tmp_path):
    src, _ = _eb_image(tmp_path)
    r = stack.PlaneReader(src, 2, keep=3)
    ref = stack.read_dapi(src, 2)
    assert r.shape == ref.shape and np.array_equal(r[4], ref[4]) and np.array_equal(r.max(), ref.max(0))
    assert np.allclose(r.mean(), ref.mean(0), atol=1e-3) and len(r._cache) == 3
    assert np.array_equal(np.asarray(r), ref)
    r.close()


def test_batch_measure_saves_eb_stacks(tmp_path):
    from ebmn.batch import measure_images
    from ebmn import overlay

    src, marks = _eb_image(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    img = data / "a_marked.tif"
    overlay.write_premarked(src, img, marks.assign(image=img.name, channel=2, source="user", confidence=1.0), 2)
    ws = Workspace(tmp_path / "ws", data_dir=data)
    cfg = load_config("tetrahymena_eb_40x")
    cfg["fijidtacc"]["engine"] = "python"
    rep = measure_images(ws, [img], cfg)
    assert rep.done == [ws.image_id(img)] and not rep.notes
    s = eb_stacks.Saved.of(ws.eb_stacks_dir(img))
    assert s is not None and len(s.index) == 3 and s.index["mask_exact"].all()
    cfg["eb_stacks"] = {"save": False}
    (ws.eb_stacks_dir(img) / eb_stacks.INDEX).unlink()
    measure_images(ws, [img], cfg)
    assert not (ws.eb_stacks_dir(img) / eb_stacks.INDEX).exists()


# ------------------------------------------------------------------------------------------ cells
def _two_macs():
    """One cell outline over two cells: two MACs 60 px apart, a cytoplasm glow around both."""
    from scipy import ndimage as ndi

    H, W = 160, 260
    yy, xx = np.mgrid[:H, :W]
    inside = (((xx - 130) / 120) ** 2 + ((yy - 80) / 60) ** 2) <= 1
    img = 60.0 * inside
    for x in (80, 180):  # MACs, 5.8 µm across
        img += 3000 * ndi.gaussian_filter((((xx - x) ** 2 + (yy - 80) ** 2) <= 17 ** 2).astype(float), 3)
    labels = inside.astype(np.int32)
    return img.astype(np.float32), labels


def test_split_cuts_midway_between_the_macs_and_keeps_numbers():
    img, labels = _two_macs()
    labels[0:5, 0:5] = 7  # another cell numbered 7: numbers are kept, the new half is 8
    out, new, how = cells.split(labels, 1, img, PX)
    assert new == 8 and "2 MACs" in how
    assert {out[80, 80], out[80, 180]} == {1, 8}
    row = out[80]
    change = np.nonzero(np.diff(row[(row > 0) & (np.arange(len(row)) > 20)]))[0]
    xs = np.nonzero((row > 0) & (np.arange(len(row)) > 20))[0]
    assert abs(xs[change[0]] - 130) <= 2  # midway between the MACs
    assert (out[0:5, 0:5] == 7).all()
    # no MAC: across the middle, at right angles to the length
    out2, new2, how2 = cells.split(labels, 1, np.full_like(img, 50), PX)
    assert how2 == "across the middle" and (out2 == new2).sum() == pytest.approx((labels == 1).sum() / 2, rel=0.05)
    assert out2[80, 60] != out2[80, 200]


def test_merge_grow_shrink_polygon_delete():
    img, labels = _two_macs()
    a, n, _ = cells.split(labels, 1, img, PX)
    assert cells.neighbours(a, 1) == [n] and n == 2
    m = cells.merge(a, 1, n)
    assert set(np.unique(m)) == {0, 1} and (m == 1).sum() == (labels == 1).sum()
    g = cells.grow(labels, 1, 1.0, PX)
    assert (g == 1).sum() > (labels == 1).sum()
    two = labels.copy()
    two[:, :60] = np.where(labels[:, :60] == 1, 2, 0)
    g2 = cells.grow(two, 1, 1.0, PX)
    assert ((g2 == 2) == (two == 2)).all()  # never into another cell
    s = cells.shrink(labels, 1, 1.0, PX)
    assert 0 < (s == 1).sum() < (labels == 1).sum()
    p = cells.polygon(labels, 1, [(10, 10), (10, 50), (50, 50), (50, 10)])
    assert (p == 1).sum() == pytest.approx(41 * 41, rel=0.1) and p[30, 30] == 1 and p[70, 100] == 0
    assert (cells.delete(labels, 1) == 0).all()


def test_mitotic_mics_several_per_cell_away_from_the_mac():
    """A cell with its MAC's MIC plus 3 mitotic MICs out in the cytoplasm, and an EB mark (not counted)."""
    H, W = 200, 200
    yy, xx = np.mgrid[:H, :W]
    img = 80.0 * (((xx - 100) / 85) ** 2 + ((yy - 100) / 70) ** 2 <= 1)
    from scipy import ndimage as ndi

    img += 2000 * ndi.gaussian_filter((((xx - 100) ** 2 + (yy - 100) ** 2) <= 30 ** 2).astype(float), 3)
    spots = [(127, 98), (50, 60), (150, 150), (40, 130), (160, 60)]  # MAC edge, 3 mitotic, 1 EB
    for x, y in spots:
        img += 1800 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 3.0 ** 2))
    rng = np.random.default_rng(2)
    dapi = np.clip(np.stack([ndi.gaussian_filter(img, 1.5) * w for w in (0.7, 1.0, 0.7)]) + 30
                   + rng.normal(0, 2, (3, H, W)), 0, 65535).astype(np.uint16)
    labels = (cells.projection(dapi, "mean") > 60).astype(np.int32)
    marks = pd.DataFrame({"x": [160.5], "y": [60.5]})
    t = cells.cell_table(labels, PX, marks, dapi=dapi)
    assert t.loc[0, "micronuclei"] == 4 and t.loc[0, "mitotic_mics"] == 3
    nuc = t.attrs["nuclei"]
    away = nuc[nuc["where"].astype(str).str.startswith("away")]
    assert len(away) == 4 and (~away["counted"]).sum() == 1  # the EB mark is listed, not counted
    # an EB mark the MIC check flagged is a MIC of its cell
    res = pd.DataFrame({"User X": [160.5], "User Y": [60.5], "Quality": ["B"], "MIC check": ["MIC: ch3 ×3.0"]})
    t2 = cells.cell_table(labels, PX, marks, results=res, dapi=dapi)
    assert t2.loc[0, "micronuclei"] == 5 and t2.loc[0, "mitotic_mics"] == 4
    # turned off: only the MAC's own MIC
    t3 = cells.cell_table(labels, PX, marks, dapi=dapi, cfg={"mitotic_search": False})
    assert t3.loc[0, "micronuclei"] == 1


# ------------------------------------------------------------------------------------------ review
def _ws(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    ws = Workspace(tmp_path / "ws", data_dir=data)
    p = data / "img.tif"
    tifffile.imwrite(p, np.zeros((2, 8, 8), np.uint16))
    ws.register([p])
    res = pd.DataFrame({"Label": "img", "Mark": [1, 2, 3, 4], "Quality": ["G", "B", "S", "B"], "Area": 1.0,
                        "User X": [1.5, 2.5, 3.5, 4.5], "User Y": 1.5, "User Slice": 1,
                        "MIC check": ["ok", "ok", "ok", "MIC: ch3 ×4.0"]})
    ws.save_results(p, res)
    return ws, ws.image_id(p)


def test_all_good_confirms_only_what_is_not_reviewed(tmp_path):
    ws, iid = _ws(tmp_path)
    r = review.Review(ws, "Pat")
    r.set_eb(iid, 2, "quality", "G")  # the reviewer's own call stays
    q = r.queue([iid])
    n = r.accept_ebs(q)
    assert n == 3
    assert [r.eb(iid, k).get("quality", "") for k in (1, 2, 3, 4)] == ["G", "G", "", "B"]  # S left for the reviewer
    assert r.eb(iid, 4)["mic"] == "MIC" and r.eb(iid, 1)["selection"] == "ok"
    log = r.audit_log()
    assert (log["note"] == "All good").sum() == 6 and set(log["reviewer"]) == {"Pat"}
    again = review.Review(ws)  # saved once, at the end
    assert again.eb(iid, 1)["quality"] == "G"
    assert r.accept_ebs(q) == 0  # nothing left to confirm


def test_all_good_cells_leaves_flagged_ones_and_tables_are_slim(tmp_path):
    ws, iid = _ws(tmp_path)
    d = ws.root / "images" / iid
    labels = np.zeros((8, 8), np.uint16)
    labels[:4, :4], labels[4:, 4:] = 1, 2
    tifffile.imwrite(d / "cells.tif", labels)
    pd.DataFrame({"cell": [1, 2], "x": [2.0, 6.0], "y": [2.0, 6.0], "area_um2": [1.0, 1.0], "macronuclei": [1, 2],
                  "micronuclei": [1, 0], "mitotic_mics": [0, 0], "ebs_marked": [4, 0], "ebs_good": [1, 0],
                  "ebs_over_mac": [0, 0], "flag": ["", "2+ macronuclei"]}).to_csv(d / "cells.csv", index=False)
    r = review.Review(ws, "Pat")
    n, left = r.accept_cells(r.cells_queue([iid]))
    assert (n, left) == (1, 1) and r.cell(iid, 1)["keep"] == "keep" and r.cell(iid, 1)["outline"] == "ok"
    assert r.cell(iid, 2) == {}

    r.set_cell(iid, 2, "micronuclei", 3)
    r.reviewed_cells()
    out = pd.read_csv(ws.root / "results" / "reviewed_cells.csv")
    assert list(out.columns) == [c for c in review.CELLS_SLIM if c in out.columns]
    assert out["micronuclei"].tolist() == [1, 3] and out["reviewed"].tolist() == [True, True]
    assert not any("review" in c.lower() and c != "reviewed" for c in out.columns)
    stored = pd.read_csv(ws.root / "review" / "cells.csv")
    assert {"macs", "mics"} <= set(stored.columns) and "micronuclei" not in stored.columns
    r.reviewed_results()
    rr = pd.read_csv(ws.root / "results" / "reviewed_results.csv")
    assert "Reviewed Quality" in rr and not any(c.startswith("Area") and c[4:].isdigit() for c in rr.columns)


def test_all_good_excludes_edge_cells_but_keeps_their_ebs_and_your_calls(tmp_path):
    ws, iid = _ws(tmp_path)
    d = ws.root / "images" / iid
    labels = np.zeros((9, 9), np.uint16)
    labels[:3, :3], labels[3:6, 3:6], labels[6:, 6:] = 1, 2, 3
    tifffile.imwrite(d / "cells.tif", labels)
    pd.DataFrame({"cell": [1, 2, 3], "x": [1.0, 4.0, 7.0], "y": [1.0, 4.0, 7.0], "area_um2": [1.0] * 3,
                  "macronuclei": [1, 1, 1], "micronuclei": [1, 1, 1], "mitotic_mics": [0] * 3, "ebs_marked": [2, 1, 1],
                  "ebs_good": [2, 1, 1], "ebs_over_mac": [0] * 3,
                  "flag": ["touches image edge", "", "touches image edge"]}).to_csv(d / "cells.csv", index=False)
    r = review.Review(ws, "Pat")
    r.set_cell(iid, 3, "keep", "keep")  # a call already made stands
    n, left = r.accept_cells(r.cells_queue([iid]))
    assert (n, left) == (2, 0)
    assert r.cell(iid, 1)["keep"] == "exclude" and review.EDGE_NOTE in r.cell(iid, 1)["note"]
    assert r.cell(iid, 2)["keep"] == "keep" and r.cell(iid, 3)["keep"] == "keep"
    assert r.ebs.empty or not len(r.ebs)  # no EB call was touched
    log = pd.read_csv(ws.root / "review" / "audit_log.csv")
    assert ((log["field"] == "keep") & (log["new"] == "exclude")).sum() == 1
    t = r.reviewed_cells().set_index("cell")
    assert not t.loc[1, "counted"] and t.loc[2, "counted"] and t.loc[3, "counted"]


def test_old_review_files_are_read(tmp_path):
    ws, iid = _ws(tmp_path)
    (ws.root / "review").mkdir(exist_ok=True)
    pd.DataFrame({"image_id": [iid], "cell": [1], "keep": ["keep"], "outline": [""], "macronuclei": [""],
                  "micronuclei": ["2"], "note": [""], "reviewer": ["P"], "updated": ["x"]}).to_csv(
        ws.root / "review" / "cells.csv", index=False)
    r = review.Review(ws)
    assert r.cell(iid, 1)["mics"] == "2" and r.cell(iid, 1)["micronuclei"] == "2"


def test_cell_edits_are_logged_and_keep_reviews(tmp_path):
    ws, iid = _ws(tmp_path)
    r = review.Review(ws, "Pat")
    r.set_cell(iid, 1, "keep", "keep")
    r.set_cell(iid, 2, "keep", "exclude")
    r.cell_edited(iid, 1, "merged", other=2)
    assert r.cell(iid, 1)["outline"] == "fixed" and r.cell(iid, 2) == {}
    r.cell_edited(iid, 1, "split", new=3)
    log = r.audit_log()
    edits = log[log["field"] == "edit"]
    assert edits["new"].tolist() == ["merged", "split"]
    assert edits["note"].tolist() == ["cell 2 merged into it", "new cell 3"]


def test_outline_points_give_back_the_cell():
    from skimage.draw import disk, ellipse

    labels = np.zeros((200, 200), np.int32)
    rr, cc = ellipse(100, 80, 40, 25, rotation=0.4)
    labels[rr, cc] = 3
    rr, cc = disk((60, 160), 20)
    labels[rr, cc] = 5
    for spacing in (4, 8, 12):
        pts = cells.outline_points(labels, 3, spacing)
        assert 12 <= len(pts) <= 120
        d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
        assert np.hypot(*d.T).std() < 0.2 * spacing  # evenly spaced
        out = cells.polygon(labels, 3, pts)
        a, b = labels == 3, out == 3
        assert (a & b).sum() / (a | b).sum() > 0.97
        assert ((out == 5) == (labels == 5)).all()
    assert cells.outline_points(labels, 9) is None
    # dragging one point out moves the outline there, and the cell takes background only
    pts = cells.outline_points(labels, 3, 8)
    far = int(np.argmax(pts[:, 1]))
    pts[far] = (pts[far][0], pts[far][1] + 20)
    out = cells.polygon(labels, 3, pts)
    assert (out == 3).sum() > (labels == 3).sum() and ((out == 5) == (labels == 5)).all()


def test_number_of_outline_points_never_changes_the_cell():
    """Few or many points sit on the same outline; a drag stays when their number changes afterwards."""
    from skimage.draw import ellipse

    labels = np.zeros((200, 200), np.int32)
    labels[ellipse(100, 80, 40, 25, rotation=0.4)] = 3
    shape = cells.Outline(labels, 3, spacing_px=8)
    for n in (4, 6, 24, 120, 5):
        assert len(shape.set_count(n)) == n
        assert (cells.polygon(labels, 3, shape.line) == labels).all() and not shape.moved
    # one of 6 points pulled out: the outline passes through it, the far side stays exactly where it was
    pts = shape.set_count(6).copy()
    i = int(np.argmax(pts[:, 1]))
    pts[i] += (0, 20)
    assert shape.update(pts) and shape.moved
    assert np.hypot(*(shape.line - pts[i]).T).min() < 1
    out = cells.polygon(labels, 3, shape.line)
    assert (out == 3).sum() > (labels == 3).sum()
    j = (i + 3) % 6
    near = np.hypot(*(np.indices(labels.shape) - pts[j][:, None, None])) < 10
    assert (out[near] == labels[near]).all()
    # another number, one more, one fewer: the dragged cell stays
    for n in (40, 4, 9):
        shape.set_count(n)
        assert (cells.polygon(labels, 3, shape.line) == out).all()
    for at in range(1, 10):  # after any point, the last too
        pts = shape.points
        assert not shape.update(np.insert(pts, at, (pts[at - 1] + pts[at % len(pts)]) / 2, axis=0))
        assert (np.diff(shape.at) > 0).all() and len(shape.at) == 10
        assert not shape.update(np.delete(shape.points, at, axis=0))
    assert not shape.update(np.delete(shape.points, 0, axis=0)) and len(shape.points) == 8
    assert (cells.polygon(labels, 3, shape.line) == out).all()
    with pytest.raises(ValueError):
        cells.Outline(labels, 9)
