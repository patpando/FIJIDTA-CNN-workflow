"""Hand review (ebmn.review), its pictures, and MAC / MIC counts per cell (ebmn.cells.nuclei). Made-up data."""

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage as ndi

from ebmn import cells, review, review_pictures
from ebmn.groups import Groups
from ebmn.tune import read_labels
from ebmn.workspace import Workspace

PX = 0.17


def one_cell(mic: bool = True):
    """DAPI (Z, Y, X) of one cell: a flat-topped macronucleus (5 µm radius), a MIC on its edge, an EB on
    the MAC and an EB in the cytoplasm. Returns (dapi, marks)."""
    H = W = 200
    yy, xx = np.mgrid[:H, :W]
    img = 80.0 * (((xx - 100) / 80) ** 2 + ((yy - 100) / 55) ** 2 <= 1)            # cytoplasm
    img += 2000 * ndi.gaussian_filter((((xx - 100) ** 2 + (yy - 100) ** 2) <= 30 ** 2).astype(float), 3)  # MAC
    spots = [(70, 112)] + ([(127, 98)] if mic else []) + [(160, 80)]  # EB over the MAC, MIC on its edge, EB outside
    for x, y in spots:
        img += 1800 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 3.0 ** 2))
    img = ndi.gaussian_filter(img, 1.5)
    rng = np.random.default_rng(1)
    dapi = np.stack([img * w for w in (0.7, 1.0, 0.7)]) + 30 + rng.normal(0, 2, (3, H, W))
    marks = pd.DataFrame({"x": [70.5, 160.5], "y": [112.5, 80.5], "slice": [2, 2]})
    return np.clip(dapi, 0, 65535).astype(np.uint16), marks


def test_nuclei_counts_the_mic_and_flags_an_eb_over_the_mac():
    dapi, marks = one_cell()
    labels = (cells.projection(dapi, "mean") > 60).astype(np.int32)
    t = cells.cell_table(labels, PX, marks, dapi=dapi)
    assert list(t.columns) == cells.CELL_COLUMNS
    assert t.loc[0, "macronuclei"] == 1 and t.loc[0, "micronuclei"] == 1 and t.loc[0, "ebs_over_mac"] == 1
    nuc = t.attrs["nuclei"]
    mic = nuc[nuc["kind"] == "MIC"]
    counted = mic[mic["counted"]]
    assert len(counted) == 1 and abs(counted["x"].iloc[0] - 127.5) < 3 and abs(counted["y"].iloc[0] - 98.5) < 3
    # the EB on the MAC is a spot too, but at a mark: listed, not counted
    assert (mic.loc[~mic["counted"], "note"] == "at an EB mark").all()
    m = cells.mac_distance(marks, t.attrs["mac_mask"], PX)
    assert m["over_mac"].tolist() == [True, False] and m["um_to_mac"].iloc[1] > 3
    # without the MIC: none counted
    dapi2, _ = one_cell(mic=False)
    assert cells.cell_table(labels, PX, marks, dapi=dapi2).loc[0, "micronuclei"] == 0


def _workspace(tmp_path, n_images=4):
    """Workspace with images in two strains x two replicates; each image has 5 measured EBs."""
    data = tmp_path / "data"
    data.mkdir()
    ws = Workspace(tmp_path / "ws", data_dir=data)
    g = Groups(ws.root)
    paths = []
    for i in range(n_images):
        p = data / f"img{i}.tif"
        tifffile.imwrite(p, np.zeros((2, 8, 8), np.uint16))
        paths.append(p)
    ws.register(paths)
    for i, p in enumerate(paths):
        strain = "SB210" if i % 2 == 0 else "KO"
        g.assign(f"{strain}/replicate {i // 2 + 2}", [ws.image_id(p)])
        res = pd.DataFrame({"Label": p.stem, "Mark": range(1, 6), "Quality": ["G", "G", "B", "G", "S"],
                            "Area": [1.0, 1.2, 0.8, 1.1, 2.0], "User X": [10.5 + k for k in range(5)],
                            "User Y": 20.5, "User Slice": 2})
        if i == 0:  # MIC check made mark 2 bad
            res["FIJIDTAcc Quality"] = res["Quality"]
            res.loc[1, "Quality"] = "B"
            res["MIC check"] = ["ok", "MIC: ch3 ×4.0", "ok", "ok", "ok"]
        ws.save_results(p, res)
    return ws, paths


def test_sample_is_even_over_strata_and_capped_per_image(tmp_path):
    ws, paths = _workspace(tmp_path)
    s = review.make_sample(ws, n=6, seed=3, max_per_image=3, reviewer="Pat")
    assert len(s) == 6 and sorted(s["stratum"].value_counts()) == [1, 1, 2, 2]  # 4 strata, as even as can be
    assert s.groupby("image_id").size().max() <= 3
    assert set(s["stratum"]) <= {"SB210/replicate 2", "KO/replicate 2", "SB210/replicate 3", "KO/replicate 3"}
    full = review.make_sample(ws, n=1000, seed=3, max_per_image=10)
    assert len(full) == 16  # 4 images x 4 EBs (the saturated one is left out)
    assert review.make_sample(ws, n=6, seed=3, max_per_image=3).equals(s)  # same seed, same sample
    info = (ws.root / "review" / "sample_info.yaml").read_text()
    assert "seed: 3" in info
    log = review.Review(ws).audit_log()
    assert (log["object"] == "sample").sum() == 3 and log["reviewer"].iloc[0] == "Pat"


def test_reviews_log_every_change_and_export_the_answer_key(tmp_path):
    ws, paths = _workspace(tmp_path)
    r = review.Review(ws, "Patrick")
    iid = ws.image_id(paths[0])
    r.set_eb(iid, 1, "quality", "B", note="out of focus")     # flip G -> B
    r.set_eb(iid, 3, "quality", "B")                          # confirm
    r.set_eb(iid, 2, "mic", "not MIC")                        # the ch3 signal is not a MIC: FIJIDTAcc's G is back
    r.set_eb(iid, 4, "selection", "threshold", threshold=500.0, area_um2=0.9, mean=700.0)
    r.set_eb(iid, 4, "quality", "G")
    with pytest.raises(ValueError):
        r.set_eb(iid, 1, "quality", "maybe")
    with pytest.raises(ValueError):
        r.set_cell(iid, 1, "keep", "perhaps")
    r.set_cell(iid, 1, "keep", "exclude")
    r.set_cell(iid, 1, "micronuclei", 2)

    again = review.Review(ws)  # saved at once
    assert again.eb(iid, 1)["quality"] == "B" and again.eb(iid, 1)["reviewer"] == "Patrick"
    assert again.cell(iid, 1)["micronuclei"] == "2"
    log = again.audit_log()
    assert {"quality", "mic", "selection", "threshold", "area_um2", "mean", "keep", "mics"} <= set(log["field"])
    first = log[(log["field"] == "quality")].iloc[0]
    assert first["new"] == "B" and first["note"] == "out of focus" and first["time"]

    t = again.with_reviews(ws.collect_results().query("data == 'raw'"))
    one = t[t["image_id"] == iid].set_index("Mark")
    assert one.loc[1, "Reviewed Quality"] == "B" and one.loc[2, "Reviewed Quality"] == "G"
    assert one.loc[4, "Final Area"] == pytest.approx(0.9) and one.loc[5, "Reviewed Quality"] == "S"
    assert one["reviewed"].tolist() == [True, True, True, True, False]
    other = t[t["image_id"] != iid]
    assert (other["Reviewed Quality"] == other["Quality"]).all() and not other["reviewed"].any()

    dst = again.export_labels()
    lab = pd.read_csv(dst)
    assert len(lab) == 4 and set(lab["quality"]) <= {"G", "B"}
    assert lab.set_index("mark").loc[2, "quality"] == "G" and lab["group"].iloc[0] == "SB210/replicate 2"
    items = read_labels(dst)  # what ebmn tune reads
    assert len(items) == 1 and items[0].marks["quality"].tolist() == lab["quality"].tolist()
    assert again.export_labels(tmp_path / "strain.csv", group_level=1) and \
        pd.read_csv(tmp_path / "strain.csv")["group"].iloc[0] == "SB210"

    s = again.summary()
    assert s["quality_reviewed"] == 3 and s["flipped_G_to_B"] == 1 and s["mic_rejected"] == 1
    assert s["selections_fixed"] == 1 and s["cells_excluded"] == 1 and s["agreement"] == pytest.approx(2 / 3, abs=1e-3)
    assert "G→B" in again.summary_text()
    assert (ws.root / "results" / "reviewed_results.csv").exists() is False
    assert len(again.reviewed_results()) == 20 and (ws.root / "results" / "reviewed_results.csv").exists()


def test_queue_follows_the_sample_and_flags_moved_marks(tmp_path):
    ws, paths = _workspace(tmp_path)
    s = review.make_sample(ws, n=5, seed=0, max_per_image=2)
    r = review.Review(ws)
    q = r.queue("sample")
    assert len(q) == 5 and q["order"].tolist() == [1, 2, 3, 4, 5] and "stratum" in q
    iid = q["image_id"].iloc[0]
    row = q.iloc[0]
    r.set_eb(iid, int(row["Mark"]), "quality", "G", row=row)
    res = ws.load_results(paths[[ws.image_id(p) for p in paths].index(iid)])
    res.loc[res["Mark"] == row["Mark"], "User X"] += 10  # re-measured from moved marks
    t = r.with_reviews(res.assign(image_id=iid))
    assert "mark moved" in t.loc[t["Mark"] == row["Mark"], "Review note"].iloc[0]
    assert len(r.queue([ws.image_id(paths[1])])) == 5


def test_reselect_and_pictures(tmp_path):
    dapi, marks = one_cell()
    row = pd.Series({"Mark": 1, "Quality": "G", "Area": 1.0, "EB Threshold": 900.0, "watershed": 0,
                     "circularity": 0.9, "Center X": 160.5, "Center Y": 80.5, "Slice": 2, "User Slice": 2,
                     "MIC check": "MIC: ch3 ×3.0"})
    m_lo, a_lo, _, origin = review.reselect(dapi, row, PX, 400.0)
    m_hi, a_hi, mean_hi, _ = review.reselect(dapi, row, PX, 1500.0)
    assert a_lo > a_hi > 0 and m_lo.shape == m_hi.shape and mean_hi > 1500
    assert origin == (160 - m_lo.shape[0] // 2, 80 - m_lo.shape[0] // 2)
    assert review.measure_mask(dapi, row, m_hi, PX)[0] == pytest.approx(a_hi)

    plain = review_pictures.eb_strip(dapi, row, PX, None, 1.0)
    with_mic = review_pictures.eb_strip(dapi, row, PX, None, 1.0, check_stack=dapi, check_channel=3, ratio=3.0)
    assert with_mic.size[0] > plain.size[0] and plain.size[1] >= 176
    fixed = review_pictures.eb_strip(dapi, row, PX, None, 1.0, mask=m_hi)
    assert np.asarray(fixed).any()
    labels = (cells.projection(dapi, "mean") > 60).astype(np.int32)
    t = cells.cell_table(labels, PX, marks, dapi=dapi)
    tile = review_pictures.cell_tile(dapi.max(0), labels, 1, PX, t.attrs["nuclei"],
                                     cells.mac_distance(marks, t.attrs["mac_mask"], PX), t.attrs["mac_mask"])
    assert tile.size[1] == 200 and tile.size[0] > 200
    ov = review_pictures.overview(dapi.max(0), PX, pd.DataFrame({"x": marks["x"], "y": marks["y"], "mark": [1, 2],
                                                                "quality": ["G", "B"]}),
                                  labels, t.attrs["nuclei"], t.attrs["mac_mask"], width=300, title="2 EBs")
    assert ov.size[0] > 300 and ov.size[1] > 300
    assert review_pictures.style_of({"eb": {"color": "red", "label": "no"}})["eb"]["color"] == "red"
    assert review_pictures.key(["eb"], {"eb": {"shape": "x"}})[0][0] == "✕"
    bar = review_pictures.intensity_bar(150, 10, 1000)
    assert bar.size[1] == 150


def test_saved_cells_have_nuclei_and_over_mac(tmp_path):
    dapi, marks = one_cell()
    data = tmp_path / "data"
    data.mkdir()
    img = data / "c.tif"
    tifffile.imwrite(img, dapi[:, None], imagej=True, resolution=(1 / PX, 1 / PX), metadata={"axes": "ZCYX"})
    ws = Workspace(tmp_path / "ws", data_dir=data)
    ws.save_marks(img, marks.assign(image="c.tif", channel=1, source="user", confidence=1.0))
    labels = (cells.projection(dapi, "mean") > 60).astype(np.int32)
    t = ws.save_cells(img, labels, PX, dapi=dapi)
    d = ws.image_dir(img)
    assert (d / "nuclei.csv").exists() and t.loc[0, "micronuclei"] == 1
    mc = pd.read_csv(d / "marks_cells.csv")
    assert mc["over_mac"].tolist() == [True, False] and "over MAC" in mc["cell_note"].iloc[0]
    r = review.Review(ws)
    q = r.cells_queue([ws.image_id(img)])
    assert q.loc[0, "micronuclei_final"] == 1 and bool(q.loc[0, "counted"])
    r.set_cell(ws.image_id(img), 1, "micronuclei", 2)
    r.set_cell(ws.image_id(img), 1, "keep", "exclude")
    q = r.cells_queue([ws.image_id(img)])
    assert q.loc[0, "micronuclei_final"] == 2 and not bool(q.loc[0, "counted"])
    res = pd.DataFrame({"Label": "c", "Mark": [1, 2], "Quality": ["G", "G"], "Area": 1.0,
                        "User X": marks["x"], "User Y": marks["y"], "User Slice": 2})
    ws.save_results(img, res)
    r.set_eb(ws.image_id(img), 1, "quality", "B")
    rc = r.reviewed_cells()
    assert rc.loc[0, "ebs_good"] == 2 and rc.loc[0, "ebs_good_reviewed"] == 1
    pd.testing.assert_frame_equal(rc, r.reviewed_cells(r.reviewed_results()))  # known results, same cells


def test_images_with_and_without_the_mic_check_together(tmp_path):
    """An image measured without the MIC check has no "FIJIDTAcc Quality": its own call stands, nothing counts as changed."""
    ws, paths = _workspace(tmp_path, 2)
    a, b = (ws.image_id(p) for p in paths)
    t = ws.load_results(paths[0])
    ws.save_results(paths[0], t.assign(**{"FIJIDTAcc Quality": t["Quality"], "MIC check": "ok"}))
    r = review.Review(ws)
    r.set_eb(b, 1, "mic", "not MIC")
    res = r.reviewed_results()
    assert (res["Reviewed Quality"] == res["Quality"]).all()
    per_image, _ = r.counts(res, pd.DataFrame())
    assert per_image["ebs_call_changed"].tolist() == [0, 0]


def test_cli_review(tmp_path, capsys):
    from ebmn.cli import main

    ws, paths = _workspace(tmp_path)
    assert main(["review", "sample", "-w", str(ws.root), "-n", "8", "--max-per-image", "2"]) in (0, None)
    assert "8 EBs in review/sample.csv" in capsys.readouterr().out
    review.Review(ws).set_eb(ws.image_id(paths[1]), 1, "quality", "B")
    main(["review", "labels", "-w", str(ws.root), "--group-level", "1"])
    assert pd.read_csv(ws.root / "review" / "labels.csv")["group"].tolist() == ["KO"]
    main(["review", "summary", "-w", str(ws.root)])
    assert "1 G→B" in capsys.readouterr().out
