"""Training sets and the cell model (ebmn.masks, ebmn.idmodel), on made-up images."""

import numpy as np
import pandas as pd
import pytest
import tifffile

from ebmn import cells, cli, idmodel, masks
from ebmn.config import load_config
from ebmn.workspace import Workspace

from test_cells import PX, made_up_cells


@pytest.fixture
def ws(tmp_path):
    """Two strains, three imaging dates each, two images a day, with outlines saved."""
    data = tmp_path / "data"
    data.mkdir()
    w = Workspace(tmp_path / "out", data_dir=data, dapi_channel=1)
    k = 0
    for strain in ("SB210", "N2KO"):
        for date in ("20210401", "20210402", "20210403"):
            for pos in (1, 2):
                dapi, pts, truth = made_up_cells(touching=k % 2 == 0, seed=k)
                p = data / f"{date}_{strain}_set1_pos_{pos}.tif"
                tifffile.imwrite(p, dapi, imagej=True, resolution=(1 / PX, 1 / PX), metadata={"axes": "ZYX", "unit": "micron"})
                w.save_marks(p, pts)
                w.save_cells(p, truth, PX, pts, dapi, collect=False)
                k += 1
    return w


def sessions(t, which):
    g = t[t["set"] == which]
    return set(zip(g["strain"], g["date"]))


def test_pick_spreads_over_strains_and_never_splits_a_day(ws):
    t, notes = masks.pick(ws, 8)
    assert t["strain"].value_counts().to_dict() == {"SB210": 4, "N2KO": 4} and not notes
    assert (t[t["set"] == "test"]["strain"].value_counts() == 1).all()
    assert not sessions(t, "test") & sessions(t, "train")
    assert t.groupby("strain")["date"].nunique().min() >= 2
    masks.mark_done(ws, t["image_id"][0], by="Pat")
    more, _ = masks.pick(ws, 12, seed=5)  # asking for more keeps what was picked, in the set it had
    both = t.merge(more, on="image_id")
    assert len(both) == 8 and (both["set_x"] == both["set_y"]).all() and more["done"].sum() == 1
    assert not sessions(more, "test") & sessions(more, "train") and more["image_id"].is_unique


def test_spelling_of_a_strain_does_not_split_its_day(ws):
    from ebmn.groups import Groups

    ids = list(ws.manifest()["image_id"])
    sb, n2 = [i for i in ids if "SB210" in i], [i for i in ids if "N2KO" in i]
    g = Groups(ws.root)
    g.members = {"SB210": sb[:4], "SB210/rep 1": sb[:4], "sb210": sb[4:], "N2KO": n2}
    g.save()
    rows = [(sb[0], "SB210", "20210401", "train"), (sb[4], "sb210", "20210403", "train"), (sb[5], "sb210", "20210403", "test"),
            (n2[0], "N2KO", "20210401", "test"), (n2[2], "N2KO", "20210402", "train")]
    old = pd.DataFrame(rows, columns=["image_id", "strain", "date", "set"]).assign(done=False, done_by="", done_at="")
    old.loc[2, "done"] = True
    masks._save_images(ws, old, "cell")
    t, notes = masks.pick(ws, 8)
    assert set(t["strain"]) == {"SB210", "N2KO"} and not sessions(t, "test") & sessions(t, "train")
    row = t.set_index("image_id").loc[sb[5]]
    assert row["set"] == "train" and row["done"] and "moved from test to train" in notes[0]
    assert (t.groupby("strain")["set"].value_counts().unstack()["test"] >= 1).all()


def test_corrected_date_does_not_split_a_day(ws):
    sb = [i for i in ws.manifest()["image_id"] if "SB210" in i]
    rows = [(sb[0], "SB210", "20210401", "train"), (sb[2], "SB210", "20210402", "test")]
    masks._save_images(ws, pd.DataFrame(rows, columns=["image_id", "strain", "date", "set"]).assign(done=False, done_by="", done_at=""), "cell")
    (ws.root / "dates.csv").write_text("image,date\n" + "".join(f"{i},20210401\n" for i in sb[2:4]))
    assert masks.strain_and_date(ws, sb)["date"].tolist() == ["20210401"] * 4 + ["20210403"] * 2
    assert masks.mark_done(ws, sb[3])["set"] == "test"
    t, notes = masks.pick(ws, 8)
    assert not sessions(t, "test") & sessions(t, "train") and "moved from test to train" in notes[0]
    assert set(t.loc[t["image_id"].isin(sb[2:4]), "date"]) == {"20210401"}


def test_images_in_no_group_are_left_out(ws):
    from ebmn.groups import Groups

    ids = list(ws.manifest()["image_id"])
    loose = ids[:2]  # SB210 by name only
    masks.mark_done(ws, loose[0], done=False)
    g = Groups(ws.root)
    g.members = {"SB210": [i for i in ids[2:] if "SB210" in i], "N2KO": [i for i in ids if "N2KO" in i]}
    g.save()
    t, notes = masks.pick(ws, 6)
    assert not set(loose) & set(t["image_id"]) and len(t) == 6
    assert "left the list" in notes[0] and "2 outlined image(s) in no group" in notes[1]


def test_pick_only_some_strains_keeps_finished_images(ws):
    t, _ = masks.pick(ws, 6)
    n2 = t.loc[t["strain"] == "N2KO", "image_id"].tolist()
    masks.mark_done(ws, n2[0])
    t, notes = masks.pick(ws, 5, only=["sb210"])
    assert t.loc[t["strain"] == "N2KO", "image_id"].tolist() == n2[:1] and (t["strain"] == "SB210").sum() == 4
    assert sum("left the list" in x for x in notes) == 2 and all(ws.cells_path(ws.data_dir / i).exists() for i in n2)
    with pytest.raises(ValueError, match="Twi9"):
        masks.pick(ws, 5, only=["Twi9"])


def test_image_added_by_hand_follows_its_day(ws):
    t, _ = masks.pick(ws, 6)
    day = t[t["set"] == "test"].iloc[0]
    other = next(i for i in ws.manifest()["image_id"] if i not in set(t["image_id"]) and day["date"] in i and day["strain"] in i)
    assert masks.mark_done(ws, other)["set"] == "test"
    assert not masks.mark_done(ws, other, done=False)["done"]


def test_one_date_only_is_split_by_position(ws):
    m = ws.manifest()
    m[m["image_id"].str.contains("20210401_SB210")].to_csv(ws.manifest_path, index=False)
    t, notes = masks.pick(ws, 2)
    assert set(t["set"]) == {"train", "test"} and "only one imaging date" in notes[0]


def test_black_and_white_keeps_touching_cells_apart():
    from skimage import measure

    _, _, truth = made_up_cells()
    bw = masks.black_and_white(truth)
    assert set(np.unique(bw)) == {0, 255} and measure.label(bw > 0).max() == 3
    alone = truth == 3  # a cell that touches nothing is not trimmed
    assert (bw[alone] == 255).all()


def test_cells_are_whole():
    _, _, truth = made_up_cells()
    holed = truth.copy()
    holed[70:75, 58:63] = 0            # a hole in cell 1
    holed[108:112, 173:178] = 9        # another object inside cell 3 stays
    w = masks.whole(holed)
    assert (w[truth == 1] == 1).all() and (w == 9).sum() == 20 and not w[truth == 0].any()


def test_export_uses_finished_images_only_and_only_redoes_changed_ones(ws):
    cfg = load_config("tetrahymena_eb_40x")
    t, _ = masks.pick(ws, 4)
    a, b = t["image_id"][:2]
    masks.mark_done(ws, a), masks.mark_done(ws, b)
    idx, problems = masks.export(ws, cfg)
    assert set(idx["image_id"]) == {a, b} and not problems and idx["checked"].all() and (idx["cells"] == 3).all()
    d = masks.folder(ws)
    p = masks.load_pair(ws, a)
    assert p["image"].shape == (4, *p["labels"].shape) and p["image"].dtype == np.uint8 and p["auto"].max() == 3
    assert (d / "examples" / f"{masks.stem(a)}.png").exists()
    before = {i: (d / f"{masks.stem(i)}_bw.tif").stat().st_mtime_ns for i in (a, b)}
    labels, _ = ws.load_cells(ws.data_dir / a)
    ws.save_cells(ws.data_dir / a, cells.delete(labels, 3), PX)
    idx, _ = masks.export(ws, cfg)
    assert idx.set_index("image_id")["cells"].astype(int).to_dict() == {a: 2, b: 3}
    after = {i: (d / f"{masks.stem(i)}_bw.tif").stat().st_mtime_ns for i in (a, b)}
    assert after[a] != before[a] and after[b] == before[b]


def test_dic_is_an_input_when_the_image_has_it():
    from ebmn.channels import dic_channel

    assert dic_channel({}, 4, 2) == 1 and dic_channel({3: "DIC"}, 4, 2) == 3 and dic_channel({1: "GFP"}, 3, 2) is None
    assert dic_channel({}, 2, 2) is None and dic_channel({}, 3, 1) is None
    dapi, _, truth = made_up_cells()
    rng = np.random.default_rng(0)
    dic = 1000 + rng.normal(0, 5, dapi.shape) + rng.normal(0, 60, dapi.shape) * (truth > 0)
    without, with_ = masks.model_input(dapi, PX, 0.5), masks.model_input(dapi, PX, 0.5, dic=dic)
    assert with_.shape == without.shape and not without[:2].any() and (with_[2:] == without[2:]).all()
    assert with_[1][truth > 0].mean() > 2 * with_[1][truth == 0].mean()  # textured where the cells are


def test_cells_from_perfect_maps():
    _, _, truth = made_up_cells()
    lab = idmodel.to_labels((truth > 0).astype(float), idmodel.centrality(truth), PX, 50)
    s = idmodel.rates(pd.DataFrame([idmodel.compare_labels(lab, truth)]))
    assert s["f1"] == 1 and s["overlap"] > 0.95 and s["merged"] == s["split"] == 0


def test_scores_count_merged_split_and_ebs_in_the_wrong_cell():
    truth = np.zeros((20, 40), int)
    truth[5:15, 2:18], truth[5:15, 18:34] = 1, 2
    eb = np.array([[10, 5], [10, 30], [1, 1]])
    s = idmodel.compare_labels((truth > 0).astype(int), truth, eb)
    assert (s["merged"], s["found"], s["ebs"], s["ebs_right"]) == (1, 0, 2, 0)
    halves = np.where(truth == 1, np.where(np.arange(40) < 9, 1, 3), truth)
    s = idmodel.compare_labels(halves, truth, eb)
    assert s["split"] == 1 and s["ebs_right"] == 1


def test_train_use_and_test_a_cell_model(ws, capsys):
    cfg = load_config("tetrahymena_eb_40x")
    root = str(ws.root)
    assert cli.main(["model", "pick", "-w", root, "-n", "8"]) == 0
    with pytest.raises(ValueError, match="no finished"):
        idmodel.train(ws, cfg)
    assert cli.main(["model", "done", *masks.images(ws)["image_id"], "-w", root]) == 0
    assert "8 of 8 images finished" in capsys.readouterr().out
    assert cli.main(["model", "export", "-w", root]) == 0
    pth = idmodel.train(ws, cfg, rounds=5, steps=16, log=lambda m: None)
    assert masks.is_idmodel(pth) and not masks.is_idmodel(pth, "mac")
    test_ids = set(masks.images(ws).query("set == 'test'")["image_id"])
    _, info = idmodel.load(pth)
    assert not test_ids & set(info["trained_on"] + info["best_round_chosen_on"]) and info["only_finished_images"]

    dapi, _, truth = made_up_cells(seed=99)  # used like any other outline source
    c = {"cells": {"outline": "model", "outline_model": str(pth)}}
    lab, sig = cells.find_cells(dapi, PX, c, return_signal=True)
    assert lab.shape == truth.shape == sig.shape
    iou = ((lab > 0) & (truth > 0)).sum() / ((lab > 0) | (truth > 0)).sum()
    assert iou > 0.7, iou
    with pytest.raises(ValueError, match="outline_model"):
        cells.find_cells(dapi, PX, {"cells": {"outline": "model"}})

    for look in (1, 2):
        table, text, out = idmodel.test(ws, pth, by="Pat")
        assert set(table["image_id"]) == test_ids and "Trial run" not in text
        assert (out / "report.md").exists() and len(pd.read_csv(masks.folder(ws) / "test_log.csv")) == look
    t = masks.images(ws)  # a model that saw a test image is refused
    masks._save_images(ws, t.assign(set="test"), "cell")
    masks.export(ws, cfg)
    with pytest.raises(ValueError, match="trained on test"):
        idmodel.test(ws, pth)


def test_new_outlines_never_replace_corrected_ones(ws):
    from ebmn.batch import cells_images
    from ebmn.review import Review

    paths = [ws.data_dir / i for i in ws.manifest()["image_id"][:3]]
    ids = [ws.image_id(p) for p in paths]
    masks.mark_done(ws, ids[0])
    Review(ws, "Pat").cell_edited(ids[1], 1, "grown")
    before = [ws.cells_path(p).read_bytes() for p in paths]
    rep = cells_images(ws, paths, load_config("tetrahymena_eb_40x"), 1, lambda p: PX, keep=False)
    after = [ws.cells_path(p).read_bytes() for p in paths]
    assert set(rep.skipped) == set(ids[:2]) and rep.done == [ids[2]]
    assert before[:2] == after[:2] and before[2] != after[2]


def test_other_objects_are_named_but_not_built_yet(ws, capsys):
    assert cli.main(["model", "pick", "-w", str(ws.root), "--object", "mac"]) == 2
    assert "not built yet" in capsys.readouterr().err
