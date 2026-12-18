from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ebmn import config, fijidtacc, overlay, tune


def items_from(names_groups):
    return [tune.Item(Path(f"/x/{g}/{n}.tif"), g, pd.DataFrame({"x": [1.0], "y": [1.0], "slice": [1]}))
            for n, g in names_groups]


def test_split_is_by_image_and_stratified():
    its = items_from([(f"a{i}", "WT") for i in range(10)] + [(f"b{i}", "KO") for i in range(5)])
    s = tune.split_images(its, 0.2, seed=1)
    assert len(s) == 15 and s["image"].is_unique
    assert (s[(s.group == "WT")]["set"] == "test").sum() == 2
    assert (s[(s.group == "KO")]["set"] == "test").sum() == 1
    f = tune.assign_folds(s, 3, seed=1)
    assert set(f.loc[f["set"] == "test", "fold"]) == {-1}
    counts = f[f["set"] == "train"]["fold"].value_counts()
    assert counts.max() - counts.min() <= 1
    # same seed, same split
    assert tune.split_images(its, 0.2, seed=1).equals(s)


def test_locked_split_is_reused(tmp_path):
    its = items_from([(f"a{i}", "WT") for i in range(6)])
    s1 = tune.load_or_make_split(tmp_path, its, 0.2, 3, seed=0)
    s2 = tune.load_or_make_split(tmp_path, its, 0.5, 2, seed=9)  # other settings: the saved split wins
    assert s1.equals(s2)
    with pytest.raises(ValueError):
        tune.load_or_make_split(tmp_path, its + items_from([("new", "WT")]), 0.2, 3, seed=0)


def test_trial_zero_is_the_baseline():
    t = tune.sample_trials(tune.FIJIDTACC_SPACE, 5, fijidtacc.settings(None), seed=0)
    assert t.iloc[0]["line_width_um"] == 0.85 and t.iloc[0]["threshold_method"] == "DTA"
    assert len(t) == 5
    lo, hi = tune.FIJIDTACC_SPACE["line_width_um"]["uniform"]
    assert t["line_width_um"].between(lo, hi).all()


def test_quality_metrics():
    m = tune.quality_metrics(pd.Series(list("GGGBB")), pd.Series(["G", "G", "B", "B", "S"]))
    assert m["recall_G"] == pytest.approx(2 / 3)
    assert m["precision_G"] == 1.0
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2)


def test_match_points_one_to_one():
    pred = np.array([[0, 0], [1, 0], [50, 50]], float)
    true = np.array([[0.5, 0], [100, 100]], float)
    assert tune.match_points(pred, true, 5) == 1
    assert tune.detection_metrics(1, 3, 2)["f1"] == pytest.approx(2 / 5)


def test_python_only_settings_refused_by_fiji(tmp_path):
    from ebmn import fiji_bridge

    cfg = config.load_config("tetrahymena_eb_40x")
    cfg["fijidtacc"]["threshold_method"] = "Otsu"
    with pytest.raises(ValueError):
        fiji_bridge.build_args(cfg, tmp_path, tmp_path)
    cfg["fijidtacc"]["threshold_method"] = "DTA"
    fiji_bridge.build_args(cfg, tmp_path, tmp_path)


def test_tune_end_to_end(tmp_path, marked_stack):
    # four copies of the made-up stack in two groups; the user's calls are G for both marks
    rows = []
    for g in ("WT", "KO"):
        for k in range(2):
            d = tmp_path / g
            d.mkdir(exist_ok=True)
            p = d / f"{g}{k}.tif"
            p.write_bytes(marked_stack.read_bytes())
            for _, m in overlay.read_points(p).iterrows():
                rows.append({"image_path": str(p), "x": m.x, "y": m.y, "slice": int(m.slice), "quality": "G"})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)
    items = tune.read_labels(tmp_path / "labels.csv")
    assert {i.group for i in items} == {"WT", "KO"}
    cfg = config.load_config("tetrahymena_eb_40x")
    out = tmp_path / "out"
    r = tune.tune("fijidtacc", items, cfg, out, n_trials=3, folds=2, test_fraction=0.5, seed=0)
    for f in ("split.csv", "trials.csv", "predictions.csv", "cv_scores.csv", "cv_summary.csv",
              "best_config.yaml", "test_report.csv", "test_log.csv", "report.md"):
        assert (out / f).exists(), f
    pred = pd.read_csv(out / "predictions.csv")
    base = pred[pred["trial"] == 0].sort_values(["image", "mark"])
    direct = fijidtacc.measure_image(fijidtacc.load_image(items[0].image, 2, items[0].marks[["x", "y", "slice"]]), cfg)
    assert list(base[base["image"] == items[0].name]["pred_quality"]) == [d["Quality"] for d in direct]
    assert "Locked test images" in r.report
    # the preset it writes loads and keeps the body/objective/microscope
    best = config.load_config(out / "best_config.yaml")
    assert best["uses"] == cfg["uses"]
    # running again in the same folder counts a second look at the test images
    tune.tune("fijidtacc", items, cfg, out, n_trials=2, folds=2, seed=0)
    assert len(pd.read_csv(out / "test_log.csv")) == 2


def test_robustness_without_user_calls(tmp_path, marked_stack):
    marks = overlay.read_points(marked_stack)[["x", "y", "slice"]].astype({"slice": int})
    (tmp_path / "copy.tif").write_bytes(marked_stack.read_bytes())
    items = [tune.Item(marked_stack, "WT", marks), tune.Item(tmp_path / "copy.tif", "WT", marks)]
    r = tune.tune("fijidtacc", items, config.load_config("tetrahymena_eb_40x"), tmp_path / "o", n_trials=3,
                  folds=2, test_fraction=0.0)
    assert r.best_trial is None and "robustness" in r.report
    assert (tmp_path / "o" / "robustness.csv").exists()


def test_new_settings_change_results(marked_stack):
    img = fijidtacc.load_image(marked_stack, 2)
    base = fijidtacc.measure_image(img, None)
    otsu = fijidtacc.measure_image(img, {"fijidtacc": {"threshold_method": "Otsu"}})
    assert len(otsu) == len(base)
    assert [r["EB Threshold"] for r in otsu] != [r["EB Threshold"] for r in base]
    blur = fijidtacc.measure_image(img, {"fijidtacc": {"gaussian_sigma": 1.0}})
    assert [r["Mean"] for r in blur] != [r["Mean"] for r in base]
    with pytest.raises(ValueError):
        fijidtacc.measure_image(img, {"fijidtacc": {"threshold_method": "Bogus"}})


def test_detect_tuning(tmp_path, marked_stack):
    import torch

    from ebmn.detect_cnn import SimplePatchClassifier

    torch.manual_seed(0)
    torch.save(SimplePatchClassifier(50).state_dict(), tmp_path / "w.pth")
    marks = overlay.read_points(marked_stack)[["x", "y", "slice"]].astype({"slice": int})
    (tmp_path / "b.tif").write_bytes(marked_stack.read_bytes())
    items = [tune.Item(marked_stack, "WT", marks), tune.Item(tmp_path / "b.tif", "WT", marks)]
    cfg = config.load_config("tetrahymena_eb_40x")
    r = tune.tune("detect", items, cfg, tmp_path / "o", n_trials=4, folds=2, test_fraction=0.0,
                  weights=tmp_path / "w.pth")
    pred = pd.read_csv(tmp_path / "o" / "predictions.csv")
    assert set(pred.columns) >= {"image", "trial", "tp", "n_pred", "n_true"}
    assert (pred["n_true"] == 2).all() and (pred["tp"] <= pred["n_pred"]).all()
    assert r.objective == "f1"


def test_labels_from_excel(tmp_path, marked_stack):
    (tmp_path / "imgs").mkdir()
    img = tmp_path / "imgs" / "WT_1.tif"
    img.write_bytes(marked_stack.read_bytes())
    t = pd.DataFrame({"Label": ["Label", "WT_1", "WT_1", "WT_1"], "Mark": ["Mark", 1, 2, 3],
                      "Quality": ["Quality", "G", "B", "S"], "User X": ["User X", 20.5, 60.5, 5],
                      "User Y": ["User Y", 30.5, 15.5, 5], "User Slice": ["User Slice", 2, 4, 1]})
    with pd.ExcelWriter(tmp_path / "corrected.xlsx") as w:
        t.to_excel(w, sheet_name="results", index=False)
        pd.DataFrame({"notes": ["x"]}).to_excel(w, sheet_name="notes", index=False)
    lab = tune.labels_from_tables([tmp_path / "corrected.xlsx"], tmp_path / "imgs")
    assert list(lab["quality"]) == ["G", "B"]  # S left out
    assert lab["slice"].tolist() == [2, 4] and lab["group"].iloc[0] == "imgs"
