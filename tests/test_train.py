import numpy as np
import pandas as pd
import pytest
import tifffile
import torch

from ebmn import overlay, train
from ebmn.config import load_config
from ebmn.detect_cnn import load_model, settings_for
from ebmn.preprocess import to_uint8

CFG = load_config("tetrahymena_eb_40x")


def make_stack(path, centers, seed):
    rng = np.random.default_rng(seed)
    data = rng.integers(100, 160, (4, 2, 160, 160), dtype=np.uint16)
    yy, xx = np.mgrid[:160, :160]
    for cx, cy in centers:
        data[2, 1] += (2500 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 10)).astype(np.uint16)
    # a big bright "nucleus" that is not an EB
    data[2, 1] += (1500 * np.exp(-((xx - 120) ** 2 + (yy - 120) ** 2) / 300)).astype(np.uint16)
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": "ZCYX"})
    pts = pd.DataFrame({"image": path.name, "x": [c[0] + 0.5 for c in centers], "y": [c[1] + 0.5 for c in centers],
                        "slice": pd.array([3] * len(centers), dtype="Int64"),
                        "channel": pd.array([2] * len(centers), dtype="Int64"), "source": "user", "confidence": 1.0})
    return pts


def test_percentile_scaling_uses_full_range_for_12_bit():
    img = np.array([[0, 1000], [2000, 4095]], dtype=np.uint16)
    assert to_uint8(img, "legacy").max() == 15  # the old, nearly black conversion
    assert to_uint8(img, "percentile").max() == 255


def test_training_rows_use_fijidtacc_good_only(tmp_path):
    marks = make_stack(tmp_path / "a.tif", [(40, 40), (80, 50)], 0)
    results = pd.DataFrame({"Mark": [1, 2], "Quality": ["G", "B"], "Center X": [41.5, 80.5],
                            "Center Y": [40.5, 50.5], "Slice": [3, 3], "Area": [2.0, 3.0]})
    rejected = marks.iloc[:1].assign(x=10.0, y=10.0, source="cnn")
    rows = train.training_rows(tmp_path / "a.tif", marks, results, rejected)
    assert rows["label"].tolist() == [1, 0]
    assert rows.loc[0, "x"] == 41.5 and rows.loc[0, "source"] == "dta"


def test_add_replaces_rows_for_same_image(tmp_path):
    marks = make_stack(tmp_path / "a.tif", [(40, 40)], 0)
    csv = tmp_path / "train.csv"
    train.add_to_training_set(csv, train.training_rows(tmp_path / "a.tif", marks))
    t = train.add_to_training_set(csv, train.training_rows(tmp_path / "a.tif", marks))
    assert len(t) == 1
    assert list(train.read_training_set(csv)["label"]) == [1]


def test_patches_match_inference_windows(tmp_path):
    marks = make_stack(tmp_path / "a.tif", [(40, 40), (80, 60)], 0)
    rows = train.training_rows(tmp_path / "a.tif", marks)
    s = train.prepare_image(str(tmp_path / "a.tif"), 2, rows, {**CFG, "detect": {**CFG["detect"], "scaling": "percentile"}})
    X, y = train.sample_patches(s, 50, np.random.default_rng(0))
    assert X.shape[1:] == (50, 50) and set(y) == {0, 1}
    # positives are bright in the middle, as the EB sits at the window centre
    assert X[y == 1][:, 20:30, 20:30].mean() > X[y == 0][:, 20:30, 20:30].mean()


def test_train_saves_model_with_its_settings(tmp_path):
    rows = []
    for i, centers in enumerate([[(40, 40), (90, 45)], [(50, 100), (100, 80)], [(45, 70), (95, 40)]]):
        p = tmp_path / f"img{i}.tif"
        rows.append(train.training_rows(p, make_stack(p, centers, i)))
    table = pd.concat(rows, ignore_index=True)
    r = train.train(table, CFG, tmp_path / "m.pth", epochs=8, log=lambda m: None)
    assert (tmp_path / "m.pth").exists()
    assert list(r["val_metrics"]) == ["img2.tif"]
    assert r["val_metrics"]["img2.tif"]["marks"] == 2
    m = load_model(tmp_path / "m.pth")
    assert m.ebmn_settings["detect"]["scaling"] == "percentile"
    assert settings_for(m, CFG)["detect"]["scaling"] == "percentile"
    assert settings_for(m, CFG)["detect"]["threshold"] == CFG["detect"]["threshold"]


def test_old_weights_keep_legacy_settings(tmp_path):
    from ebmn.detect_cnn import SimplePatchClassifier

    torch.save(SimplePatchClassifier(50).state_dict(), tmp_path / "old.pth")
    m = load_model(tmp_path / "old.pth")
    assert settings_for(m, CFG) is CFG
