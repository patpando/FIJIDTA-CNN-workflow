from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

from ebmn import io
from ebmn.config import load_config
from ebmn.detect_cnn import SimplePatchClassifier, detect_folder, detect_image, load_model, nms
from ebmn.preprocess import dapi_stack, preprocess, to_uint8

WEIGHTS = Path(__file__).parent.parent / "weights"
CFG = load_config("tetrahymena_eb_40x")


def test_state_dict_keys_match_released_weights():
    keys = set(SimplePatchClassifier(50).state_dict())
    for k in ["features.0.weight", "features.4.weight", "features.8.weight", "features.10.weight",
              "classifier.0.weight", "classifier.3.weight"]:
        assert k in keys


@pytest.mark.parametrize("wrap", [True, False])
def test_load_checkpoint_or_state_dict(tmp_path, wrap):
    sd = SimplePatchClassifier(50).state_dict()
    torch.save({"model_state_dict": sd, "patch_size": 50} if wrap else sd, tmp_path / "w.pth")
    m = load_model(tmp_path / "w.pth")
    assert not m.training


def test_nms_suppresses_overlaps():
    boxes = np.array([[0, 0, 50, 50], [5, 5, 55, 55], [200, 200, 250, 250]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.3)
    assert keep == [0, 2]


def test_dapi_stack_picks_channel():
    img = np.zeros((7, 2, 64, 64), np.uint16)  # Z, C, Y, X
    img[:, 1] = 5
    assert dapi_stack(img, 2).shape == (7, 64, 64)
    assert dapi_stack(img, 2).max() == 5


def test_preprocess_keeps_shape_and_dtype():
    img = to_uint8((np.random.default_rng(0).random((80, 90)) * 4095).astype(np.uint16) * 16)
    out = preprocess(img, CFG["preprocess"])
    assert out.shape == img.shape and out.dtype == np.uint8


def test_detect_runs_end_to_end(tmp_path):
    torch.manual_seed(0)
    model = SimplePatchClassifier(50).eval()
    torch.save(model.state_dict(), tmp_path / "w.pth")
    stack = np.random.default_rng(1).integers(0, 4000, (5, 2, 120, 120), dtype=np.uint16)
    (tmp_path / "imgs").mkdir()
    tifffile.imwrite(tmp_path / "imgs" / "a.tif", stack)
    cfg = {**CFG, "detect": {**CFG["detect"], "threshold": 0.0}}
    pts = detect_folder(tmp_path / "imgs", cfg, tmp_path / "w.pth")
    io.validate_points(pts)
    assert len(pts) > 0
    assert pts["slice"].notna().all()
    assert ((pts["x"] >= 25) & (pts["x"] <= 95)).all()


@pytest.mark.skipif(not (WEIGHTS / "eb_patch_classifier_cnn50_loss_combined2.pth").exists(),
                    reason="real weights not present (kept out of git)")
def test_real_weights_load():
    m = load_model(WEIGHTS / "eb_patch_classifier_cnn50_loss_combined2.pth")
    out = detect_image(m, np.zeros((100, 100), np.uint8), CFG)
    assert set(out.columns) >= {"x", "y", "confidence"}


def test_preprocess_unchanged_and_steps():
    """preprocess() must stay pixel-identical (weights were trained on it); preprocess_steps shows its stages."""
    import copy

    from ebmn.preprocess import extra_filter, preprocess_steps
    from _frozen_preprocess import preprocess_old  # tests/ is on sys.path (pytest rootdir insert)

    rng = np.random.default_rng(5)
    img = to_uint8((rng.random((90, 110)) * 4095).astype(np.uint16) * 16)
    variants = [CFG["preprocess"]]
    v = copy.deepcopy(CFG["preprocess"])
    v["dog"]["enabled"] = True
    variants.append(v)
    v = copy.deepcopy(CFG["preprocess"])
    v["enabled"] = False
    variants.append(v)
    for cfg in variants:
        np.testing.assert_array_equal(preprocess(img, cfg), preprocess_old(img, cfg))
        steps = preprocess_steps(img, cfg)
        np.testing.assert_array_equal(steps[-1][1], preprocess_old(img, cfg))
    assert [n for n, _ in preprocess_steps(img, CFG["preprocess"])] == ["input", "top-hat", "CLAHE", "Gaussian blur"]
    assert extra_filter(img, "median", 5).shape == img.shape and extra_filter(img, "log", 2).dtype == np.uint8
