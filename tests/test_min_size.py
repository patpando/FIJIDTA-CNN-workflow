"""The smallest selection that can be Good (``fijidtacc: min_pixels``): 9 pixels for EBs, in both engines."""

import re

import numpy as np
import pytest

from ebmn import explain, fijidtacc, whole
from ebmn.config import compose, load_config
from ebmn.fiji_bridge import MACRO, build_args

EB = "tetrahymena_eb_40x"


def quality(eng, n: int) -> str:
    """The engine's call for a selection of ``n`` pixels that passes every other check."""
    sel = fijidtacc.Selection(None, n * eng.pw * eng.ph, 1000.0, 1.0, False, True, True)
    return eng.quality(fijidtacc.Box(np.zeros((50, 50)), 0, 0, sel=sel))


def macro_limit(cfg, pw: float) -> float:
    """``minAreaSizeum`` as the macro works it out from the argument it is sent."""
    sent = dict(p.split("=", 1) for p in build_args(cfg, "/a", "/b").split(";"))
    line = re.search(r"minAreaSizeum = (.*?);", MACRO.read_text(encoding="utf-8")).group(1)
    return eval(line, {"pixelWidth": pw, "minAreaPixels": float(sent["minAreaPixels"])})  # noqa: S307


# 0.065: here 9 * pw * pw comes out just below (pw * pw) * 9, so a limit of exactly 9 pixels would lose the EB
@pytest.mark.parametrize("pw", [0.1705, 0.1453, 0.108, 0.065])
def test_nine_pixels_pass_and_eight_fail_in_both_engines(pw):
    cfg = load_config(EB)
    eng = fijidtacc.Engine(cfg, pw)
    assert [quality(eng, n) for n in (2, 8, 9, 10)] == ["B", "B", "G", "G"]
    assert eng.min_area_um == pytest.approx(macro_limit(cfg, pw), rel=1e-12)
    assert 8 * pw * pw < macro_limit(cfg, pw) < 9 * pw * pw


def test_only_ebs_have_the_new_minimum():
    assert compose("eb", "63x", "confocal")["fijidtacc"]["min_pixels"] == 9
    for cfg in (compose("mn"), compose("other"), None):  # tested on EBs only: the macro's 2 pixels stay
        eng = fijidtacc.Engine(cfg, 0.17)
        assert [quality(eng, n) for n in (1, 2)] == ["B", "G"]


def test_the_macros_own_setting_still_works_but_not_both():
    old = {"fijidtacc": {"min_area_px": 1}}  # an old config file: the number in the macro's dialog
    assert [quality(fijidtacc.Engine(old, 0.17), n) for n in (1, 2)] == ["B", "G"]
    with pytest.raises(ValueError, match="min_pixels"):
        fijidtacc.Engine({"fijidtacc": {"min_area_px": 1, "min_pixels": 9}}, 0.17)


@pytest.mark.parametrize("bad", [0, 2.5, "nine"])
def test_a_minimum_that_is_not_a_whole_number_of_pixels_is_refused(bad):
    with pytest.raises(ValueError, match="min_pixels"):
        fijidtacc.Engine({"fijidtacc": {"min_pixels": bad}}, 0.17)


def test_macs_and_mics_keep_their_own_minimum():
    for cfg in (load_config(EB), {"fijidtacc": {"min_area_px": 1}}, None):
        eng = whole._engine(cfg, 0.17, 1.0)
        assert [quality(eng, n) for n in (1, 2)] == ["B", "G"]


def test_explanation_names_the_minimum_used():
    import pandas as pd

    box = np.full((50, 50), 100.0)
    box[24:27, 24:27] = 2000
    row = pd.Series({"1st Radius um": 0.5, "circularity": 1.0})

    def area_check(cfg, mask):
        v = explain.EBView.__new__(explain.EBView)
        v.pixel_um, v.box, v.mask = 0.17, box, mask
        v.row = pd.Series({**row, "Area": round(mask.sum() * 0.17**2, 3)})  # 3 decimals, as in the table
        return explain.quality_checks(v, cfg)["criteria"][-1]

    nine = box > 1000
    eight = nine.copy()
    eight[24, 24] = False
    text, ok = area_check(load_config(EB), nine)
    assert ok and "9 pixels" in text
    assert not area_check(load_config(EB), eight)[1]


def test_cli_sets_the_minimum(monkeypatch, tmp_path):
    import subprocess

    from ebmn import cli, fiji_bridge

    seen = []
    monkeypatch.setattr(fiji_bridge, "run_measure", lambda cfg, *a, **k: seen.append(cfg["fijidtacc"]["min_pixels"])
                        or subprocess.CompletedProcess([], 0, "", ""))
    cli.main(["measure", str(tmp_path), str(tmp_path / "out")])
    cli.main(["measure", str(tmp_path), str(tmp_path / "out"), "--min-pixels", "4"])
    assert seen == [9, 4]
