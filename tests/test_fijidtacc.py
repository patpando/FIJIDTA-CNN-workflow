"""Python FIJIDTAcc engine (ebmn.fijidtacc + ebmn.ijport). The full check against ImageJ is the golden
test (tests/golden, engine=python); these cover the ImageJ details it depends on without images."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from ebmn import fijidtacc, ijport as ij, overlay
from ebmn.config import load_config
from ebmn.fiji_bridge import engine_for, measured_copy, run_measure

PW = 0.1453  # µm per pixel, about the golden 40x images


def blob_stack(centres, shape=(9, 80, 80), sigma=2.5, peak=2500, bg=100):
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    img = np.full(shape, float(bg))
    for cz, cy, cx in centres:
        img += peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2) - (z - cz) ** 2 / 2.0)
    return np.round(img).astype(np.uint16)


def test_outline_round_trip():
    rng = np.random.default_rng(1)
    sel = rng.random((20, 24)) < 0.45
    polys = ij.trace_outlines(sel)
    acc = np.zeros(sel.shape, bool)
    for p in polys:
        acc ^= ij.polygon_mask(p, sel.shape)
    assert (acc == sel).all()


def test_one_pixel():
    sel = np.zeros((5, 5), bool)
    sel[2, 2] = True
    whole, pieces = ij.create_selection(sel, 1.0, 1.0)
    m = ij.measure(whole, np.ones((5, 5)), 1.0, 1.0)
    # a traced 1-pixel outline: corner-corrected perimeter, so circularity is capped at 1
    assert m["Area"] == 1 and m["Circ."] == 1


def test_true_heights_match_imagej_steps():
    rng = np.random.default_rng(0)
    from scipy import ndimage as nd

    for _ in range(20):
        fg = nd.binary_opening(rng.random((25, 30)) < 0.6)
        mf = ij._MaxFinder(ij.float_edm(fg))
        for y in range(25):
            for x in range(30):
                assert mf.true_h(x, y) == mf._true_h_slow(x, y)


def test_watershed_splits_touching_discs():
    yy, xx = np.mgrid[0:40, 0:60]
    fg = ((xx - 20) ** 2 + (yy - 20) ** 2 < 100) | ((xx - 37) ** 2 + (yy - 20) ** 2 < 100)
    from scipy import ndimage as nd

    assert nd.label(fg)[1] == 1
    assert nd.label(ij.watershed(fg))[1] == 2


def test_macro_caret_is_xor():
    # FIJIDTAcc's sqrt(dx ^ 2 + dy ^ 2): ImageJ's ^ is XOR of the integer parts
    assert fijidtacc._xor2_distance(3.7, 4.2) == pytest.approx(np.sqrt((3 ^ 2) + (4 ^ 2)))
    assert np.isnan(fijidtacc._xor2_distance(-5, 0))


def test_d2s_rounds_half_up_for_whole_numbers():
    assert fijidtacc._d2s(8.5, 0) == "9"
    assert fijidtacc._d2s(2.5, 0) == "3"
    assert fijidtacc._d2s(1.23456, 3) == "1.235"


def test_single_blob_is_good():
    cfg = load_config("tetrahymena_eb_40x")
    eng = fijidtacc.Engine(cfg, PW, PW, 1.0)
    r = eng.measure_eb(blob_stack([(4, 40, 40)]), 40.5, 40.5, 5)
    assert r["Quality"] == "G"
    assert r["Slice"] == 5
    assert (r["Center X"], r["Center Y"]) == (pytest.approx(40.5, abs=1), pytest.approx(40.5, abs=1))  # pixels
    assert 0.3 < r["Area"] < 3


def test_run_writes_table_and_log(tmp_path):
    data = blob_stack([(4, 30, 30), (4, 30, 55)])
    stack = np.stack([np.zeros_like(data), data], axis=1)  # ZCYX, DAPI = channel 2
    src = tmp_path / "src.tif"
    tifffile.imwrite(src, stack, imagej=True, resolution=(1 / PW, 1 / PW),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    marks = pd.DataFrame({"image": "src.tif", "x": [30.5, 55.5], "y": [30.5, 30.5], "slice": [5, 5],
                          "channel": 2, "source": "user", "confidence": np.nan})
    img_dir = tmp_path / "images"
    overlay.write_premarked(src, img_dir / "20240101_WT_set1_pos_1.tif", marks, 2)
    cfg = load_config("tetrahymena_eb_40x")
    r = run_measure(cfg, img_dir, tmp_path / "out", engine="python")
    assert r.returncode == 0 and "FIJIDTAcc: 2 / 2" in r.stdout
    from ebmn.io import read_fijidtacc_table

    path = tmp_path / "out" / "20240101_WT.csv"  # named like FIJIDTAcc: title cut at "_set"
    assert len(path.read_text().splitlines()) == 4  # header, FIJIDTAcc's second header row, 2 EBs
    t = read_fijidtacc_table(path)
    assert list(t["Quality"]) == ["G", "G"] and list(t["Mark"]) == [1, 2]
    assert set(t["Label"]) == {"20240101_WT_set1_pos_1"}


def test_dapi_only_copy_measures_the_same(tmp_path):
    """The Python engine is given the DAPI channel alone; its table is that of the whole stack."""
    data = blob_stack([(4, 30, 30), (4, 30, 55), (5, 60, 6)])
    src = tmp_path / "src.tif"
    tifffile.imwrite(src, np.stack([data[::-1], data, data // 2], axis=1), imagej=True, resolution=(1 / PW, 1 / PW),
                     metadata={"axes": "ZCYX", "spacing": 0.7, "unit": "micron"})
    marks = pd.DataFrame({"image": "src.tif", "x": [30.5, 55.5, 6.5], "y": [30.5, 30.5, 60.5],
                          "slice": pd.array([5, pd.NA, 6], dtype="Int64"), "channel": 2, "source": "user", "confidence": 1.0})
    cfg = load_config("tetrahymena_eb_40x")
    for calib in ({}, {"pixel_um": 0.1613, "z_um": 0.9}):
        out = []
        for engine in ("python", "fiji"):  # what each engine is given, both measured in Python
            d = tmp_path / f"{engine}{len(calib)}"
            run = measured_copy(cfg, engine, src, d / "in" / "a_set1.tif", marks, **calib)
            run_measure(run, d / "in", d / "out", engine="python")
            out.append([(d / "out" / f).read_text() for f in ("a.csv", "Log.txt")])
        assert run is cfg and out[0] == out[1] and "/ 3 " in out[0][1]
        assert (tmp_path / f"python{len(calib)}/in/a_set1.tif").stat().st_size < 0.4 * (d / "in" / "a_set1.tif").stat().st_size


def test_line_profile_is_imagejs_point_by_point():
    """The profile, worked out for all points at once, is exactly what ImageJ's loop over single points gives."""
    import math

    def profile(img, x1, y1, x2, y2, width):
        w = ij.jround(width)
        px, py = ij._spline_points(x1, y1, x2, y2)
        if w <= 1:
            return np.array([ij._interp(img, float(x), float(y)) for x, y in zip(px, py)])
        cols = np.zeros((w, len(px)), np.float32)
        xb, yb = float(px[0] - (px[1] - px[0])), float(py[0] - (py[1] - py[0]))
        for i in range(len(px)):
            xa, ya, xb, yb = xb, yb, float(px[i]), float(py[i])
            dx, dy = xb - xa, ya - yb
            length = float(np.float32(math.sqrt(dx * dx + dy * dy)))
            dx, dy = dx / length, dy / length
            x, y = xb - dy * (w - 1) / 2.0, yb - dx * (w - 1) / 2.0
            for j in range(w):
                cols[j, i] = ij._interp(img, x, y)
                x, y = x + dy, y + dx
        return sum(c.astype(float) for c in cols) / w

    rng = np.random.default_rng(2)
    img = rng.integers(0, 4096, (40, 50)).astype(np.uint16)
    for k in range(120):
        x, y = rng.uniform(-3, 52), rng.uniform(-3, 42)
        if k % 3 == 0:
            x, y = round(x * 2) / 2, round(y * 2) / 2
        a, length = np.pi / 4 * rng.integers(8), rng.uniform(4, 40)
        line = (x, y, x + length * np.cos(a), y + length * np.sin(a), rng.choice([1, 2, 5.9, 11.7]))
        assert np.array_equal(ij.line_profile(img, *line), profile(img, *line)), line


def test_engine_choice(monkeypatch):
    monkeypatch.delenv("FIJI_EXE", raising=False)
    cfg = load_config("tetrahymena_eb_40x")
    assert cfg["fijidtacc"]["engine"] == "python"
    assert engine_for(cfg) == ("python", "")
    assert engine_for(cfg, "fiji")[0] == "fiji"
    assert engine_for(cfg, keep_images=True, fiji_exe="/x/ImageJ")[0] == "fiji"  # EB stacks come from Fiji
    assert engine_for(cfg, keep_images=True)[0] == "python"
    with pytest.raises(ValueError):
        engine_for(cfg, "matlab")


def test_box_cut_by_image_edge_keeps_its_centre_on_the_eb():
    """makeSquare + Duplicate past the left/top edge: the box starts at 0, so DTA starts at the HIP
    (half the box + how far it ran past the edge), not at the cut box's middle. Uncut boxes: middle."""
    import numpy as np

    from ebmn.fijidtacc import Engine

    eng = Engine(None, 0.1705)  # 8.5 um box -> 50 px
    plane = np.zeros((200, 300), np.uint16)
    inside = eng.box(plane, 100.5, 100.5)
    assert inside.img.shape == (50, 50) and inside.mid == (25, 25)
    left = eng.box(plane, 10.5, 100.5)  # x0 = -14: box is 36 px wide, the HIP is at 25 - 14 = 11
    assert left.img.shape == (50, 36) and left.mid == (11, 25)
    right = eng.box(plane, 290.5, 190.5)  # cut on the right and bottom: centre stays 25 from the left/top
    assert right.img.shape == (35, 35) and right.mid == (25, 25)


# ---------------------------------------------------- where saturated pixels are looked for (box / selection)
def _measured(data, **fijidtacc_settings):
    img = fijidtacc.ImageData("a", data, PW, PW, 1.0, pd.DataFrame({"x": [40.5], "y": [40.5], "slice": [5]}))
    return fijidtacc.measure_image(img, {"fijidtacc": fijidtacc_settings})[0]


def test_saturated_pixel_beside_the_eb_counts_in_the_box_but_not_in_the_selection():
    data = blob_stack([(4, 40, 40)])
    data[4, 50, 62] = 4095  # in the 58 px box, away from the EB and from the 8 lines
    box, sel = _measured(data), _measured(data, saturation_check="selection")
    assert box["Quality"] == "S" and sel["Quality"] == "G"
    assert _measured(data, saturation_check="box")["Quality"] == "S"
    # only the call changes: every number is the same, and the table says which check was used
    assert sel["Saturation check"] == "selection" and "Saturation check" not in box
    skip = {"Quality", "Saturation check"}
    assert ({k: v for k, v in sel.items() if k not in skip and k[0] != "_"}
            == {k: v for k, v in box.items() if k not in skip and k[0] != "_"})


def test_saturated_pixel_in_the_eb_counts_either_way():
    data = np.minimum(blob_stack([(4, 40, 40)], peak=5000), 4095)
    assert _measured(data)["Quality"] == "S"
    assert _measured(data, saturation_check="selection")["Quality"] == "S"


def test_pixels_above_the_limit_are_holes_in_the_selection_but_still_count():
    """ImageJ's threshold stops at the saturation value, so a brighter pixel is a hole in the EB's selection."""
    eng = fijidtacc.Engine({"fijidtacc": {"saturation_check": "selection"}}, PW)
    img = np.full((9, 9), 100, np.uint16)
    img[2:7, 2:7] = 2000
    img[4, 4] = 5000
    mask = (img >= 1000) & (img <= 4095)
    box = fijidtacc.Box(img, 0, 0, sel=fijidtacc.Selection(ij.Region(mask, 1.0)))
    assert not mask[4, 4] and eng.is_saturated(box)
    img[4, 4], img[0, 0] = 2000, 5000
    assert not eng.is_saturated(box)
    assert eng.is_saturated(fijidtacc.Box(img, 0, 0))  # no selection to look in: the whole box


def test_saturation_check_must_be_box_or_selection():
    with pytest.raises(ValueError, match="saturation_check"):
        fijidtacc.Engine({"fijidtacc": {"saturation_check": "eb"}}, PW)


def test_measure_command_can_check_saturation_in_the_selection(tmp_path):
    from ebmn.cli import main
    from ebmn.io import read_fijidtacc_table

    data = blob_stack([(4, 40, 40)])
    data[4, 50, 62] = 4095
    src = tmp_path / "src.tif"
    tifffile.imwrite(src, np.stack([data, data], axis=1), imagej=True, resolution=(1 / PW, 1 / PW),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    marks = pd.DataFrame({"image": "src.tif", "x": [40.5], "y": [40.5], "slice": [5], "channel": 2,
                          "source": "user", "confidence": np.nan})
    overlay.write_premarked(src, tmp_path / "in" / "a_set1.tif", marks, 2)
    got = {}
    for name, extra in (("default", []), ("box", ["--saturation", "box"]), ("selection", ["--saturation", "selection"])):
        assert not main(["measure", str(tmp_path / "in"), str(tmp_path / name), "--engine", "python", *extra])
        got[name] = (tmp_path / name / "a.csv")
    assert got["default"].read_bytes() == got["box"].read_bytes()
    assert list(read_fijidtacc_table(got["box"])["Quality"]) == ["S"]
    t = read_fijidtacc_table(got["selection"])
    assert list(t["Quality"]) == ["G"] and list(t["Saturation check"]) == ["selection"]
