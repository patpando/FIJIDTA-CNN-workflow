"""Warnings about a selection: two bodies in one, one EB measured twice, only one slice passed (made-up stacks)."""

import numpy as np
import pandas as pd
import tifffile

from ebmn.review import Review, check_selections, check_text, overlap, passed_slices, selection_check, two_bodies
from ebmn.workspace import Workspace

PX = 0.17


def stack(*spots, shape=(9, 120, 120), noise=5):
    """DAPI with round spots (x, y, height, sigma), brightest on slice 5."""
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    d = np.full(shape, 200.0)
    for x, y, h, sd in spots:
        d += h * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sd * sd) - (zz - 4) ** 2 / 8)
    return np.clip(d + np.random.default_rng(1).normal(0, noise, shape), 0, None).astype(np.uint16)


def row(dapi, x, y, thr, mark=1, passed=9, quality="G", ux=None, uy=None):
    box = dapi[4, y - 25:y + 25, x - 25:x + 25]
    r = {"Mark": mark, "Quality": quality, "Area": float((box >= thr).sum() * PX**2), "EB Threshold": thr, "watershed": 0,
         "circularity": 0.9, "Center X": x + 0.5, "Center Y": y + 0.5, "Slice": 5, "User X": (ux or x) + 0.5,
         "User Y": (uy or y) + 0.5, "User Slice": 5}
    for z in range(1, 10):
        r[f"Quality{z}"] = "G" if z <= passed else "B"
    return pd.Series(r)


def test_a_round_eb_is_quiet():
    d = stack((60, 60, 800, 4))
    c = selection_check(d, row(d, 60, 60, 500), PX)
    assert c["reasons"] == [] and check_text(c) == ""


def test_an_eb_with_a_body_beside_it_is_two_bodies():
    d = stack((56, 60, 900, 3), (66, 60, 600, 3))
    c = selection_check(d, row(d, 56, 60, 400), PX)
    assert c["reasons"] == ["two bodies"]
    assert abs(c["gap_um"] - 10 * PX) < 0.1 and "two bodies 1.7 µm apart" in check_text(c)


def test_a_long_eb_and_noise_are_not_two_bodies():
    yy, xx = np.mgrid[:50, :50]
    long = 200 + 800 * np.exp(-((xx - 25) ** 2) / 72 - ((yy - 25) ** 2) / 18)
    assert two_bodies(long, long > 500, PX) is None
    grainy_long = long + np.random.default_rng(0).normal(0, 30, long.shape)
    assert two_bodies(grainy_long, long > 500, PX) is None
    grainy = np.random.default_rng(0).normal(300, 40, (50, 50))
    assert two_bodies(grainy, (xx - 25) ** 2 + (yy - 25) ** 2 < 50, PX) is None
    assert two_bodies(np.full((50, 50), 7), np.zeros((50, 50), bool), PX) is None  # nothing selected
    assert two_bodies(np.full((50, 50), 7), long > 500, PX) is None  # flat


def test_one_slice_passed():
    d = stack((60, 60, 800, 4))
    r = row(d, 60, 60, 500, passed=1)
    assert passed_slices(r) == (1, 9)
    c = selection_check(d, r, PX)
    assert c["reasons"] == ["one slice passed"] and "only 1 of 9 slices passed" in check_text(c)
    assert selection_check(d, row(d, 60, 60, 500, passed=1, quality="B"), PX)["reasons"] == []  # already bad
    fixed = d[4, 35:85, 35:85] >= 500
    assert selection_check(d, r, PX, mask=fixed)["reasons"] == []  # the reviewer chose the slice
    plain = r[[k for k in r.index if not k[7:].isdigit()]]  # an old table without the slices
    assert passed_slices(plain) == (0, 0) and selection_check(d, plain, PX)["reasons"] == []


def test_overlap():
    a = np.ones((4, 4), bool)
    assert overlap((0, 0, a), (2, 0, a)) == 0.5 and overlap((0, 0, a), (4, 0, a)) == 0
    assert overlap((0, 0, a), (1, 1, a[:2, :2])) == 1  # the small one is all inside
    assert overlap((0, 0, a), (0, 0, ~a)) == 0


def test_one_eb_measured_twice_warns_until_one_is_bad(tmp_path):
    d = stack((40, 40, 800, 4), (85, 80, 800, 4), (100, 80, 800, 4))
    p = tmp_path / "a.tif"
    tifffile.imwrite(p, d[:, None], imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    ws = Workspace(tmp_path / "ws")
    ws.settings["dapi_channel"] = 1
    # marks 1 and 2: the same EB from two centres; 3 and 4: neighbours that do not touch
    ws.save_results(p, pd.DataFrame([row(d, 40, 40, 500, 1), row(d, 42, 41, 500, 2), row(d, 85, 80, 700, 3), row(d, 100, 80, 700, 4)]))
    t = check_selections(ws).set_index("Mark")["Selection check"]
    assert "same EB twice" in t[1] and "same EB twice" in t[2] and "twice" not in t[3] + t[4]
    Review(ws).set_eb(ws.image_id(p), 2, "quality", "B")
    t = check_selections(ws).set_index("Mark")["Selection check"]
    assert not t.str.contains("twice").any()  # counted once now
