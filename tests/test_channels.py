"""Channel roles, default colors and autofluorescence subtraction (ebmn.channels)."""
import numpy as np

from ebmn.channels import default_colors, is_autofluorescence, is_transmitted, plan_subtraction, subtract


def test_roles():
    assert is_transmitted("DIC") and is_transmitted("brightfield") and not is_transmitted("DAPI")
    assert is_autofluorescence("autofluorescence") and not is_autofluorescence("GFP")


def test_default_colors_are_colorblind_friendly():
    cols = default_colors(4, 2, {1: "DIC"}, ["gray", "green", "red", "blue"])
    assert cols == {1: "gray", 2: "cyan", 3: "red", 4: "magenta"}
    assert default_colors(3, 3, {}, [None, None, None]) == {1: "magenta", 2: "yellow", 3: "cyan"}


def test_subtraction_recovers_the_stain():
    rng = np.random.default_rng(0)
    auto = rng.uniform(100, 1000, (60, 60))
    stain = np.zeros((60, 60))
    stain[20:24, 30:34] = 3000
    signal = 50 + 0.6 * (auto - np.percentile(auto, 1)) + stain + rng.normal(0, 5, (60, 60))
    k, bg = plan_subtraction(signal, auto)
    assert abs(k - 0.6) < 0.05
    out = subtract(signal, auto, k, bg)
    assert out.min() >= 0 and out[20:24, 30:34].mean() > 2900
    assert np.median(out) < 80  # autofluorescence gone, background left


def _field(glow_3=0.5, seed=0, auto_glow=300.0):
    """Two cells on a mostly empty slide: DAPI (MACs), channel 3 (glow + a small stain), channel 4 (glow + MACs)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:400, :500]
    cells, macs, stain = np.zeros((400, 500)), np.zeros((400, 500)), np.zeros((400, 500))
    for y, x in ((130, 150), (270, 340)):
        cells += np.hypot((yy - y) / 50, (xx - x) / 80) <= 1
        macs += np.hypot(yy - y, xx - x) <= 18
        stain += np.hypot(yy - y - 30, xx - x) <= 4
    noise = lambda: rng.normal(0, 25, cells.shape)  # noqa: E731
    dapi = 50 + 1500 * macs + noise()
    third = 100 + glow_3 * auto_glow * cells + 2000 * stain + noise()
    fourth = 250 + auto_glow * cells + 0.2 * 1500 * macs + noise()
    return dapi, third, fourth, (cells > 0) & (macs == 0) & (stain == 0), cells == 0, stain > 0


def test_factor_comes_from_the_cells_not_the_empty_slide():
    dapi, third, fourth, cell, slide, stain = _field()
    k, bg = plan_subtraction(third, fourth, dapi)
    assert abs(k - 0.5) < 0.02 and abs(bg - 250) < 5
    out = subtract(third, fourth, k, bg)
    assert abs(np.median(out[cell]) - np.median(out[slide])) < 5  # the glow is gone, the slide keeps its level
    assert np.median(out[stain]) > 1900  # and the stain stays
    # a channel without glow is left alone
    assert plan_subtraction(100 + np.random.default_rng(1).normal(0, 25, third.shape), fourth, dapi)[0] < 0.02


def test_factor_without_glow_or_empty_slide():
    dapi, third, fourth, *_ = _field(auto_glow=0)
    k, bg = plan_subtraction(third, np.full_like(fourth, 200.0), dapi)  # a blank channel takes nothing away
    assert k == 0
    _, third, fourth, *_ = _field()
    k, _ = plan_subtraction(third[100:160, 100:200], fourth[100:160, 100:200])  # only cell in view: still a number
    assert np.isfinite(k) and k >= 0
