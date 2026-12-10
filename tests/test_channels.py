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
