import numpy as np
import pandas as pd

from ebmn.io import read_fijidtacc_table
from ebmn.ui import convert

EXPECTED = "tests/golden/cases/lee_lab_40x/expected.csv"


def test_points_layer_roundtrip():
    pts = convert.layer_to_points(np.array([[1.0, 29.0, 19.5]]), "a.tif", 2)
    assert pts.loc[0, "x"] == 20.0 and pts.loc[0, "y"] == 29.5 and pts.loc[0, "slice"] == 2
    back = convert.points_to_layer(pts)
    assert np.allclose(back, [[1.0, 29.0, 19.5]])


def test_results_layer_from_real_table():
    table = read_fijidtacc_table(EXPECTED)
    data, features, colors, sizes = convert.results_layer(table, pixel_um=0.1705)
    assert data.shape == (23, 3)
    assert colors.count(convert.QUALITY_COLORS["G"]) == 21
    # circle with the measured area: 9.123 um^2 -> diameter 3.41 um -> 20 px
    i = int(np.argmax(features["area_um2"].where(features["quality"] == "G")))
    assert abs(sizes[i] - 2 * np.sqrt(9.21 / np.pi) / 0.1705) < 0.1


def test_summary_matches_fijidtacc_log():
    s = convert.summary(read_fijidtacc_table(EXPECTED))
    assert s.startswith("21 / 23 good")
    assert "mean area 5.0126" in s  # DTA angle exactly PI / 4 (5.0431 with the published macro's 0.785)
    assert "mean intensity 1141.337" in s
