from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ebmn import io

DATA = Path(__file__).parent / "data"


def test_testmake_csv_reads_as_points():
    pts = io.read_points(DATA / "TestMake.csv")
    assert list(pts.columns[:7]) == io.POINT_COLUMNS
    assert len(pts) == 3
    assert pts["slice"].tolist() == [10, 10, 10]
    assert (pts["source"] == "cnn").all()


def test_cnn_csv_without_slice_has_empty_slice():
    df = pd.DataFrame({"image_filename": ["a.tif"], "center_x": [30.0], "center_y": [40.0],
                       "confidence_score": [0.9], "patch_x_start": [5], "patch_y_start": [15]})
    pts = io.from_detection_csv(df)
    assert pts["slice"].isna().all()
    assert pts.loc[0, "patch_x_start"] == 5


def test_zero_based_slices_are_shifted():
    df = pd.DataFrame({"image_filename": ["a.tif"], "center_x": [1.0], "center_y": [1.0],
                       "slice_index": [0], "channel_index": [0]})
    pts = io.from_detection_csv(df, slice_base=0)
    assert pts.loc[0, "slice"] == 1 and pts.loc[0, "channel"] == 1


def test_roundtrip(tmp_path):
    pts = io.read_points(DATA / "TestMake.csv")
    io.write_points(pts, tmp_path / "p.csv")
    again = io.read_points(tmp_path / "p.csv")
    pd.testing.assert_frame_equal(pts, again, check_dtype=False)


def test_validate_rejects_bad_source():
    df = io.empty_points()
    df.loc[0] = ["a.tif", 1.0, 1.0, 1, 1, "magic", 1.0]
    with pytest.raises(ValueError):
        io.validate_points(df)


def _fijidtacc_table(path, double_header):
    rows = [
        {"Label": "img1", "Mark": 1, "Quality": "G", "Area": 3.25, "circularity": 0.9, "Center X": 10,
         "Center Y": 12, "Slice": 4, "User X": 9, "User Y": 11, "User Slice": 5},
        {"Label": "img1", "Mark": 2, "Quality": "B", "Area": 1.5, "circularity": 0.4, "Center X": 30,
         "Center Y": 32, "Slice": 6, "User X": 29, "User Y": 31, "User Slice": 6},
    ]
    df = pd.DataFrame(rows)
    if double_header:
        df = pd.concat([pd.DataFrame([{c: c for c in df.columns}]), df], ignore_index=True)
    df.to_csv(path, index=False)


@pytest.mark.parametrize("double_header", [True, False])
def test_fijidtacc_results(tmp_path, double_header):
    p = tmp_path / "img1.csv"
    _fijidtacc_table(p, double_header)
    pts = io.read_points(p)
    assert len(pts) == 2
    assert pts["area_um2"].tolist() == [3.25, 1.5]
    assert pts["quality"].tolist() == ["G", "B"]
    assert (pts["source"] == "dta").all()


def test_fill_brightest_slice():
    stack = np.zeros((5, 20, 20), np.uint16)
    stack[3, 8:12, 8:12] = 1000
    pts = io.from_detection_csv(pd.DataFrame({"image_filename": ["a.tif"], "center_x": [10.0], "center_y": [10.0]}))
    out = io.fill_brightest_slice(pts, stack)
    assert out.loc[0, "slice"] == 4  # 1-based


def test_overlay_csv_layout(tmp_path):
    pts = io.read_points(DATA / "TestMake.csv")
    io.to_overlay_csv(pts, tmp_path / "o.csv")
    cols = pd.read_csv(tmp_path / "o.csv").columns.tolist()
    assert {"image_filename", "center_x", "center_y", "confidence_score"} <= set(cols)
