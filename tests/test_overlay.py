import numpy as np
import pandas as pd

from ebmn import overlay


def test_roundtrip_points_and_pixels(marked_stack, tmp_path):
    pts = overlay.read_points(marked_stack)
    assert pts[["x", "y"]].values.tolist() == [[20.5, 30.5], [60.5, 15.5]]
    assert pts["slice"].tolist() == [2, 4]
    assert pts["channel"].tolist() == [2, 2]

    data, info = overlay.read_stack(marked_stack)
    assert data.shape == (5, 2, 64, 80)
    assert abs(info["pixel_um"] - 0.17) < 1e-6
    assert info["z_um"] == 1.0

    again = tmp_path / "again.tif"
    overlay.write_premarked(marked_stack, again, pts, channel=2)
    data2, _ = overlay.read_stack(again)
    assert np.array_equal(data, data2)
    pd.testing.assert_frame_equal(overlay.read_points(again).drop(columns="image"), pts.drop(columns="image"))


def test_missing_slice_goes_to_brightest(marked_stack, tmp_path):
    pts = overlay.read_points(marked_stack)
    pts["slice"] = pd.array([pd.NA, pd.NA], dtype="Int64")
    out = tmp_path / "filled.tif"
    overlay.write_premarked(marked_stack, out, pts, channel=2)
    assert overlay.read_points(out)["slice"].tolist() == [2, 4]


def test_roi_position_matches_fiji_layout():
    import roifile

    roi = roifile.ImagejRoi.frombytes(overlay.point_roi(451.75, 227.33, z=13, c=2, n_channels=4, index=1))
    assert roi.roitype == roifile.ROI_TYPE.POINT
    assert (roi.c_position, roi.z_position, roi.t_position) == (2, 13, 1)
    assert roi.counter_positions.tolist() == [50]  # same as Fiji wrote for this mark
