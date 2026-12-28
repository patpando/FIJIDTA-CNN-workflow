import numpy as np
import pandas as pd
import pytest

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


def _mark_as(src, dst, xyz, how):
    """``src`` with marks at ``xyz``, their slice stored one of the ways Fiji does it (2 channels)."""
    import roifile
    import tifffile

    data, _ = overlay.read_stack(src)
    n = data.shape[1]
    rois = []
    for group in ([xyz] if how == "one ROI" else [[m] for m in xyz]):
        roi = roifile.ImagejRoi.frompoints([[x, y] for x, y, _ in group])
        roi.roitype = roifile.ROI_TYPE.POINT
        places = [(z - 1) * n + 2 for _, _, z in group]
        if how in ("counter", "one ROI"):
            roi.counters = np.zeros(len(group), np.uint8)
            roi.counter_positions = np.array(places, np.uint32)
        elif how == "position":
            roi.position = places[0]
        if how == "one ROI":  # the slice shown when it was saved, not that of every point
            roi.c_position, roi.z_position, roi.t_position = 2, xyz[0][2], 1
        rois.append(roi.tobytes())
    tifffile.imwrite(dst, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron", "Overlays": rois})
    return dst


@pytest.mark.parametrize("how", ["counter", "position", "one ROI"])
def test_slice_is_found_wherever_fiji_stores_it(marked_stack, tmp_path, how):
    """The z position can be 0 and the slice only in the counters (Patrick's 40x stacks): never lost."""
    pts = overlay.read_points(_mark_as(marked_stack, tmp_path / "m.tif", [(20.5, 30.5, 3), (60.5, 15.5, 5)], how))
    assert pts["slice"].tolist() == [3, 5] and pts["channel"].tolist() == [2, 2]
    assert pts[["x", "y"]].values.tolist() == [[20.5, 30.5], [60.5, 15.5]]


def test_mark_without_any_slice_starts_at_the_brightest(marked_stack, tmp_path):
    from ebmn import fijidtacc

    p = _mark_as(marked_stack, tmp_path / "m.tif", [(20.5, 30.5, 3), (60.5, 15.5, 5)], "nothing")
    assert overlay.read_points(p)["slice"].isna().all()
    assert fijidtacc.load_image(p, 2).marks["slice"].tolist() == [2, 4]
