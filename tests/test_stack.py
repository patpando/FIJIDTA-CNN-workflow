"""DAPI-only reading, lazy reading and OME-Zarr conversion."""

import numpy as np
import pytest
import tifffile

from ebmn import stack
from ebmn.preprocess import dapi_stack, load_dapi_2d


def test_read_dapi_matches_full_read(marked_stack):
    full = tifffile.imread(marked_stack)
    for c in (1, 2):
        assert np.array_equal(stack.read_dapi(marked_stack, c), dapi_stack(full, c))


def test_lazy_dapi_reads_the_same_planes(marked_stack):
    pytest.importorskip("dask")
    lazy = stack.lazy_dapi(marked_stack, 2)
    assert lazy.shape == (5, 64, 80)
    assert np.array_equal(np.asarray(lazy), stack.read_dapi(marked_stack, 2))


def test_channel_out_of_range(marked_stack):
    with pytest.raises(ValueError, match="2 channel"):
        stack.read_dapi(marked_stack, 3)


def test_stack_info_without_pixels(marked_stack):
    info = stack.stack_info(marked_stack)
    assert info.shape == (5, 2, 64, 80)
    assert info.pixel_um == pytest.approx(0.17)


def test_load_dapi_2d_unchanged_for_plain_arrays(tmp_path):
    """Non-ImageJ layouts still go through the notebook's channel-axis guess."""
    a = np.random.default_rng(0).integers(0, 4000, (6, 40, 50, 3), dtype=np.uint16)  # Z, Y, X, C
    tifffile.imwrite(tmp_path / "zyxc.tif", a)
    img, _ = load_dapi_2d(str(tmp_path / "zyxc.tif"), 2, "max", scaling="percentile")
    from ebmn.preprocess import dapi_2d

    assert np.array_equal(img, dapi_2d(dapi_stack(a, 2), "max", scaling="percentile")[0])


def test_ome_zarr_round_trip(marked_stack, tmp_path):
    pytest.importorskip("zarr")
    z = stack.to_ome_zarr(marked_stack, tmp_path / "s.ome.zarr", chunk_yx=32)
    assert stack.is_zarr(z)
    data, info = stack.read_stack(z)
    ref, rinfo = stack.read_stack(marked_stack)
    assert np.array_equal(data, ref)
    assert info["pixel_um"] == pytest.approx(rinfo["pixel_um"])
    assert info["z_um"] == pytest.approx(rinfo["z_um"])
    assert np.array_equal(stack.read_dapi(z, 2), stack.read_dapi(marked_stack, 2))
    assert np.array_equal(np.asarray(stack.lazy_dapi(z, 2)[1]), ref[1, 1])
    marks = stack.read_marks(z)  # the Fiji point overlay survives the conversion
    assert marks[["x", "y", "slice", "channel"]].values.tolist() == \
        stack.read_marks(marked_stack)[["x", "y", "slice", "channel"]].values.tolist()


def test_list_images_skips_workspaces(tmp_path, marked_stack):
    (tmp_path / "sub").mkdir()
    tifffile.imwrite(tmp_path / "sub" / "b.tif", np.zeros((4, 4), np.uint16))
    (tmp_path / "ebmn_output").mkdir()
    (tmp_path / "ebmn_output" / "ebmn_workspace.yaml").write_text("{}")
    tifffile.imwrite(tmp_path / "ebmn_output" / "c.tif", np.zeros((4, 4), np.uint16))
    names = [p.name for p in stack.list_images(tmp_path)]
    assert "b.tif" in names and "c.tif" not in names and "marked.tif" in names
    assert "b.tif" not in [p.name for p in stack.list_images(tmp_path, recursive=False)]
