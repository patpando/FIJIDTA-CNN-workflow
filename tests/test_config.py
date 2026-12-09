"""Settings are built from body type + objective + microscope."""

import pytest

from ebmn.config import choices, compose, load_config, presets


def test_presets_keep_their_values():
    eb = load_config("tetrahymena_eb_40x")
    assert eb["fijidtacc"]["box_um"] == 8.5 and eb["fijidtacc"]["saturated_value"] == 4095
    assert eb["image"]["dapi_channel"] == 2 and eb["object"] == "EB"
    assert eb["detect"]["weights"].endswith("combined2.pth")
    mn = load_config("human_mn_63x")
    assert mn["image"]["dapi_channel"] == 1 and mn["fijidtacc"]["saturated_value"] == 65535
    assert set(presets()) >= {"tetrahymena_eb_40x", "human_mn_63x"}


def test_parts_are_independent():
    a = compose("eb", "63x", "confocal")
    b = load_config("mn/40x/widefield")
    assert a["object"] == "EB" and a["psf"]["na"] == 1.4 and a["psf"]["model"] == "confocal"
    assert b["object"] == "MN" and b["psf"]["na"] == 1.3 and b["psf"]["model"] == "widefield"
    # body sizes are in microns: the objective does not change them
    assert a["fijidtacc"]["box_um"] == compose("eb", "40x", "confocal")["fijidtacc"]["box_um"]
    assert set(choices("body")) >= {"eb", "mn", "other"}
    assert set(choices("microscope")) == {"widefield", "confocal"}


def test_unknown_part():
    with pytest.raises(FileNotFoundError, match="choose from"):
        compose("eb", "100x", "widefield")
