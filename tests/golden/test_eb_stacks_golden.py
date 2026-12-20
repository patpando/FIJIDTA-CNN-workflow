"""The saved EB stacks (ebmn.eb_stacks) hold FIJIDTAcc's own selection: on the golden stacks every saved mask
has the area in the golden table (with and without Watershed), and the crops are the stack's own pixels.
Needs only the golden images (scripts/fetch_golden_data.py), not Fiji."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ebmn import eb_stacks, explain, stack
from ebmn.config import load_config
from ebmn.io import read_fijidtacc_table

CASE = Path(__file__).parent / "cases" / "lee_lab_40x"


def test_saved_masks_have_the_golden_areas(tmp_path):
    exp = read_fijidtacc_table(CASE / "expected.csv")
    cfg = load_config("tetrahymena_eb_40x")
    checked = 0
    for label, rows in exp.groupby("Label"):
        f = CASE / "images" / f"{label}.tif"
        if not f.exists():
            pytest.skip("images not fetched: run scripts/fetch_golden_data.py")
        saved = eb_stacks.Saved.of(eb_stacks.save(f, rows, tmp_path / label, cfg, 2))
        assert saved.index["mask_exact"].all(), saved.index[["Mark", "Area", "mask_area_um2"]]
        dapi = stack.read_dapi(f, 2)
        px = stack.stack_info(f).pixel_um
        for _, r in rows.iterrows():
            crop = saved.crop(r)
            assert abs(crop.mask.sum() * px * px - float(r["Area"])) <= 1.01 * px * px
            z, cx, cy = int(r["Slice"]) - 1, int(r["Center X"]), int(r["Center Y"])
            assert np.array_equal(crop.box(2, z, cx, cy, 25), explain._box_at(dapi[z], cx, cy, 25))
            checked += 1
    assert checked == len(exp)
