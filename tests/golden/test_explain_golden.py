"""The 'how it was measured' pictures redraw FIJIDTAcc's selection from its own threshold, slice and
centre. On the golden stacks that must give FIJIDTAcc's area: exactly without Watershed, closely with it.
Needs only the golden images (scripts/fetch_golden_data.py), not Fiji."""

from __future__ import annotations

from pathlib import Path

import pytest

from ebmn import explain, stack
from ebmn.io import read_fijidtacc_table

CASE = Path(__file__).parent / "cases" / "lee_lab_40x"


def test_redrawn_outlines_give_fijidtacc_areas():
    exp = read_fijidtacc_table(CASE / "expected.csv")
    checked = 0
    for label, rows in exp.groupby("Label"):
        f = CASE / "images" / f"{label}.tif"
        if not f.exists():
            pytest.skip("images not fetched: run scripts/fetch_golden_data.py")
        info = stack.stack_info(f)
        dapi = stack.read_dapi(f, 2)
        for _, r in rows.iterrows():
            v = explain.eb_view(dapi, r, info.pixel_um, z_um=info.z_um)
            area = v.mask.sum() * info.pixel_um ** 2
            if int(r["watershed"]) == 0:
                assert v.exact, (label, r["Mark"], area, r["Area"])
            elif r["Quality"] == "G":  # bad EBs can have odd Watershed splits: only drawn, not compared
                assert abs(area - r["Area"]) <= 0.15 * r["Area"] + 0.05, (label, r["Mark"], area, r["Area"])
            assert v.mask.any()
            checked += 1
    assert checked == len(exp)
