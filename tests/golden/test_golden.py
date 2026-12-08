"""Golden test for FIJIDTAcc. See README.md in this folder."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from ebmn import overlay
from ebmn.config import load_config
from ebmn.fiji_bridge import run_fijidtacc
from ebmn.io import read_fijidtacc_table

CASES = sorted(p for p in (Path(__file__).parent / "cases").glob("*") if (p / "case.yaml").exists())
NUMERIC = ["Area", "Mean", "EB Threshold", "watershed", "circularity", "Center X", "Center Y", "Slice"]
# Fiji tables show and save 3 decimals, so compare to within that precision.
ATOL = 1e-3


@pytest.mark.skipif(not os.environ.get("FIJI_EXE"), reason="FIJI_EXE not set")
@pytest.mark.parametrize("via_ui", [False, True], ids=["fiji_marks", "ebmn_marks"])
@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_fijidtacc_matches_golden(case: Path, via_ui: bool, tmp_path: Path):
    """fiji_marks: images as marked in Fiji. ebmn_marks: marks re-saved by ebmn.overlay, the way
    the napari UI saves them, so the UI's premarked TIFFs must measure exactly the same."""
    spec = yaml.safe_load((case / "case.yaml").read_text())
    if not (case / "expected.csv").exists():
        pytest.skip("no expected.csv yet (see README: make it with a normal dialog run in Fiji)")
    missing = [i["name"] for i in spec["images"] if not (case / "images" / i["name"]).exists()]
    if missing:
        pytest.skip(f"images not fetched: run scripts/fetch_golden_data.py ({missing})")

    cfg = load_config(spec.get("config", "tetrahymena_eb_40x"))
    cfg.setdefault("fijidtacc", {}).update(spec.get("fijidtacc") or {})

    img_dir = case / "images"
    if via_ui:
        img_dir = tmp_path / "images"
        for i in spec["images"]:
            src = case / "images" / i["name"]
            overlay.write_premarked(src, img_dir / i["name"], overlay.read_points(src), cfg["image"]["dapi_channel"])
    out = tmp_path / "out"
    r = run_fijidtacc(cfg, img_dir, out)
    tables = sorted(out.glob("*.csv"))
    assert tables, f"FIJIDTAcc wrote no results table.\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"

    got = read_fijidtacc_table(tables[0]).set_index(["Label", "Mark"]).sort_index()
    exp = read_fijidtacc_table(case / "expected.csv").set_index(["Label", "Mark"]).sort_index()
    assert list(got.index) == list(exp.index), "different EBs measured"
    assert (got["Quality"].astype(str) == exp["Quality"].astype(str)).all(), "quality calls changed"
    for col in NUMERIC:
        if col in exp:
            np.testing.assert_allclose(got[col].astype(float), exp[col].astype(float), rtol=0, atol=ATOL, err_msg=col)
