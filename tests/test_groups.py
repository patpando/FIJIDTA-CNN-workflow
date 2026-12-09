"""Groups of images and groups of groups (strains, working sets)."""

import math

import pandas as pd
import pytest

from ebmn.groups import Groups, compare


def test_nested_groups(tmp_path):
    g = Groups(tmp_path)
    g.assign("WT/rep 1", ["a.tif", "b.tif"])
    g.assign(" WT / rep 2 ", ["c.tif"])
    g.assign("WT", ["a.tif"])  # also directly in the parent: counted once
    assert g.paths == ["WT", "WT/rep 1", "WT/rep 2"]
    assert g.images("WT") == ["a.tif", "b.tif", "c.tif"]
    assert g.images("WT", nested=False) == ["a.tif"]
    assert g.children(None) == ["WT"] and g.children("WT") == ["WT/rep 1", "WT/rep 2"]
    assert g.groups_of("a.tif") == ["WT", "WT/rep 1"]
    g.hold("WT/rep 1")
    g.rename("WT", "Strains/WT")
    g2 = Groups(tmp_path)  # saved in groups.yaml
    assert g2.paths == ["Strains", "Strains/WT", "Strains/WT/rep 1", "Strains/WT/rep 2"]
    assert g2.held == ["Strains/WT/rep 1"]
    with pytest.raises(ValueError):
        g2.rename("Strains", "Strains/WT/x")
    g2.unassign("Strains/WT/rep 1", ["b.tif"])
    assert g2.images("Strains") == ["a.tif", "c.tif"]
    g2.remove("Strains/WT")
    assert g2.paths == ["Strains"] and g2.held == []
    with pytest.raises(ValueError):
        g2.add("A//B")


def test_compare():
    g = Groups.__new__(Groups)
    g.file = None
    g.members = {"WT": ["a", "b"], "KO": ["c"], "Empty": []}
    g.held = []
    r = pd.DataFrame({"image_id": ["a", "a", "b", "c", "c", "c"], "data": "raw",
                      "Quality": ["G", "B", "G", "G", "G", "S"], "Area": [1.0, 9.0, 3.0, 5.0, 7.0, 9.0]})
    s, ebs = compare(r, g, ["WT", "KO", "Empty"])
    s = s.set_index("group")
    assert s.loc["WT", "mean_Area"] == 2.0 and s.loc["WT", "pct_good"] == pytest.approx(200 / 3)
    assert s.loc["KO", "good"] == 2 and s.loc["KO", "saturated"] == 1 and s.loc["KO", "EBs_per_image"] == 3
    assert 0 < s.loc["KO", "p_vs_first"] <= 1 and math.isnan(s.loc["WT", "p_vs_first"])
    assert s.loc["Empty", "images"] == 0 and math.isnan(s.loc["Empty", "mean_Area"])
    assert len(ebs) == 4 and set(ebs["group"]) == {"WT", "KO"}
    s_all, _ = compare(r, g, ["WT"], good_only=False)
    assert s_all.loc[0, "mean_Area"] == pytest.approx(13 / 3)
