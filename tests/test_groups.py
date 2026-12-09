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


def test_rules_from_file_names(tmp_path):
    from ebmn.groups import RULE_PRESETS, match_rule

    presets = {label.split(" (")[0]: (p, g) for label, p, g in RULE_PRESETS}
    assert match_rule("20230627_N2KO_11.tif", *presets["Strain = 2nd part of the name"]) == "N2KO"
    assert match_rule("2023__20230627_N2KO_11.tif", *presets["Strain = 2nd part of the name"]) == "N2KO"
    assert match_rule("20210424_Twi8KO_set1_pos_5.tif", *presets["Strain / set"]) == "Twi8KO/set1"
    assert match_rule("WT__img_01.tif", *presets["Subfolder"]) == "WT"
    assert match_rule("img_01.tif", *presets["Subfolder"]) is None
    assert match_rule("a_b.tif", r"(?P<strain>b)", "{strain}") == "b"
    assert match_rule("a_b.tif", r"(b)", "{2}") is None  # no such part: not grouped

    ids = [f"20210424_{s}_set{k}_pos_{i}.tif" for s in ("WT", "Twi8KO") for k in (1, 2) for i in range(3)]
    g = Groups(tmp_path)
    found = g.add_rule(r"^[^_]+_([^_]+)_(set\d+)", "{1}/{2}", ids)
    assert sorted(found) == ["Twi8KO/set1", "Twi8KO/set2", "WT/set1", "WT/set2"]
    assert len(g.images("WT")) == 6 and g.paths[:3] == ["Twi8KO", "Twi8KO/set1", "Twi8KO/set2"]
    assert g.apply_rules(ids) == 0  # already grouped
    assert g.apply_rules(["20220101_WT_set3_pos_1.tif"]) == 1  # a new image follows the saved rule
    assert Groups(tmp_path).rules == [{"pattern": r"^[^_]+_([^_]+)_(set\d+)", "group": "{1}/{2}"}]
    with pytest.raises(Exception):
        Groups.preview_rule(ids, "([", "{1}")


def test_workspace_with_several_data_folders(tmp_path):
    from ebmn.workspace import Workspace

    (tmp_path / "lib1").mkdir()
    (tmp_path / "lib2" / "sub").mkdir(parents=True)
    ws = Workspace(tmp_path / "out", data_dir=tmp_path / "lib1")
    ws.add_data_dir(tmp_path / "lib2")
    ws.add_data_dir(tmp_path / "lib2")  # once only
    assert ws.data_dirs == [(tmp_path / "lib1").resolve(), (tmp_path / "lib2").resolve()]
    assert ws.image_id(tmp_path / "lib1" / "a.tif") == "a.tif"
    assert ws.image_id(tmp_path / "lib2" / "sub" / "a.tif") == "lib2__sub__a.tif"
    from ebmn.workspace import Workspace as W

    assert W(tmp_path / "out").data_dirs == ws.data_dirs  # remembered
