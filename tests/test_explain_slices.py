"""Slice search and 3D blocks in the per-EB animation (ebmn.explain)."""
import numpy as np
import pandas as pd

from ebmn.explain import eb_view, slice_table, slices_frames, stack3d_frames


def _stack():
    zz, yy, xx = np.mgrid[:9, :80, :80]
    return (100 + 3000 * np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / 30 - (zz - 4) ** 2 / 4)).astype(np.uint16)


def _row(**extra):
    return pd.Series({"Mark": 1, "Quality": "G", "Area": 3.0, "Mean": 2000.0, "EB Threshold": 1200.0,
                      "watershed": 0, "Center X": 40.5, "Center Y": 40.5, "Slice": 5, "User X": 41.0,
                      "User Y": 40.0, "User Slice": 5, "1st Radius um": 0.9, **extra})


def test_slice_table_uses_fijidtaccs_own_columns():
    dapi = _stack()
    per = {}
    for z in range(1, 10):
        per.update({f"Area{z}": 1.0 + z, f"Intensity{z}": 100.0 * z, f"Quality{z}": "G",
                    f"x{z}": 40.5, f"y{z}": 40.5})
    v = eb_view(dapi, _row(**per), 0.17, z_um=1.0)
    tab = slice_table(dapi, v)
    assert [t["slice"] for t in tab] == list(range(1, 10))
    assert all(t["exact"] for t in tab) and tab[4]["area"] == 6.0 and tab[4]["mean"] == 500.0


def test_older_table_is_redone_and_frames_draw():
    dapi = _stack()
    v = eb_view(dapi, _row(), 0.17, z_um=1.0)
    tab = slice_table(dapi, v)
    assert not any(t["exact"] for t in tab)
    assert tab[4]["hip"] == (40.5, 40.5)  # brightest pixel inside the first circle
    assert max(tab, key=lambda t: t["mean"])["slice"] == 5
    frames = slices_frames(dapi, v) + stack3d_frames(dapi, v, z_um=1.0, turns=2)
    assert len(frames) >= len(tab) + 1 + 3 + 2 * len(tab) + 6 + 2 and len({f.size for f in frames}) == 1


def test_preview_picks_a_good_eb_not_just_the_first_mark():
    from ebmn.explain import preview_pick

    zz, yy, xx = np.mgrid[:9, :160, :160]
    blob = 3000 * np.exp(-((xx - 110) ** 2 + (yy - 110) ** 2) / 30 - (zz - 4) ** 2 / 4)
    big = 3000 * np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / 2000)  # a nucleus far bigger than the EB box
    dapi = (100 + blob + big).astype(np.uint16)
    marks = pd.DataFrame({"x": [55.0, 110.0], "y": [55.0, 110.0], "slice": [5, 5]})
    row = preview_pick(dapi, marks, 0.17, z_um=1.0)
    assert row["Mark"] == 2 and abs(row["Center X"] - 110.5) <= 1
    assert preview_pick(dapi, marks.iloc[[0]], 0.17, z_um=1.0)["Mark"] == 1  # nothing good: best one still shown
