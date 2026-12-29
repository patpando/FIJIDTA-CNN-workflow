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


def _eb_row(mark, x, y):
    return pd.Series({"Mark": mark, "Quality": "G", "Area": 1.0, "EB Threshold": 1200.0, "watershed": 0,
                      "Center X": x + 0.5, "Center Y": y + 0.5, "Slice": 5, "User Slice": 5, "1st Radius um": 0.9})


def test_channel_check_flags_a_signal_in_the_checked_channel(tmp_path):
    from ebmn.explain import channel_check, channel_gallery, flag_signal

    zz, yy, xx = np.mgrid[:9, :120, :120]
    spot = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 30 - (zz - 4) ** 2 / 4)  # noqa: E731
    dapi = (100 + 3000 * (spot(30, 30) + spot(90, 90))).astype(np.uint16)
    ch3 = (200 + 2000 * spot(90, 90)).astype(np.uint16)  # only EB 2 shows up in channel 3 (a mitotic MIC)
    stacks = {2: dapi, 3: ch3}
    res = pd.DataFrame([_eb_row(1, 30, 30), _eb_row(2, 90, 90)])
    chk = channel_check(stacks, res, 0.17, z_um=1.0, dapi=2)
    assert chk["Ch3 ratio"].iloc[0] < 1.2 and chk["Ch3 ratio"].iloc[1] > 3
    assert flag_signal(chk, 3).tolist() == [False, True] and not flag_signal(chk, 4).any()
    dst = channel_gallery(stacks, res, 0.17, tmp_path / "g.png", [3], {3: "pH3"}, chk, 3, z_um=1.0, dapi=2,
                          context_um=20)
    assert dst.exists()


def test_mic_check_turns_a_mitotic_micronucleus_into_a_bad_eb(tmp_path):
    from PIL import Image

    from ebmn.explain import apply_mic_check, channel_check, explain_gif, gallery, undo_mic_check

    zz, yy, xx = np.mgrid[:9, :120, :120]
    spot = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 30 - (zz - 4) ** 2 / 4)  # noqa: E731
    dapi = (100 + 3000 * (spot(30, 30) + spot(90, 90))).astype(np.uint16)
    ch3 = (200 + 2000 * spot(90, 90)).astype(np.uint16)
    res = pd.DataFrame([_eb_row(1, 30, 30), _eb_row(2, 90, 90)])
    res["Quality"] = ["G", "S"]
    chk = channel_check({2: dapi, 3: ch3}, res, 0.17, z_um=1.0, dapi=2)
    t = apply_mic_check(res, chk, 3)
    assert t["Quality"].tolist() == ["G", "B"] and t["FIJIDTAcc Quality"].tolist() == ["G", "S"]
    assert t["MIC check"][0] == "ok" and t["MIC check"][1].startswith("MIC: ch3 ×")
    assert t.drop(columns=["Quality", "FIJIDTAcc Quality", "MIC check"]).equals(res.drop(columns=["Quality"]))
    again = apply_mic_check(t, chk, 3, ratio=50)  # redone from FIJIDTAcc's verdicts, not from B
    assert again["Quality"].tolist() == ["G", "S"]
    assert undo_mic_check(t).equals(res)
    by_mark = apply_mic_check(res, chk.iloc[::-1].reset_index(drop=True).head(1), 3)  # matched by Mark
    assert by_mark["Quality"].tolist() == ["G", "B"]
    gif = explain_gif(dapi, t.iloc[1], 0.17, tmp_path / "eb2.gif", z_um=1.0, check_stack=ch3, check_channel=3,
                      check_name="pH3S10")
    assert Image.open(gif).n_frames > 10
    assert gallery({None: dapi}, t, 0.17, tmp_path / "gal.png", z_um=1.0).exists()


def test_explain_gif_follows_fijidtaccs_order(tmp_path, monkeypatch):
    """Your slice and the first circle, the HIP, one slice as the example, every slice, then the kept slice."""
    from PIL import Image

    from ebmn import explain

    titles = []

    def tagged(fig):  # one flat color per title, so the saved GIF tells the order
        title = fig._suptitle.get_text().split(": ", 1)[1]
        explain.plt.close(fig)
        title = "every slice" if "every slice" in title or "keeps slice" in title else title
        if title not in titles:
            titles.append(title)
        return Image.new("RGB", (8, 8), (20 * titles.index(title) + 10,) * 3)

    monkeypatch.setattr(explain, "_frame", tagged)
    zz, yy, xx = np.mgrid[:9, :80, :80]
    dapi = (100 + 3000 * np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / 30 - (zz - 4) ** 2 / 4)).astype(np.uint16)

    def order(**kw):
        gif = Image.open(explain.explain_gif(dapi, _eb_row(1, 40, 40), 0.17, tmp_path / "eb.gif", z_um=1.0, **kw))
        out = []
        for i in range(gif.n_frames):
            gif.seek(i)
            t = titles[round((gif.convert("RGB").getpixel((4, 4))[0] - 10) / 20)]
            if not out or out[-1] != t:
                out.append(t)
        return [t.split(":")[0].split(",")[0] for t in out]

    one_slice = ["derivative threshold analysis", "the threshold as a plane", "threshold first"]
    assert order(stack_3d=True) == (["derivative threshold analysis", "re-centring on the brightest pixel before pass 2"]
                                    + one_slice + ["every slice", "which slice is kept?", "the z-stack in 3D",
                                                   "FIJIDTAcc's measurement"])
    assert order() == one_slice + ["which slice is kept?", "FIJIDTAcc's measurement"]
