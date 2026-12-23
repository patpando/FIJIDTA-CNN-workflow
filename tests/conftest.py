import numpy as np
import pandas as pd
import pytest
import tifffile

from ebmn import overlay


@pytest.fixture
def marked_stack(tmp_path):
    """Small ZCYX stack (5 z, 2 channels) with 2 bright blobs and a Fiji-style point overlay."""
    rng = np.random.default_rng(0)
    data = rng.integers(100, 140, (5, 2, 64, 80), dtype=np.uint16)
    yy, xx = np.mgrid[:64, :80]
    for (cx, cy, z) in [(20, 30, 2), (60, 15, 4)]:
        blob = (2000 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 8)).astype(np.uint16)
        data[z - 1, 1] += blob
    src = tmp_path / "plain.tif"
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / 0.17, 1 / 0.17),
                     metadata={"axes": "ZCYX", "spacing": 1.0, "unit": "micron"})
    pts = pd.DataFrame({"image": "plain.tif", "x": [20.5, 60.5], "y": [30.5, 15.5],
                        "slice": pd.array([2, 4], dtype="Int64"), "channel": pd.array([2, 2], dtype="Int64"),
                        "source": "user", "confidence": 1.0})
    dst = tmp_path / "marked.tif"
    overlay.write_premarked(src, dst, pts, channel=2)
    return dst


@pytest.fixture(autouse=True)
def _no_waiting_dialogs(monkeypatch):
    """Questions a test does not answer itself must not wait for one."""
    try:
        from ebmn.ui.review import ReviewWindow
        from ebmn.ui.widget import EBMNWidget
    except Exception:  # noqa: BLE001 - napari is not installed: nothing to close
        return
    monkeypatch.setattr(EBMNWidget, "ask_outlines", lambda self: "discard")
    monkeypatch.setattr(ReviewWindow, "ask_open_ebs", lambda self, iid, rows: "next")
