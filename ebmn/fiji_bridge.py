"""Run FIJIDTAcc without its dialogs.

Uses the macro's no-dialog mode (``getArgument()``), started as ``Fiji --console -macro``.
``scripts/fiji_probe.sh`` checks which launch styles work on a machine.
Set the ``FIJI_EXE`` environment variable or pass ``fiji_exe`` (for example
``C:/Fiji.app/ImageJ-win64.exe`` or ``/opt/Fiji.app/ImageJ-linux64``).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

FIJI_DIR = Path(__file__).resolve().parent.parent / "fiji"
MACRO = FIJI_DIR / "20250511_FIJIDTAccV1A_headless.ijm"  # FIJIDTAcc + headless mode
ORIGINAL_MACRO = FIJI_DIR / "20250511_FIJIDTAccV1A.ijm"  # unchanged copy from patpando/FIJIDTA

# Config key (configs/*.yaml -> fijidtacc:) -> macro variable name
ARG_NAMES = {
    "box_um": "boxmicrons",
    "line_width_um": "lineWidth_um",
    "min_circle_radius_um": "minCirc_um",
    "z_search_um": "zVol_um",
    "context_box_um": "bigBoxmicrons",
    "min_area_px": "minAreaPixels",
    "min_circularity": "circularity",
    "saturated_value": "saturated",
    "title_cut": "letter",
    "grayscale": "gray",
    "double_header": "tableLabels",
    "post_process": "postProccRes",
}


def build_args(cfg: dict[str, Any], img_dir: str | Path, out_dir: str | Path) -> str:
    """Build the ``key=value;...`` argument string the macro reads in headless mode."""
    pairs = {"imgDir": _dir(img_dir), "saveImg": _dir(out_dir), "channel": cfg["image"]["dapi_channel"]}
    for key, name in ARG_NAMES.items():
        if key in cfg.get("fijidtacc", {}):
            v = cfg["fijidtacc"][key]
            pairs[name] = str(v).lower() if isinstance(v, bool) else v
    for k, v in pairs.items():
        if ";" in str(v):
            raise ValueError(f"';' is not allowed in macro argument {k}={v!r}")
    return ";".join(f"{k}={v}" for k, v in pairs.items())


def _dir(p: str | Path) -> str:
    s = str(Path(p).resolve())
    return s if s.endswith(os.sep) else s + os.sep


def clean_exe(path: str | None) -> str:
    """A Fiji path as typed or pasted: Windows "Copy as path" and `set VAR="..."` keep the quotes."""
    return (path or "").strip().strip('"').strip("'").strip()


def run_fijidtacc(cfg: dict[str, Any], img_dir: str | Path, out_dir: str | Path,
                  fiji_exe: str | None = None, timeout: int = 3600, progress=None) -> subprocess.CompletedProcess:
    """Run FIJIDTAcc and wait. ``progress(0, 0)`` is called about once a second while Fiji runs;
    if it raises (``jobs.Cancelled``), Fiji is stopped and the exception passes on."""
    exe = clean_exe(fiji_exe or os.environ.get("FIJI_EXE"))
    if not exe:
        raise RuntimeError("Set FIJI_EXE to your Fiji launcher (ImageJ-linux64, ImageJ-win64.exe, ...)")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # Not --headless: the ROI Manager needs AWT (HeadlessException). Not -batch either: FIJIDTAcc
    # closes the "Results" window, which -batch never opens. -macro runs it like a normal Fiji
    # session; the headless copy exits Fiji when done. On a Linux server, wrap in xvfb-run.
    cmd = [exe, "--console", "-macro", str(MACRO), build_args(cfg, img_dir, out_dir)]
    if progress is None:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    import time

    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, text=True)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if time.monotonic() - start > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                progress(0, 0)
                time.sleep(0.5)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(cmd, proc.returncode, out.read(), err.read())
