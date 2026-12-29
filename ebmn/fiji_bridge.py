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
    "min_circularity": "circularity",
    "saturated_value": "saturated",
    "title_cut": "letter",
    "grayscale": "gray",
    "double_header": "tableLabels",
    "post_process": "postProccRes",
}


# What only the Python engine lets you change (macro constants for ebmn tune, where saturation is checked): key -> the macro's value
PYTHON_ONLY = {"watershed_bias": 0.25, "gaussian_sigma": 0.0, "threshold_method": "DTA",
               "saturation_check": "box"}


def build_args(cfg: dict[str, Any], img_dir: str | Path, out_dir: str | Path) -> str:
    """Build the ``key=value;...`` argument string the macro reads in headless mode."""
    from .fijidtacc import macro_min_area

    pairs = {"imgDir": _dir(img_dir), "saveImg": _dir(out_dir), "channel": cfg["image"]["dapi_channel"]}
    changed = [k for k, v in PYTHON_ONLY.items() if k in cfg.get("fijidtacc", {}) and cfg["fijidtacc"][k] != v]
    if changed:
        raise ValueError(f"{', '.join(changed)} can only be changed with the Python engine "
                         "(the macro has them fixed); use --engine python")
    for key, name in ARG_NAMES.items():
        if key in cfg.get("fijidtacc", {}):
            v = cfg["fijidtacc"][key]
            pairs[name] = str(v).lower() if isinstance(v, bool) else v
    pairs["minAreaPixels"] = macro_min_area(cfg.get("fijidtacc"))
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


# ------------------------------------------------------------------------------ engine choice
ENGINES = ("python", "fiji")


def engine_for(cfg: dict[str, Any], engine: str | None = None, fiji_exe: str | None = None,
               keep_images: bool = False) -> tuple[str, str]:
    """Which FIJIDTAcc engine to run, and a note for the user when it isn't the one asked for.

    ``python`` (``ebmn.fijidtacc``, the default) gives the same table and Log as the macro, much
    faster. FIJIDTAcc's EB image stacks and masks (``smallImgs/``, ``bigImgs/``, kept for U-Net
    training) only come from Fiji, so with ``keep_images`` and a Fiji launcher, Fiji is used.
    """
    want = (engine or cfg.get("fijidtacc", {}).get("engine") or "python").lower()
    if want not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, not {want!r}")
    exe = clean_exe(fiji_exe or os.environ.get("FIJI_EXE"))
    if want == "python" and keep_images:
        if exe:
            return "fiji", "Using Fiji: FIJIDTAcc's EB image stacks (for U-Net training) come from Fiji."
        return "python", "No Fiji launcher set, so FIJIDTAcc's EB image stacks are not made (table and Log are)."
    return want, ""


def measured_copy(cfg: dict[str, Any], engine: str, src: str | Path, dst: str | Path, marks, **calib) -> dict[str, Any]:
    """Write the marked copy of ``src`` that ``engine`` measures and return the settings to measure it with: the
    Python engine gets the DAPI channel alone (as channel 1), Fiji the whole stack. The numbers are the same."""
    from . import overlay

    channel = int(cfg["image"]["dapi_channel"])
    if engine != "python":
        overlay.write_premarked(src, dst, marks, channel, **calib)
        return cfg
    overlay.write_dapi_only(src, dst, marks, channel, **calib)
    return {**cfg, "image": {**cfg["image"], "dapi_channel": 1}}


def run_measure(cfg: dict[str, Any], img_dir: str | Path, out_dir: str | Path, fiji_exe: str | None = None,
                engine: str | None = None, keep_images: bool = False, timeout: int = 3600,
                progress=None) -> subprocess.CompletedProcess:
    """FIJIDTAcc on the premarked TIFFs in ``img_dir`` with either engine; same outputs (``<title>.csv``
    and ``Log.txt``) in ``out_dir``. Returns a CompletedProcess like :func:`run_fijidtacc`."""
    from .fijidtacc import min_pixels

    which, note = engine_for(cfg, engine, fiji_exe, keep_images)
    note = (note + "\n" if note else "") + f"Smallest EB: {min_pixels(cfg.get('fijidtacc'))} pixels"  # kept in fiji_log.txt
    if which == "fiji":
        r = run_fijidtacc(cfg, img_dir, out_dir, fiji_exe, timeout=timeout, progress=progress)
        r.stdout = note + "\n" + (r.stdout or "")
        return r
    from . import fijidtacc

    step = (lambda *_: progress(0, 0)) if progress is not None else None
    fijidtacc.run(img_dir, out_dir, cfg, save_boxes=keep_images, progress=step)
    log = (Path(out_dir) / "Log.txt").read_text()
    return subprocess.CompletedProcess(["ebmn.fijidtacc", str(img_dir)], 0,
                                       note + "\nFIJIDTAcc (Python engine)\n" + log, "")
