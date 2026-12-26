"""Run the CNN or FIJIDTAcc over many images of a workspace (hundreds of stacks, thousands of EBs).

Qt-free, so the app's job runner and scripts can both use it. ``progress(done, total)`` counts
images; it may raise :class:`ebmn.jobs.Cancelled` to stop between (or, for Fiji, during) steps.
Everything finished before a cancel is kept.

Results are split per image (``images/<id>/results.csv``); FIJIDTAcc's own outputs of each Fiji
run (logs, EB images if kept) go to ``results/fijidtacc_runs/<time>_<chunk>/``.

FIJIDTAcc runs on chunks of images (one Fiji start per chunk instead of per image; Fiji takes
10-20 s to start). Each chunk's premarked copies are made in a local temp folder and deleted
afterwards, so the temp space needed is one chunk, not the whole data set.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import io, stack
from .jobs import no_progress
from .workspace import Workspace

MEASURE_CHUNK = 20  # images per Fiji run


@dataclass
class BatchReport:
    done: list[str] = field(default_factory=list)        # image ids
    skipped: dict[str, str] = field(default_factory=dict)  # image id -> why
    failed: dict[str, str] = field(default_factory=dict)   # image id -> error
    notes: dict[str, str] = field(default_factory=dict)    # image id -> something to know (done anyway)

    def text(self, what: str) -> str:
        parts = [f"{what} {len(self.done)} image{'s' if len(self.done) != 1 else ''}"]
        if self.skipped:
            reasons: dict[str, int] = {}
            for r in self.skipped.values():
                reasons[r] = reasons.get(r, 0) + 1
            parts.append("skipped " + ", ".join(f"{n} ({r})" for r, n in reasons.items()))
        if self.failed:
            first = next(iter(self.failed.items()))
            parts.append(f"{len(self.failed)} failed (e.g. {first[0]}: {first[1][:120]})")
        if self.notes:
            first = next(iter(self.notes.items()))
            parts.append(f"{len(self.notes)} with a note (e.g. {first[0]}: {first[1][:120]})")
        return "; ".join(parts) + "."


def cells_images(ws: Workspace, paths, cfg: dict, channel: int, pixel_um, keep: bool = True,
                 progress=no_progress) -> BatchReport:
    """Outline the cells of each image and count its EBs per cell (``ebmn.cells``), saved as
    ``cells.tif`` / ``cells.csv``. ``pixel_um(path)`` gives the pixel size (None: skipped). With
    ``keep``, images whose cells were already saved are left alone; without it, only those whose outlines
    someone checked or fixed (:func:`ebmn.masks.corrected`)."""
    from . import cells, masks, whole

    paths = list(paths)
    rep = BatchReport()
    s = cells.settings(cfg)
    by_hand = masks.corrected(ws)
    for i, p in enumerate(paths):
        progress(i, len(paths))
        iid = ws.image_id(p)
        if keep and ws.cells_path(p).exists():
            rep.skipped[iid] = "cells already saved"
            continue
        if iid in by_hand and ws.cells_path(p).exists():
            rep.skipped[iid] = "outlines checked by hand, kept"
            continue
        try:
            px = pixel_um(p)
            if not px:
                rep.skipped[iid] = "pixel size unknown"
                continue
            dapi = stack.lazy_dapi(p, channel) if stack.stack_info(p).gigabytes > 1.0 else stack.read_dapi(p, channel)
            c = cells.outline_channel(cfg, ws.settings.get("channel_names"), stack.stack_info(p).shape[1], channel)
            other = stack.read_dapi(p, int(c)) if c else None
            macs = whole.find_macs(dapi, px, cfg) if s["outline"] == "whole" and c else None
            labels = cells.find_cells(dapi, px, cfg, other, macs=whole.seeds(*macs, px) if macs else None)
            marks = ws.load_marks(p)
            if marks is None:
                marks = stack.read_marks(p)
            if macs:
                whole.save_macs(ws, p, *macs, px)
            ws.save_cells(p, labels, px, marks, dapi, cfg, collect=False)
            if macs:
                whole.measure(ws, p, dapi, px, ws.image_info(p).get("z_um") or stack.stack_info(p).z_um, cfg, marks, macs, other)
            rep.done.append(iid)
        except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
            rep.failed[iid] = str(e)
    progress(len(paths), len(paths))
    ws.collect_cells()
    whole.collect(ws)
    return rep


def whole_images(ws: Workspace, paths, cfg: dict, channel: int, pixel_um, progress=no_progress) -> BatchReport:
    """Measure the MAC, MICs and EBs of every saved cell (:mod:`ebmn.whole`). The saved outlines, corrected by hand
    or not, are used as they are and never changed. ``pixel_um(path)`` gives the pixel size (None: skipped)."""
    from . import whole
    from .channels import dic_channel

    paths = list(paths)
    rep = BatchReport()
    for i, p in enumerate(paths):
        progress(i, len(paths))
        iid = ws.image_id(p)
        try:
            px = pixel_um(p)
            if not px or not ws.cells_path(p).exists():
                rep.skipped[iid] = "no cells saved yet" if px else "pixel size unknown"
                continue
            marks = ws.load_marks(p)
            if marks is None:
                marks = stack.read_marks(p)
            z_um = ws.image_info(p).get("z_um") or stack.stack_info(p).z_um
            c = dic_channel(ws.settings.get("channel_names"), stack.stack_info(p).shape[1], channel)
            dic = stack.read_dapi(p, int(c)) if c else None  # tells stacked cells
            whole.measure(ws, p, stack.read_dapi(p, channel), px, z_um, cfg, marks, dic=dic)
            rep.done.append(iid)
        except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
            rep.failed[iid] = f"{type(e).__name__}: {e}"
    progress(len(paths), len(paths))
    whole.collect(ws)
    return rep


def detect_images(ws: Workspace, paths, weights, cfg: dict, channel: int, progress=no_progress) -> BatchReport:
    """CNN candidates for each image, saved as ``candidates.csv`` (marks are not touched)."""
    from .detect_cnn import detect_image, load_model, settings_for
    from .preprocess import dapi_2d, preprocess

    paths = list(paths)
    rep = BatchReport()
    model = load_model(weights, int(cfg["detect"]["patch_size"]))
    c = settings_for(model, cfg)
    d = c["detect"]
    for i, p in enumerate(paths):
        progress(i, len(paths))
        iid = ws.image_id(p)
        try:
            dapi = stack.read_dapi(p, channel)
            img, _ = dapi_2d(dapi[0] if len(dapi) == 1 else dapi, d.get("z_projection", "max"), scaling=d.get("scaling", "legacy"))
            found = detect_image(model, preprocess(img, c["preprocess"]), {**c, "detect": {**d, "threshold": 0.0}})
            pts = pd.DataFrame({"image": Path(p).name, "x": found["x"], "y": found["y"],
                                "slice": pd.array([pd.NA] * len(found), dtype="Int64"), "channel": channel,
                                "source": "cnn", "confidence": found["confidence"]})
            if len(pts):
                pts = io.fill_brightest_slice(io.validate_points(pts), dapi)
            ws.save_candidates(p, pts, weights)
            rep.done.append(iid)
        except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch of hundreds
            from .jobs import Cancelled

            if isinstance(e, Cancelled):
                raise
            rep.failed[iid] = f"{type(e).__name__}: {e}"
    progress(len(paths), len(paths))
    return rep


def _safe(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)


def mic_check_image(path, table: pd.DataFrame, channel: int, ratio: float, pixel_um: float,
                    z_um: float | None, dapi_channel: int, cfg: dict | None = None, dapi=None,
                    save_to: Path | None = None) -> pd.DataFrame:
    """The mitotic-micronucleus check on one image's FIJIDTAcc table: each EB's signal in ``channel`` on its
    own slice inside FIJIDTAcc's outline (:func:`ebmn.explain.channel_check`, saved as ``save_to``); EBs at
    or above ``ratio`` × around become bad selections (:func:`ebmn.explain.apply_mic_check`). Images
    without that channel, or an empty table, come back unchanged."""
    from . import explain

    n = stack.stack_info(path).shape[1]
    if table.empty or not channel or channel > n or channel == dapi_channel:
        return table
    stacks = {c: stack.lazy_dapi(path, c) for c in range(1, n + 1) if c != dapi_channel}
    stacks[dapi_channel] = dapi if dapi is not None else stack.lazy_dapi(path, dapi_channel)
    check = explain.channel_check(stacks, table, pixel_um, cfg, z_um, dapi=dapi_channel)
    if save_to is not None:
        check.to_csv(save_to, index=False)
    return explain.apply_mic_check(table, check, channel, ratio)


def save_eb_stacks(ws: Workspace, path, table: pd.DataFrame, cfg: dict, calib: dict | None = None) -> str:
    """Save the image's EB stacks (:mod:`ebmn.eb_stacks`) unless ``eb_stacks: {save: false}`` in the config.
    Returns "" or why they were not saved (measuring goes on either way)."""
    from . import eb_stacks

    if not (cfg.get("eb_stacks") or {}).get("save", True):
        return ""
    calib = calib or {}
    try:
        eb_stacks.save(path, table, ws.eb_stacks_dir(path), cfg, int(cfg["image"]["dapi_channel"]),
                       pixel_um=calib.get("pixel_um"), z_um=calib.get("z_um"))
        return ""
    except Exception as e:  # noqa: BLE001 - the table is saved; the pictures are extra
        return f"EB stacks not saved: {type(e).__name__}: {e}"


def measure_images(ws: Workspace, paths, cfg: dict, fiji_exe: str | None = None, calibration=None,
                   keep_images: bool = False, chunk: int = MEASURE_CHUNK, progress=no_progress,
                   after=None) -> BatchReport:
    """FIJIDTAcc on the reviewed marks (``marks.csv``) of each image; results saved per image.

    ``calibration(path)`` returns ``(pixel_um, z_um)`` to write into the measured copy for images
    whose file lacks them (None where the file has it), or raises ``ValueError`` to skip the image.
    ``after(path, table)`` may change each image's table before it is saved (the mitotic-MIC check);
    if it fails, FIJIDTAcc's table is saved as it is and the reason goes in the report.
    """
    paths = list(paths)
    rep = BatchReport()
    todo = []
    for p in paths:
        iid = ws.image_id(p)
        marks = ws.load_marks(p)
        if marks is None:  # not opened in the app yet: use the marks saved in the file (premarked TIFF)
            try:
                marks = stack.read_marks(p)
            except Exception:  # noqa: BLE001 - unreadable overlay = no marks
                marks = None
        if marks is None or marks.empty:
            rep.skipped[iid] = "no marks"
            continue
        try:
            calib = calibration(p) if calibration else {}
        except ValueError as e:
            rep.skipped[iid] = str(e)
            continue
        todo.append((p, iid, marks, calib))
    total = len(todo)
    try:
        _measure_chunks(ws, todo, cfg, fiji_exe, keep_images, chunk, progress, rep, after)
    finally:  # also after Cancel: what was measured stays in all_results.csv
        ws.collect_results()
    progress(total, total)
    return rep


def _measure_chunks(ws, todo, cfg, fiji_exe, keep_images, chunk, progress, rep, after=None):
    from .fiji_bridge import engine_for, measured_copy, run_measure

    engine, _ = engine_for(cfg, None, fiji_exe, keep_images)
    cfg_run = cfg
    total, done = len(todo), 0
    todo_by_id = {}
    for item in todo:
        todo_by_id.setdefault(item[1], []).append(item)
    for start in range(0, total, chunk):
        part = todo[start:start + chunk]
        progress(done, total)
        work = Path(tempfile.mkdtemp(prefix="ebmn_batch_"))
        try:
            img_dir, out_dir = work / "images", work / "results"
            names = {}
            for p, iid, marks, calib in part:
                name = _safe(Path(iid).stem if not stack.is_zarr(p) else iid.split(".")[0]) + ".tif"
                try:
                    cfg_run = measured_copy(cfg, engine, p, img_dir / name, marks, **calib)
                    names[Path(name).stem] = (p, iid)
                except Exception as e:  # noqa: BLE001
                    rep.failed[iid] = f"{type(e).__name__}: {e}"
            if not names:
                continue
            r = run_measure(cfg_run, img_dir, out_dir, fiji_exe, keep_images=keep_images,
                            progress=lambda *_: progress(done, total))
            tables = sorted(out_dir.glob("*.csv"))
            if not tables:
                for _, iid in names.values():
                    rep.failed[iid] = "FIJIDTAcc wrote no table: " + (r.stderr or r.stdout)[-300:]
                continue
            table = pd.concat([io.read_fijidtacc_table(t) for t in tables], ignore_index=True)
            label = table["Label"].astype(str) if "Label" in table else pd.Series([""] * len(table))
            log = r.stdout + "\n" + r.stderr
            # FIJIDTAcc's other outputs (EB boxes named "G_<image>...", combined stacks, its Log) go
            # to one folder per Fiji run; EB images only with keep_images, like a single measure
            run_dir = ws.results_dir / "fijidtacc_runs" / f"{datetime.now():%Y%m%d_%H%M%S}_{start // chunk + 1:03d}"
            ignore = None if keep_images else shutil.ignore_patterns("*.tif", "*.tiff")
            shutil.copytree(out_dir, run_dir, dirs_exist_ok=True, ignore=ignore)
            (run_dir / "fiji_log.txt").write_text(log)
            (run_dir / "images.txt").write_text("\n".join(f"{s}\t{iid}" for s, (_, iid) in names.items()))
            for stem, (p, iid) in names.items():
                rows = table[label == stem]
                if rows.empty and len(names) == 1:
                    rows = table
                dst = ws.fijidtacc_dir(p)
                (dst / "fiji_log.txt").write_text(f"Measured in a batch; FIJIDTAcc's outputs are in {run_dir}\n\n{log}")
                rows = rows.reset_index(drop=True)
                if after is not None:
                    try:
                        rows = after(p, rows)
                    except Exception as e:  # noqa: BLE001 - FIJIDTAcc's table is still saved
                        rep.notes[iid] = f"MIC check skipped: {type(e).__name__}: {e}"
                ws.save_results(p, rows, collect=False)
                calib = todo_by_id[iid][0][3] if iid in todo_by_id else {}
                why = save_eb_stacks(ws, p, rows, cfg, calib)
                if why:
                    rep.notes[iid] = (rep.notes.get(iid, "") + "; " if iid in rep.notes else "") + why
                rep.done.append(iid)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            done = min(start + chunk, total)
