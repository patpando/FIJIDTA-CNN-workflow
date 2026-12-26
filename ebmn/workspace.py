"""Where everything the workflow produces is saved, in one predictable layout.

Raw stacks are never copied or changed; they stay where they are (a lab drive, a synced
SharePoint / OneDrive folder, a USB disk). A *workspace* is a separate folder that holds every
output, one subfolder per image, so a run can be resumed, shared or zipped::

    <workspace>/
      ebmn_workspace.yaml          settings: data folder, config name, DAPI channel, PSF, created
      groups.yaml                  groups of images (strains, conditions, working sets); see ebmn.groups
      manifest.csv                 one row per image: where it is, status, counts, last change
      images/<image id>/
        marks.csv                  reviewed marks (ebmn-points v1)  <- the source of truth
        image_info.json            pixel size / z step you set because the file has none (or is wrong)
        marks_rois.zip             the same marks as a Fiji ROI Manager zip
        candidates.csv             last CNN suggestions, with the weights that made them
        fijidtacc/                 FIJIDTAcc's tables and logs (its EB images only with "Keep FIJIDTAcc's EB images")
        results.csv                FIJIDTAcc table (copy of the one in fijidtacc/)
        psf.json                   deconvolution settings, if you deconvolved (see ebmn.psf)
        dapi_deconvolved.tif, psf.tif   the deconvolved DAPI and its PSF, only with "Keep deconvolved stacks"
        results_deconvolved.csv    FIJIDTAcc on the deconvolved data, logs in fijidtacc_deconvolved/
        cells.tif                  cell outlines (label image: 0 = no cell, 1..n = cells), see ebmn.cells
        cells.csv                  one row per cell: size, EBs marked, EBs FIJIDTAcc rated good, flag, MACs, MICs
        nuclei.csv                 every macronucleus and micronucleus found (estimates; corrected in the review)
        marks_cells.csv            every mark with its cell, distance to the cell's edge, and whether it is over a MAC
      results/all_results.csv      every image's FIJIDTAcc rows, with ``image_id`` and ``data`` (raw/deconvolved)
      results/summary.csv          per image and data: EBs measured, G/B/S, mean area and intensity
      results/all_cells.csv        every image's cells (cells.csv with ``image_id``): EBs per cell
      results/reviewed_*.csv       results and cells with the hand review (see ebmn.review)
      review/                      the hand review: ebs.csv, cells.csv, audit_log.csv, sample.csv, labels.csv
      results/compare_*.csv        group comparisons you exported (per group, and every EB with its group)
      results/fijidtacc_runs/      FIJIDTAcc's logs (and EB images, if kept) from batch measuring, one folder per Fiji run
      training/training_set.csv    reviewed marks + deleted suggestions for ebmn train
      training/cell/               the cell model's images, black and white masks and tests (see ebmn.masks)
      models/<name>.pth            CNNs trained here, each with <name>.json (data, epochs, checks)
      exports/                     zips made by ``package``

``<image id>`` is the image's path relative to the data folder with ``/`` turned into ``__``,
so two ``pos_1.tif`` in different subfolders don't collide. A workspace can take images from
more data folders (``add_data_dir``); their ids start with that folder's name
(``<folder>__<subfolder>__<image>``), so one group can hold images from several folders.
"""

from __future__ import annotations

import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from . import io

MANIFEST_COLUMNS = ["image_id", "image_path", "status", "n_marks", "n_candidates", "n_measured",
                    "n_good", "updated"]
VARIANTS = ("raw", "deconvolved")   # which DAPI data FIJIDTAcc measured
STATUS_ORDER = ["new", "candidates", "reviewed", "measured", "in_training"]
WORKSPACE_FILE = "ebmn_workspace.yaml"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Workspace:
    def __init__(self, root: str | Path, data_dir: str | Path | None = None, config: str | None = None,
                 dapi_channel: int | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        f = self.root / WORKSPACE_FILE
        self.existed = f.exists()
        self.settings = yaml.safe_load(f.read_text()) if f.exists() else {"created": _now()}
        for k, v in (("data_dir", str(Path(data_dir).resolve()) if data_dir else None),
                     ("config", config), ("dapi_channel", dapi_channel)):
            if v is not None:
                self.settings[k] = v
        f.write_text(yaml.safe_dump(self.settings, sort_keys=False))

    @classmethod
    def for_images(cls, root: str | Path, images: str | Path, config: str | None = None,
                   default_config: str | None = None) -> Workspace:
        """The workspace a command works in. A new one gets the images' folder and the settings; an existing one
        keeps its data folder, settings and image ids: images from elsewhere are added as an extra folder, and the
        settings change only when ``config`` is given."""
        src = Path(images)
        folder = src if src.is_dir() and src.suffix.lower() != ".zarr" else src.parent
        if not (Path(root) / WORKSPACE_FILE).exists():
            return cls(root, data_dir=folder, config=config or default_config)
        ws = cls(root, config=config)
        known = set(ws.manifest()["image_path"].astype(str))
        inside = any(folder.resolve().is_relative_to(d) for d in ws.data_dirs)
        if not inside and str(src.resolve()) not in known:
            ws.add_data_dir(folder)
        return ws

    def save_settings(self, **values):
        """Remember app settings (e.g. the PSF) with this workspace."""
        self.settings.update(values)
        (self.root / WORKSPACE_FILE).write_text(yaml.safe_dump(self.settings, sort_keys=False))

    # ------------------------------------------------------------------ layout
    @property
    def data_dir(self) -> Path | None:
        d = self.settings.get("data_dir")
        return Path(d) if d else None

    @property
    def extra_data_dirs(self) -> list[Path]:
        return [Path(d) for d in self.settings.get("extra_data_dirs") or []]

    @property
    def data_dirs(self) -> list[Path]:
        """The data folder and any folders added with :meth:`add_data_dir`."""
        return ([self.data_dir] if self.data_dir else []) + self.extra_data_dirs

    def add_data_dir(self, folder: str | Path) -> Path:
        """Take images from another folder too (e.g. a second SharePoint library)."""
        d = Path(folder).resolve()
        if d not in self.data_dirs:
            if self.data_dir is None:
                self.save_settings(data_dir=str(d))
            else:
                self.save_settings(extra_data_dirs=[str(x) for x in self.extra_data_dirs] + [str(d)])
        return d

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.csv"

    @property
    def training_csv(self) -> Path:
        return self.root / "training" / "training_set.csv"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    def image_id(self, image_path: str | Path) -> str:
        p = Path(image_path).resolve()
        for i, d in enumerate(self.data_dirs):
            try:
                rel = p.relative_to(d)
            except ValueError:
                continue
            return "__".join(rel.parts if i == 0 else (d.name, *rel.parts))
        return p.name

    def image_dir(self, image_path: str | Path) -> Path:
        d = self.root / "images" / self.image_id(image_path)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def new_model_path(self, prefix: str = "ebmn_cnn") -> Path:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return self.models_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.pth"

    # ------------------------------------------------------------------ per image
    def save_marks(self, image_path, marks: pd.DataFrame, n_channels: int | None = None) -> Path:
        d = self.image_dir(image_path)
        io.write_points(marks, d / "marks.csv")
        if len(marks) and marks["slice"].notna().all():
            write_roi_zip(marks, d / "marks_rois.zip", n_channels)
        elif (d / "marks_rois.zip").exists():
            (d / "marks_rois.zip").unlink()
        self.update(image_path, status="reviewed", n_marks=len(marks))
        if (d / "cells.tif").exists():
            self.refresh_cell_counts(image_path)
        return d / "marks.csv"

    def image_info(self, image_path) -> dict:
        """Calibration the user set for this image (``pixel_um``, ``z_um``); empty if none."""
        f = self.root / "images" / self.image_id(image_path) / "image_info.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def save_image_info(self, image_path, **values) -> dict:
        """Set (or, with ``None``, forget) the user's ``pixel_um`` / ``z_um`` for one image."""
        info = self.image_info(image_path)
        for k, v in values.items():
            if v is None:
                info.pop(k, None)
            else:
                info[k] = float(v)
        f = self.image_dir(image_path) / "image_info.json"
        if info:
            f.write_text(json.dumps(info, indent=2))
        elif f.exists():
            f.unlink()
        return info

    def load_marks(self, image_path) -> pd.DataFrame | None:
        f = self.root / "images" / self.image_id(image_path) / "marks.csv"
        return io.read_points(f) if f.exists() else None

    def save_candidates(self, image_path, cands: pd.DataFrame, weights: str | Path | None = None) -> Path:
        d = self.image_dir(image_path)
        out = cands.copy()
        if weights is not None:
            out["weights"] = Path(weights).name
        io.write_points(out, d / "candidates.csv")
        self.update(image_path, status="candidates", n_candidates=len(cands))
        return d / "candidates.csv"

    def fijidtacc_dir(self, image_path, variant: str = "raw") -> Path:
        d = self.image_dir(image_path) / ("fijidtacc" if variant == "raw" else f"fijidtacc_{variant}")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _results_name(variant: str) -> str:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        return "results.csv" if variant == "raw" else f"results_{variant}.csv"

    def save_results(self, image_path, table: pd.DataFrame, variant: str = "raw", collect: bool = True) -> Path:
        d = self.image_dir(image_path)
        f = d / self._results_name(variant)
        before = pd.read_csv(f) if f.exists() and (self.root / "review").exists() else None
        table.to_csv(f, index=False)
        if before is not None:  # marks deleted or added since: reviews stay with their EBs
            from .review import Review, renumbered

            new_of = renumbered(before, table)
            if any(k != v for k, v in new_of.items()):
                Review(self).follow_marks(self.image_id(image_path), new_of, variant)
        if variant == "raw":
            q = table["Quality"].astype(str) if "Quality" in table else pd.Series(dtype=str)
            self.update(image_path, status="measured", n_measured=len(table), n_good=int((q == "G").sum()))
        else:
            self.update(image_path, status="measured")
        if variant == "raw" and (d / "cells.tif").exists():
            self.refresh_cell_counts(image_path, collect=collect)
        if collect:  # a batch collects once at the end instead
            self.collect_results()
        return f

    def load_results(self, image_path, variant: str = "raw") -> pd.DataFrame | None:
        f = self.root / "images" / self.image_id(image_path) / self._results_name(variant)
        return pd.read_csv(f) if f.exists() else None

    # ------------------------------------------------------------------ deconvolution
    def deconvolved_path(self, image_path) -> Path:
        return self.root / "images" / self.image_id(image_path) / "dapi_deconvolved.tif"

    def save_deconvolved(self, image_path, decon, psf, settings: dict, pixel_um: float, z_um: float,
                         keep_stack: bool = False, dtype="uint16") -> Path | None:
        """Record a deconvolution: always ``psf.json`` (a few hundred bytes, enough to redo it);
        the deconvolved stack (in the camera's integer type) and ``psf.tif`` only if ``keep_stack``."""
        import tifffile

        from .psf import to_camera_dtype

        d = self.image_dir(image_path)
        (d / "psf.json").write_text(json.dumps({**settings, "pixel_um": pixel_um, "z_um": z_um,
                                                "psf_shape": list(psf.shape), "kept_stack": keep_stack,
                                                "created": _now()}, indent=2))
        if not keep_stack:
            return None
        res = (1 / pixel_um, 1 / pixel_um)
        meta = {"axes": "ZYX", "spacing": z_um, "unit": "micron"}
        tifffile.imwrite(d / "dapi_deconvolved.tif", to_camera_dtype(decon, dtype), imagej=True,
                         resolution=res, metadata=meta)
        tifffile.imwrite(d / "psf.tif", psf.astype("float32"), imagej=True, resolution=res, metadata=meta)
        return d / "dapi_deconvolved.tif"

    def load_deconvolved(self, image_path):
        import tifffile

        f = self.deconvolved_path(image_path)
        return tifffile.imread(f) if f.exists() else None

    # ------------------------------------------------------------------ cells (EBs per cell)
    def eb_stacks_dir(self, image_path) -> Path:
        """``images/<id>/eb_stacks``: every EB's box over all slices and channels, its selection mask and a
        50 µm view (:mod:`ebmn.eb_stacks`)."""
        return self.root / "images" / self.image_id(image_path) / "eb_stacks"

    def cells_path(self, image_path) -> Path:
        return self.root / "images" / self.image_id(image_path) / "cells.tif"

    def save_cells(self, image_path, labels, pixel_um: float, marks: pd.DataFrame | None = None,
                   dapi=None, cfg: dict | None = None, collect: bool = True, relabel: bool = True,
                   follow: bool = True) -> pd.DataFrame:
        """Save one image's cell outlines (``cells.tif``), its cell table (``cells.csv``, counting the
        marks and, if measured, FIJIDTAcc's good EBs) and every mark with its cell (``marks_cells.csv``).
        ``relabel=False`` keeps the cell numbers (after a review edit, so reviews stay with their cells).
        ``follow``: the cells may have other numbers now, so their reviews are moved with them (by overlap);
        False after an edit that kept the numbers."""
        import numpy as np
        import tifffile

        from . import cells as cells_mod

        from skimage.segmentation import relabel_sequential

        d = self.image_dir(image_path)
        labels = np.asarray(labels).astype(np.int64)
        if relabel:
            labels = relabel_sequential(labels)[0]  # cells 1..n, no gaps
        labels = cells_mod.fill_holes(labels)  # cells are whole: no holes inside
        # written beside the old file and then swapped: a save that fails leaves the old outlines whole
        tmp = d / "cells.tif.tmp"
        try:
            tifffile.imwrite(tmp, labels.astype("uint16" if labels.max() < 65536 else "uint32"),
                             imagej=True, resolution=(1 / pixel_um, 1 / pixel_um), metadata={"unit": "micron"},
                             compression="zlib")
            before = tifffile.imread(d / "cells.tif") if (d / "cells.tif").exists() else None
            os.replace(tmp, d / "cells.tif")
        finally:
            tmp.unlink(missing_ok=True)
        if (self.root / "review").exists() and before is not None:
            from .review import Review, follow_mic_points

            iid = self.image_id(image_path)
            follow_mic_points(self, iid, before, labels)
            if follow:  # renumbered or found again: reviews stay with their cells
                Review(self).follow_cells(iid, before, labels)
        if marks is None:
            marks = self.load_marks(image_path)
        results = self.load_results(image_path)
        from .whole import load_labels

        macs = load_labels(self, image_path, "macs", labels.shape) if dapi is not None else None
        table = cells_mod.cell_table(labels, pixel_um, marks, results, dapi, cfg, macs)
        table.to_csv(d / "cells.csv", index=False)
        if "nuclei" in table.attrs:
            table.attrs["nuclei"].to_csv(d / "nuclei.csv", index=False)
        s = cells_mod.settings(cfg)
        if marks is not None:
            mc = cells_mod.assign(marks, labels, pixel_um, edge_warn_um=s["edge_warn_um"])
            if table.attrs.get("mac_mask") is not None:
                mc = cells_mod.mac_distance(mc, table.attrs["mac_mask"], pixel_um)
                mc["cell_note"] = ["; ".join(x for x in (str(n), "over MAC" if o else "") if x)
                                   for n, o in zip(mc["cell_note"].fillna(""), mc["over_mac"])]
            mc.to_csv(d / "marks_cells.csv", index=False)
        sm = cells_mod.summary(table)
        self.update(image_path, n_cells=sm["cells"], ebs_per_cell=round(sm["ebs_per_cell"], 3))
        if collect:
            self.collect_cells()
        return table

    def refresh_cell_counts(self, image_path, collect: bool = True) -> pd.DataFrame | None:
        """Recount EBs per cell after the marks or FIJIDTAcc results changed (outlines and flags stay)."""
        from . import cells as cells_mod

        labels, table = self.load_cells(image_path)
        if labels is None or table is None:
            return None
        new = cells_mod.cell_table(labels, 1.0, self.load_marks(image_path), self.load_results(image_path))
        table = table.drop(columns=["ebs_marked", "ebs_good"], errors="ignore").merge(
            new[["cell", "ebs_marked", "ebs_good"]], on="cell", how="left")
        table = table[[c for c in cells_mod.CELL_COLUMNS if c in table] + [c for c in table if c not in cells_mod.CELL_COLUMNS]]
        sm = cells_mod.summary(table)
        self.update(image_path, n_cells=sm["cells"], ebs_per_cell=round(sm["ebs_per_cell"], 3))
        d = self.image_dir(image_path)
        table.to_csv(d / "cells.csv", index=False)
        marks = self.load_marks(image_path)
        if marks is not None and (d / "marks_cells.csv").exists():
            mc = cells_mod.assign(marks, labels, self._cells_pixel(image_path))
            old = pd.read_csv(d / "marks_cells.csv")
            if len(mc) and len(old) and {"over_mac", "um_to_mac"} <= set(old):  # known for marks that are still there
                def at(t):
                    return [f"{x:.1f},{y:.1f}" for x, y in zip(t["x"].astype(float), t["y"].astype(float))]

                old = old.assign(_at=at(old)).drop_duplicates("_at").set_index("_at")
                for c in ("over_mac", "um_to_mac"):
                    mc[c] = pd.Series(at(mc), index=mc.index).map(old[c]).values
                over = mc["over_mac"].astype(str).str.lower() == "true"
                mc["cell_note"] = ["; ".join(x for x in (str(n), "over MAC" if o else "") if x)
                                   for n, o in zip(mc["cell_note"].fillna(""), over)]
            mc.to_csv(d / "marks_cells.csv", index=False)
        if collect:
            self.collect_cells()
        return table

    def _cells_pixel(self, image_path) -> float:
        """Pixel size stored in cells.tif (µm)."""
        import tifffile

        with tifffile.TiffFile(self.cells_path(image_path)) as tf:
            xr = tf.pages[0].tags.get("XResolution")
            num, den = xr.value if xr is not None else (1, 1)
        return den / num if num else 1.0

    def load_cells(self, image_path):
        """``(labels, table)`` saved for this image, or ``(None, None)``."""
        import tifffile

        f = self.cells_path(image_path)
        if not f.exists():
            return None, None
        t = f.with_name("cells.csv")
        from .cells import fill_holes

        return fill_holes(tifffile.imread(f)), (pd.read_csv(t) if t.exists() else None)

    def collect_cells(self) -> pd.DataFrame:
        """``results/all_cells.csv``: every image's cells, with ``image_id``."""
        frames = []
        for f in sorted((self.root / "images").glob("*/cells.csv")):
            t = pd.read_csv(f)
            t.insert(0, "image_id", f.parent.name)
            frames.append(t)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        allc = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if frames:
            allc.to_csv(self.results_dir / "all_cells.csv", index=False)
        return allc

    def all_cells(self) -> pd.DataFrame:
        f = self.results_dir / "all_cells.csv"
        return pd.read_csv(f, dtype={"image_id": str}) if f.exists() else self.collect_cells()

    def mark_in_training(self, image_path):
        self.update(image_path, status="in_training")

    # ------------------------------------------------------------------ manifest
    def manifest(self) -> pd.DataFrame:
        if self.manifest_path.exists():
            return pd.read_csv(self.manifest_path, dtype={"image_id": str})
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    def update(self, image_path, status: str | None = None, **counts):
        m = self.manifest()
        iid = self.image_id(image_path)
        if iid in set(m["image_id"]):
            i = m.index[m["image_id"] == iid][0]
        else:
            i = len(m)
            m.loc[i, MANIFEST_COLUMNS] = [iid, str(Path(image_path).resolve()), "new", 0, 0, 0, 0, _now()]
        if status is not None:
            old = str(m.loc[i, "status"])
            if STATUS_ORDER.index(status) >= STATUS_ORDER.index(old) if old in STATUS_ORDER else True:
                m.loc[i, "status"] = status
        for k, v in counts.items():
            m.loc[i, k] = v
        m.loc[i, "updated"] = _now()
        m.to_csv(self.manifest_path, index=False)
        return m

    def register(self, images) -> pd.DataFrame:
        """Add images (e.g. everything in the data folder) to the manifest as ``new``."""
        m = self.manifest()
        known = set(m["image_id"])
        new = [{"image_id": self.image_id(p), "image_path": str(Path(p).resolve()), "status": "new",
                "n_marks": 0, "n_candidates": 0, "n_measured": 0, "n_good": 0, "updated": _now()}
               for p in images if self.image_id(p) not in known]
        if new:
            m = pd.concat([m, pd.DataFrame(new)], ignore_index=True)
            m.to_csv(self.manifest_path, index=False)
        return m

    def status(self, image_path) -> str:
        m = self.manifest()
        row = m[m["image_id"] == self.image_id(image_path)]
        return str(row["status"].iloc[0]) if len(row) else "new"

    # ------------------------------------------------------------------ results across images
    def all_results(self) -> pd.DataFrame:
        """``results/all_results.csv`` as last collected (fast; :meth:`collect_results` rebuilds it)."""
        f = self.results_dir / "all_results.csv"
        if not f.exists():
            return self.collect_results()
        return pd.read_csv(f, dtype={"image_id": str})

    def collect_results(self) -> pd.DataFrame:
        frames = []
        for variant in VARIANTS:
            for f in sorted((self.root / "images").glob(f"*/{self._results_name(variant)}")):
                t = pd.read_csv(f)
                who = pd.DataFrame({"image_id": f.parent.name, "data": variant}, index=t.index)
                frames.append(pd.concat([who, t], axis=1))
        self.results_dir.mkdir(parents=True, exist_ok=True)
        if not frames:
            return pd.DataFrame()
        allr = pd.concat(frames, ignore_index=True)
        allr.to_csv(self.results_dir / "all_results.csv", index=False)
        rows = []
        used = [c for c in ("image_id", "data", "Quality", "MIC check", "Area", "Mean") if c in allr]  # of ~150 columns
        for (iid, variant), t in allr[used].groupby(["image_id", "data"], sort=True):
            q = t["Quality"].astype(str) if "Quality" in t else pd.Series([""] * len(t))
            g = t[q == "G"]
            rows.append({
                "image_id": iid, "data": variant, "measured": len(t), "good": int((q == "G").sum()),
                "bad": int((q == "B").sum()), "saturated": int((q == "S").sum()),
                "mitotic_MIC": int(t["MIC check"].astype(str).str.startswith("MIC").sum()) if "MIC check" in t else 0,
                "mean_area_good": float(g["Area"].astype(float).mean()) if "Area" in t and len(g) else float("nan"),
                "mean_intensity_good": float(g["Mean"].astype(float).mean()) if "Mean" in t and len(g) else float("nan"),
            })
        pd.DataFrame(rows).to_csv(self.results_dir / "summary.csv", index=False)
        return allr

    # ------------------------------------------------------------------ models
    def write_model_card(self, weights: str | Path, info: dict) -> Path:
        card = Path(weights).with_suffix(".json")
        card.write_text(json.dumps({"weights": Path(weights).name, "created": _now(), **info}, indent=2, default=str))
        return card

    # ------------------------------------------------------------------ packaging
    def package(self, dst: str | Path | None = None, include_weights: bool = False,
                include_fiji_outputs: bool = True) -> Path:
        """Zip the workspace for sharing or archiving. Raw stacks are never included (cell outlines,
        ``cells.tif``, are: they are small and took work to fix).

        Weights (``.pth``) are left out unless ``include_weights``: they are big and belong in a
        GitHub Release or Hugging Face. Their ``.json`` cards are always included.
        """
        self.collect_results()
        dst = Path(dst) if dst else self.root / "exports" / f"{self.root.name}_{datetime.now():%Y%m%d_%H%M%S}.zip"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.root.rglob("*")):
                rel = f.relative_to(self.root)
                if not f.is_file() or rel.parts[0] == "exports":
                    continue
                if (f.suffix.lower() in (".tif", ".tiff") and f.name not in ("psf.tif", "cells.tif")) or any(p.endswith(".zarr") for p in rel.parts):
                    continue
                if f.suffix == ".pth" and not include_weights:
                    continue
                if "fijidtacc" in rel.parts and not include_fiji_outputs:
                    continue
                z.write(f, Path(self.root.name) / rel)
        return dst


def write_roi_zip(marks: pd.DataFrame, dst: str | Path, n_channels: int | None = None) -> Path:
    """Marks as a Fiji ROI Manager zip (one point ROI per mark, on its slice and channel)."""
    from .overlay import point_roi

    pts = io.validate_points(marks)
    n_c = int(n_channels or (pts["channel"].max() if len(pts) and pts["channel"].notna().any() else 1))
    with zipfile.ZipFile(dst, "w") as z:
        for i, r in enumerate(pts.itertuples()):
            c = int(r.channel) if pd.notna(r.channel) else 1
            b = point_roi(r.x, r.y, int(r.slice), c, n_c, i + 1)
            z.writestr(f"{i + 1:04d}-{int(r.y):04d}-{int(r.x):04d}.roi", b)
    return Path(dst)


def find_workspace(start: str | Path) -> Path | None:
    """The workspace folder at or above ``start``, if any."""
    p = Path(start).resolve()
    for d in [p, *p.parents]:
        if (d / WORKSPACE_FILE).exists():
            return d
    return None
