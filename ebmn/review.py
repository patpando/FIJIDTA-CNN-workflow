"""Hand review of FIJIDTAcc's EBs and of the cells: what the reviewer decided, who decided it and when.

Two separate reviews for each EB, plus the mitotic-MIC check:

- **Quality**: the reviewer's Good / Bad call (``G`` / ``B``). Confirming FIJIDTAcc's call counts as a
  review too, so the answer key holds every EB looked at, not only the flipped ones.
- **MIC check**: whether the signal in the MIC channel (channel 3 in the Lee lab's stacks) really is a
  mitotic micronucleus (``MIC``) or not (``not MIC``).
- **Selection**: whether FIJIDTAcc's outline is right (``ok``), or was fixed by a new threshold
  (``threshold``) or by drawing it (``redrawn``). A fixed selection gets its own area and mean; the
  FIJIDTAcc table is never changed.

And for each cell:

- **Quality**: count this cell (``keep``) or leave it out (``exclude``), e.g. half a cell or two merged.
- **Selection**: the outline is right (``ok``) or was fixed in the viewer (``fixed``).
- **Nuclei**: the number of macronuclei and micronuclei, when the automatic count is wrong.

Everything is saved in the workspace::

    review/ebs.csv          one row per EB looked at (image, mark, the reviews, reviewer, time)
    review/cells.csv        one row per cell looked at
    review/audit_log.csv    every change, never rewritten: time, reviewer, what, old -> new
    review/sample.csv       the random review sample (seed and strata in sample_info.yaml)
    review/labels.csv       the answer key for ``ebmn tune fijidtacc --labels`` (export_labels)
    images/<id>/review_selections.npz   redrawn EB outlines

The EB's final call (``Reviewed Quality``): the reviewer's call if there is one; else ``B`` if the
reviewer confirmed a MIC, FIJIDTAcc's own call if the reviewer said "not MIC", else the automatic call
(FIJIDTAcc's, made B by the MIC check). Rows a reviewer did not look at keep the automatic call, and
``reviewed`` says which is which.

The **review sample** (:func:`make_sample`) is a random set of measured EBs spread evenly over strata,
usually the groups (strain / replicate) the images are in, with at most ``max_per_image`` from one image,
so a few crowded images can't dominate. The seed is saved, so the same sample can be drawn again.
"""

from __future__ import annotations

import getpass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REVIEW_DIR = "review"
QUALITY = ("G", "B", "S")  # good, bad, saturated (S: never good, counted apart from bad)
MIC = ("MIC", "not MIC")
SELECTION = ("ok", "threshold", "redrawn")
KEEP = ("keep", "exclude")
EDGE_FLAG = "touches image edge"  # cells.cell_table's flag for a cell cut by the image edge
EDGE_NOTE = "touches image edge, not a whole cell (its EBs still count)"
OUTLINE = ("ok", "fixed")
EB_COLUMNS = ["image_id", "data", "mark", "user_x", "user_y", "user_slice", "quality", "mic", "selection",
              "threshold", "area_um2", "mean", "slice", "center_x", "center_y", "note", "reviewer", "updated"]
FIX_KEYS = ("threshold", "area_um2", "mean", "slice", "center_x", "center_y")  # a fixed selection's values
CELL_COLUMNS = ["image_id", "cell", "keep", "outline", "macs", "mics", "mitotic", "note", "reviewer", "updated"]
CELL_ALIASES = {"macronuclei": "macs", "micronuclei": "mics", "mitotic_mics": "mitotic"}  # field names the API also takes (older files)
LOG_COLUMNS = ["time", "reviewer", "image_id", "object", "id", "field", "old", "new", "note"]
EB_FIELDS = {"quality": QUALITY, "mic": MIC, "selection": SELECTION, "note": None}
CELL_FIELDS = {"keep": KEEP, "outline": OUTLINE, "macs": None, "mics": None, "mitotic": None, "note": None}


MOVED_PX = 15.0  # a mark this close to where it was is the same EB, nudged; farther is another EB


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (v is pd.NA) or str(v) in ("", "nan", "<NA>")


def _s(v) -> str:
    return "" if _blank(v) else str(v)


# ------------------------------------------------------------------------------------------ sampling
def strata(ws, image_ids, groups=None) -> dict[str, str]:
    """image id -> stratum: the deepest group the image is in (``SB210/replicate 2``), several joined by
    `` + ``; images in no group fall back to their folder (the part of the id before the last ``__``)."""
    from .groups import Groups

    groups = groups if groups is not None else Groups(ws.root)
    out = {}
    for iid in image_ids:
        gs = groups.groups_of(iid)
        if gs:
            deepest = max(g.count("/") for g in gs)
            out[iid] = " + ".join(sorted(g for g in gs if g.count("/") == deepest))
        else:
            out[iid] = iid.rsplit("__", 1)[0] if "__" in iid else "(no group)"
    return out


def make_sample(ws, n: int = 300, seed: int = 0, max_per_image: int = 10, data: str = "raw",
                strata_of: dict[str, str] | None = None, include_saturated: bool = False,
                reviewer: str | None = None) -> pd.DataFrame:
    """A random review sample of measured EBs: as even as possible over strata (each stratum gets n / strata,
    a stratum with fewer EBs gives its share to the others), at most ``max_per_image`` per image. Saved as
    ``review/sample.csv`` (``image_id``, ``data``, ``mark``, ``stratum``, ``order``) and logged."""
    res = ws.collect_results()
    if res.empty:
        raise ValueError("nothing measured yet: measure the images first")
    res = res[res["data"] == data].copy()
    if not include_saturated:
        res = res[res["Quality"].astype(str).isin(["G", "B"])]
    st = strata_of or strata(ws, sorted(res["image_id"].unique()))
    res["stratum"] = res["image_id"].map(st).fillna("(no group)")
    rng = np.random.default_rng(seed)
    res = res.iloc[rng.permutation(len(res))]
    res = res.groupby("image_id", sort=False).head(max_per_image)  # random EBs, capped per image
    pools = {k: g for k, g in res.groupby("stratum", sort=True)}
    share = dict.fromkeys(pools, 0)
    left = min(n, len(res))
    while left > 0:  # deal one at a time to the strata that still have EBs: even, and exact
        open_ = [k for k in pools if share[k] < len(pools[k])]
        if not open_:
            break
        each = max(left // len(open_), 1)
        for k in open_:
            take = min(each, len(pools[k]) - share[k], left)
            share[k] += take
            left -= take
            if left <= 0:
                break
    picked = pd.concat([pools[k].head(share[k]) for k in pools]) if pools else res.head(0)
    picked = picked.iloc[rng.permutation(len(picked))]  # review order: shuffled, so strata are mixed
    out = pd.DataFrame({"image_id": picked["image_id"].astype(str).values, "data": data,
                        "mark": picked["Mark"].astype(int).values, "stratum": picked["stratum"].values})
    out["order"] = np.arange(1, len(out) + 1)
    d = ws.root / REVIEW_DIR
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "sample.csv", index=False)
    info = {"made": _now(), "seed": int(seed), "asked": int(n), "drawn": int(len(out)), "data": data,
            "max_per_image": int(max_per_image), "include_saturated": bool(include_saturated),
            "per_stratum": {k: int(v) for k, v in out["stratum"].value_counts().sort_index().items()},
            "available_per_stratum": {k: int(len(g)) for k, g in pools.items()}}
    (d / "sample_info.yaml").write_text(yaml.safe_dump(info, sort_keys=False, allow_unicode=True), encoding="utf-8")
    Review(ws, reviewer).log("", "sample", "", "made", "", f"{len(out)} EBs, seed {seed}",
                             f"{len(pools)} strata, max {max_per_image} per image")
    return out


# ------------------------------------------------------------------------------------------ the store
class Review:
    """The review state of one workspace. Every change goes through :meth:`set_eb` / :meth:`set_cell`,
    which save at once and add a line to the audit log."""

    def __init__(self, ws, reviewer: str | None = None):
        self.ws = ws
        self.dir = Path(ws.root) / REVIEW_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self._reviewer = reviewer
        self._seen: dict[str, tuple | None] = {}
        self._load()

    def _load(self):
        for name in ("ebs.csv", "cells.csv"):
            self._seen[name] = self._stamp(name)
        self.ebs = self._read("ebs.csv", EB_COLUMNS)
        self.cells = self._read("cells.csv", CELL_COLUMNS, CELL_ALIASES)
        self._eb_idx = self._cell_idx = None

    def _stamp(self, name: str) -> tuple | None:
        f = self.dir / name
        if not f.exists():
            return None
        s = f.stat()
        return s.st_mtime_ns, s.st_size

    def _sync(self):
        """Read the files again if something else wrote them since (a measurement that renumbered the marks, a
        reset, another window), so a change here never writes an old copy over them."""
        if getattr(self, "_held", None) is None and any(self._stamp(k) != v for k, v in self._seen.items()):
            self._load()

    def _read(self, name, cols, aliases: dict | None = None) -> pd.DataFrame:
        f = self.dir / name
        t = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame(columns=cols)
        t = t.rename(columns={k: v for k, v in (aliases or {}).items() if k in t and v not in t})
        for c in cols:
            if c not in t:
                t[c] = ""
        return t[cols + [c for c in t if c not in cols]].astype(str)

    # -------------------------------------------------------------- who
    @property
    def reviewer(self) -> str:
        if self._reviewer:
            return self._reviewer
        r = self.ws.settings.get("reviewer")
        if r:
            return str(r)
        try:
            return getpass.getuser()
        except Exception:  # noqa: BLE001
            return "unknown"

    @reviewer.setter
    def reviewer(self, name: str):
        self._reviewer = name.strip() or None
        self.ws.save_settings(reviewer=self._reviewer or "")

    # -------------------------------------------------------------- the log
    @property
    def log_path(self) -> Path:
        return self.dir / "audit_log.csv"

    def log(self, image_id, obj, ident, field, old, new, note: str = ""):
        if getattr(self, "_held", None) is not None:
            self._held.append((image_id, obj, ident, field, old, new, note))
            return
        self.log_many([(image_id, obj, ident, field, old, new, note)])

    def many(self):
        """``with review.many(): ...``: many changes, saved and logged once at the end (fast)."""
        from contextlib import contextmanager

        @contextmanager
        def held():
            self._sync()
            self._held = []
            try:
                yield self
            finally:
                entries, self._held = self._held, None
                self._save_ebs()
                self._save_cells()
                self.log_many(entries)

        return held()

    def log_many(self, entries):
        """Append several audit lines at once: ``(image_id, object, id, field, old, new, note)`` each."""
        import csv

        entries = list(entries)
        if not entries:
            return
        new_file = not self.log_path.exists()
        now, who = _now(), self.reviewer
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(LOG_COLUMNS)
            for image_id, obj, ident, field, old, new, note in entries:
                w.writerow([now, who, image_id, obj, ident, field, _s(old), _s(new), note])

    def audit_log(self) -> pd.DataFrame:
        if not self.log_path.exists():
            return pd.DataFrame(columns=LOG_COLUMNS)
        return pd.read_csv(self.log_path, dtype=str, keep_default_na=False)

    # -------------------------------------------------------------- EBs
    def _eb_index(self, image_id, mark, data="raw"):
        if getattr(self, "_eb_idx", None) is None or len(self._eb_idx_n) != 1 or self._eb_idx_n[0] != len(self.ebs):
            m = pd.to_numeric(self.ebs["mark"], errors="coerce")
            self._eb_idx = {(str(i), str(d), int(k)): j for j, (i, d, k) in
                            enumerate(zip(self.ebs["image_id"].astype(str), self.ebs["data"].astype(str), m)) if pd.notna(k)}
            self._eb_idx_n = [len(self.ebs)]
        j = self._eb_idx.get((str(image_id), str(data), int(mark)))
        return self.ebs.index[j] if j is not None else None

    def eb(self, image_id, mark, data="raw") -> dict:
        i = self._eb_index(image_id, mark, data)
        return {} if i is None else {k: ("" if _blank(v) else v) for k, v in self.ebs.loc[i].items()}

    def set_eb(self, image_id, mark, field: str, value, data: str = "raw", note: str = "", row: pd.Series | None = None,
               **extra):
        """Set one review of one EB (``quality``, ``mic``, ``selection`` or ``note``; ``""`` clears it) and log it.
        ``row`` (its FIJIDTAcc row) stores the mark's position, so a re-measured, renumbered image can be
        caught; ``extra`` holds the fixed selection's ``threshold``, ``area_um2``, ``mean`` and, when the
        reviewer moved it, its ``slice`` and centre (``center_x``, ``center_y``, ImageJ pixels)."""
        if field not in EB_FIELDS:
            raise ValueError(f"unknown EB review {field!r}; one of {list(EB_FIELDS)}")
        allowed = EB_FIELDS[field]
        value = _s(value)
        if allowed and value and value not in allowed:
            raise ValueError(f"{field} must be one of {allowed} (or empty), not {value!r}")
        self._sync()
        i = self._eb_index(image_id, mark, data)
        if i is None:
            i = len(self.ebs)
            self.ebs.loc[i] = {c: "" for c in self.ebs.columns} | {"image_id": str(image_id), "data": data,
                                                                     "mark": str(int(mark))}
        if row is not None:
            for c, k in (("user_x", "User X"), ("user_y", "User Y"), ("user_slice", "User Slice")):
                if k in row and _blank(self.ebs.at[i, c]) and not _blank(row[k]):
                    self.ebs.at[i, c] = str(row[k])
        old = _s(self.ebs.at[i, field])
        changed = old != value
        self.ebs.at[i, field] = value
        for k, v in extra.items():
            old_k = _s(self.ebs.at[i, k]) if k in self.ebs else ""
            self.ebs[k] = self.ebs[k] if k in self.ebs else ""
            self.ebs.at[i, k] = _s(v)
            if _s(v) != old_k:
                self.log(image_id, "EB", f"{data} mark {int(mark)}", k, old_k, v, note)
        if field == "selection" and value in ("ok", ""):
            for k in FIX_KEYS:
                if k in self.ebs:
                    if not _blank(self.ebs.at[i, k]):  # the log keeps the fix that was taken away
                        self.log(image_id, "EB", f"{data} mark {int(mark)}", k, self.ebs.at[i, k], "", note)
                    self.ebs.at[i, k] = ""
        self.ebs.at[i, "reviewer"] = self.reviewer
        self.ebs.at[i, "updated"] = _now()
        self._save_ebs()
        if changed:
            self.log(image_id, "EB", f"{data} mark {int(mark)}", field, old, value, note)

    def _save_ebs(self):
        if getattr(self, "_held", None) is not None:
            return
        self._write("ebs.csv", self.ebs)

    def _save_cells(self):
        if getattr(self, "_held", None) is not None:
            return
        self._write("cells.csv", self.cells)

    def _write(self, name: str, t: pd.DataFrame):
        """Written beside the file, then swapped in: a crash halfway never leaves half a review file."""
        tmp = self.dir / f"{name}.tmp"
        t.to_csv(tmp, index=False)
        tmp.replace(self.dir / name)
        self._seen[name] = self._stamp(name)

    # -------------------------------------------------------------- redrawn selections
    def selections_path(self, image_id) -> Path:
        return Path(self.ws.root) / "images" / str(image_id) / "review_selections.npz"

    def save_selection(self, image_id, mark, mask: np.ndarray, origin: tuple[int, int], slice_: int, data="raw"):
        """Keep a redrawn outline: ``mask`` (box-sized, bool), its top-left ``origin`` (x, y, 0-based pixels)
        and 1-based ``slice_``."""
        f = self.selections_path(image_id)
        have = dict(np.load(f)) if f.exists() else {}
        have[f"{data}_{int(mark)}"] = np.asarray(mask, bool)
        have[f"{data}_{int(mark)}_where"] = np.array([origin[0], origin[1], slice_], int)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **have)

    def load_selection(self, image_id, mark, data="raw"):
        """(mask, (x0, y0), slice) of a redrawn outline, or None."""
        f = self.selections_path(image_id)
        if not f.exists():
            return None
        z = np.load(f)
        k = f"{data}_{int(mark)}"
        if k not in z:
            return None
        x0, y0, sl = (int(v) for v in z[k + "_where"])
        return z[k], (x0, y0), sl

    # -------------------------------------------------------------- cells
    def _cell_index(self, image_id, cell):
        if getattr(self, "_cell_idx", None) is None or self._cell_idx_n != len(self.cells):
            m = pd.to_numeric(self.cells["cell"], errors="coerce")
            self._cell_idx = {(str(i), int(k)): j for j, (i, k) in enumerate(zip(self.cells["image_id"].astype(str), m))
                              if pd.notna(k)}
            self._cell_idx_n = len(self.cells)
        j = self._cell_idx.get((str(image_id), int(cell)))
        return self.cells.index[j] if j is not None else None

    def cell(self, image_id, cell) -> dict:
        """The cell's review; the counts are under ``macs`` / ``mics`` / ``mitotic`` and also ``macronuclei`` /
        ``micronuclei`` / ``mitotic_mics``."""
        i = self._cell_index(image_id, cell)
        if i is None:
            return {}
        out = {k: ("" if _blank(v) else v) for k, v in self.cells.loc[i].items()}
        out.update({old: out.get(new, "") for old, new in CELL_ALIASES.items()})
        return out

    def set_cell(self, image_id, cell, field: str, value, note: str = ""):
        """Set one review of one cell (``keep``, ``outline``, ``macs``, ``mics``, ``mitotic``, ``note``) and log it.
        ``macronuclei`` / ``micronuclei`` / ``mitotic_mics`` are taken for ``macs`` / ``mics`` / ``mitotic``."""
        field = CELL_ALIASES.get(field, field)
        if field not in CELL_FIELDS:
            raise ValueError(f"unknown cell review {field!r}; one of {list(CELL_FIELDS)}")
        allowed = CELL_FIELDS[field]
        value = _s(value)
        if allowed and value and value not in allowed:
            raise ValueError(f"{field} must be one of {allowed} (or empty), not {value!r}")
        if field in ("macs", "mics", "mitotic") and value:
            value = str(int(float(value)))
        self._sync()
        i = self._cell_index(image_id, cell)
        if i is None:
            i = len(self.cells)
            self.cells.loc[i] = {c: "" for c in self.cells.columns} | {"image_id": str(image_id), "cell": str(int(cell))}
        old = _s(self.cells.at[i, field])
        self.cells.at[i, field] = value
        self.cells.at[i, "reviewer"] = self.reviewer
        self.cells.at[i, "updated"] = _now()
        self._save_cells()
        if old != value:
            self.log(image_id, "cell", f"cell {int(cell)}", field, old, value, note)

    # -------------------------------------------------------------- what to review
    def sample(self) -> pd.DataFrame:
        f = self.dir / "sample.csv"
        return pd.read_csv(f, dtype={"image_id": str}) if f.exists() else pd.DataFrame(
            columns=["image_id", "data", "mark", "stratum", "order"])

    def image_path(self, image_id) -> Path | None:
        m = self.ws.manifest()
        hit = m[m["image_id"].astype(str) == str(image_id)]
        return Path(hit["image_path"].iloc[0]) if len(hit) else None

    def _image_results(self, image_id, data="raw") -> pd.DataFrame:
        name = "results.csv" if data == "raw" else f"results_{data}.csv"
        f = Path(self.ws.root) / "images" / str(image_id) / name
        return pd.read_csv(f) if f.exists() else pd.DataFrame()

    def _marks_cells(self, image_id) -> pd.DataFrame:
        f = Path(self.ws.root) / "images" / str(image_id) / "marks_cells.csv"
        return pd.read_csv(f) if f.exists() else pd.DataFrame()

    def queue(self, scope="sample", data: str = "raw") -> pd.DataFrame:
        """The EBs to review, one row each: FIJIDTAcc's row, ``image_id``, ``stratum``, the EB's cell and
        whether it is over a MAC, and the review so far. ``scope``: ``"sample"``, or a list of image ids
        (every measured EB of those images)."""
        if isinstance(scope, str) and scope == "sample":
            want = self.sample()
            ids = list(dict.fromkeys(want["image_id"].astype(str)))
        else:
            ids = [str(i) for i in scope]
            want = None
        st = strata(self.ws, ids)
        frames = []
        for iid in ids:
            t = self._image_results(iid, data)
            if t.empty:
                continue
            t.insert(0, "image_id", iid)
            t["stratum"] = st.get(iid, "")
            t["duplicate_of"] = duplicates(t)
            mc = self._marks_cells(iid)
            if len(mc) and {"x", "y"} <= set(mc) and {"User X", "User Y"} <= set(t):
                key = lambda a, b: (np.round(a.astype(float), 1).astype(str) + "," + np.round(b.astype(float), 1).astype(str))  # noqa: E731
                mc = mc.assign(_k=key(mc["x"], mc["y"])).drop_duplicates("_k").set_index("_k")
                k = key(t["User X"], t["User Y"])
                for c in ("cell", "over_mac", "um_to_mac"):
                    if c in mc:
                        t[c] = k.map(mc[c]).values
            frames.append(t)
        if not frames:
            return pd.DataFrame()
        q = pd.concat(frames, ignore_index=True)
        if want is not None:
            w = want[want["data"].astype(str) == data][["image_id", "mark", "order"]].rename(columns={"mark": "Mark"})
            q = q.merge(w.astype({"image_id": str}), on=["image_id", "Mark"], how="inner").sort_values("order")
        q = q.reset_index(drop=True)
        q["data"] = data
        return self.with_reviews(q)

    def with_reviews(self, results: pd.DataFrame) -> pd.DataFrame:
        """Results rows (with ``image_id``, ``Mark``, ``data``) plus the review columns and the final call."""
        t = results.copy()
        if "data" not in t:
            t["data"] = "raw"
        r = self.ebs.rename(columns={"mark": "Mark"}).copy()
        r["Mark"] = pd.to_numeric(r["Mark"], errors="coerce")
        r = r.dropna(subset=["Mark"]).astype({"Mark": int, "image_id": str, "data": str})
        for c in ("slice", "center_x", "center_y"):  # review files from before a selection could move
            if c not in r:
                r[c] = ""
        cols = {"quality": "Quality review", "mic": "MIC review", "selection": "Selection review",
                "threshold": "Reviewed Threshold", "area_um2": "Reviewed Area", "mean": "Reviewed Mean",
                "slice": "Reviewed Slice", "center_x": "Reviewed Center X", "center_y": "Reviewed Center Y",
                "note": "Review note", "reviewer": "Reviewer", "updated": "Reviewed at",
                "user_x": "_rx", "user_y": "_ry"}
        t = t.astype({"image_id": str}).merge(r[["image_id", "data", "Mark", *cols]].rename(columns=cols),
                                              on=["image_id", "data", "Mark"], how="left")
        for c in cols.values():
            t[c] = t[c].where(t[c].notna(), "")
        # a re-measured image may number its marks differently: flag reviews whose mark moved
        if {"User X", "User Y"} <= set(t):
            rx, ry = pd.to_numeric(t["_rx"], errors="coerce"), pd.to_numeric(t["_ry"], errors="coerce")
            off = np.hypot(rx - t["User X"].astype(float), ry - t["User Y"].astype(float))
            other = rx.notna() & (off > MOVED_PX)  # another EB now has this number: the review is not of it
            for c in cols.values():
                if c not in ("_rx", "_ry"):
                    t[c] = t[c].where(~other, "")
            t["Review note"] = np.where(other, "review of another EB (marks renumbered): not used", np.where(
                rx.notna() & (off > 1.0), "mark moved since review: check", t["Review note"]))
        auto = t["Quality"].astype(str)
        fiji = t["FIJIDTAcc Quality"].astype(str) if "FIJIDTAcc Quality" in t else auto
        fiji = fiji.where(fiji.notna() & ~fiji.isin(["", "nan"]), auto)  # an image without the MIC check has none
        q, mic = t["Quality review"].astype(str), t["MIC review"].astype(str)
        final = np.where(q.isin(QUALITY), q, np.where(mic == "MIC", "B", np.where(mic == "not MIC", fiji, auto)))
        t["Reviewed Quality"] = final
        t["reviewed"] = (q.isin(QUALITY) | mic.isin(MIC) | t["Selection review"].astype(str).isin(SELECTION))
        area = pd.to_numeric(t["Reviewed Area"], errors="coerce")
        t["Final Area"] = area.where(area.notna(), pd.to_numeric(t.get("Area"), errors="coerce"))
        for c in ("Slice", "Center X", "Center Y"):  # where the measured selection is (moved in review or FIJIDTAcc's)
            v = pd.to_numeric(t[f"Reviewed {c}"], errors="coerce")
            t[f"Final {c}"] = v.where(v.notna(), pd.to_numeric(t.get(c), errors="coerce"))
        if "Selection check" not in t:  # from 'ebmn review checks' (empty when it was never run)
            ch = saved_checks(self.ws, t["image_id"].unique())
            if len(ch):
                ch = ch.astype({"Mark": int, "data": str})[["image_id", "data", "Mark", "Selection check"]]
                t = t.merge(ch, on=["image_id", "data", "Mark"], how="left")
                t["Selection check"] = t["Selection check"].fillna("").astype(str)
        return t.drop(columns=["_rx", "_ry"])

    def reviewed_results(self) -> pd.DataFrame:
        """Every measured EB of the workspace with its review and final call. Saved slim as
        ``results/reviewed_results.csv`` (:func:`slim_results`: one row per EB, no per-slice columns; who
        reviewed what and when stays in ``review/ebs.csv`` and the audit log). Returns the full table."""
        res = self.ws.collect_results()
        if res.empty:
            return res
        t = self.with_reviews(res)
        out = Path(self.ws.root) / "results"
        out.mkdir(parents=True, exist_ok=True)
        slim_results(t).to_csv(out / "reviewed_results.csv", index=False)
        return t

    def cells_queue(self, image_ids) -> pd.DataFrame:
        """Saved cells of these images, with their reviews and the final counts (``*_final``)."""
        frames = []
        for iid in image_ids:
            f = Path(self.ws.root) / "images" / str(iid) / "cells.csv"
            if f.exists():
                c = pd.read_csv(f)
                c.insert(0, "image_id", str(iid))
                frames.append(c)
        if not frames:
            return pd.DataFrame()
        t = pd.concat(frames, ignore_index=True)
        r = self.cells.copy()
        r["cell"] = pd.to_numeric(r["cell"], errors="coerce")
        r = r.dropna(subset=["cell"]).astype({"cell": int, "image_id": str})
        cols = {"keep": "Keep review", "outline": "Outline review", "macs": "MACs review",
                "mics": "MICs review", "mitotic": "Mitotic MICs review", "note": "Review note", "reviewer": "Reviewer",
                "updated": "Reviewed at"}
        t = t.merge(r[["image_id", "cell", *cols]].rename(columns=cols), on=["image_id", "cell"], how="left")
        for c in cols.values():
            t[c] = t[c].where(t[c].notna(), "")
        for c, rc in (("macronuclei", "MACs review"), ("micronuclei", "MICs review"),
                      ("mitotic_mics", "Mitotic MICs review")):
            base = pd.to_numeric(t[c], errors="coerce") if c in t else pd.Series(np.nan, index=t.index)
            t[f"{c}_final"] = pd.to_numeric(t[rc], errors="coerce").where(lambda s: s.notna(), base)
        flagged = t["flag"].fillna("").astype(str) != "" if "flag" in t else pd.Series(False, index=t.index)
        keep = t["Keep review"].astype(str)
        t["counted"] = np.where(keep == "keep", True, np.where(keep == "exclude", False, ~flagged))
        return t

    def reviewed_cells(self, results: pd.DataFrame | None = None) -> pd.DataFrame:
        """Every saved cell with its review, final MAC/MIC counts and good EBs by the *reviewed* calls
        (``ebs_good_reviewed``), saved as ``results/reviewed_cells.csv``. ``results``: :meth:`reviewed_results`,
        if they are known already."""
        import tifffile

        root = Path(self.ws.root) / "images"
        ids = sorted(p.parent.name for p in root.glob("*/cells.csv"))
        t = self.cells_queue(ids)
        if t.empty:
            return t
        t["ebs_good_reviewed"] = pd.NA
        good = self._good_marks(ids, results)
        rows = t.groupby("image_id", sort=False).indices
        cell, counts = t["cell"].astype(int).to_numpy(), t["ebs_good_reviewed"].to_numpy(dtype=object, copy=True)
        for iid in ids:
            f = root / iid / "cells.tif"
            if iid not in good or iid not in rows or not f.exists():
                continue
            n = _marks_per_cell(good[iid], tifffile.imread(f))
            counts[rows[iid]] = [int(n[c]) if c < len(n) else 0 for c in cell[rows[iid]]]
        t["ebs_good_reviewed"] = counts
        out = Path(self.ws.root) / "results"
        out.mkdir(parents=True, exist_ok=True)
        slim_cells(t).to_csv(out / "reviewed_cells.csv", index=False)
        return t

    def _good_marks(self, image_ids, results: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
        """Measured images -> the marks (``User X``, ``User Y``) of their EBs that are good by the reviewed calls."""
        need = {"User X", "User Y"}
        if results is None:
            use = need | {"Mark", "Quality", "FIJIDTAcc Quality"}
            frames, measured = [], []
            for iid in image_ids:
                r = self._image_results(iid)
                if r.empty or not need <= set(r):
                    continue
                measured.append(iid)
                frames.append(r[[c for c in r if c in use]].assign(image_id=str(iid), data="raw", **{"Selection check": ""}))
            if not frames:
                return {}
            results = self.with_reviews(pd.concat(frames, ignore_index=True))
        elif not len(results) or not need <= set(results):
            return {}
        r = results[results["data"] == "raw"]
        r = r.loc[r["User X"].notna() & r["User Y"].notna(), ["image_id", "User X", "User Y", "Reviewed Quality"]]
        return {str(iid): e[e["Reviewed Quality"] == "G"] for iid, e in r.groupby("image_id", sort=False)}

    # -------------------------------------------------------------- counts
    def counts(self, results: pd.DataFrame | None = None, cells: pd.DataFrame | None = None):
        """Everything counted, after review: one row per image and one per group (each group with its subgroups'
        images). Cells found / counted / excluded (with the notes given), EBs measured / G / B / S by the
        reviewed calls, calls changed in review, selections fixed and flagged, and MACs, MICs and mitotic MICs
        in the counted cells. Saved as ``results/review_counts_images.csv`` and ``review_counts_groups.csv``.
        Returns (per image, per group)."""
        from .groups import Groups

        t = self.reviewed_results() if results is None else results
        c = self.reviewed_cells(t if results is None else None) if cells is None else cells
        c = slim_cells(c).assign(**({"Keep review": c["Keep review"].astype(str)} if "Keep review" in c else {})) if len(c) else c
        ids = (set(t["image_id"].astype(str)) if len(t) else set()) | (set(c["image_id"].astype(str)) if len(c) else set())
        try:
            g = Groups(self.ws.root)
        except Exception:  # noqa: BLE001 - no groups yet
            g = None
        rows = []
        used = ["image_id", "Reviewed Quality", "Quality", "FIJIDTAcc Quality", "Selection review", "Selection check", "reviewed"]
        t = t[[k for k in used if k in t]]  # not FIJIDTAcc's ~100 per-slice columns
        t_of = dict(iter(t.groupby(t["image_id"].astype(str), sort=False))) if len(t) else {}
        c_of = dict(iter(c.groupby(c["image_id"].astype(str), sort=False))) if len(c) else {}
        for iid in sorted(ids):
            e = t_of.get(iid, t.iloc[:0])
            q = e["Reviewed Quality"].astype(str) if len(e) else pd.Series(dtype=str)
            fq = e["Quality"].astype(str) if len(e) else q
            if "FIJIDTAcc Quality" in e:  # empty for an image measured without the MIC check
                fq = e["FIJIDTAcc Quality"].where(e["FIJIDTAcc Quality"].notna(), fq).astype(str)
            cc = c_of.get(iid, c.iloc[:0])
            counted = cc[cc["counted"].astype(bool)] if len(cc) else cc
            excl = cc[~cc["counted"].astype(bool)] if len(cc) else cc
            by_hand = excl[excl.get("Keep review", pd.Series("", index=excl.index)).astype(str) == "exclude"] if len(excl) else excl
            notes = sorted({str(n) for col in ("note", "flag") for n in excl.get(col, []) if str(n) not in ("", "nan")})
            sel = e["Selection review"].astype(str) if "Selection review" in e else pd.Series("", index=e.index)
            chk = e["Selection check"].astype(str) if "Selection check" in e else None

            def total(col, counted=counted):
                return int(pd.to_numeric(counted[col], errors="coerce").fillna(0).sum()) if col in counted else 0

            rows.append({
                "image_id": iid, "groups": "; ".join(g.groups_of(iid)) if g else "",
                "cells_found": len(cc), "cells_counted": len(counted), "cells_excluded": len(excl),
                "cells_excluded_in_review": len(by_hand), "cells_reviewed": int(cc["reviewed"].astype(bool).sum()) if len(cc) else 0,
                "why_excluded": "; ".join(notes),
                "ebs_measured": len(e), "ebs_G": int((q == "G").sum()), "ebs_B": int((q == "B").sum()),
                "ebs_S": int((q == "S").sum()), "ebs_reviewed": int(e["reviewed"].astype(bool).sum()) if len(e) else 0,
                "ebs_call_changed": int(((q != fq) & q.isin(QUALITY)).sum()) if len(e) else 0,
                "selections_fixed": int(sel.isin(["threshold", "redrawn"]).sum()),
                "selections_look_wrong": int((chk != "").sum()) if chk is not None else pd.NA,
                "ebs_good_in_counted_cells": total("ebs_good"), "macs": total("macronuclei"),
                "mics": total("micronuclei"), "mitotic_mics": total("mitotic_mics"),
            })
        per_image = pd.DataFrame(rows)
        per_group = []
        if g is not None and len(per_image):
            num = [k for k in per_image.columns if k not in ("image_id", "groups", "why_excluded")]
            for path in g.paths:
                members = set(g.images(path))
                part = per_image[per_image["image_id"].isin(members)]
                if part.empty:
                    continue
                row = {"group": path, "images": len(part)}
                for k in num:
                    row[k] = pd.to_numeric(part[k], errors="coerce").sum(min_count=1)
                row["good_ebs_per_counted_cell"] = (row["ebs_good_in_counted_cells"] / row["cells_counted"]
                                                    if row["cells_counted"] else np.nan)
                per_group.append(row)
        per_group = pd.DataFrame(per_group)
        out = Path(self.ws.root) / "results"
        out.mkdir(parents=True, exist_ok=True)
        per_image.to_csv(out / "review_counts_images.csv", index=False)
        per_group.to_csv(out / "review_counts_groups.csv", index=False)
        return per_image, per_group

    # -------------------------------------------------------------- reviews follow renumbered marks and cells
    def follow_marks(self, image_id, new_of: dict[int, int | None], data: str = "raw") -> int:
        """The image's marks were renumbered (``new_of``: old mark -> new mark, None = deleted): reviews, redrawn
        outlines and the review sample follow. A deleted mark's review is dropped (the audit log keeps it).
        Returns the reviews moved or dropped."""
        if all(k == v for k, v in new_of.items()):
            return 0
        iid, n, entries = str(image_id), 0, []
        self._sync()
        m = pd.to_numeric(self.ebs["mark"], errors="coerce")
        mine = (self.ebs["image_id"] == iid) & (self.ebs["data"] == data) & m.notna()
        gone = []
        for i in self.ebs.index[mine]:
            old = int(m[i])
            new = new_of.get(old, old)
            if new == old:
                continue
            n += 1
            if new is None:
                gone.append(i)
            else:
                self.ebs.at[i, "mark"] = str(new)
            entries.append((iid, "EB", f"{data} mark {old}", "mark", old, _s(new),
                            "mark deleted: its review dropped" if new is None else "marks renumbered: the review follows"))
        if n:
            self.ebs = self.ebs.drop(index=gone).reset_index(drop=True)
            self._eb_idx = None
            self._save_ebs()
            self.log_many(entries)
        f = self.selections_path(iid)
        if f.exists():
            with np.load(f) as z:
                have = dict(z)
            out = {}
            for k, v in have.items():
                d, _, rest = k.partition("_")
                mark, _, tail = rest.partition("_")
                new = new_of.get(int(mark), int(mark)) if d == data else int(mark)
                if new is not None:
                    out[f"{d}_{new}" + (f"_{tail}" if tail else "")] = v
            np.savez_compressed(f, **out)
        s = self.sample()
        here = (s["image_id"].astype(str) == iid) & (s["data"].astype(str) == data) if len(s) else None
        if here is not None and here.any():
            to = s.loc[here, "mark"].astype(int).map(lambda k: new_of.get(k, k))
            s = s.drop(index=to.index[to.isna()])
            to = to.dropna().astype(int)
            s.loc[to.index, "mark"] = to
            s.to_csv(self.dir / "sample.csv", index=False)
        return n

    def follow_cells(self, image_id, old: np.ndarray, new: np.ndarray) -> int:
        """The image's cells were saved again with other numbers (``old`` / ``new`` label images): each cell's
        review goes with the cell, found by overlap. A cell that is gone loses its review (the audit log keeps
        it). Returns the reviews moved or dropped."""
        iid = str(image_id)
        self._sync()
        m = pd.to_numeric(self.cells["cell"], errors="coerce")
        mine = self.cells.index[(self.cells["image_id"] == iid) & m.notna()]
        if not len(mine) or np.shape(old) != np.shape(new) or np.array_equal(old, new):
            return 0
        found = []
        for i in mine:
            c = int(m[i])
            over = np.bincount(np.asarray(new)[np.asarray(old) == c].ravel().astype(int), minlength=1)
            over[0] = 0
            best = int(np.argmax(over))
            if c < len(over) and over[c] == over[best]:
                best = c
            found.append((i, c, best, int(over[best])))
        taken: dict[int, int] = {}
        for i, _c, best, k in sorted(found, key=lambda x: -x[3]):  # two cells made one: the bigger part's review
            if k:
                taken.setdefault(best, i)
        n, entries, gone = 0, [], []
        for i, c, best, _k in found:
            stays = taken.get(best) == i
            if stays and best == c:
                continue
            n += 1
            if stays:
                self.cells.at[i, "cell"] = str(best)
            else:
                gone.append(i)
            entries.append((iid, "cell", f"cell {c}", "cell", c, best if stays else "",
                            "cells renumbered: the review follows" if stays else "cell gone: its review dropped"))
        if n:
            self.cells = self.cells.drop(index=gone).reset_index(drop=True)
            self._cell_idx = None
            self._save_cells()
            self.log_many(entries)
        return n

    def good_per_cell(self, image_id, labels: np.ndarray) -> np.ndarray | None:
        """Good EBs in each cell (index = cell number) by the *reviewed* calls; None if not measured."""
        good = self._good_marks([image_id]).get(str(image_id))
        return _marks_per_cell(good, labels) if good is not None else None

    # -------------------------------------------------------------- "All good"
    def accept_ebs(self, rows: pd.DataFrame, note: str = "All good") -> int:
        """Confirm the automatic calls of these EBs (rows of :meth:`queue`) in one go: quality = the automatic
        call (FIJIDTAcc's, made B by the MIC check), selection = ok, and MIC confirmed where the MIC check
        flagged one. Only reviews not made yet are set (a reviewer's own call is never overwritten); saturated
        EBs (S) are left for the reviewer. Every change is logged with ``note``. Returns the EBs changed."""
        n = 0
        with self.many():
            for _, r in rows.iterrows():
                iid, mark, data = str(r["image_id"]), int(r["Mark"]), str(r.get("data", "raw") or "raw")
                cur = self.eb(iid, mark, data)
                auto = str(r.get("Quality", ""))
                did = False
                sure = auto in ("G", "B")  # S can come from a bright MAC beside the EB: the reviewer decides
                if not cur.get("quality") and sure:
                    self.set_eb(iid, mark, "quality", auto, data, note, row=r)
                    did = True
                if not cur.get("selection") and sure:
                    self.set_eb(iid, mark, "selection", "ok", data, note, row=r)
                    did = True
                if not cur.get("mic") and str(r.get("MIC check", "") or "").startswith("MIC"):
                    self.set_eb(iid, mark, "mic", "MIC", data, note, row=r)
                    did = True
                n += did
        return n

    def accept_cells(self, rows: pd.DataFrame, note: str = "All good") -> tuple[int, int]:
        """Confirm the automatic cells (rows of :meth:`cells_queue`): unflagged cells with no review yet are
        kept with their outline ok. A cell touching the image edge is not a whole cell: it is excluded
        (:data:`EDGE_NOTE`; left out of EBs per cell, its EBs' own calls untouched) unless the reviewer already
        decided. Other flagged cells (2 MACs, large...) and cells at 0 MACs or 0 MICs are left for the reviewer.
        Returns (cells changed, flagged cells left)."""
        n = left = 0
        with self.many():
            for _, r in rows.iterrows():
                iid, cell = str(r["image_id"]), int(r["cell"])
                cur = self.cell(iid, cell)
                flag = str(r.get("flag", "") or "")
                if flag.startswith(EDGE_FLAG):
                    if not cur.get("keep"):
                        self.set_cell(iid, cell, "keep", "exclude", f"{note}: {EDGE_NOTE}")
                        if not cur.get("note"):
                            self.set_cell(iid, cell, "note", EDGE_NOTE, note)
                        n += 1
                    continue
                mics = cur.get("mics", "")
                mics = mics if str(mics) not in ("", "nan") else r.get("micronuclei", 1)
                no_mic = str(mics) not in ("", "nan") and float(mics) == 0
                # every cell has a MAC and a MIC: 0 of either is for the reviewer to look at again
                if (flag and flag != "nan") or str(cur.get("macs", "")) == "0" or no_mic:
                    left += not cur.get("keep")
                    continue
                did = False
                if not cur.get("keep"):
                    self.set_cell(iid, cell, "keep", "keep", note)
                    did = True
                if not cur.get("outline"):
                    self.set_cell(iid, cell, "outline", "ok", note)
                    did = True
                n += did
        return n, left

    # -------------------------------------------------------------- cell numbers after an edit
    def cell_edited(self, image_id, cell: int, what: str, other: int | None = None, new: int | None = None):
        """Log a cell edit (``what``: grown, shrunk, redrawn, merged, split, deleted) and keep the reviews
        right: the outline review becomes ``fixed``; a merged-away or deleted cell's review row is dropped
        (the log keeps it); the new half of a split cell starts without a review. After a split or merge it is
        another cell, so keep / exclude and the counts set by hand are cleared (logged) and show as found."""
        detail = {"merged": f"cell {other} merged into it", "split": f"new cell {new}"}.get(what, "")
        with self.many():
            self.log(image_id, "cell", f"cell {int(cell)}", "edit", "", what, detail)
            if what == "deleted":
                self._drop_cell(image_id, cell)
                return
            if other is not None and what == "merged":
                self._drop_cell(image_id, other)
            if what in ("split", "merged"):
                cur = self.cell(image_id, cell)
                for k in ("keep", "macs", "mics", "mitotic"):
                    if cur.get(k):
                        self.set_cell(image_id, cell, k, "", what)
            self.set_cell(image_id, cell, "outline", "fixed", what)

    def cells_painted(self, image_id, old: np.ndarray, new: np.ndarray, skip=()) -> list[int]:
        """Outlines were changed by hand on the whole label image, numbers kept: every changed cell is logged and
        its outline review becomes ``fixed`` (a cell painted away loses its review). Returns the changed cells."""
        old, new = np.asarray(old), np.asarray(new)
        if old.shape != new.shape:
            return []
        diff = old != new
        before, after = set(np.unique(old).tolist()) - {0}, set(np.unique(new).tolist()) - {0}
        changed = sorted((set(old[diff].tolist()) | set(new[diff].tolist())) - {0} - set(skip))
        for c in changed:
            self.cell_edited(image_id, c, "deleted" if c not in after else "redrawn" if c in before else "added")
        return changed

    def _drop_cell(self, image_id, cell):
        i = self._cell_index(image_id, cell)
        if i is not None:
            self.cells = self.cells.drop(index=i).reset_index(drop=True)
            self._cell_idx = None

    # -------------------------------------------------------------- outputs
    def export_labels(self, dst: str | Path | None = None, group_level: int | None = None) -> Path:
        """The answer key for ``ebmn tune fijidtacc --labels``: one row per EB whose quality was reviewed
        (``image_path``, ``x``, ``y``, ``slice`` = the user's mark, ``quality`` = the final call, ``group`` =
        the stratum, cut to ``group_level`` levels, e.g. 1 for the strain only). Saturated EBs (S) are left out:
        no setting can make them good or bad."""
        res = self.ws.collect_results()
        if res.empty:
            raise ValueError("nothing measured yet")
        t = self.with_reviews(res[res["data"] == "raw"])
        t = t[(t["Quality review"].isin(QUALITY) | t["MIC review"].isin(MIC)) & t["Reviewed Quality"].isin(["G", "B"])]
        if t.empty:
            raise ValueError("no EB is reviewed as G or B yet")
        st = strata(self.ws, sorted(t["image_id"].unique()))
        paths = {iid: self.image_path(iid) for iid in t["image_id"].unique()}
        group = t["image_id"].map(st)
        if group_level:
            group = group.map(lambda g: "/".join(str(g).split("/")[:group_level]))
        out = pd.DataFrame({"image_path": t["image_id"].map(lambda i: str(paths[i]) if paths[i] else "").values,
                            "x": t["User X"].astype(float).values, "y": t["User Y"].astype(float).values,
                            "slice": t["User Slice"].astype(int).values, "quality": t["Reviewed Quality"].values,
                            "group": group.values, "image_id": t["image_id"].values, "mark": t["Mark"].astype(int).values,
                            "fijidtacc_quality": t["Quality"].astype(str).values})
        missing = out["image_path"] == ""
        if missing.any():
            raise ValueError(f"{int(missing.sum())} reviewed EBs belong to images not in the manifest")
        dst = Path(dst) if dst else self.dir / "labels.csv"
        out.to_csv(dst, index=False)
        self.log("", "labels", "", "exported", "", str(dst), f"{len(out)} EBs")
        return dst

    def summary(self) -> dict:
        """How much was reviewed and changed, and how often FIJIDTAcc agreed with the reviewer
        (balanced accuracy and Cohen's kappa of its automatic call against the reviewed one)."""
        res = self.ws.all_results()  # as last collected (after each measurement): one file, not every image's
        t = self.with_reviews(res[res["data"] == "raw"]) if not res.empty else pd.DataFrame()
        out = {"ebs_measured": int(len(t))}
        if not t.empty:
            rq = t[t["Quality review"].isin(QUALITY)]
            out.update(ebs_reviewed=int(t["reviewed"].sum()), quality_reviewed=int(len(rq)),
                       flipped_G_to_B=int(((rq["Quality"] == "G") & (rq["Quality review"] == "B")).sum()),
                       flipped_B_to_G=int(((rq["Quality"] == "B") & (rq["Quality review"] == "G")).sum()),
                       called_S=int((rq["Quality review"] == "S").sum()),
                       mic_confirmed=int((t["MIC review"] == "MIC").sum()),
                       mic_rejected=int((t["MIC review"] == "not MIC").sum()),
                       selections_fixed=int(t["Selection review"].isin(["threshold", "redrawn"]).sum()),
                       selections_ok=int((t["Selection review"] == "ok").sum()))
            if len(rq):
                from .tune import quality_metrics

                m = quality_metrics(rq["Quality review"], rq["Quality"].astype(str))
                out.update(agreement=round(float((rq["Quality review"] == rq["Quality"]).mean()), 3),
                           balanced_accuracy=round(m["balanced_accuracy"], 3), kappa=round(m["kappa"], 3))
            s = self.sample()
            if len(s):
                done = t.merge(s.rename(columns={"mark": "Mark"})[["image_id", "Mark"]].astype({"image_id": str}),
                               on=["image_id", "Mark"])
                out.update(sample=int(len(s)), sample_reviewed=int(done["Quality review"].isin(QUALITY).sum()))
        c = self.cells
        out.update(cells_reviewed=int(len(c)), cells_excluded=int((c["keep"] == "exclude").sum()),
                   cell_outlines_fixed=int((c["outline"] == "fixed").sum()),
                   cell_counts_changed=int(((c["macs"].astype(str) != "") | (c["mics"].astype(str) != "")
                                             | (c["mitotic"].astype(str) != "")).sum()),
                   changes_logged=int(len(self.audit_log())))
        return out

    def summary_text(self) -> str:
        s = self.summary()
        parts = []
        if "sample" in s:
            parts.append(f"Sample: {s['sample_reviewed']} of {s['sample']} EBs reviewed.")
        if s.get("quality_reviewed"):
            parts.append(f"{s['quality_reviewed']} EB calls reviewed: {s['flipped_G_to_B']} G→B, {s['flipped_B_to_G']} B→G, "
                         f"{s['called_S']} saturated (S) "
                         f"(FIJIDTAcc agreed on {100 * s['agreement']:.0f}%, kappa {s['kappa']:.2f}).")
        if s.get("mic_confirmed") or s.get("mic_rejected"):
            parts.append(f"MIC check: {s['mic_confirmed']} confirmed, {s['mic_rejected']} not a MIC.")
        if s.get("selections_fixed") or s.get("selections_ok"):
            parts.append(f"Selections: {s['selections_ok']} ok, {s['selections_fixed']} fixed.")
        if s["cells_reviewed"]:
            parts.append(f"Cells: {s['cells_reviewed']} reviewed, {s['cells_excluded']} left out, "
                         f"{s['cell_outlines_fixed']} outlines fixed, {s['cell_counts_changed']} with nuclei counts changed.")
        parts.append(f"{s['changes_logged']} changes in the audit log.")
        return " ".join(parts)


def _marks_per_cell(marks: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """How many marks (``User X``, ``User Y``) lie in each cell (index = cell number)."""
    from . import cells as cells_mod

    n = int(labels.max()) + 1
    if not len(marks):
        return np.zeros(n, int)
    at = cells_mod._pixel(marks["User X"], marks["User Y"], labels.shape)
    if (labels[at] == 0).any():  # in no cell, or in a hole of one saved by an older version: cells are whole
        labels = cells_mod.fill_holes(labels)
    return np.bincount(labels[at], minlength=n)


def duplicates(t: pd.DataFrame) -> list:
    """For each EB of one image's results: the earlier mark that is the same EB (FIJIDTAcc's rule: exactly the
    same measured centre), else NA. FIJIDTAcc makes the later one bad, so the EB counts once."""
    if not {"Mark", "Center X", "Center Y"} <= set(t):
        return [pd.NA] * len(t)
    first: dict[tuple, int] = {}
    out: dict = {}
    s = t[["Mark", "Center X", "Center Y"]].sort_values("Mark")
    for i, mark, x, y in zip(s.index, s["Mark"], s["Center X"], s["Center Y"]):
        out[i] = pd.NA if pd.isna(x) or (x, y) not in first else first[x, y]
        first.setdefault((x, y), int(mark))
    return [out[i] for i in t.index]


def renumbered(old: pd.DataFrame, new: pd.DataFrame) -> dict[int, int | None]:
    """Old mark -> new mark after an image was measured again (two FIJIDTAcc tables): the mark at the same place
    (same slice first), else the mark with the same number if it was only nudged (``MOVED_PX``), else None."""
    need = {"Mark", "User X", "User Y"}
    if old is None or not len(old) or not need <= set(old) or not need <= set(new):
        return {}

    def rows(t):
        z = t["User Slice"] if "User Slice" in t else [0] * len(t)
        return {int(m): (float(x), float(y), s) for m, x, y, s in zip(t["Mark"], t["User X"], t["User Y"], z)}

    a, b = rows(old), rows(new)
    out: dict[int, int | None] = {}
    free = dict(b)

    def take(ok):
        for m, p in a.items():
            if m in out:
                continue
            hits = [k for k, q in free.items() if ok(m, p, k, q)]
            if hits:
                out[m] = m if m in hits else hits[0]
                free.pop(out[m])

    def at(p, q, r=1.0):
        return np.hypot(p[0] - q[0], p[1] - q[1]) <= r

    take(lambda m, p, k, q: m == k and at(p, q) and p[2] == q[2])
    take(lambda m, p, k, q: at(p, q) and p[2] == q[2])
    take(lambda m, p, k, q: at(p, q))
    take(lambda m, p, k, q: m == k and at(p, q, MOVED_PX))
    return {m: out.get(m) for m in a}


# ------------------------------------------------------------------------------------------ slim tables
RESULTS_SLIM = ["image_id", "data", "Label", "Mark", "Reviewed Quality", "Quality", "Final Area", "Area", "Mean",
                "Reviewed Mean", "circularity", "EB Threshold", "watershed", "Center X", "Center Y", "Slice",
                "Final Center X", "Final Center Y", "Final Slice", "Selection check",
                "User X", "User Y", "User Slice", "MIC check", "cell", "over_mac", "reviewed", "Quality review",
                "MIC review", "Selection review", "Review note"]
CELLS_SLIM = ["image_id", "cell", "x", "y", "area_um2", "length_um", "width_um", "macronuclei", "micronuclei",
              "mitotic_mics", "ebs_marked", "ebs_good", "ebs_over_mac", "counted", "flag", "reviewed", "note"]


def slim_results(t: pd.DataFrame) -> pd.DataFrame:
    """One row per EB with what statistics need: FIJIDTAcc's call (``Quality``) and the final one
    (``Reviewed Quality``), the final area, where it is, the MIC check, its cell and the reviews (empty when
    not reviewed). FIJIDTAcc's per-slice columns stay in ``results/all_results.csv``."""
    keep = [c for c in RESULTS_SLIM if c in t]
    return t[keep]


def slim_cells(t: pd.DataFrame) -> pd.DataFrame:
    """One row per cell with the *final* numbers: MAC / MIC counts (the reviewer's if set), good EBs by the
    reviewed calls, ``counted`` and ``reviewed``. The review itself (who, when, keep / outline) is in
    ``review/cells.csv`` and the audit log, so no column is repeated or mostly empty."""
    out = pd.DataFrame({"image_id": t["image_id"].astype(str), "cell": t["cell"].astype(int)})
    for c in ("x", "y", "area_um2", "length_um", "width_um"):
        if c in t:
            out[c] = t[c]
    for c in ("macronuclei", "micronuclei", "mitotic_mics"):
        if f"{c}_final" in t or c in t:
            out[c] = t[f"{c}_final"] if f"{c}_final" in t else t[c]
    if "ebs_marked" in t:
        out["ebs_marked"] = t["ebs_marked"]
    good = pd.to_numeric(t.get("ebs_good_reviewed"), errors="coerce") if "ebs_good_reviewed" in t else None
    base = pd.to_numeric(t.get("ebs_good"), errors="coerce") if "ebs_good" in t else pd.Series(np.nan, index=t.index)
    out["ebs_good"] = good.where(good.notna(), base) if good is not None else base
    if "ebs_over_mac" in t:
        out["ebs_over_mac"] = t["ebs_over_mac"]
    out["counted"] = t["counted"].astype(bool) if "counted" in t else True
    out["flag"] = t["flag"].fillna("").astype(str).replace("nan", "") if "flag" in t else ""
    rev = [c for c in ("Keep review", "Outline review", "MACs review", "MICs review", "Mitotic MICs review") if c in t]
    out["reviewed"] = (t[rev].astype(str) != "").any(axis=1) if rev else False
    out["note"] = t["Review note"].astype(str) if "Review note" in t else ""
    return out[[c for c in CELLS_SLIM if c in out]]


# ------------------------------------------------------------------------------------------ fixing a selection
def reselect(dapi, row: pd.Series, pixel_um: float, threshold: float, cfg: dict | None = None,
             z_um: float | None = None):
    """FIJIDTAcc's EB box at its slice, outlined again at ``threshold`` (same rules: the piece at the box
    centre, Watershed if FIJIDTAcc used it). Returns (mask, area µm², mean, origin (x0, y0))."""
    from . import explain

    v = explain.eb_view(dapi, row, pixel_um, cfg, z_um)
    ws_flag = bool(int(float(row.get("watershed", 0) or 0)))
    mask = explain.selection(v.box, float(threshold), ws_flag, pixel_um)
    return mask, float(mask.sum() * pixel_um**2), float(v.box[mask].mean()) if mask.any() else float("nan"), box_origin(row, v.box.shape[0])


def box_origin(row: pd.Series, n: int) -> tuple[int, int]:
    """Top-left (x0, y0) pixel of FIJIDTAcc's EB box (n x n) in the image, as :func:`ebmn.explain.eb_view` cuts it."""
    cx, cy = int(float(row["Center X"])), int(float(row["Center Y"]))
    return cx - n // 2, cy - n // 2


def measure_mask(dapi, row: pd.Series, mask: np.ndarray, pixel_um: float, cfg: dict | None = None,
                 z_um: float | None = None) -> tuple[float, float]:
    """Area (µm²) and mean of a drawn outline on FIJIDTAcc's EB box."""
    from . import explain

    v = explain.eb_view(dapi, row, pixel_um, cfg, z_um)
    mask = np.asarray(mask, bool)
    return float(mask.sum() * pixel_um**2), float(v.box[mask].mean()) if mask.any() else float("nan")


def moved_row(row: pd.Series, st: dict | None) -> pd.Series:
    """``row`` with the slice and centre a reviewer moved the selection to (``st`` = the EB's review); the
    row itself when it was not moved. Every picture and re-measure of a fixed selection goes through it."""
    if not st:
        return row
    out = row
    for k, col in (("slice", "Slice"), ("center_x", "Center X"), ("center_y", "Center Y")):
        v = st.get(k, "")
        if v is None or str(v) in ("", "nan"):
            continue
        if out is row:
            out = row.copy()
        out[col] = int(float(v)) if k == "slice" else float(v)
    return out


# ------------------------------------------------------------------------------------------ selection check
CHECK = {"tiny_um2": 0.25, "slice_gap": 3, "off_um": 1.5, "spot_ratio": 3.0, "spot_sigma_um": 0.2,
         "body_gap_um": 0.8, "body_dip": 0.2, "body_gain": 0.5, "body_vs_oval": 0.8,
         "same_overlap": 0.5, "min_slices": 2}
CHECK_REASONS = ("tiny", "far slice", "off the mark", "smaller than the spot", "two bodies", "same EB twice", "one slice passed")
CHECK_COLUMNS = ["image_id", "data", "Mark", "Selection check", "check_area_um2", "check_offset_um",
                 "check_spot_um2", "check_spot_slice"]


def passed_slices(row: pd.Series) -> tuple[int, int]:
    """(slices of this EB that passed FIJIDTAcc's checks, slices it measured), from ``Quality1``, ``Quality2``...
    (0, 0) for a table without them."""
    q = [str(v)[:1] for k, v in row.items() if str(k).startswith("Quality") and str(k)[7:].isdigit()]
    return q.count("G"), sum(v in ("G", "B", "S") for v in q)


def _spots(p, x, y):
    """Background plus round Gaussian spots (``p`` = background, then height, x, y, sigma of each), and how the
    sum changes with each number."""
    f, d = np.full(x.shape, p[0]), [np.ones_like(x)]
    for h, cx, cy, sd in zip(*[iter(p[1:])] * 4):
        e = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sd * sd))
        g = h * e
        f = f + g
        d += [e, g * (x - cx) / sd**2, g * (y - cy) / sd**2, g * ((x - cx) ** 2 + (y - cy) ** 2) / sd**3]
    return f, np.array(d).T


def _fit_spots(p, x, y, v) -> tuple[np.ndarray, float]:
    """Least-squares fit of :func:`_spots` (Levenberg-Marquardt): the numbers and the squared error left."""
    p = np.array(p, float)
    f, j = _spots(p, x, y)
    err, damp = float(((v - f) ** 2).sum()), 1e-2
    for _ in range(60):
        h = j.T @ j
        try:
            q = p + np.linalg.solve(h + damp * np.diag(np.diag(h) + 1e-9), j.T @ (v - f))
        except np.linalg.LinAlgError:
            break
        q[1::4] = np.maximum(q[1::4], 1e-3)
        q[4::4] = np.clip(np.abs(q[4::4]), 0.8, 14)
        f2, j2 = _spots(q, x, y)
        e2 = float(((v - f2) ** 2).sum())
        if e2 < err:
            done = err - e2 < 1e-5 * err
            p, f, j, err, damp = q, f2, j2, e2, max(damp / 5, 1e-7)
            if done:
                break
        else:
            damp *= 5
            if damp > 1e8:
                break
    return p, err


def _fit_oval(p, x, y, v) -> float:
    """Squared error left by one oval Gaussian spot (``p`` = background, height, x, y, long and short sigma, angle)."""
    from scipy.optimize import least_squares

    def miss(p):
        c, s = np.cos(p[6]), np.sin(p[6])
        a, b = (x - p[2]) * c + (y - p[3]) * s, (y - p[3]) * c - (x - p[2]) * s
        return p[0] + p[1] * np.exp(-(a**2) / (2 * p[4] ** 2) - b**2 / (2 * p[5] ** 2)) - v

    return 2 * float(least_squares(miss, p, method="lm", x_scale=[50, 100, 1, 1, 1, 1, 0.3], max_nfev=400).cost)


def two_bodies(box: np.ndarray, mask: np.ndarray, pixel_um: float, settings: dict | None = None) -> float | None:
    """µm between the two bright centres of a peanut-shaped selection (e.g. an EB and the MIC beside it), else
    None. One round spot is fitted to the selection (grown by 2 px), then two: it is a peanut when both centres
    lie in the selection, are further apart than their widths (sigmas) added and than ``body_gap_um``, the dimmer one has
    more than ``body_dip`` of the other's brightness, and two spots leave less than ``1 - body_gain`` of the
    error of one and less than ``body_vs_oval`` of the error of one oval spot (a long EB is not a peanut)."""
    from scipy.ndimage import binary_dilation

    s = {**CHECK, **(settings or {})}
    mask = np.asarray(mask, bool)
    if mask.sum() < 20:
        return None
    my, mx = np.nonzero(mask)
    ys, xs = np.nonzero(binary_dilation(mask, iterations=2))
    x, y, v = xs.astype(float), ys.astype(float), np.asarray(box, float)[ys, xs]
    bg, top = v.min(), max(v.max() - v.min(), 1e-3)
    cx, cy = mx.mean(), my.mean()
    _, one = _fit_spots([bg, top, cx, cy, max(np.sqrt(mask.sum() / np.pi) / 1.2, 1)], x, y, v)
    w, u = np.linalg.eigh(np.cov(np.array([mx, my])) + np.eye(2) * 0.1)
    dx, dy = u[:, 1] * np.sqrt(w[1])  # one spread along the selection's long side
    sd = max(np.sqrt(mask.sum() / np.pi) / 1.2, 1) * 0.7
    fits = [_fit_spots([bg, top, cx + k * dx, cy + k * dy, sd, top * a, cx - k * dx, cy - k * dy, sd], x, y, v)
            for k in (0.8, -0.8, 1.4, -1.4) for a in (1, 0.5)]
    p, two = min(fits, key=lambda t: t[1])
    _, h1, x1, y1, s1, h2, x2, y2, s2 = p

    def inside(a, b):
        a, b = int(round(a)), int(round(b))
        return 0 <= b < mask.shape[0] and 0 <= a < mask.shape[1] and bool(mask[b, a])

    gap = float(np.hypot(x1 - x2, y1 - y2))
    peanut = (inside(x1, y1) and inside(x2, y2) and gap > s1 + s2 and gap * pixel_um > float(s["body_gap_um"])
              and min(h1, h2) > float(s["body_dip"]) * max(h1, h2) and two < (1 - float(s["body_gain"])) * one)
    if not peanut:
        return None
    oval = _fit_oval([bg, top, cx, cy, 1.2 * np.sqrt(w[1]), 1.2 * np.sqrt(w[0]), np.arctan2(u[1, 1], u[0, 1])], x, y, v)
    return gap * pixel_um if two < float(s["body_vs_oval"]) * oval else None


def overlap(a: tuple, b: tuple) -> float:
    """How much of the smaller of two selections lies in the other (0 to 1); each is (x0, y0, mask) with the
    image position of the mask's first pixel."""
    (ax, ay, am), (bx, by, bm) = a, b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + am.shape[1], bx + bm.shape[1]), min(ay + am.shape[0], by + bm.shape[0])
    small = min(am.sum(), bm.sum())
    if x1 <= x0 or y1 <= y0 or not small:
        return 0.0
    return float((am[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & bm[y0 - by:y1 - by, x0 - bx:x1 - bx]).sum() / small)


def other_selections(rv, row: pd.Series, results: pd.DataFrame, fixed, pixel_um: float, cfg: dict | None = None,
                     z_um: float | None = None) -> list:
    """The selections near ``row``'s in the same image that also count as good: [(mark, (x0, y0, mask))], for
    :func:`selection_check`'s ``others``. Empty when the EB itself is not good, since the spot then counts once.
    ``results``: the image's FIJIDTAcc table. ``fixed(row)`` gives (moved row, fixed mask or None, DAPI stack)."""
    from . import explain

    iid, data = str(row["image_id"]), str(row.get("data", "raw"))

    def good(r):
        q = rv.eb(iid, int(r["Mark"]), data).get("quality", "")
        return str(q if q and str(q) != "nan" else r.get("Quality", ""))[:1] == "G"

    if not good(row) or len(results) < 2:
        return []
    at = moved_row(row, rv.eb(iid, int(row["Mark"]), data))
    reach = 2 * int(round(explain._settings(cfg)["box_um"] / pixel_um / 2))
    out = []
    for _, r in results.iterrows():
        if int(r["Mark"]) == int(row["Mark"]) or not good(r):
            continue
        m = moved_row(r, rv.eb(iid, int(r["Mark"]), data))
        if any(abs(float(m[c]) - float(at[c])) >= reach for c in ("Center X", "Center Y")):
            continue
        r = r.copy()
        r["image_id"], r["data"] = iid, data
        m, mask, dapi = fixed(r)[:3]
        v = explain.eb_view(dapi, m, pixel_um, cfg, z_um)
        sel = np.asarray(mask, bool) if mask is not None and np.shape(mask) == v.box.shape else v.mask
        out.append((int(r["Mark"]), (*box_origin(m, v.box.shape[0]), sel)))
    return out


def selection_check(dapi, row: pd.Series, pixel_um: float, cfg: dict | None = None, z_um: float | None = None,
                    mask: np.ndarray | None = None, settings: dict | None = None, others: list | tuple = ()) -> dict:
    """Does this selection look wrong? Each sign is a word in ``reasons`` (look-only: nothing is changed):

    - ``tiny``: smaller than ``tiny_um2`` (0.25 µm²: in the lab's data most EBs of 0.3 to 0.5 µm² were real);
    - ``far slice``: measured ``slice_gap`` or more slices from the slice it was marked on (every clear bad
      selection among small EBs looked at by eye was 3 to 4 slices away);
    - ``off the mark``: its middle is more than ``off_um`` from where the EB was marked (User X/Y);
    - ``smaller than the spot``: the spot at the mark (smoothed, half-way between the box's background and the
      spot's peak, on the mark's slice or the measured one, not touching the box edge, so a MAC is never the
      spot) is more than ``spot_ratio`` times the selection's area. This is a faint EB measured as a speck;
    - ``two bodies``: peanut-shaped, two bright centres (:func:`two_bodies`), e.g. an EB and the MIC beside it;
    - ``same EB twice``: at least ``same_overlap`` of it (or of the other, if smaller) is shared with the selection
      of another good mark, so one EB would count twice (``others`` from :func:`other_selections`);
    - ``one slice passed``: a good EB with fewer than ``min_slices`` slices that passed FIJIDTAcc's checks. That
      slice is used even when it is blurred or shows only a speck. Not asked of a selection fixed by hand.

    ``mask``: a fixed selection on the (moved) row's box; FIJIDTAcc's own otherwise. Settings: :data:`CHECK`,
    overridden by ``cfg["review"]["selection_check"]`` and ``settings``."""
    from scipy.ndimage import gaussian_filter, label

    from . import explain

    s = dict(CHECK)
    s.update(((cfg or {}).get("review") or {}).get("selection_check") or {})
    s.update(settings or {})
    v = explain.eb_view(dapi, row, pixel_um, cfg, z_um)
    sel = np.asarray(mask, bool) if mask is not None and np.shape(mask) == v.box.shape else v.mask
    n = v.box.shape[0]
    half = n // 2
    area = float(sel.sum() * pixel_um**2)
    reasons = []
    if area < float(s["tiny_um2"]):
        reasons.append("tiny")
    user_z = row.get("User Slice")
    if (user_z is not None and pd.notna(user_z) and str(user_z) != ""
            and abs(int(v.slice) - int(float(user_z))) >= int(s["slice_gap"])):
        reasons.append("far slice")
    off = np.nan
    ux, uy = row.get("User X"), row.get("User Y")
    have_mark = ux is not None and uy is not None and pd.notna(ux) and pd.notna(uy)
    if sel.any() and have_mark:
        x0, y0 = box_origin(row, n)
        ys, xs = np.nonzero(sel)
        off = float(np.hypot(xs.mean() + x0 + 0.5 - float(ux), ys.mean() + y0 + 0.5 - float(uy)) * pixel_um)
        if off > float(s["off_um"]):
            reasons.append("off the mark")
    spot, spot_z = 0.0, np.nan
    if have_mark:
        mx, my = int(float(ux)), int(float(uy))
        user = int(float(row.get("User Slice", v.slice) or v.slice))
        r = max(1, round(0.75 / pixel_um))
        yy, xx = np.mgrid[:n, :n]
        near = (yy - half) ** 2 + (xx - half) ** 2 <= r * r
        for z in dict.fromkeys((user, int(v.slice))):
            b = gaussian_filter(explain.stack_box(dapi, z - 1, mx, my, half), max(float(s["spot_sigma_um"]) / pixel_um, 0.5))
            bg = float(np.percentile(b, 10))
            k = int(np.argmax(np.where(near, b, -np.inf)))
            peak = float(b.flat[k])
            if not peak > bg:
                continue
            lab, _ = label(b >= bg + 0.5 * (peak - bg))
            blob = lab == lab.flat[k]
            if blob[0].any() or blob[-1].any() or blob[:, 0].any() or blob[:, -1].any():
                continue  # runs out of the box: a MAC or a cell, not this EB
            a = float(blob.sum() * pixel_um**2)
            if a > spot:
                spot, spot_z = a, z
        if spot > float(s["spot_ratio"]) * max(area, pixel_um**2):
            reasons.append("smaller than the spot")
    gap = two_bodies(v.box, sel, pixel_um, s)
    if gap:
        reasons.append("two bodies")
    same, shared = None, 0.0
    if len(others):
        here = (*box_origin(row, n), sel)
        shared, same = max((overlap(here, o), m) for m, o in others)
        if shared >= float(s["same_overlap"]):
            reasons.append("same EB twice")
        else:
            same = None
    passed, measured = passed_slices(row)
    if mask is None and str(row.get("Quality", ""))[:1] == "G" and measured > 1 and passed < int(s["min_slices"]):
        reasons.append("one slice passed")
    return {"reasons": reasons, "gap_um": gap, "same_as": same, "passed": passed, "measured": measured, "area_um2": area, "offset_um": off, "spot_um2": spot, "spot_slice": spot_z,
            "slice": int(v.slice), "user_slice": int(float(user_z)) if user_z is not None and pd.notna(user_z) and str(user_z) != "" else None}


def check_text(c: dict) -> str:
    """One line for a person: what looks wrong, with the numbers."""
    if not c["reasons"]:
        return ""
    bits = []
    for r in c["reasons"]:
        if r == "tiny":
            bits.append(f"tiny ({c['area_um2']:.2f} µm²)")
        elif r == "far slice":
            bits.append(f"measured on z{c['slice']}, marked on z{c['user_slice']}")
        elif r == "off the mark":
            bits.append(f"{c['offset_um']:.1f} µm off the mark")
        elif r == "two bodies":
            bits.append(f"peanut-shaped: maybe two bodies {c['gap_um']:.1f} µm apart (an EB and a MIC?)")
        elif r == "same EB twice":
            bits.append(f"same spot as EB {c['same_as']}: it counts twice")
        elif r == "one slice passed":
            bits.append(f"only {c['passed']} of {c['measured']} slices passed FIJIDTAcc's checks")
        else:
            bits.append(f"the spot at the mark is {c['spot_um2']:.1f} µm² (z{int(c['spot_slice'])})")
    return "; ".join(bits)


def check_selections(ws, data: str = "raw", progress=None) -> pd.DataFrame:
    """:func:`selection_check` on every measured EB of the workspace (raw data; a fixed selection is checked as
    fixed). Writes ``images/<id>/selection_check.csv`` per image and ``results/selection_checks.csv`` (one row
    per EB, ``Selection check`` = the reasons joined by ", "; empty = looks fine). Uses the saved EB stacks when
    they are there, so the big images are opened only for EBs without one."""
    from . import eb_stacks, stack
    from .config import load_config

    rv = Review(ws)
    res = ws.collect_results()
    if res.empty:
        return pd.DataFrame(columns=CHECK_COLUMNS)
    if "data" in res:
        res = res[res["data"].astype(str) == data]
    man = ws.manifest()
    paths = dict(zip(man["image_id"].astype(str), man["image_path"].astype(str))) if len(man) else {}
    cfg = None
    if ws.settings.get("config"):
        try:
            cfg = load_config(ws.settings["config"])
        except Exception:  # noqa: BLE001 - a moved config: FIJIDTAcc's defaults
            cfg = None
    dapi_c = int(ws.settings.get("dapi_channel") or ((cfg or {}).get("image") or {}).get("dapi_channel", 1))
    out = []
    ids = list(dict.fromkeys(res["image_id"].astype(str)))
    for k, iid in enumerate(ids):
        if progress:
            progress(k, len(ids), iid)
        p = paths.get(iid)
        if not p or not Path(p).exists():
            continue
        pixel, z_um = calibration(ws, p)
        big = stack.PlaneReader(p, dapi_c)
        saved = eb_stacks.Saved.of(Path(ws.root) / "images" / iid / eb_stacks.DIR)
        rows = []

        def fixed(row):
            st = rv.eb(iid, int(row["Mark"]), data)
            r = moved_row(row, st)
            crop = saved.crop(r) if saved is not None else None
            dapi = stack.CropStack(big, crop, dapi_c) if crop is not None else big
            mask = None
            if st.get("selection") == "redrawn":
                got = rv.load_selection(iid, int(row["Mark"]), data)
                mask = got[0] if got else None
            elif st.get("selection") == "threshold" and str(st.get("threshold", "")) != "":
                mask = reselect(dapi, r, pixel, float(st["threshold"]), cfg, z_um)[0]
            return r, mask, dapi

        try:
            mine = res[res["image_id"].astype(str) == iid]
            for _, row in mine.iterrows():
                r, mask, dapi = fixed(row)
                near = other_selections(rv, row, mine, fixed, pixel, cfg, z_um)
                c = selection_check(dapi, r, pixel, cfg, z_um, mask=mask, others=near)
                rows.append({"image_id": iid, "data": data, "Mark": int(row["Mark"]),
                             "Selection check": ", ".join(c["reasons"]), "check_area_um2": round(c["area_um2"], 4),
                             "check_offset_um": round(c["offset_um"], 3), "check_spot_um2": round(c["spot_um2"], 4),
                             "check_spot_slice": c["spot_slice"]})
        finally:
            big.close()
        t = pd.DataFrame(rows, columns=CHECK_COLUMNS)
        t.to_csv(Path(ws.root) / "images" / iid / "selection_check.csv", index=False)
        out.append(t)
    t = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=CHECK_COLUMNS)
    dst = Path(ws.root) / "results"
    dst.mkdir(parents=True, exist_ok=True)
    t.to_csv(dst / "selection_checks.csv", index=False)
    return t


def calibration(ws, image_path) -> tuple[float, float | None]:
    """(pixel µm, z step µm) by the app's rule: set by the user for this image, else the file's, else the
    workspace default for images without one."""
    from . import stack

    own = ws.image_info(image_path)
    default = ws.settings.get("image_defaults") or {}
    si = stack.stack_info(image_path)
    no_unit = str(si.unit).lower() in ("pixel", "pixels", "")
    file_px = None if no_unit and si.pixel_um == 1.0 else si.pixel_um
    file_z = si.z_um if ("spacing" in si.imagej or (stack.is_zarr(image_path) and si.z_um != 1.0)) else None
    px = own.get("pixel_um") or file_px or default.get("pixel_um") or 1.0
    z = own.get("z_um") or file_z or default.get("z_um")
    return float(px), (float(z) if z else None)


def saved_checks(ws, image_ids) -> pd.DataFrame:
    """The saved :func:`check_selections` rows of these images (empty when never run)."""
    frames = []
    for iid in image_ids:
        f = Path(ws.root) / "images" / str(iid) / "selection_check.csv"
        if f.exists():
            frames.append(pd.read_csv(f, dtype={"image_id": str}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CHECK_COLUMNS)


# ------------------------------------------------------------------------------------------ MICs marked by hand
MIC_POINT_COLUMNS = ["image_id", "cell", "x", "y", "slice", "kind", "reviewer", "updated"]


def mic_points_path(ws) -> Path:
    return Path(ws.root) / REVIEW_DIR / "mic_points.csv"


def mic_points(ws, image_id=None, cell=None) -> pd.DataFrame:
    """MICs a reviewer marked slice by slice (``x``, ``y`` ImageJ pixels, 1-based ``slice``; ``kind`` = "MIC" or
    "mitotic"), for one cell, one image or all."""
    f = mic_points_path(ws)
    t = pd.read_csv(f, dtype={"image_id": str}) if f.exists() else pd.DataFrame(columns=MIC_POINT_COLUMNS)
    if image_id is not None:
        t = t[t["image_id"].astype(str) == str(image_id)]
    if cell is not None:
        t = t[pd.to_numeric(t["cell"], errors="coerce") == int(cell)]
    return t.reset_index(drop=True)


def follow_mic_points(ws, image_id, old: np.ndarray, new: np.ndarray) -> int:
    """The image's cells changed (``old`` / ``new`` label images: split, merged, deleted, renumbered): each marked MIC
    goes with the cell it lies in now, one outside every outline with the cell its own became. The MICs of a cell
    that is gone are dropped. Returns the points changed."""
    allp = mic_points(ws)
    mine = allp.index[allp["image_id"].astype(str) == str(image_id)]
    old, new = np.asarray(old), np.asarray(new)
    if not len(mine) or old.shape != new.shape or np.array_equal(old, new):
        return 0
    became: dict[int, int] = {}

    def cell_now(c: int) -> int:
        if c not in became:
            n = np.bincount(new[old == c].ravel().astype(int), minlength=c + 1)
            n[0] = 0
            became[c] = c if n[c] and n[c] == n.max() else int(np.argmax(n))
        return became[c]

    n, gone = 0, []
    H, W = old.shape
    for i in mine:
        c = int(allp.at[i, "cell"])
        x, y = int(float(allp.at[i, "x"])), int(float(allp.at[i, "y"]))
        inside = 0 <= x < W and 0 <= y < H and old[y, x] == c
        to = (int(new[y, x]) if inside else 0) or cell_now(c)
        if to == c:
            continue
        n += 1
        if to:
            allp.at[i, "cell"] = to
        else:
            gone.append(i)
    if n:
        allp.drop(index=gone)[MIC_POINT_COLUMNS].to_csv(mic_points_path(ws), index=False)
    return n


def save_mic_points(review: Review, image_id, cell, points: pd.DataFrame) -> tuple[int, int]:
    """Keep the MICs marked for one cell (replacing its earlier ones) and set the cell's reviewed MIC count to
    how many there are, and its mitotic count to how many are marked mitotic (both logged as reviews). Returns
    (MICs, mitotic)."""
    ws = review.ws
    allp = mic_points(ws)
    keep = allp[~((allp["image_id"].astype(str) == str(image_id)) & (pd.to_numeric(allp["cell"], errors="coerce") == int(cell)))]
    new = pd.DataFrame(points).copy()
    if len(new):
        new["image_id"], new["cell"] = str(image_id), int(cell)
        new["kind"] = new.get("kind", "MIC")
        new["reviewer"], new["updated"] = review.reviewer, _now()
    out = pd.concat([keep, new.reindex(columns=MIC_POINT_COLUMNS)], ignore_index=True) if len(new) else keep
    f = mic_points_path(ws)
    f.parent.mkdir(parents=True, exist_ok=True)
    out[MIC_POINT_COLUMNS].to_csv(f, index=False)
    n = len(new)
    n_mit = int((new["kind"].astype(str) == "mitotic").sum()) if n else 0
    note = "marked slice by slice"
    review.set_cell(image_id, cell, "mics", n, note)
    review.set_cell(image_id, cell, "mitotic", n_mit, note)
    return n, n_mit
