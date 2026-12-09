"""Groups of images, and groups of groups, for comparing strains, conditions or working sets.

A group is a path such as ``WT``, ``WT/replicate 1`` or ``Knockouts/ΔPDD1/day 2``: a group
contains the images put in it directly plus everything in its subgroups. Groups are saved with
the workspace in ``groups.yaml``::

    groups:
      WT: []
      WT/replicate 1: [20230627_WT_01.tif, 20230627_WT_02.tif]
      WT/replicate 2: [20230701_WT_01.tif]
      N2KO: [20230627_N2KO_11.tif]
    held: [WT, N2KO]            # groups put aside for comparison (the "compare" list)

Images are named by their workspace image id. :func:`compare` turns FIJIDTAcc results
(``results/all_results.csv``) into one row per group (EB count, % good, mean area, ...),
and a long table of every EB with its group, ready for other statistics.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

GROUPS_FILE = "groups.yaml"
SEP = "/"


def norm(path: str) -> str:
    """``" WT / rep 1/ "`` -> ``"WT/rep 1"``."""
    parts = [p.strip() for p in str(path).split(SEP)]
    if not all(parts):
        raise ValueError(f"empty group name in {path!r}")
    return SEP.join(parts)


def parent(path: str) -> str | None:
    return path.rsplit(SEP, 1)[0] if SEP in path else None


def leaf(path: str) -> str:
    return path.rsplit(SEP, 1)[-1]


class Groups:
    def __init__(self, root: str | Path):
        self.file = Path(root) / GROUPS_FILE
        d = yaml.safe_load(self.file.read_text(encoding="utf-8")) if self.file.exists() else None
        d = d or {}
        self.members: dict[str, list[str]] = {norm(k): list(v or []) for k, v in (d.get("groups") or {}).items()}
        self.held: list[str] = [h for h in d.get("held", []) if h in self.members]

    def save(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        d = {"groups": {k: sorted(set(v)) for k, v in sorted(self.members.items())}, "held": self.held}
        self.file.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # ------------------------------------------------------------------ structure
    @property
    def paths(self) -> list[str]:
        return sorted(self.members)

    def add(self, path: str) -> str:
        """Create a group (and its parents)."""
        path = norm(path)
        p = path
        while p is not None:
            self.members.setdefault(p, [])
            p = parent(p)
        self.save()
        return path

    def _subtree(self, path: str) -> list[str]:
        return [p for p in self.members if p == path or p.startswith(path + SEP)]

    def remove(self, path: str):
        """Delete a group and its subgroups (the images themselves are not touched)."""
        path = norm(path)
        for p in self._subtree(path):
            del self.members[p]
        self.held = [h for h in self.held if h in self.members]
        self.save()

    def rename(self, old: str, new: str) -> str:
        """Rename or move a group: ``rename("WT/rep1", "Controls/WT/rep1")``. Subgroups move with it."""
        old, new = norm(old), norm(new)
        if old not in self.members:
            raise KeyError(old)
        if new == old:
            return new
        if new.startswith(old + SEP):
            raise ValueError("a group can't be moved into itself")
        if new in self.members:
            raise ValueError(f"group {new!r} already exists")
        moved = {new + p[len(old):]: self.members.pop(p) for p in self._subtree(old)}
        self.members.update(moved)
        self.held = [new + h[len(old):] if h == old or h.startswith(old + SEP) else h for h in self.held]
        if parent(new):
            self.add(parent(new))
        self.save()
        return new

    def children(self, path: str | None = None) -> list[str]:
        """Direct subgroups of ``path`` (top-level groups for ``None``)."""
        return sorted(p for p in self.members if parent(p) == path)

    # ------------------------------------------------------------------ membership
    def assign(self, path: str, image_ids) -> str:
        path = self.add(path)
        have = set(self.members[path])
        self.members[path] += [i for i in image_ids if i not in have]
        self.save()
        return path

    def unassign(self, path: str, image_ids):
        path = norm(path)
        drop = set(image_ids)
        self.members[path] = [i for i in self.members.get(path, []) if i not in drop]
        self.save()

    def images(self, path: str, nested: bool = True) -> list[str]:
        """Images in a group; with ``nested`` also those in its subgroups."""
        path = norm(path)
        paths = self._subtree(path) if nested else [path]
        return sorted({i for p in paths for i in self.members.get(p, [])})

    def groups_of(self, image_id: str) -> list[str]:
        """Groups an image was put in directly."""
        return sorted(p for p, ids in self.members.items() if image_id in ids)

    # ------------------------------------------------------------------ comparison list
    def hold(self, path: str, on: bool = True):
        path = norm(path)
        if on and path not in self.held and path in self.members:
            self.held.append(path)
        elif not on and path in self.held:
            self.held.remove(path)
        self.save()


# ---------------------------------------------------------------------- statistics
def _quality(t: pd.DataFrame) -> pd.Series:
    return t["Quality"].astype(str) if "Quality" in t else pd.Series([""] * len(t), index=t.index)


def compare(results: pd.DataFrame, groups: Groups, paths: list[str], data: str = "raw",
            good_only: bool = True, measure: str = "Area") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare groups on FIJIDTAcc results.

    ``results`` is ``Workspace.collect_results()`` (``results/all_results.csv``). Returns
    ``(summary, ebs)``: one row per group, and every EB used, with ``group`` and ``image_id``.
    ``measure`` is a FIJIDTAcc column (``Area``, ``Mean``, ``circularity``, ...); with
    ``good_only`` only EBs FIJIDTAcc rated G are used for it. Each group after the first gets a
    two-sided Mann-Whitney U p-value against the first one (EBs pooled across images).
    """
    from scipy.stats import mannwhitneyu

    r = results if len(results) else pd.DataFrame(columns=["image_id", "data", "Quality"])
    r = r[r["data"] == data] if "data" in r else r
    rows, frames, first = [], [], None
    for path in paths:
        ids = groups.images(path)
        t = r[r["image_id"].isin(ids)]
        q = _quality(t)
        used = t[q == "G"] if good_only else t
        vals = pd.to_numeric(used[measure], errors="coerce").dropna() if measure in used else pd.Series(dtype=float)
        per_image = t.groupby("image_id").size() if len(t) else pd.Series(dtype=float)
        n = len(vals)
        row = {
            "group": path, "images": len(ids), "images_measured": int(t["image_id"].nunique()) if len(t) else 0,
            "EBs_measured": len(t), "good": int((q == "G").sum()), "bad": int((q == "B").sum()),
            "saturated": int((q == "S").sum()),
            "pct_good": 100.0 * (q == "G").sum() / len(t) if len(t) else math.nan,
            "EBs_per_image": float(per_image.mean()) if len(per_image) else math.nan,
            f"n_{measure}": n,
            f"mean_{measure}": float(vals.mean()) if n else math.nan,
            f"sd_{measure}": float(vals.std(ddof=1)) if n > 1 else math.nan,
            f"sem_{measure}": float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else math.nan,
            f"median_{measure}": float(vals.median()) if n else math.nan,
            "p_vs_first": math.nan,
        }
        if first is None:
            first = vals
        elif n and len(first):
            row["p_vs_first"] = float(mannwhitneyu(first, vals, alternative="two-sided").pvalue)
        rows.append(row)
        e = used.copy()
        e.insert(0, "group", path)
        frames.append(e)
    summary = pd.DataFrame(rows)
    ebs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return summary, ebs
