"""Settings, built from three independent choices plus shared defaults.

- **body type** (``configs/bodies``): what is measured, e.g. EB, MN or another extranuclear DNA
  body. FIJIDTAcc sizes are in microns, so they do not depend on the objective.
- **objective** (``configs/objectives``): magnification. NA, immersion and pixel size are not
  guessed from it: they come from the image file or the user (the app's Image info box).
- **microscope** (``configs/microscopes``): widefield or confocal (PSF model, detector range).

They are layered ``base < microscope < objective < body < overrides``. A preset
(``configs/<name>.yaml`` with ``uses: {body, objective, microscope}``) adds overrides on top;
``tetrahymena_eb_40x`` and ``human_mn_63x`` are presets. ``load_config`` also takes
``"body/objective/microscope"``, for example ``"mn/63x/confocal"``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
PARTS = ("body", "objective", "microscope")
PART_DIRS = {"body": "bodies", "objective": "objectives", "microscope": "microscopes"}
DEFAULTS = {"body": "eb", "objective": "40x", "microscope": "widefield"}


def _read(p: Path) -> dict[str, Any]:
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def merge(a: dict, b: dict) -> dict:
    """Deep merge: values in ``b`` win; nested dicts are merged key by key."""
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def choices(part: str) -> dict[str, str]:
    """Available options for ``body`` / ``objective`` / ``microscope``: name -> label."""
    d = CONFIG_DIR / PART_DIRS[part]
    return {p.stem: _read(p).get("label", p.stem) for p in sorted(d.glob("*.yaml"))}


def presets() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if "uses" in _read(p))


def compose(body: str = DEFAULTS["body"], objective: str = DEFAULTS["objective"],
            microscope: str = DEFAULTS["microscope"], overrides: dict | None = None) -> dict[str, Any]:
    cfg = _read(CONFIG_DIR / "base.yaml")
    parts = {"microscope": microscope, "objective": objective, "body": body}
    labels = {}
    for part, name in parts.items():
        f = Path(name) if Path(name).suffix else CONFIG_DIR / PART_DIRS[part] / f"{name}.yaml"
        if not f.exists():
            raise FileNotFoundError(f"no {part} '{name}'; choose from {sorted(choices(part))}")
        layer = _read(f)
        labels[part] = layer.pop("label", Path(name).stem)
        if part == "objective":
            cfg.setdefault("objective", {}).update(
                {k: layer.pop(k) for k in ("magnification", "pixel_um") if k in layer})
        cfg = merge(cfg, layer)
    cfg = merge(cfg, overrides or {})
    cfg["uses"] = {"body": Path(body).stem, "objective": Path(objective).stem, "microscope": Path(microscope).stem}
    cfg["labels"] = labels
    return cfg


def load_config(name_or_path: str | Path) -> dict[str, Any]:
    """A preset name (``tetrahymena_eb_40x``), ``"body/objective/microscope"``, or a YAML path."""
    s = str(name_or_path)
    if "/" in s and not s.endswith((".yaml", ".yml")) and len(s.split("/")) == 3:
        cfg = compose(*s.split("/"))
        cfg["_path"] = s
        return cfg
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f"{p}.yaml"
    raw = _read(p)
    if "uses" in raw:
        uses = {**DEFAULTS, **raw.pop("uses")}
        cfg = compose(uses["body"], uses["objective"], uses["microscope"], overrides=raw)
    else:
        cfg = raw  # an old-style complete config file still works
    cfg["_path"] = str(p)
    return cfg
