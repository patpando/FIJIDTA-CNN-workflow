"""Load YAML configs (one per organism/magnification) into plain dicts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` or an explicit path."""
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f"{p}.yaml"
    with open(p, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(p)
    return cfg
