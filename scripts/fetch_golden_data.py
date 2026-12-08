"""Download golden-test images listed in tests/golden/cases/*/case.yaml and verify their hashes.

Usage:  python scripts/fetch_golden_data.py [--from-dir DIR]
--from-dir copies local files instead of downloading (for images you have on disk).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "golden" / "cases"
REPO = "patpando/FIJIDTA-CNN-workflow"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-dir", type=Path)
    a = ap.parse_args()
    ok = True
    for case_file in sorted(CASES.glob("*/case.yaml")):
        spec = yaml.safe_load(case_file.read_text())
        dest = case_file.parent / "images"
        dest.mkdir(exist_ok=True)
        for img in spec["images"]:
            target = dest / img["name"]
            if not (target.exists() and sha256(target) == img["sha256"]):
                if a.from_dir:
                    shutil.copy2(a.from_dir / img["name"], target)
                else:
                    url = f"https://github.com/{REPO}/releases/download/{spec['release']}/{img['name']}"
                    print(f"downloading {url}")
                    urllib.request.urlretrieve(url, target)
            good = sha256(target) == img["sha256"]
            ok &= good
            print(f"{'ok ' if good else 'BAD'} {case_file.parent.name}/{img['name']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
