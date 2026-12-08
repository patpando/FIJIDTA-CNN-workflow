import hashlib
import re

from ebmn.config import load_config
from ebmn.fiji_bridge import MACRO, ORIGINAL_MACRO, build_args

ORIGINAL_SHA256 = "5aaf2085bcfd467d9624c64dfb9027b46fe0628e52aad7d4b0992497d2ef1d47"


def test_build_args_uses_macro_names(tmp_path):
    args = build_args(load_config("tetrahymena_eb_40x"), tmp_path, tmp_path / "out")
    pairs = dict(p.split("=", 1) for p in args.split(";"))
    assert pairs["boxmicrons"] == "8.5"
    assert pairs["zVol_um"] == "9"
    assert pairs["channel"] == "2"
    assert pairs["gray"] == "true"
    assert pairs["imgDir"].endswith(("/", "\\"))


def test_every_arg_is_read_by_the_macro():
    src = MACRO.read_text(encoding="utf-8")
    read = set(re.findall(r'argValue\(headlessArgs, "(\w+)"', src)) | set(re.findall(r'argBool\(headlessArgs, "(\w+)"', src))
    args = build_args(load_config("tetrahymena_eb_40x"), "/a", "/b")
    sent = {p.split("=", 1)[0] for p in args.split(";")}
    assert sent <= read, sent - read


def test_headless_change_only_adds_lines():
    """The headless copy must keep every original FIJIDTAcc line, in order (whitespace aside)."""
    orig = ORIGINAL_MACRO.read_text(encoding="utf-8").splitlines()
    it = iter(l.strip() for l in MACRO.read_text(encoding="utf-8").splitlines())
    for line in (l.strip() for l in orig):
        assert any(line == n for n in it), f"original line changed or reordered: {line!r}"


def test_original_macro_matches_fijidta_release():
    """fiji/20250511_FIJIDTAccV1A.ijm must stay byte-identical to patpando/FIJIDTA@ed20c1d."""
    digest = hashlib.sha256(ORIGINAL_MACRO.read_bytes()).hexdigest()
    assert digest == ORIGINAL_SHA256
