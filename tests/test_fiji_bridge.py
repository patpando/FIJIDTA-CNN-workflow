import difflib
import hashlib
import re
from collections import Counter

import pytest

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


# Original code lines the headless copy deliberately changes, with how many times and why.
# Proofread of FIJIDTAcc (2026-12, see fiji/HEADLESS_FIXES.md). None of these changes the golden numbers;
# a change that does must regenerate tests/golden/cases/*/expected.csv in the same PR.
CHANGED_LINES = {
    'Dialog.addDirectory("Choose a file of images", "");': (1, "dialog text: folder"),
    'Dialog.addDirectory("Choose a file to save images to", "");': (1, "dialog text: folder"),
    'mislabl = getBoolean("Press Yes once a mislabled EB is found (If there are no mislabeled EBs, press No)");': (1, "typo"),
    'tablename = createTableWLabels(fileList[0], letter);': (1, "table named from first TIFF"),
    'tablename = createTable(fileList[0], letter);': (1, "table named from first TIFF"),
    'if (endsWith(fileList[ii], ".tif")) {': (1, "non-TIFF files no longer abort the run"),
    'if (max == saturated) {': (1, "saturation check uses >="),
    'Table.save(saveImg + tablename + ".csv");': (1, "table saved in output folder"),
    'saveAs("Text", saveImg + "Log.txt");': (1, "Log saved in output folder"),
    'x = midHeight;': (1, "x/y mix-up in DerivativeThresh"),
    'makeLine(midHeight, midHeight, newX, newY, lineWidthpixel);': (1, "x/y mix-up in DerivativeThresh"),
    'if (Roi.contains(midHeight, midWidth) == true) {': (1, "x/y mix-up"),
    'if (selectionContains(midHeight, midWidth) == true) {': (1, "x/y mix-up"),
    'EBThreshv = getPixel(midHeight, midHeight);': (2, "x/y mix-up (display only)"),
    'if (ResearcherManualOutlineBadGood == true && Qual == "B" || Qual == "G") {': (1, "parentheses, same ImageJ behaviour"),
    'if (bigSlope < 0 && der > 0 || der == 0) {': (2, "parentheses, same ImageJ behaviour"),
    'XC = round(XC / pixelWidth);': (1, "half-pixel bias: floor"),
    'YC = round(YC / pixelWidth);': (1, "half-pixel bias: floor"),
    'XM = round(XM / pixelWidth);': (1, "half-pixel bias: floor"),
    'YM = round(YM / pixelWidth);': (1, "half-pixel bias: floor"),
    'if (xpointsA[i] == 1 || xpointsA[i] == width - 1 || ypointsA[i] == 1 || ypointsA[i] == width - 1) {': (1, "edge check: 0 and height - 1"),
    'height - round(height);': (1, "no-op typo: ="),
    'stringHeight = toString(width);': (1, "W/H swapped in Intensity text"),
    'stringWidth = toString(height);': (1, "W/H swapped in Intensity text"),
    'angle = 0.785 * i;': (2, "DTA lines exactly PI / 4 apart (changes golden: re-baselined)"),
    'roiManager("select", index);': (2, "watershed outline = measured piece (bIndex)"),
    'if (endsWith(filelist[i], ".tif")) {': (1, "skip stacks left by an earlier run"),
    'filelistBig = getFileList(bigImgDir);': (1, "big stack in the same order as the small stack"),
    'if (endsWith(filelistBig[i], ".tif")) {': (1, "big stack in the same order as the small stack"),
    'if (imgNameQ.contains("G_") == true) {': (1, "quality letter starts the file name"),
    'if (imgNameQ.contains("B_") == true) {': (1, "quality letter starts the file name"),
    'if (imgNameBig.contains("G_") == true) {': (1, "quality letter starts the file name"),
    'if (imgNameBig.contains("B_") == true) {': (1, "quality letter starts the file name"),
}


def code_lines(text):
    """Code of an ImageJ macro, one entry per line: comments removed, whitespace stripped."""
    out, in_block = [], False
    for raw in text.splitlines():
        line, i, cur, in_str = raw, 0, "", None
        while i < len(line):
            ch = line[i]
            if in_block:
                if line.startswith("*/", i):
                    in_block = False; i += 2; continue
                i += 1; continue
            if in_str:
                cur += ch
                if ch == "\\" and i + 1 < len(line):
                    cur += line[i + 1]; i += 2; continue
                if ch == in_str: in_str = None
                i += 1; continue
            if ch in "\"'":
                in_str = ch; cur += ch; i += 1; continue
            if line.startswith("//", i): break
            if line.startswith("/*", i):
                in_block = True; i += 2; continue
            cur += ch; i += 1
        out.append(cur.strip())
    return out


def test_headless_changes_only_listed_lines():
    """The headless copy keeps every original FIJIDTAcc code line, in order, except the reviewed
    fixes in CHANGED_LINES. Comments and whitespace may differ."""
    orig = [l for l in code_lines(ORIGINAL_MACRO.read_text(encoding="utf-8")) if l]
    new = [l for l in code_lines(MACRO.read_text(encoding="utf-8")) if l]
    removed = Counter()
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, orig, new, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed.update(orig[i1:i2])
    assert removed == Counter({line: n for line, (n, _) in CHANGED_LINES.items()})


def test_original_macro_matches_fijidta_release():
    """fiji/20250511_FIJIDTAccV1A.ijm must stay byte-identical to patpando/FIJIDTA@ed20c1d."""
    digest = hashlib.sha256(ORIGINAL_MACRO.read_bytes()).hexdigest()
    assert digest == ORIGINAL_SHA256


def test_fiji_path_with_pasted_quotes_is_cleaned():
    from ebmn.fiji_bridge import clean_exe

    assert clean_exe('"C:\\Fiji.app\\fiji-windows-x64.exe"') == "C:\\Fiji.app\\fiji-windows-x64.exe"
    assert clean_exe("  '/opt/Fiji.app/ImageJ-linux64' \n") == "/opt/Fiji.app/ImageJ-linux64"
    assert clean_exe(None) == ""


def test_fiji_only_checks_saturation_in_the_box(tmp_path):
    """The macro looks in the whole EB box; the other choice needs the Python engine."""
    cfg = load_config("tetrahymena_eb_40x")
    plain = build_args(cfg, tmp_path, tmp_path)
    assert build_args({**cfg, "fijidtacc": {**cfg["fijidtacc"], "saturation_check": "box"}}, tmp_path, tmp_path) == plain
    with pytest.raises(ValueError, match="saturation_check"):
        build_args({**cfg, "fijidtacc": {**cfg["fijidtacc"], "saturation_check": "selection"}}, tmp_path, tmp_path)
