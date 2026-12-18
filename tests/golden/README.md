# Golden test: locks FIJIDTAcc's numbers

FIJIDTAcc is deterministic, so its output on a fixed image set must not change when code is
refactored. `test_golden.py` runs the **headless** macro on each case and compares the results
table to `expected.csv`, which comes from a normal **dialog** run of the original macro. A pass
therefore also proves headless mode measures exactly like the dialog version.

## Layout

```
tests/golden/cases/<case>/
  case.yaml     settings + image names and sha256 hashes + GitHub Release tag holding the images
  expected.csv  results table from a dialog run of fiji/20250511_FIJIDTAccV1A.ijm
  images/       fetched, not in git (the stacks are 115-220 MB each)
```

## Making expected.csv (once per case, in your own Fiji)

1. Put the case's images in one folder.
2. Open `fiji/20250511_FIJIDTAccV1A.ijm` in Fiji and press Run.
3. Keep the default dialog settings (or the overrides in `case.yaml`), images premarked, batch
   mode on, post-process on. Choose the folder and an empty output folder.
4. Copy the CSV it saves in the output folder to `tests/golden/cases/<case>/expected.csv`.

## Running

```
python scripts/fetch_golden_data.py                 # or --from-dir /path/to/images
export FIJI_EXE=/path/to/Fiji.app/ImageJ-linux64    # or ImageJ-win64.exe
pytest tests/golden -v
```

Skipped when `FIJI_EXE` is unset, `expected.csv` is missing or images are not fetched.

## What is compared

Rows are matched on (Label, Mark). `Quality` must match exactly. `Area`, `Mean`,
`EB Threshold`, `watershed`, `circularity`, `Center X`, `Center Y` and `Slice` must match to
within 0.001 (Fiji tables keep 3 decimals). `expected.csv` may hold just these columns.

`lee_lab_40x/expected.csv` was first Patrick's dialog run of the published macro (Dec 2026): 21 of 23
EBs good, average good area 5.0431 um^2, average intensity 1140.494, 9 watersheds, 1 isolated with low
circularity. That run is kept as `expected_original_macro.csv`. Since the DTA lines are exactly
`PI / 4` apart in the headless macro and the Python engine (Patrick, 2026-12-17; see
`fiji/HEADLESS_FIXES.md`), `expected.csv` comes from the headless macro in ImageJ 1.54f: same 21 of
23 good, average good area 5.0126 um^2, average intensity 1141.337; 29 values changed.
If a change is meant to alter results, regenerate `expected.csv` in the same PR and say why.
