# Copilot instructions

This repo measures extranuclear DNA bodies: Tetrahymena chromatin extrusion bodies (EBs) and
mammalian micronuclei (MN). See `CLAUDE.md` for the full context. Key rules:

- `fiji/20250511_FIJIDTAccV1A.ijm` is FIJIDTAcc exactly as published in patpando/FIJIDTA: never
  edit it. `fiji/20250511_FIJIDTAccV1A_headless.ijm` adds a headless mode only. Do not change the
  numeric logic; a golden test locks its output.
- All stages exchange one CSV format, `ebmn-points v1`, defined in `ebmn/io.py`
  (image, x, y, slice, channel, source, confidence + extra columns). Use its readers and writers.
- Pixel coordinates use ImageJ's top-left origin. `slice` and `channel` are 1-based.
- Physical sizes live in `configs/*.yaml` in microns. Never hard-code paths or pixel sizes.
- CNN preprocessing must match training (`ebmn/preprocess.py`).
- Do not suggest committing `.pth` files or microscopy images.
- When reviewing PRs, flag any change to FIJIDTAcc that is not covered by `tests/golden`.
