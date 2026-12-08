# FIJIDTA-CNN-workflow

<img width="1224" height="854" alt="image" src="https://github.com/user-attachments/assets/ff06313f-65d5-4998-b4b2-203cf1859e40" />

The full workflow around [FIJIDTAcc](https://github.com/patpando/FIJIDTA) for **extranuclear DNA
bodies**: *Tetrahymena* chromatin extrusion bodies (EBs) and mammalian micronuclei (MN).

**detect** (CNN patch classifier) → **review** points in Fiji → **measure** (FIJIDTAcc) →
**segment** (U-Net) → **stats**, all exchanging one CSV format. A napari UI is next.

FIJIDTAcc itself stays in [patpando/FIJIDTA](https://github.com/patpando/FIJIDTA); this repo keeps
an unchanged copy plus a headless copy that Python can run.

## Quick start

```
pip install -e ".[dev]"
# put your .pth weights in weights/ (see weights/README.md)
ebmn detect path/to/tifs -o points.csv --overlay-csv overlay.csv   # CNN candidates
#   review overlay.csv with fiji/FIJIMacroCoordResults2Overlay.ijm, which saves premarked TIFFs
ebmn measure path/to/premarked out/ --fiji /path/to/ImageJ-win64.exe  # FIJIDTAcc, no dialogs
ebmn convert out/<table>.csv results_points.csv                      # back to the shared format
```

## Layout

| path | what |
|---|---|
| `fiji/` | FIJIDTAcc (original + headless copy), CSV → overlay review macro |
| `ebmn/io.py` | shared points/results CSV format (`ebmn-points v1`) and readers for older CSVs |
| `ebmn/preprocess.py`, `ebmn/detect_cnn.py` | CNN1 inference, ported from `CNN1EBClassifier.ipynb` |
| `ebmn/fiji_bridge.py` | runs FIJIDTAcc headless from Python |
| `configs/` | per organism/magnification settings, in microns |
| `tests/golden/` | golden test locking FIJIDTAcc results on real stacks |

See [CLAUDE.md](CLAUDE.md) for the rules AI assistants (Claude, Copilot) follow in this repo.
