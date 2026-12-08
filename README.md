# FIJIDTA-CNN-workflow

<img width="1224" height="854" alt="image" src="https://github.com/user-attachments/assets/ff06313f-65d5-4998-b4b2-203cf1859e40" />

The full workflow around [FIJIDTAcc](https://github.com/patpando/FIJIDTA) for **extranuclear DNA
bodies**: *Tetrahymena* chromatin extrusion bodies (EBs) and mammalian micronuclei (MN).

**detect** (CNN patch classifier) → **review** points in Fiji → **measure** (FIJIDTAcc) →
**segment** (U-Net) → **stats**, all exchanging one CSV format. A napari UI is next.

FIJIDTAcc itself stays in [patpando/FIJIDTA](https://github.com/patpando/FIJIDTA); this repo keeps
an unchanged copy plus a headless copy that Python can run.

## The app (napari)

```
pip install -e ".[ui]"
ebmn ui path/to/stack.tif        # or open napari and pick Plugins > EB / MN workflow
```

1. **Open** a DAPI stack. Existing Fiji point marks load as the *EB marks* layer.
2. **Find candidates** with the CNN, set the minimum confidence, **Accept shown**.
3. **Review**: add or delete marks on each EB's slice (napari's point tools).
4. **Measure with FIJIDTAcc**: runs the macro on your marks (set the Fiji launcher once) and
   draws each EB as a circle of its measured area, green = good, red = bad, yellow = saturated.
   Click a table row to jump to that EB.
5. **Save premarked TIFF** (opens in Fiji/FIJIDTAcc as usual) or **export** marks and results CSVs.
6. **Add this image to the training set**: EBs FIJIDTAcc rated good become "EB" examples, CNN
   suggestions you deleted become "not an EB" examples.
7. **Train CNN on the training set**: trains a new model (a minute or two on a laptop CPU),
   checks it on a held-out image, and selects it for step 2. Repeat: every reviewed image makes
   the next suggestions better.

Command line: `ebmn train training/training_set.csv -o weights/my_cnn.pth`.


## Quick start (command line)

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
