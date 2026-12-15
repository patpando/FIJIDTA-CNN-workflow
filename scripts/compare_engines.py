"""Side by side: FIJIDTAcc in Fiji vs the Python engine, EB by EB.

Measures premarked TIFFs with the Python engine (``ebmn.fijidtacc``) and compares every EB with a
Fiji run of the macro on the same images: the result columns, and the final selection pixel by pixel
(from the EB box TIFFs FIJIDTAcc saves, ``G_<image>EB<n>.tif`` with the selection as overlay).

    python scripts/compare_engines.py <premarked folder> <Fiji output folder> -o compare/
    python scripts/compare_engines.py <premarked folder> --run-fiji -o compare/   # runs Fiji ($FIJI_EXE)

Writes ``comparison.csv`` (one row per EB, Fiji and Python values next to each other),
``side_by_side.png`` (each EB box: Fiji's selection | Python's selection | differing pixels, with an
intensity bar in a.u. for the EB's display range) and
prints a summary. The PNG shows image crops, so keep it out of git (CLAUDE.md rule 4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ebmn import fijidtacc, ijport
from ebmn.config import load_config
from ebmn.io import read_fijidtacc_table

COLUMNS = ["Quality", "Area", "Mean", "EB Threshold", "watershed", "circularity", "Center X", "Center Y", "Slice"]


def fiji_selection(tif: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """(box image, selection mask) from an EB box TIFF saved by FIJIDTAcc."""
    import roifile
    import tifffile

    if not tif.exists():
        return None
    img = tifffile.imread(tif)
    rois = roifile.roiread(tif) or []
    mask = np.zeros(img.shape, bool)
    for roi in rois[:1]:
        for poly in roi.coordinates(multi=True):
            mask ^= ijport.polygon_mask([tuple(p) for p in np.asarray(poly)], img.shape)
    return img, mask


def compare(images: Path, fiji_dir: Path, cfg: dict) -> tuple[pd.DataFrame, list]:
    tables = sorted(fiji_dir.glob("*.csv"))
    if not tables:
        raise SystemExit(f"no FIJIDTAcc table in {fiji_dir}")
    fiji = read_fijidtacc_table(tables[0]).set_index(["Label", "Mark"])
    channel = int(cfg["image"]["dapi_channel"])
    rows, panels = [], []
    for path in sorted(p for p in images.iterdir() if p.suffix.lower() in (".tif", ".tiff")):
        img = fijidtacc.load_image(path, channel)
        for r in fijidtacc.measure_image(img, cfg):
            key = (r["Label"], int(r["Mark"]))
            f = fiji.loc[key] if key in fiji.index else None
            row = {"Label": key[0], "Mark": key[1]}
            worst = 0.0
            for c in COLUMNS:
                pv, fv = r.get(c), (f[c] if f is not None else None)
                if isinstance(pv, (float, np.floating)):
                    pv = round(float(pv), 3)  # Fiji's table shows 3 decimals
                row[f"{c} Fiji"], row[f"{c} Python"] = fv, pv
                if c != "Quality" and fv is not None and pv is not None:
                    worst = max(worst, abs(float(fv) - float(pv)))
            row["same quality"] = f is not None and str(f["Quality"]) == r["Quality"]
            row["largest difference"] = round(worst, 6)
            box = r["_box"]
            py_mask = box.sel.region.mask if box.sel is not None and box.sel.region is not None else None
            fj = fiji_selection(fiji_dir / f"{f['Quality'] if f is not None else r['Quality']}_{key[0]}EB{key[1]}.tif")
            if fj is not None and py_mask is not None and fj[1].shape == py_mask.shape:
                row["selection pixels Fiji"] = int(fj[1].sum())
                row["selection pixels Python"] = int(py_mask.sum())
                row["selection pixels differing"] = int((fj[1] ^ py_mask).sum())
                row["same box image"] = bool(np.array_equal(fj[0], np.asarray(box.img)))
                panels.append((key, r["Quality"], fj[0], fj[1], py_mask))
            rows.append(row)
    return pd.DataFrame(rows), panels


def outline(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as nd

    return mask & ~nd.binary_erosion(mask)


def figure(panels: list, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ebmn.explain import intensity_bar

    n = len(panels)
    cols = 3  # EBs per figure row, each EB = 3 panels
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols * 3, figsize=(cols * 3 * 1.6, rows * 2.2))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (key, q, img, fmask, pmask) in enumerate(panels):
        r, c = divmod(i, cols)
        lo, hi = np.percentile(img, [1, 99.8])
        for j, (mask, title, color) in enumerate(((fmask, "Fiji", (1, 0.85, 0)), (pmask, "Python", (0, 0.9, 1)))):
            ax = axes[r, c * 3 + j]
            rgb = np.clip((img.astype(float) - lo) / max(hi - lo, 1), 0, 1)
            rgb = np.dstack([rgb] * 3)
            rgb[outline(mask)] = color
            ax.imshow(rgb, interpolation="nearest")
            ax.set_title(f"{title}" + (f"\n{key[0][:16]} EB{key[1]} ({q})" if j == 0 else "\n"), fontsize=6)
            if j == 1:  # Fiji and Python panels share this EB's display range
                intensity_bar(ax, lo, max(hi, lo + 1), horizontal=True, fontsize=4.5, color="black")
        ax = axes[r, c * 3 + 2]
        diff = fmask ^ pmask
        ax.imshow(diff, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"differing pixels\n{int(diff.sum())}", fontsize=6)
    fig.suptitle("FIJIDTAcc final selection per EB: Fiji (yellow) vs Python engine (cyan)", fontsize=9)
    fig.tight_layout(h_pad=3.0)  # room under each row for the intensity bars
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", type=Path, help="folder of premarked TIFFs")
    ap.add_argument("fiji_dir", type=Path, nargs="?", help="FIJIDTAcc's output folder from a Fiji run")
    ap.add_argument("--run-fiji", action="store_true", help="run the macro in Fiji first ($FIJI_EXE)")
    ap.add_argument("-c", "--config", default="tetrahymena_eb_40x")
    ap.add_argument("-o", "--out", type=Path, default=Path("engine_comparison"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    a.out.mkdir(parents=True, exist_ok=True)
    fiji_dir = a.fiji_dir
    if a.run_fiji:
        from ebmn.fiji_bridge import run_fijidtacc

        fiji_dir = a.out / "fiji"
        cfg_f = {**cfg, "fijidtacc": {**cfg["fijidtacc"], "post_process": False}}
        run_fijidtacc(cfg_f, a.images, fiji_dir)
    if fiji_dir is None:
        ap.error("give the Fiji output folder or --run-fiji")
    table, panels = compare(a.images, fiji_dir, cfg)
    table.to_csv(a.out / "comparison.csv", index=False)
    if panels:
        figure(panels, a.out / "side_by_side.png")
    n = len(table)
    same_q = int(table["same quality"].sum())
    print(f"{n} EBs: same quality {same_q}/{n}; largest difference in any result column "
          f"{table['largest difference'].max():g}")
    if "selection pixels differing" in table:
        sel = table["selection pixels differing"].dropna()
        print(f"final selections compared pixel by pixel: {int((sel == 0).sum())}/{len(sel)} identical; "
              f"EB box images identical: {int(table['same box image'].sum())}/{len(sel)}")
    return 0 if same_q == n else 1


if __name__ == "__main__":
    sys.exit(main())
