"""Command line entry point: ``ebmn detect`` / ``ebmn measure`` / ``ebmn convert``."""

from __future__ import annotations

import argparse
import sys

from . import io
from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ebmn", description="EB / micronucleus analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="CNN detection on a folder of TIFFs -> points CSV")
    d.add_argument("images")
    d.add_argument("-c", "--config", default="tetrahymena_eb_40x")
    d.add_argument("-w", "--weights", help="path to .pth (overrides config)")
    d.add_argument("-o", "--out", default="points.csv")
    d.add_argument("--overlay-csv", help="also write the layout FIJIMacroCoordResults2Overlay.ijm reads")
    d.add_argument("--device", default="cpu")

    m = sub.add_parser("measure", help="run FIJIDTAcc headless on premarked TIFFs")
    m.add_argument("images")
    m.add_argument("out_dir")
    m.add_argument("-c", "--config", default="tetrahymena_eb_40x")
    m.add_argument("--fiji", help="Fiji launcher (default: $FIJI_EXE)")

    t = sub.add_parser("train", help="train a new CNN from a training-set CSV (see ebmn.train)")
    t.add_argument("training_csv")
    t.add_argument("-o", "--out", default="weights/ebmn_cnn.pth")
    t.add_argument("-c", "--config", default="tetrahymena_eb_40x")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--val", nargs="*", help="image names to hold out for the recall check")
    t.add_argument("--device", default="cpu")

    u = sub.add_parser("ui", help="open the napari interface")
    u.add_argument("image", nargs="?", help="TIFF stack to open")

    v = sub.add_parser("convert", help="convert any known points/results CSV to ebmn-points v1")
    v.add_argument("src")
    v.add_argument("dst")

    a = ap.parse_args(argv)
    if a.cmd == "detect":
        from .detect_cnn import detect_folder

        pts = detect_folder(a.images, load_config(a.config), a.weights, a.device)
        io.write_points(pts, a.out)
        if a.overlay_csv:
            io.to_overlay_csv(pts, a.overlay_csv)
        print(f"{len(pts)} candidates written to {a.out}")
    elif a.cmd == "measure":
        from .fiji_bridge import run_fijidtacc

        r = run_fijidtacc(load_config(a.config), a.images, a.out_dir, a.fiji)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        return r.returncode
    elif a.cmd == "train":
        from .train import read_training_set, train

        train(read_training_set(a.training_csv), load_config(a.config), a.out, epochs=a.epochs,
              val_images=a.val, device=a.device)
    elif a.cmd == "ui":
        import napari

        from .ui.widget import EBMNWidget

        viewer = napari.Viewer(title="ebmn: EB / MN workflow")
        w = EBMNWidget(viewer)
        viewer.window.add_dock_widget(w, name="EB / MN workflow", area="right")
        if a.image:
            w.load(a.image)
        napari.run()
    elif a.cmd == "convert":
        io.write_points(io.read_points(a.src), a.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
