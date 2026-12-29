"""Command line entry point: ``ebmn detect`` / ``measure`` / ``cells`` / ``review`` / ``stats`` / ``train`` / ``model`` / ``tune`` / ``ui`` / ``to-zarr`` / ``package``."""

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
    d.add_argument("-c", "--config", default="tetrahymena_eb_40x",
                   help="preset name, or body/objective/microscope such as mn/63x/confocal")
    d.add_argument("-w", "--weights", help="path to .pth (overrides config)")
    d.add_argument("-o", "--out", default="points.csv")
    d.add_argument("--overlay-csv", help="also write the layout FIJIMacroCoordResults2Overlay.ijm reads")
    d.add_argument("--device", default="cpu")
    d.add_argument("--workspace", help="also save each image's candidates in this workspace folder")

    m = sub.add_parser("measure", help="run FIJIDTAcc on premarked TIFFs (Python engine, or Fiji)")
    m.add_argument("images")
    m.add_argument("out_dir")
    m.add_argument("-c", "--config", default="tetrahymena_eb_40x",
                   help="preset name, or body/objective/microscope such as mn/63x/confocal")
    m.add_argument("--fiji", help="Fiji launcher (default: $FIJI_EXE); only for --engine fiji")
    m.add_argument("--engine", choices=["python", "fiji"],
                   help="python (default, same results, faster) or fiji (runs the macro in Fiji)")
    m.add_argument("--saturation", choices=["box", "selection"],
                   help="where a saturated pixel makes an EB S: the whole EB box (default, as in the macro) or only "
                        "the EB's selection (Python engine)")
    m.add_argument("--min-pixels", type=int, metavar="N",
                   help="smallest selection that can be Good, in pixels (default: 9 for EBs, 2 for other bodies)")
    m.add_argument("--keep-images", action="store_true",
                   help="also keep FIJIDTAcc's EB images (image stacks and masks come from Fiji)")
    m.add_argument("--deconvolved", action="store_true",
                   help="stacks come from ebmn deconvolve: don't flag saturation (it is judged on raw data)")

    ce = sub.add_parser("cells", help="outline cells and count EBs per cell (saved in a workspace)")
    ce.add_argument("images", help="TIFF file or folder (subfolders included)")
    ce.add_argument("-w", "--workspace", default="ebmn_output", help="workspace folder (default ebmn_output)")
    ce.add_argument("-c", "--config", help="preset name, or body/objective/microscope such as mn/63x/confocal (default: the "
                         "workspace's own settings; tetrahymena_eb_40x for a new one)")
    ce.add_argument("--channel", type=int, help="DAPI channel (default: config image.dapi_channel)")
    ce.add_argument("--outline", choices=["whole", "dapi", "fluorescence", "dic"],
                    help="what the cells are outlined on; whole: the DIC edge, one cell per MAC, and MACs, MICs and EBs measured")
    ce.add_argument("--measure-only", action="store_true",
                    help="keep all saved outlines and only measure each cell's MAC, MICs and EBs (results/whole_cells.csv)")
    ce.add_argument("--model", help="outline with this trained cell model (.pth from ebmn model train)")
    ce.add_argument("--outline-channel", type=int, help="1-based channel for --outline fluorescence / dic")
    ce.add_argument("--pixel-um", type=float, help="pixel size, for files that have none")
    ce.add_argument("--keep", action="store_true", help="keep all outlines already saved (outlines checked by hand are always kept)")

    st = sub.add_parser("stats", help="mixed-effects model: EB measure ~ group + (1 | cell), Dunnett vs a control (needs R)")
    st.add_argument("source", help="a workspace folder (its groups), or an old FIJIDTAcc results table (.csv / .xlsx)")
    st.add_argument("--control", help="control group (workspace: default the reference group, the first ticked)")
    st.add_argument("--groups", nargs="+", help="workspace groups to compare (default: the ticked ones)")
    st.add_argument("--measure", default="Area", help="FIJIDTAcc column (Area, Mean, circularity, ...)")
    st.add_argument("--all-ebs", action="store_true", help="use every measured EB, not only those rated G")
    st.add_argument("--random", choices=["cell", "image_cell", "batch_cell", "batch_image_cell"], default="cell",
                    help="random effects: cell (default), image + cell, imaging date + cell, or imaging date + image + cell")
    st.add_argument("--data", default="raw", choices=["raw", "deconvolved"])
    st.add_argument("-w", "--workspace", help="table: workspace whose images have cells outlined (finds each EB's cell)")
    st.add_argument("--cell-column", help="table: column with the cell number (default: one named Cell)")
    st.add_argument("--group-pattern", default=r"^[^_]+_([^_]+)",
                    help="table: regular expression whose first ( ) is the group in each Label (default: 2nd part)")
    st.add_argument("--sheet", default="0", help="table: Excel sheet name or number")
    st.add_argument("--nsim", type=int, default=500, help="simulations for the residual checks")
    st.add_argument("--classic", action="store_true",
                    help="workspace: also Welch t-test + Mann-Whitney U (Holm) and the strain animation; "
                         "R optional (results/stats/)")
    st.add_argument("--not-reviewed", action="store_true",
                    help="workspace: use FIJIDTAcc's calls, ignoring the hand review")
    st.add_argument("-o", "--out", help="output folder")

    t = sub.add_parser("train", help="train a new CNN from a training-set CSV (see ebmn.train)")
    t.add_argument("training_csv")
    t.add_argument("-o", "--out", default="weights/ebmn_cnn.pth")
    t.add_argument("-c", "--config", default="tetrahymena_eb_40x",
                   help="preset name, or body/objective/microscope such as mn/63x/confocal")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--val", nargs="*", help="image names to hold out for the recall check")
    t.add_argument("--device", default="cpu")

    mo = sub.add_parser("model", help="ID models: learn to outline cells from your corrected outlines (see ebmn.masks)")
    mo.add_argument("action", choices=["pick", "status", "done", "export", "train", "test"],
                    help="pick: images to correct, over strains and dates, some set aside for testing; status: what is "
                         "finished; done: tick images as finished; export: black and white masks + example pictures; "
                         "train: a model on the training images; test: score it on the images set aside")
    mo.add_argument("images", nargs="*", help="done: image ids")
    mo.add_argument("-w", "--workspace", required=True)
    mo.add_argument("--object", choices=["cell", "mac", "mic", "eb"], default="cell", help="cells first; the others follow")
    mo.add_argument("-c", "--config", default="tetrahymena_eb_40x")
    mo.add_argument("-n", type=int, default=30, help="pick: images in all (ask for more later to add images)")
    mo.add_argument("--strains", nargs="+", help="pick: only these strains (default: all; capital letters don't matter)")
    mo.add_argument("--test-fraction", type=float, default=0.2, help="pick: share of images set aside")
    mo.add_argument("--seed", type=int, default=0)
    mo.add_argument("--rounds", type=int, default=40, help="train: rounds of training")
    mo.add_argument("--model", help="test: the .pth (default: the newest)")
    mo.add_argument("--unchecked", action="store_true",
                    help="trial run: also use picked images whose outlines you have not finished")

    u = sub.add_parser("ui", help="open the napari interface")
    u.add_argument("image", nargs="?", help="TIFF stack to open")

    z = sub.add_parser("to-zarr", help="one-time copy of a folder of TIFF stacks to OME-Zarr (faster on network drives)")
    z.add_argument("src", help="TIFF file or folder (subfolders included)")
    z.add_argument("dst", help="output folder; the subfolder layout is kept")
    z.add_argument("--chunk", type=int, default=512, help="tile size in pixels (default 512)")

    dc = sub.add_parser("deconvolve", help="copies of stacks with a deconvolved DAPI channel (marks kept), for ebmn measure")
    dc.add_argument("src", help="TIFF file or folder (subfolders included)")
    dc.add_argument("dst", help="output folder; the subfolder layout is kept")
    dc.add_argument("-c", "--config", default="tetrahymena_eb_40x",
                   help="preset name, or body/objective/microscope such as mn/63x/confocal")
    dc.add_argument("--na", type=float, help="objective NA (overrides config psf.na)")
    dc.add_argument("--immersion", choices=["air", "water", "glycerol", "silicone", "oil"])
    dc.add_argument("--emission-nm", type=float)
    dc.add_argument("--iterations", type=int)
    dc.add_argument("--bead", help="measured PSF: TIFF z-stack of one bead")

    k = sub.add_parser("package", help="zip a workspace's outputs (no raw images; no .pth unless --weights)")
    k.add_argument("workspace")
    k.add_argument("-o", "--out")
    k.add_argument("--weights", action="store_true", help="include trained .pth files")

    tu = sub.add_parser("tune", help="parameter tuning: random search + k-fold CV, held-out test images (see ebmn.tune)")
    tu.add_argument("stage", choices=["fijidtacc", "detect"])
    src = tu.add_mutually_exclusive_group(required=True)
    src.add_argument("--labels", help="labels CSV: image_path, x, y, slice, [quality G/B], [group]")
    src.add_argument("--tables", nargs="+", help="FIJIDTAcc results tables you checked by hand (Quality = your call); "
                     "needs --images")
    tu.add_argument("--images", help="folder with the images the tables were made from (searched recursively)")
    tu.add_argument("-o", "--out", default="tune_out", help="output folder (its split.csv locks the test images)")
    tu.add_argument("-c", "--config", default="tetrahymena_eb_40x",
                    help="settings to start from (trial 0): preset name, body/objective/microscope, or YAML")
    tu.add_argument("--trials", type=int, default=100, help="settings tried, including the starting one")
    tu.add_argument("--folds", type=int, default=5)
    tu.add_argument("--test-fraction", type=float, default=0.2)
    tu.add_argument("--seed", type=int, default=0)
    tu.add_argument("--space", help="YAML search space (default: ebmn.tune FIJIDTACC_SPACE / DETECT_SPACE)")
    tu.add_argument("--objective", help="fijidtacc: balanced_accuracy (default), kappa, f1_G...; detect: f1 (default)...")
    tu.add_argument("-w", "--weights", help="detect: CNN weights (.pth); default from the config")
    tu.add_argument("--match-px", type=float, default=10.0, help="detect: a detection this close to a mark is a hit")
    tu.add_argument("--jobs", type=int, default=1, help="images measured in parallel")
    tu.add_argument("--no-test", action="store_true", help="only cross-validate; leave the test images unopened")

    rv = sub.add_parser("review", help="hand review: make the review sample, export the answer key, summary")
    rv.add_argument("action", choices=["sample", "labels", "tables", "summary", "checks"],
                    help="sample: random EBs spread over groups; labels: answer key for 'ebmn tune --labels'; "
                         "tables: results/reviewed_results.csv + reviewed_cells.csv + counts per image and group; summary: what was reviewed; "
                         "checks: find selections that look wrong (tiny, far slice, off the mark, smaller than the spot, "
                         "two bodies, same EB twice, only one slice passed) "
                         "-> results/selection_checks.csv")
    rv.add_argument("-w", "--workspace", required=True)
    rv.add_argument("-n", type=int, default=300, help="sample: EBs")
    rv.add_argument("--max-per-image", type=int, default=10)
    rv.add_argument("--seed", type=int, default=0)
    rv.add_argument("-o", "--out", help="labels: where to write (default review/labels.csv)")
    rv.add_argument("--group-level", type=int, help="labels: keep this many group levels (1 = strain)")

    v = sub.add_parser("convert", help="convert any known points/results CSV to ebmn-points v1")
    v.add_argument("src")
    v.add_argument("dst")

    a = ap.parse_args(argv)
    if a.cmd == "detect":
        from .detect_cnn import detect_folder

        pts = detect_folder(a.images, load_config(a.config), a.weights, a.device)
        io.write_points(pts, a.out)
        if a.workspace:
            from .stack import list_images
            from .workspace import Workspace

            ws = Workspace.for_images(a.workspace, a.images, default_config=a.config)
            for path in list_images(a.images):
                ws.save_candidates(path, pts[pts["image"] == path.name], a.weights or load_config(a.config)["detect"]["weights"])
        if a.overlay_csv:
            io.to_overlay_csv(pts, a.overlay_csv)
        print(f"{len(pts)} candidates written to {a.out}")
    elif a.cmd == "measure":
        from .fiji_bridge import run_measure

        cfg = load_config(a.config)
        if a.deconvolved:
            cfg["fijidtacc"]["saturated_value"] = 65535
        if a.saturation:
            cfg["fijidtacc"]["saturation_check"] = a.saturation
        if a.min_pixels is not None:
            cfg["fijidtacc"]["min_pixels"] = a.min_pixels
            cfg["fijidtacc"].pop("min_area_px", None)
        r = run_measure(cfg, a.images, a.out_dir, a.fiji, engine=a.engine, keep_images=a.keep_images)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        return r.returncode
    elif a.cmd == "cells":
        from pathlib import Path

        from . import cells, stack
        from .batch import cells_images
        from .workspace import Workspace

        from .workspace import WORKSPACE_FILE

        f = Path(a.workspace) / WORKSPACE_FILE  # an existing workspace's own settings, unless -c names others
        own = Workspace(a.workspace).settings if f.exists() else {}
        name = a.config or own.get("config") or "tetrahymena_eb_40x"
        cfg = load_config(name)
        cs = cfg.setdefault("cells", {})
        if a.outline:
            cs["outline"] = a.outline
        if a.outline_channel:
            cs["outline_channel"] = a.outline_channel
        if a.model:
            cs.update(outline="model", outline_model=a.model)
        ch = a.channel or int((not a.config and own.get("dapi_channel")) or cfg["image"]["dapi_channel"])
        src = Path(a.images)
        files = [src] if src.is_file() else list(stack.list_images(src))
        ws = Workspace.for_images(a.workspace, src, config=a.config, default_config=name)

        def pixel_um(p):
            return a.pixel_um or ws.image_info(p).get("pixel_um") or stack.stack_info(p).pixel_um

        if a.measure_only:
            from .batch import whole_images

            rep = whole_images(ws, files, cfg, ch, pixel_um)
            print(rep.text("Measured the cells, MACs, MICs and EBs of"))
            print(f"One row per cell in {ws.results_dir / 'whole_cells.csv'}")
            return 1 if rep.failed else 0
        rep = cells_images(ws, files, cfg, ch, pixel_um, keep=a.keep)
        allc = ws.all_cells()
        for iid in rep.done:
            t = allc[allc["image_id"] == iid]
            sm = cells.summary(t)
            print(f"{iid}: {len(t)} cells ({sm['cells_flagged']} flagged), "
                  f"{sm['ebs_per_cell']:.2f} EBs per cell, {sm['pct_cells_with_eb']:.0f}% with an EB")
        print(rep.text("Outlined cells in"))
        print(f"Cells saved in {ws.root} (results/all_cells.csv)")
    elif a.cmd == "review":
        from . import review
        from .workspace import Workspace

        ws = Workspace(a.workspace)
        if a.action == "sample":
            s = review.make_sample(ws, a.n, a.seed, a.max_per_image)
            print(f"{len(s)} EBs in review/sample.csv:")
            print(s["stratum"].value_counts().sort_index().to_string())
        elif a.action == "labels":
            print(f"Answer key: {review.Review(ws).export_labels(a.out, a.group_level)}")
        elif a.action == "tables":
            r = review.Review(ws)
            res = r.reviewed_results()
            cel = r.reviewed_cells(res)
            _, groups = r.counts(res, cel)
            print(f"{len(res)} EBs, {len(cel)} cells in {ws.root / 'results'} (+ review_counts_images.csv, review_counts_groups.csv)")
            if len(groups):
                print(groups[["group", "images", "cells_counted", "cells_excluded", "ebs_G", "ebs_B", "macs", "mics",
                              "mitotic_mics"]].to_string(index=False))
        elif a.action == "checks":
            t = review.check_selections(ws, progress=lambda k, n, iid: print(f"[{k + 1}/{n}] {iid}", flush=True))
            bad = t[t["Selection check"].astype(str) != ""]
            print(f"{len(bad)} of {len(t)} selections look wrong -> {ws.root / 'results' / 'selection_checks.csv'}")
            for reason in review.CHECK_REASONS:
                print(f"  {reason}: {int(t['Selection check'].astype(str).str.contains(reason).sum())}")
        else:
            print(review.Review(ws).summary_text())
    elif a.cmd == "stats":
        from pathlib import Path

        from . import mixed
        from .groups import Groups
        from .workspace import WORKSPACE_FILE, Workspace

        src = Path(a.source)
        if src.is_dir():
            if not (src / WORKSPACE_FILE).exists():
                print(f"{src} is not an ebmn workspace", file=sys.stderr)
                return 2
            ws, g = Workspace(src), Groups(src)
            paths = a.groups or list(g.held)
            if len(paths) < 2:
                print("Name at least two groups (--groups) or tick them in Compare groups.", file=sys.stderr)
                return 2
            if a.control and a.control not in paths:
                paths = [a.control] + paths
            if a.classic:
                from . import stats

                r = stats.run_all(ws, g, paths, control=a.control, measure=a.measure, random=a.random,
                                  folder=a.out, data=a.data, reviewed=not a.not_reviewed, nsim=a.nsim)
                print(r.report_md.read_text())
                print(f"Report, tables and animations in {r.folder}")
                return 0
            res = mixed.from_workspace(ws, g, paths, control=a.control, data=a.data, good_only=not a.all_ebs,
                                       measure=a.measure, random=a.random, folder=a.out, nsim=a.nsim,
                                       reviewed=not a.not_reviewed)
        else:
            if not a.control:
                print("Give the control group, e.g. --control SB210", file=sys.stderr)
                return 2
            sheet = int(a.sheet) if str(a.sheet).isdigit() else a.sheet
            res = mixed.from_table(src, a.control, a.group_pattern, measure=a.measure, good_only=not a.all_ebs,
                                   cell_col=a.cell_column, ws=Workspace(a.workspace) if a.workspace else None,
                                   random=a.random, folder=a.out, sheet=sheet, nsim=a.nsim)
        print(res.table().to_string(index=False))
        bad = res.diagnostics[~res.diagnostics["ok"].astype(bool)]
        print("Checks: all OK" if bad.empty else "Checks to look at: " + ", ".join(bad["check"]))
        print(f"Report, tables and diagnostics.png in {res.folder}")
    elif a.cmd == "train":
        from .train import read_training_set, train

        train(read_training_set(a.training_csv), load_config(a.config), a.out, epochs=a.epochs,
              val_images=a.val, device=a.device)
    elif a.cmd == "model":
        return _model(a)
    elif a.cmd == "tune":
        from . import tune

        if a.tables:
            if not a.images:
                ap.error("--tables needs --images")
            from pathlib import Path

            Path(a.out).mkdir(parents=True, exist_ok=True)
            labels_csv = Path(a.out) / "labels.csv"
            tune.labels_from_tables(a.tables, a.images).to_csv(labels_csv, index=False)
        else:
            labels_csv = a.labels
        cfg = load_config(a.config)
        items = tune.read_labels(labels_csv)
        r = tune.tune(a.stage, items, cfg, a.out, n_trials=a.trials, folds=a.folds, test_fraction=a.test_fraction,
                      seed=a.seed, space=tune.read_space(a.space, a.stage) if a.space else None,
                      objective=a.objective, weights=a.weights or cfg.get("detect", {}).get("weights"),
                      match_px=a.match_px, jobs=a.jobs, evaluate_test=not a.no_test,
                      progress=lambda k, n: print(f"image {k}/{n}", file=sys.stderr))
        print(r.report)
        print(f"Results in {r.out_dir}")
    elif a.cmd == "ui":
        from .ui.loading import Loading, starting_app

        starting_app()  # so the loading window can show before napari (the slow part) is imported
        with Loading("Starting ebmn…", now=True) as ld:
            ld.step("Loading napari (the first start after an install can take a minute)")
            import napari

            from .ui.widget import EBMNWidget

            ld.step("Opening the viewer")
            viewer = napari.Viewer(title="ebmn: EB / MN workflow")
            ld.step("Building the panel")
            w = EBMNWidget(viewer)
            viewer.window.add_dock_widget(w, name="EB / MN workflow", area="right")
            if a.image:
                ld.step(f"Opening {a.image}")
                w.load(a.image)
        napari.run()
    elif a.cmd == "to-zarr":
        from pathlib import Path

        from .stack import list_images, to_ome_zarr

        src, dst = Path(a.src), Path(a.dst)
        files = [src] if src.is_file() else [p for p in list_images(src) if p.is_file()]
        for f in files:
            rel = f.name if src.is_file() else f.relative_to(src)
            out = (dst / rel).with_suffix(".ome.zarr")
            if out.exists():
                print(f"skip {out} (exists)")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            to_ome_zarr(f, out, a.chunk)
            print(f"{f} -> {out}")
    elif a.cmd == "deconvolve":
        from pathlib import Path

        from .psf import PSFSettings, deconvolve_dapi, write_stack_with_dapi
        from .stack import list_images, read_marks

        cfg = load_config(a.config)
        psf_cfg = dict(cfg.get("psf") or {})
        for key, val in (("na", a.na), ("immersion", a.immersion), ("iterations", a.iterations), ("bead_psf", a.bead)):
            if val is not None:
                psf_cfg[key] = val
        if a.emission_nm:
            psf_cfg["emission_um"] = a.emission_nm / 1000.0
        ps = PSFSettings.from_dict(psf_cfg)
        ps.check()
        ch = int(cfg["image"]["dapi_channel"])
        src, dst = Path(a.src), Path(a.dst)
        files = [src] if src.is_file() else [p for p in list_images(src) if p.is_file()]
        for f in files:
            out = dst / (f.name if src.is_file() else f.relative_to(src))
            decon, _ = deconvolve_dapi(f, ch, ps)
            write_stack_with_dapi(f, out, decon, ch, read_marks(f))
            print(f"{f} -> {out}")
        print(f"Measure them with: ebmn measure \"{dst}\" <results folder> --deconvolved")
    elif a.cmd == "package":
        from .workspace import Workspace

        print(Workspace(a.workspace).package(a.out, include_weights=a.weights))
    elif a.cmd == "convert":
        io.write_points(io.read_points(a.src), a.dst)
    return 0


def _model(a) -> int:
    from pathlib import Path

    from . import masks
    from .review import Review
    from .workspace import WORKSPACE_FILE, Workspace

    if not (Path(a.workspace) / WORKSPACE_FILE).exists():
        print(f"{a.workspace} is not an ebmn workspace", file=sys.stderr)
        return 2
    ws, cfg = Workspace(a.workspace), load_config(a.config)
    try:
        masks.target(a.object)
    except NotImplementedError as e:
        print(e, file=sys.stderr)
        return 2
    if a.action == "pick":
        try:
            _, notes = masks.pick(ws, a.n, a.test_fraction, a.seed, a.object, a.strains)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
        print("\n".join([masks.status_text(ws, a.object), *notes]))
    elif a.action == "status":
        print(masks.status_text(ws, a.object))
    elif a.action == "done":
        known = set(ws.manifest()["image_id"].astype(str))
        for iid in a.images:
            if iid not in known:
                print(f"{iid}: not in this workspace", file=sys.stderr)
                return 2
            masks.mark_done(ws, iid, by=Review(ws).reviewer, name=a.object)
        print(masks.status_text(ws, a.object))
    elif a.action == "export":
        idx, problems = masks.export(ws, cfg, a.object, a.unchecked,
                                     progress=lambda k, n: print(f"image {k}/{n}", file=sys.stderr))
        for iid, why in problems.items():
            print(f"{iid}: {why}", file=sys.stderr)
        n = int(idx["cells"].astype(int).sum()) if len(idx) else 0
        print(f"{len(idx)} images, {n} cells, masks and examples in {masks.folder(ws, a.object)}")
        return 1 if problems else 0
    elif a.action == "train":
        from . import idmodel

        print(f"Saved {idmodel.train(ws, cfg, a.object, rounds=a.rounds, seed=a.seed, unchecked=a.unchecked)}")
    else:
        from . import idmodel

        found = sorted(ws.models_dir.glob(f"{a.object}_unet_*.pth"))
        if not a.model and not found:
            print("No model yet: ebmn model train", file=sys.stderr)
            return 2
        _, text, out = idmodel.test(ws, a.model or found[-1], a.object, a.unchecked, Review(ws).reviewer)
        print(f"{text}\nReport and pictures in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
