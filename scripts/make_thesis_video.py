"""A short video (MP4, no sound) that walks through how FIJIDTAcc measures one EB, using a real
stack and FIJIDTAcc's own results, plus the explainer animations.

    python scripts/make_thesis_video.py STACK.tif RESULTS.csv --mark 1 --out thesis.mp4 \
        [--explainers explainers/] [--extra gallery.png ...]

STACK is a Fiji/ImageJ hyperstack, RESULTS a FIJIDTAcc results table containing that stack's rows
(Label = file stem). A table from FIJIDTAcc itself (with its per-slice columns) gives exact per-slice numbers. Channel names, colors and which channels go in the merge are options. Needs ffmpeg.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from ebmn import io, stack  # noqa: E402
from ebmn.explain import BG, FG, GOOD, channel_panel, eb_figure, explain_gif  # noqa: E402

W, H, FPS = 1280, 720, 10


def card(title: str, sub: str = "", tag: str = "") -> Image.Image:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    fig.text(0.5, 0.56, title, ha="center", va="center", fontsize=34, color=FG)
    if sub:
        fig.text(0.5, 0.42, sub, ha="center", va="center", fontsize=17, color="#aaa", linespacing=1.6)
    if tag:
        fig.text(0.5, 0.2, tag, ha="center", fontsize=12, color=GOOD)
    tmp = Path(tempfile.mkstemp(suffix=".png")[1])
    fig.savefig(tmp, facecolor=BG)
    plt.close(fig)
    return Image.open(tmp).convert("RGB")


def fit(img: Image.Image, caption: str = "", badge: str = "") -> Image.Image:
    """Image letterboxed on a 1280x720 canvas, caption underneath, a small badge top left."""
    from PIL import ImageDraw, ImageFont

    canvas = Image.new("RGB", (W, H), BG)
    room_h = H - (90 if caption else 30)
    img = img.convert("RGB")
    s = min((W - 40) / img.width, room_h / img.height)
    im = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
    canvas.paste(im, ((W - im.width) // 2, 15 + (room_h - im.height) // 2))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), 22)
        small = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), 16)
    except OSError:
        font = small = ImageFont.load_default()
    if caption:
        d.text((W // 2, H - 45), caption, fill=FG, font=font, anchor="mm")
    if badge:
        d.rounded_rectangle((14, 12, 26 + d.textlength(badge, font=small), 40), 6,
                            fill="#3a3f4b" if badge.startswith("Illustration") else "#2f5a37")
        d.text((20, 26), badge, fill=FG, font=small, anchor="lm")
    return canvas


def gif_frames(path: Path):
    im = Image.open(path)
    out = []
    for i in range(getattr(im, "n_frames", 1)):
        im.seek(i)
        out.append((im.convert("RGB"), im.info.get("duration", 500) / 1000))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stack")
    ap.add_argument("results")
    ap.add_argument("--mark", type=int, default=1)
    ap.add_argument("--dapi", type=int, default=2, help="DAPI channel (1-based)")
    ap.add_argument("--names", default="1=DIC,2=DAPI,3=channel 3,4=autofluorescence")
    ap.add_argument("--colors", default="1=gray,2=cyan,3=red,4=magenta")
    ap.add_argument("--merge", default="2,3", help="channels in the merge")
    ap.add_argument("--explainers", default=None, help="folder with the Learn GIFs (make_explainers.py)")
    ap.add_argument("--extra", nargs="*", default=[], help="pictures to show near the end (galleries)")
    ap.add_argument("--fluorescence", default=None, help="fluorescence GIF to use (e.g. one made with your image)")
    ap.add_argument("--zoom-um", type=float, default=30.0, help="field of the zoomed channel picture (µm)")
    ap.add_argument("--title", default="Measuring chromatin extrusion bodies")
    ap.add_argument("--byline", default="FIJIDTAcc, step by step")
    ap.add_argument("--out", default="thesis_video.mp4")
    a = ap.parse_args(argv)

    path = Path(a.stack)
    si = stack.stack_info(path)
    table = io.read_fijidtacc_table(a.results)
    rows = table[table["Label"].astype(str) == path.stem]
    row = rows[rows["Mark"] == a.mark].iloc[0]
    dapi = stack.read_dapi(path, a.dapi)
    names = dict(kv.split("=", 1) for kv in a.names.split(",") if kv)
    colors = dict(kv.split("=", 1) for kv in a.colors.split(",") if kv)
    merge = {int(c) for c in a.merge.split(",") if c}
    ex = Path(a.explainers) if a.explainers else None
    work = Path(tempfile.mkdtemp())
    seq: list[tuple[Image.Image, float]] = []

    def add_gif(p, caption, badge, speed=1.0):
        for im, dur in gif_frames(p):
            seq.append((fit(im, caption, badge), dur / speed))

    def hold(im, secs):
        seq.append((im, secs))

    hold(card(a.title, a.byline, f"{path.name}, EB #{a.mark}"), 3.5)

    # 1. the cells and their channels
    fl = Path(a.fluorescence) if a.fluorescence else (ex / "fluorescence.gif" if ex else None)
    if fl and fl.exists():
        hold(card("1. Seeing DNA", "DAPI binds DNA and glows blue under UV light"), 2)
        add_gif(fl, "UV light: lamp → mirror → sample; blue light back up to the camera", "Illustration")
    hold(card("2. The cells", "One field of view, every channel, then a merge"), 2)
    z = int(row["Slice"])
    planes = []
    for c in range(1, si.shape[1] + 1):
        planes.append({"channel": c, "name": names.get(str(c), ""), "color": colors.get(str(c), "gray"),
                       "plane": np.asarray(stack.lazy_dapi(path, c)[z - 1]), "merge": c in merge})
    mark = pd.DataFrame({"x": [float(row["Center X"])], "y": [float(row["Center Y"])]})
    pan = channel_panel(planes, work / "panel.png", si.pixel_um, f"{path.name}, slice {z}", mark,
                        per_row=int(np.ceil((len(planes) + 1) / 2)))
    hold(fit(Image.open(pan), f"Merge of channels {a.merge}; the circle is EB #{a.mark}", "From your data"), 6)
    half = int(round(a.zoom_um / si.pixel_um / 2))
    cx, cy = int(float(row["Center X"])), int(float(row["Center Y"]))
    H_, W_ = planes[0]["plane"].shape
    x0, y0 = min(max(cx - half, 0), W_ - 2 * half), min(max(cy - half, 0), H_ - 2 * half)
    keep = [p_ for p_ in planes if p_["merge"] or p_["color"] == "gray"]  # DIC + the merged channels
    zoomed = [{**p_, "plane": p_["plane"][y0:y0 + 2 * half, x0:x0 + 2 * half]} for p_ in keep]
    zmark = pd.DataFrame({"x": [float(row["Center X"]) - x0], "y": [float(row["Center Y"]) - y0]})
    zpan = channel_panel(zoomed, work / "panel_zoom.png", si.pixel_um, f"Zoom: {a.zoom_um:g} µm around EB #{a.mark}", zmark,
                         per_row=int(np.ceil((len(zoomed) + 1) / 2)))
    hold(fit(Image.open(zpan), f"Closer: EB #{a.mark} next to its cell's nucleus", "From your data"), 6)

    # 2. the measurement of one EB, from the real stack
    hold(card(f"3. Measuring EB #{a.mark}", "Which slice? Where is its edge? How big is it?"), 2.5)
    g = explain_gif(dapi, row, si.pixel_um, work / "eb.gif", z_um=si.z_um, stack_3d=True)
    add_gif(g, "Every number here is FIJIDTAcc's own result for this EB", "From your data")
    if ex and (ex / "dta.gif").exists():
        add_gif(ex / "dta.gif", "The derivative threshold: the steepest drop along each line marks the edge",
                "Illustration", speed=1.3)
    if ex and (ex / "watershed_3d.gif").exists():
        hold(card("4. Touching nuclei", "Watershed splits an EB from the MAC or MIC it touches"), 2)
        add_gif(ex / "watershed_3d.gif", "Watershed: flood the distance map, split where the basins meet",
                "Illustration")

    # 3. many EBs, many strains
    good = rows[rows["Quality"].astype(str).str[:1] == "G"].head(4)
    if len(good):
        hold(card("5. From one EB to many", "Every good EB of this image, each channel, then the merge"), 2)
        chans = sorted(merge)
        cols = []
        for _, r in good.iterrows():
            zr = int(r["Slice"])
            cols.append({"planes": {c: np.asarray(stack.lazy_dapi(path, c)[zr - 1]) for c in chans},
                         "x": r["Center X"], "y": r["Center Y"],
                         "label": f"EB #{int(r['Mark'])}, {float(r['Area']):.2f} µm²"})
        chs = [{"channel": c, "name": names.get(str(c), f"Ch {c}"), "color": colors.get(str(c), "gray")} for c in chans]
        for colored, label in ((False, "black and white"), (True, "in color")):
            f = eb_figure(cols, chs, work / f"figure_{int(colored)}.png", si.pixel_um, colored=colored)
            hold(fit(Image.open(f), f"Good EBs of this image, channels {a.merge} ({label}), then the merge",
                     "From your data"), 6)
    if a.extra:
        hold(card("6. Many images, many strains", "Every EB, which image it came from, and its strain"), 2)
        for p in a.extra:
            hold(fit(Image.open(p), Path(p).stem.replace("_", " "), "From your data"), 6)
    if ex and (ex / "cnn.gif").exists():
        hold(card("7. Finding EBs with AI", "A CNN looks at small patches and says EB or not"), 2)
        for gif, cap in (("cnn.gif", "CNN1: patch by patch, EB or not, with a confidence"),
                         ("training.gif", "Training: your reviewed marks teach the next model"),
                         ("unet.gif", "CNN2, a U-Net: learns to draw FIJIDTAcc's outline itself")):
            if (ex / gif).exists():
                add_gif(ex / gif, cap, "Illustration")
    if ex and (ex / "pipeline.gif").exists():
        hold(card("8. The workflow", "A CNN suggests, you review, FIJIDTAcc measures, a U-Net learns"), 2)
        add_gif(ex / "pipeline.gif", "Detect, review, measure, segment, compare", "Illustration")
    hold(card("FIJIDTAcc + CNN workflow", "github.com/patpando/FIJIDTA-CNN-workflow"), 3.5)

    # write frames at a fixed rate and encode
    frames_dir = work / "frames"
    frames_dir.mkdir()
    k = 0
    for im, secs in seq:
        for _ in range(max(1, round(secs * FPS))):
            im.save(frames_dir / f"{k:05d}.png")
            k += 1
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise SystemExit("ffmpeg not found; frames are in " + str(frames_dir))
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames_dir / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", a.out],
                   check=True)
    print(f"{a.out}: {k / FPS:.0f} s")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
