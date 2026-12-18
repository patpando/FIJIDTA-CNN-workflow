"""Pictures for the review window (Qt-free, PIL only, so they are fast and testable without a display).

:func:`eb_strip`: one EB in one row: the measured slice with FIJIDTAcc's outline (in a bit of context),
the slices FIJIDTAcc searched (``z_search_um``, 9 µm by default) with the same outline, and the MIC
channel at the same spot with the outline and its ratio. DAPI tiles share one display range, so a slice
out of focus looks dimmer, as it is. Every image has a µm scale bar and an "Intensity (a.u.)" bar.

:func:`cell_tile`: one cell (max projection of DAPI) with its outline, macronuclei and micronuclei found,
and the EB marks (red when over a macronucleus).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

BG = (38, 41, 48)
FG = (230, 230, 230)
OUTLINE = (255, 216, 74)      # FIJIDTAcc's selection
FIXED = (106, 176, 255)       # a fixed selection
MEASURED = (255, 216, 74)
FLAG = (255, 107, 107)
OK = (95, 208, 104)
CELL = (230, 120, 230)
MIC_COLOR = (255, 216, 74)    # micronucleus: yellow circle; macronucleus: yellow dashed outline
EB_COLOR = (80, 160, 255)     # EB mark: blue cross
MITOTIC = (255, 60, 60)       # mitotic MIC (signal in the MIC channel): red cross
INTENSITY = "Intensity (a.u.)"
# the key the review window shows (symbol, colour, meaning)
CELL_KEY = [("○", MIC_COLOR, "MIC"), ("┄", MIC_COLOR, "MAC"), ("✚", MITOTIC, "mitotic MIC"),
            ("✚", EB_COLOR, "EB"), ("━", CELL, "cell outline")]
EB_KEY = [("━", OUTLINE, "FIJIDTAcc's selection (dotted on the other slices)"), ("━", FIXED, "fixed selection"),
          ("▢", MEASURED, "measured slice"), ("┄", (160, 160, 160), "FIJIDTAcc's box")]


def rgb(color) -> tuple[int, int, int]:
    """A colour name ('cyan', 'gray'), hex or RGB tuple as 0-255 RGB."""
    if isinstance(color, (tuple, list)) and len(color) == 3 and max(color) > 1:
        return tuple(int(c) for c in color)
    from matplotlib.colors import to_rgb

    name = {"gray": "white", "grey": "white", "transmitted": "white"}.get(str(color).lower(), color)
    return tuple(int(round(255 * c)) for c in to_rgb(name))


_FONTS: dict = {}


def _font(size: int = 11):
    """DejaVu Sans from matplotlib (has µ and ×, unlike PIL's built-in font)."""
    if size not in _FONTS:
        try:
            from matplotlib import font_manager

            _FONTS[size] = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
        except Exception:  # noqa: BLE001
            try:
                _FONTS[size] = ImageFont.load_default(size=size)
            except TypeError:  # Pillow < 10.1
                _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def _gray(img: np.ndarray, lo: float, hi: float, px: int, tint=(255, 255, 255)) -> Image.Image:
    a = np.clip((np.asarray(img, float) - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = (a[..., None] * np.array(tint, float)[None, None]).astype(np.uint8)
    return Image.fromarray(rgb, "RGB").resize((px, px), Image.NEAREST)


def _outline(tile: Image.Image, mask: np.ndarray, color, dotted: bool = False):
    if mask is None or not np.asarray(mask).any():
        return
    m = Image.fromarray(np.asarray(mask, np.uint8) * 255).resize(tile.size, Image.NEAREST)
    m = np.asarray(m) > 0
    edge = m & ~ndi.binary_erosion(m, iterations=max(tile.size[0] // 120, 1))
    if dotted:
        yy, xx = np.nonzero(edge)
        keep = ((yy + xx) // 3) % 2 == 0
        edge = np.zeros_like(edge)
        edge[yy[keep], xx[keep]] = True
    a = np.asarray(tile).copy()
    a[edge] = color
    tile.paste(Image.fromarray(a))


def _text(d: ImageDraw.ImageDraw, xy, s: str, color=FG, size: int = 11, shadow: bool = True):
    f = _font(size)
    if shadow:
        d.text((xy[0] + 1, xy[1] + 1), s, fill=(0, 0, 0), font=f)
    d.text(xy, s, fill=color, font=f)


def _scale_bar(tile: Image.Image, um: float, pixel_um: float, n_px: int, size: int = 10):
    """A ``um`` µm bar bottom-right; ``n_px`` = image pixels across the tile."""
    if not pixel_um:
        return
    w = tile.size[0]
    L = um / pixel_um * w / n_px
    d = ImageDraw.Draw(tile)
    x1, y = w - 6, tile.size[1] - 8
    d.rectangle([x1 - L, y - 3, x1, y], fill=(255, 255, 255))
    f = _font(size)
    s = f"{um:g} µm"
    tw = d.textlength(s, font=f)
    _text(d, (x1 - L / 2 - tw / 2, y - 3 - size - 2), s, size=size)


def _nice_um(span_um: float) -> float:
    for L in (0.5, 1, 2, 5, 10, 20, 50, 100):
        if L >= span_um / 5:
            return L
    return 100


def _fmt(v: float, span: float) -> str:
    return f"{v:.0f}" if span >= 20 else f"{v:.2g}"


def intensity_bar(height: int, lo: float, hi: float, tint=(255, 255, 255), width: int = 10) -> Image.Image:
    """A vertical bar with the display range (bottom = ``lo`` drawn black, top = ``hi`` full brightness),
    its values and the label "Intensity (a.u.)" (rotated)."""
    size = 10
    out = Image.new("RGB", (width + 52, height), BG)
    grad = np.linspace(1, 0, height - 12)[:, None] * np.ones((1, width))
    bar = (grad[..., None] * np.array(tint, float)).astype(np.uint8)
    out.paste(Image.fromarray(bar, "RGB"), (2, 6))
    d = ImageDraw.Draw(out)
    d.rectangle([2, 6, 2 + width - 1, height - 7], outline=(120, 120, 120))
    f = _font(size)
    span = hi - lo
    for frac, va in ((1.0, 0), (0.5, -size // 2), (0.0, -size)):
        y = 6 + (1 - frac) * (height - 13) + va
        d.text((width + 5, y), _fmt(lo + frac * span, span), fill=FG, font=f)
    lab = Image.new("RGB", (height, size + 4), BG)
    ImageDraw.Draw(lab).text(((height - ImageDraw.Draw(lab).textlength(INTENSITY, font=f)) / 2, 1),
                             INTENSITY, fill=FG, font=f)
    lab = lab.rotate(90, expand=True)
    out.paste(lab, (out.size[0] - lab.size[0], 0))
    return out


def _box(stack_, z: int, cx: int, cy: int, half: int) -> np.ndarray:
    from .explain import _box_at

    nz = stack_.shape[0]
    return np.asarray(_box_at(np.asarray(stack_[min(max(z - 1, 0), nz - 1)]), cx, cy, half), float)


def eb_strip(dapi, row: pd.Series, pixel_um: float, cfg: dict | None = None, z_um: float | None = None,
             check_stack=None, check_channel: int | None = None, ratio: float | None = None,
             mask: np.ndarray | None = None, context_um: float = 12.0, main_px: int = 176, z_px: int = 84,
             z_cols: int | None = None, extra: list[dict] | None = None, dapi_color="white",
             extra_px: int = 140) -> Image.Image:
    """The review row of one EB (see the module doc). ``mask``: a fixed selection (box-sized) to draw instead
    of FIJIDTAcc's (in blue). ``check_stack``: the MIC channel (Z, Y, X), ``ratio`` its value at this EB.
    ``extra``: more channels at the measured slice, each ``{"stack", "label", "color", "ratio", "flag"}``
    (the MIC channel can be one of them instead of ``check_stack``). ``dapi_color``: the DAPI tiles' colour."""
    from .explain import eb_view

    v = eb_view(dapi, row, pixel_um, cfg, z_um)
    n = v.box.shape[0]
    half = n // 2
    cx, cy = int(float(row["Center X"])), int(float(row["Center Y"]))
    sel = np.asarray(mask, bool) if mask is not None else v.mask
    color = FIXED if mask is not None else OUTLINE
    lo, hi = float(np.percentile(v.box, 1)), float(v.box.max())
    if not hi > lo:
        hi = lo + 1

    # measured slice, with some context around the box
    half_c = max(int(round(context_um / pixel_um / 2)), half)
    ctx = _box(dapi, v.slice, cx, cy, half_c)
    big = np.zeros(ctx.shape, bool)
    o = half_c - half
    big[o:o + n, o:o + n] = sel
    dtint = rgb(dapi_color)
    main = _gray(ctx, lo, hi, main_px, dtint)
    _outline(main, big, color)
    d = ImageDraw.Draw(main)
    if o > 0:  # FIJIDTAcc's box, dotted
        s = main_px / ctx.shape[0]
        for k in range(0, int(n * s), 6):
            for (x0, y0) in ((o * s + k, o * s), (o * s + k, (o + n) * s), (o * s, o * s + k), ((o + n) * s, o * s + k)):
                d.point((x0, y0), fill=(160, 160, 160))
    _text(d, (4, 3), f"z{v.slice} measured", MEASURED)
    _scale_bar(main, _nice_um(ctx.shape[0] * pixel_um), pixel_um, ctx.shape[0])

    # the slices FIJIDTAcc looked through
    slices = v.slices or [(v.slice, v.box)]
    cols = z_cols or max(int(np.ceil(len(slices) / 2)), 1)
    rows_ = int(np.ceil(len(slices) / cols))
    gap = 2
    zgrid = Image.new("RGB", (cols * (z_px + gap), rows_ * (z_px + gap)), BG)
    user = int(float(row.get("User Slice", v.slice)))
    for i, (k, b) in enumerate(slices):
        t = _gray(b, lo, hi, z_px, dtint)
        _outline(t, sel, color, dotted=k != v.slice)
        dz = ImageDraw.Draw(t)
        if k == v.slice:
            dz.rectangle([0, 0, z_px - 1, z_px - 1], outline=MEASURED, width=2)
        _text(dz, (3, 2), f"z{k}" + (" mark" if k == user else ""), MEASURED if k == v.slice else FG, size=10)
        if i == 0:
            _scale_bar(t, _nice_um(n * pixel_um), pixel_um, n, size=9)
        zgrid.paste(t, ((i % cols) * (z_px + gap), (i // cols) * (z_px + gap)))

    parts = [main, zgrid, intensity_bar(max(main_px, zgrid.size[1]), lo, hi, dtint)]

    # other channels at the same spot, same slice (the MIC channel with its ratio)
    extra = list(extra or [])
    if check_stack is not None:
        flagged = ratio is not None and np.isfinite(ratio) and str(row.get("MIC check", "")).startswith("MIC")
        extra.insert(0, {"stack": check_stack, "label": f"ch{check_channel or ''}", "color": (255, 120, 255),
                         "ratio": ratio, "flag": flagged})
    for ch in extra:
        b = _box(ch["stack"], v.slice, cx, cy, half)
        clo, chi = float(np.percentile(b, 1)), float(b.max())
        if not chi > clo:
            chi = clo + 1
        tint = rgb(ch.get("color", "white"))
        t = _gray(b, clo, chi, extra_px, tint)
        _outline(t, sel, color)
        dt = ImageDraw.Draw(t)
        r = ch.get("ratio")
        label = f"{ch.get('label', '')} z{v.slice}" + (f"  ×{r:.1f}" if r is not None and np.isfinite(r) else "")
        _text(dt, (4, 3), label, FLAG if ch.get("flag") else FG)
        if ch.get("flag"):
            dt.rectangle([0, 0, extra_px - 1, extra_px - 1], outline=FLAG, width=2)
        _scale_bar(t, _nice_um(n * pixel_um), pixel_um, n)
        parts += [t, intensity_bar(extra_px, clo, chi, tint)]

    H = max(p.size[1] for p in parts)
    W = sum(p.size[0] for p in parts) + 8 * (len(parts) - 1)
    out = Image.new("RGB", (W, H), BG)
    x = 0
    for p in parts:
        out.paste(p, (x, 0))
        x += p.size[0] + 8
    return out


def cell_tile(proj: np.ndarray, labels: np.ndarray, cell: int, pixel_um: float, nuclei: pd.DataFrame | None = None,
              marks: pd.DataFrame | None = None, mac: np.ndarray | None = None, size: int = 200,
              margin_um: float = 3.0, extra: list[dict] | None = None, dapi_color="white") -> Image.Image:
    """One cell, one panel per channel (DAPI max projection first, then ``extra``: ``{"image", "label",
    "color"}``, e.g. DIC), each with the cell's outline (magenta; neighbours dimmer), the macronucleus
    (yellow dashed), the counted micronuclei (yellow circles), EB marks (blue crosses; red = a mitotic MIC,
    ``marks["mitotic"]``), a scale bar and an intensity bar. Spots not counted are not drawn."""
    m = labels == cell
    if not m.any():
        return Image.new("RGB", (size, size), BG)
    ys, xs = np.nonzero(m)
    pad = int(round(margin_um / pixel_um))
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = cy - side // 2, cx - side // 2
    H, W = labels.shape
    yi = np.clip(np.arange(y0, y0 + side), 0, H - 1)
    xi = np.clip(np.arange(x0, x0 + side), 0, W - 1)
    lab = labels[np.ix_(yi, xi)]
    s = size / side

    def at(x, y):
        return (float(x) - x0) * s, (float(y) - y0) * s

    panels = [{"image": proj, "label": "DAPI", "color": dapi_color}] + list(extra or [])
    tiles = []
    for k, p in enumerate(panels):
        crop = np.asarray(p["image"], float)[np.ix_(yi, xi)]
        lo, hi = float(np.percentile(crop, 1)), float(crop.max())
        if not hi > lo:
            hi = lo + 1
        tint = rgb(p.get("color", "white"))
        tile = Image.fromarray(np.asarray(_gray(crop, lo, hi, side, tint))).resize((size, size), Image.BILINEAR)
        _outline(tile, (lab > 0) & (lab != cell), (110, 70, 110))
        _outline(tile, lab == cell, CELL)
        if mac is not None:
            _outline(tile, mac[np.ix_(yi, xi)] & (lab == cell), MIC_COLOR, dotted=True)
        d = ImageDraw.Draw(tile)
        if nuclei is not None and len(nuclei):
            mic = nuclei[(nuclei["kind"] == "MIC") & (nuclei["cell"] == cell)
                         & nuclei["counted"].astype(str).str.lower().isin(["true", "1"])]
            for r in mic.itertuples():
                X, Y = at(r.x, r.y)
                rr = 1.2 / pixel_um * s
                d.ellipse([X - rr, Y - rr, X + rr, Y + rr], outline=MIC_COLOR, width=2)
        if marks is not None and len(marks):
            mit = (marks["mitotic"].astype(str).str.lower().isin(["true", "1"]) if "mitotic" in marks
                   else pd.Series(False, index=marks.index))
            for (x, y), mt in zip(marks[["x", "y"]].to_numpy(float), mit):
                X, Y = at(x, y)
                if 0 <= X < size and 0 <= Y < size:
                    c = MITOTIC if mt else EB_COLOR
                    d.line([X - 5, Y, X + 5, Y], fill=c, width=2)
                    d.line([X, Y - 5, X, Y + 5], fill=c, width=2)
        _text(d, (4, 3), f"cell {cell}" if k == 0 else str(p.get("label", "")), CELL if k == 0 else FG)
        _scale_bar(tile, _nice_um(side * pixel_um), pixel_um, side)
        bar = intensity_bar(size, lo, hi, tint)
        both = Image.new("RGB", (size + 6 + bar.size[0], size), BG)
        both.paste(tile, (0, 0))
        both.paste(bar, (size + 6, 0))
        tiles.append(both)
    out = Image.new("RGB", (sum(t.size[0] for t in tiles) + 8 * (len(tiles) - 1), size), BG)
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.size[0] + 8
    return out
