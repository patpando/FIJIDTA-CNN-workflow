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
FLAG = (255, 107, 107)
OK = (95, 208, 104)
INTENSITY = "Intensity (a.u.)"
QUALITY_COLORS = {"G": (95, 208, 104), "B": (255, 107, 107), "S": (255, 216, 74)}

# Every marker the review pictures draw: colour, shape, size (px) and line width. The review window lets the
# user change them (``Markers…``); :func:`style_of` fills in what was not changed.
POINT_SHAPES = ("circle", "cross", "x", "square", "diamond", "dot")
LINE_SHAPES = ("line", "dashed")
STYLE: dict[str, dict] = {
    "mic": {"label": "MIC", "color": "#ffd84a", "shape": "circle", "size": 7, "width": 2},
    "mac": {"label": "MAC", "color": "#ffd84a", "shape": "dashed", "width": 1},
    "mitotic": {"label": "mitotic MIC", "color": "#ff3c3c", "shape": "cross", "size": 5, "width": 2},
    "eb": {"label": "EB", "color": "#50a0ff", "shape": "cross", "size": 5, "width": 2},
    "cell": {"label": "cell outline", "color": "#e678e6", "shape": "line", "width": 1},
    "selection": {"label": "FIJIDTAcc's selection (dashed on the other slices)", "color": "#ffd84a", "shape": "line",
                  "width": 1},
    "fixed": {"label": "fixed selection", "color": "#6ab0ff", "shape": "line", "width": 1},
    "measured": {"label": "measured slice", "color": "#ffd84a", "shape": "square", "width": 2},
}
CELL_KEYS = ("mic", "mac", "mitotic", "eb", "cell")
EB_KEYS = ("selection", "fixed", "measured")
SYMBOL = {"circle": "○", "cross": "✚", "x": "✕", "square": "□", "diamond": "◇", "dot": "●", "line": "━",
          "dashed": "┄"}


def style_of(style: dict | None = None) -> dict[str, dict]:
    """The default :data:`STYLE` with the user's changes on top."""
    out = {k: dict(v) for k, v in STYLE.items()}
    for k, v in (style or {}).items():
        if k in out and isinstance(v, dict):
            out[k].update({kk: vv for kk, vv in v.items() if kk in ("color", "shape", "size", "width")})
    return out


def key(keys, style: dict | None = None) -> list[tuple[str, tuple, str]]:
    """(symbol, RGB, meaning) for the window's key."""
    st = style_of(style)
    return [(SYMBOL.get(st[k]["shape"], "■"), rgb(st[k]["color"]), st[k]["label"]) for k in keys]



def marker(d: ImageDraw.ImageDraw, X: float, Y: float, spec: dict, color=None, size: float | None = None):
    """Draw one point marker (``spec``: shape, size, width, color) centred on (X, Y)."""
    c = rgb(color or spec["color"])
    r = float(size if size is not None else spec.get("size", 5))
    w = int(spec.get("width", 2))
    sh = spec.get("shape", "cross")
    if sh == "circle":
        d.ellipse([X - r, Y - r, X + r, Y + r], outline=c, width=w)
    elif sh == "square":
        d.rectangle([X - r, Y - r, X + r, Y + r], outline=c, width=w)
    elif sh == "diamond":
        d.polygon([(X, Y - r), (X + r, Y), (X, Y + r), (X - r, Y)], outline=c, width=w)
    elif sh == "dot":
        d.ellipse([X - r / 2, Y - r / 2, X + r / 2, Y + r / 2], fill=c)
    elif sh == "x":
        d.line([X - r, Y - r, X + r, Y + r], fill=c, width=w)
        d.line([X - r, Y + r, X + r, Y - r], fill=c, width=w)
    else:
        d.line([X - r, Y, X + r, Y], fill=c, width=w)
        d.line([X, Y - r, X, Y + r], fill=c, width=w)


def rgb(color) -> tuple[int, int, int]:
    """A colour name ('cyan', 'gray'), hex or RGB tuple as 0-255 RGB."""
    if isinstance(color, (tuple, list)) and len(color) == 3:
        return tuple(int(c) for c in color) if max(color) > 1 else tuple(int(round(255 * c)) for c in color)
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


def _outline(tile: Image.Image, mask: np.ndarray, color, dotted: bool = False, width: int | None = None):
    if mask is None or not np.asarray(mask).any():
        return
    color = rgb(color)
    m = Image.fromarray(np.asarray(mask, np.uint8) * 255).resize(tile.size, Image.NEAREST)
    m = np.asarray(m) > 0
    edge = m & ~ndi.binary_erosion(m, iterations=int(width) if width else max(tile.size[0] // 120, 1))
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
    from .explain import stack_box

    return np.asarray(stack_box(stack_, z - 1, cx, cy, half), float)


def eb_strip(dapi, row: pd.Series, pixel_um: float, cfg: dict | None = None, z_um: float | None = None,
             check_stack=None, check_channel: int | None = None, ratio: float | None = None,
             mask: np.ndarray | None = None, context_um: float = 12.0, main_px: int = 176, z_px: int = 84,
             z_cols: int | None = None, extra: list[dict] | None = None, dapi_color="white",
             extra_px: int = 140, style: dict | None = None, auto_mask: np.ndarray | None = None) -> Image.Image:
    """The review row of one EB (see the module doc). ``mask``: a fixed selection (box-sized) to draw instead
    of FIJIDTAcc's (in blue). ``check_stack``: the MIC channel (Z, Y, X), ``ratio`` its value at this EB.
    ``extra``: more channels at the measured slice, each ``{"stack", "label", "color", "ratio", "flag"}``
    (the MIC channel can be one of them instead of ``check_stack``). ``dapi_color``: the DAPI tiles' colour.
    ``auto_mask``: FIJIDTAcc's own selection (from the saved EB stack) instead of one redrawn from its threshold."""
    from .explain import eb_view

    v = eb_view(dapi, row, pixel_um, cfg, z_um)
    n = v.box.shape[0]
    half = n // 2
    cx, cy = int(float(row["Center X"])), int(float(row["Center Y"]))
    sel = (np.asarray(mask, bool) if mask is not None else
           np.asarray(auto_mask, bool) if auto_mask is not None and np.shape(auto_mask) == v.mask.shape else v.mask)
    st = style_of(style)
    spec = st["fixed"] if mask is not None else st["selection"]
    color, lw = rgb(spec["color"]), int(spec.get("width", 1))
    MEASURED = rgb(st["measured"]["color"])
    mw = int(st["measured"].get("width", 2))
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
    _outline(main, big, color, spec["shape"] == "dashed", lw)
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
        _outline(t, sel, color, dotted=k != v.slice or spec["shape"] == "dashed", width=lw)
        dz = ImageDraw.Draw(t)
        if k == v.slice:
            dz.rectangle([0, 0, z_px - 1, z_px - 1], outline=MEASURED, width=mw)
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
        _outline(t, sel, color, spec["shape"] == "dashed", lw)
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
              margin_um: float = 3.0, extra: list[dict] | None = None, dapi_color="white",
              style: dict | None = None, mic: np.ndarray | None = None) -> Image.Image:
    """One cell, one panel per channel (DAPI max projection first, then ``extra``: ``{"image", "label",
    "color"}``, e.g. DIC), each with the cell's outline (magenta; neighbours dimmer), the macronucleus
    (yellow dashed), the counted micronuclei (yellow circles), EB marks (blue crosses; red = a mitotic MIC,
    ``marks["mitotic"]``), a scale bar and an intensity bar. Spots not counted are not drawn. ``mic``: FIJIDTA's
    micronucleus outlines (bool), drawn as they are."""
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

    st = style_of(style)
    panels = [{"image": proj, "label": "DAPI", "color": dapi_color}] + list(extra or [])
    tiles = []
    for k, p in enumerate(panels):
        crop = np.asarray(p["image"], float)[np.ix_(yi, xi)]
        lo, hi = float(np.percentile(crop, 1)), float(crop.max())
        if not hi > lo:
            hi = lo + 1
        tint = rgb(p.get("color", "white"))
        tile = Image.fromarray(np.asarray(_gray(crop, lo, hi, side, tint))).resize((size, size), Image.BILINEAR)
        cs = st["cell"]
        dim = tuple(int(v * 0.5) for v in rgb(cs["color"]))
        _outline(tile, (lab > 0) & (lab != cell), dim, cs["shape"] == "dashed", cs.get("width"))
        _outline(tile, lab == cell, cs["color"], cs["shape"] == "dashed", cs.get("width"))
        if mac is not None:
            ms = st["mac"]
            _outline(tile, mac[np.ix_(yi, xi)] & (lab == cell), ms["color"], ms["shape"] == "dashed", ms.get("width"))
        if mic is not None:
            _outline(tile, mic[np.ix_(yi, xi)] & (lab == cell), st["mic"]["color"], False, 1)
        d = ImageDraw.Draw(tile)
        _draw_points(d, at, size, cell, nuclei, marks, st)
        _text(d, (4, 3), f"cell {cell}" if k == 0 else str(p.get("label", "")), rgb(cs["color"]) if k == 0 else FG)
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


def _draw_points(d, at, size, cell, nuclei, marks, st, quality_colors: bool = False):
    """Counted MICs, EB marks (mitotic MICs in their own marker); ``cell`` None = every cell."""
    if nuclei is not None and len(nuclei):
        mic = nuclei[(nuclei["kind"] == "MIC") & nuclei["counted"].astype(str).str.lower().isin(["true", "1"])]
        if cell is not None:
            mic = mic[mic["cell"] == cell]
        for r in mic.itertuples():
            X, Y = at(r.x, r.y)
            marker(d, X, Y, st["mic"])
    if marks is not None and len(marks):
        mit = (marks["mitotic"].astype(str).str.lower().isin(["true", "1"]) if "mitotic" in marks
               else pd.Series(False, index=marks.index))
        q = marks["quality"].astype(str) if quality_colors and "quality" in marks else None
        for i, ((x, y), mt) in enumerate(zip(marks[["x", "y"]].to_numpy(float), mit)):
            X, Y = at(x, y)
            if 0 <= X < size and 0 <= Y < size:
                spec = st["mitotic"] if mt else st["eb"]
                color = QUALITY_COLORS.get(q.iloc[i]) if q is not None and not mt else None
                marker(d, X, Y, spec, color)


def overview(proj: np.ndarray, pixel_um: float, ebs: pd.DataFrame | None = None, labels: np.ndarray | None = None,
             nuclei: pd.DataFrame | None = None, mac: np.ndarray | None = None, width: int = 640,
             dapi_color="white", style: dict | None = None, title: str = "", n_slices: int | None = None) -> Image.Image:
    """The whole image zoomed out: DAPI max projection, cell outlines, MACs and MICs, and every EB with its
    number, coloured by its call (green G, red B, yellow S; mitotic MICs in their own marker). ``ebs``:
    ``x``, ``y``, ``mark``, ``quality`` (and ``mitotic``, and ``slice``: written after the number as "z13").
    ``n_slices``: the picture says it is the max projection of slices 1 to ``n_slices``. A title line gives
    the counts."""
    st = style_of(style)
    H, W = proj.shape
    s = width / W
    h = int(round(H * s))
    lo, hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99.9))
    if not hi > lo:
        hi = lo + 1
    a = np.clip((np.asarray(proj, float) - lo) / (hi - lo), 0, 1)
    tint = np.array(rgb(dapi_color), float)
    img = Image.fromarray((a[..., None] * tint).astype(np.uint8), "RGB").resize((width, h), Image.BILINEAR)
    if labels is not None and labels.shape == proj.shape:
        small = np.asarray(Image.fromarray(labels.astype(np.int32)).resize((width, h), Image.NEAREST))
        edge = np.zeros(small.shape, bool)
        for sh in ((0, 1), (1, 0)):
            edge |= (small != np.roll(small, sh, axis=(0, 1))) & ((small > 0) | (np.roll(small, sh, axis=(0, 1)) > 0))
        arr = np.asarray(img).copy()
        arr[edge] = rgb(st["cell"]["color"])
        img = Image.fromarray(arr)
        d0 = ImageDraw.Draw(img)
        from scipy import ndimage as _ndi

        n = int(labels.max())
        if n:
            cy_cx = _ndi.center_of_mass(np.ones_like(labels), labels, range(1, n + 1))
            for k, (cy, cx) in enumerate(cy_cx, 1):
                if np.isfinite(cy):
                    _text(d0, (cx * s - 4, cy * s - 20), str(k), rgb(st["cell"]["color"]), size=10)
    if mac is not None and mac.shape == proj.shape:
        small = np.asarray(Image.fromarray(mac.astype(np.uint8) * 255).resize((width, h), Image.NEAREST)) > 0
        ms = st["mac"]
        edge = small & ~ndi.binary_erosion(small)
        yy, xx = np.nonzero(edge)
        if ms["shape"] == "dashed":
            keep = ((yy + xx) // 2) % 2 == 0
            yy, xx = yy[keep], xx[keep]
        arr = np.asarray(img).copy()
        arr[yy, xx] = rgb(ms["color"])
        img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)

    def at(x, y):
        return float(x) * s, float(y) * s

    small_st = {k: dict(v, size=max(3, int(v.get("size", 5) * 0.8))) for k, v in st.items()}
    _draw_points(d, at, max(width, h), None, nuclei, ebs, small_st, quality_colors=True)
    if ebs is not None and len(ebs) and "mark" in ebs:
        for r in ebs.itertuples():
            X, Y = at(r.x, r.y)
            z = getattr(r, "slice", None)
            z = f" z{int(z)}" if z is not None and pd.notna(z) else ""
            _text(d, (X + 5, Y - 6), f"{int(r.mark)}{z}", FG, size=9)
    if n_slices:
        _text(d, (4, 3), f"Max projection of z1–z{int(n_slices)} · EB number z = its slice", FG, size=10)
    _scale_bar(img, _nice_um(W * pixel_um / 2), pixel_um, W)
    bar = intensity_bar(h, lo, hi, tuple(int(v) for v in tint))
    head = 22 if title else 0
    out = Image.new("RGB", (width + 6 + bar.size[0], h + head), BG)
    if title:
        _text(ImageDraw.Draw(out), (4, 4), title, FG, size=12, shadow=False)
    out.paste(img, (0, head))
    out.paste(bar, (width + 6, head))
    return out


CELL_KEY = key(CELL_KEYS)  # the default keys
EB_KEY = key(EB_KEYS)


# ------------------------------------------------------------------------------------------ fixing a selection
def fix_view(plane: np.ndarray, lo: float, hi: float, size: int, pixel_um: float, z: int, mask: np.ndarray | None = None,
             box: tuple[int, int, int] | None = None, fiji_box: tuple[int, int, int] | None = None,
             mark: tuple[float, float] | None = None, points: list | None = None,
             circle: tuple[float, float, float] | None = None, tint="white", style: dict | None = None) -> Image.Image:
    """The picture the reviewer fixes a selection on: one slice (``plane``, view pixels) shown from ``lo`` to
    ``hi``, the selection being made (``mask``, view-sized), the box it will be measured in (``box`` = x0, y0, n
    in view pixels, dotted blue) and FIJIDTAcc's (``fiji_box``, dotted gray), the mark (+), clicked ``points``
    and a ``circle`` (cx, cy, r) being dragged, all in view pixels (0-based, pixel centres at +0.5)."""
    st = style_of(style)
    n = plane.shape[0]
    s = size / n
    img = _gray(plane, lo, hi, size, rgb(tint))
    if mask is not None:
        _outline(img, mask, st["fixed"]["color"], False, int(st["fixed"].get("width", 1)) + 1)
    d = ImageDraw.Draw(img)
    for b, col in ((fiji_box, (150, 150, 150)), (box, (106, 176, 255))):
        if b is None:
            continue
        x0, y0, m = (v * s for v in b)
        for k in range(0, int(m), 6):
            for p in ((x0 + k, y0), (x0 + k, y0 + m), (x0, y0 + k), (x0 + m, y0 + k)):
                d.point(p, fill=col)
    if mark is not None:
        X, Y = mark[0] * s, mark[1] * s
        d.line([X - 6, Y, X + 6, Y], fill=(255, 216, 74), width=1)
        d.line([X, Y - 6, X, Y + 6], fill=(255, 216, 74), width=1)
    if circle is not None:
        cx, cy, r = (v * s for v in circle)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 216, 74), width=1)
    if points:
        pts = [(x * s, y * s) for x, y in points]
        if len(pts) > 1:
            d.line(pts + [pts[0]] if len(pts) > 2 else pts, fill=(255, 216, 74), width=1)
        for X, Y in pts:
            d.ellipse([X - 3, Y - 3, X + 3, Y + 3], fill=(255, 216, 74))
    _text(d, (4, 3), f"z{z}", FG)
    _scale_bar(img, _nice_um(n * pixel_um), pixel_um, n)
    return img


def slice_plot(values: dict, current: int, measured: int, mark: int | None = None, fiji: dict | None = None,
               width: int = 420, height: int = 110) -> Image.Image:
    """Intensity across slices at the selection's centre: ``values`` {slice: mean}, the slice shown
    (``current``, blue), FIJIDTAcc's (``measured``, yellow) and the mark's; ``fiji``: FIJIDTAcc's own per-slice
    mean intensity of its selection (dots), when the table has it."""
    out = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(out)
    if not values:
        return out
    zs = sorted(values)
    allv = [values[z] for z in zs] + [v for v in (fiji or {}).values() if np.isfinite(v)]
    lo, hi = min(allv), max(allv)
    if not hi > lo:
        hi = lo + 1
    L, R, T, B = 40, width - 8, 8, height - 22

    def X(z):
        return L + (R - L) * (z - zs[0]) / max(zs[-1] - zs[0], 1)

    def Y(v):
        return B - (B - T) * (v - lo) / (hi - lo)

    d.rectangle([L, T, R, B], outline=(90, 90, 90))
    for z, col in ((measured, (255, 216, 74)), (current, (106, 176, 255))):
        if zs[0] <= z <= zs[-1]:
            d.line([X(z), T, X(z), B], fill=col, width=2)
    if mark is not None and zs[0] <= mark <= zs[-1]:
        for yy in range(T, B, 4):
            d.point((X(mark), yy), fill=FG)
    d.line([(X(z), Y(values[z])) for z in zs], fill=FG, width=2)
    for z, v in (fiji or {}).items():
        if np.isfinite(v) and zs[0] <= z <= zs[-1]:
            d.ellipse([X(z) - 2, Y(v) - 2, X(z) + 2, Y(v) + 2], fill=(255, 216, 74))
    f = _font(9)
    d.text((2, T - 2), f"{hi:.0f}", fill=FG, font=f)
    d.text((2, B - 9), f"{lo:.0f}", fill=FG, font=f)
    for z in zs:
        if len(zs) <= 25 or z % 2 == 0:
            d.text((X(z) - 5, B + 3), str(z), fill=FG, font=f)
    d.text((L, height - 9), "slice · line: mean at the centre · blue: shown · yellow: FIJIDTAcc's · dotted: mark",
           fill=(170, 170, 170), font=f)
    return out


def cell_box(labels: np.ndarray, cell: int, pixel_um: float, margin_um: float = 3.0) -> tuple[int, int, int]:
    """(x0, y0, side) of the square around one cell that :func:`cell_tile` and :func:`cell_slice` show."""
    ys, xs = np.nonzero(labels == cell)
    if not len(ys):
        return 0, 0, min(labels.shape)
    pad = round(margin_um / pixel_um)
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    return cx - side // 2, cy - side // 2, side


def _cut(img: np.ndarray, box: tuple[int, int, int]) -> np.ndarray:
    x0, y0, side = box
    H, W = img.shape
    return np.asarray(img)[np.ix_(np.clip(np.arange(y0, y0 + side), 0, H - 1), np.clip(np.arange(x0, x0 + side), 0, W - 1))]


def cell_slice(plane: np.ndarray, labels: np.ndarray, cell: int, box: tuple[int, int, int], lo: float, hi: float,
               size: int, pixel_um: float, z: int, mac: np.ndarray | None = None, points: pd.DataFrame | None = None,
               tint="white", label: str = "DAPI", style: dict | None = None,
               line: tuple[float, float, float, float] | None = None) -> Image.Image:
    """One slice of one cell (``box`` from :func:`cell_box`), shown from ``lo`` to ``hi``: the cell outline, the
    MAC (dashed) and the MICs marked by hand (``points``: ``x``, ``y``, ``slice``, ``kind``; a full circle on
    their own slice, dotted on the others, red when mitotic; ``kind`` "EB or MIC?" = a MIC-like spot on an EB mark,
    not counted until the reviewer says it is a MIC: drawn in the EB colour with a "?"). ``line``: a line profile's
    ends (x1, y1, x2, y2, image px), drawn as a thin line from a dot."""
    st = style_of(style)
    x0, y0, side = box
    s = size / side
    img = _gray(_cut(plane, box), lo, hi, size, rgb(tint))
    lab = _cut(labels, box)
    _outline(img, lab == cell, st["cell"]["color"], False, 1)
    if mac is not None and mac.shape == labels.shape:
        _outline(img, _cut(mac, box) & (lab == cell), st["mac"]["color"], True, 1)
    d = ImageDraw.Draw(img)
    r = max(4, 0.6 / pixel_um * s)
    for p in (points.itertuples() if points is not None and len(points) else []):
        X, Y = (float(p.x) - x0) * s, (float(p.y) - y0) * s
        ask = str(p.kind) == "EB or MIC?"
        col = (rgb(st["eb"]["color"]) if ask else rgb(st["mitotic"]["color"]) if str(p.kind) == "mitotic"
               else rgb(st["mic"]["color"]))
        if ask:
            for a in range(0, 360, 30):
                d.arc([X - r - 2, Y - r - 2, X + r + 2, Y + r + 2], a, a + 18, fill=col, width=2)
            _text(d, (X + r + 3, Y - 7), f"EB or MIC? z{int(p.slice)}", col, size=10)
            continue
        if int(p.slice) == z:
            d.ellipse([X - r, Y - r, X + r, Y + r], outline=col, width=2)
        else:
            for a in range(0, 360, 45):
                d.arc([X - r, Y - r, X + r, Y + r], a, a + 15, fill=col)
            _text(d, (X + r + 1, Y - 6), f"z{int(p.slice)}", col, size=9)
    if line is not None:
        x1, y1, x2, y2 = ((v - o) * s for v, o in zip(line, (x0, y0, x0, y0)))
        d.line([x1, y1, x2, y2], fill=(255, 255, 0), width=1)
        d.ellipse([x1 - 3, y1 - 3, x1 + 3, y1 + 3], outline=(255, 255, 0))
    _text(d, (4, 3), f"{label} z{z}", FG)
    _scale_bar(img, _nice_um(side * pixel_um), pixel_um, side)
    return img


def sample_line(plane: np.ndarray, line: tuple[float, float, float, float], pixel_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Intensity along a line (x1, y1, x2, y2 in ImageJ px: pixel i spans i..i+1), one sample per pixel length,
    bilinear like ImageJ's line profile. Returns (distance in µm from the first end, values)."""
    x1, y1, x2, y2 = line
    n = max(round(float(np.hypot(x2 - x1, y2 - y1))), 1) + 1
    t = np.linspace(0, 1, n)
    xs, ys = x1 + (x2 - x1) * t - 0.5, y1 + (y2 - y1) * t - 0.5
    vals = ndi.map_coordinates(np.asarray(plane, np.float32), [ys, xs], order=1, mode="nearest")
    return t * np.hypot(x2 - x1, y2 - y1) * pixel_um, vals


def profile_plot(curves: list[tuple[str, np.ndarray, np.ndarray, object]], width: int = 520,
                 height: int = 110) -> Image.Image:
    """Line profiles: ``curves`` = (label, µm, values, colour), each on its own scale (min to max, written
    beside the label) so a faint channel shows its shape next to a bright one."""
    out = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(out)
    curves = [c for c in curves if len(c[1])]
    if not curves:
        return out
    L, R, T, B = 8, width - 8, 18, height - 20
    um = max(float(c[1][-1]) for c in curves) or 1.0
    d.rectangle([L, T, R, B], outline=(90, 90, 90))
    f = _font(9)
    x = L
    for label, dist, vals, col in curves:
        col = rgb(col)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        span = hi - lo if hi > lo else 1.0
        pts = [(L + (R - L) * float(u) / um, B - (B - T) * (float(v) - lo) / span) for u, v in zip(dist, vals)]
        d.line(pts, fill=col, width=2) if len(pts) > 1 else d.point(pts, fill=col)
        txt = f"{label}: {lo:.0f}–{hi:.0f}"
        d.text((x, 3), txt, fill=col, font=f)
        x += int(d.textlength(txt, font=f)) + 14
    d.text((L, B + 4), "0", fill=FG, font=f)
    d.text((R - 40, B + 4), f"{um:.1f} µm", fill=FG, font=f)
    d.text((L + 30, B + 4), "along the line, from the dot · each channel min to max", fill=(170, 170, 170), font=f)
    return out
