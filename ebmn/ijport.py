"""The few ImageJ 1.54 routines FIJIDTAcc relies on, ported to Python so the Python engine
(:mod:`ebmn.fijidtacc`) gives the same numbers as the macro in Fiji.

Each function names the ImageJ class it copies. They are ports, not re-implementations: where ImageJ
rounds, truncates, works in 32-bit floats or visits pixels in a particular order, so do these, because
FIJIDTAcc's thresholds, areas and quality calls depend on it.

- :func:`line_profile`: ``getProfile()`` of a straight line with a width (``Line.getPixels`` ->
  ``Straightener.straightenLine``: points 1 px apart, 32-bit float bilinear samples across the width).
- :func:`oval_mask`: the pixels of ``makeOval`` (``OvalRoi.getMask``).
- :func:`trace_outlines`: ``Create Selection`` (``ThresholdToSelection``): the outline polygons, in
  ImageJ's order, which decide the selection type, its pieces (``roiManager("split")``) and perimeter.
- :func:`traced_perimeter`: ``PolygonRoi.getTracedPerimeter`` (circularity = 4 pi area / perimeter^2).
- :func:`watershed`: ``Process > Binary > Watershed`` (``EDM.makeFloatEDM`` + ``MaximumFinder``
  segmentation with tolerance 0.5).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

f32 = np.float32


def jround(x: float) -> int:
    """Java ``Math.round``: halves go up."""
    return int(math.floor(x + 0.5))


def jint(x: float) -> int:
    """Java ``(int)`` cast: towards zero."""
    return int(x)


# ----------------------------------------------------------------------------------- line profile
def _spline_points(x1: float, y1: float, x2: float, y2: float) -> tuple[np.ndarray, np.ndarray]:
    """Points of a 2-point POLYLINE after ``fitSplineForStraightening`` (as ``getFloatPolygon``)."""
    xs = np.array([x1, x2], dtype=f32)
    ys = np.array([y1, y2], dtype=f32)
    # PolygonRoi(float[]...) -> finishPolygon: coordinates relative to the float bounds
    bx, by = float(xs.min()), float(ys.min())
    xpf = (xs - f32(bx)).astype(f32)
    ypf = (ys - f32(by)).astype(f32)
    # getUncalibratedLength (double from the float differences)
    length = math.sqrt(float(xpf[1] - xpf[0]) ** 2 + float(ypf[1] - ypf[0]) ** 2)
    n_eval = int(length * 2) + 1
    # getSpline: node positions sqrt(segment length), natural spline through 2 nodes = straight line
    dx = f32(xpf[1] - xpf[0])
    dy = f32(ypf[1] - ypf[0])
    dlen = f32(math.sqrt(math.sqrt(float(f32(f32(dx * dx) + f32(dy * dy))))))
    if dlen < f32(0.001):
        dlen = f32(0.001)
    nodes = (0.0, float(dlen))
    scale = float(dlen) / (n_eval - 1)
    ba = nodes[1] - nodes[0]
    xv = np.arange(n_eval) * scale
    xa, bxv = xv - nodes[0], nodes[1] - xv
    sx = ((xa * float(xpf[1]) + bxv * float(xpf[0])) / ba).astype(f32)
    sy = ((xa * float(ypf[1]) + bxv * float(ypf[0])) / ba).astype(f32)
    # getEquidistantPoints(segmentLength=1); cumsum adds one by one, like the Java loop
    total = float(np.cumsum(np.sqrt(np.diff(sx).astype(float) ** 2 + np.diff(sy).astype(float) ** 2))[-1])
    n_out = jround(total / 1.0) + 1
    step = total / (n_out - 1)
    x64, y64 = sx.astype(float), sy.astype(float)
    ddxs, ddys = np.diff(x64), np.diff(y64)
    dists = np.sqrt(ddxs * ddxs + ddys * ddys)
    reads = np.cumsum(dists).tolist()
    xl, yl, ddxs, ddys, dists = x64.tolist(), y64.tolist(), ddxs.tolist(), ddys.tolist(), dists.tolist()
    out_x, out_y = [xl[0]], [yl[0]]
    written = 1
    for i in range(1, n_eval):
        over = reads[i - 1] - written * step
        while (over >= 0.0 or i == n_eval - 1) and written < n_out:
            dist = dists[i - 1]
            frac = over / dist if dist != 0 else 0.0
            out_x.append(xl[i] - frac * ddxs[i - 1])
            out_y.append(yl[i] - frac * ddys[i - 1])
            over -= step
            written += 1
    ox, oy = np.array(out_x, dtype=f32), np.array(out_y, dtype=f32)
    # setSpline -> resetSplineFitBoundingRect: to absolute, new float bounds, relative again
    ax = (ox + f32(bx)).astype(f32)
    ay = (oy + f32(by)).astype(f32)
    nbx, nby = f32(ax.min()), f32(ay.min())
    rx = (ax - nbx).astype(f32)
    ry = (ay - nby).astype(f32)
    # getFloatPolygon
    return (rx + nbx).astype(f32), (ry + nby).astype(f32)


def _interp(img: np.ndarray, x: float, y: float) -> float:
    """``ImageProcessor.getInterpolatedValue`` (bilinear; integer coordinates are pixel centres)."""
    h, w = img.shape
    if x < 0.0 or x >= w - 1.0 or y < 0.0 or y >= h - 1.0:
        if x < -1.0 or x >= w or y < -1.0 or y >= h:
            return 0.0
        xb, yb = int(x), int(y)
        xf, yf = max(x - xb, 0.0), max(y - yb, 0.0)

        def e(xx, yy):
            return float(img[min(max(yy, 0), h - 1), min(max(xx, 0), w - 1)])
        ll, lr, ur, ul = e(xb, yb), e(xb + 1, yb), e(xb + 1, yb + 1), e(xb, yb + 1)
    else:
        xb, yb = int(x), int(y)
        xf, yf = x - xb, y - yb
        ll, lr = float(img[yb, xb]), float(img[yb, xb + 1])
        ur, ul = float(img[yb + 1, xb + 1]), float(img[yb + 1, xb])
    upper = ul + xf * (ur - ul)
    lower = ll + xf * (lr - ll)
    return lower + yf * (upper - lower)


def _interp_many(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """:func:`_interp` at many points at once: the same double arithmetic, so the same numbers."""
    h, w = img.shape
    edge = (x < 0.0) | (x >= w - 1.0) | (y < 0.0) | (y >= h - 1.0)
    outside = (x < -1.0) | (x >= w) | (y < -1.0) | (y >= h)
    any_edge = edge.any()
    if any_edge:
        x, y = np.where(outside, 0.0, x), np.where(outside, 0.0, y)
    xb, yb = x.astype(np.intp), y.astype(np.intp)  # towards zero, like Java's cast
    xf, yf = x - xb, y - yb
    xr, yr = xb + 1, yb + 1
    if any_edge:
        xf, yf = np.maximum(xf, 0.0), np.maximum(yf, 0.0)
        xr, yr = np.minimum(xr, w - 1), np.minimum(yr, h - 1)
        xb, yb = np.maximum(xb, 0), np.maximum(yb, 0)
    ll, lr = img[yb, xb].astype(np.float64), img[yb, xr].astype(np.float64)
    ur, ul = img[yr, xr].astype(np.float64), img[yr, xb].astype(np.float64)
    upper = ul + xf * (ur - ul)
    lower = ll + xf * (lr - ll)
    v = lower + yf * (upper - lower)
    return np.where(outside, 0.0, v) if any_edge else v


def line_profile(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, width: float) -> np.ndarray:
    """``makeLine(x1, y1, x2, y2, width); getProfile()`` on a 2D image."""
    w = jround(width)  # makeLine(..., width) -> updateWideLine((float)Math.round(width))
    px, py = _spline_points(x1, y1, x2, y2)
    n = len(px)
    x64, y64 = px.astype(float), py.astype(float)
    if w <= 1:
        return _interp_many(img, x64, y64)
    dx = np.diff(x64, prepend=float(px[0] - (px[1] - px[0])))
    dy = -np.diff(y64, prepend=float(py[0] - (py[1] - py[0])))
    length = np.sqrt(dx * dx + dy * dy).astype(f32).astype(float)
    dx /= length
    dy /= length
    xs, ys = np.empty((w, n)), np.empty((w, n))
    xs[0] = x64 - dy * (w - 1) / 2.0
    ys[0] = y64 - dx * (w - 1) / 2.0
    for j in range(1, w):  # across the line one step at a time, so the rounding is ImageJ's
        xs[j] = xs[j - 1] + dy
        ys[j] = ys[j - 1] + dx
    cols = _interp_many(img, xs, ys).astype(f32)
    prof = np.zeros(n)
    for j in range(w):  # ProfilePlot.getColumnAverageProfile: row by row, in double
        prof += cols[j].astype(np.float64)
    return prof / w


# ------------------------------------------------------------------------------------ ovals
def oval_mask(x: float, y: float, width: float, height: float) -> tuple[int, int, np.ndarray]:
    """``makeOval(x, y, w, h)``: (x0, y0, mask). ImageJ truncates x, y and rounds the size up."""
    x0, y0 = jint(x), jint(y)
    return x0, y0, _ellipse_mask(int(math.ceil(width)), int(math.ceil(height)))


@functools.lru_cache(maxsize=256)
def _ellipse_mask(w: int, h: int) -> np.ndarray:
    a, b = w / 2.0, h / 2.0
    a2, b2 = a * a, b * b
    a -= 0.5
    b -= 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    m = ((xx - a) ** 2 / a2 + (yy - b) ** 2 / b2) <= 1.0
    m.flags.writeable = False  # shared by every circle of this size
    return m


# ------------------------------------------------------------------------ threshold -> selection
def _collinear(x1, y1, x2, y2, x3, y3) -> bool:
    return (x2 - x1) * (y3 - y2) == (y2 - y1) * (x3 - x2)


class _Outline:
    """``ThresholdToSelection.Outline``: a deque of corner points."""

    __slots__ = ("x", "y")

    def __init__(self):
        self.x: list[int] = []
        self.y: list[int] = []

    def append(self, x, y):
        if len(self.x) >= 2 and _collinear(self.x[-2], self.y[-2], self.x[-1], self.y[-1], x, y):
            self.x[-1], self.y[-1] = x, y
        else:
            self.x.append(x)
            self.y.append(y)

    def prepend(self, x, y):
        if len(self.x) >= 2 and _collinear(self.x[1], self.y[1], self.x[0], self.y[0], x, y):
            self.x[0], self.y[0] = x, y
        else:
            self.x.insert(0, x)
            self.y.insert(0, y)

    def append_o(self, o):
        self.x += o.x
        self.y += o.y

    def prepend_o(self, o):
        self.x = o.x + self.x
        self.y = o.y + self.y

    def polygon(self) -> list[tuple[int, int]]:
        x, y = list(self.x), list(self.y)
        first, last = 0, len(x)
        j = first + 1
        i = first + 1
        while i + 1 < last:
            if _collinear(x[j - 1], y[j - 1], x[j], y[j], x[j + 1], y[j + 1]):
                last -= 1
                j += 1
                continue
            if i != j:
                x[i], y[i] = x[j], y[j]
            i += 1
            j += 1
        if _collinear(x[j - 1], y[j - 1], x[j], y[j], x[first], y[first]):
            last -= 1
        else:
            x[i], y[i] = x[j], y[j]
        if last - first > 2 and _collinear(x[last - 1], y[last - 1], x[first], y[first], x[first + 1], y[first + 1]):
            first += 1
        return list(zip(x[first:last], y[first:last]))


def trace_outlines(sel: np.ndarray) -> list[list[tuple[int, int]]]:
    """``ThresholdToSelection.getRoi``: outline polygons of the selected pixels (filled areas
    counter-clockwise, holes clockwise), in the order ImageJ closes them."""
    h, w = sel.shape
    polygons = []
    pad = np.zeros((h + 2, w + 2), bool)
    pad[1:-1, 1:-1] = sel
    # an outline only changes at a pixel that differs from the one above it or from the one to its left
    busy = pad[1:, 1:] != pad[:-1, 1:]
    busy |= pad[1:, 1:] != pad[1:, :-1]
    this = pad[0].tolist()
    outline: list[_Outline | None] = [None] * (w + 1)

    for y in range(h + 1):
        prev, this = this, pad[y + 1].tolist()
        x_after = -1
        o_after = None
        for x in np.flatnonzero(busy[y]).tolist():
            if this[x + 1]:
                if not prev[x + 1]:
                    if outline[x] is None:
                        if outline[x + 1] is None:
                            o = _Outline()
                            outline[x + 1] = outline[x] = o
                            o.append(x + 1, y)
                            o.append(x, y)
                        else:
                            outline[x] = outline[x + 1]
                            outline[x + 1] = None
                            outline[x].append(x, y)
                    elif outline[x + 1] is None:
                        if x == x_after:
                            outline[x + 1] = outline[x]
                            outline[x] = o_after
                            outline[x].append(x, y)
                            outline[x + 1].prepend(x + 1, y)
                        else:
                            outline[x + 1] = outline[x]
                            outline[x] = None
                            outline[x + 1].prepend(x + 1, y)
                    elif outline[x + 1] is outline[x]:
                        if x < w - 1 and y < h and x != x_after and not this[x + 2] and prev[x + 2]:
                            outline[x] = None
                            outline[x + 1].prepend(x + 1, y)
                            x_after = x + 1
                            o_after = outline[x + 1]
                        else:
                            polygons.append(outline[x].polygon())
                            outline[x + 1] = None
                            outline[x] = o_after if x == x_after else None
                    else:
                        outline[x].prepend_o(outline[x + 1])
                        old = outline[x + 1]
                        for x1 in range(w + 1):
                            if x1 != x + 1 and outline[x1] is old:
                                outline[x1] = outline[x]
                                outline[x + 1] = None
                                outline[x] = o_after if x == x_after else None
                                break
                        if outline[x + 1] is not None:
                            raise RuntimeError("outline merge failed")
                if not this[x]:
                    outline[x].append(x, y + 1)
            else:
                if prev[x + 1]:
                    if outline[x] is None:
                        if outline[x + 1] is None:
                            o = _Outline()
                            outline[x] = outline[x + 1] = o
                            o.append(x, y)
                            o.append(x + 1, y)
                        else:
                            outline[x] = outline[x + 1]
                            outline[x + 1] = None
                            outline[x].prepend(x, y)
                    elif outline[x + 1] is None:
                        if x == x_after:
                            outline[x + 1] = outline[x]
                            outline[x] = o_after
                            outline[x].prepend(x, y)
                            outline[x + 1].append(x + 1, y)
                        else:
                            outline[x + 1] = outline[x]
                            outline[x] = None
                            outline[x + 1].append(x + 1, y)
                    elif outline[x + 1] is outline[x]:
                        if x < w - 1 and y < h and x != x_after and this[x + 2] and not prev[x + 2]:
                            outline[x] = None
                            outline[x + 1].append(x + 1, y)
                            x_after = x + 1
                            o_after = outline[x + 1]
                        else:
                            polygons.append(outline[x].polygon())
                            outline[x + 1] = None
                            outline[x] = o_after if x == x_after else None
                    else:
                        if x < w - 1 and y < h and x != x_after and this[x + 2] and not prev[x + 2]:
                            outline[x].append(x + 1, y)
                            outline[x + 1].prepend(x + 1, y)
                            x_after = x + 1
                            o_after = outline[x]
                            outline[x] = None
                        else:
                            outline[x].append_o(outline[x + 1])
                            old = outline[x + 1]
                            for x1 in range(w + 1):
                                if x1 != x + 1 and outline[x1] is old:
                                    outline[x1] = outline[x]
                                    outline[x + 1] = None
                                    outline[x] = o_after if x == x_after else None
                                    break
                            if outline[x + 1] is not None:
                                raise RuntimeError("outline merge failed")
                if this[x]:
                    outline[x].prepend(x, y + 1)
    return polygons


def polygon_mask(poly, shape) -> np.ndarray:
    """Pixels whose centre lies inside the integer polygon (even-odd), like ImageJ's polygon masks."""
    h, w = shape
    m = np.zeros(shape, bool)
    n = len(poly)
    if n < 3:
        return m
    xa = np.array([p[0] for p in poly], float)
    ya = np.array([p[1] for p in poly], float)
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    y0, y1 = max(int(ya.min()), 0), min(int(ya.max()), h)
    if y1 <= y0:
        return m
    py = (np.arange(y0, y1) + 0.5)[:, None]
    cross = (ya > py) != (yb > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = xa + (py - ya) * (xb - xa) / (yb - ya)
    x0, x1 = max(int(xa.min()), 0), min(int(xa.max()), w)
    if x1 <= x0:
        return m
    row, edge = np.nonzero(cross)  # each crossing flips the pixels of its row whose centre is left of it
    left_of = np.searchsorted(np.arange(x0, x1) + 0.5, xc[row, edge], side="left")
    n = x1 - x0 + 1
    flips = np.bincount(row * n + left_of, minlength=(y1 - y0) * n).reshape(-1, n)
    m[y0:y1, x0:x1] = (np.cumsum(flips[:, ::-1], axis=1)[:, ::-1][:, 1:] % 2).astype(bool)
    return m


def traced_perimeter(poly) -> tuple[int, int, int]:
    """``PolygonRoi.getTracedPerimeter``: (sum |dx|, sum |dy|, number of corners counted)."""
    n = len(poly)
    if n < 4:
        return 0, 0, 0
    xp = [p[0] for p in poly]
    yp = [p[1] for p in poly]
    sumdx = sumdy = ncorners = 0
    dx1, dy1 = xp[0] - xp[-1], yp[0] - yp[-1]
    side1 = abs(dx1) + abs(dy1)
    corner = False
    for i in range(n):
        nxt = (i + 1) % n
        dx2, dy2 = xp[nxt] - xp[i], yp[nxt] - yp[i]
        sumdx += abs(dx1)
        sumdy += abs(dy1)
        side2 = abs(dx2) + abs(dy2)
        if side1 > 1 or not corner:
            corner = True
            ncorners += 1
        else:
            corner = False
        dx1, dy1, side1 = dx2, dy2, side2
    return sumdx, sumdy, ncorners


def outline_length(poly) -> int:
    n = len(poly)
    return sum(abs(poly[(k + 1) % n][0] - poly[k][0]) + abs(poly[(k + 1) % n][1] - poly[k][1]) for k in range(n))


def perimeter_um(poly, pw: float, ph: float, force_trace: bool, length: float | None = None) -> float:
    """Perimeter of one outline as the Roi ImageJ makes of it (``ShapeRoi.guessType``): a 4-corner
    outline with "long edges" becomes a RECTANGLE (2w + 2h), anything else is traced.

    ``length`` is the length ``guessType`` sees. ``ShapeRoi.parsePath`` never resets it between
    subpaths, so for the k-th piece of a split it is the summed length of pieces 1..k: later small
    pieces become rectangles (1 pixel: circularity pi/4), as in ImageJ."""
    n = len(poly)
    if length is None:
        length = outline_length(poly)
    long_edges = length / (n * math.sqrt(n)) >= 2 if n else False
    if n == 4 and long_edges and not force_trace:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        return 2.0 * (max(xs) - min(xs)) * pw + 2.0 * (max(ys) - min(ys)) * ph
    sdx, sdy, nc = traced_perimeter(poly)
    return sdx * pw + sdy * ph - (nc * ((pw + ph) - math.sqrt(pw * pw + ph * ph)))


@dataclass
class Region:
    """A selection made by ``Create Selection`` or one piece of it after ``roiManager("split")``."""

    mask: np.ndarray
    perimeter: float  # calibrated, as Roi.getLength()
    composite: bool = False

    def contains(self, x: float, y: float) -> bool:
        """``Roi.contains`` / ``selectionContains``: rounds the point, then asks if that pixel is in."""
        xi, yi = jround(x), jround(y)
        h, w = self.mask.shape
        return 0 <= xi < w and 0 <= yi < h and bool(self.mask[yi, xi])


def create_selection(sel: np.ndarray, pw: float, ph: float):
    """``run("Create Selection")`` on a thresholded image. Returns (selection, pieces) where pieces is
    what ``roiManager("split")`` would add (empty for a non-composite selection), or (None, [])."""
    polys = trace_outlines(sel)
    if not polys:
        return None, []
    if len(polys) == 1:
        p = polys[0]
        return Region(polygon_mask(p, sel.shape), perimeter_um(p, pw, ph, False)), []
    total = sum(perimeter_um(p, pw, ph, True) for p in polys)
    whole = Region(sel.copy(), total, composite=True)
    pieces = []
    seen = 0
    for p in polys:
        seen += outline_length(p)
        pieces.append(Region(polygon_mask(p, sel.shape), perimeter_um(p, pw, ph, False, seen)))
    return whole, pieces


# ---------------------------------------------------------------------------------- measuring
def measure(region: Region, img: np.ndarray, pw: float, ph: float) -> dict:
    """``List.setMeasurements`` / ``getValue`` for area, mean, circularity, centroid, centre of mass and
    max (calibrated like ImageJ: pixel coordinates + 0.5, times the pixel size)."""
    m = region.mask
    ys, xs = np.nonzero(m)
    n = len(xs)
    if n == 0:
        return {"Area": 0.0, "Mean": float("nan"), "Circ.": 0.0, "X": float("nan"), "Y": float("nan"),
                "XM": float("nan"), "YM": float("nan"), "Max": float("nan"), "n": 0}
    v = img[ys, xs].astype(np.float64)
    area = n * pw * ph
    per = region.perimeter
    circ = 0.0 if per == 0.0 else 4.0 * math.pi * (area / (per * per))
    circ = min(circ, 1.0)
    s = float(v.sum())
    return {
        "Area": area,
        "Mean": s / n,
        "Circ.": circ,
        "X": (float(xs.sum()) / n + 0.5) * pw,
        "Y": (float(ys.sum()) / n + 0.5) * ph,
        "XM": (float((xs * v).sum()) / s + 0.5) * pw if s else float("nan"),
        "YM": (float((ys * v).sum()) / s + 0.5) * ph if s else float("nan"),
        "Max": float(v.max()),
        "n": n,
    }


# --------------------------------------------------------------------------------- watershed
SQRT2 = f32(1.4142135624)
_DX = (0, 1, 1, 1, 0, -1, -1, -1)
_DY = (-1, -1, 0, 1, 1, 1, 0, -1)
MAXIMUM, LISTED, PROCESSED, MAX_AREA, EQUAL, MAX_POINT, ELIMINATED = 1, 2, 4, 8, 16, 32, 64


def float_edm(fg: np.ndarray) -> np.ndarray:
    """``EDM.makeFloatEDM(ip, 0, false)``: distance of each foreground pixel to the background."""
    h, w = fg.shape
    far = float(2 ** 31)  # (float) Integer.MAX_VALUE: no background met yet
    rows = fg.tolist()
    f = [[far] * w for _ in range(h)]

    def edm_line(points, y, order):
        """One line in one direction. ``points``: the nearest background pixel found so far, per column."""
        b, out = rows[y], f[y]
        p_prev = p_diag = None
        for x in order:
            p_next = points[x]
            if not b[x]:
                p_prev = points[x] = (x, y)
                out[x] = 0.0
            else:
                nearest, best = p_next, far
                if p_next is not None:
                    best = (x - p_next[0]) ** 2 + (y - p_next[1]) ** 2
                if p_diag is not None and p_diag != p_next:
                    d = (x - p_diag[0]) ** 2 + (y - p_diag[1]) ** 2
                    if d < best:
                        nearest, best = p_diag, d
                if p_prev is not None and p_prev != p_diag:
                    d = (x - p_prev[0]) ** 2 + (y - p_prev[1]) ** 2
                    if d < best:
                        nearest, best = p_prev, d
                p_prev = points[x] = nearest
                if best < out[x]:
                    out[x] = best
            p_diag = p_next

    right, left = range(w), range(w - 1, -1, -1)
    for lines in (range(h), range(h - 1, -1, -1)):
        to_right, to_left = [None] * w, [None] * w
        for y in lines:
            edm_line(to_right, y, right)
            edm_line(to_left, y, left)
    return np.sqrt(np.array(f, dtype=f32)).astype(f32).reshape(h, w)


class _MaxFinder:
    """``MaximumFinder.findMaxima(edm, 0.5, NO_THRESHOLD, SEGMENTED, false, true)``."""

    def __init__(self, edm: np.ndarray):
        self.h, self.w = edm.shape
        self.px = edm.ravel()
        w = self.w
        self.off = (-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1)
        self.th = self._true_heights(edm).ravel()

    @staticmethod
    def _true_heights(edm: np.ndarray) -> np.ndarray:
        """MaximumFinder.trueEdmHeight for every pixel at once (same float32 steps)."""
        e = edm.astype(np.float32)
        out = e.copy()
        h, w = e.shape
        if h < 3 or w < 3:
            return out
        v = e[1:-1, 1:-1]
        th = v + np.float32(np.float32(0.5) * SQRT2)
        ridge = np.zeros(v.shape, bool)
        # directions 0..3 (N, NE, E, SE) against their opposites
        shifts = [(-1, 0), (-1, 1), (0, 1), (1, 1)]
        for d, (dy, dx) in enumerate(shifts):
            v1 = e[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
            v2 = e[1 - dy:h - 1 - dy, 1 - dx:w - 1 - dx]
            r = (v >= v1) & (v >= v2)
            ridge |= r
            hh = np.where(r, (v1 + v2) / np.float32(2), np.minimum(v1, v2)).astype(np.float32)
            hh = hh + (np.float32(1) if d % 2 == 0 else SQRT2)
            th = np.minimum(th, hh)
        inner = np.where(ridge & (v != 0), th, v)
        out[1:-1, 1:-1] = inner
        return out

    def within(self, x, y, d):
        xm, ym = self.w - 1, self.h - 1
        return (y > 0, x < xm and y > 0, x < xm, x < xm and y < ym, y < ym, x > 0 and y < ym, x > 0, x > 0 and y > 0)[d]

    def true_h(self, x, y):
        return self.th[x + y * self.w]

    def _true_h_slow(self, x, y):  # one pixel as the Java code does it; the tests check _true_heights with it
        px, w = self.px, self.w
        off = x + y * w
        v = px[off]
        if x == 0 or y == 0 or x == w - 1 or y == self.h - 1 or v == 0:
            return v
        true_h = f32(v + f32(f32(0.5) * SQRT2))
        ridge = False
        for d in range(4):
            v1 = px[off + self.off[d]]
            v2 = px[off + self.off[(d + 4) % 8]]
            if v >= v1 and v >= v2:
                ridge = True
                hh = f32(f32(v1 + v2) / f32(2))
            else:
                hh = min(v1, v2)
            hh = f32(hh + (f32(1) if d % 2 == 0 else SQRT2))
            if true_h > hh:
                true_h = hh
        return true_h if ridge else v

    def segment(self) -> np.ndarray:
        w, h, px = self.w, self.h, self.px
        size = w * h
        types = bytearray(size)
        gmin, gmax = f32(px.min()), f32(px.max())
        if not gmax > gmin:
            max_points = []
        else:
            max_points = self._sorted_max(types, gmin, gmax)
        sort_err = f32(f32(1.1) * f32(SQRT2 / f32(2)))
        self._analyze(types, max_points, gmin, f32(0.5), sort_err)
        out = self._make8bit(types, gmax)
        self._cleanup(out, types, max_points)
        self._watershed(out)
        return np.frombuffer(out, np.uint8).reshape(h, w) == 255

    def _sorted_max(self, types, gmin, gmax):
        """Offsets of the local maxima, lowest first; marks them in ``types``."""
        v = self.px.reshape(self.h, self.w)
        th = self.th.reshape(self.h, self.w)
        is_max = v != gmin
        padded_v = np.pad(v, 1, constant_values=-np.inf)  # outside the image: never higher
        padded_th = np.pad(th, 1, constant_values=-np.inf)
        for dx, dy in zip(_DX, _DY):
            there = (slice(1 + dy, 1 + dy + self.h), slice(1 + dx, 1 + dx + self.w))
            is_max &= ~((padded_v[there] > v) & (padded_th[there] > th))
        at = np.flatnonzero(is_max)
        vfac = f32(2e9 / float(gmax - gmin))
        height = ((self.th[at] - gmin).astype(f32) * vfac).astype(f32).astype(np.int64)
        for p in at.tolist():
            types[p] = MAXIMUM
        return at[np.argsort(height, kind="stable")].tolist()

    def _analyze(self, types, max_points, gmin, tol, sort_err):
        w, h = self.w, self.h
        # Python floats: much faster to compare than numpy's, and every float32 is exact in them
        px, th = self.px.tolist(), self.th.tolist()
        plist = [0] * (w * h)
        for imax in range(len(max_points) - 1, -1, -1):
            offset0 = max_points[imax]
            if types[offset0] & PROCESSED:
                continue
            x0, y0 = offset0 % w, offset0 // w
            v0 = th[offset0]
            while True:
                plist[0] = offset0
                types[offset0] |= (EQUAL | LISTED)
                list_len, list_i = 1, 0
                sorting_error = False
                max_possible = True
                x_eq, y_eq, n_eq = float(x0), float(y0), 1
                highest, lowest = float(f32(v0) + sort_err), float(f32(v0) - tol)
                while True:
                    offset = plist[list_i]
                    x, y = offset % w, offset // w
                    inner = 0 < y < h - 1 and 0 < x < w - 1
                    for d in range(8):
                        offset2 = offset + self.off[d]
                        if (inner or self.within(x, y, d)) and not (types[offset2] & LISTED):
                            if px[offset2] <= 0:
                                continue
                            if types[offset2] & PROCESSED:
                                max_possible = False
                                break
                            x2, y2 = x + _DX[d], y + _DY[d]
                            v2 = th[offset2]
                            if v2 > highest:
                                max_possible = False
                                break
                            elif v2 >= lowest:
                                if v2 > v0:
                                    sorting_error = True
                                    offset0, v0, x0, y0 = offset2, v2, x2, y2
                                    highest, lowest = float(f32(v0) + sort_err), float(f32(v0) - tol)
                                plist[list_len] = offset2
                                list_len += 1
                                types[offset2] |= LISTED
                                if v2 == v0:
                                    types[offset2] |= EQUAL
                                    x_eq += x2
                                    y_eq += y2
                                    n_eq += 1
                    list_i += 1
                    if not list_i < list_len:
                        break
                if sorting_error:
                    for k in range(list_len):
                        types[plist[k]] = 0
                    continue
                reset = ~(LISTED if max_possible else (LISTED | EQUAL)) & 0xFF
                x_eq /= n_eq
                y_eq /= n_eq
                min_d2, nearest = 1e20, 0
                for k in range(list_len):
                    offset = plist[k]
                    x, y = offset % w, offset // w
                    types[offset] &= reset
                    types[offset] |= PROCESSED
                    if max_possible:
                        types[offset] |= MAX_AREA
                        if types[offset] & EQUAL:
                            d2 = (x_eq - x) * (x_eq - x) + (y_eq - y) * (y_eq - y)
                            if d2 < min_d2:
                                min_d2, nearest = d2, k
                if max_possible:
                    types[plist[nearest]] |= MAX_POINT
                break
        if not max_points:
            for i in range(len(types)):
                types[i] = PROCESSED | MAX_AREA

    def _make8bit(self, types, gmax):
        threshold, min_value = 0.5, 1.0
        gmax = float(gmax)
        offset = min_value - (gmax - min_value) * (1.0 / 253 / 2 - 1e-6)
        factor = 253 / (gmax - min_value) if gmax != min_value else float("inf")
        if factor > 1:
            factor = 1
        raw = self.px.astype(float)
        out = np.clip(1 + np.floor((raw - offset) * factor + 0.5), 1, 254).astype(np.uint8)
        out[(np.frombuffer(types, np.uint8) & MAX_AREA) > 0] = 255
        out[raw < threshold] = 0
        return bytearray(out)

    def _cleanup(self, pixels, types, max_points):
        w, h = self.w, self.h
        plist = [0] * (w * h)
        for imax in range(len(max_points) - 1, -1, -1):
            offset0 = max_points[imax]
            if types[offset0] & (MAX_AREA | ELIMINATED):
                continue
            level = pixels[offset0]
            lo = level + 1
            plist[0] = offset0
            types[offset0] |= LISTED
            list_len = last_len = 1
            saddle = False
            while not saddle and lo > 0:
                lo -= 1
                last_len = list_len
                list_i = 0
                while True:
                    offset = plist[list_i]
                    x, y = offset % w, offset // w
                    inner = 0 < y < h - 1 and 0 < x < w - 1
                    for d in range(8):
                        offset2 = offset + self.off[d]
                        if (inner or self.within(x, y, d)) and not (types[offset2] & LISTED):
                            if (types[offset2] & MAX_AREA) or ((types[offset2] & ELIMINATED) and pixels[offset2] >= lo):
                                saddle = True
                                break
                            elif pixels[offset2] >= lo and not (types[offset2] & ELIMINATED):
                                plist[list_len] = offset2
                                list_len += 1
                                types[offset2] |= LISTED
                    if saddle:
                        break
                    list_i += 1
                    if not list_i < list_len:
                        break
            for k in range(list_len):
                types[plist[k]] &= ~LISTED & 0xFF
            for k in range(last_len):
                pixels[plist[k]] = lo & 0xFF
                types[plist[k]] |= ELIMINATED

    @staticmethod
    @functools.cache
    def _fate_table():
        table = [0] * 256
        for item in range(256):
            is_set = [(item >> i) & 1 == 1 for i in range(8)]
            for i in range(8):
                if is_set[(i + 4) % 8]:
                    table[item] |= 1 << i
            for i in range(0, 8, 2):
                if is_set[i]:
                    is_set[(i + 1) % 8] = True
                    is_set[(i + 7) % 8] = True
            transitions = sum(1 for i in range(8) if is_set[i] != is_set[(i + 1) % 8])
            if transitions >= 4:
                table[item] = 0
        return table

    def _watershed(self, pixels):
        w, h = self.w, self.h
        values = np.frombuffer(bytes(pixels), np.uint8)
        hist = np.bincount(values, minlength=256).tolist()
        highest, offset = 0, 0
        level_start = [0] * 256
        for v in range(1, 255):
            level_start[v] = offset
            offset += hist[v]
            if hist[v] > 0:
                highest = v
        between = np.flatnonzero((values > 0) & (values < 255))
        between = between[np.argsort(values[between], kind="stable")]  # by level, each level row by row
        coords = list(zip((between % w).tolist(), (between // w).tolist()))
        table = self._fate_table()
        seq = (7, 3, 1, 5, 0, 4, 2, 6)
        for level in range(highest, 0, -1):
            remaining = hist[level]
            idle = 0
            while remaining > 0 and idle < 8:
                d_index = 0
                while True:
                    n = self._process_level(seq[d_index % 8], pixels, table, level_start[level], remaining, coords)
                    remaining -= n
                    if n > 0:
                        idle = 0
                    d_index += 1
                    cont = remaining > 0 and idle < 8
                    idle += 1
                    if not cont:
                        break
            if remaining > 0 and level > 1:
                nxt = level
                while True:
                    nxt -= 1
                    if not (nxt > 1 and hist[nxt] == 0):
                        break
                if nxt > 0:
                    new_end = level_start[nxt] + hist[nxt]
                    for i in range(remaining):
                        x, y = coords[level_start[level] + i]
                        p = x + y * w
                        add = False
                        if x == 0 or y == 0 or x == w - 1 or y == h - 1:
                            add = True
                        else:
                            for d in range(8):
                                if self.within(x, y, d) and pixels[p + self.off[d]] == 0:
                                    add = True
                                    break
                        if add:
                            if new_end < len(coords):
                                coords[new_end] = (x, y)
                            else:
                                coords.append((x, y))
                            new_end += 1
                    hist[nxt] = new_end - level_start[nxt]

    def _process_level(self, pass_, pixels, table, start, n_points, coords):
        w = self.w
        xmax, ymax = w - 1, self.h - 1
        changed = []
        unchanged = start
        mask = 1 << pass_
        for x, y in coords[start:start + n_points]:
            o = x + y * w
            up, down, left, right = y > 0, y < ymax, x > 0, x < xmax
            idx = 0
            if up:
                if pixels[o - w] == 255:
                    idx = 1
                if right and pixels[o - w + 1] == 255:
                    idx |= 2
                if left and pixels[o - w - 1] == 255:
                    idx |= 128
            if right and pixels[o + 1] == 255:
                idx |= 4
            if left and pixels[o - 1] == 255:
                idx |= 64
            if down:
                if right and pixels[o + w + 1] == 255:
                    idx |= 8
                if pixels[o + w] == 255:
                    idx |= 16
                if left and pixels[o + w - 1] == 255:
                    idx |= 32
            if table[idx] & mask:
                changed.append(o)
            else:
                coords[unchanged] = (x, y)
                unchanged += 1
        for o in changed:
            pixels[o] = 255
        return len(changed)


def watershed(fg: np.ndarray) -> np.ndarray:
    """``run("Watershed")`` on a binary mask (True = foreground). Returns the new foreground."""
    if not fg.any():
        return fg.copy()
    edm = float_edm(fg)
    return _MaxFinder(edm).segment() & fg
