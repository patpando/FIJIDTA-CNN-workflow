"""Cell outlines on the dark DIC edge, one cell per macronucleus (``outline: whole`` in :mod:`ebmn.cells`).

It starts from the outlines :func:`ebmn.cells.find_cells` draws on stretched DAPI and improves them:

1. **Cells with an edge of their own** (:func:`snap`). Around each cell a closed line is searched, from the cell's
   middle outwards in 180 directions, that runs along the dark line in the sharpest DIC slice, with DIC texture
   inside and flat background outside, where the faint DAPI glow drops, not far from the outline it started from.
   Space between cells stays empty; a cell has no holes.
2. **Crowded cells** (more than ``CROWDED`` of the outline against other cells) have no edge of their own to follow.
   :func:`soft_ovals` shares their common area: every macronucleus gets one soft oval, the ovals are squashed
   against each other, and a border costs less along a long line in the DIC. Where the
   group's outline has a notch, the darkest line inwards from it is a border (:func:`notch_walls`). Flat DIC inside the group stays empty.
   These borders are estimates: check them in the review.
3. **Every cell ends as a clean oval** (:func:`ovals`): spikes, empty corners between cells and pieces of a neighbour are
   cut off, at the dark DIC line where there is one. A piece cut by the image border becomes a cell of its own. The tail
   of a cell lying under another stays outside both, and :func:`stacked` names the cells beside it.
4. **Signal against noise** (:func:`grain`): cells are about ten times grainier in the DIC than empty slide. A cell much
   grainier than those beside it is drawn whole (:func:`grainy_cells`), and empty slide inside an outline is taken out
   (:func:`without_gaps`).

Set on three 40x images of the lab (32 cells), checked by eye only. Look-only: FIJIDTAcc never sees these outlines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ANGLES = 180
STEP_UM = 0.17          # along each direction
WEIGHTS = {"texture_step": 0.6, "dark": 0.9, "dapi": 0.4, "stay": 0.02, "region": 0.4}
INWARD_UM, OUTWARD_UM = 9.0, 11.0  # how far the outline may move
CROWDED = 0.5           # share of the outline against other cells from which a cell is crowded
CROWDED_BESIDE = 0.3    # the same for a cell that touches a crowded one
OVAL = 1.18             # a cell ends at most this many times its fitted ellipse from its middle
NECK_UM = 1.2           # a waist at least this much narrower (each side) than both halves is a border
SPIKE_UM = 3.0          # parts of an outline thinner than twice this are not cell
TAIL_UM2, TAIL_MAX_UM2 = 25.0, 250.0  # size of a corner cut off at a dark line
TAIL_CORE_UM2 = 60.0    # a corner still this big 0.9 µm in from its rim, with the cells' texture, is a piece of cell
TIP_CORE_UM2 = 15.0     # the same for the cut-off end of the cell beside it
TIP_DARK = 1.1          # and the DIC between the two is at most this dark, against the cell's own mean (1.2+ at borders)
TOUCHING_DARK = 1.2     # from here on the line is a border: the cell only touches the piece
TIP_SOLIDITY = 0.935    # and together they are still about an oval
MAC_BORDER_UM = 1.5     # a MAC this close to another cell: the two cells overlap
GRAIN = 1.5              # a cell this many times grainier in the DIC than every cell beside it is told apart by it
GRAIN_GAIN_UM2 = 25.0    # and its outline is only redrawn if it lacked at least this much
EMPTY_UM2 = 12.0         # flat DIC at least this big inside an outline, open to its outside, is no cell
GAP_UM2 = 12.0          # flat DIC at least this big inside a group of cells is empty space


@dataclass
class Pictures:
    """What the edge is searched on (all Y x X)."""

    plane: np.ndarray     # the sharpest DIC slice, evenly lit
    activity: np.ndarray  # local contrast, in units of the background's
    dark: np.ndarray      # how much darker than its surroundings
    texture: np.ndarray   # 0 flat background .. 1 cell
    dapi: np.ndarray      # log of the DAPI around that slice, so the faint glow counts
    slice: int            # 1-based


# Distances are needed only near one cell or piece, so they are worked out in the part of the image around it: the
# nearest edge of a mask is never further than its own box, so the numbers are those of the whole image.
def _box(mask: np.ndarray, pad: int = 1):
    """The part of the image that holds ``mask`` (bool), ``pad`` pixels wider; None if it is empty."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(ys):
        return None
    return slice(max(ys[0] - pad, 0), ys[-1] + pad + 1), slice(max(xs[0] - pad, 0), xs[-1] + pad + 1)


def _depth(mask: np.ndarray) -> np.ndarray:
    """How far (px) each pixel of ``mask`` is from its edge, 0 outside."""
    from scipy import ndimage as ndi

    box = _box(mask)
    if box is None or mask.all():
        return ndi.distance_transform_edt(mask)
    out = np.zeros(mask.shape)
    out[box] = ndi.distance_transform_edt(mask[box])
    return out


def _near(mask: np.ndarray, um: float, px: float, touching: bool = True) -> np.ndarray:
    """Pixels at most ``um`` from ``mask``, itself included (``touching=False``: closer than ``um``)."""
    from scipy import ndimage as ndi

    out, box = np.zeros(mask.shape, bool), _box(mask, int(np.ceil(um / px)) + 1)
    if box is not None:
        d = ndi.distance_transform_edt(~mask[box]) * px
        out[box] = d <= um if touching else d < um
    return out


def _middle(mask: np.ndarray) -> tuple[float, float]:
    """(y, x) of the centre of mass."""
    ys, xs = np.nonzero(mask)
    return ys.sum() / len(ys), xs.sum() / len(xs)


def _blur(a: np.ndarray, um: float, px: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(a, (0, 0), um / px)


def pictures(dic, dapi, px: float) -> Pictures:
    """``dic``, ``dapi``: stacks (Z, Y, X) or 2D images."""
    import cv2

    dic, dapi = (np.asarray(a)[None] if np.ndim(a) == 2 else np.asarray(a) for a in (dic, dapi))
    sharp = [cv2.Laplacian(_blur(p.astype(np.float32), 0.25, px), cv2.CV_32F).var() for p in dic]
    z = int(np.argmax(sharp))
    p = dic[z].astype(np.float32)
    p = p / np.maximum(_blur(p, 10, px), 1e-6) - 1
    q = _blur(p, 0.2, px)
    fine = (q - _blur(q, 0.6, px)) ** 2

    def contrast(um):
        c = np.sqrt(np.maximum(_blur(fine, um, px), 0))
        return c / max(float(np.percentile(c, 15)), 1e-9)

    d = q - _blur(q, 2, px)
    near = slice(max(z - 1, 0), z + 2) if len(dapi) == len(dic) else slice(None)
    m = _blur(dapi[near].astype(np.float32).mean(0), 0.35, px)
    bg = float(np.percentile(m, 5))
    noise = max(float(np.percentile(m, 25)) - bg, 1.0)
    return Pictures(p, np.clip(contrast(0.3) - 1, 0, 6), np.clip(-d / max(float(d.std()), 1e-9), 0, 4),
                    np.clip((contrast(0.6) - 1.5) / 1.2, 0, 1), np.log(np.clip(m - bg, 0, None) + noise), z + 1)


def _closed_path(cost: np.ndarray, max_step: int = 6, bend: float = 0.15) -> np.ndarray:
    """The cheapest closed line through ``cost`` (direction x distance): one distance per direction."""
    n, m = cost.shape
    c = np.concatenate([cost.astype(np.float64)] * 3)  # three rounds, the middle one is closed
    steps, at = np.arange(-max_step, max_step + 1)[:, None], np.arange(m)
    before = at - steps  # where a line that comes here with each step was
    outside, before = (before < 0) | (before >= m), np.clip(before, 0, m - 1)
    bending = bend * np.abs(steps)
    total, back = c[0], []
    for row in c[1:]:
        options = total[before]
        options += bending
        options[outside] = 1e9
        k = options.argmin(0)
        back.append(k)
        total = options[k, at] + row
    j = int(total.argmin())
    path = [j]
    for k in back[::-1]:
        j -= int(k[j]) - max_step
        path.append(j)
    return np.array(path[::-1])[n:2 * n]


def _snap_one(cell: np.ndarray, others: np.ndarray, other_macs: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """One cell's outline (bool) moved to its edge. ``others``: the other cells, ``other_macs``: their MACs."""
    import cv2
    from scipy import ndimage as ndi

    w = WEIGHTS
    angle = np.arange(ANGLES) * 2 * np.pi / ANGLES
    reach = 1.5 * np.sqrt(cell.sum() / np.pi) * px + OUTWARD_UM + 5
    r = np.arange(1.5, max(reach, 34.0), STEP_UM)

    def polar(img, outside=0.0):
        x = (cx + np.outer(np.cos(angle), r) / px).astype(np.float32)
        y = (cy + np.outer(np.sin(angle), r) / px).astype(np.float32)
        return cv2.remap(img.astype(np.float32, copy=False), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=outside)

    def ahead_behind(a, um):  # the same picture ``um`` further in and further out
        k = int(um / STEP_UM)
        p = np.pad(a, ((0, 0), (k, k)), mode="edge")
        return p[:, :-2 * k], p[:, 2 * k:]

    floor = float(pic.dapi.min())
    cy, cx = _middle(cell)
    out = cell
    for _ in range(2):  # the second time from the middle of the new outline
        inside = polar(cell) > 0.5
        start = np.array([r[np.nonzero(v)[0].max()] if v.any() else 5.0 for v in inside])[:, None]
        k = int(1.2 / STEP_UM)
        run = np.cumsum(np.pad(polar(pic.activity), ((0, 0), (k + 1, k)), mode="edge"), 1)
        before, after = (run[:, k:-k] - run[:, :-2 * k]) / k, (run[:, 2 * k:] - run[:, k:-k]) / k
        texture_step = (np.minimum(before, 3) - np.minimum(after, 3))[:, :len(r)]
        glow_in, glow_out = ahead_behind(polar(pic.dapi, floor), 1.0)
        dapi_drop = np.clip(glow_in - glow_out, -0.5, 1.5) * np.exp(-(glow_out - floor) / 0.7)  # only the faint glow's edge
        dark = np.minimum(ndi.maximum_filter1d(polar(pic.dark), 3, axis=1), 3)
        cost = -(w["texture_step"] * texture_step + w["dark"] * dark + w["dapi"] * dapi_drop)
        flat = 0.5 - polar(pic.texture)  # going on over flat background costs, over texture it pays
        flat = np.where(polar(others) > 0.5, np.maximum(flat, 0.12), flat)
        flat[:, r < 6] = -0.5
        cost += w["region"] * np.cumsum(flat, 1) * STEP_UM + w["stay"] * np.abs(r - start)
        cost[(r < start - INWARD_UM) | (r > start + OUTWARD_UM)] = 20
        cost[np.maximum.accumulate(polar(other_macs) > 0.3, 1)] = 20  # never over another cell's MAC
        line = ndi.gaussian_filter1d(r[_closed_path(cost)], 1.6, mode="wrap") / px
        pts = np.c_[cx + line * np.cos(angle), cy + line * np.sin(angle)]
        new = np.zeros(cell.shape, np.uint8)
        cv2.fillPoly(new, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
        if not new.any():
            break
        out = new > 0
        cy, cx = _middle(out)
    return out


def _one_piece(labels: np.ndarray, ids, macs: np.ndarray | None = None) -> np.ndarray:
    """Every cell one filled piece: the one with its MAC, else the biggest."""
    from scipy import ndimage as ndi

    out, boxes = np.zeros_like(labels), ndi.find_objects(labels)
    for k in ids:
        box = boxes[k - 1] if k <= len(boxes) else None
        if box is None:
            continue
        piece, n = ndi.label(labels[box] == k)
        size = np.bincount(piece.ravel(), minlength=n + 1)[1:]
        if macs is not None:
            on_mac = np.bincount(piece[macs[box] == k], minlength=n + 1)[1:]
            size = on_mac if on_mac.any() else size
        whole = ndi.binary_fill_holes(piece == 1 + int(size.argmax()))
        out[box][whole & (out[box] == 0)] = k
    return out


def snap(labels: np.ndarray, macs: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Every cell of ``labels`` moved to its edge. ``macs`` has each MAC under its cell's number. Where two new
    outlines overlap, a pixel goes to the cell it lies deeper in."""

    ids = [int(k) for k in np.unique(labels) if k]
    out, depth = np.zeros_like(labels), np.zeros(labels.shape)
    for k in ids:
        new = _snap_one(labels == k, (labels > 0) & (labels != k), (macs > 0) & (macs != k), pic, px)
        d = _depth(new)
        mine = d > depth
        out[mine], depth[mine] = k, d[mine]
    return _one_piece(out, ids)


def crowding(labels: np.ndarray, px: float, near_um: float = 1.0) -> dict[int, float]:
    """For each cell, the share of its outline that is within ``near_um`` of another cell."""
    from scipy import ndimage as ndi

    out, pad = {}, int(np.ceil(near_um / px)) + 1
    for k, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        box = labels[tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)]
        me = box == k
        rim = me & ~ndi.binary_erosion(me, border_value=1)
        others = (box > 0) & ~me
        close = ndi.distance_transform_edt(~others) * px <= near_um if others.any() else others
        out[k] = float((rim & close).sum() / max(rim.sum(), 1))
    return out


def cell_material(texture: np.ndarray, px: float) -> np.ndarray:
    """Where there is cell in the DIC (bool): texture, small flat spots closed; flat areas from ``GAP_UM2`` stay empty."""
    from scipy import ndimage as ndi

    def dist(m):
        return ndi.distance_transform_edt(m) * px

    m = _blur(texture.astype(np.float32), 0.5, px) > 0.5
    if not m.any() or m.all():
        return m
    m = dist(dist(~m) <= 0.9) > 1.1           # closed, a little inside the blur
    m = dist(~(dist(m) > 1.5)) <= 1.5 if (dist(m) > 1.5).any() else m  # thin bits off
    flat, n = ndi.label(~m)
    small = np.bincount(flat.ravel(), minlength=n + 1) * px**2 < GAP_UM2
    small[0] = False
    return m | small[flat]


def long_lines(plane: np.ndarray, px: float, length_um: float = 8.0, width_um: float = 0.35) -> np.ndarray:
    """Strength of long dark or bright lines and steps: the best of 12 directions at every pixel."""
    import cv2

    n = int(length_um / px)
    y, x = np.mgrid[-n:n + 1, -n:n + 1] * px
    img, out = _blur(plane.astype(np.float32), 0.15, px), np.zeros(plane.shape, np.float32)
    for a in np.arange(12) * np.pi / 12:
        along, across = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        g = np.exp(-along**2 / 2 / (length_um / 3) ** 2)
        line = (1 - across**2 / width_um**2) * np.exp(-across**2 / 2 / width_um**2) * g
        step = across * np.exp(-across**2 / 2 / (1.6 * width_um) ** 2) * g
        for k in (line, step):
            k = k - k.mean()
            k = (k / np.sqrt((k**2).sum())).astype(np.float32)
            out = np.maximum(out, np.abs(cv2.filter2D(img, -1, k)))
    return out


def notch_walls(area: np.ndarray, macs: np.ndarray, dark: np.ndarray, px: float, depth_um: float = 2.0,
                length_um: float = 14.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two cells usually meet where a group's outline has a notch. From every notch at least ``depth_um`` deep, the
    straight line inwards that is darkest in the DIC and crosses no MAC: a border between two cells, as (start, end),
    each x, y in pixels."""
    import cv2

    out = []
    blurred = _blur(dark.astype(np.float32), 0.3, px)
    level = float(np.mean(blurred[area])) if area.any() else 0.0
    outlines, _ = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    H, W = area.shape
    along, nudge = np.arange(1.0, length_um, px) / px, np.arange(-1.0, 1.1, 0.5) / px  # the notch's place is rough
    for line in outlines:
        if len(line) < 20:
            continue
        smooth = cv2.approxPolyDP(line, 0.5 / px, True)
        hull = cv2.convexHull(smooth, returnPoints=False)
        try:
            defects = cv2.convexityDefects(smooth, np.sort(hull, axis=0)[::-1]) if len(hull) > 3 else None
        except cv2.error:  # an outline that crosses itself
            defects = None
        for a, b, deepest, depth in defects.reshape(-1, 4) if defects is not None else []:
            if depth / 256 * px < depth_um:
                continue
            x, y = smooth[deepest, 0]
            best = (2.0 * level, None)  # at least this much darker than the cells are on average
            for sx, sy, t in ((i, j, t) for i in nudge for j in nudge for t in np.arange(0, 2 * np.pi, np.pi / 60)):
                xi = np.round(x + sx + along * np.cos(t)).astype(int)
                yi = np.round(y + sy + along * np.sin(t)).astype(int)
                if xi.min() < 0 or yi.min() < 0 or xi.max() >= W or yi.max() >= H or area[yi, xi].mean() < 0.95 or (macs[yi, xi] > 0).any():
                    continue
                strength = float(blurred[yi, xi].mean())
                if strength > best[0]:
                    best = (strength, (np.array([xi[0], yi[0]], float), np.array([xi[-1], yi[-1]], float)))
            if best[1]:
                out.append(best[1])
    return out


def soft_ovals(area: np.ndarray, macs: np.ndarray, ids, lines: np.ndarray, px: float, rounds: int = 12,
               barrier: float = 0.6, max_aspect: float = 2.0, walls=(), beyond: float = 1.0) -> np.ndarray:
    """Share ``area`` (bool) among the MACs ``ids``: one soft oval each, squashed against the others.

    Each pixel goes to the oval in which it lies deepest (distance from the middle in units of the oval's own size),
    plus ``barrier`` times the detour a path from the MAC makes over or round the long lines. Then every oval takes
    the place, size, length and direction of the pixels it got, and so on, ``rounds`` times. ``walls``
    (:func:`notch_walls`) are borders: what lies behind one, seen from the MAC, is ``beyond`` further away."""
    import cv2
    from scipy import ndimage as ndi
    from skimage.graph import MCP_Geometric

    ids = [int(k) for k in ids]
    f = max(int(round(0.34 / px)), 1)  # a ~0.34 µm grid is fine enough
    h = px * f
    small, mac = area[::f, ::f], macs[::f, ::f]
    ids = [k for k in ids if (mac == k).any()]
    if not ids or not small.any():
        return np.zeros(area.shape, np.int32)
    lo, hi = np.percentile(lines[area], [80, 99])
    wall = ndi.maximum_filter(np.clip((lines - lo) / max(hi - lo, 1e-9), 0, 1), f)[::f, ::f]
    cost = np.where(small, 1 + 12 * wall, 60.0)
    yy, xx = np.nonzero(small)
    at = np.c_[xx, yy] * h
    detour = np.array([(MCP_Geometric(cost).find_costs(np.argwhere(mac == k).tolist())[0] * h
                        - ndi.distance_transform_edt(mac != k) * h)[small] for k in ids])
    home = np.array([np.argwhere(mac == k).mean(0)[::-1] * h for k in ids])
    behind = np.zeros((len(ids), len(at)))
    for start, end in walls:
        start, step = start * px, (end - start) * px
        length = max(float(np.hypot(*step)), 1e-9)
        step = step / length
        side = np.array([-step[1], step[0]])
        beside = ((at - start) @ step >= -6) & ((at - start) @ step <= length)
        for i in range(len(ids)):
            behind[i] = np.maximum(behind[i], beyond * (beside & (((at - start) @ side) * np.sign((home[i] - start) @ side) < 0)))
    middle, share = home.copy(), len(at) * h * h / len(ids)
    size = np.full(len(ids), share)
    shape = np.array([np.eye(2) * share / np.pi] * len(ids))
    for _ in range(rounds):
        far = []
        for i, k in enumerate(ids):
            d = at - middle[i]
            e = np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(shape[i]), d))
            e += barrier * np.minimum(detour[i] / np.sqrt(size[i] / np.pi), 4) + behind[i]
            e[mac[small] == k] = -1  # its own MAC is always its
            far.append(e)
        owner = np.argmin(far, 0)
        for i in range(len(ids)):
            mine = at[owner == i]
            if len(mine) < 20:
                continue
            size[i] = np.clip(0.6 * len(mine) * h * h + 0.4 * share, 0.5 * share, 1.7 * share)
            w, v = np.linalg.eigh(np.cov(mine.T))
            aspect = min(np.sqrt(w[1] / max(w[0], 1e-9)), max_aspect)
            short = np.sqrt(size[i] / np.pi / aspect)
            shape[i] = v @ np.diag([short**2, (short * aspect) ** 2]) @ v.T
            middle[i] = 0.7 * mine.mean(0) + 0.3 * home[i]
    got = np.full(small.shape, -1)
    got[small] = owner
    H, W = area.shape
    soft = [cv2.resize(cv2.GaussianBlur((got == i).astype(np.float32), (0, 0), 1.0 / h), (got.shape[1] * f, got.shape[0] * f))
            [:H, :W] for i in range(len(ids))]  # smooth borders
    labels = np.where(area, np.array(ids)[np.argmax(soft, 0)], 0).astype(np.int32)
    return _one_piece(labels, ids, macs)


def _opened(mask: np.ndarray, r_px: float) -> np.ndarray:
    """Thin bits off; the image border does not count as an edge."""
    from scipy import ndimage as ndi

    box = _box(mask)
    if box is None:
        return np.zeros_like(mask)
    out, mask = np.zeros_like(mask), mask[box]
    n = int(np.ceil(r_px)) + 2
    core = ndi.distance_transform_edt(np.pad(mask, n, mode="edge")) > r_px
    if not core.any():
        return out
    out[box] = (ndi.distance_transform_edt(~core) <= r_px)[n:-n, n:-n] & mask
    return out


def _ellipse(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ellipse with the mask's moments: middle (x, y) and the matrix that gives 1 on its rim."""
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()]), np.linalg.inv(np.cov(np.stack([x, y])) * 4 + np.eye(2) * 0.1)


def _reach(shape, middle, inv) -> np.ndarray:
    y, x = np.mgrid[:shape[0], :shape[1]]
    x, y = x - middle[0], y - middle[1]
    return np.sqrt(inv[0, 0] * x * x + 2 * inv[0, 1] * x * y + inv[1, 1] * y * y)


def oval_part(cell: np.ndarray, mac: np.ndarray, px: float) -> np.ndarray:
    """The one oval of ``cell`` that holds its MAC: cut at necks (a watershed on the distance to the outline), spikes
    and corners off, and nothing further than ``OVAL`` times the ellipse that fits it."""
    from scipy import ndimage as ndi
    from skimage import measure, morphology, segmentation

    part = cell
    if mac.any():
        d = ndi.distance_transform_edt(np.pad(cell, 1, mode="edge"))[1:-1, 1:-1] * px
        d = ndi.gaussian_filter(d, 1.0 / px).astype(np.float32)
        pieces = segmentation.watershed(-d, measure.label(morphology.h_maxima(d, NECK_UM)), mask=cell)
        n = np.bincount(pieces[mac & cell], minlength=2)
        n[0] = 0
        part = pieces == n.argmax() if n.any() else cell
    part = _opened(part, SPIKE_UM / px)
    pieces, n = ndi.label(part)
    if not n:
        return cell
    size = np.bincount(pieces[mac & part] if (mac & part).any() else pieces[part], minlength=n + 1)
    part = pieces == size.argmax()
    for _ in range(4):
        inside = part & (_reach(part.shape, *_ellipse(part)) <= OVAL)
        if inside.sum() == part.sum():
            break
        part = inside
    n = int(5 / px)
    soft = _blur(np.pad(part | (mac & cell), n, mode="edge").astype(np.float32), 1.2, px)[n:-n, n:-n] > 0.5
    return ndi.binary_fill_holes(soft)


def beyond_dark_line(cell: np.ndarray, mac: np.ndarray, others: np.ndarray, dark: np.ndarray, px: float) -> np.ndarray:
    """Compact corners of ``cell`` (bool) cut off by a dark DIC line and lying against another cell: an empty corner
    between cells, or the tail of a cell that lies under this one."""
    import cv2
    from scipy import ndimage as ndi
    from skimage import measure

    off = np.zeros_like(cell)
    angle = np.arange(ANGLES) * 2 * np.pi / ANGLES
    way = np.stack([np.cos(angle), np.sin(angle)], 1)
    (cx, cy), inv = _ellipse(cell)
    r = np.arange(1.5, 1.5 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(inv))[-1]) * px + 2, STEP_UM)

    def polar(a):
        x, y = ((c + np.outer(way[:, i], r) / px).astype(np.float32) for i, c in enumerate((cx, cy)))
        return cv2.remap(a.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    inside = polar(cell) > 0.5
    start = np.array([r[np.nonzero(v)[0].max()] if v.any() else 5.0 for v in inside])[:, None]
    oval = (px / np.sqrt(np.einsum("ij,jk,ik->i", way, inv, way)))[:, None]
    cost = 0.1 * np.minimum(np.abs(r - start), 4) + 0.1 * np.abs(r - oval)
    cost = cost - np.minimum(ndi.maximum_filter1d(polar(dark), 3, axis=1), 3)
    cost[(r > start + 0.4) | (r < start - 9)] = 20
    cost[np.maximum.accumulate((polar(mac) > 0.3)[:, ::-1], 1)[:, ::-1]] = 20  # its MAC stays inside
    line = ndi.gaussian_filter1d(r[_closed_path(cost, 4, 0.25)], 1.6, mode="wrap") / px
    inner = np.zeros(cell.shape, np.uint8)
    cv2.fillPoly(inner, [np.round((np.array([cx, cy]) + line[:, None] * way) * 16).astype(np.int32)], 1, shift=4)
    inner = (inner > 0) & cell
    black = ndi.maximum_filter(dark, 3)
    level, near = max(float(black[cell].mean()), 1e-9), ndi.distance_transform_edt(~others) * px <= 0.9
    for p in measure.regionprops(measure.label(_opened(cell & ~inner, 0.9 / px))):
        if p.area * px**2 < TAIL_UM2 or p.solidity < 0.72:
            continue
        q = np.zeros_like(cell)
        q[tuple(p.coords.T)] = True
        around = ndi.binary_dilation(q, iterations=3)
        line_dark, rim = float(black[around & inner].mean()) / level if (around & inner).any() else 0.0, around & ~cell
        if (line_dark >= (1.8 if p.solidity >= 0.8 else 2.3) and rim.any() and near[rim].mean() >= 0.3
                and 2 * ndi.distance_transform_edt(q).max() * px >= 3.5):
            off |= q
    return off


def cut_by_border(cell: np.ndarray, mac: np.ndarray, dark: np.ndarray, px: float) -> np.ndarray:
    """The piece of ``cell`` (bool) that belongs to another cell cut by the image border: beyond the darkest line round
    the MAC, if what is left is a whole oval off the border."""
    import cv2
    from scipy import ndimage as ndi
    from skimage import measure

    none = np.zeros_like(cell)
    if not mac.any() or _touches(mac):
        return none
    angle = np.arange(ANGLES) * 2 * np.pi / ANGLES
    cy, cx = _middle(mac)
    r = np.arange(1.5, 60, STEP_UM)
    x, y = ((c + np.outer(f(angle), r) / px).astype(np.float32) for c, f in ((cx, np.cos), (cy, np.sin)))

    def polar(a):
        return cv2.remap(a.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    start = np.array([r[np.nonzero(v)[0].max()] if v.any() else 5.0 for v in polar(cell) > 0.5])[:, None]
    cost = 0.03 * np.abs(r - start) - np.minimum(ndi.maximum_filter1d(polar(dark), 3, axis=1), 3)
    cost[(r > start + 0.4) | (r < 4)] = 20
    cost[np.maximum.accumulate((polar(mac) > 0.3)[:, ::-1], 1)[:, ::-1]] = 20
    line = ndi.gaussian_filter1d(r[_closed_path(cost)], 1.6, mode="wrap") / px
    inner = np.zeros(cell.shape, np.uint8)
    cv2.fillPoly(inner, [np.round(np.stack([cx + line * np.cos(angle), cy + line * np.sin(angle)], 1) * 16).astype(np.int32)], 1, shift=4)
    inner = (inner > 0) & cell
    black = ndi.maximum_filter(dark, 3)
    for p in measure.regionprops(measure.label(_opened(cell & ~inner, 0.9 / px))):
        q = none.copy()
        q[tuple(p.coords.T)] = True
        rim, left = ndi.binary_dilation(q, iterations=3) & inner, cell & ~q
        left = _opened(left, SPIKE_UM / px)
        if (p.area * px**2 >= TAIL_UM2 and _touches(q) and not _touches(left) and left.sum() > 0.5 * cell.sum() and rim.any()
                and p.solidity >= 0.5
                and black[rim].mean() >= 2.4 * black[cell].mean() > 0
                and measure.regionprops(left.astype(np.uint8))[0].solidity >= 0.95):
            return cell & ~left
    return none


def _touches(m: np.ndarray) -> bool:
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def ovals(labels: np.ndarray, macs: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Every cell of ``labels`` a clean oval (:func:`oval_part`) up to the dark line (:func:`beyond_dark_line`).

    What is cut off goes to the cell beside it if that one becomes a better oval, becomes a cell of its own if it is cut
    by the image border, and else belongs to no cell. ``macs`` has each MAC under its cell's number."""
    from scipy import ndimage as ndi
    from skimage import measure

    out, depth, cut = np.zeros_like(labels), np.full(labels.shape, np.inf), np.zeros(labels.shape, bool)
    boxes = ndi.find_objects(labels)
    ids = [k for k, sl in enumerate(boxes, start=1) if sl is not None]
    for k in ids:
        sl = _around(boxes[k - 1], labels.shape, 3 / px)
        cell, mac = labels[sl] == k, macs[sl] == k
        part = oval_part(cell, mac, px)
        far = _reach(part.shape, *_ellipse(part))
        mine = part & (far < depth[sl])
        out[sl][mine], depth[sl][mine] = k, far[mine]
        cut[sl] |= cell & ~part
        if _touches(out == k):
            off = cut_by_border(out == k, macs == k, pic.dark, px)
            out[off] = 0
            cut |= off
    pieces = measure.label(_opened(cut & (out == 0), 1.6 / px))
    new = max(ids, default=0)
    H, W = labels.shape
    for p in measure.regionprops(pieces):
        if p.area * px**2 < TAIL_UM2:
            continue
        sl = _around(p.slice, labels.shape, 30 / px)
        q = pieces[sl] == p.label
        rim = ndi.binary_dilation(q, iterations=4) & ~q
        best = (0.0, 0)
        for k in np.unique(out[sl][rim]):
            if k and (out[sl][rim] == k).mean() >= 0.3:
                whole = _blur((q | (out[sl] == k)).astype(np.float32), 1.0, px) > 0.5
                now, then = (measure.regionprops(a.astype(np.uint8))[0].solidity for a in (out[sl] == k, whole))
                if then >= max(0.955, now - 0.01):
                    best = max(best, (then, int(k)))
        y0, x0, y1, x1 = p.bbox
        if y0 == 0 or x0 == 0 or y1 == H or x1 == W:
            if p.area * px**2 >= 3 * TAIL_UM2:
                new += 1
                out[sl][q] = new
        elif best[1]:
            whole = _blur((q | (out[sl] == best[1])).astype(np.float32), 1.0, px) > 0.5
            out[sl][whole & (out[sl] == 0)] = best[1]
    done = out.copy()
    for k in ids:
        if boxes[k - 1] is None or not (out == k).any():
            continue
        sl = _around(ndi.find_objects((out == k).astype(np.uint8))[0], labels.shape, 3 / px)
        off = beyond_dark_line(out[sl] == k, macs[sl] == k, (out[sl] > 0) & (out[sl] != k), pic.dark[sl], px)
        if off.any():
            n = int(5 / px)
            left = (out[sl] == k) & ~off
            left = _blur(np.pad(left, n, mode="edge").astype(np.float32), 0.8, px)[n:-n, n:-n] > 0.5
            done[sl][(out[sl] == k) & ~left & (macs[sl] != k)] = 0
    done = _one_piece(done, [int(k) for k in np.unique(done) if k], macs)
    return own_tips(done, pic, px)


def grain(plane: np.ndarray, px: float, um: float = 0.9) -> np.ndarray:
    """How grainy the DIC is round each pixel (signal): the spread of its finest detail. Cells are full of granules,
    empty slide has only camera noise, about a tenth of it."""
    fine = _blur(plane, 0.2, px) - _blur(plane, 0.9, px)
    return np.sqrt(np.maximum(_blur(fine * fine, um, px), 0))


def _empty_grain(g: np.ndarray, labels: np.ndarray, pic: Pictures, px: float) -> float | None:
    """The grain of the empty slide (noise): the median well away from cells, or None if there is too little of it."""
    from scipy import ndimage as ndi

    far = (ndi.distance_transform_edt(labels == 0) * px > 8) & ~pic.texture.astype(bool)
    return float(np.median(g[far])) if far.sum() * px**2 > 100 else None


def grainy_cells(labels: np.ndarray, macs: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Draw a cell squeezed in between others whole, when it is clearly grainier (``GRAIN``) than each of them: then its
    grain shows where it ends better than the lines do. What its old outline held of its neighbours goes to no cell,
    or, at the image border, becomes a cell of its own."""
    from scipy import ndimage as ndi
    from skimage import measure

    g = grain(pic.plane, px)
    level, room = {}, ndi.distance_transform_edt(macs == 0) * px  # just round the MAC, surely this cell
    for k in np.unique(macs):
        ring = (labels == k) & (room > 0) & (room < 4)
        if k and ring.any():
            level[int(k)] = float(np.median(g[ring]))
    out = labels.copy()
    for k, mine in level.items():
        cell = labels == k
        near = _near(cell, 2, px, touching=False) & ~cell
        beside = max((level[int(j)] for j in np.unique(labels[near]) if int(j) in level), default=None)
        if beside is None or mine < GRAIN * beside:
            continue
        area = _opened(_blur((g > np.sqrt(mine * beside)).astype(np.float32), 0.8, px) > 0.5, 1.5 / px) | (macs == k)
        parts, _ = ndi.label(area)
        area = ndi.binary_fill_holes(parts == np.bincount(parts[macs == k]).argmax())
        n = int(6 / px)
        area = _blur(np.pad(area, n, mode="edge").astype(np.float32), 1.5, px)[n:-n, n:-n] > 0.4
        area &= (macs == 0) | (macs == k)
        shape = measure.regionprops(area.astype(np.uint8))
        if not shape or shape[0].solidity < TIP_SOLIDITY or (area & ~cell).sum() * px**2 < GRAIN_GAIN_UM2:
            continue
        out[cell] = 0
        out[area] = k
        rest = measure.label(_opened(cell & ~area, 1.6 / px))
        for p in measure.regionprops(rest):
            if _touches(rest == p.label) and p.area * px**2 >= 3 * TAIL_UM2:
                out[rest == p.label] = out.max() + 1
    return _one_piece(out, [int(k) for k in np.unique(out) if k], macs)


def without_gaps(labels: np.ndarray, macs: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Take empty slide out of the outlines: DIC nearer to the noise than to the cell's own grain, open to the outside.
    A smooth spot within a cell (a vacuole) stays, selections have no holes."""
    from scipy import ndimage as ndi

    g = grain(pic.plane, px, 0.45)
    noise = _empty_grain(g, labels, pic, px)
    if noise is None:
        return labels
    out = labels.copy()
    n = int(np.ceil(1 / px))
    for k, box in enumerate(ndi.find_objects(labels), start=1):
        if box is None:
            continue
        sl = _around(box, labels.shape, 3 * n)
        cell, mac = labels[sl] == k, macs[sl] == k
        deep = cell & (ndi.distance_transform_edt(cell) * px > 2)
        if not deep.any():
            continue
        flat = cell & (g[sl] < np.sqrt(np.median(g[sl][deep]) * noise))
        if mac.any():
            flat &= ndi.distance_transform_edt(~mac) * px > 1
        parts, m = ndi.label(_opened(flat, 1 / px))
        rim = ndi.binary_dilation(~cell, iterations=n)
        gap = np.zeros_like(cell)
        for j in range(1, m + 1):
            q = parts == j
            if q.sum() * px**2 >= EMPTY_UM2 and (q & rim).any():
                gap |= q
        if gap.any():
            left = _opened(cell & ~ndi.binary_dilation(gap, iterations=max(n // 3, 1)), 1.5 / px)
            left = (_blur(left.astype(np.float32), 0.8, px) > 0.5) | mac
            out[sl][cell & ~left] = 0
    return _one_piece(out, [int(k) for k in np.unique(out) if k], macs)


def own_tips(labels: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Give a cell back its own end: a leftover piece of cell with no dark line between it and the cell, if the two
    together are still an oval."""
    from skimage import measure

    out, black = labels.copy(), _black(pic)
    for piece, beside in _leftover(labels, pic, px, TIP_CORE_UM2, at_border=True):
        best = (TIP_DARK, 0)
        for k in beside:
            cell = out == k
            both = _blur((piece | cell).astype(np.float32), 1.0, px) > 0.5
            line = _line(piece, cell, black, px)
            if line < best[0] and measure.regionprops(both.astype(np.uint8))[0].solidity >= TIP_SOLIDITY:
                best = (line, k)
        if best[1]:
            both = _blur((piece | (out == best[1])).astype(np.float32), 1.0, px) > 0.5
            out[both & (out == 0)] = best[1]
    return out


def _around(box, shape, pad: float):
    return tuple(slice(max(s.start - int(pad), 0), min(s.stop + int(pad), n)) for s, n in zip(box, shape))


def tails(labels: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Bits of cell in the DIC that no outline holds, against one or more cells: most are the tail of a cell lying under
    another. A label image. Touching one does not make a cell stacked (:func:`stacked`)."""
    out = np.zeros(labels.shape, np.int32)
    for i, (piece, _) in enumerate(_leftover(labels, pic, px, TAIL_CORE_UM2), start=1):
        out[piece] = i
    return out


def _leftover(labels: np.ndarray, pic: Pictures, px: float, core_um2: float,
              at_border: bool = False) -> list[tuple[np.ndarray, list[int]]]:
    """Pieces of cell in the DIC outside every outline, each with the cells beside it: not the corner between cells or
    their cilia, but big in the middle (``core_um2``) and textured like the cells there. ``at_border``: also pieces that reach the image border."""
    from skimage import measure

    fine = _blur(pic.plane, 0.2, px) - _blur(pic.plane, 0.8, px)
    pieces = measure.label(_opened((_blur(pic.texture.astype(np.float32), 0.5, px) > 0.5) & (labels == 0), 1.3 / px))
    H, W = labels.shape
    found = []
    for p in measure.regionprops(pieces):
        y0, x0, y1, x1 = p.bbox
        inside = y0 > 0 and x0 > 0 and y1 < H and x1 < W
        if not (TAIL_UM2 <= p.area * px**2 <= TAIL_MAX_UM2 and (inside or at_border)):
            continue
        piece = pieces == p.label
        beside = _beside(piece, labels, px)
        core = _depth(piece) * px > 0.9
        if not beside or core.sum() * px**2 < core_um2:
            continue
        if fine[core].std() >= 0.7 * min(fine[_depth(labels == k) * px > 1.5].std() for k in beside):
            found.append((piece, beside))
    return found


def _beside(piece: np.ndarray, labels: np.ndarray, px: float) -> list[int]:
    """The cells that hold at least 15% of the rim of ``piece``."""
    from scipy import ndimage as ndi

    n = int(np.ceil(1.5 / px))
    sl = _around(ndi.find_objects(piece.astype(np.uint8))[0], labels.shape, 2 * n)
    near = ndi.distance_transform_edt(~piece[sl]) <= n
    share = np.bincount(labels[sl][near & ~piece[sl]]) / max((near & ~piece[sl]).sum(), 1)
    return [int(k) for k in np.nonzero(share >= 0.15)[0] if k]


def stacked(labels: np.ndarray, dic, dapi, px: float, macs: np.ndarray | None = None) -> set[int]:
    """The cells that lie on or under another cell, as far as a tail or a MAC against another cell shows it. ``macs``:
    the macronuclei as a label image (any numbers)."""
    pic = pictures(dic, dapi, px)
    t = tails(labels, pic, px)
    black = _black(pic)
    found = {k for i in np.unique(t) if i for k in _missing_part(t == i, labels, pic, px, black)}
    return found | (overlapping(labels, macs, px) if macs is not None else set())


def _missing_part(piece: np.ndarray, labels: np.ndarray, pic: Pictures, px: float, black: np.ndarray | None = None) -> list[int]:
    """The cell a leftover ``piece`` (bool) most likely belongs to: the one beside it with the weakest dark line towards
    it, unless that is a clear border too. The other cells beside it are complete and only touch it."""
    black = _black(pic) if black is None else black
    lines = {k: _line(piece, labels == k, black, px) for k in _beside(piece, labels, px)}
    k = min(lines, key=lines.get, default=0)
    return [k] if k and lines[k] < TOUCHING_DARK else []


def _black(pic: Pictures) -> np.ndarray:
    """``pic.dark`` with every line a pixel wider on both sides."""
    from scipy import ndimage as ndi

    return ndi.maximum_filter(pic.dark, 3)


def _line(piece: np.ndarray, cell: np.ndarray, black: np.ndarray, px: float) -> float:
    """How dark the DIC (:func:`_black`) is between ``piece`` and ``cell`` (bool), against the cell's own mean."""
    seam = _near(piece, 1.6, px, touching=False) & _near(cell, 1.6, px, touching=False)
    return float(black[seam].mean() / max(black[cell].mean(), 1e-9)) if seam.any() else np.inf


def overlapping(labels: np.ndarray, macs: np.ndarray, px: float) -> set[int]:
    """Pairs of cells with the MAC of one right at their border. A MAC lies well inside its cell, so the border drawn
    there cuts through cells that overlap."""
    from scipy import ndimage as ndi

    found, n = set(), int(np.ceil(MAC_BORDER_UM / px))
    for i, box in enumerate(ndi.find_objects(macs), start=1):
        if box is None:
            continue
        sl = _around(box, labels.shape, n + 2)
        mac = macs[sl] == i
        counts = np.bincount(labels[sl][mac], minlength=1)
        counts[0] = 0
        cell = int(counts.argmax())
        near = ndi.distance_transform_edt(~(mac & (labels[sl] == cell))) * px <= MAC_BORDER_UM
        others = np.unique(labels[sl][near & (labels[sl] > 0) & (labels[sl] != cell)])
        if cell and len(others):
            found |= {cell, *map(int, others)}
    return found


def whole_cells(labels: np.ndarray, macs: np.ndarray, dic, dapi, px: float) -> np.ndarray:
    """The outlines of :func:`ebmn.cells.find_cells` moved to the DIC edge (see the module). ``macs``: the
    macronuclei as a label image (any numbers). Returns cells 1..n."""
    from scipy import ndimage as ndi
    from skimage.segmentation import relabel_sequential

    labels = np.asarray(labels).astype(np.int32)
    if not labels.any():
        return labels
    pic = pictures(dic, dapi, px)
    own = np.zeros_like(labels)  # each MAC under the number of the cell it was the seed of
    for m, sl in enumerate(ndi.find_objects(macs), start=1):
        if sl is None:
            continue
        me = macs[sl] == m
        n = np.bincount(labels[sl][me])
        n[0] = 0
        if n.any():
            own[sl][me] = int(n.argmax())
    out = snap(labels, own, pic, px)
    share = crowding(out, px)
    crowded = [k for k in np.unique(labels) if k and share.get(int(k), 1.0) > CROWDED]
    if crowded:  # a cell pressed against them belongs to the crowd too: its border with them has no edge either
        by_crowd = ndi.distance_transform_edt(~np.isin(out, crowded)) * px <= 1
        crowded += [int(k) for k in np.unique(out[by_crowd]) if k and k not in crowded and share[int(k)] > CROWDED_BESIDE]
        clear = np.where(np.isin(out, crowded), 0, out)
        ids = [k for k in crowded if (own == k).any()]
        was = np.isin(labels, crowded)
        group = np.zeros_like(labels)
        if ids:
            area = cell_material(pic.texture, px) & (ndi.distance_transform_edt(~was) * px <= 6)
            if clear.any():  # not onto the rim of a cell beside the crowd
                area &= was | (ndi.distance_transform_edt(clear == 0) * px > 1)
            area = (area | np.isin(own, ids)) & (clear == 0)
            pieces, _ = ndi.label(area)
            lines = long_lines(pic.plane, px)
            for p in np.unique(pieces[np.isin(own, ids) & (pieces > 0)]):  # each group by itself
                here = pieces == p
                got = soft_ovals(here, np.where(here, own, 0), [k for k in ids if (here & (own == k)).any()], lines, px,
                                 walls=notch_walls(here, own, pic.dark, px))
                group = np.where((group == 0) & (got > 0), got, group)
        for k in crowded:  # no MAC, or nothing to share: the outline it had
            if not (group == k).any():
                group[(labels == k) & (group == 0)] = k
        out = np.where(clear > 0, clear, group)
        out = _one_piece(out, [int(k) for k in np.unique(out) if k])
    out = ovals(out, np.where(out == own, own, 0), pic, px)
    out = grainy_cells(out, np.where(out == own, own, 0), pic, px)
    out = without_gaps(out, np.where(out == own, own, 0), pic, px)
    return relabel_sequential(out)[0].astype(np.int32)
