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
    c = np.concatenate([cost] * 3)  # three rounds, the middle one is closed
    steps = range(-max_step, max_step + 1)
    total, back = c[0].copy(), []
    for row in c[1:]:
        options = np.full((len(steps), m), 1e9)
        for i, s in enumerate(steps):
            options[i, max(s, 0):m + min(s, 0)] = total[max(-s, 0):m - max(s, 0)] + bend * abs(s)
        k = options.argmin(0)
        back.append(k)
        total = options[k, np.arange(m)] + row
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
        return cv2.remap(img.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=outside)

    def ahead_behind(a, um):  # the same picture ``um`` further in and further out
        k = int(um / STEP_UM)
        p = np.pad(a, ((0, 0), (k, k)), mode="edge")
        return p[:, :-2 * k], p[:, 2 * k:]

    floor = float(pic.dapi.min())
    cy, cx = ndi.center_of_mass(cell)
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
        cy, cx = ndi.center_of_mass(out)
    return out


def _one_piece(labels: np.ndarray, ids, macs: np.ndarray | None = None) -> np.ndarray:
    """Every cell one filled piece: the one with its MAC, else the biggest."""
    from scipy import ndimage as ndi

    out = np.zeros_like(labels)
    for k in ids:
        piece, n = ndi.label(labels == k)
        if not n:
            continue
        size = np.bincount(piece.ravel(), minlength=n + 1)[1:]
        if macs is not None:
            on_mac = np.bincount(piece[macs == k], minlength=n + 1)[1:]
            size = on_mac if on_mac.any() else size
        whole = ndi.binary_fill_holes(piece == 1 + int(size.argmax()))
        out[whole & (out == 0)] = k
    return out


def snap(labels: np.ndarray, macs: np.ndarray, pic: Pictures, px: float) -> np.ndarray:
    """Every cell of ``labels`` moved to its edge. ``macs`` has each MAC under its cell's number. Where two new
    outlines overlap, a pixel goes to the cell it lies deeper in."""
    from scipy import ndimage as ndi

    ids = [int(k) for k in np.unique(labels) if k]
    out, depth = np.zeros_like(labels), np.zeros(labels.shape)
    for k in ids:
        new = _snap_one(labels == k, (labels > 0) & (labels != k), (macs > 0) & (macs != k), pic, px)
        d = ndi.distance_transform_edt(new)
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
    return relabel_sequential(out)[0].astype(np.int32)
