"""ImageJ's automatic threshold methods, ported from ImageJ 1.54f (``ij.process.AutoThresholder``).

FIJIDTAcc's own threshold is DTA (``DerivativeThresh``). The macro also carries a commented-out
parameter sweep that swaps DTA for ``setAutoThreshold(method + " dark no-reset")`` (``threshSweep``).
:func:`threshold_16bit` does what that call does on a 16-bit EB box, so ``ebmn tune`` can compare DTA
with ImageJ's methods the way that sweep did:

1. the box is scaled to 8 bits over its own min-max (``convertToByte(true)``);
2. the method picks a bin ``t`` of the 256-bin histogram (``AutoThresholder.getThreshold``);
3. with a dark background the lower threshold is bin ``t + 1``, scaled back to 16 bits
   (``scaleAndSetThreshold``); the upper one is 65535.

Each method follows the Java line by line, including integer casts, so the bins match ImageJ.
``tests/test_autothreshold.py`` holds bins measured with ImageJ 1.54f (``ij.jar``).
"""

from __future__ import annotations

import math

import numpy as np

METHODS = ("Default", "IJ_IsoData", "Huang", "Intermodes", "IsoData", "Li", "MaxEntropy", "Mean", "Minimum",
           "Moments", "Otsu", "Triangle", "Yen")

_EPS = 2.220446049250313e-16


def _jint(v: float) -> int:
    """Java ``(int)`` of a double: towards zero, NaN -> 0, clamped to the int range."""
    if math.isnan(v):
        return 0
    if v >= 2147483647:
        return 2147483647
    if v <= -2147483648:
        return -2147483648
    return int(v)


def _jround(v: float) -> int:
    """Java ``Math.round`` (half up)."""
    return _jint(math.floor(v + 0.5)) if math.isfinite(v) else _jint(v)


def _div(a: float, b: float) -> float:
    """Java double division (no exception on 0)."""
    if b == 0:
        if a == 0 or math.isnan(a):
            return float("nan")
        return math.copysign(float("inf"), a) * (1 if math.copysign(1, b) > 0 else -1)
    return a / b


def _log(v: float) -> float:
    if math.isnan(v) or v < 0:
        return float("nan")
    if v == 0:
        return float("-inf")
    return math.log(v)


# ------------------------------------------------------------------------------------ methods
def _bilevel(h: list[int]) -> int:
    nz = [i for i, c in enumerate(h) if c > 0]
    if len(nz) > 2:
        return -1
    return nz[1] - 1 if len(nz) == 2 else -1


def _ij_isodata(data: list[int]) -> int:
    data = list(data)
    max_value = len(data) - 1
    data[0] = 0
    data[max_value] = 0
    mn = 0
    while data[mn] == 0 and mn < max_value:
        mn += 1
    mx = max_value
    while data[mx] == 0 and mx > 0:
        mx -= 1
    if mn >= mx:
        return len(data) // 2
    moving = mn
    while True:
        s1 = sum(float(i) * data[i] for i in range(mn, moving + 1))
        s2 = float(sum(data[mn:moving + 1]))
        s3 = sum(float(i) * data[i] for i in range(moving + 1, mx + 1))
        s4 = float(sum(data[moving + 1:mx + 1]))
        result = (_div(s1, s2) + _div(s3, s4)) / 2.0
        moving += 1
        if not ((moving + 1) <= result and moving < mx - 1):
            break
    return _jround(result)


def _default(data: list[int]) -> int:
    data2 = list(data)
    mode, max_count = 0, 0
    for i, c in enumerate(data2):
        if c > max_count:
            max_count, mode = c, i
    max_count2 = 0
    for i, c in enumerate(data2):
        if c > max_count2 and i != mode:
            max_count2 = c
    if max_count > max_count2 * 2 and max_count2 != 0:
        data2[mode] = int(max_count2 * 1.5)
    return _ij_isodata(data2)


def _huang(data: list[int]) -> int:
    first = 0
    for ih in range(256):
        if data[ih] != 0:
            first = ih
            break
    last = 255
    for ih in range(255, first - 1, -1):
        if data[ih] != 0:
            last = ih
            break
    term = _div(1.0, float(last - first))
    mu0 = [0.0] * 256
    sp = npix = 0.0
    for ih in range(first, 256):
        sp += float(ih) * data[ih]
        npix += data[ih]
        mu0[ih] = _div(sp, npix)
    mu1 = [0.0] * 256
    sp = npix = 0.0
    for ih in range(last, 0, -1):
        sp += float(ih) * data[ih]
        npix += data[ih]
        mu1[ih - 1] = _div(sp, npix)
    threshold, min_ent = -1, float("inf")

    def fuzz(ih, mu):
        mx = 1.0 / (1.0 + term * abs(ih - mu))
        if mx < 1e-06 or mx > 0.999999 or math.isnan(mx):
            return 0.0
        return data[ih] * (-mx * math.log(mx) - (1.0 - mx) * math.log(1.0 - mx))

    for it in range(256):
        ent = 0.0
        for ih in range(0, it + 1):
            ent += fuzz(ih, mu0[it])
        for ih in range(it + 1, 256):
            ent += fuzz(ih, mu1[it])
        if ent < min_ent:
            min_ent, threshold = ent, it
    return threshold


def _bimodal(y: list[float]) -> bool:
    modes = 0
    for k in range(1, len(y) - 1):
        if y[k - 1] < y[k] and y[k + 1] < y[k]:
            modes += 1
            if modes > 2:
                return False
    return modes == 2


def _intermodes(data: list[int]) -> int:
    maxbin = minbin = -1
    for i, c in enumerate(data):
        if c > 0:
            maxbin = i
    for i in range(len(data) - 1, -1, -1):
        if data[i] > 0:
            minbin = i
    length = maxbin - minbin + 1
    hist = [float(data[i]) for i in range(minbin, maxbin + 1)]
    it = 0
    while not _bimodal(hist):
        previous, current, nxt = 0.0, 0.0, hist[0]
        for i in range(length - 1):
            previous, current, nxt = current, nxt, hist[i + 1]
            hist[i] = (previous + current + nxt) / 3
        hist[length - 1] = (current + nxt) / 3
        it += 1
        if it > 10000:
            return -1
    tt = 0
    for i in range(1, length - 1):
        if hist[i - 1] < hist[i] and hist[i + 1] < hist[i]:
            tt += i
    return math.floor(tt / 2.0) + minbin


def _isodata(data: list[int]) -> int:
    g = 0
    for i in range(1, 256):
        if data[i] > 0:
            g = i + 1
            break
    while True:
        totl = sum(data[:g])
        lsum = sum(data[i] * i for i in range(g))  # Java int arithmetic, then l /= totl (int division)
        toth = float(sum(data[g + 1:256]))
        h = sum(float(data[i]) * i for i in range(g + 1, 256))
        if totl > 0 and toth > 0:
            lval = lsum // totl
            h /= toth
            if g == _jround((lval + h) / 2.0):
                break
        g += 1
        if g > 254:
            return -1
    return g


def _li(data: list[int]) -> int:
    num_pixels = float(sum(data))
    mean = sum(float(ih) * data[ih] for ih in range(1, 256)) / num_pixels
    new_thresh = mean
    while True:
        old_thresh = new_thresh
        threshold = _jint(old_thresh + 0.5)
        sb = sum(float(ih) * data[ih] for ih in range(0, min(threshold, 255) + 1)) if threshold >= 0 else 0.0
        nb = float(sum(data[0:min(threshold, 255) + 1])) if threshold >= 0 else 0.0
        mb = 0.0 if nb == 0 else sb / nb
        lo = max(threshold + 1, 0)
        so = sum(float(ih) * data[ih] for ih in range(lo, 256))
        no = float(sum(data[lo:256]))
        mo = 0.0 if no == 0 else so / no
        temp = _div(mb - mo, _log(mb) - _log(mo))
        new_thresh = float(_jint(temp - 0.5)) if temp < -_EPS else float(_jint(temp + 0.5))
        if not abs(new_thresh - old_thresh) > 0.5:
            break
    return threshold


def _max_entropy(data: list[int]) -> int:
    total = float(sum(data))
    norm = [c / total for c in data]
    p1 = [0.0] * 256
    p2 = [0.0] * 256
    p1[0] = norm[0]
    p2[0] = 1.0 - p1[0]
    for ih in range(1, 256):
        p1[ih] = p1[ih - 1] + norm[ih]
        p2[ih] = 1.0 - p1[ih]
    first = 0
    for ih in range(256):
        if not abs(p1[ih]) < _EPS:
            first = ih
            break
    last = 255
    for ih in range(255, first - 1, -1):
        if not abs(p2[ih]) < _EPS:
            last = ih
            break
    threshold, max_ent = -1, 4.9e-324  # Double.MIN_VALUE
    for it in range(first, last + 1):
        eb = 0.0
        for ih in range(0, it + 1):
            if data[ih] != 0:
                q = _div(norm[ih], p1[it])
                eb -= q * _log(q)
        eo = 0.0
        for ih in range(it + 1, 256):
            if data[ih] != 0:
                q = _div(norm[ih], p2[it])
                eo -= q * _log(q)
        tot = eb + eo
        if max_ent < tot:
            max_ent, threshold = tot, it
    return threshold


def _mean(data: list[int]) -> int:
    tot = float(sum(data))
    s = sum(float(i) * data[i] for i in range(256))
    return math.floor(s / tot)


def _minimum(data: list[int]) -> int:
    ih = [float(c) for c in data]
    it = 0
    while not _bimodal(ih):
        t = [0.0] * 256
        for i in range(1, 255):
            t[i] = (ih[i - 1] + ih[i] + ih[i + 1]) / 3
        t[0] = (ih[0] + ih[1]) / 3
        t[255] = (ih[254] + ih[255]) / 3
        ih = t
        it += 1
        if it > 10000:
            return -1
    for i in range(1, 255):
        if ih[i - 1] > ih[i] and ih[i + 1] >= ih[i]:
            return i
    return -1


def _moments(data: list[int]) -> int:
    total = float(sum(data))
    histo = [c / total for c in data]
    m0, m1, m2, m3 = 1.0, 0.0, 0.0, 0.0
    for i in range(256):
        di = float(i)
        m1 += di * histo[i]
        m2 += di * di * histo[i]
        m3 += di * di * di * histo[i]
    cd = m0 * m2 - m1 * m1
    c0 = _div(-m2 * m2 + m1 * m3, cd)
    c1 = _div(m0 * -m3 + m2 * m1, cd)
    disc = c1 * c1 - 4.0 * c0
    root = math.sqrt(disc) if disc >= 0 else float("nan")
    z0 = 0.5 * (-c1 - root)
    z1 = 0.5 * (-c1 + root)
    p0 = _div(z1 - m1, z1 - z0)
    s = 0.0
    for i in range(256):
        s += histo[i]
        if s > p0:
            return i
    return -1


def _otsu(data: list[int]) -> int:
    S = N = 0.0
    for k in range(256):
        S += float(k) * data[k]
        N += data[k]
    Sk = 0.0
    N1 = float(data[0])
    bcv_max = 0.0
    k_star = 0
    for k in range(1, 255):
        Sk += float(k) * data[k]
        N1 += data[k]
        denom = N1 * (N - N1)
        if denom != 0:
            num = (N1 / N) * S - Sk
            bcv = (num * num) / denom
        else:
            bcv = 0.0
        if bcv >= bcv_max:
            bcv_max, k_star = bcv, k
    return k_star


def _triangle(data: list[int]) -> int:
    data = list(data)
    mn = 0
    for i in range(256):
        if data[i] > 0:
            mn = i
            break
    if mn > 0:
        mn -= 1
    mn2 = 0
    for i in range(255, 0, -1):
        if data[i] > 0:
            mn2 = i
            break
    if mn2 < 255:
        mn2 += 1
    mx, dmax = 0, 0
    for i in range(256):
        if data[i] > dmax:
            mx, dmax = i, data[i]
    inverted = False
    if (mx - mn) < (mn2 - mx):
        inverted = True
        data.reverse()
        mn = 255 - mn2
        mx = 255 - mx
    if mn == mx:
        return mn
    nx = float(data[mx])
    ny = float(mn - mx)
    d = math.sqrt(nx * nx + ny * ny)
    nx /= d
    ny /= d
    d = nx * mn + ny * data[mn]
    split, split_d = mn, 0.0
    for i in range(mn + 1, mx + 1):
        nd = nx * i + ny * data[i] - d
        if nd > split_d:
            split, split_d = i, nd
    split -= 1
    return 255 - split if inverted else split


def _yen(data: list[int]) -> int:
    total = float(sum(data))
    norm = [c / total for c in data]
    p1 = [0.0] * 256
    p1sq = [0.0] * 256
    p2sq = [0.0] * 256
    p1[0] = norm[0]
    for ih in range(1, 256):
        p1[ih] = p1[ih - 1] + norm[ih]
    p1sq[0] = norm[0] * norm[0]
    for ih in range(1, 256):
        p1sq[ih] = p1sq[ih - 1] + norm[ih] * norm[ih]
    for ih in range(254, -1, -1):
        p2sq[ih] = p2sq[ih + 1] + norm[ih + 1] * norm[ih + 1]
    threshold, max_crit = -1, 4.9e-324
    for it in range(256):
        a = p1sq[it] * p2sq[it]
        b = p1[it] * (1.0 - p1[it])
        crit = -1.0 * (math.log(a) if a > 0.0 else 0.0) + 2 * (math.log(b) if b > 0.0 else 0.0)
        if crit > max_crit:
            max_crit, threshold = crit, it
    return threshold


_FN = {"Default": _default, "IJ_IsoData": _ij_isodata, "Huang": _huang, "Intermodes": _intermodes,
       "IsoData": _isodata, "Li": _li, "MaxEntropy": _max_entropy, "Mean": _mean, "Minimum": _minimum,
       "Moments": _moments, "Otsu": _otsu, "Triangle": _triangle, "Yen": _yen}


def get_threshold(method: str, histogram) -> int:
    """``AutoThresholder.getThreshold(method, histogram)`` on a 256-bin histogram."""
    h = [int(c) for c in histogram]
    if len(h) != 256:
        raise ValueError("histogram must have 256 bins")
    if method not in _FN:
        raise ValueError(f"unknown threshold method {method!r}; choose from {', '.join(METHODS)}")
    t = _bilevel(h)
    if t >= 0:
        return t
    t = _FN[method](h)
    return 0 if t == -1 else int(t)


def to_byte(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """``convertToByte(true)`` of a 16-bit image over its own min-max. Returns (bytes, min, max)."""
    v = np.asarray(img).astype(np.int64)
    lo, hi = float(v.min()), float(v.max())
    scale = 256.0 / (hi - lo + 1)
    b = np.floor(np.clip(v - lo, 0, None) * scale + 0.5).astype(np.int64)
    return np.minimum(b, 255), lo, hi


def threshold_16bit(img: np.ndarray, method: str) -> float:
    """``setAutoThreshold(method + " dark")`` on a 16-bit image: the lower threshold (upper is 65535)."""
    b, lo, hi = to_byte(img)
    if hi <= lo:
        return lo
    t = get_threshold(method, np.bincount(b.ravel(), minlength=256))
    lower = min(t + 1, 255)
    return lo + (lower / 255.0) * (hi - lo)
