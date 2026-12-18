"""ImageJ's auto threshold methods (ebmn.autothreshold) against ImageJ 1.54f itself.

The expected values were measured with ij.jar 1.54f: ``open(box); setAutoThreshold(method + " dark");
getThreshold(lower, upper)`` on the made-up boxes below. (Also checked on 81 boxes from real Lee lab
stacks, 1,053 of 1,053 values equal; those images are not in git.)"""

import numpy as np
import pytest

from ebmn import autothreshold as at
from ebmn import ijport as ij

METHODS = ["Default", "IJ_IsoData", "Huang", "Intermodes", "IsoData", "Li", "MaxEntropy", "Mean", "Minimum",
           "Moments", "Otsu", "Triangle", "Yen"]
IMAGEJ = {
    0: [782, 782, 599, 1000, 808, 417, 260, 181, 1653, 869, 835, 216, 260],
    1: [529, 529, 309, 962, 552, 355, 408, 226, 1500, 704, 567, 233, 408],
    2: [652, 652, 331, 812, 659, 431, 705, 365, 1360, 745, 659, 265, 572],
    3: [789, 789, 385, 896, 797, 451, 277, 236, 1317, 921, 814, 277, 368],
    4: [775, 775, 417, 920, 791, 493, 699, 349, 1522, 874, 791, 326, 562],
    5: [1063, 1063, 457, 1042, 1063, 619, 793, 457, 1637, 1193, 1063, 327, 684],
    6: [693, 693, 448, 885, 705, 472, 536, 344, 1456, 751, 705, 344, 431],
    7: [617, 617, 458, 649, 621, 454, 409, 336, 934, 667, 653, 359, 386],
    8: [679, 679, 415, 942, 690, 490, 673, 392, 1521, 736, 690, 392, 484],
    9: [583, 583, 451, 630, 587, 462, 473, 359, 865, 612, 583, 377, 441],
    10: [587, 587, 429, 948, 609, 468, 446, 372, 1191, 700, 609, 406, 446],
    11: [797, 797, 548, 912, 804, 575, 581, 447, 1330, 898, 811, 453, 581],
}


def made_up_box(seed: int) -> np.ndarray:
    """A 50x50 16-bit 'EB box': noise plus 1-3 Gaussian spots (made-up data)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:50, :50]
    img = rng.normal(150 + 20 * seed, 12, (50, 50))
    for _ in range(1 + seed % 3):
        cx, cy = rng.uniform(10, 40, 2)
        a = rng.uniform(300, 2500)
        s = rng.uniform(1.5, 5)
        img += a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    return np.clip(img, 0, 4000).astype(np.uint16)


@pytest.mark.parametrize("seed", sorted(IMAGEJ))
def test_matches_imagej(seed):
    img = made_up_box(seed)
    got = [ij.jround(at.threshold_16bit(img, m)) for m in METHODS]
    assert got == IMAGEJ[seed]


def test_bilevel_and_flat():
    h = [0] * 256
    h[10], h[200] = 5, 7
    assert at.get_threshold("Otsu", h) == 199  # two values: the lower one, as ImageJ
    flat = np.full((10, 10), 300, np.uint16)
    assert at.threshold_16bit(flat, "Otsu") == 300


def test_unknown_method():
    with pytest.raises(ValueError):
        at.get_threshold("Nope", [1] * 256)
