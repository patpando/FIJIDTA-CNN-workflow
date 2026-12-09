"""PSF model and Richardson-Lucy deconvolution."""

import numpy as np
import pytest

from ebmn import psf as P
from ebmn import stack


def test_widefield_psf_shape_and_width():
    p = P.widefield_psf(0.05, 0.1, na=1.3, immersion_index=1.515, emission_um=0.461)
    assert p.sum() == pytest.approx(1.0, abs=1e-5)
    c = [s // 2 for s in p.shape]
    assert np.unravel_index(p.argmax(), p.shape) == tuple(c)
    fwhm = lambda v, dx: (v > v.max() / 2).sum() * dx  # noqa: E731
    lat, ax = fwhm(p[c[0], c[1]], 0.05), fwhm(p[:, c[1], c[2]], 0.1)
    assert 0.12 < lat < 0.3           # ~0.51 lambda / NA = 0.18 um
    assert 0.4 < ax < 1.2             # 0.88 lambda / (n - sqrt(n^2 - NA^2)) = 0.55 um
    assert ax / lat > 2.5


def test_richardson_lucy_sharpens_and_keeps_intensity():
    from scipy.signal import fftconvolve

    p = P.widefield_psf(0.17, 1.0, na=1.3)
    truth = np.zeros((15, 60, 60), np.float32)
    truth[7, 30, 26] = truth[7, 30, 34] = 5000
    img = fftconvolve(truth, p, mode="same") + 100
    out = P.richardson_lucy(img, p, 30)
    assert out.shape == img.shape and out.dtype == np.float32
    assert out.sum() == pytest.approx(img.sum(), rel=0.01)
    assert out.max() > 3 * img.max()
    line = out[7, 30, 20:40]
    assert line[6] > 5 * line[10] and line[14] > 5 * line[10]  # the two points are resolved


def test_settings_check_and_parse():
    with pytest.raises(ValueError, match="NA"):
        P.PSFSettings().check()
    with pytest.raises(ValueError, match="immersion"):
        P.PSFSettings(na=1.3, immersion_index=1.0).check()
    s = P.PSFSettings.from_dict({"na": 0.95, "immersion": "air", "iterations": 5, "unknown": 1})
    assert s.immersion_index == 1.0 and s.iterations == 5


def test_deconvolved_copy_keeps_other_channels_and_marks(marked_stack, tmp_path):
    ps = P.PSFSettings(na=1.3, iterations=3)
    decon, psf = P.deconvolve_dapi(marked_stack, 2, ps)
    assert decon.shape == (5, 64, 80) and psf.shape[0] <= 9
    out = P.write_stack_with_dapi(marked_stack, tmp_path / "d.tif", decon, 2, stack.read_marks(marked_stack))
    assert np.array_equal(stack.read_dapi(out, 1), stack.read_dapi(marked_stack, 1))
    assert len(stack.read_marks(out)) == 2
    assert stack.stack_info(out).pixel_um == pytest.approx(0.17)


def test_bead_psf(tmp_path):
    import tifffile

    bead = np.full((9, 41, 41), 100, np.uint16)
    bead[4, 20, 21] = 3000
    bead[3, 20, 21] = bead[5, 20, 21] = 1000
    tifffile.imwrite(tmp_path / "bead.tif", bead)
    p = P.psf_from_beads(tmp_path / "bead.tif", half_xy=5)
    assert p.shape == (9, 11, 11) and p.sum() == pytest.approx(1.0)
    assert np.unravel_index(p.argmax(), p.shape) == (4, 5, 5)


def test_confocal_psf_is_tighter_in_z():
    w = P.widefield_psf(0.05, 0.1, na=1.4)
    c = P.confocal_psf(0.05, 0.1, na=1.4)
    z = lambda p: (p[:, p.shape[1] // 2, p.shape[2] // 2] > p.max() / 2).sum()  # noqa: E731
    assert c.shape == w.shape and c.sum() == pytest.approx(1.0, abs=1e-5)
    assert z(c) < z(w)
    ps = P.PSFSettings(na=1.4, model="confocal")
    assert P.make_psf(ps, 0.1, 0.3, 30).shape[0] > 1
    with pytest.raises(ValueError, match="widefield or confocal"):
        P.PSFSettings(na=1.4, model="lightsheet").check()
