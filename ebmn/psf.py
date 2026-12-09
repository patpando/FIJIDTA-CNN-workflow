"""Point spread function (PSF) and deconvolution of the DAPI channel.

A widefield microscope blurs every point into a PSF that is roughly 3x longer in z than wide in
x/y, so EBs look bigger and dimmer than they are, and neighbours run together. Deconvolution
estimates the unblurred image; the app keeps it *next to* the raw data (raw stays the default, so
FIJIDTAcc's published numbers are unchanged) and can run the CNN and FIJIDTAcc on either.

PSF sources:
- **calculated** (:func:`widefield_psf`, :func:`confocal_psf`): scalar model from the objective's
  NA, the immersion refractive index and the emission wavelength (DAPI ~0.461 um), sampled at the
  stack's pixel size and z step. Widefield uses the emission PSF; confocal multiplies excitation and
  emission PSFs (a pinhole of about 1 Airy unit or smaller). Good when no bead images exist.
- **measured** (:func:`psf_from_beads`): a z-stack of one sub-resolution fluorescent bead taken
  with the same objective and settings. Best, because it includes the real aberrations.

Deconvolution is Richardson-Lucy (:func:`richardson_lucy`), done with FFTs on the whole 3D stack.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

IMMERSION = {"air": 1.0, "water": 1.333, "glycerol": 1.47, "silicone": 1.406, "oil": 1.515}


@dataclass
class PSFSettings:
    na: float | None = None          # objective numerical aperture (required for a calculated PSF)
    immersion_index: float = 1.515   # refractive index of the immersion medium (oil 1.515, water 1.333, air 1.0)
    emission_um: float = 0.461       # emission wavelength; DAPI ~461 nm
    model: str = "widefield"         # "widefield" or "confocal"
    excitation_um: float = 0.405     # excitation wavelength (confocal model); DAPI ~405 nm laser
    iterations: int = 20             # Richardson-Lucy iterations
    bead_psf: str | None = None      # optional measured PSF (TIFF z-stack of one bead)

    @classmethod
    def from_dict(cls, d: dict | None) -> "PSFSettings":
        d = dict(d or {})
        if isinstance(d.get("immersion"), str) and "immersion_index" not in d:
            d["immersion_index"] = IMMERSION[d.pop("immersion").lower()]
        d.pop("immersion", None)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def as_dict(self) -> dict:
        return asdict(self)

    def check(self):
        if self.model not in ("widefield", "confocal"):
            raise ValueError(f"PSF model must be widefield or confocal, not {self.model!r}")
        if self.bead_psf:
            return
        if not self.na:
            raise ValueError("Set the objective NA under Image info (or choose a measured bead PSF) before deconvolving.")
        if self.na >= self.immersion_index:
            raise ValueError(f"NA {self.na} must be smaller than the immersion index {self.immersion_index} "
                             "(an NA above 1.0 needs water, glycerol or oil immersion).")


# --------------------------------------------------------------------------- PSF
def widefield_psf(pixel_um: float, z_um: float, na: float, immersion_index: float = 1.515,
                  emission_um: float = 0.461, nz: int | None = None, nxy: int | None = None,
                  oversample: int = 3, n_rho: int = 400) -> np.ndarray:
    """Calculated widefield PSF as a (Z, Y, X) float32 array that sums to 1, centred.

    Scalar model: h(r, z) = |integral_0^1 J0(k NA r rho) exp(i k z sqrt(n^2 - NA^2 rho^2)) rho drho|^2
    with k = 2 pi / lambda. Each x/y pixel is integrated (``oversample`` sub-samples per side),
    because at 40x the PSF is only a few pixels wide.
    """
    from scipy.special import j0

    if not 0 < na < immersion_index:
        raise ValueError("need 0 < NA < immersion index")
    k = 2 * np.pi / emission_um
    axial = 2 * immersion_index * emission_um / na**2           # ~ axial FWHM, um
    lateral = 0.61 * emission_um / na                           # Airy radius, um
    if nz is None:
        nz = 2 * int(np.ceil(4 * axial / z_um)) + 1
    if nxy is None:
        nxy = 2 * int(np.ceil(6 * lateral / pixel_um)) + 1
    nz, nxy = nz | 1, nxy | 1                                    # odd, so the centre is a pixel
    z = (np.arange(nz) - nz // 2) * z_um
    # radial profile on a fine grid, then sampled on the oversampled pixel grid
    sub = (np.arange(nxy * oversample) - (nxy * oversample - 1) / 2) * pixel_um / oversample
    rr = np.hypot(sub[:, None], sub[None, :])
    r = np.linspace(0, rr.max() + pixel_um, 2000)
    rho = (np.arange(n_rho) + 0.5) / n_rho
    w = rho / n_rho
    bessel = j0(k * na * r[:, None] * rho[None, :])               # (r, rho)
    phase = np.exp(1j * k * z[:, None] * np.sqrt(immersion_index**2 - (na * rho[None, :]) ** 2))  # (z, rho)
    prof = np.abs((phase * w[None, :]) @ bessel.T) ** 2         # (z, r)
    psf = np.empty((nz, nxy, nxy), np.float64)
    for i in range(nz):
        fine = np.interp(rr, r, prof[i])
        psf[i] = fine.reshape(nxy, oversample, nxy, oversample).mean(axis=(1, 3))
    return (psf / psf.sum()).astype(np.float32)


def confocal_psf(pixel_um: float, z_um: float, na: float, immersion_index: float = 1.515,
                 emission_um: float = 0.461, excitation_um: float = 0.405, **kw) -> np.ndarray:
    """Calculated point-scanning confocal PSF: excitation PSF x emission PSF (small-pinhole limit).

    A pinhole of about 1 Airy unit gives a PSF between this and the widefield one; a measured
    bead PSF is better when the pinhole is wide open.
    """
    em = widefield_psf(pixel_um, z_um, na, immersion_index, emission_um, **kw)
    ex = widefield_psf(pixel_um, z_um, na, immersion_index, excitation_um, nz=em.shape[0], nxy=em.shape[1],
                       **{k: v for k, v in kw.items() if k not in ("nz", "nxy")})
    psf = em.astype(np.float64) * ex
    return (psf / psf.sum()).astype(np.float32)


def psf_from_beads(path: str | Path, channel: int = 1, half_xy: int = 15, half_z: int | None = None) -> np.ndarray:
    """Measured PSF from a z-stack of one bead: background removed, centred on the bead, sums to 1.

    The bead stack must have the same pixel size and z step as the images it will deconvolve.
    """
    from .stack import read_dapi

    a = read_dapi(path, channel).astype(np.float64)
    a -= np.median(a)
    a = np.clip(a, 0, None)
    z, y, x = np.unravel_index(np.argmax(a), a.shape)
    hz = half_z if half_z is not None else min(z, a.shape[0] - 1 - z)
    a = np.pad(a, ((hz, hz), (half_xy, half_xy), (half_xy, half_xy)))
    crop = a[z:z + 2 * hz + 1, y:y + 2 * half_xy + 1, x:x + 2 * half_xy + 1]
    if crop.sum() <= 0:
        raise ValueError(f"no bead signal found in {path}")
    return (crop / crop.sum()).astype(np.float32)


def make_psf(settings: PSFSettings, pixel_um: float, z_um: float, nz_image: int) -> np.ndarray:
    settings.check()
    if settings.bead_psf:
        return psf_from_beads(settings.bead_psf)
    if settings.model == "confocal":
        psf = confocal_psf(pixel_um, z_um, float(settings.na), settings.immersion_index, settings.emission_um,
                           settings.excitation_um)
    else:
        psf = widefield_psf(pixel_um, z_um, float(settings.na), settings.immersion_index, settings.emission_um)
    if psf.shape[0] > 2 * nz_image - 1:  # no point modelling blur from further away than the stack is deep
        c, h = psf.shape[0] // 2, nz_image - 1
        psf = psf[c - h:c + h + 1]
        psf = psf / psf.sum()
    return psf


# --------------------------------------------------------------------------- deconvolution
def richardson_lucy(image: np.ndarray, psf: np.ndarray, iterations: int = 20, progress=None) -> np.ndarray:
    """3D (or 2D) Richardson-Lucy deconvolution with FFTs. Returns float32, same shape as ``image``.

    The image is edge-padded by at least half the PSF on every side so blur does not wrap around
    the borders. Total intensity is preserved, so the result stays on the camera's scale (peaks get
    brighter, the halo around them dimmer).
    """
    from scipy import fft

    img = np.asarray(image, dtype=np.float32)
    if img.ndim != psf.ndim:
        raise ValueError(f"image is {img.ndim}D but the PSF is {psf.ndim}D")
    shape = [fft.next_fast_len(n + s, real=True) if n > 1 else 1 for n, s in zip(img.shape, psf.shape)]
    before = [(m - n) // 2 for m, n in zip(shape, img.shape)]
    pad = [(b, m - n - b) for b, m, n in zip(before, shape, img.shape)]
    bg = float(np.percentile(img, 1))
    work = np.pad(np.clip(img - bg, 0, None), pad, mode="edge") + 1e-3  # RL assumes a zero background

    kernel = np.zeros(shape, np.float32)
    if img.shape[0] == 1 and psf.shape[0] > 1:
        psf = psf[psf.shape[0] // 2][None]
    kernel[tuple(slice(0, s) for s in psf.shape)] = psf / psf.sum()
    kernel = np.roll(kernel, tuple(-(s // 2) for s in psf.shape), axis=tuple(range(kernel.ndim)))
    otf = fft.rfftn(kernel, workers=-1)

    def filt(a, h):
        return fft.irfftn(fft.rfftn(a, workers=-1) * h, shape, workers=-1)

    est = work.copy()
    for i in range(int(iterations)):
        ratio = work / np.maximum(filt(est, otf), 1e-6)
        est *= np.maximum(filt(ratio, np.conj(otf)), 0)
        if progress is not None:
            progress(i + 1, iterations)
    out = est[tuple(slice(b, b + n) for b, n in zip(before, img.shape))] + bg
    return out.astype(np.float32)


def to_camera_dtype(decon: np.ndarray, dtype) -> np.ndarray:
    """Deconvolved float data back to the camera's integer type (rounded, clipped)."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(decon), info.min, info.max).astype(dtype)
    return decon.astype(dtype)


def deconvolve_dapi(path: str | Path, channel: int, settings: PSFSettings, progress=None):
    """Deconvolve one stack's DAPI channel. Returns (float32 ZYX array, PSF used)."""
    from .stack import read_dapi, stack_info

    info = stack_info(path)
    dapi = read_dapi(path, channel)
    psf = make_psf(settings, info.pixel_um, info.z_um, dapi.shape[0])
    if dapi.shape[0] == 1:
        psf = psf[psf.shape[0] // 2][None]
    return richardson_lucy(dapi, psf, settings.iterations, progress), psf


def write_stack_with_dapi(src: str | Path, dst: str | Path, dapi_zyx: np.ndarray, channel: int,
                          points=None, pixel_um: float | None = None, z_um: float | None = None) -> Path:
    """Copy of ``src`` with its DAPI channel replaced (e.g. by the deconvolved one).

    Other channels, calibration and display settings are unchanged; ``points`` (ebmn points)
    are written as the Fiji point overlay so FIJIDTAcc can measure them.
    """
    import tifffile

    from . import io, overlay
    from .stack import read_stack

    data, info = read_stack(src)
    data = data.copy()
    data[:, channel - 1] = to_camera_dtype(dapi_zyx, data.dtype)
    ij = info["imagej"]
    meta = {k: ij[k] for k in ("spacing", "unit", "mode", "loop", "Info", "Labels", "LUTs") if k in ij}
    meta["axes"] = "ZCYX"
    if points is not None and len(points):
        pts = io.validate_points(points)
        if pts["slice"].isna().any():
            pts = io.fill_brightest_slice(pts, data[:, channel - 1])
        meta["Overlays"] = [overlay.point_roi(r.x, r.y, int(r.slice), channel, data.shape[1], i + 1)
                            for i, r in enumerate(pts.itertuples())]
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = overlay.calibrate(meta, info["resolution"], pixel_um, z_um)
    tifffile.imwrite(dst, data, imagej=True, resolution=res, metadata=meta)
    return dst
