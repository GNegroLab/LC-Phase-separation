"""Radial averages and peak estimates for composition structure factors."""
from functools import lru_cache

import numpy as np

SIGMA_BINS = .75
MIN_PROMINENCE = .15
MIN_BACKGROUND_RATIO = 2.
MIN_PEAK_FRACTION = .5


@lru_cache(maxsize=8)
def _shells(shape, bins_per_mode):
    """Centred radial bins inside the axial Nyquist radius."""
    width = 1 / (bins_per_mode * max(shape))
    axes = np.ogrid[tuple(slice(0, n) for n in shape)]
    radius = np.sqrt(sum(np.fft.fftfreq(n)[axis]**2 for n, axis in zip(shape, axes)))
    keep = (radius > 0) & (radius <= .5)
    index = np.floor(radius[keep]/width + .5).astype(np.intp)
    counts = np.bincount(index, minlength=bins_per_mode*max(shape)//2+1)
    centres = width*np.arange(1, counts.size)
    return keep, index, counts[1:], centres


def _shell_means(phi, power, bins_per_mode):
    phi = np.asarray(phi, dtype=float)
    if power is None:
        power = composition_power(phi)
    keep, index, counts, frequency = _shells(phi.shape, bins_per_mode)
    sums = np.bincount(index, weights=power[keep], minlength=counts.size+1)[1:]
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return frequency, mean, counts


def raw_radial_profile(phi, *, power=None):
    """Mean power per mode in occupied bins of width 1/(2*max(phi.shape))."""
    frequency, mean, counts = _shell_means(phi, power, bins_per_mode=2)
    occupied = counts > 0
    return frequency[occupied], mean[occupied], counts[occupied]


def strongest_radial_peak(profile, *, nearly_uniform=False):
    """Use the centre of the occupied positive-frequency bin with most power per mode."""
    frequency, mean, _ = profile
    if nearly_uniform or not mean.size or mean.max() <= 0:
        return dict(radial_frequency=None, S_peak=None, wavelength=None,
                    spectral_half_spacing=None,
                    radial_peak_status="nearly_uniform" if nearly_uniform else "undefined")
    i = int(np.argmax(mean))
    f_peak = float(frequency[i])
    return dict(radial_frequency=f_peak, S_peak=float(mean[i]), wavelength=1/f_peak,
                spectral_half_spacing=1/(2*f_peak), radial_peak_status="strongest_bin")


def radial_profile(phi, *, power=None):
    """Return bin centres (cycles/cell), mean power, smoothed power and counts."""
    frequency, mean, counts = _shell_means(phi, power, bins_per_mode=1)
    occupied = counts > 0
    offsets = np.arange(-3, 4)
    kernel = np.exp(-.5*(offsets/SIGMA_BINS)**2)
    # Normalise over occupied bins, excluding DC and values beyond the edges.
    def smooth(x):
        return np.convolve(np.pad(x, (3, 3)), kernel, mode="valid")
    weights = smooth(occupied.astype(float))
    smoothed = np.divide(smooth(mean), weights, out=np.zeros_like(mean), where=weights>0)
    return frequency[occupied], mean[occupied], smoothed[occupied], counts[occupied]


def peak_metrics(profile):
    """Pick a prominent radial peak. The first bin may represent a box mode."""
    frequency, raw, smooth, _ = profile
    empty = dict(S_peak=float("nan"), q_peak=float("nan"),
                 radial_frequency=float("nan"), wavelength=float("nan"),
                 radial_peak_status="no_resolved_peak")
    if len(smooth) < 2 or np.max(raw) <= np.finfo(float).tiny:
        return empty
    background = np.median(raw)
    limits = max(MIN_BACKGROUND_RATIO*background, MIN_PEAK_FRACTION*np.max(smooth))
    for i in np.argsort(-smooth[:-1], kind="stable"):
        height = smooth[i]
        if height < limits:
            break
        if height <= smooth[i+1] or (i and height < smooth[i-1]):
            continue
        # Compare with the trough on each side before any taller peak.
        right = smooth[i+1:]
        higher = np.flatnonzero(right > height)
        right_min = np.min(right[:higher[0]] if higher.size else right)
        base = right_min
        if i:
            left = smooth[:i][::-1]
            higher = np.flatnonzero(left > height)
            left_min = np.min(left[:higher[0]] if higher.size else left)
            base = max(base, left_min)
        if height-base < MIN_PROMINENCE*height:
            continue
        f = float(frequency[i])
        return dict(S_peak=float(height), q_peak=2*np.pi*f, radial_frequency=f,
                    wavelength=1/f, radial_peak_status="box_mode" if i == 0 else "resolved")
    return empty


def pixel_metrics(power):
    """Brightest-pixel diagnostics for annotating 2D maps."""
    peak = np.unravel_index(np.argmax(power), power.shape)
    f = tuple(float(np.fft.fftfreq(n)[i]) for n, i in zip(power.shape, peak))
    radius = np.linalg.norm(f)
    return dict(peak_index_x=int(peak[-1]), peak_index_y=int(peak[-2]),
                frequency_x=f[-1], frequency_y=f[-2],
                pixel_wavelength=1/radius if radius else float("nan"))


def composition_power(phi):
    power = np.abs(np.fft.fftn(phi-phi.mean()))**2 / phi.size
    power.flat[0] = 0
    return power
