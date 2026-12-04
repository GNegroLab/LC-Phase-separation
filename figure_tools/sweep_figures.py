"""Build structure-factor and domain-size figures from sweep snapshots."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from plot_L1_kphi_variance import cluster_sizes
from plot_phi_grid import grid_labels, plt, read_fields
from radial_structure_factor import (
    composition_power, peak_metrics, pixel_metrics, radial_profile, raw_radial_profile,
    strongest_radial_peak,
)


SERIES_COLOURS = ("#2863aa", "#cd591a", "#14816a", "#873f85")
SERIES_STYLES = ("-", "--", "-.", ":")
NEARLY_UNIFORM_VARIANCE = 1e-4
FOURIER_ROW = .005
FOURIER_LIMIT = 8.5 / 64


def gaussian(f, background, amplitude, centre, sigma):
    return background + amplitude * np.exp(-.5 * ((f - centre) / sigma)**2)


def fit_peak_width(profile, peak):
    """Fit the unsmoothed shell means near the peak selected on the smoothed curve."""
    result = dict(fit_status=peak["radial_peak_status"], fitted_frequency=np.nan,
                  frequency_hwhm=np.nan, fit_r2=np.nan, fit_shells=0,
                  wavelength=peak["wavelength"], wavelength_low=np.nan, wavelength_high=np.nan)
    if peak["radial_peak_status"] != "resolved":
        return result

    f, raw, _, _ = profile
    i = int(np.searchsorted(f, peak["radial_frequency"]))
    spacing = f[1] - f[0]
    window = slice(max(0, i - 3), i + 4)
    x, y = f[window], raw[window]
    if len(x) < 5 or i + 1 >= len(f):
        return dict(result, fit_status="too_few_shells")
    # Fit in bin units so bounds and starting widths are comparable across box sizes.
    x = (x - f[i]) / spacing
    scale = y.max()
    y = y / scale
    base = y.min()
    lower = (0, 0, -.5, .5)
    upper = (1, 2, .5, 3)
    try:
        values, _ = curve_fit(gaussian, x, y, p0=(base, 1 - base, 0, 1),
                              bounds=(lower, upper), maxfev=2000)
    except (ValueError, RuntimeError):
        return dict(result, fit_status="fit_failed", fit_shells=len(x))
    residual = np.sum((y - gaussian(x, *values))**2)
    total = np.sum((y - y.mean())**2)
    r2 = 1 - residual / total if total > 0 else 0
    _, _, offset, sigma = values
    centre = f[i] + offset * spacing
    hwhm = np.sqrt(2 * np.log(2)) * sigma * spacing
    result.update(fit_r2=r2, fit_shells=len(x))
    if r2 < .7 or abs(offset) >= .499 or not .501 < sigma < 2.999:
        return dict(result, fit_status="poor_or_unresolved_fit")
    if centre - hwhm < f[window][0] or centre + hwhm > f[window][-1]:
        return dict(result, fit_status="half_width_outside_window")
    return dict(result, fit_status="fitted", fitted_frequency=centre, frequency_hwhm=hwhm,
                wavelength=1 / centre, wavelength_low=1 / (centre + hwhm),
                wavelength_high=1 / (centre - hwhm))


def measure(paths, *, raw_spectrum=False):
    maps, profiles, rows, radial_rows = {}, {}, [], []
    for (l1, kphi), path in paths.items():
        phi = read_fields(path, "phi")["phi"]
        variance = float(phi.var())
        uniform = variance < NEARLY_UNIFORM_VARIANCE
        power = composition_power(phi)
        maps[l1, kphi] = np.fft.fftshift(power[0])
        if raw_spectrum:
            profile = raw_radial_profile(phi, power=power)
            metrics = strongest_radial_peak(profile, nearly_uniform=uniform)
            radial_rows.append(dict(L1=l1, k_phi=kphi, frequency=0., S_radial=0.,
                                    mode_count=1, is_peak=False))
            radial_rows.extend(dict(L1=l1, k_phi=kphi, frequency=f, S_radial=s,
                                    mode_count=n, is_peak=f == metrics["radial_frequency"])
                               for f, s, n in zip(*profile))
        else:
            profile = radial_profile(phi, power=power)
            peak = peak_metrics(profile)
            width = fit_peak_width(profile, peak)
            metrics = dict(radial_frequency=peak["radial_frequency"], S_peak=peak["S_peak"],
                           radial_peak_status=peak["radial_peak_status"],
                           binned_wavelength=peak["wavelength"], **width,
                           spectral_half_spacing=width["wavelength"]/2)
            radial_rows.extend(dict(L1=l1, k_phi=kphi, frequency=f, S_radial=s,
                                    S_smoothed=smoothed, mode_count=n)
                               for f, s, smoothed, n in zip(*profile))
        profiles[l1, kphi] = profile
        pixel = pixel_metrics(power)
        low = cluster_sizes(phi < 1)
        high = cluster_sizes(phi >= 1)
        mean_low_area = sum(low) / len(low) if low else np.nan
        hist, bins = np.histogram(phi, bins=200, range=(0, 2))
        smooth = gaussian_filter1d(hist.astype(float), 1, mode="nearest")
        modes, _ = find_peaks(smooth, prominence=.04 * smooth.max(), distance=15)
        rows.append(dict(L1=l1, k_phi=kphi, mean_phi=float(phi.mean()), variance_phi=variance,
            clusters=len(low), largest_cluster=max(low, default=0), **{
                key: pixel[key] for key in ("frequency_x", "frequency_y", "pixel_wavelength")},
            **metrics, nearly_uniform=uniform,
            mean_low_area=mean_low_area,
            area_equivalent_diameter=2 * np.sqrt(mean_low_area / np.pi),
            largest_low_fraction=max(low, default=0) / max(sum(low), 1),
            high_clusters=len(high), largest_high_fraction=max(high, default=0) / max(sum(high), 1),
            low_clusters_ge4=sum(s >= 4 for s in low),
            histogram_modes=";".join(f"{(bins[m] + bins[m+1]) / 2:.3f}" for m in modes),
            phi_min=phi.min(), phi_max=phi.max()))
    return maps, profiles, rows, radial_rows


def spectrum_map(ax, power, limit, vmax):
    ny, nx = power.shape
    fx = np.fft.fftshift(np.fft.fftfreq(nx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny))
    # Extend the periodic spectrum by one bin to show both Nyquist edges.
    periodic = np.pad(power, ((0, 1), (0, 1)), mode="wrap")
    extent = (fx[0] - .5/nx, fx[-1] + 1.5/nx, fy[0] - .5/ny, fy[-1] + 1.5/ny)
    im = ax.imshow(np.log1p(periodic) / np.log(10), origin="lower", extent=extent,
                   vmin=0, vmax=vmax, cmap="magma", interpolation="nearest")
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
    ax.tick_params(length=2, pad=2, labelsize=10)
    return im


def fourier_grid(xs, ys, maps):
    fig, axes = plt.subplots(len(ys), len(xs), figsize=(9, 10.7),
                             layout="constrained", squeeze=False)
    vmax = np.log10(1 + max(s.max() for s in maps.values()))
    for row, kphi in enumerate(ys):
        for col, l1 in enumerate(xs):
            ax = axes[row, col]
            im = spectrum_map(ax, maps[l1, kphi], .5, vmax)
            ax.set_xticks([-.4, 0, .4])
            ax.set_yticks([-.4, 0, .4])
            ax.tick_params(labelbottom=row == len(ys)-1, labelleft=col == 0)
    grid_labels(axes, xs, ys)
    fig.supxlabel(r"$f_x$ (cycles per cell)", fontsize=13)
    fig.supylabel(r"$f_y$ (cycles per cell)", fontsize=13)
    fig.colorbar(im, ax=axes, label=r"$log_{10}(1+S)$", shrink=.65)
    return fig


def fourier_row(xs, maps, profiles, rows):
    fig = plt.figure(figsize=(10.8, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, len(xs), height_ratios=(1, 1.06))
    top = [fig.add_subplot(grid[0, i]) for i in range(len(xs))]
    bottom = fig.add_subplot(grid[1, :])
    row = {r["L1"]: r for r in rows if r["k_phi"] == FOURIER_ROW}
    vmax = np.log10(1 + max(maps[l1, FOURIER_ROW].max() for l1 in xs))
    for i, (ax, l1, colour) in enumerate(zip(top, xs, SERIES_COLOURS)):
        label = rf"$L_1={l1:g}$"
        im = spectrum_map(ax, maps[l1, FOURIER_ROW], FOURIER_LIMIT, vmax)
        ax.set_title(label, color=colour, fontsize=12)
        ax.set(xlabel=r"$f_x$", xticks=[-.125, 0, .125], yticks=[-.125, 0, .125])
        ax.tick_params(labelleft=i == 0)
        f, radial_mean, _ = profiles[l1, FOURIER_ROW]
        p = row[l1]
        bottom.plot(np.r_[0., f], np.r_[0., radial_mean], "-", color=colour, linewidth=1.8, label=label)
        if p["radial_frequency"] is not None:
            bottom.plot(p["radial_frequency"], p["S_peak"], "o", color=colour, ms=6, zorder=3)
    top[0].set_title("(a)", loc="left", weight="bold", fontsize=12)
    top[0].set_ylabel(r"$f_y$")
    fig.colorbar(im, ax=top, label=r"$\log_{10}(1+S)$", shrink=.9)
    bottom.set_title("(b)", loc="left", weight="bold")
    bottom.set(xlim=(0, FOURIER_LIMIT), ylim=(0, None),
               xlabel=r"Radial frequency, $f_r$ (cycles per cell)", ylabel=r"$S_r(f_r)$")
    bottom.legend(frameon=False, ncol=2)
    return fig


def metrics_lines(xs, rows, *, domain_sizes=False):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.25), layout="constrained",
                               sharey=domain_sizes)
    ks = sorted({r["k_phi"] for r in rows})
    left_metric = "spectral_half_spacing" if domain_sizes else "wavelength"
    right_metric = "area_equivalent_diameter" if domain_sizes else "clusters"
    for l1, colour, line in zip(xs, SERIES_COLOURS, SERIES_STYLES):
        series = sorted((r for r in rows if r["L1"] == l1), key=lambda r: r["k_phi"])
        k = np.array([r["k_phi"] for r in series])
        uniform = np.array([r["nearly_uniform"] for r in series])
        wave = np.array([r[left_metric] for r in series], dtype=float)
        right = np.array([r[right_metric] for r in series], dtype=float)
        wave[uniform] = np.nan
        right[uniform] = np.nan
        a.plot(k, wave, ls=line, marker="o" if domain_sizes else None, color=colour,
               lw=1.45, ms=5, label=rf"$L_1={l1:g}$")
        if not domain_sizes:
            box = np.array([r["radial_peak_status"] == "box_mode" for r in series]) & ~uniform
            fitted = np.array([r["fit_status"] == "fitted" for r in series]) & ~uniform
            plain = np.isfinite(wave) & ~box
            a.plot(k[plain], wave[plain], "o", color=colour, ms=5)
            a.plot(k[box], wave[box], "s", color=colour, ms=6, mfc="white")
            low = np.array([r["wavelength_low"] for r in series])
            high = np.array([r["wavelength_high"] for r in series])
            a.errorbar(k[fitted], wave[fitted], yerr=(wave[fitted]-low[fitted],
                                                    high[fitted]-wave[fitted]),
                       fmt="none", color=colour, capsize=3, elinewidth=1)
        b.plot(k, right, marker="o", ls=line, color=colour, lw=1.45, ms=5)
    for ax, letter in zip((a, b), "ab"):
        ax.set_title(f"({letter})", loc="left", weight="bold")
        ax.set(xlabel=r"$k_\phi$ ($10^{-3}$ lattice units)", xticks=ks,
               xticklabels=[f"{k*1e3:g}" for k in ks])
    a.set_ylim(bottom=0)
    if domain_sizes:
        a.set_ylabel(r"Spectral half-spacing, $\lambda/2$ (cells)")
        b.set_ylabel(r"Estimated diameter, $d$ (cells)")
        b.tick_params(labelleft=True)
    else:
        a.set_ylabel(r"Spectral wavelength, $\lambda$ (cells)")
        b.set(ylabel=r"Cluster count ($\phi<1$)", yscale="log")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=11)
    return fig
