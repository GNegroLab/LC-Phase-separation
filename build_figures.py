"""Build the submitted report's scientific figures from the runs in this archive."""
import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "figure_tools"))

from free_energy import free_energy, read_parameters
from plot_phi_grid import (PHI_CMAP, PHI_NORM, Q_CMAP, Q_NORM, ScalarMappable,
                           composition_grid, draw_plane, grid_runs, plt, read_fields, style)

COLOURS = ["#2447a0", "#018075", "#be521d", "#8d3f86", "#47474e"]
SELECTED_64 = [(.001, .001), (.001, .01), (.004, .004), (.01, .001), (.01, .01)]
SELECTED_256 = [(0, 0), (.01, 0), (0, .02), (.005, .02), (.01, .02)]
FIELD_NAMES = ("phi", "Qxx", "Qxy", "Qxz", "Qyy", "Qyz")
DPI = 300


def read_tabular(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(fig, out, name):
    path = out / f"{name}.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(path, flush=True)


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", weight="bold")


def map_bars(fig, axes):
    fig.colorbar(ScalarMappable(norm=PHI_NORM, cmap=PHI_CMAP), ax=axes,
                 ticks=[0, .5, 1, 1.5, 2], label=r"Composition, $\phi$", shrink=.8)
    fig.colorbar(ScalarMappable(norm=Q_NORM, cmap=Q_CMAP), ax=axes,
                 ticks=[0, .2, .4, .6, .8], label=r"Order, $q$", shrink=.8)


def plane_vtk(ax, path, points=384, length=5, *, projection_exponent=1, max_length=None):
    fields = read_fields(path, "phi", "director", "d_emax")
    draw_plane(ax, fields["phi"][0], fields["director"][0],
               1.5 * fields["d_emax"][0], points, length,
               projection_exponent=projection_exponent, max_length=max_length)


def transfer_figure(root, out):
    cases = ("A", "B")
    refs = {case: np.loadtxt(root / f"reference_{case}.txt", delimiter="\t", skiprows=1)
            for case in cases}
    traces = {}
    for src in cases:
        for dst in cases:
            rows = read_tabular(root / f"{src}_to_{dst}" / "metrics.txt")
            traces[src, dst] = np.array([(int(r["absolute_timestep"]), float(r["F_per_site"]))
                                         for r in rows])
    step = int(refs["A"][-1, 0])
    final = int(traces["A", "A"][-1, 0])
    if (not all(ref[-1, 0] == step for ref in refs.values())
            or not all(trace[0, 0] == step and trace[-1, 0] == final for trace in traces.values())):
        raise ValueError("Expected matched source, transfer and control intervals")

    fig = plt.figure(figsize=(12.1, 6.7), layout="constrained")
    map_group, energy_group = fig.subfigures(1, 2, width_ratios=(1, 1.12), wspace=.06)
    map_group.suptitle("(a)  Final configurations", x=.02, ha="left", weight="bold", fontsize=13)
    maps = map_group.subplots(2, 2)
    snapshot = f"Qtensor.{final-step}.vtk"
    width = read_fields(root / "A_to_A" / snapshot, "phi")["phi"].shape[-1]
    points, length = (300, 4) if width == 64 else (750, 10)
    for ax, (src, dst) in zip(maps.flat, (("A", "A"), ("A", "B"), ("B", "B"), ("B", "A"))):
        plane_vtk(ax, root / f"{src}_to_{dst}" / snapshot, points=points, length=length)
        ax.set_title(f"{src} to {dst}", fontsize=12)
    map_group.colorbar(ScalarMappable(norm=PHI_NORM, cmap=PHI_CMAP), ax=maps[0],
                       ticks=[0, .5, 1, 1.5, 2], label=r"Composition, $\phi$", shrink=.78,
                       location="left", fraction=.05, pad=.03)
    map_group.colorbar(ScalarMappable(norm=Q_NORM, cmap=Q_CMAP), ax=maps[1],
                       ticks=[0, .2, .4, .6, .8], label=r"Order, $q$", shrink=.78,
                       location="left", fraction=.05, pad=.03)

    energy_grid = energy_group.add_gridspec(3, 1, height_ratios=(1, 1, .24))
    energy_axes = [energy_group.add_subplot(energy_grid[i]) for i in range(2)]
    for ax, letter, (src, dst) in zip(energy_axes, "bc", (("A", "B"), ("B", "A"))):
        source_t, source_f = refs[src].T
        ref_t, ref_f = np.vstack((refs[dst], traces[dst, dst][1:])).T
        ax.plot(source_t/1e6, 1e3*source_f, color=".3", label="Original source run")
        ax.plot(ref_t/1e6, 1e3*ref_f, "--", color="#018075", label="Target parameters from a random start")
        for route, colour, ls, label in (
            ((src, dst), "#2447a0", "-", "Changed parameters"),
            ((src, src), "#be521d", "-.", "Source parameters unchanged"),
        ):
            t, energy_values = traces[route].T
            ax.plot(t/1e6, 1e3*energy_values, ls, color=colour, lw=1.7, label=label)
        ax.axvline(step/1e6, color=".40", linestyle="--", linewidth=1)
        ax.set_title(f"({letter})  {src} to {dst}", loc="left", weight="bold", fontsize=13)
        ax.set(ylabel=r"$F/N$ ($10^{-3}$ per cell)")
    energy_axes[0].tick_params(labelbottom=False)
    energy_axes[1].set_xlabel(r"Timestep ($10^6$)")
    handles, labels = energy_axes[0].get_legend_handles_labels()
    legend_ax = energy_group.add_subplot(energy_grid[2])
    legend_ax.set_axis_off()
    legend_ax.legend(handles, labels, loc="center", ncol=2, fontsize=9, frameon=False)
    save(fig, out, "figure_07_transfer")


def interface(root, out):
    import interface_profile as fit

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.22, 1.08]})
    a, b, c = axes
    source = root / "k0.05" / "Qtensor_100000.txt"
    samples = np.loadtxt(source, usecols=(0, 1, 2, 17), ndmin=2)
    samples = samples[samples[:, 2] == 0]
    x, y = samples[:, :2].astype(int).T
    images = np.empty((y.max() + 1, x.max() + 1))
    images[y, x] = samples[:, 3] + 1
    im = a.imshow(images, origin="lower", cmap=PHI_CMAP, norm=PHI_NORM,
                  interpolation="nearest", aspect="equal")
    a.axhline(0, color="#303030", linewidth=.9, linestyle="--")
    a.set(xlabel="x (lattice coordinate)", ylabel="y (lattice coordinate)")
    fig.colorbar(im, ax=a, label=r"$\phi$", ticks=[0, 1, 2], shrink=.72)
    fits = []
    for colour, k in zip(COLOURS, (.0125, .025, .05, .1)):
        folder = root / f"k{k:g}"
        xs, phis = fit.read_profile(folder / "Qtensor_100000.txt")
        left, right = len(xs)//4, 3*len(xs)//4-1
        mask = (xs >= left) & (xs <= right)
        values, cov, rms = fit.fit_tanh(xs[mask], phis[mask], np.sqrt(2*k/.006))
        amplitude, centre, width = values
        sigma = np.sqrt(cov[2, 2])
        b.plot(xs, phis + 1, color=colour, lw=1.2, alpha=.8)
        fx = np.linspace(left, right, 401)
        b.plot(fx, 1+fit.tanh_profile(fx, *values), color=colour, linestyle="--",
               lw=1.6, label=f"{k:g}")
        fits.append(dict(k_phi=k, a=-.006, timestep=100000, xi=width, xi_stderr=sigma,
                         xi_squared=width**2, xi_squared_stderr=2*width*sigma, fit_rms=rms,
                         fit_x_min=left, fit_x_max=right, phi_b=amplitude, x0=centre))
        c.errorbar(k, width**2, yerr=2*width*sigma, fmt="o", color=colour,
                   ecolor=colour, capsize=4, zorder=5)
    b.axvspan(left, right, color="#8591a2", alpha=.10, zorder=0)
    for edge in (left, right):
        b.axvline(edge, color="#697789", linestyle=":", linewidth=.9)
    b.set(xlabel="x (lattice coordinate)", ylabel=r"$\phi(x,y=0)$", yticks=[0, .5, 1, 1.5, 2])
    b.legend(title=r"$k_\phi$", loc="center right", fontsize=9, title_fontsize=10)
    k = np.array([r["k_phi"] for r in fits])
    square = np.array([r["xi_squared"] for r in fits])
    slope = np.dot(k, square)/np.dot(k, k)
    t = np.array([0., .105])
    c.plot(t, 2/.006*t, color="#8a939f", ls="--", label="Theory")
    c.plot(t, slope*t, color="#141c27", lw=1.25, label="Fit through origin")
    c.set(xlabel=r"$k_\phi$ (lattice units)", ylabel=r"$L^2$ (cells$^2$)", xlim=(0, .108), ylim=(0, 37))
    c.set_xticks([0, .025, .05, .075, .1])
    c.legend(loc="upper left", fontsize=9)
    for ax, label in zip(axes, "abc"):
        panel(ax, label)
    save(fig, out, "figure_02_interface")

    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    ax.axhline(0, color="#697789", linestyle="--", linewidth=1)
    for colour, value, residual, result in zip(COLOURS, k, square - slope*k, fits):
        ax.errorbar(value, residual, yerr=result["xi_squared_stderr"], fmt="o",
                    color=colour, capsize=4, zorder=3)
    ax.set(xlabel=r"$k_\phi$ (lattice units)",
           ylabel=r"Residual, $L^2-mk_\phi$ (cells$^2$)")
    ax.set_xticks(k, labels=[f"{value:g}" for value in k])
    save(fig, out, "figure_09_interface_residuals")
    print(f"Interface slope {slope:.6f}; continuum slope {2/.006:.6f}")


def energy(data, out, name, selected, delta_scale, start):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained",
                             gridspec_kw={"width_ratios": [1.28, 1]})
    for colour, (l1, kphi) in zip(COLOURS, selected):
        series = sorted((float(r["timestep"]), float(r["F_per_site"])) for r in data
                        if (float(r["L1"]), float(r["kphi"])) == (l1, kphi))
        t, f = np.array(series).T
        axes[0].plot(t/1e6, 1e3*f, "o-", color=colour, ms=2.7, lw=1.4,
                            label=rf"$L_1={l1:g}$, $k_\phi={kphi:g}$")
        late = t >= start
        axes[1].plot(t[late]/1e6, delta_scale*(f[late]-f[late][0]), "o-", color=colour, ms=4, lw=1.5)
    axes[0].set(ylabel=r"Free energy per cell, $F/N$ ($10^{-3}$)", xlabel=r"Timestep ($10^6$)")
    exponent = -round(np.log10(delta_scale))
    axes[1].set(ylabel=rf"Change per cell, $\Delta F/N$ ($10^{{{exponent}}}$)",
                xlabel=r"Timestep ($10^6$)", xticks=t[late][::2]/1e6)
    axes[0].legend(frameon=False, fontsize=9, loc="best")
    for ax, label in zip(axes, "ab"):
        panel(ax, label)
    save(fig, out, name)


def phase_baseline(root, out):
    phases = ("isotropic", "coexistence", "nematic")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.45), layout="constrained")
    for ax, phase, letter in zip(axes, phases, "abc"):
        folder, = root.glob(f"run_*_{phase}_H_1")
        plane_vtk(ax, folder / "Qtensor.10000.vtk", points=600, length=6,
                  projection_exponent=.5, max_length=2)
        ax.set_title(f"({letter})  {phase.capitalize()}", loc="left")
    map_bars(fig, axes)
    save(fig, out, "figure_01_three_phases")


def anchoring(root, out):
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.45), layout="constrained")
    norm = Normalize(.4, 1.6)
    for ax, suffix, w, letter in zip(axes, ("01_W_-0.03", "03_W_0", "05_W_0.06"),
                                     (-.03, 0, .06), "abc"):
        folder, = root.glob(f"run_{suffix}_seed_24")
        phi = read_fields(folder / "Qtensor.600.vtk", "phi")["phi"][0]
        im = draw_plane(ax, phi)
        im.set_cmap("magma")
        im.set_norm(norm)
        ax.set_title(rf"({letter})  $W={w:g}$", loc="left")
    fig.colorbar(im, ax=axes, label=r"Composition, $\phi$", shrink=.8,
                 ticks=[.4, .8, 1.2, 1.6], extend="both")
    save(fig, out, "figure_13_anchoring")


def energy_history(paths, selected):
    history = []
    for l1, kphi in selected:
        folder = paths[l1, kphi].parent
        params = read_parameters(folder / "parameters.txt")
        steps = range(int(params["stepskip"]), int(params["Nmax"]) + 1, int(params["stepskip"]))
        for step in steps:
            fields = read_fields(folder / f"Qtensor.{step}.vtk", *FIELD_NAMES)
            history.append(dict(L1=l1, kphi=kphi, timestep=step,
                                F_per_site=free_energy(fields, params)["F_per_site"]))
    return history


def refined_figures(results, out):
    import sweep_figures

    xs, ys, paths, _ = grid_runs(results, 3_000_000)
    maps, profiles, metrics, _ = sweep_figures.measure(paths, raw_spectrum=True)
    save(composition_grid(xs, ys, paths, points=300, length=4), out, "figure_03_main_grid")
    sweep_figures.FOURIER_ROW = .004
    spectrum = sweep_figures.fourier_row(xs, maps, profiles, metrics)
    spectrum.suptitle(r"$k_\phi=0.004$", weight="bold")
    save(spectrum, out, "figure_04_fourier")
    save(sweep_figures.metrics_lines(xs, metrics, domain_sizes=True), out, "figure_05_domain_sizes")
    save(sweep_figures.fourier_grid(xs, ys, maps), out, "figure_10_fourier_grid")

    history = energy_history(paths, SELECTED_64)
    ranges = []
    for l1, kphi in SELECTED_64:
        late = [r["F_per_site"] for r in history
                if (r["L1"], r["kphi"]) == (l1, kphi) and r["timestep"] >= 2_750_000]
        ranges.append(max(late) - min(late))
    largest = max(ranges)
    scale = 10. ** -math.floor(math.log10(largest)) if largest else 1e10
    energy(history, out, "figure_06_energy", SELECTED_64, scale, 2_750_000)


def earlier_sweeps(sweep64, sweep256, out):
    for results, step, points, length, name in (
        (sweep64, 3_000_000, 300, 4, "figure_11a_morphology_64"),
        (sweep256, 1_000_000, 750, 10, "figure_11b_morphology_256"),
    ):
        xs, ys, paths, _ = grid_runs(results, step)
        save(composition_grid(xs, ys, paths, points=points, length=length), out, name)
    energy(energy_history(paths, SELECTED_256), out, "figure_11c_energy_256",
           SELECTED_256, 1e6, 750_000)


def coexistence_midplanes(root, out):
    heights = (1, 4, 16, 32)
    fig, axes = plt.subplots(1, len(heights), figsize=(12.3, 3.41),
                             squeeze=False, layout="constrained")
    for ax, h in zip(axes.flat, heights):
        folder, = root.glob(f"run_*_coexistence_H_{h}")
        fields = read_fields(folder / "Qtensor.10000.vtk", "phi", "director", "d_emax")
        z = h // 2
        draw_plane(ax, fields["phi"][z], fields["director"][z],
                   1.5 * fields["d_emax"][z], points=600, length=6,
                   projection_exponent=.5, max_length=2)
        ax.set_title(rf"$H={h}$, $z={z}$")
    fig.colorbar(ScalarMappable(norm=PHI_NORM, cmap=PHI_CMAP), ax=axes,
                 ticks=[0, .5, 1, 1.5, 2], label=r"Composition, $\phi$", shrink=.75)
    fig.colorbar(ScalarMappable(norm=Q_NORM, cmap=Q_CMAP), ax=axes,
                 ticks=[0, .2, .4, .6, .8], label=r"Nematic order, $q$", shrink=.75)
    save(fig, out, "figure_08_coexistence_midplanes")


def anomaly_figures(sweep, out):
    for marker, name in (("a", "results_256_seed_1"), ("b", "results_256_retry1_seed_25")):
        xs, ys, paths, _ = grid_runs(sweep / name, 1_000_000)
        params = read_parameters(next(iter(paths.values())).parent / "parameters.txt")
        seed = int(params["seed"])
        if marker == "b" and seed != 25:
            print(f"{name} records seed {seed}; plotting the archived field.", flush=True)
        fig = composition_grid(xs, ys, paths, points=750, length=10)
        fig.suptitle(f"Recorded seed: {seed}")
        save(fig, out, f"figure_12{marker}_anomaly")


def main():
    global DPI
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--midplanes-only", action="store_true", help="Build only the coexistence midplane figure")
    args = parser.parse_args()
    DPI = args.dpi
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    style()

    november15 = ROOT / "sims-26-11-15"
    slabs = november15 / "slab_phases_3D" / "results_retry1"
    if args.midplanes_only:
        coexistence_midplanes(slabs, out)
        return

    old_sweep = november15 / "kphi_vs_L1"
    interface(ROOT / "sims-26-10-12", out)
    phase_baseline(slabs, out)
    refined_figures(ROOT / "sims-26-12-01/kphi_vs_L1/results_64_3m_refined", out)
    transfer_figure(ROOT / "sims-26-11-30/configuration_transfer/results_transfer_retry", out)
    coexistence_midplanes(slabs, out)
    earlier_sweeps(ROOT / "sims-26-11-21/kphi_vs_L1/results_64_3m_retry2",
                   old_sweep / "results_256_retry1", out)
    anomaly_figures(old_sweep, out)
    anchoring(november15 / "figure4_2D" / "results_grid", out)


if __name__ == "__main__":
    main()
