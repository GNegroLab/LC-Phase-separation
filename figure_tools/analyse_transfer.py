"""Plot transfer metrics, energy or final compositions from saved fields."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from free_energy import free_energy, read_parameters, read_vtk
from plot_L1_kphi_variance import morphology, cluster_sizes, plateau
from plot_phi_grid import (PHI_CMAP, PHI_NORM, Q_CMAP, Q_NORM, ScalarMappable,
                           draw_plane, grid_director_settings, read_fields, style)

CASES = {"A": (.01, .01), "B": (.001, .001), "C": (.001, .02)}
TRANSFERS = (("A", "B"), ("B", "A"), ("C", "A"), ("C", "B"))
BRANCHES = tuple((case, case) for case in CASES) + TRANSFERS


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def measure(folder, destination, transfer_step):
    p = read_parameters(folder / "parameters.txt")
    if not np.allclose([p["L1"], p["Kphi"]], CASES[destination]):
        raise ValueError(f"{folder}: unexpected destination coefficients")
    frames = sorted((int(f.name.split(".")[1]), f) for f in folder.glob("Qtensor.*.vtk"))
    if [t for t, _ in frames] != list(range(0, int(p["Nmax"])+1, int(p["stepskip"]))):
        raise ValueError(f"{folder}: incomplete snapshot history")
    rows = []
    for step, path in frames:
        fields = read_vtk(path)
        phi = fields["phi"]
        rows.append(dict(timestep=step, absolute_timestep=transfer_step+step, time=step * p["dt"],
                         **morphology(phi, 1, 1), high_clusters=len(cluster_sizes(phi >= 1)),
                         mean_local_q=float(1.5*fields["d_emax"].mean()),
                         **free_energy(fields, p)))
    return rows


def save_plot(fig, out, name, pdf):
    for suffix in (("png", "pdf") if pdf else ("png",)):
        fig.savefig(out / f"{name}.{suffix}", dpi=220)
    plt.close(fig)


def plot_compositions(results, out, *, pdf=False):
    style()
    fig, axes = plt.subplots(len(CASES), len(CASES), figsize=(8.4, 7.6), layout="constrained")
    for row, src in enumerate(CASES):
        for col, dst in enumerate(CASES):
            ax = axes[row, col]
            if (src, dst) not in BRANCHES:
                ax.set_visible(False)
                continue
            folder = results / f"{src}_to_{dst}"
            step = int(read_parameters(folder / "parameters.txt")["Nmax"])
            fields = read_fields(folder / f"Qtensor.{step}.vtk", "phi", "director", "d_emax")
            phi = fields["phi"][0]
            points, length = grid_director_settings(phi.shape[1])
            draw_plane(ax, phi, fields["director"][0], 1.5 * fields["d_emax"][0],
                       points=points, length=length)
            ax.set_title(f"{src} to {dst}")
    fig.colorbar(ScalarMappable(norm=PHI_NORM, cmap=PHI_CMAP), ax=axes,
                 ticks=[0, .5, 1, 1.5, 2], label=r"Composition, $\phi$", shrink=.75)
    fig.colorbar(ScalarMappable(norm=Q_NORM, cmap=Q_CMAP), ax=axes,
                 ticks=[0, .2, .4, .6, .8], label=r"Nematic order, $q$", shrink=.75)
    save_plot(fig, out, "transfer_compositions", pdf)


def plot_pair(out, routes, references, metrics, name, transfer_step, *, pdf=False):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.subplots_adjust(left=.09, right=.98, bottom=.25, top=.9, wspace=.34)
    for ax, (src, dst), letter in zip(axes, routes, "ab"):
        t, f = references[src].T
        ax.plot(t/1e6, f, color="#444750", label="Source before transfer")
        t, f = references[dst].T
        control = metrics[dst, dst]
        # Keep the time-zero hydrodynamic reset visible in the legend.
        ax.plot(np.append(t, [r["absolute_timestep"] for r in control[1:]])/1e6,
                np.append(f, [r["F_per_site"] for r in control[1:]]), color="#008076",
                ls="--", label="Target coefficients from a random start")
        for route, color, ls, label in [
            ((src, dst), "#244eaa", "-", "Changed coefficients"),
            ((src, src), "#bb571a", "-.", "Source coefficients unchanged")]:
            rows = metrics[route]
            ax.plot([r["absolute_timestep"]/1e6 for r in rows],
                    [r["F_per_site"] for r in rows], color=color, ls=ls, lw=1.8, label=label)
        ax.axvline(transfer_step/1e6, ls=":", color="#444750", label="Transfer timestep")
        l1, kphi = CASES[src]
        dest_l1, dest_kphi = CASES[dst]
        ax.set_title(rf"({letter}) {src} to {dst}: ({l1:g}, {kphi:g}) to ({dest_l1:g}, {dest_kphi:g})")
        ax.set(xlabel=r"Timestep ($10^6$)", ylabel=r"Free energy per cell, $F/N$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015), ncol=2,
               frameon=False, fontsize=9)
    save_plot(fig, out, name, pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("analysis"))
    parser.add_argument("--compositions-only", action="store_true", help="Plot the final transfer compositions")
    parser.add_argument("--pdf", action="store_true", help="Also export PDF")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.compositions_only:
        plot_compositions(args.results, out, pdf=args.pdf)
        print(f"Saved transfer compositions in {out.resolve()}")
        return

    references = {key: np.loadtxt(args.results / f"reference_{key}.txt", delimiter="\t", skiprows=1)
                  for key in CASES}
    transfer_step, = {int(trace[-1, 0]) for trace in references.values()}
    metrics = {}
    for src, dst in BRANCHES:
        metrics[src, dst] = measure(args.results / f"{src}_to_{dst}", dst, transfer_step)
        write_rows(out / f"{src}_to_{dst}.txt", metrics[src, dst])
    summary = []
    for src, dst in TRANSFERS:
        final = metrics[src, dst][-1]
        destination = metrics[dst, dst][-1]
        if final["timestep"] != destination["timestep"]:
            raise ValueError("Matched continuations must have the same duration")
        summary.append(dict(source=src, destination=dst, **final,
                            destination_restart_F_per_site=destination["F_per_site"],
                            difference_vs_destination_restart=final["F_per_site"]-destination["F_per_site"]))
    write_rows(out / "transfer_summary.txt", summary)
    write_rows(out / "transfer_plateau.txt", [
        dict(branch=f"{src}_to_{dst}", last_timestep=rows[-1]["timestep"],
             **plateau(rows, 5, 1e-3))
        for (src, dst), rows in metrics.items()
    ])
    plot_pair(out, TRANSFERS[:2], references, metrics, "figure_06_transfer", transfer_step, pdf=args.pdf)
    plot_pair(out, TRANSFERS[2:], references, metrics, "transfer_nearly_mixed", transfer_step, pdf=args.pdf)
    print(f"Saved transfer metrics and figures in {out.resolve()}")


if __name__ == "__main__":
    main()
