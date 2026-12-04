"""Plot variance, structure factor, clusters and energy for an L1/kphi grid.

Adapted from sims-26-11-01/kphi_vs_L1/results_grid/plot_L1_kphi_variance.py.
Requires numpy and matplotlib. Paths are relative to this experiment by default.
"""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np
from free_energy import read_parameters, read_vtk, free_energy
from radial_structure_factor import composition_power, peak_metrics, pixel_metrics, radial_profile

RUN_PATTERN = re.compile(r'run_\d+_L1_(.+)_kphi_(.+)')
VTK_PATTERN = re.compile(r'Qtensor\.(\d+)\.vtk')
METRICS = [('variance_phi', 'Composition variance'), ('wavelength', 'Radial peak wavelength (cells)'),
           ('clusters', 'Low-phi components'), ('F_per_site', 'Free energy per site')]


def cluster_sizes(mask):
    """Face-connected components with periodic edges (4 neighbours in 2D)."""
    seen = np.zeros(mask.shape, dtype=bool)
    sizes = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        size = 0
        while stack:
            point = stack.pop()
            size += 1
            for axis, length in enumerate(mask.shape):
                if length == 1:
                    continue
                for step in (-1, 1):
                    neighbour = list(point)
                    neighbour[axis] = (point[axis] + step) % length
                    neighbour = tuple(neighbour)
                    if mask[neighbour] and not seen[neighbour]:
                        seen[neighbour] = True
                        stack.append(neighbour)
        sizes.append(size)
    return sizes


def morphology(phi, threshold, min_sites):
    power = composition_power(phi)
    radial = peak_metrics(radial_profile(phi, power=power))
    sizes = cluster_sizes(phi < threshold)
    return dict(mean_phi=float(phi.mean()), variance_phi=float(phi.var()),
                **radial, **pixel_metrics(power),
                clusters=sum(size >= min_sites for size in sizes),
                largest_cluster=max(sizes, default=0), threshold=threshold,
                min_sites=min_sites)


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plateau(rows, window, tolerance):
    tail = rows[-window:]
    if len(tail) < window:
        return dict(samples=len(tail), relative_range=float('nan'),
                    relative_drift=float('nan'), plateau='insufficient_samples')
    time = np.array([r['time'] for r in tail])
    energy = np.array([r['F_per_site'] for r in tail])
    scale = max(float(np.abs(energy).mean()), 1e-12)
    spread = float(np.ptp(energy) / scale)
    drift = float(abs(np.polyfit(time-time[0], energy, 1)[0]) * np.ptp(time) / scale)
    return dict(samples=len(tail), relative_range=spread, relative_drift=drift,
                plateau='candidate' if max(spread, drift) < tolerance else 'not_flat')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', type=Path, default=Path(__file__).parent/'results_256_retry1')
    parser.add_argument('--history', action='store_true', help='Read every saved frame and plot time histories')
    parser.add_argument('--step', type=int, help='Scatter plot at this exact saved step (default: latest)')
    parser.add_argument('--threshold', type=float, help='Count sites with phi below this cutoff (default: initial phi0)')
    parser.add_argument('--min-sites', type=int, default=1, help='Smallest counted component')
    parser.add_argument('--window', type=int, default=20, help='Final saved samples used for plateau check')
    parser.add_argument('--plateau-tol', type=float, default=0.001, help='Relative range and drift tolerance')
    parser.add_argument('--output', type=Path, help='Scatter PNG path; CSVs and history PNG saved alongside')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.min_sites < 1 or args.window < 3 or args.plateau_tol <= 0:
        parser.error('Use min-sites >= 1, window >= 3, plateau-tol > 0')
    if args.no_show:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 17})
    output = args.output or args.results/'L1_kphi_metrics.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, selected, checks = [], [], []
    errors = 0
    for directory in sorted(args.results.glob('run_*')):
        match = RUN_PATTERN.fullmatch(directory.name)
        if not match:
            continue
        try:
            p = read_parameters(directory/'parameters.txt')
            snapshots = sorted((int(m[1]), path) for path in directory.glob('Qtensor.*.vtk')
                               if (m := VTK_PATTERN.fullmatch(path.name)))
            if not snapshots:
                raise ValueError('No VTK snapshots')
            target = args.step if args.step is not None else snapshots[-1][0]
            if target not in [step for step, _ in snapshots]:
                raise ValueError(f'No saved step {target}')
            if not args.history:
                snapshots = [(step, path) for step, path in snapshots if step == target]
            run_rows = []
            for step, path in snapshots:
                fields = read_vtk(path)
                if fields['phi'].shape != (int(p['Lz']), int(p['Ly']), int(p['Lx'])):
                    raise ValueError('VTK dimensions disagree with parameters.txt')
                row = dict(run=directory.name, L1=p['L1'], kphi=p['Kphi'],
                           timestep=step, time=step*p['dt'])
                row.update(morphology(fields['phi'], p['phi0'] if args.threshold is None else args.threshold,
                                      args.min_sites))
                row.update(free_energy(fields, p))
                if not all(np.isfinite(row[key]) for key in ('F', 'variance_phi')):
                    raise ValueError(f'Non-finite metrics at step {step}')
                run_rows.append(row)
            rows.extend(run_rows)
            selected.extend(r for r in run_rows if r['timestep'] == target)
            if args.history:
                check = dict(run=directory.name, final_step=run_rows[-1]['timestep'],
                             expected_step=int(p['Nmax']), complete=run_rows[-1]['timestep'] == p['Nmax'])
                check.update(plateau(run_rows, args.window, args.plateau_tol))
                checks.append(check)
            print(f"{directory.name}: {len(run_rows)} frames, final saved step {run_rows[-1]['timestep']}")
        except (OSError, ValueError, KeyError) as exc:
            print(f'{directory.name}: {exc}', file=sys.stderr)
            errors += 1
    if not rows:
        parser.error('No valid snapshots found')
    save_csv(output.with_suffix('.csv'), rows)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    steps = sorted({row['timestep'] for row in selected})
    fig.suptitle(f'L1 / kphi: saved step {steps}')
    for ax, (key, title) in zip(axes.flat, METRICS):
        dots = ax.scatter([r['L1'] for r in selected], [r['kphi'] for r in selected],
                          c=[r[key] for r in selected], s=130, edgecolors='black', plotnonfinite=True)
        fig.colorbar(dots, ax=ax, label=title)
        ax.set(xlabel='L1', ylabel='kphi')
        ax.grid(alpha=0.2)
    fig.savefig(output, dpi=160)
    if args.history:
        save_csv(output.with_name(output.stem+'_plateau.csv'), checks)
        history, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
        for name in sorted({r['run'] for r in rows}):
            series = [r for r in rows if r['run'] == name]
            label = f"L1={series[0]['L1']:g}, kphi={series[0]['kphi']:g}"
            for ax, (key, title) in zip(axes.flat, METRICS):
                ax.plot([r['time'] for r in series], [r[key] for r in series], label=label)
                ax.set(xlabel='Time (lattice units)', ylabel=title)
                ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=11, ncol=2)
        history.savefig(output.with_name(output.stem+'_history.png'), dpi=160)
    if not args.no_show:
        plt.show()
    plt.close('all')
    if errors:
        raise SystemExit(f'{errors} run(s) could not be analysed; see messages above.')


if __name__ == '__main__':
    main()
