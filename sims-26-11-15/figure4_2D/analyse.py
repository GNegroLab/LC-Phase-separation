"""Save free-energy histories and a composition overview. Requires numpy/matplotlib."""
import argparse
import csv
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 17})
from free_energy import read_parameters, read_vtk, free_energy


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', type=Path, default=Path(__file__).parent/'results_grid')
    parser.add_argument('--step', type=int, help='Exact saved step for the composition overview (default: latest)')
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--tolerance', type=float, default=0.001)
    args = parser.parse_args()
    if args.window < 3 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error('Use window >= 3 and a positive finite tolerance.')
    directories = sorted(args.results.glob('run_*'))
    if not directories:
        parser.error('No run directories found.')
    rows, checks, images = [], [], []
    history, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for directory in directories:
        p = read_parameters(directory/'parameters.txt')
        frames = sorted((int(m[1]), path) for path in directory.glob('Qtensor.*.vtk')
                        if (m := re.fullmatch(r'Qtensor\.(\d+)\.vtk', path.name)))
        if not frames:
            raise ValueError(f'No frames in {directory}')
        target = args.step if args.step is not None else frames[-1][0]
        if target not in [step for step, _ in frames]:
            raise ValueError(f'{directory}: no saved step {target}')
        series = []
        for step, path in frames:
            fields = read_vtk(path)
            phi = fields['phi']
            if phi.shape != (int(p['Lz']), int(p['Ly']), int(p['Lx'])) or phi.shape[0] != 1:
                raise ValueError(f'{path}: expected a 2D field matching parameters.txt')
            row = dict(run=directory.name, W=p['W'], seed=int(p['seed']),
                       timestep=step, time=step*p['dt'], mean_phi=float(phi.mean()),
                       variance_phi=float(phi.var()))
            row.update(free_energy(fields, p))
            if not all(np.isfinite(value) for key, value in row.items() if key != 'run'):
                raise ValueError(f'{path}: non-finite metrics')
            series.append(row)
            if step == target:
                images.append((f"W={p['W']:g}, seed={int(p['seed'])}, step={step}", phi[0].copy()))
        rows.extend(series)
        times = np.array([r['time'] for r in series])
        energy = np.array([r['F_per_site'] for r in series])
        label = f"W={p['W']:g}, seed={int(p['seed'])}"
        axes[0].plot(times, energy, label=label)
        axes[1].plot(times, [r['variance_phi'] for r in series], label=label)
        spread = drift = float('nan')
        status = 'insufficient_samples'
        if len(series) >= args.window:
            time_tail, tail = times[-args.window:], energy[-args.window:]
            scale = max(float(np.abs(tail).mean()), 1e-12)
            spread = float(np.ptp(tail)/scale)
            drift = float(abs(np.polyfit(time_tail-time_tail[0], tail, 1)[0])*np.ptp(time_tail)/scale)
            status = 'candidate' if max(spread, drift) < args.tolerance else 'not_flat'
        checks.append(dict(run=directory.name, final_step=series[-1]['timestep'],
                           complete=series[-1]['timestep'] == p['Nmax'],
                           samples=min(args.window, len(series)), relative_range=spread,
                           relative_drift=drift, plateau=status,
                           max_mean_phi_error=max(abs(r['mean_phi']-p['phi0']) for r in series),
                           mean_phi_drift=max(abs(r['mean_phi']-series[0]['mean_phi']) for r in series)))
        print(f'{label}: {len(series)} frames, plateau={status}')
    write_csv(args.results/'energy.csv', rows)
    write_csv(args.results/'plateau.csv', checks)
    for ax, ylabel in zip(axes, ('Free energy per site', 'Composition variance')):
        ax.set(xlabel='Time (lattice units)', ylabel=ylabel)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=12)
    history.savefig(args.results/'energy_history.png', dpi=150)
    overview, panels = plt.subplots((len(images)+2)//3, 3, figsize=(11, 3.5*((len(images)+2)//3)),
                                    squeeze=False, constrained_layout=True)
    for ax in panels.flat:
        ax.set_visible(False)
    for ax, (title, phi) in zip(panels.flat, images):
        ax.set_visible(True)
        im = ax.imshow(phi, origin='lower', cmap='magma', vmin=0, vmax=2, interpolation='nearest')
        ax.set_title(title, fontsize=16)
        ax.set(xlabel='x', ylabel='y')
        overview.colorbar(im, ax=ax, label='phi', shrink=0.8)
    suffix = 'latest' if args.step is None else str(args.step)
    overview.savefig(args.results/f'phi_{suffix}.png', dpi=150)
    plt.close('all')


if __name__ == '__main__':
    main()
