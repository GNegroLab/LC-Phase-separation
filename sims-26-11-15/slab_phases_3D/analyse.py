"""Plot slab histories from archived tables or rerun snapshots."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


TOOLS = Path(__file__).resolve().parents[2] / "figure_tools"
sys.dont_write_bytecode = True
sys.path.insert(0, str(TOOLS))
from free_energy import read_parameters
from metrics import measure


def slab_rows(folder):
    table = folder / "metrics.txt"
    if table.is_file():
        with table.open(newline="") as stream:
            return [{key: value if key in ("target", "radial_peak_status") else float(value)
                     for key, value in row.items()} for row in csv.DictReader(stream, delimiter="\t")]
    frames = sorted((int(f.name.split(".")[1]), f) for f in folder.glob("Qtensor.*.vtk"))
    if not frames:
        return []
    params = read_parameters(folder / "parameters.txt")
    target = folder.name.split("_")[2]
    return [dict(target=target, height=params["Lz"], timestep=step, time=step*params["dt"],
                 **measure(path, params)) for step, path in frames]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', type=Path, default=Path(__file__).parent/'results_retry1')
    parser.add_argument('--output', type=Path, default=Path('analysis'))
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--tolerance', type=float, default=0.001)
    args = parser.parse_args()
    if args.window < 3 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error('Use window >= 3 and a positive finite tolerance.')
    series, summaries = [], []
    for folder in sorted(args.results.glob("run_*")):
        rows = slab_rows(folder)
        if not rows:
            continue
        summary = dict(run=folder.name, **rows[-1])
        status = folder / "status.txt"
        expected = int(read_parameters(folder / "parameters.txt")["Nmax"])
        summary["status"] = (status.read_text().strip() if status.is_file()
                             else "finished" if rows[-1]["timestep"] == expected else "stopped")
        summary['mean_phi_drift'] = max(abs(row['mean_phi']-rows[0]['mean_phi']) for row in rows)
        summary['samples'] = len(rows)
        summary['relative_range'] = summary['relative_drift'] = float('nan')
        summary['plateau'] = 'insufficient_samples'
        if len(rows) >= args.window:
            tail = rows[-args.window:]
            t = np.array([row['time'] for row in tail])
            f = np.array([row['F_per_site'] for row in tail])
            scale = max(float(np.abs(f).mean()), 1e-12)
            spread = float(np.ptp(f)/scale)
            drift = float(abs(np.polyfit(t-t[0], f, 1)[0])*np.ptp(t)/scale)
            summary.update(relative_range=spread, relative_drift=drift,
                           plateau='candidate' if max(spread, drift) < args.tolerance else 'not_flat')
        summaries.append(summary)
        series.append(rows)
    if not summaries:
        parser.error('No slab histories found.')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'summary.txt').open('w', newline='') as stream:
        columns = list(dict.fromkeys(key for row in summaries for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(summaries)
    targets = list(dict.fromkeys(row['target'] for row in summaries))
    heights = sorted({int(row['height']) for row in summaries})
    metrics = [('F_per_site', 'Free energy/site'), ('q_local_mean', 'Mean local q'),
               ('q_global', 'Global q'), ('variance_phi', 'Variance of phi')]
    fig, axes = plt.subplots(len(targets), 4, figsize=(15, 3*len(targets)), squeeze=False, constrained_layout=True)
    for rows in series:
        index = targets.index(rows[0]['target'])
        for ax, (key, title) in zip(axes[index], metrics):
            ax.plot([r['time'] for r in rows], [r[key] for r in rows], label=f"H={int(rows[0]['height'])}")
            ax.set(xlabel='Time', ylabel=title, title=targets[index]+' target')
            ax.grid(alpha=0.2)
    for row in axes:
        row[0].legend(fontsize=7)
    fig.savefig(args.output/'histories.png', dpi=140)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    maps = [('q_local_mean', 'Mean local q'), ('q_global', 'Global q'),
            ('variance_phi', 'Variance of phi'), ('wavelength', 'Peak wavelength'),
            ('spectral_alignment', 'Spectral alignment'), ('ordered_fraction', 'Fraction with q > 0.2')]
    for ax, (key, title) in zip(axes.flat, maps):
        values = np.full((len(targets), len(heights)), np.nan)
        for row in summaries:
            values[targets.index(row['target']), heights.index(int(row['height']))] = row[key]
        image = ax.imshow(values, aspect='auto', interpolation='nearest')
        ax.set_xticks(range(len(heights)), heights)
        ax.set_yticks(range(len(targets)), targets)
        ax.set(xlabel='Height', title=title+' (last saved metric)')
        fig.colorbar(image, ax=ax)
    fig.savefig(args.output/'phase_metrics.png', dpi=140)
    plt.close('all')
    print(f'Saved summary.txt, histories.png and phase_metrics.png in {args.output}')


if __name__ == '__main__':
    main()
