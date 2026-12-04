#!/usr/bin/env python3
"""Extract and fit Qtensor concentration profiles with NumPy, SciPy, and Matplotlib.

Examples (run in the folder containing your simulation snapshots):
  python interface_profile.py Qtensor_37800.txt --kphi 0.05
  python interface_profile.py Qtensor_60000.txt Qtensor_80000.txt Qtensor_100000.txt --kphi 0.05
  python interface_profile.py --compare-summaries run1/interface_analysis/interface_summary.csv run2/interface_analysis/interface_summary.csv

Columns are one-based: x=1, y=2, z=3, phi=18. Other columns may contain NaN.
The fit is pb*tanh((x-x0)/xi), with xi positive, over the central interface.
SVG plots open in a browser; CSV files open in a spreadsheet.
Requires numpy, scipy, and matplotlib. Reported uncertainties are fit standard errors.
"""

import argparse
import csv
import glob
import math
from pathlib import Path
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save plots without requiring an interactive display.
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def qtensor_float(value):
    """Accept Windows C's -NAN(IND) spelling as well as ordinary numeric text."""
    if isinstance(value, bytes):
        value = value.decode("ascii")
    return np.nan if "nan" in value.lower() else float(value)


def read_profile(path, y=0, z=0):
    """Extract x/phi using NumPy; optionally average phi over y."""
    data = np.loadtxt(path, ndmin=2, converters=qtensor_float)
    if data.shape[1] != 20:
        raise ValueError(f"{path}: expected 20 columns")
    coordinates = data[:, :3]
    if not np.all(np.isfinite(coordinates)) or np.any(coordinates != np.floor(coordinates)):
        raise ValueError(f"{path}: grid coordinates must be finite integers")
    all_x = np.unique(data[:, 0]).astype(int)
    mask = data[:, 2] == z
    if y is not None:
        mask &= data[:, 1] == y
    selected = data[mask]
    if len(selected) == 0:
        raise ValueError(f"{path}: no cells for the requested y/z selection")
    if len(np.unique(selected[:, :3], axis=0)) != len(selected):
        raise ValueError(f"{path}: duplicate grid cell")
    if not np.all(np.isfinite(selected[:, 17])):
        raise ValueError(f"{path}: phi is not finite; this snapshot cannot be fitted")
    xs, inverse, counts = np.unique(selected[:, 0].astype(int), return_inverse=True, return_counts=True)
    if not np.array_equal(xs, all_x) or not np.array_equal(xs, np.arange(xs[-1]+1)):
        raise ValueError(f"{path}: no complete consecutive x profile starting at zero")
    if np.any(counts != counts[0]):
        raise ValueError(f"{path}: inconsistent number of y samples across x")
    phis = np.bincount(inverse, weights=selected[:, 17]) / counts
    return xs, phis


def tanh_profile(x, pb, x0, xi):
    """Flat-interface model; parameter order is [pb, x0, xi]."""
    return pb * np.tanh((x - x0) / xi)


def fit_tanh(xs, phis, nominal):
    """Fit all three parameters with scipy.optimize.curve_fit.

    With no supplied measurement sigma, absolute_sigma=False scales the
    parameter covariance by residual sum of squares / (number of cells - 3).
    sqrt(diag(pcov)) gives approximate one-standard-error parameter estimates.
    These are formal fit errors, not uncertainties from independent experiments
    or an estimate of grid discretization, model bias, or convergence error.
    """
    xs = np.asarray(xs, dtype=float)
    phis = np.asarray(phis, dtype=float)
    if len(xs) < 8 or phis.min() >= 0 or phis.max() <= 0:
        raise ValueError("fit window must contain a resolved interface crossing phi=0")
    xmin, xmax = float(xs.min()), float(xs.max())
    center = float(xs[np.argmin(np.abs(phis))])
    amplitude = float(np.max(np.abs(phis)))
    if phis[-1] < phis[0]:
        amplitude = -amplitude  # Also support a descending interface.
    initial = [amplitude, center, nominal]
    # Bounds ensure a positive width and keep the fitted center in the window.
    bounds = ([-np.inf, xmin, 0.05], [np.inf, xmax, 2*(xmax-xmin+1)])
    initial[2] = np.clip(initial[2], 0.1, (xmax-xmin+1))
    popt, pcov = curve_fit(tanh_profile, xs, phis, p0=initial, bounds=bounds,
                           absolute_sigma=False, maxfev=20000)
    pb, x0, xi = popt
    if xi < 0.5 or xi > (xmax-xmin)/2:
        raise ValueError("interface is unresolved or too broad for this fit window")
    if not np.all(np.isfinite(pcov)):
        raise ValueError("fit covariance is not finite; parameter errors cannot be estimated")
    rms = float(np.sqrt(np.mean((phis - tanh_profile(xs, *popt))**2)))
    return popt, pcov, rms


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_plot(path, title, xlabel, ylabel, series, points=False, yerrors=None):
    """Save the same SVG outputs using Matplotlib; optionally add fit error bars."""
    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    try:
        for name, color, data in series:
            xy = np.asarray(data, dtype=float)
            errors = None if yerrors is None else yerrors.get(name)
            if errors is not None:
                ax.errorbar(xy[:, 0], xy[:, 1], yerr=errors, fmt="o-", color=color,
                            capsize=3, label=name)
            else:
                ax.plot(xy[:, 0], xy[:, 1], "o-" if points else "-", color=color,
                        markersize=4, label=name)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(path)
    finally:
        plt.close(fig)


def expand_inputs(patterns):
    paths = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches:
            raise ValueError(f"no files match {pattern}")
        paths.extend(Path(match) for match in matches)
    return list(dict.fromkeys(paths))


def timestep(path):
    match = re.fullmatch(r"Qtensor_(\d+)", path.stem)
    return int(match[1]) if match else None


def compare_summaries(paths, out):
    latest = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = (float(row["kphi"]), float(row["alpha2phi"]), row["selection"])
                time = int(row["timestep"]) if row["timestep"] else -1
                if key not in latest or time >= latest[key][0]:
                    latest[key] = (time, row)
    rows = [value[1] for _, value in sorted(latest.items())]
    if not rows:
        raise ValueError("no fit results in the supplied summaries")
    if len({(row["alpha2phi"], row["selection"]) for row in rows}) != 1:
        raise ValueError("comparison requires the same alpha2phi and y/z selection in each run")
    fields = list(dict.fromkeys(field for row in rows for field in row))
    write_csv(out / "width_comparison.csv", fields, rows)
    rows.sort(key=lambda row: float(row["xi_nominal"]))
    pairs = [(float(row["xi_nominal"]), float(row["xi_fit"])) for row in rows]
    # Old summary files remain usable; absent uncertainties have no error bar.
    errors = [float(row.get("xi_stderr") or "nan") for row in rows]
    lo, hi = min(x for x, _ in pairs), max(x for x, _ in pairs)
    write_plot(out / "width_comparison.svg", "Interface width: latest fit from each run (check convergence first)",
               "Nominal xi (lattice spacings)", "Fitted xi (lattice spacings)",
               [("Fitted widths", "#1764ab", pairs), ("Expected agreement: fitted = nominal", "#d15a28", [(lo, lo), (hi, hi)])],
               points=True, yerrors={"Fitted widths": errors} if np.any(np.isfinite(errors)) else None)
    print(f"Compared {len(rows)} parameter sets; selected latest saved fit, not a convergence certification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshots", nargs="*", help="Qtensor files; quoted wildcard patterns are supported")
    parser.add_argument("--kphi", type=float, help="Kphi used to generate these snapshots (required for fitting)")
    parser.add_argument("--alpha2", type=float, default=-0.006, help="alpha2phi for this run (default -0.006)")
    parser.add_argument("--y", type=int, default=0, help="row index (default 0, as in the assignment)")
    parser.add_argument("--average-y", action="store_true", help="average across y instead; curved interfaces may look wider")
    parser.add_argument("--z", type=int, default=0)
    parser.add_argument("--fit-range", type=float, nargs=2, metavar=("XMIN", "XMAX"))
    parser.add_argument("--output-dir", type=Path, default=Path("interface_analysis"))
    parser.add_argument("--compare-summaries", nargs="+", help="combine summary CSVs from different Kphi runs")
    args = parser.parse_args()
    if bool(args.snapshots) == bool(args.compare_summaries):
        parser.error("supply either snapshots or --compare-summaries")
    if args.snapshots and (args.kphi is None or not math.isfinite(args.kphi) or args.kphi <= 0
                           or not math.isfinite(args.alpha2) or args.alpha2 >= 0):
        parser.error("fitting requires --kphi > 0 and --alpha2 < 0")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.compare_summaries:
        compare_summaries(expand_inputs(args.compare_summaries), out)
        return
    paths = expand_inputs(args.snapshots)
    paths.sort(key=lambda path: (timestep(path) is None, timestep(path) or 0, str(path)))
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("snapshot basenames must be unique; fit each run separately, then compare summaries")
    nominal = math.sqrt(2 * args.kphi / abs(args.alpha2))
    rows = []
    previous = None
    selection = f"{'mean_y' if args.average_y else 'y='+str(args.y)},z={args.z}"
    print(f"Nominal xi = {nominal:.6g} lattice spacings; selection: {selection}")
    for path in paths:
        xs, phis = read_profile(path, None if args.average_y else args.y, args.z)
        lx = len(xs)
        low, high = args.fit_range or (lx // 4, 3 * lx // 4 - 1)
        selected = [(x, phi) for x, phi in zip(xs, phis) if low <= x <= high]
        if not selected:
            raise ValueError(f"{path}: empty fit range")
        fx, fp = zip(*selected)
        write_csv(out / f"{path.stem}_profile.csv", ["x", "phi"], [{"x": x, "phi": p} for x, p in zip(xs, phis)])
        popt, pcov, rms = fit_tanh(fx, fp, nominal)
        pb, x0, xi = popt
        pb_error, x0_error, xi_error = np.sqrt(np.diag(pcov))
        # Save the full covariance: its off-diagonal entries capture correlations.
        write_csv(out / f"{path.stem}_fit_covariance.csv", ["parameter", "pb", "x0", "xi"],
                  [dict(parameter=name, pb=row[0], x0=row[1], xi=row[2])
                   for name, row in zip(("pb", "x0", "xi"), pcov)])
        dense_x = np.linspace(low, high, 501)
        curve = np.column_stack((dense_x, tanh_profile(dense_x, *popt)))
        write_plot(out / f"{path.stem}_profile.svg", f"{path.name}: xi={xi:.5g} +/- {xi_error:.2g}, pb={pb:.5g}, x0={x0:.5g}",
                   "x (cell index)", "Composition phi", [(selection, "#1764ab", list(zip(xs, phis))),
                                                         (f"Tanh fit on [{low:g}, {high:g}]", "#d15a28", curve)])
        delta_xi = "" if previous is None else abs(xi - previous[2])
        max_change = "" if previous is None or not np.array_equal(xs, previous[0]) else float(np.max(np.abs(phis - previous[1])))
        rows.append(dict(snapshot=str(path.resolve()), timestep=timestep(path) or "", kphi=args.kphi,
                         alpha2phi=args.alpha2, selection=selection, fit_xmin=low, fit_xmax=high,
                         xi_nominal=nominal, xi_fit=xi, pb_fit=pb, x0_fit=x0, fit_rms=rms,
                         width_10_90=2 * math.atanh(0.8) * xi,
                         relative_error=(xi - nominal) / nominal, delta_xi_previous=delta_xi,
                         max_phi_change_previous=max_change,
                         pb_stderr=pb_error, x0_stderr=x0_error, xi_stderr=xi_error,
                         width_10_90_stderr=2 * math.atanh(0.8) * xi_error))
        print(f"{path.name}: xi={xi:.6g} +/- {xi_error:.3g}, pb={pb:.6g} +/- {pb_error:.3g}, x0={x0:.6g} +/- {x0_error:.3g}, RMS={rms:.3g}, error={(xi/nominal-1):+.2%}")
        if previous is not None:
            print(f"  Previous snapshot: |delta xi|={delta_xi:.3g}; max |delta phi|={max_change}")
        previous = (xs, phis, xi)
    write_csv(out / "interface_summary.csv", list(rows[0]), rows)
    if len(rows) > 1 and all(row["timestep"] != "" for row in rows):
        write_plot(out / "width_vs_time.svg", "Interface width versus saved timestep", "Timestep", "xi (lattice spacings)",
                   [("Fitted xi", "#1764ab", [(row["timestep"], row["xi_fit"]) for row in rows]),
                    ("Nominal xi", "#d15a28", [(row["timestep"], nominal) for row in rows])],
                   points=True, yerrors={"Fitted xi": [row["xi_stderr"] for row in rows]})
    print(f"Outputs: {out.resolve()}")
    print("+/- values are formal one-standard-error estimates from curve_fit covariance.")
    print("Check profile/fit agreement and late-time width stability before calling the run converged.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")
