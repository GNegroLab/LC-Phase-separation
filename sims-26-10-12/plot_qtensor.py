#!/usr/bin/env python3
"""Plot Qtensor composition/director maps with NumPy and Matplotlib.

python plot_qtensor.py --data-dir k0.05
python plot_qtensor.py --data-dir k0.05 --all
python plot_qtensor.py first-run/Qtensor_37800.txt

With no explicit files, plot the latest snapshot only. --all plots every match.
Composition is column 18; director is columns 12/13, scaled by column 15.
Requires numpy and matplotlib. PNG filenames and command-line options are unchanged.
"""
import argparse
import glob
import math
from pathlib import Path
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save figures without opening hundreds of GUI windows.
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap


def qtensor_float(value):
    """Accept Windows C's -NAN(IND) spelling as well as ordinary numeric text."""
    if isinstance(value, bytes):
        value = value.decode("ascii")
    return np.nan if "nan" in value.lower() else float(value)


def read_cells(path):
    """Load z=0 and arrange the field arrays as [y, x] for imshow."""
    data = np.loadtxt(path, ndmin=2, converters=qtensor_float)
    if data.shape[1] != 20:
        raise ValueError(f"{path}: expected 20 columns")
    coordinates = data[:, :3]
    if not np.all(np.isfinite(coordinates)) or np.any(coordinates != np.floor(coordinates)):
        raise ValueError(f"{path}: grid coordinates must be finite integers")
    data = data[data[:, 2] == 0]
    if len(data) == 0:
        raise ValueError(f"{path}: no cells at z=0")
    x, y = data[:, :2].astype(int).T
    if np.any(x < 0) or np.any(y < 0):
        raise ValueError(f"{path}: negative grid indices")
    lx, ly = int(x.max() + 1), int(y.max() + 1)
    if len(data) != lx * ly or len(np.unique(data[:, :2], axis=0)) != len(data):
        raise ValueError(f"{path}: incomplete grid or duplicate cells")
    if not np.all(np.isfinite(data[:, 17])):
        raise ValueError(f"{path}: non-finite phi; cannot plot an unstable snapshot")
    fields = []
    for column in (17, 11, 12, 14):  # phi, nx, ny, largest Q eigenvalue
        field = np.empty((ly, lx))
        field[y, x] = data[:, column]
        fields.append(field)
    return (*fields, lx, ly)


def render(path, output, scale=6, stride=8, low=-1, high=1):
    phi, nx, ny, order, lx, ly = read_cells(path)
    # Retain the blue/white/red palette and fixed limits used by the old script.
    cmap = LinearSegmentedColormap.from_list("composition", ["#285ab4", "white", "#b42828"])
    fig, ax = plt.subplots(figsize=((lx * scale + 160) / 100, (ly * scale + 85) / 100),
                           dpi=100, layout="constrained")
    try:
        image = ax.imshow(phi, origin="lower", interpolation="nearest", cmap=cmap,
                          vmin=low, vmax=high, extent=(-0.5, lx-0.5, -0.5, ly-0.5))
        # A director is an axis, so draw centered lines with no arrowheads.
        # As in the shell script, each half-line has length 3*order in cell units.
        yy, xx = np.mgrid[0:ly:stride, 0:lx:stride]
        sampled_nx = nx[::stride, ::stride]
        sampled_ny = ny[::stride, ::stride]
        sampled_order = order[::stride, ::stride]
        valid = (np.isfinite(sampled_nx) & np.isfinite(sampled_ny)
                 & np.isfinite(sampled_order) & (sampled_order > 0))
        centers = np.column_stack((xx[valid], yy[valid]))
        displacements = 3 * sampled_order[valid, None] * np.column_stack((sampled_nx[valid], sampled_ny[valid]))
        if np.any(np.abs(displacements) > 2 * max(lx, ly)):
            raise ValueError(f"{path}: unreasonable director magnitude")
        segments = np.stack((centers-displacements, centers+displacements), axis=1)
        ax.add_collection(LineCollection(segments, colors="black", linewidths=0.8))
        ax.set(xlabel="x (cell index)", ylabel="y (cell index)",
               title=f"{path.name}: composition and nematic director",
               xlim=(-0.5, lx-0.5), ylim=(-0.5, ly-0.5))
        fig.colorbar(image, ax=ax, label=r"Composition $\phi$", shrink=0.9)
        fig.savefig(output, dpi=100)
    finally:
        plt.close(fig)
    clipped = int(np.count_nonzero((phi < low) | (phi > high)))
    print(f"Saved {output} ({lx}x{ly} cells)" + (f"; {clipped} cells outside color limits" if clipped else ""))


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files',nargs='*',help='explicit filenames or quoted wildcard patterns')
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--all',action='store_true',help='plot all snapshots rather than just the latest')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--scale',type=int,default=6,help='pixels per grid cell')
    parser.add_argument('--stride',type=int,default=8,help='director spacing in cells')
    parser.add_argument('--phi-min',type=float,default=-1)
    parser.add_argument('--phi-max',type=float,default=1)
    args=parser.parse_args()
    if args.scale<1 or args.stride<1 or not all(map(math.isfinite,(args.phi_min,args.phi_max))) or args.phi_max<=args.phi_min:
        parser.error('require positive scale/stride and finite phi-max > phi-min')
    patterns=args.files or [str(args.data_dir/'Qtensor_*.txt')]
    paths=[]
    for pattern in patterns:
        matches=glob.glob(pattern)
        if not matches:
            raise ValueError(f'no snapshots match {pattern}')
        paths.extend(Path(p) for p in matches)
    paths=list(dict.fromkeys(paths))
    def time(path):
        match=re.fullmatch(r'Qtensor_(\d+)',path.stem)
        return int(match[1]) if match else -1
    paths.sort(key=lambda path:(time(path),str(path)))
    if not args.files and not args.all:
        paths=paths[-1:]
    if args.output_dir and len({p.stem for p in paths})!=len(paths):
        raise ValueError('duplicate snapshot names would overwrite outputs; plot the runs separately')
    for path in paths:
        out=args.output_dir or path.parent/'qtensor_maps'
        out.mkdir(parents=True,exist_ok=True)
        render(path,out/(path.stem+'.png'),args.scale,args.stride,args.phi_min,args.phi_max)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as exc:
        sys.exit(f'Error: {exc}')
