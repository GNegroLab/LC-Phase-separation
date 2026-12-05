"""Plot a composition grid with nematic directors for L1 and kphi."""
import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

# Fast preset control points for the composition maps.
PHI_CMAP = LinearSegmentedColormap.from_list("composition", [
    (0, (.0564, .0564, .47)), (.171592, (.243, .46035, .81)),
    (.298491, (.356814, .745025, .954368)), (.432129, (.6882, .93, .91791)),
    (.5, (.899496, .944646, .768657)), (.588226, (.957108, .833819, .508916)),
    (.706141, (.927521, .621439, .315357)), (.84764, (.8, .352, .16)),
    (1, (.59, .0767, .119475)),
], N=1024)
PHI_NORM = Normalize(0, 2)
Q_NORM = Normalize(0, .8, clip=True)
Q_CMAP = matplotlib.colormaps["PuRd"](np.linspace(.42, .99, 256))
Q_CMAP = LinearSegmentedColormap.from_list("director_order", Q_CMAP)
RUN = re.compile(r"run_\d+_L1_(.+)_kphi_(.+)")
FRAME = re.compile(r"Qtensor\.(\d+)\.vtk")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13, "axes.labelsize": 14,
        "axes.titlesize": 14, "legend.fontsize": 11, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "axes.axisbelow": True,
    })


def read_fields(path, *names):
    """Read selected point arrays from the solver's ASCII structured VTK files."""
    with path.open("rb") as stream:
        stream.readline()
        stream.readline()
        if stream.readline().strip() != b"ASCII":
            raise ValueError(f"Expected structured ASCII VTK: {path}")
        data = stream.read()
    header = re.search(rb"(?m)^DIMENSIONS +(\d+) +(\d+) +(\d+)\s*$", data)
    if header is None:
        raise ValueError(f"Expected structured ASCII VTK: {path}")
    shape = tuple(int(n) for n in header.groups())[::-1]
    arrays = list(re.finditer(rb"(?m)^(SCALARS|VECTORS) +(\w+) +[^\r\n]+\r?\n", data))
    fields = {}
    for index, match in enumerate(arrays):
        name = match[2].decode()
        if name not in names:
            continue
        end = arrays[index + 1].start() if index + 1 < len(arrays) else len(data)
        raw = data[match.end():end]
        vector = match[1] == b"VECTORS"
        if not vector:
            lookup, _, raw = raw.partition(b"\n")
            if not lookup.startswith(b"LOOKUP_TABLE "):
                raise ValueError(f"Missing lookup table for {name}: {path}")
        values = np.fromstring(raw, dtype=float, sep=" ")
        dimensions = shape + (3,) if vector else shape
        if values.size != np.prod(dimensions) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name} array: {path}")
        fields[name] = values.reshape(dimensions)
    if missing := set(names) - fields.keys():
        raise ValueError(f"Missing {', '.join(sorted(missing))}: {path}")
    return fields


def grid_runs(results, step=None):
    runs = {}
    for folder in sorted(results.glob("run_*")):
        match = RUN.fullmatch(folder.name)
        if match and folder.is_dir():
            pair = tuple(map(float, match.groups()))
            if pair in runs:
                raise ValueError(f"Duplicate parameter pair {pair} in {results}")
            runs[pair] = {int(m[1]): p for p in folder.glob("Qtensor.*.vtk")
                          if (m := FRAME.fullmatch(p.name))}
    xs = sorted({l1 for l1, _ in runs})
    ys = sorted({kphi for _, kphi in runs}, reverse=True)
    if not runs or len(runs) != len(xs) * len(ys):
        raise ValueError(f"Expected a complete parameter grid in {results}")
    common = set.intersection(*(set(frames) for frames in runs.values()))
    if not common or (step is not None and step not in common):
        raise ValueError(f"No shared frame matching step {step} in {results}")
    step = max(common) if step is None else step
    return xs, ys, {pair: frames[step] for pair, frames in runs.items()}, step


def surface_sample(shape, points, seed=24):
    """Select distinct equal-area points on the displayed lattice plane."""
    if points < 1:
        raise ValueError("Director point count must be positive")
    cells = shape[0] * shape[1]
    selected = np.random.default_rng(seed).choice(cells, min(points, cells), replace=False)
    return np.unravel_index(selected, shape)


def grid_director_settings(width):
    return (300, 4) if width == 64 else (750, 10)


def draw_plane(ax, phi, director=None, q=None, points=750, length=10, *,
               projection_exponent=1, max_length=None):
    im = ax.imshow(phi, origin="lower", cmap=PHI_CMAP, norm=PHI_NORM,
                   interpolation="nearest", rasterized=True)
    if director is not None:
        y, x = surface_sample(phi.shape, points)
        centres = np.column_stack([x.ravel(), y.ravel()])
        local_q = q[y, x].ravel()
        projected = director[y, x, :2].reshape(-1, 2)
        if projection_exponent != 1:
            # Keep the projected angle and compress the range of projected lengths.
            norm = np.linalg.norm(projected, axis=1, keepdims=True)
            projected = np.divide(projected, norm**(1 - projection_exponent),
                                  out=np.zeros_like(projected), where=norm > 0)
        offsets = projected * (length * local_q[:, None] / 1.6)
        if max_length is not None:
            lengths = 2 * np.linalg.norm(offsets, axis=1, keepdims=True)
            offsets *= max_length / np.maximum(lengths, max_length)
        keep = local_q > .02
        segments = np.stack([centres - offsets, centres + offsets], axis=1)[keep]
        lines = LineCollection(segments, cmap=Q_CMAP, norm=Q_NORM, linewidths=.48)
        lines.set_array(local_q[keep])
        ax.add_collection(lines, autolim=False)
    # Keep each panel on the heatmap extent, even when directors cross its edges.
    left, right, bottom, top = im.get_extent()
    ax.set(xlim=(left, right), ylim=(bottom, top))
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def grid_labels(axes, xs, ys):
    for col, value in enumerate(xs):
        axes[0, col].set_title(rf"$L_1={value:g}$", pad=8)
    for row, value in enumerate(ys):
        axes[row, 0].set_ylabel(rf"$k_\phi={value:g}$", labelpad=8)


def composition_grid(xs, ys, paths, points=750, length=10, directors=True):
    style()
    fig, axes = plt.subplots(len(ys), len(xs), figsize=(2.25*len(xs)+1, 2.1*len(ys)+.4),
                             squeeze=False, layout="constrained")
    for row, kphi in enumerate(ys):
        for col, l1 in enumerate(xs):
            path = paths[l1, kphi]
            fields = read_fields(path, "phi", "director", "d_emax") if directors else read_fields(path, "phi")
            if fields["phi"].shape[0] != 1:
                raise ValueError(f"Expected an xy plane: {path}")
            extras = (fields["director"][0], 1.5 * fields["d_emax"][0]) if directors else ()
            draw_plane(axes[row, col], fields["phi"][0], *extras, points=points, length=length)
    grid_labels(axes, xs, ys)
    fig.colorbar(ScalarMappable(norm=PHI_NORM, cmap=PHI_CMAP), ax=axes,
                 ticks=[0, .5, 1, 1.5, 2], label=r"Composition, $\phi$", shrink=.72)
    if directors:
        fig.colorbar(ScalarMappable(norm=Q_NORM, cmap=Q_CMAP), ax=axes,
                     ticks=[0, .2, .4, .6, .8], label=r"Nematic order, $q$", shrink=.72)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("results", nargs="?", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--output", type=Path)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--director-points", type=int,
                          help="Points per panel (default: 300 for 64 cells wide, otherwise 750)")
    sampling.add_argument("--director-stride", type=int,
                          help="Legacy density setting, converted to a surface sample count")
    parser.add_argument("--director-length", type=float,
                        help="Length scale in cells (default: 4 for 64 cells wide, otherwise 10)")
    parser.add_argument("--no-directors", action="store_true")
    parser.add_argument("--dpi", type=int, default=250)
    args = parser.parse_args()
    peer = here.parent.parent.parent / "sims-26-11-15" / "kphi_vs_L1" / "results_256_retry1"
    results = args.results or (here / "results_256_retry1" if (here / "results_256_retry1").is_dir() else peer)
    if (args.director_points is not None and args.director_points < 1
            or args.director_stride is not None and args.director_stride < 1
            or args.director_length is not None and args.director_length <= 0 or args.dpi < 1):
        parser.error("director count or stride, director length and dpi must be positive")
    xs, ys, paths, step = grid_runs(results, args.step)
    shape = read_fields(next(iter(paths.values())), "phi")["phi"].shape[-2:]
    default_points, default_length = grid_director_settings(shape[1])
    points = args.director_points or default_points
    if args.director_stride is not None:
        points = max(1, int(np.prod(shape)) // args.director_stride**2)
    fig = composition_grid(xs, ys, paths, points, args.director_length or default_length,
                           directors=not args.no_directors)
    output = args.output or results / f"phi_grid_{step}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi)
    plt.close(fig)
    print(output.resolve())


if __name__ == "__main__":
    main()
