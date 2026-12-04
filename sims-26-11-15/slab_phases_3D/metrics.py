"""Energy, local/global nematic order, and concentration structure in periodic slabs."""
import numpy as np
from free_energy import read_vtk, free_energy
from radial_structure_factor import composition_power, peak_metrics, radial_profile


def measure(path, parameters):
    fields = read_vtk(path)
    phi = fields['phi']
    shape = tuple(int(parameters[key]) for key in ('Lz', 'Ly', 'Lx'))
    if phi.shape != shape:
        raise ValueError('VTK dimensions disagree with parameters.txt')
    q = np.zeros(shape + (3, 3))
    q[..., 0, 0], q[..., 1, 1] = fields['Qxx'], fields['Qyy']
    q[..., 2, 2] = -fields['Qxx']-fields['Qyy']
    for i, j, name in ((0, 1, 'Qxy'), (0, 2, 'Qxz'), (1, 2, 'Qyz')):
        q[..., i, j] = q[..., j, i] = fields[name]
    order = 1.5*np.linalg.eigvalsh(q)[..., -1]
    global_order = 1.5*np.linalg.eigvalsh(q.mean(axis=(0, 1, 2)))[-1]
    spectrum = composition_power(phi)
    waves = np.meshgrid(*(2*np.pi*np.fft.fftfreq(size) for size in shape), indexing='ij')
    q_squared = sum(wave**2 for wave in waves)
    total = spectrum.sum()
    radial = peak_metrics(radial_profile(phi, power=spectrum))
    # Spectral orientation matrix: 1/d for isotropic power, up to 1 for layers.
    axes = [i for i, size in enumerate(shape) if size > 1]
    matrix = np.zeros((len(axes), len(axes)))
    if total > 1e-20:
        inverse = np.divide(spectrum, q_squared, out=np.zeros(shape), where=q_squared > 0)
        for i, a in enumerate(axes):
            for j, b in enumerate(axes):
                matrix[i, j] = np.sum(inverse*waves[a]*waves[b])/total
    out = dict(mean_phi=float(phi.mean()), variance_phi=float(phi.var()),
               phi_min=float(phi.min()), phi_max=float(phi.max()),
               q_local_mean=float(order.mean()), q_local_std=float(order.std()),
               q_global=float(global_order), ordered_fraction=float((order > 0.2).mean()),
               Qxz_rms=float(np.sqrt(np.mean(fields['Qxz']**2))),
               Qyz_rms=float(np.sqrt(np.mean(fields['Qyz']**2))),
               **radial,
               spectral_alignment=float(np.linalg.eigvalsh(matrix)[-1]) if total > 1e-20 else float('nan'))
    out.update(free_energy(fields, parameters))
    for key, value in out.items():
        if key not in ('S_peak', 'q_peak', 'radial_frequency', 'wavelength', 'radial_peak_status', 'spectral_alignment') and not np.isfinite(value):
            raise ValueError(f'Non-finite {key} in {path}')
    return out
