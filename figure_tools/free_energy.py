"""Calculate free energy from periodic Qrho snapshots at unit lattice spacing."""
import re
import numpy as np


def read_parameters(path):
    values = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r'(\w+) = (\S+)', line)
        if match:
            values[match[1]] = float(match[2])
    return values


def read_vtk(path):
    fields = {}
    shape = None
    with path.open(encoding='ascii') as stream:
        stream.readline()
        stream.readline()
        if stream.readline().strip() != 'ASCII':
            raise ValueError('Expected ASCII VTK')
        for line in stream:
            words = line.split()
            if not words:
                continue
            if words[0] == 'DIMENSIONS':
                shape = tuple(map(int, words[1:4]))[::-1]  # z, y, x
            elif words[0] == 'SPACING' and list(map(float, words[1:])) != [1, 1, 1]:
                raise ValueError('Only unit lattice spacing is supported')
            elif words[0] == 'POINT_DATA':
                count = int(words[1])
                if shape is None or np.prod(shape) != count:
                    raise ValueError('Invalid VTK dimensions')
            elif words[0] in ('SCALARS', 'VECTORS'):
                components = 3 if words[0] == 'VECTORS' else 1
                if components == 1 and not stream.readline().startswith('LOOKUP_TABLE'):
                    raise ValueError('Missing LOOKUP_TABLE')
                values = []
                while len(values) < count * components:
                    data = stream.readline()
                    if not data:
                        raise ValueError('Incomplete VTK')
                    values.extend(map(float, data.split()))
                array = np.asarray(values)
                if array.size != count * components or not np.isfinite(array).all():
                    raise ValueError('Incomplete or non-finite VTK field')
                if components == 1:
                    fields[words[1]] = array.reshape(shape)
    for name in ('phi', 'Qxx', 'Qxy', 'Qxz', 'Qyy', 'Qyz'):
        if name not in fields:
            raise ValueError(f'Missing {name}')
    return fields


def gradient(field):
    """The same transverse-smoothed derivative as dx_, dy_, dz_ in Qrho."""
    result = []
    for axis in (2, 1, 0):  # x, y, z
        smooth = 2 * field
        for other in (0, 1, 2):
            if other != axis:
                smooth = smooth + np.roll(field, 1, other) + np.roll(field, -1, other)
        result.append((np.roll(smooth, -1, axis) - np.roll(smooth, 1, axis)) / 12)
    return np.stack(result, axis=-1)


def free_energy(fields, p):
    if p['BC'] != 0:
        raise ValueError('This energy calculation requires periodic boundaries (BC=0)')
    phi = fields['phi']
    q = np.zeros(phi.shape + (3, 3))
    q[..., 0, 0], q[..., 1, 1] = fields['Qxx'], fields['Qyy']
    q[..., 2, 2] = -fields['Qxx'] - fields['Qyy']
    for i, j, key in ((0, 1, 'Qxy'), (0, 2, 'Qxz'), (1, 2, 'Qyz')):
        q[..., i, j] = q[..., j, i] = fields[key]
    tr2 = np.einsum('...ij,...ji->...', q, q)
    tr3 = np.einsum('...ij,...jk,...ki->...', q, q, q)
    gamma = p['gamma0'] + p['delta'] * phi
    grad_phi = gradient(phi)
    terms = { # Free energy defined in the paper
        'composition': p['alpha2phi']/2 * phi**2 + p['alpha4phi']/4 * phi**4,
        'interface': p['Kphi']/2 * np.sum(grad_phi**2, axis=-1),
        'nematic': p['Abulk'] * ((1-gamma/3)*tr2/2 - gamma*tr3/3 + gamma*tr2**2/4),
        'elastic': p['L1']/2 * sum(np.sum(gradient(q[..., i, j])**2, axis=-1)
                                  for i in range(3) for j in range(3)),
        'anchoring': p['W'] * np.einsum('...i,...ij,...j->...', grad_phi, q, grad_phi),
    }
    result = {f'F_{name}': float(value.sum()) for name, value in terms.items()}
    result['F'] = sum(result.values())
    result['F_per_site'] = result['F'] / phi.size
    return result
