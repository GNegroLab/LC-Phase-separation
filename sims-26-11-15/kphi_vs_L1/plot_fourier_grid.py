"""Composition structure factor maps: columns L1, rows kphi, for the saved sweep."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from free_energy import read_vtk, read_parameters

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', nargs='?', type=Path, default=Path(__file__).parent/'results_256_retry1')
parser.add_argument('--step', type=int, default=1000000)
args = parser.parse_args()
maps = {}
for folder in args.results.glob('run_*'):
    p = read_parameters(folder/'parameters.txt')
    phi = read_vtk(folder/f'Qtensor.{args.step}.vtk')['phi']
    if phi.shape[0] != 1:
        raise ValueError('Expected a 2D field')
    phi = phi[0]
    power = np.abs(np.fft.fft2(phi-phi.mean()))**2/phi.size
    power[0, 0] = 0
    maps[p['L1'], p['Kphi']] = np.log10(1+np.fft.fftshift(power))
xs = sorted({x for x,y in maps})
ys = sorted({y for x,y in maps})
if not maps or len(maps) != len(xs)*len(ys):
    raise ValueError('Expected a complete parameter grid')
plt.rcParams.update({'font.size': 18})
fig, axes = plt.subplots(len(ys),len(xs),figsize=(5*len(xs),4.5*len(ys)),squeeze=False,constrained_layout=True)
maximum = max(a.max() for a in maps.values()) or 1
for j,y in enumerate(ys):
    for i,x in enumerate(xs):
        ax=axes[len(ys)-1-j,i]  # small kphi at bottom
        a=maps[x,y]; ny,nx=a.shape
        fx=np.fft.fftshift(np.fft.fftfreq(nx)); fy=np.fft.fftshift(np.fft.fftfreq(ny))
        im=ax.imshow(a,origin='lower',extent=[fx[0]-.5/nx,fx[-1]+.5/nx,fy[0]-.5/ny,fy[-1]+.5/ny],vmin=0,vmax=maximum,cmap='magma')
        ax.set(title=f'L1={x:g}, kphi={y:g}',xlabel='fx (cycles/site)',ylabel='fy (cycles/site)')
fig.colorbar(im,ax=axes.ravel().tolist(),label=r"$\log_{10}(1+S)$",shrink=.65)
fig.suptitle(f'Concentration Fourier maps — step {args.step}',fontsize=26)
fig.savefig(args.results/f'fourier_grid_{args.step}.png',dpi=150)
