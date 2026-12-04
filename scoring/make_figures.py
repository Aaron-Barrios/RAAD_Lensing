"""Figures for the paper, regenerated from the published benchmark outputs.

  error_maps.png                  parameter error across the (spin, inclination) grid, three
                                  regressors, EHT-style input and U-Net recovery
  fidelity_maps.png               U-Net image fidelity (PSNR, SSIM) across the grid
  grid_patterns_three_panel.png   U-Net PSNR beside the CNN and SFI inclination error after recovery
  extrapolation_sketch.png        the training block and the test images for the extrapolation study

Usage (from the repository root):
  python scoring/make_figures.py --predictions results/handout/predictions.npz \
      --extrapolation results/eht-extrapolation/central/predictions.csv \
      --extrapolation-shifted results/eht-extrapolation/shifted/predictions.csv \
      --out scoring/results/figures

Each square or point is one of the 94 held-out test simulations at its true spin and inclination.
Per-image errors are absolute errors averaged over seeds where a model has three.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter
from scipy.signal import convolve2d

ap = argparse.ArgumentParser()
ap.add_argument('--predictions', default='results/handout/predictions.npz')
ap.add_argument('--extrapolation', default='results/eht-extrapolation/central/predictions.csv')
ap.add_argument('--extrapolation-shifted', default='results/eht-extrapolation/shifted/predictions.csv')
ap.add_argument('--out', default='scoring/results/figures')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

plt.rcParams.update({'font.family': 'sans-serif', 'axes.edgecolor': '#1B2236', 'text.color': '#1B2236',
                     'axes.labelcolor': '#1B2236', 'xtick.color': '#1B2236', 'ytick.color': '#1B2236'})
SCALE = 0.017853472381830215                      # saved training intensity scale (restoration_config.json)
d = np.load(args.predictions)
y = d['targets']
C, E, R = [d[k].astype(float) / SCALE for k in ('clean', 'eht', 'recovered')]


def per_image(P):
    P = P if P.ndim == 3 else P[None]
    return np.abs(P - y[None]).mean(axis=0)       # (94, 2) absolute error, averaged over seeds


err = {('CNN', 'EHT-style'): per_image(d['cnn_eht']), ('CNN', 'U-Net recovered'): per_image(d['cnn_recovered']),
       ('Spline', 'EHT-style'): per_image(d['spline_forward_eht']), ('Spline', 'U-Net recovered'): per_image(d['spline_forward_recovered']),
       ('Neural', 'EHT-style'): per_image(d['neural_forward_eht']), ('Neural', 'U-Net recovered'): per_image(d['neural_forward_recovered'])}

g = np.exp(-(np.arange(-5, 6)[:, None] ** 2 + np.arange(-5, 6)[None, :] ** 2) / (2 * 1.5 ** 2))
g /= g.sum()


def psnr(A):
    return 10 * np.log10(1 / np.maximum(((A - C) ** 2).mean(axis=(1, 2)), 1e-20))


def ssim(A):
    c1, c2, out = 0.01 ** 2, 0.03 ** 2, []
    for a, b in zip(C, A):
        f = lambda im: convolve2d(im, g, mode='valid')
        ma, mb = f(a), f(b)
        va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
        out.append((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean())
    return np.array(out)


FID = {'PSNR EHT': psnr(E), 'PSNR U-Net': psnr(R), 'SSIM EHT': ssim(E), 'SSIM U-Net': ssim(R)}


def style(ax, title='', small=False):
    ax.set_title(title, fontsize=11 if small else 13)
    ax.set_xlim(0.15, 1.03)
    ax.set_ylim(3, 94)
    ax.set_xticks([0.215, 0.5, 0.75, 0.9, 0.997])
    ax.set_xticklabels(['0.22', '0.5', '0.75', '0.9', '1.0'], fontsize=9 if small else 11)
    ax.set_yticks([8, 30, 50, 70, 89])
    ax.tick_params(labelsize=9 if small else 11)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(args.out, name), dpi=170, facecolor='white')
    plt.close(fig)
    print('wrote', name)


# 1. error maps: spin (top) and inclination (bottom), three regressors x two inputs
cols = [('CNN', 'EHT-style'), ('Spline', 'EHT-style'), ('Neural', 'EHT-style'),
        ('CNN', 'U-Net recovered'), ('Spline', 'U-Net recovered'), ('Neural', 'U-Net recovered')]
fig, axs = plt.subplots(2, 6, figsize=(18, 6.2), sharex=True, sharey=True, constrained_layout=True)
for j, key in enumerate(cols):
    s0 = axs[0, j].scatter(y[:, 0], y[:, 1], c=err[key][:, 0], s=80, marker='s', cmap='viridis', norm=LogNorm(1e-4, 1e-1), edgecolor='none')
    s1 = axs[1, j].scatter(y[:, 0], y[:, 1], c=err[key][:, 1], s=80, marker='s', cmap='viridis', norm=LogNorm(1e-2, 1e1), edgecolor='none')
    style(axs[0, j], f'{key[0]}, {key[1]}', small=True)
    style(axs[1, j], small=True)
for i in (0, 1):
    axs[i, 0].set_ylabel('True inclination (°)')
for j in range(6):
    axs[1, j].set_xlabel('True spin')
fig.colorbar(s0, ax=axs[0, :], shrink=0.9, label='Spin |error|')
fig.colorbar(s1, ax=axs[1, :], shrink=0.9, label='Inclination |error| (°)')
fig.suptitle('Parameter error across the grid, 94 test images (shared color scale per row)', fontsize=12)
save(fig, 'error_maps.png')

# 2. fidelity maps
fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.9), sharex=True, sharey=True, constrained_layout=True)
sc = axs[0].scatter(y[:, 0], y[:, 1], c=FID['PSNR EHT'], s=95, marker='s', cmap='viridis', norm=Normalize(25, 50), edgecolor='none')
axs[1].scatter(y[:, 0], y[:, 1], c=FID['PSNR U-Net'], s=95, marker='s', cmap='viridis', norm=Normalize(25, 50), edgecolor='none')
fig.colorbar(sc, ax=axs[:2], shrink=0.9, label='PSNR (dB)')
sc2 = axs[2].scatter(y[:, 0], y[:, 1], c=FID['SSIM EHT'], s=95, marker='s', cmap='viridis', norm=Normalize(0.86, 1), edgecolor='none')
axs[3].scatter(y[:, 0], y[:, 1], c=FID['SSIM U-Net'], s=95, marker='s', cmap='viridis', norm=Normalize(0.86, 1), edgecolor='none')
fig.colorbar(sc2, ax=axs[2:], shrink=0.9, label='SSIM')
for ax, t in zip(axs, ('EHT-style input, PSNR (dB)', 'U-Net recovery, PSNR (dB)', 'EHT-style input, SSIM', 'U-Net recovery, SSIM')):
    style(ax, t, small=True)
    ax.set_xlabel('True spin')
axs[0].set_ylabel('True inclination (°)')
fig.suptitle('Image fidelity across the grid, 94 test images', fontsize=12)
save(fig, 'fidelity_maps.png')

# 3. three panels: PSNR, CNN and SFI inclination error after recovery
fig, axs = plt.subplots(1, 3, figsize=(15, 5.3), sharey=True, constrained_layout=True)
s0 = axs[0].scatter(y[:, 0], y[:, 1], c=FID['PSNR U-Net'], s=125, marker='s', cmap='Blues', norm=Normalize(40, 52), edgecolor='none')
style(axs[0], 'U-Net PSNR (dB)')
errnorm = LogNorm(0.3, 15)
axs[1].scatter(y[:, 0], y[:, 1], c=err[('CNN', 'U-Net recovered')][:, 1], s=125, marker='s', cmap='YlOrRd', norm=errnorm, edgecolor='none')
style(axs[1], 'CNN inclination error (°)')
s2 = axs[2].scatter(y[:, 0], y[:, 1], c=err[('Spline', 'U-Net recovered')][:, 1], s=125, marker='s', cmap='YlOrRd', norm=errnorm, edgecolor='none')
style(axs[2], 'Spline inclination error (°)')
for ax in axs:
    ax.set_xlabel('True spin')
axs[0].set_ylabel('True inclination (°)')
fig.colorbar(s0, ax=axs[0], shrink=0.9, pad=0.03)
cb = fig.colorbar(s2, ax=axs[2], shrink=0.9, pad=0.03)
cb.ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10]))
cb.ax.yaxis.set_major_formatter(FixedFormatter(['0.3', '1', '3', '10']))
cb.ax.minorticks_off()
fig.suptitle('After U-Net recovery. Each square is one of the 94 test images. Darker blue = closer to the clean image; darker red = larger error.', fontsize=12)
save(fig, 'grid_patterns_three_panel.png')

# 4. extrapolation sketch
spins = np.linspace(0.01, 0.99, 25) ** (1 / 3)
incs = np.degrees(np.arccos(np.linspace(0.01, 0.99, 25)))


def edge(vals, j0, j1):
    a = (vals[j0 - 1] + vals[j0]) / 2 if j0 > 0 else vals[j0]
    b = (vals[j1] + vals[j1 + 1]) / 2 if j1 < 24 else vals[j1]
    return a, b


panels = [('Central training block', args.extrapolation)]
if os.path.exists(args.extrapolation_shifted):
    panels.append(('Shifted training block', args.extrapolation_shifted))
fig, axs = plt.subplots(1, len(panels), figsize=(6.3 * len(panels), 5.6), sharey=True, squeeze=False)
for ax, (title, path) in zip(axs[0], panels):
    s = pd.read_csv(path)
    s = s[s.method == 'thin_plate']                       # one row per simulation
    ir = s[s.region == 'in_range']
    xa, xb = edge(spins, ir.j_a.min(), ir.j_a.max())
    ya, yb = sorted(edge(incs, ir.j_inc.min(), ir.j_inc.max()))
    ax.add_patch(Rectangle((xa, ya), xb - xa, yb - ya, facecolor='#B9DCDD', edgecolor='#5FA9AC', lw=1.5, zorder=0))
    ax.text((xa + xb) / 2, (ya + yb) / 2, 'training\nblock', ha='center', va='center', fontsize=14, zorder=1)
    far = s[s.region == 'far_both']
    oth = s[(s.region != 'far_both') & (s.region != 'in_range')]
    ax.scatter(oth.spin, oth.inclination_deg, s=30, color='#9AA0AE', alpha=0.75, label='other test images', zorder=2)
    ax.scatter(far.spin, far.inclination_deg, s=44, color='#E8892B', edgecolor='#1B2236', lw=0.6, label=f'far outside both axes (n = {len(far)})', zorder=3)
    style(ax, title)
    ax.set_xlabel('True spin')
axs[0, 0].set_ylabel('True inclination (°)')
h, l = axs[0, -1].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.035))
fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.text(0.5, 0.008, 'Block edges are drawn from the region labels of the in-range test images (approximate).', ha='center', fontsize=9)
save(fig, 'extrapolation_sketch.png')
