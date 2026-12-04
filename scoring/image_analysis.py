"""Image-feature and bias analysis for the U-Net recovery.

Measures how well the EHT-style input and the U-Net recovery preserve simple image features
(total flux, centroid, RMS size, ring radius, left-right brightness asymmetry), and whether the
regressors' errors after recovery are one-sided. Writes a long-form CSV and prints a summary.

Usage (from the repository root):
  python scoring/image_analysis.py --predictions results/handout/predictions.npz --out scoring/results

Assumptions: the 64 x 64 grid spans 40 gravitational radii (0.625 per pixel), as in
generating_images.ipynb. Asymmetry is (right - left) / (right + left) with the image split at the
vertical midline; in these simulations the left side is brighter in every image, so it is negative.
The three groups are thirds of the true inclination of the 94 test images.
"""
import argparse, csv, os
import numpy as np
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument('--predictions', default='results/handout/predictions.npz')
ap.add_argument('--out', default='scoring/results')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

d = np.load(args.predictions)
y = d['targets']
C, E, R = [d[k].astype(float) for k in ('clean', 'eht', 'recovered')]
N, PIX = 64, 40 / 64
yy, xx = np.mgrid[:N, :N]
X, Y = (xx - (N - 1) / 2) * PIX, (yy - (N - 1) / 2) * PIX
RAD = np.hypot(X, Y)
bins = np.arange(0, N / 2 * PIX, 0.25)
bin_idx = np.digitize(RAD.ravel(), bins)


def features(img):
    I = np.clip(img, 0, None)
    tot = I.sum()
    cx, cy = (I * X).sum() / tot, (I * Y).sum() / tot
    rms = np.sqrt((I * ((X - cx) ** 2 + (Y - cy) ** 2)).sum() / tot)
    prof = np.array([I.ravel()[bin_idx == k].mean() if (bin_idx == k).any() else 0 for k in range(1, len(bins))])
    k = int(prof.argmax())
    if 0 < k < len(prof) - 1:                                   # sub-pixel peak of the azimuthal profile
        a, b, c = prof[k - 1], prof[k], prof[k + 1]
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    left, right = I[:, :N // 2].sum(), I[:, N // 2:].sum()
    return dict(flux=tot, centroid_x=cx, centroid_y=cy, rms_size=rms, ring_radius=(k + 0.5) * 0.25,
                asymmetry=(right - left) / (right + left))


F = {nm: {k: np.array([features(im)[k] for im in A]) for k in features(C[0])} for nm, A in (('clean', C), ('eht', E), ('recovered', R))}
inc = y[:, 1]
third = np.digitize(inc, np.percentile(inc, [33.3, 66.7]))
GROUPS = ['low', 'mid', 'high']
rows = []


def add(section, item, metric, value):
    rows.append(dict(section=section, item=item, metric=metric, value=value))


print('Feature error against the clean image (median absolute error; EHT-style / U-Net recovery):')
for k in F['clean']:
    ee, er = np.abs(F['eht'][k] - F['clean'][k]), np.abs(F['recovered'][k] - F['clean'][k])
    add('feature-error', k, 'median_abs_error_eht', np.median(ee))
    add('feature-error', k, 'median_abs_error_unet', np.median(er))
    add('feature-error', k, 'unet_closer_fraction', (er < ee).mean())
    print(f'  {k:12s} {np.median(ee):8.4f} / {np.median(er):8.4f}   U-Net closer on {100 * (er < ee).mean():.0f}% of images')

print('\nMean |asymmetry| by inclination third (clean / EHT-style / U-Net):')
for t, nm in enumerate(GROUPS):
    m = third == t
    v = [np.abs(F[s]['asymmetry'][m]).mean() for s in ('clean', 'eht', 'recovered')]
    for s, x in zip(('clean', 'eht', 'recovered'), v):
        add('asymmetry', f'{nm} | {s}', 'mean_abs_asymmetry', x)
    print(f'  {nm:5s} ' + ' / '.join(f'{x:.3f}' for x in v))
rho = spearmanr(np.abs(F['clean']['asymmetry']), inc)[0]
add('asymmetry', 'clean image vs true inclination', 'spearman', rho)
print(f'Spearman(|asymmetry|, true inclination) = {rho:+.2f}  (asymmetry is nearly a function of inclination here)')

print('\nSigned inclination error (prediction - truth) after recovery, by inclination third, and share overestimated:')
for nm, key in (('CNN', 'cnn'), ('SFI', 'spline_forward')):
    for view in ('eht', 'recovered'):
        P = d[f'{key}_{view}']
        P = (P if P.ndim == 3 else P[None]).mean(axis=0)
        b = P[:, 1] - y[:, 1]
        for t, g in enumerate(GROUPS):
            m = third == t
            add('inclination-bias', f'{nm} | {view} | {g}', 'mean_signed_error_deg', b[m].mean())
            add('inclination-bias', f'{nm} | {view} | {g}', 'fraction_overestimated', (b[m] > 0).mean())
        print(f'  {nm:4s} {view:9s} ' + ' '.join(f'{b[third == t].mean():+.2f}' for t in range(3)) +
              '   overestimated: ' + ' '.join(f'{(b[third == t] > 0).mean():.2f}' for t in range(3)))

with open(os.path.join(args.out, 'image_analysis.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['section', 'item', 'metric', 'value'])
    w.writeheader()
    w.writerows(rows)
print('\nwrote image_analysis.csv')
