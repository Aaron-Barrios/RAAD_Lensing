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
for nm, key in (('CNN', 'cnn'), ('SFI', 'spline_forward'), ('NFI', 'neural_forward')):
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


# ---------------------------------------------------------------- fidelity and error by group
from scipy.signal import convolve2d
SC = 0.017853472381830215                         # saved training intensity scale (restoration_config.json)
Cs, Es, Rs = C / SC, E / SC, R / SC
gk = np.exp(-(np.arange(-5, 6)[:, None] ** 2 + np.arange(-5, 6)[None, :] ** 2) / (2 * 1.5 ** 2))
gk /= gk.sum()


def psnr(A):
    return 10 * np.log10(1 / np.maximum(((A - Cs) ** 2).mean(axis=(1, 2)), 1e-20))


def ssim(A):
    c1, c2, out = 0.01 ** 2, 0.03 ** 2, []
    for a, b in zip(Cs, A):
        f = lambda im: convolve2d(im, gk, mode='valid')
        ma, mb = f(a), f(b)
        va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
        out.append((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean())
    return np.array(out)


FID = {'EHT-style': (psnr(Es), ssim(Es)), 'U-Net': (psnr(Rs), ssim(Rs))}
spin_third = np.digitize(y[:, 0], np.percentile(y[:, 0], [33.3, 66.7]))
print('\nMean fidelity by inclination third (PSNR dB / SSIM), EHT-style then U-Net:')
for t, g_ in enumerate(GROUPS):
    m = third == t
    for v, (p, s) in FID.items():
        add('fidelity-by-inclination-third', f'{g_} | {v}', 'mean_PSNR', p[m].mean())
        add('fidelity-by-inclination-third', f'{g_} | {v}', 'mean_SSIM', s[m].mean())
    print(f'  {g_:5s} ' + '   '.join(f'{v}: {FID[v][0][m].mean():.2f} / {FID[v][1][m].mean():.4f}' for v in FID))
logpeak = np.log(C.max(axis=(1, 2)))
for v in FID:
    for nm, x in (('inclination', inc), ('log clean peak', logpeak)):
        M_ = np.column_stack([np.ones(len(x)), x])
        res = FID[v][0] - M_ @ np.linalg.lstsq(M_, FID[v][0], rcond=None)[0]
        add('psnr-explained', f'{v} | {nm}', 'R2', 1 - (res ** 2).sum() / ((FID[v][0] - FID[v][0].mean()) ** 2).sum())
    add('psnr-explained', v, 'spearman_vs_inclination', spearmanr(FID[v][0], inc)[0])
dark = Cs < 0.01 * Cs.max(axis=(1, 2), keepdims=True)
add('dark-pixels', 'clean image', 'fraction_below_1pct_of_peak', dark.mean())
for v, A in (('EHT-style', Es), ('U-Net', Rs)):
    se = (A - Cs) ** 2
    add('dark-pixels', v, 'share_of_squared_error_from_dark_pixels', ((se * dark).sum(axis=(1, 2)) / se.sum(axis=(1, 2))).mean())
print(f"\nDark pixels (<1% of the clean peak): {100 * dark.mean():.0f}% of the image; share of squared error from them: " +
      ', '.join(f"{v} {100 * rows[-1 - i]['value']:.0f}%" for i, v in enumerate(('U-Net', 'EHT-style'))))

models = {'CNN': 'cnn', 'SFI': 'spline_forward', 'NFI': 'neural_forward'}
print('\nMean |error| by group, after U-Net recovery: spin | inclination (deg)')
for nm, key in models.items():
    for view in ('eht', 'recovered'):
        P = d[f'{key}_{view}']
        e = np.abs((P if P.ndim == 3 else P[None]) - y[None]).mean(axis=0)
        for gname, gid in (('inclination', third), ('spin', spin_third)):
            for t, g_ in enumerate(GROUPS):
                m = gid == t
                add(f'error-by-{gname}-third', f'{nm} | {view} | {g_}', 'spin_MAE', e[m, 0].mean())
                add(f'error-by-{gname}-third', f'{nm} | {view} | {g_}', 'inc_MAE', e[m, 1].mean())
        add('error-vs-truth', f'{nm} | {view}', 'spearman_inc_error_vs_true_inclination', spearmanr(e[:, 1], inc)[0])
        add('error-vs-truth', f'{nm} | {view}', 'spearman_spin_error_vs_true_spin', spearmanr(e[:, 0], y[:, 0])[0])
        add('error-vs-truth', f'{nm} | {view}', 'spearman_inc_error_vs_unet_psnr', spearmanr(e[:, 1], FID['U-Net'][0])[0])
        if view == 'recovered':
            print(f'  {nm:4s} by inclination third: spin ' + ' '.join(f'{e[third == t, 0].mean():.4f}' for t in range(3)) +
                  ' | incl ' + ' '.join(f'{e[third == t, 1].mean():.2f}' for t in range(3)) +
                  '   by spin third: spin ' + ' '.join(f'{e[spin_third == t, 0].mean():.4f}' for t in range(3)))

with open(os.path.join(args.out, 'image_analysis.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['section', 'item', 'metric', 'value'])
    w.writeheader()
    w.writerows(rows)
print('\nwrote image_analysis.csv')
