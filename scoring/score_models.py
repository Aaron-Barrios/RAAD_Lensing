"""Scorecard for the RAAD Lensing benchmark outputs.

Reads the files published in the repo (predictions.npz, scores.json, the
extrapolation predictions CSV, observed_predictions.json) and writes
  scorecard_tables.tex   LaTeX tables for the paper
  scorecard_results.csv  every number in long form

Usage:
  python score_models.py --predictions predictions.npz --scores scores.json \
      --extrapolation predictions.csv --observed observed_predictions.json --out .

Definitions (all on the 94 held-out test simulations unless stated):
  MAE      mean |error| over images and, for the CNN, over the three seeds
  R2       1 - SS_res / SS_tot using the test labels' mean (CNN: mean over seeds)
  skill    1 - MAE / MAE of a constant predictor at the grid median
           (spin 0.794, inclination 60 deg); 0 = no better than that, 1 = perfect
  p95      95th percentile of the seed-averaged per-image absolute error
  within   fraction of (image, seed) pairs with |error| below the tolerance
  95% CI   percentile bootstrap over images (10,000 resamples, seed 0)
"""
import argparse, csv, json, os
import numpy as np
import pandas as pd
from scipy.signal import convolve2d

ap = argparse.ArgumentParser()
ap.add_argument('--predictions', default='predictions.npz')
ap.add_argument('--scores', default='scores.json')
ap.add_argument('--extrapolation', default='predictions.csv', help='central-rectangle predictions CSV')
ap.add_argument('--extrapolation-shifted', default=None, help='shifted-rectangle predictions CSV (optional)')
ap.add_argument('--observed', default='observed_predictions.json')
ap.add_argument('--out', default='.')
args = ap.parse_args()

B = 10000
TOL = (0.01, 1.0)               # spin, inclination (deg)
INT_SCALE = 0.017853472381830215  # saved intensity scale (restoration_config.json)
rng = np.random.default_rng(0)
rows = []                        # long-form results


def add(section, item, metric, value, lo='', hi=''):
    rows.append(dict(section=section, item=item, metric=metric, value=value, ci_lo=lo, ci_hi=hi))


def boot(per_item, n_boot=B):
    idx = rng.integers(0, len(per_item), (n_boot, len(per_item)))
    return np.percentile(per_item[idx].mean(axis=1), [2.5, 97.5])


# ------------------------------------------------------------------ in-grid
d = np.load(args.predictions)
y = d['targets']
ids = d['ids']
sc = json.load(open(args.scores))
spins = np.linspace(0.01, 0.99, 25) ** (1 / 3)
incs = np.degrees(np.arccos(np.linspace(0.01, 0.99, 25)))
assert np.allclose(y[:, 0], spins[ids // 25]) and np.allclose(y[:, 1], incs[ids % 25]), 'labels do not match ids'
BASE = np.array([np.median(spins), np.median(incs)])

models = {
    ('CNN', 'EHT-style'): d['cnn_eht'],
    ('CNN', 'U-Net recovered'): d['cnn_recovered'],
}
check = {('CNN', 'EHT-style'): 'cnn_eht', ('CNN', 'U-Net recovered'): 'cnn_recovered'}

for prefix, forward_name, observed_key in (
    ('spline_forward', 'Spline inversion', 'spline_forward'),
    ('neural_forward', 'Whitened neural inversion', 'neural_forward_mean'),
    ('hybrid', 'Quartic hybrid', 'hybrid'),
):
    if f'{prefix}_eht' in d:
        break
else:
    raise ValueError('No supported forward estimator in the prediction archive.')

for view, label in (('eht', 'EHT-style'), ('recovered', 'U-Net recovered')):
    key = f'{prefix}_{view}'
    prediction = d[key]
    # The archived whitened benchmark scores the ensemble prediction once per image.
    if prefix == 'neural_forward':
        prediction = prediction.mean(axis=0)
    models[forward_name, label] = prediction[None]
    check[forward_name, label] = key
models['Median predictor', 'constant'] = np.broadcast_to(BASE, (1,) + y.shape)

R = {}
for key, P in models.items():
    err = np.abs(P - y[None])
    r = {}
    for t, nm in enumerate(['spin', 'inc']):
        e = err[..., t]
        per = e.mean(axis=0)
        ss_tot = ((y[:, t] - y[:, t].mean()) ** 2).sum()
        r[nm + '_mae'] = e.mean()
        r[nm + '_r2'] = (1 - ((P[..., t] - y[None, :, t]) ** 2).sum(axis=1) / ss_tot).mean()
        r[nm + '_p95'] = np.percentile(per, 95)
        r[nm + '_within'] = (e < TOL[t]).mean()
        r[nm + '_ci'] = boot(per)
    R[key] = r
for key, r in R.items():
    for nm in ['spin', 'inc']:
        r[nm + '_skill'] = 1 - r[nm + '_mae'] / R[('Median predictor', 'constant')][nm + '_mae']
for key, name in check.items():          # must match the team's scores.json
    assert abs(R[key]['spin_mae'] - sc[name][0]) < 1e-9 and abs(R[key]['inc_mae'] - sc[name][1]) < 1e-9, key
print('MAE matches scores.json for all four model/input pairs.')

for (m, inp), r in R.items():
    item = f'{m} | {inp}'
    for nm in ['spin', 'inc']:
        add('in-grid', item, nm + '_MAE', r[nm + '_mae'], *r[nm + '_ci'])
        for k in ['r2', 'skill', 'p95', 'within']:
            add('in-grid', item, f'{nm}_{k}', r[f'{nm}_{k}'])

# paired CNN vs forward inversion differences
cnn_e = np.abs(d['cnn_eht'] - y[None]).mean(axis=0)
forward_e = np.abs(models[forward_name, 'EHT-style'][0] - y)
for t, nm in enumerate(['spin', 'inc']):
    diff = forward_e[:, t] - cnn_e[:, t]
    lo, hi = boot(diff)
    add('in-grid', f'{forward_name} minus CNN | EHT-style', nm + '_MAE_diff', diff.mean(), lo, hi)

# image quality, following the write-up definitions
C, E, Rr = d['clean'] / INT_SCALE, d['eht'] / INT_SCALE, d['recovered'] / INT_SCALE
g = np.exp(-(np.arange(-5, 6)[:, None] ** 2 + np.arange(-5, 6)[None, :] ** 2) / (2 * 1.5 ** 2))
g /= g.sum()


def psnr(a, b):
    mse = np.square(a.astype(np.float64) - b).mean(axis=(1, 2))
    return -10 * np.log10(np.maximum(mse, 1e-20))


def ssim(a, b):
    c1, c2, out = 0.01 ** 2, 0.03 ** 2, []
    for x, z in zip(a, b):
        f = lambda im: convolve2d(im, g, mode='valid')
        mx, mz = f(x), f(z)
        vx, vz, cxz = f(x * x) - mx ** 2, f(z * z) - mz ** 2, f(x * z) - mx * mz
        out.append((((2 * mx * mz + c1) * (2 * cxz + c2)) / ((mx ** 2 + mz ** 2 + c1) * (vx + vz + c2))).mean())
    return np.array(out)


Q = {}
for name, X in [('EHT-style input', E), ('U-Net recovery', Rr)]:
    p, s = psnr(C, X), ssim(C, X)
    Q[name] = dict(psnr=p.mean(), psnr_ci=boot(p), psnr_p5=np.percentile(p, 5),
                   ssim=s.mean(), ssim_ci=boot(s), ssim_min=s.min())
    add('image-quality', name, 'PSNR_mean', p.mean(), *Q[name]['psnr_ci'])
    add('image-quality', name, 'PSNR_p5', Q[name]['psnr_p5'])
    add('image-quality', name, 'SSIM_mean', s.mean(), *Q[name]['ssim_ci'])
    add('image-quality', name, 'SSIM_min', s.min())
for label, view in (('EHT-style input', 'eht'), ('U-Net recovery', 'restored')):
    np.testing.assert_allclose([Q[label]['psnr'], Q[label]['ssim']], sc['image_quality'][view],
                               rtol=0, atol=1e-6, err_msg=label)
print('PSNR/SSIM replicate scores.json.')

# ------------------------------------------------------------ extrapolation
METHODS = ['cnn', 'thin_plate', 'neural_forward', 'neural_tangent', 'thin_plate_bounded', 'neural_forward_bounded']
LABEL = {'cnn': 'CNN', 'thin_plate': 'Spline inversion (extended)', 'neural_forward': 'Neural grid search (extended)',
         'neural_tangent': 'Neural grid search (tangent)', 'thin_plate_bounded': 'Spline inversion (bounded)',
         'neural_forward_bounded': 'Neural grid search (bounded)'}
REGIONS = ['in_range', 'near_both', 'far_both', 'mixed_both', 'far_spin', 'far_inclination']


def extrapolation_scores(path, tag):
    a = pd.read_csv(path)
    per = a.groupby(['method', 'region', 'simulation_id'])[['spin', 'inclination_deg',
                                                              'spin_abs_error', 'inclination_abs_error_deg']].mean().reset_index()
    out = {}
    for reg in REGIONS:
        sims = per[(per.method == 'cnn') & (per.region == reg)]
        b_s = np.abs(sims.spin - BASE[0]).mean()
        b_i = np.abs(sims.inclination_deg - BASE[1]).mean()
        for m in METHODS:
            gm = per[(per.method == m) & (per.region == reg)].sort_values('simulation_id')
            s, i = gm.spin_abs_error.values, gm.inclination_abs_error_deg.values
            out[(reg, m)] = dict(n=len(gm), spin=s.mean(), spin_ci=boot(s), spin_skill=1 - s.mean() / b_s,
                                 inc=i.mean(), inc_ci=boot(i), inc_skill=1 - i.mean() / b_i)
            e_ = out[(reg, m)]
            add(f'extrapolation-{tag}', f'{reg} | {m}', 'spin_MAE', e_['spin'], *e_['spin_ci'])
            add(f'extrapolation-{tag}', f'{reg} | {m}', 'inc_MAE', e_['inc'], *e_['inc_ci'])
            add(f'extrapolation-{tag}', f'{reg} | {m}', 'spin_skill', e_['spin_skill'])
            add(f'extrapolation-{tag}', f'{reg} | {m}', 'inc_skill', e_['inc_skill'])
    exterior = per[per.region == 'far_both'].set_index('simulation_id')
    columns = ['spin_abs_error', 'inclination_abs_error_deg']
    cnn = exterior.loc[exterior.method == 'cnn', columns]
    for method in ('thin_plate', 'neural_forward'):
        comparator = exterior.loc[exterior.method == method, columns]
        differences = cnn.subtract(comparator).to_numpy()
        if not np.isfinite(differences).all():
            raise ValueError(f'Missing matched far-both predictions in {tag} for {method}.')
        for diff, name in zip(differences.T, ('spin', 'inc'), strict=True):
            lo, hi = boot(diff)
            add(f'extrapolation-{tag}', f'far_both | CNN minus {method}', name + '_MAE_diff', diff.mean(), lo, hi)
    return out


EXT = {'central': extrapolation_scores(args.extrapolation, 'central')}
if args.extrapolation_shifted:
    EXT['shifted'] = extrapolation_scores(args.extrapolation_shifted, 'shifted')

# ---------------------------------------------------------- observed sources
obs = json.load(open(args.observed))['sources']
PUB = {'M87*': {'spin': (0.90, 0.05), 'inc': (17.2, 3.3)}, 'Sgr A*': {'spin': (0.90, 0.06)}}
OBS = []
for src, v in obs.items():
    for view, vname in [('observed', 'EHT image'), ('unet_recovered', 'U-Net recovery')]:
        for mdl, mname in [('cnn_mean', 'CNN'), (observed_key, forward_name)]:
            sp, inc = v[view][mdl]
            zs = (sp - PUB[src]['spin'][0]) / PUB[src]['spin'][1]
            zi = (inc - PUB[src]['inc'][0]) / PUB[src]['inc'][1] if 'inc' in PUB[src] else None
            OBS.append((src, mname, vname, sp, inc, zs, zi))
            add('observed', f'{src} | {mname} | {vname}', 'spin', sp)
            add('observed', f'{src} | {mname} | {vname}', 'inclination_deg', inc)
            add('observed', f'{src} | {mname} | {vname}', 'spin_z_vs_published', zs)
            if zi is not None:
                add('observed', f'{src} | {mname} | {vname}', 'inc_z_vs_published', zi)

# ------------------------------------------------------------------- output
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, 'scorecard_results.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)


def f(x, n):
    return f'{x:.{n}f}'


L = []
L.append('% Generated by score_models.py; requires booktabs.')
L.append('% Table 1: point metrics on the 94 held-out test simulations.')
L.append('\\begin{table}[h]\n\\centering\\small\n\\begin{tabular}{llrrrrrr}\n\\toprule')
L.append('& & \\multicolumn{3}{c}{Spin} & \\multicolumn{3}{c}{Inclination} \\\\')
L.append('\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}')
L.append('Model & Input & MAE & $R^2$ & Skill & MAE ($^\\circ$) & $R^2$ & Skill \\\\\n\\midrule')
for (m, inp), r in R.items():
    if m == 'Median predictor':
        L.append('\\midrule')
        L.append(f"Median predictor & constant & {f(r['spin_mae'],3)} & {f(r['spin_r2'],3)} & {f(r['spin_skill'],3)} & "
                 f"{f(r['inc_mae'],2)} & {f(r['inc_r2'],3)} & {f(r['inc_skill'],3)} \\\\")
    else:
        L.append(f"{m} & {inp} & {f(r['spin_mae'],5)} & {f(r['spin_r2'],4)} & {f(r['spin_skill'],3)} & "
                 f"{f(r['inc_mae'],3)} & {f(r['inc_r2'],4)} & {f(r['inc_skill'],3)} \\\\")
L.append('\\bottomrule\n\\end{tabular}')
L.append('\\caption{Parameter recovery on the 94 test simulations. Skill is $1-\\mathrm{MAE}/\\mathrm{MAE}_{\\mathrm{median}}$, '
         'where the reference predicts the grid median (spin 0.794, inclination $60^\\circ$). CNN values average three seeds.}')
L.append('\\label{tab:scorecard}\n\\end{table}\n')

L.append('% Table 2: uncertainty and tail errors.')
L.append('\\begin{table}[h]\n\\centering\\footnotesize\n\\begin{tabular}{llcrrcrr}\n\\toprule')
L.append('& & \\multicolumn{3}{c}{Spin} & \\multicolumn{3}{c}{Inclination} \\\\')
L.append('\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}')
L.append('Model & Input & MAE 95\\% CI & P95 & $<0.01$ & MAE 95\\% CI ($^\\circ$) & P95 ($^\\circ$) & $<1^\\circ$ \\\\\n\\midrule')
for (m, inp), r in R.items():
    if m == 'Median predictor':
        continue
    s, i = r['spin_ci'], r['inc_ci']
    L.append(f"{m} & {inp} & [{f(s[0],4)}, {f(s[1],4)}] & {f(r['spin_p95'],4)} & {f(r['spin_within'],2)} & "
             f"[{f(i[0],2)}, {f(i[1],2)}] & {f(r['inc_p95'],2)} & {f(r['inc_within'],2)} \\\\")
L.append('\\bottomrule\n\\end{tabular}')
L.append('\\caption{Percentile-bootstrap 95\\% intervals for the MAE over test images, 95th-percentile absolute error (P95), '
         'and the share of predictions within a tolerance of 0.01 in spin or $1^\\circ$ in inclination.}')
L.append('\\label{tab:uncertainty}\n\\end{table}\n')

L.append('% Table 3: image quality against the clean reference.')
L.append('\\begin{table}[h]\n\\centering\\small\n\\begin{tabular}{lcccc}\n\\toprule')
L.append('Image & PSNR (dB) & 5th pct (dB) & SSIM & Min SSIM \\\\\n\\midrule')
for name, q in Q.items():
    L.append(f"{name} & {f(q['psnr'],2)} [{f(q['psnr_ci'][0],2)}, {f(q['psnr_ci'][1],2)}] & {f(q['psnr_p5'],2)} & "
             f"{f(q['ssim'],4)} [{f(q['ssim_ci'][0],4)}, {f(q['ssim_ci'][1],4)}] & {f(q['ssim_min'],4)} \\\\")
L.append('\\bottomrule\n\\end{tabular}')
L.append('\\caption{Image fidelity on the 94 test simulations (mean with 95\\% bootstrap interval, then the 5th percentile of PSNR and the minimum SSIM).}')
L.append('\\label{tab:imagequality}\n\\end{table}\n')

L.append('% Table 4: extrapolation, far outside the training range on both axes, EHT-style inputs.')
L.append('\\begin{table}[h]\n\\centering\\footnotesize\n\\begin{tabular}{lcrcr}\n\\toprule')
L.append('Method & Spin MAE [95\\% CI] & Skill & Incl. MAE ($^\\circ$) [95\\% CI] & Skill \\\\')
for tag, EX in EXT.items():
    L.append('\\midrule')
    L.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{tag.capitalize()} training rectangle}}}} \\\\')
    for m in METHODS:
        e = EX[('far_both', m)]
        L.append(f"{LABEL[m]} & {f(e['spin'],3)} [{f(e['spin_ci'][0],3)}, {f(e['spin_ci'][1],3)}] & {f(e['spin_skill'],2)} & "
                 f"{f(e['inc'],2)} [{f(e['inc_ci'][0],2)}, {f(e['inc_ci'][1],2)}] & {f(e['inc_skill'],2)} \\\\")
L.append('\\bottomrule\n\\end{tabular}')
n = EXT['central'][('far_both', 'cnn')]['n']
L.append(f'\\caption{{Prediction far outside the training range on both axes ({n} simulations per rectangle), EHT-style inputs. '
         'Neural methods average three seeds; intervals bootstrap over simulations. Skill is relative to the grid-median predictor.}')
L.append('\\label{tab:extrapolation}\n\\end{table}\n')

L.append('% Table 5: observed sources compared with published values (consistency check, not accuracy).')
L.append('\\begin{table}[h]\n\\centering\\small\n\\begin{tabular}{lllrrrr}\n\\toprule')
L.append('Source & Model & Input & Spin & $z_a$ & Incl. ($^\\circ$) & $z_i$ \\\\\n\\midrule')
for src, mname, vname, sp, inc, zs, zi in OBS:
    zi_s = f'{zi:+.1f}' if zi is not None else '--'
    L.append(f"{src.replace('*','$^*$')} & {mname} & {vname} & {f(sp,3)} & {zs:+.1f} & {f(inc,2)} & {zi_s} \\\\")
L.append('\\bottomrule\n\\end{tabular}')
L.append('\\caption{Model outputs for M87$^*$ and Sgr~A$^*$ with the distance from the published value in units of its quoted '
         'uncertainty ($z$). Published spin: $0.90\\pm0.05$ (M87$^*$, twisted light) and $0.90\\pm0.06$ (Sgr~A$^*$, outflow); '
         'M87$^*$ jet angle $17.2^\\circ\\pm3.3^\\circ$. Published Sgr~A$^*$ spin values disagree, and the true parameters are unknown.}')
L.append('\\label{tab:observed}\n\\end{table}')
open(os.path.join(args.out, 'scorecard_tables.tex'), 'w').write('\n'.join(L) + '\n')
print('wrote scorecard_tables.tex and scorecard_results.csv in', os.path.abspath(args.out))
