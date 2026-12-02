# Scoring the benchmark outputs

`score_models.py` turns the published benchmark outputs into one scorecard: parameter accuracy
(MAE, R², skill score, tail errors, bootstrap intervals), image fidelity (PSNR, SSIM),
extrapolation scores for the central and shifted training rectangles, and a consistency check
of the M87\* and Sgr A\* predictions against published values.

## Requirements

Python 3 with NumPy, SciPy and pandas:

```
pip install numpy scipy pandas
```

## Inputs (already in the repo)

| File | Contents |
|---|---|
| `<path>/predictions.npz` | Held-out benchmark predictions (94 test simulations) |
| `<path>/scores.json` | Reference MAE, PSNR and SSIM from the benchmark run |
| `<central-folder>/predictions.csv` | Extrapolation predictions, central training rectangle, EHT-style inputs |
| `<shifted-folder>/predictions.csv` | Extrapolation predictions, shifted training rectangle, EHT-style inputs |
| `<path>/observed_predictions.json` | CNN and hybrid estimates for M87\* and Sgr A\* |

## Run

From the repository root (replace the paths with the real locations):

```
python scoring/score_models.py \
  --predictions <path>/predictions.npz \
  --scores <path>/scores.json \
  --extrapolation <central-folder>/predictions.csv \
  --extrapolation-shifted <shifted-folder>/predictions.csv \
  --observed <path>/observed_predictions.json \
  --out scoring/results
```

`--extrapolation-shifted` is optional. The command writes:

- `scoring/results/scorecard_tables.tex`: LaTeX tables for the paper (needs `booktabs`)
- `scoring/results/scorecard_results.csv`: every number in long form

Before it writes anything, the script checks that its MAEs match `scores.json` for all four
model and input pairs and that its PSNR and SSIM match the benchmark's, and it stops if they
do not.

## Definitions

All on the 94 held-out test simulations unless stated.

- **MAE**: mean absolute error over images and, for the CNN, over its three seeds.
- **R²**: 1 − SS_res / SS_tot using the test labels' mean (CNN: mean over seeds).
- **Skill**: 1 − MAE / MAE of a constant predictor at the grid median (spin 0.794,
  inclination 60°). Zero means no better than that constant, one means perfect.
- **P95**: 95th percentile of the seed-averaged per-image absolute error.
- **Within**: fraction of (image, seed) pairs with absolute error below 0.01 in spin or 1° in inclination.
- **95% CI**: percentile bootstrap over images (extrapolation: over simulations), 10,000
  resamples, seed 0.
- **PSNR and SSIM**: as in the write-up, on intensities divided by the saved scale
  0.017853472381830215, data range 1, SSIM with an 11 × 11 Gaussian window (σ = 1.5).
- **Observed sources**: z = (prediction − published value) / published uncertainty. This is a
  consistency check only. The true parameters are unknown, and published Sgr A\* spins disagree.

## Caveats

- The skill baseline is the median of the whole 25 × 25 grid, not of the 437 training images.
- Bootstrap intervals treat test images as independent. Neighboring grid points are correlated.
- Inside the grid, test images lie between training images, so these scores measure
  interpolation. The extrapolation tables are the separate test of generalization.
- The extrapolation files contain the CNN and several forward-model search methods
  (`thin_plate`, `neural_forward`, `neural_tangent` and their bounded variants). The final
  quartic hybrid is not one of the methods in those files.

## AI acknowledgment

This script and document were prepared with the assistance of Claude (Anthropic). The author
chose the scoring metrics and directed the content. The author is responsible for the final content.
