# Scoring the benchmark outputs

`score_models.py` summarizes parameter accuracy for the CNN and spline inversion, image fidelity
before and after U-Net recovery, and the central and shifted extrapolation studies. It also
tabulates the observed estimates alongside comparisons with published values.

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
| `results/handout/observed_predictions.json` | Observed and recovered inputs for M87\* and Sgr A\* |

## Run

From the repository root, pass the published benchmark and extrapolation files.

```
python scoring/score_models.py \
  --predictions results/handout/predictions.npz \
  --scores results/handout/scores.json \
  --extrapolation results/eht-extrapolation/central/predictions.csv \
  --extrapolation-shifted results/eht-extrapolation/shifted/predictions.csv \
  --observed results/handout/observed_predictions.json \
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
- `spline_forward_*` identifies the spline in the random-holdout replay. `thin_plate` identifies
  its extended-search variant in the extrapolation files. Those files label the older neural
  grid searches `neural_forward`, `neural_tangent`, and `neural_forward_bounded`.
- The scorer can read earlier holdout archives if they are paired with their matching aggregate
  scores and observed predictions. Their `neural_forward_*` arrays represent whitened neural
  forward inversion, and their `hybrid_*` arrays represent the quartic hybrid.

## AI acknowledgment

This script and document were prepared with the assistance of Claude (Anthropic). The author
chose the scoring metrics and directed the content. The author is responsible for the final content.
