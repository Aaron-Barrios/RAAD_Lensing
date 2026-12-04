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
| `results/handout/predictions.npz` | Held-out benchmark predictions (94 test simulations) |
| `results/handout/scores.json` | Reference MAE, PSNR and SSIM from the benchmark run |
| `results/handout/observed_predictions.json` | CNN, spline and whitened neural estimates for M87\* and Sgr A\* |
| `results/eht-extrapolation/central/predictions.csv` | Extrapolation predictions, central training rectangle, EHT-style inputs |
| `results/eht-extrapolation/shifted/predictions.csv` | Extrapolation predictions, shifted training rectangle, EHT-style inputs |

## Run

From the repository root:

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

- `scoring/results/scorecard_tables.tex`: LaTeX tables (needs `booktabs`)
- `scoring/results/scorecard_results.csv`: every number in long form
- `scoring/results/scorecard_macros.tex`: the numeric macros used in `paper.tex` (`\cnnEhtSpin`, `\forwardEhtInclination`, `\stressrows`, and so on), so the paper can `\input` this file. The two buffered-gap rows of `\stressrows` are placeholders until the gap results are scored.

Before it writes anything, the script checks its MAEs against `scores.json` for every model and
input pair that file contains (printing OK or WARN), and checks that its PSNR and SSIM replicate the
benchmark's. It stops if the PSNR or SSIM check fails.

## Other scripts

Both run from the repository root and read the same benchmark outputs.

```
python scoring/make_figures.py --predictions results/handout/predictions.npz \
  --extrapolation results/eht-extrapolation/central/predictions.csv \
  --extrapolation-shifted results/eht-extrapolation/shifted/predictions.csv \
  --out scoring/results/figures

python scoring/image_analysis.py --predictions results/handout/predictions.npz --out scoring/results
```

- `make_figures.py` writes `error_maps.png`, `fidelity_maps.png`, `grid_patterns_three_panel.png` and `extrapolation_sketch.png`.
- `image_analysis.py` writes `image_analysis.csv`: how well the EHT-style input and the U-Net recovery preserve simple image features (flux, centroid, size, ring radius, left-right asymmetry), and the signed inclination error of each regressor after recovery. It assumes the 64 × 64 grid spans 40 gravitational radii, as in `generating_images.ipynb`.

## Models scored

| Name in the scorecard | Saved identifier | Notes |
|---|---|---|
| CNN | `cnn_*` | Three seeds. Each seed is scored, then the results are averaged. |
| Spline forward inversion (SFI) | `spline_forward_*` (handout benchmark), `thin_plate` (extrapolation files) | One prediction per image. |
| Whitened neural forward inversion | `neural_forward_*` (handout benchmark) | Three seeds. The scorecard reports both the per-seed average and the MAE of the seed-averaged prediction ("ensemble-first"), because `scores.json` uses the latter for this model and the former for the CNN. |
| Neural grid search | `neural_forward` (extrapolation files) | Also scored with its bounded and tangent variants. Not the same estimator as the whitened neural model. |
| U-Net | `recovered` images | Scored on image fidelity only (PSNR, SSIM, and image features). |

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
- **PSNR and SSIM**: intensities divided by the saved scale 0.017853472381830215, data range 1,
  SSIM with an 11 × 11 Gaussian window (σ = 1.5) averaged over the 54 × 54 interior.
- **Observed sources**: z = (prediction − published value) / published uncertainty. This is a
  consistency check only. The true parameters are unknown, and published Sgr A\* spins disagree.

## Caveats

- The skill baseline is the median of the whole 25 × 25 grid, not of the 437 training images.
- Bootstrap intervals treat test images as independent. Neighboring grid points are correlated.
- Inside the grid, test images lie between training images, so these scores measure
  interpolation. The extrapolation tables are the separate test of generalization.
- In the extrapolation tables, "far both" means at least three grid steps beyond the training
  rectangle on both axes (64 simulations per rectangle).

## AI acknowledgment

This script and document were prepared with the assistance of Claude (Anthropic). The author
chose the scoring metrics and directed the content. Claude wrote the code and this document.
The author is responsible for the final content.
