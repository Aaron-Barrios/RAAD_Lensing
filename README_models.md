# Benchmark the trained RAAD Lensing models

The direct CNN and spline forward inversion estimate dimensionless spin and inclination in degrees. A U-Net recovers an image from an EHT-style reconstruction. The benchmark evaluates the same fixed estimators before and after recovery on 94 held-out simulations.

## Run the benchmark

From the repository root, install NumPy, SciPy, Matplotlib, and PyTorch. The example uses PowerShell and Python 3.13. On macOS or Linux, use the environment's `bin/python`.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install numpy scipy matplotlib torch==2.9.1
.venv/Scripts/python.exe -m regression.benchmark_models --out data/model-benchmark --observed
```

Choose a fresh output directory. The simulations are in [data/dataset.zip](data/dataset.zip). The optional observed-image run reads [M87*](data/m87_101.npz) and [Sgr A*](data/sgra_097_avg.npz) from the same data directory. To use data at another location, pass the directory with `--data-dir`.

The benchmark checks the hashes in [restoration_config.json](models/handout/restoration_config.json) and recreates the split with seed 2026. It writes [scores.json](results/handout/scores.json), [predictions.npz](results/handout/predictions.npz), and, with `--observed`, [observed_predictions.json](results/handout/observed_predictions.json). The archive records IDs, labels, original-intensity images, and predictions. The target axis is `[spin, inclination_deg]`. Spline arrays have shape `(94, 2)`. The CNN and whitened neural arrays have shape `(3, 94, 2)` in saved seed order.

| Regressor | Input | Spin MAE | Inclination MAE |
| --- | --- | ---: | ---: |
| CNN | EHT-style | 0.00179 | 0.172° |
| CNN | U-Net recovery | 0.04471 | 5.996° |
| Spline forward inversion | EHT-style | 0.00146 | 0.136° |
| Spline forward inversion | U-Net recovery | 0.01966 | 2.854° |
| Whitened neural forward inversion | EHT-style | 0.00093 | 0.059° |
| Whitened neural forward inversion | U-Net recovery | 0.01862 | 1.493° |

| Compared with the paired clean image | Mean PSNR | Mean SSIM |
| --- | ---: | ---: |
| EHT-style input | 32.56 dB | 0.9234 |
| U-Net recovery | 46.91 dB | 0.9886 |

The CNN averages errors across images and seeds. The spline makes one prediction per image. The whitened neural benchmark averages the three seed predictions for each image and then computes MAE. The restoration metrics use the saved training intensity scale and data range 1. Mean PSNR averages per-image dB scores.

## Run inference

Use batches of finite `float32` images shaped `(N, 64, 64)`, with the archive's orientation and intensity units. The U-Net returns images in original intensity units. The spline loads its catalog and caches its search index on first use.

```python
import numpy as np
import torch
from regression.benchmark_models import HandoutModels

torch.set_num_threads(1)
models = HandoutModels()
with np.load("data/m87_101.npz") as source:
    images = source["image"].astype(np.float32)[None]

recovered = models.restore(images)
print(models.spline_forward(images)[0])      # [spin, inclination_deg]
print(models.spline_forward(recovered)[0])
print(models.cnn(images)[:, 0])             # one estimate per CNN seed
```

On M87* the spline gives (0.924, 9.74°) on the observed image and (0.856, 10.14°) after recovery. For Sgr A* it gives (0.833, 8.11°) and (0.854, 8.11°), respectively. Both Sgr A* estimates land at the catalog's lower inclination bound. The observed sources lack independently known labels and paired clean references.

## Model names and saved identifiers

| Display name | Saved identifier | What the estimator does |
| --- | --- | --- |
| **Spline forward inversion** | `thin_plate` (search studies), `spline_forward_*` (handout benchmark) | A thin-plate radial basis spline maps parameters to 24 PCA scores. The random-split catalog has 401 × 401 candidate parameter pairs and uses Euclidean distance after validation selected equal PCA weights. Inference returns the closest catalog point. |
| **Whitened neural forward inversion** | `neural_forward_*` (handout benchmark), `neural_forward_[012]_whitened.npz` (catalogs) | Three MLPs predict PCA scores. Training-residual whitening defines the metric for bounded local refinement. Available as `HandoutModels.whitened_neural_forward()`. The earlier `HandoutModels.neural_forward()` name is an alias. |
| **Neural grid search** | `neural_forward` (older search CSVs), `forward_mlp` (earlier comparisons) | An MLP predicts PCA scores and grid search returns the closest template. The extrapolation study also reports bounded and tangent variants. |

The paper and handout use **spline inversion** as a short label. The quartic hybrid is a separate earlier estimator.

## Catalog and split provenance

- The [spline catalog](models/handout/thin_plate_catalog.npz) stores grid coordinates, templates, the training PCA projection, feature weights, and the conversion to spin and degrees. The [spline configuration](models/handout/thin_plate_config.json) records file and data hashes, training parameter bounds, and all nine validation scores. The selected random-split smoothing is 0.001. The input pipeline crops the central 40 × 40 pixels and averages 2 × 2 blocks before applying PCA. [Fitting and catalog selection](regression/interpolation_search.py)
- The 94 random-holdout spline predictions replay exactly against the original EHT-style interpolation run. Each test simulation contributes one archived EHT-style reconstruction. [Random holdout scores](results/handout/scores.json)
- Each buffered gap withholds an interior range of one parameter. The archived files contain paired CNN and spline predictions on 75 test IDs per split. [Spin gap](results/eht-gap/spin_gap/predictions.csv) · [Inclination gap](results/eht-gap/inclination_gap/predictions.csv)
- The exterior comparison refits each estimator for each training rectangle. The bounded catalog searches the training rectangle and the extended catalog searches toward physical limits. The paper and handout focus on 64 cases per rectangle at least three simulation grid levels beyond both axes. [Central predictions](results/eht-extrapolation/central/predictions.csv) · [Shifted predictions](results/eht-extrapolation/shifted/predictions.csv) · [Extrapolation runner](regression/eht_extrapolation.py)
