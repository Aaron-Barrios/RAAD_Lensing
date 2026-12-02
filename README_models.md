# Benchmark the trained RAAD Lensing models

This guide benchmarks the U-Net, direct CNN, and neural forward inversion on the archived random holdout. Each input is a 64 × 64 intensity image. The U-Net recovers a cleaner image, and the CNN and neural forward inversion estimate dimensionless black hole spin and observer inclination in degrees. The benchmark runs on CPU and evaluates both estimators on the same EHT-style inputs before and after U-Net recovery.

## 1. Set up Python and get the evaluation data

Run commands from the `RAAD_Lensing` repository root, where `README_models.md` and `regression/` are located. Create a Python 3.13 environment and install NumPy, SciPy, Matplotlib, and PyTorch. The replay was verified with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, and PyTorch 2.9.1. On Windows PowerShell, these commands use the virtual environment directly. On macOS or Linux, replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install numpy scipy matplotlib torch==2.9.1
```

The trained checkpoints and forward catalogs ship with the repo in `models/handout/`. The held-out benchmark reads `data/dataset.zip`, which also ships with the repo, so it runs straight after cloning. Keep the ZIP intact. If you keep it elsewhere, pass `--data-dir /path/to/dataset-directory` to the benchmark. For inference on your own images, use the checked-in checkpoints and catalogs.

```text
models/handout/
├── restoration_config.json
├── unet.pt
├── cnn_seed_0.pt
├── cnn_seed_1.pt
├── cnn_seed_2.pt
├── neural_forward_0_whitened.npz
├── neural_forward_1_whitened.npz
└── neural_forward_2_whitened.npz
```

- `dataset.zip` contains paired simulated clean, Gaussian-degraded, and EHT-style images and labels. Its SHA-256 is `20f1329733d7b29559eee13dcaf3f2c1293327a47bb38faa3bf37cc0fd6e93d1`. `restoration_config.json` records the saved intensity scale, seed list, and data hashes. [Download the dataset ZIP](https://github.com/Aaron-Barrios/RAAD_Lensing/raw/a047cee04f37deda671c6d5128c3220556f5f804/data/dataset.zip).
- Each neural forward catalog contains the training-only PCA projection, the 201 × 201 knot grid, a seed-specific 24 × 24 residual whitening transform, and the bias-corrected, whitened templates. The 401 × 401 parent catalogs selected the forward networks during validation. Inference uses only the saved whitened files.
- The optional real EHT inputs are checked in separately from the simulation ZIP. M87* uses the fiducial reconstruction and Sgr A* uses an average of 48 reconstructions. [M87* input](data/m87_101.npz) · [Sgr A* input](data/sgra_097_avg.npz)

## 2. Run the held-out benchmark

```powershell
.venv/Scripts/python.exe -m regression.benchmark_models --out data/model-benchmark
```

Choose a new `--out` directory for each run. The command checks the dataset hashes and regenerates the original random split with seed 2026 using `regression.data.make_split`. It runs inference on all 94 test IDs and prints and saves `scores.json`. `predictions.npz` contains `ids`, true `targets`, the `eht`, `clean`, and `recovered` images in original intensity units, and each regressor's predictions on both input views. CNN arrays have shape `(3, 94, 2)` in `cnn_seeds` order. Neural forward arrays also have shape `(3, 94, 2)`, in `neural_forward_seeds` order. The last axis of every target array is `[spin, inclination_deg]`.

The table below gives the reference CPU replay. Minor numerical differences can arise across hardware. For a practical check, allow up to `0.0002` spin MAE, `0.02°` inclination MAE, `0.02 dB` PSNR, and `0.0002` SSIM in absolute difference.

| Regressor | Input | Spin MAE | Inclination MAE |
| --- | --- | ---: | ---: |
| CNN | EHT-style | 0.00179 | 0.172° |
| CNN | U-Net recovery | 0.04471 | 5.996° |
| Neural forward inversion | EHT-style | 0.00093 | 0.059° |
| Neural forward inversion | U-Net recovery | 0.01862 | 1.493° |

| Compared with paired clean images | Mean PSNR | Mean SSIM |
| --- | ---: | ---: |
| EHT-style input | 32.56 dB | 0.92338 |
| U-Net recovery | 46.90 dB | 0.98856 |

CNN MAE averages absolute errors across images and seeds. Neural forward inversion averages the three parameter estimates per image first, then computes MAE. Each real-source estimate averages the three predictions. PSNR and SSIM use the full frame in scaled intensity units with data range 1. Mean PSNR averages per-image dB scores. The U-Net is scored on image fidelity. The CNN and neural forward inversion are scored on parameter accuracy. Keep the test IDs fixed for paired comparisons and use the training or validation IDs for any tuning.

## 3. Run inference on another batch

`HandoutModels` accepts a NumPy batch with shape `(N, 64, 64)` and `N >= 1`. Use finite `float32` intensity images prepared on the same grid, orientation, and flux scale as the archive. Add a batch axis to a single image with `image[None]`. Preserve signed pixel values and the original order. The wrapper applies the saved training scale of `0.017853472381830215` internally for the U-Net and CNN. Its `restore()` method returns original intensity units, so its output can be passed directly to either regressor. Neural forward inversion scales the input, crops its central 40 × 40 pixels, pools in 2 × 2 blocks, and projects to 24 PCA scores. Each seed applies its own full residual whitening transform, initializes at the nearest whitened knot, and refines the fit with up to six bounded Gauss–Newton trials using bilinear interpolation. The method returns one spin–inclination estimate per seed.

```python
import numpy as np
import torch
from regression.benchmark_models import HandoutModels

torch.set_num_threads(1)
models = HandoutModels()
with np.load("data/m87_101.npz", allow_pickle=False) as source:
    images = source["image"].astype(np.float32)[None]

recovered = models.restore(images)             # (N, 64, 64)
cnn_by_seed = models.cnn(images)               # (3, N, 2)
forward_by_seed = models.neural_forward(images)        # (3, N, 2)
forward_after_recovery = models.neural_forward(recovered)
print("CNN by seed [spin, inclination_deg]", cnn_by_seed[:, 0])
print("Neural inversion [spin, inclination_deg]", forward_by_seed.mean(axis=0)[0])
```

For this M87* example the three-seed neural inversion mean is `[0.975, 9.47]` on the input and `[0.942, 8.35]` after recovery. Sgr A* lands on the catalog's lower inclination bound of 8.11° for all three seeds on both inputs. The observed sources have unknown ground-truth parameters and clean references, so report their outputs as predictions. Add MAE only when independently known parameter labels exist and PSNR/SSIM only when paired clean images exist. For runtime measurements, warm up each model, hold batch size and CPU thread settings fixed, and record hardware. State whether the timed region includes checkpoint loading and catalog loading and index construction.

## Saved outputs

- The CPU replay on the 94 simulated holdout images saves aggregate scores and per-image arrays. [scores.json](results/handout/scores.json) · [predictions.npz](results/handout/predictions.npz)
- The archived M87* and Sgr A* predictions give the three-seed means of the CNN and neural forward estimates on both the observed image and the U-Net recovery. Each pair is ordered `[spin, inclination_deg]`. The true labels and clean reference images are unknown, so these outputs are reported as estimates. [Observed predictions](results/handout/observed_predictions.json)
- The extrapolation study used archived **synthetic EHT-style reconstructions** and fitted its estimators separately on the central and shifted training rectangles. Each CSV records predictions, true targets, and region labels by simulation ID, method, and seed. Each table has 6,664 prediction rows. [Central predictions](results/eht-extrapolation/central/predictions.csv) · [Shifted predictions](results/eht-extrapolation/shifted/predictions.csv) · [Extrapolation runner](regression/eht_extrapolation.py)

## Checkpoint and code reference

| Model | Benchmark configuration | Implementation |
| --- | --- | --- |
| U-Net | Restoration-only `restore`, seed 0, 98,185 parameters. Default training used AdamW at 0.001, weight decay 0.0001, batch size 32, 150 maximum epochs, and 30-epoch patience. The saved checkpoint was selected by validation reconstruction loss. | [`autoencoder.py`](regression/autoencoder.py), [`eht_restoration.py`](regression/eht_restoration.py) |
| CNN | EHT-trained `cnn` with separate spin and inclination heads, seeds 0–2. The checkpoint stores training target means and standard deviations, which `FittedRegressor.predict` uses to return physical units. The recovery input-swap evaluates these same weights. | [`model.py`](regression/model.py), [restoration evaluation](regression/eht_restoration_report.py) |
| Neural forward inversion | Three random-split MLPs with two 192-unit GELU layers. Each maps spin and inclination to 24 PCA scores. Inference uses the full training-residual covariance per seed and bounded refinement of the whitened mismatch. | [Whitening and search](regression/eht_hybrid_neural.py), [forward MLP](regression/extrapolation_models.py) |

The clean-trained CNN and the CNN fitted on U-Net recoveries are separate checkpoints used in supplementary write-up comparisons.
