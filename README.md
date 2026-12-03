# RAAD_Lensing

We restore blurred black hole images with a U-Net and estimate spin $a$ and inclination $i$
with a two-head CNN and spline forward inversion. The spline learns how image features vary
with spin and inclination. We estimate those parameters by matching an input image's features
to a catalog of spline predictions. We use synthetic images of
a lensed, optically thin accretion disk (the Gralla–Lupsasca–Marrone model, ray-traced with AART),
degraded by Gaussian blur plus noise or by simulated Event Horizon Telescope observations and reconstruction.

Class project for Phys 5080 by Aaron Barrios, Rafael Coca Salazar, Deniz Sarman, and Alexandria Terry.

## Repository layout

| Path | Contents |
|---|---|
| `paper.tex`, `paper.pdf`, `references.bib` | The project paper and its bibliography |
| `black-hole-ml.pdf`, `black-hole-ml-source.zip` | ML handout and editable LaTeX sources |
| `Project Proposal.pdf` | Original proposal |
| `Emission_and_Raytracing.tex/.pdf` | The GLM emission model and Kerr ray tracing, in full mathematical detail |
| `EHT_Sampling.tex/.pdf` | How the EHT samples an image in Fourier space and how its data are corrupted |
| `README_AART.md` | End-to-end math of how AART produces an image |
| `generating_images.ipynb` | Generates the dataset: AART images, Gaussian blur + noise, and EHT-style reconstructions |
| `plot_emission_profile.ipynb`, `figures/` | Figures for the paper |
| `eht_arrays/EHT2017.txt` | EHT 2017 station table used for the simulated observations |
| `test_proto/` | 12 GRMHD prototype images of Sgr A\* (see its README) |
| `Deniz/simple/` | Gaussian blur and noise scripts, training manifest, and PyTorch data loaders |
| `Blurring/` | Write-up of the image-blurring section (`main.tex`, `Blurring.pdf`) |
| `data/` | The training dataset and the two real EHT images (see below) |
| `regression/`, `models/handout/` | Model fitting, benchmark code, checkpoints, and forward catalogs |
| `README_models.md` | How to run the trained models and the benchmark |
| `results/` | Saved benchmark scores, predictions, and extrapolation-study outputs |
| `report/`, `figures/handout/` | Experiment figures for the paper and presentation |

## Data

- **`data/dataset.zip`** (in the repo, 32 MB): 625 synthetic images (25 spins × 25 inclinations),
  each as a clean image, a Gaussian-blurred + noisy image, and an EHT-style reconstruction, all
  64×64. See `dataset/README.md` inside the zip. The model benchmark in `README_models.md` reads it
  from this path.
- **`data/sgra_097_avg.npz`** and **`data/m87_101.npz`**: the real EHT 2017 images of Sgr A\*
  (April 7, average of 48 reconstructions) and M87\* (April 11, fiducial reconstruction),
  reconstructed with the EHT's released pipelines and converted to the same 64×64 format as the
  training set. Spin and inclination are unknown for these.

## Setup

```bash
git clone https://github.com/Aaron-Barrios/RAAD_Lensing.git
cd RAAD_Lensing
git clone https://github.com/Aaron-Barrios/aart.git aart      # AART ray tracer (ignored by git)
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib h5py mpmath scikit-image imageio pandas astropy \
            ehtim threadpoolctl ipykernel
```

Open `generating_images.ipynb` with the `.venv` kernel. Generating the 625 clean images takes about
20–30 minutes on 24 cores (switched off by default with `RUN_GENERATION = False`); the Gaussian and
EHT stages take about 1 and 10 minutes. The notebook's multiprocessing relies on Linux (`fork`).

## References

- Gralla, Lupsasca & Marrone 2020, *The shape of the black hole photon ring*, PRD 102, 124004 (GLM model)
- Cárdenas-Avendaño, Lupsasca & Zhu 2023, *Adaptive analytical ray tracing of black hole photon rings*, PRD 107, 043030 (AART)
- Chael et al., eht-imaging (`ehtim`), https://github.com/achael/eht-imaging
- Event Horizon Telescope Collaboration 2019, 2022: M87\* and Sgr A\* results and data releases,
  https://eventhorizontelescope.org/for-astronomers/data

---

## AI Acknowledgments

Parts of this repository were prepared with the assistance of Claude (Anthropic), used through Claude
Code. The authors directed the project; Claude helped write documents, code, and data-processing
pipelines, as noted in the individual files. The authors are responsible for the final content.
