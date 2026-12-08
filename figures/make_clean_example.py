"""One clean dataset image: the full-resolution ray trace and its 64x64 downsampled version.

Run from the repo root:  python figures/make_clean_example.py
Writes figures/clean_example.pdf and figures/clean_example.png.
"""

import json

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm", "font.family": "serif"})

SIM_ID = 489  # a = 0.923, i = 54.4 deg; the team's usual example image
SOURCES = [("dataset_fullres/clean_imgs", "original"), ("dataset/clean_imgs", "downsampled")]

fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True,
                         gridspec_kw={"wspace": 0.22})
for ax, (folder, label) in zip(axes, SOURCES):
    d = np.load(f"{folder}/img_{SIM_ID:06d}.npz")
    meta = json.loads(str(d["meta"]))
    img = d["image"]
    alpha, beta = d["alpha_rg"], d["beta_rg"]
    half = 0.5 * (alpha[1] - alpha[0])  # pixel edges, not centers
    extent = [alpha[0] - half, alpha[-1] + half, beta[0] - half, beta[-1] + half]
    # square-root stretch so the faint photon ring is visible next to the boosted side
    im = ax.imshow(img / img.max(), origin="lower", extent=extent, cmap="afmhot",
                   norm=PowerNorm(gamma=0.5, vmin=0, vmax=1), interpolation="nearest")
    n = img.shape[0]
    ax.set_title(rf"{label} (${n}\times{n}$)", fontsize=11, pad=34)
    ax.set_xlabel(r"$\alpha\ (M)$")
    # top axis in microarcseconds for Sgr A*
    tg = meta["theta_g_uas"]
    sec = ax.secondary_xaxis("top", functions=(lambda x, tg=tg: x * tg,
                                               lambda x, tg=tg: x / tg))
    sec.set_xlabel(r"$\mu$as (Sgr A*)", fontsize=9)
    sec.tick_params(labelsize=9)
axes[0].set_ylabel(r"$\beta\ (M)$")

cb = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.03)
cb.set_label("intensity / peak (square-root scale)")

fig.savefig("figures/clean_example.pdf", bbox_inches="tight")
fig.savefig("figures/clean_example.png", dpi=200, bbox_inches="tight")
