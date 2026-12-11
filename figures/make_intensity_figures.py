"""Draw manuscript intensity figures from the archived images and checkpoint.

Run from the repository root with python -m figures.make_intensity_figures.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
import torch

from regression.benchmark_models import HandoutModels
from regression.catalog import pooled
from regression.data import load_dataset


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures/handout/manuscript"
TRAINING_ID = 549
INTENSITY_NORM = PowerNorm(gamma=0.5, vmin=0, vmax=1, clip=True)


def draw_intensity(ax, image, peak, **kwargs):
    return ax.imshow(image / peak, cmap="afmhot", norm=INTENSITY_NORM, origin="lower",
                     interpolation="nearest", **kwargs)


def add_scale(fig, ax, image, label):
    bar = fig.colorbar(image, cax=ax, ticks=np.linspace(0, 1, 6), format="%.1f")
    bar.set_label(label, fontsize=9)
    bar.ax.tick_params(labelsize=8, length=3)


def draw_training_pair(clean, eht):
    peak = max(clean.max(), eht.max())
    fig, panels = plt.subplots(1, 2, figsize=(5.4, 2.28), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.84, bottom=0.19, top=0.86, wspace=0.16)
    for ax, image, title in zip(panels, (clean, eht), ("Clean target", "EHT-style input"), strict=True):
        display = draw_intensity(ax, image, peak)
        ax.set(title=title, xlabel="Column (pixels)", xticks=[0, 20, 40, 60],
               yticks=[0, 20, 40, 60])
    panels[0].set_ylabel("Row (pixels)")
    bounds = panels[1].get_position()
    scale_ax = fig.add_axes([0.865, bounds.y0, 0.022, bounds.height])
    add_scale(fig, scale_ax, display, "Intensity / peak")
    fig.savefig(OUTPUT / "training-pair.pdf", dpi=240)
    plt.close(fig)


def draw_observed(observations, recoveries):
    fig, panels = plt.subplots(2, 2, figsize=(6.25, 3.30))
    fig.subplots_adjust(left=0.15, right=0.86, bottom=0.02, top=0.88,
                        wspace=0.06, hspace=0.10)
    for row, (observation, recovery, source) in enumerate(
        zip(observations, recoveries, ("M87*", "Sgr A*"), strict=True)
    ):
        peak = max(observation.max(), recovery.max())
        for ax, image in zip(panels[row], (observation, recovery), strict=True):
            display = draw_intensity(ax, image, peak)
            ax.set_axis_off()
        panels[row, 0].text(-0.07, 0.5, source, transform=panels[row, 0].transAxes,
                            ha="right", va="center")
    for ax, title in zip(panels[0], ("EHT observation", "U-Net recovery"), strict=True):
        ax.set_title(title, fontsize=11, pad=5)
    right = panels[0, 1].get_position().x1
    scale_ax = fig.add_axes([right + 0.035, 0.11, 0.019, 0.67])
    add_scale(fig, scale_ax, display, "Intensity / row peak")
    fig.savefig(OUTPUT / "observed-recovery.pdf", dpi=240)
    plt.close(fig)


def draw_pooling(image):
    figure, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.72), gridspec_kw={"width_ratios": [1, 0.59, 1]}
    )
    figure.subplots_adjust(left=0.025, right=0.975, bottom=0.11, top=0.88, wspace=0.26)
    full_ax, block_ax, pooled_ax = axes
    peak = image.max()
    draw_intensity(full_ax, image, peak)
    draw_intensity(pooled_ax, pooled(image).reshape(20, 20), peak)
    full_ax.add_patch(Rectangle((11.5, 11.5), 40, 40, fill=False,
                                edgecolor="#ffd54a", linewidth=1.5))

    # Mark the same block in the full image, its four input pixels, and its output.
    column, row = 14, 9
    x, y = 12 + 2 * column, 12 + 2 * row
    draw_intensity(block_ax, image[y:y + 2, x:x + 2], peak)
    outline = "#27946a"
    for ax, xy, size in ((full_ax, (x - 0.5, y - 0.5), 2),
                         (block_ax, (-0.5, -0.5), 2),
                         (pooled_ax, (column - 0.5, row - 0.5), 1)):
        ax.add_patch(Rectangle(xy, size, size, fill=False, edgecolor=outline,
                               linewidth=1.6, clip_on=False))
    block_ax.axhline(0.5, color=outline, linewidth=0.8)
    block_ax.axvline(0.5, color=outline, linewidth=0.8)
    for start_ax, start, end_ax, end in (
        (full_ax, (x + 1.5, y + 0.5), block_ax, (-0.5, 0.5)),
        (block_ax, (1.5, 0.5), pooled_ax, (column - 0.5, row)),
    ):
        figure.add_artist(ConnectionPatch(start, end, "data", "data", axesA=start_ax,
                                          axesB=end_ax, color=outline, arrowstyle="->",
                                          linewidth=1.1, mutation_scale=11))
    for ax, title, note in zip(
        axes,
        ("Center crop (40 × 40)", "2 × 2 window", "Pooled image (20 × 20)"),
        ("EHT-style input (64 × 64)", "Stride 2 pixels", "One output pixel per block"),
        strict=True,
    ):
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, pad=7)
        ax.text(0.5, -0.06, note, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    figure.savefig(OUTPUT / "pca-pooling.png", dpi=300)
    plt.close(figure)


def draw_clean_grid(dataset):
    spin_count, inclination_count = 25, 25
    grid = dataset.images["clean"].reshape(spin_count, inclination_count, 64, 64)
    tiles = grid.transpose(1, 0, 2, 3)[::-1]
    tiles = tiles / tiles.max(axis=(2, 3), keepdims=True)
    tiles = np.pad(tiles, ((0, 0), (0, 0), (1, 1), (1, 1)))
    side = tiles.shape[-1]
    raster = tiles.transpose(0, 2, 1, 3).reshape(inclination_count * side, spin_count * side)
    fig, ax = plt.subplots(figsize=(6.3, 6.0), layout="constrained")
    draw_intensity(ax, raster, 1, extent=(-0.5, 24.5, -0.5, 24.5))
    targets = dataset.targets.reshape(spin_count, inclination_count, 2)
    ticks = [0, 6, 12, 18, 24]
    ax.set(xticks=ticks, xticklabels=[f"{targets[k, 0, 0]:.3f}" for k in ticks],
           yticks=ticks, yticklabels=[f"{targets[0, 24-k, 1]:.0f}°" for k in ticks],
           xlabel="Spin", ylabel="Inclination")
    fig.savefig(OUTPUT / "clean-grid.pdf", dpi=300)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    dataset = load_dataset(ROOT / "data/dataset.zip")
    index = np.flatnonzero(dataset.ids == TRAINING_ID).item()
    clean, eht = (dataset.images[name][index] for name in ("clean", "eht"))
    draw_training_pair(clean, eht)
    draw_pooling(eht)
    draw_clean_grid(dataset)
    images = []
    for name in ("m87_101.npz", "sgra_097_avg.npz"):
        with np.load(ROOT / "data" / name) as archive:
            images.append(archive["image"])
    torch.set_num_threads(1)
    batch = np.stack(images)
    model = HandoutModels(ROOT / "models/handout")
    draw_observed(batch, model.restore(batch))


if __name__ == "__main__":
    main()
