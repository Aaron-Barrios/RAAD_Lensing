"""Plot the held-out U-Net example from the archived benchmark predictions.

Run from the repository root with python figures/make_recovery_example.py.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SIMULATION_ID = 261


def main():
    archive_path = ROOT / "results/handout/predictions.npz"
    with np.load(archive_path) as archive:
        index = np.flatnonzero(archive["ids"] == SIMULATION_ID).item()
        images = [archive[key][index] for key in ("eht", "recovered", "clean")]

    # Use the clean-example palette and stretch with a single peak for all panels.
    peak = max(float(image.max()) for image in images)
    scale = PowerNorm(gamma=0.5, vmin=0, vmax=1, clip=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(
        1, 4, figsize=(6.5, 1.86),
        gridspec_kw={"width_ratios": [1, 1, 1, 0.065], "wspace": 0.085},
    )
    fig.subplots_adjust(left=0.035, right=0.868, bottom=0.04, top=0.855)
    titles = ("EHT-style input", "Recovered image", "Clean reference")
    for ax, image, title in zip(axes[:3], images, titles, strict=True):
        panel = ax.imshow(image / peak, origin="lower", cmap="afmhot", norm=scale,
                          interpolation="nearest")
        ax.set_title(title, pad=5)
        ax.set_axis_off()

    panel_bounds = axes[-2].get_position()
    bar_bounds = axes[-1].get_position()
    axes[-1].set_position([panel_bounds.x1 + 0.018, panel_bounds.y0,
                           bar_bounds.width, panel_bounds.height])
    bar = fig.colorbar(panel, cax=axes[3], ticks=np.linspace(0, 1, 6),
                       format=FormatStrFormatter("%.1f"))
    bar.set_label("Intensity / peak", fontsize=9)
    bar.ax.tick_params(labelsize=8, length=3)
    fig.savefig(ROOT / "figures/handout/manuscript/recovery-example.pdf", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
