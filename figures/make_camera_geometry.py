"""Schematic of the ray-tracing setup: black hole, disk, spin axis, observer screen.

Run from the repo root:  python figures/make_camera_geometry.py
Writes figures/camera_geometry.pdf and figures/camera_geometry.png.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrowPatch
from matplotlib.collections import PolyCollection

plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm", "font.family": "serif"})

# --- world geometry (schematic units, not to scale) --------------------------------
INC = np.deg2rad(55)                       # inclination drawn in the sketch
n_hat = np.array([np.sin(INC), 0.0, np.cos(INC)])    # BH -> observer
beta_hat = np.array([-np.cos(INC), 0.0, np.sin(INC)])  # projected spin axis on screen
alpha_hat = np.array([0.0, 1.0, 0.0])                # perpendicular to it
D_OBS = 13.0                               # drawn observer distance
HALF = 3.2                                 # drawn half-width of the screen
NGRID = 8                                  # drawn pixels per side

# --- view projection (orthographic, from slightly above and to the side) ------------
ELEV, AZIM = np.deg2rad(14), np.deg2rad(-62)
view = np.array([np.cos(ELEV) * np.cos(AZIM), np.cos(ELEV) * np.sin(AZIM), np.sin(ELEV)])
right = np.cross([0, 0, 1], view)
right /= np.linalg.norm(right)
up = np.cross(view, right)


def P(p):
    """Project 3D point(s) to 2D drawing coordinates."""
    p = np.atleast_2d(p)
    return np.stack([p @ right, p @ up], axis=-1).squeeze()


def depth(p):
    return np.atleast_2d(p) @ view


fig, ax = plt.subplots(figsize=(8.2, 5.6))
ax.set_aspect("equal")
ax.axis("off")

# --- accretion disk: thin rings colored by brightness, back half drawn first --------
cmap = plt.get_cmap("afmhot")
radii = np.linspace(1.6, 7.5, 60)
phis = np.linspace(0, 2 * np.pi, 241)


def ring_polys(back):
    polys, cols = [], []
    for r0, r1 in zip(radii[:-1], radii[1:]):
        for p0, p1 in zip(phis[:-1], phis[1:]):
            pm = 0.5 * (p0 + p1)
            mid = np.array([np.cos(pm), np.sin(pm), 0.0]) * 0.5 * (r0 + r1)
            if (depth(mid)[0] < 0) != back:
                continue
            quad = np.array([
                [r0 * np.cos(p0), r0 * np.sin(p0), 0], [r1 * np.cos(p0), r1 * np.sin(p0), 0],
                [r1 * np.cos(p1), r1 * np.sin(p1), 0], [r0 * np.cos(p1), r0 * np.sin(p1), 0]])
            polys.append(P(quad))
            x = (0.5 * (r0 + r1) - radii[0]) / (radii[-1] - radii[0])
            cols.append(cmap(0.85 * np.exp(-3.2 * x) + 0.05))
    return PolyCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.4, zorder=1 if back else 3)


ax.add_collection(ring_polys(back=True))
# black hole (a sphere projects to a disk)
ax.add_patch(Circle(P([0, 0, 0]), 1.15, color="black", zorder=2))
ax.add_collection(ring_polys(back=False))

# --- spin axis ----------------------------------------------------------------------
ax.add_patch(FancyArrowPatch(P([0, 0, 1.2]), P([0, 0, 6.8]), arrowstyle="-|>",
                             mutation_scale=16, lw=1.8, color="tab:blue", zorder=5))
ax.plot(*P(np.array([[0, 0, -1.2], [0, 0, -3.2]])).T, color="tab:blue", lw=1.8, ls=":",
        zorder=0)
ax.text(*(P([0, 0, 6.9]) + [-0.2, 0.25]), "spin axis ($a$)", color="tab:blue",
        ha="center", va="bottom")

# --- line of sight and inclination arc ------------------------------------------------
obs = D_OBS * n_hat
ax.plot(*P(np.array([[0, 0, 0], obs])).T, color="0.35", lw=1.2, ls="--", zorder=4)
th = np.linspace(0, INC, 40)
arc = 3.6 * np.stack([np.sin(th), 0 * th, np.cos(th)], axis=1)
ax.plot(*P(arc).T, color="black", lw=1.2, zorder=5)
mid = 4.15 * np.array([np.sin(INC / 2), 0, np.cos(INC / 2)])
ax.text(*P(mid), "$i$", fontsize=14, ha="center", va="center", zorder=6)
lab = P(0.62 * obs)
ax.text(lab[0] - 2.6, lab[1] + 0.9, r"$D_{\mathrm{obs}} \gg M$", color="0.2", fontsize=12, rotation=0,
        zorder=6)

# --- observer screen with pixel grid --------------------------------------------------
def S(a, b):
    """Point on the screen at Bardeen coordinates (a, b) in drawn units."""
    return obs + a * alpha_hat + b * beta_hat


corners = np.array([S(-HALF, -HALF), S(HALF, -HALF), S(HALF, HALF), S(-HALF, HALF)])
ax.add_patch(Polygon(P(corners), closed=True, facecolor="#eef3fb", edgecolor="black",
                     lw=1.3, zorder=7))
ticks = np.linspace(-HALF, HALF, NGRID + 1)
for t in ticks[1:-1]:
    ax.plot(*P(np.array([S(t, -HALF), S(t, HALF)])).T, color="0.7", lw=0.6, zorder=8)
    ax.plot(*P(np.array([S(-HALF, t), S(HALF, t)])).T, color="0.7", lw=0.6, zorder=8)

# highlighted pixel and its width
pix = (ticks[5], ticks[6], ticks[1], ticks[2])
px_corners = np.array([S(pix[0], pix[2]), S(pix[1], pix[2]), S(pix[1], pix[3]),
                       S(pix[0], pix[3])])
ax.add_patch(Polygon(P(px_corners), closed=True, facecolor="tab:orange", alpha=0.85,
                     edgecolor="black", lw=0.8, zorder=9))

# alpha / beta axes through the screen center
for vec, name, off in [(alpha_hat, r"$\alpha$", [0.1, -0.45]),
                       (beta_hat, r"$\beta$", [0.15, 0.1])]:
    ax.add_patch(FancyArrowPatch(P(obs), P(obs + 1.25 * HALF * vec), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.6, color="tab:red", zorder=10))
    ax.text(*(P(obs + 1.3 * HALF * vec) + off), name, color="tab:red", fontsize=15,
            zorder=10)

# field-of-view dimension line along the bottom edge
off = -0.9
a0, a1 = P(S(-HALF, -HALF + off)), P(S(HALF, -HALF + off))
ax.add_patch(FancyArrowPatch(a0, a1, arrowstyle="<|-|>", mutation_scale=10, lw=1.0,
                             color="black", zorder=10))
fov_dir = (a1 - a0) / np.linalg.norm(a1 - a0)
fov_perp = np.array([fov_dir[1], -fov_dir[0]])   # points below the arrow
ax.text(*(0.5 * (a0 + a1) + 0.45 * fov_perp), r"field of view ($40M$)", ha="center",
        rotation=np.degrees(np.arctan2(fov_dir[1], fov_dir[0])), rotation_mode="anchor",
        va="top", zorder=10)
ax.annotate(r"pixel width $\Delta x = 0.1M$", xy=P(0.5 * (px_corners[1] + px_corners[2])),
            xytext=P(0.5 * (px_corners[1] + px_corners[2])) + [1.3, 0.9], fontsize=10, zorder=11,
            arrowprops=dict(arrowstyle="-", lw=0.8, color="black"))
ax.text(*(P(S(-HALF, HALF)) + [-0.6, 0.0]), "observer screen\n(camera)", ha="right",
        va="center", zorder=10)

# --- one ray traced backward from the highlighted pixel to the disk -------------------
start = S(0.5 * (pix[0] + pix[1]), 0.5 * (pix[2] + pix[3]))
# Far from the hole the ray runs parallel to the line of sight; near the hole gravity
# bends it inward, so it crosses the disk closer in than a straight line would.
offset = start - obs                       # the pixel's (alpha, beta) displacement
s_flat = -offset[2] / n_hat[2]             # where an unbent ray would meet the disk
knee = offset + (s_flat + 3.2) * n_hat     # bending starts about here
flat_hit = offset + s_flat * n_hat
hit = 0.62 * flat_hit * np.array([1, 1, 0])  # pulled toward the hole
tt = np.linspace(0, 1, 60)[:, None]
straight = (1 - tt) * start + tt * knee
bend = (1 - tt) ** 2 * knee + 2 * (1 - tt) * tt * flat_hit + tt ** 2 * hit
ray = np.vstack([straight, bend[1:]])
ax.plot(*P(ray).T, color="tab:green", lw=1.6, zorder=11)
ax.add_patch(FancyArrowPatch(P(ray[30]), P(ray[36]), arrowstyle="-|>", mutation_scale=13,
                             color="tab:green", lw=0, zorder=11))
ax.plot(*P(hit), "o", ms=6, mfc="white", mec="tab:green", mew=1.6, zorder=12)
ax.annotate("ray traced backward\n" r"to disk crossing $r_n$", xy=P(hit), xytext=P(hit) + [1.6, -2.9],
            color="tab:green", zorder=11,
            arrowprops=dict(arrowstyle="-", lw=0.8, color="tab:green"))

ax.autoscale_view()
fig.tight_layout()
fig.savefig("figures/camera_geometry.pdf", bbox_inches="tight")
fig.savefig("figures/camera_geometry.png", dpi=200, bbox_inches="tight")
