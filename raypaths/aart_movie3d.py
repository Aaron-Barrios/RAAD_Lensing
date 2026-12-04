"""3D movie of the rays AART traces for one (spin, inclination), after
Cylco-Synchrotron/raypaths/movie3d.py, in three parts:

  1. BACKWARD (how AART works): a flat sheet of photons leaves the image plane
     together and is followed back in time.  Each time a ray crosses the
     equatorial disk (n = 0, 1, 2) it picks up I_n = g^p J(r_n) (times the
     fudge factor 1.5 for n >= 1); a flash marks the spot, colored by what was
     picked up, and the path behind the photon is colored by its total so far.
  2. FORWARD (what happens in nature, the same rays in reverse): photons leave
     the disk (or the horizon's neighbourhood, or the far side of the scene)
     at the times they must to arrive together, brightening at each crossing,
     and assemble into the flat sheet at the image plane, which then shows the
     image.
  3. ENDING: the view turns to the observer's line of sight, and the scene
     fades, leaving the image as the observer sees it (alpha right, beta up).

The paths are integrated numerically (aart_rays.py) and drawn in Kerr-Schild
coordinates, x = r sin(theta) cos(phi), y = r sin(theta) sin(phi),
z = r cos(theta), with the spin axis along z and the observer at phi = 0.
The intensity at each crossing is AART's own.  The clock is Kerr-Schild
coordinate time before arrival at the image plane, in r_g/c.

    .venv/bin/python raypaths/aart_movie3d.py --spin 0.9 --inc 60      # ~5 min, 24 processes
"""
import argparse
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aart_rays as ar                   # noqa: E402

import matplotlib                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

OUTDIR = os.path.join(HERE, "output")
MOVDIR = os.path.join(ar.ROOT, "movies")
BG = "#05060a"
DIM = np.array([0.35, 0.5, 0.75])        # carrying no light yet
CMAP = matplotlib.colormaps["inferno"]
DECADES = 3.0


def ease(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def J(r, a):
    """The emission profile of the simulation (Profile 1)."""
    mu, sig, gam = ar.horizons(a)[1], 0.5, -1.5
    return np.exp(-0.5 * (gam + np.arcsinh((r - mu) / sig)) ** 2) / np.sqrt((r - mu) ** 2 + sig ** 2)


def lognorm(v, vmax):
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (np.log10(np.maximum(v, 1e-300) / vmax) + DECADES) / DECADES
    return np.clip(np.nan_to_num(x, nan=0.0), 0.0, 1.0)


def colors_for(level, base_alpha):
    """0 -> the faint 'no light' blue; above it inferno, brighter and more
    opaque with the level."""
    rgba = CMAP(0.25 + 0.75 * level)
    rgba[:, 3] = base_alpha + (1 - base_alpha) * level
    dark = level <= 0
    rgba[dark, :3] = DIM
    rgba[dark, 3] = base_alpha
    return rgba


# --- the rays -----------------------------------------------------------------------
def trace_one(job):
    alpha, beta, a, inc = job
    ray = ar.trace(alpha, beta, a, inc)
    ray["I"] = ar.crossing_intensity(ray, a, inc)
    return ray


def camera_frame(X0, Xin, alpha, beta):
    """n (toward the camera) from the starting points, e_beta along the sky
    projection of the spin axis, e_alpha completing the basis.  Every ray
    starts at the same point (the impact parameter is in its momentum), so the
    sign of e_alpha is fixed by where the rays enter the scene (Xin), where
    each is offset from the line of sight by about (alpha, beta)."""
    u = X0 / np.linalg.norm(X0, axis=1)[:, None]
    n = u.mean(axis=0); n /= np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    eb = z - z.dot(n) * n; eb /= np.linalg.norm(eb)
    ea = np.cross(eb, n)
    perp = Xin - (Xin @ n)[:, None] * n
    if np.corrcoef(perp @ ea, alpha)[0, 1] < 0:
        ea = -ea
    return n, ea, eb


def xyz(r, th, ph):
    return np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)], -1)


def build_paths(rays, alpha, beta, contrib, a, d_plane, r_clip, ds_min):
    """Per ray: the polyline from the image plane into the scene, thinned to
    points >= ds_min apart (crossings always kept), with the lookback time,
    the intensity carried forward (Ifwd) and picked up so far backward
    (Iback) at each point, and the crossings (position, time, contribution)."""
    X0 = np.array([xyz(r["r"][0], r["th"][0], r["ph"][0]) for r in rays])
    kin = [int(np.argmax(r["r"] <= d_plane)) for r in rays]
    Xin = np.array([xyz(r["r"][k], r["th"][k], r["ph"][k]) for r, k in zip(rays, kin)])
    n, ea, eb = camera_frame(X0, Xin, alpha, beta)
    rp = ar.horizons(a)[0]
    paths = []
    for i, ray in enumerate(rays):
        # the crossings, inserted into the samples so the flashes sit exactly
        sig = -ray["sigma"]                                   # increasing, backward
        cr = ray["cross"][:3]
        cs = np.array([-c[4] for c in cr])
        cpos = np.array([xyz(c[0], c[1], c[2]) for c in cr]).reshape(-1, 3)
        ct = np.array([c[3] for c in cr])
        cc = contrib[:len(cr), i]
        X = xyz(ray["r"], ray["th"], ray["ph"])
        t = ray["t"]
        k = np.searchsorted(sig, cs)
        X = np.insert(X, k, cpos, axis=0); t = np.insert(t, k, ct)
        sig = np.insert(sig, k, cs); rr = np.insert(ray["r"], k, [c[0] for c in cr])
        is_cross = np.zeros(len(sig), bool); is_cross[k + np.arange(len(k))] = True
        L = t[0] - t                                          # time before the start
        # from the image plane in, until the ray (having turned) leaves the scene
        inside = np.where(X @ n <= d_plane)[0]
        if len(inside) == 0:
            continue
        k0 = inside[0]
        out = np.where((np.arange(len(rr)) > k0) & (rr > r_clip)
                       & (np.arange(len(rr)) > np.argmin(rr)))[0]
        k1 = out[0] if len(out) else len(rr) - 1
        idx = np.arange(k0, k1 + 1)
        P, Li, sg, isc = X[idx], L[idx], sig[idx], is_cross[idx]
        # the image-plane point, joined to the first sample by a straight line
        p0 = d_plane * n + alpha[i] * ea + beta[i] * eb
        P = np.vstack([p0, P]); Li = np.concatenate([[Li[0] - (d_plane - P[1] @ n)], Li])
        sg = np.concatenate([[sg[0] - 1e-12], sg]); isc = np.concatenate([[False], isc])
        # thin by arc length, keeping the crossings and the end
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        b = np.floor(cum / ds_min)
        keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True
        keep[1:] |= b[1:] > b[:-1]
        keep |= isc
        P, Li, sg = P[keep], Li[keep], sg[keep]
        # intensity: a crossing at sigma_c is behind (already picked up, going
        # backward) every point past it, and ahead (still to come, going
        # forward) of every point before it
        Itot = float(cc.sum())
        back = np.array([cc[cs <= s + 1e-12].sum() for s in sg])
        crossings = [(cpos[j], t[0] - ct[j], cc[j]) for j in range(len(cr))
                     if np.sqrt((cpos[j] ** 2).sum()) <= r_clip]
        paths.append(dict(P=P, L=Li, Iback=back, Ifwd=Itot - back, I=Itot,
                          alpha=alpha[i], beta=beta[i], cross=crossings,
                          horizon=bool(ray["horizon"] and len(out) == 0)))
    return paths, (n, ea, eb)


def clip_path(p, t_lo, t_hi):
    """The part of the path with lookback time in [t_lo, t_hi], ends
    interpolated; the points and the original segment of each."""
    tt = np.maximum.accumulate(p["L"])
    if tt[0] > t_hi or tt[-1] < t_lo:
        return None
    def at(t):
        k = np.searchsorted(tt, t)
        k = min(max(k, 1), len(tt) - 1)
        w = min(max((t - tt[k - 1]) / max(tt[k] - tt[k - 1], 1e-12), 0.0), 1.0)
        return p["P"][k - 1] + w * (p["P"][k] - p["P"][k - 1]), k - 1
    a_lo, k_lo = at(max(t_lo, tt[0]))
    a_hi, k_hi = at(min(t_hi, tt[-1]))
    mid = np.arange(k_lo + 1, k_hi + 1)
    return np.vstack([a_lo, p["P"][mid], a_hi]), np.concatenate([[k_lo], mid])


# --- drawing ------------------------------------------------------------------------
class Scene:
    def __init__(self, paths, frame, a, inc, box, fov, ngrid, dpi):
        self.paths, self.frame, self.a, self.inc = paths, frame, a, inc
        self.box, self.fov, self.pix, self.dpi = box, fov, 2 * fov / ngrid, dpi
        lit = np.array([p["I"] for p in paths]); lit = lit[lit > 0]
        # top of the color scale: the 99.5th percentile of the pixels (as movie3d.py)
        self.Imax = float(np.percentile(lit, 99.5)) if lit.size else 1.0
        f = 21.0 / ngrid
        self.lw, self.dot, self.a_dim = max(f ** 0.5, 0.3), max(f, 0.15), max(0.13 * f ** 0.7, 0.025)
        self.ghost_stride = max(1, len(paths) // 1200)
        # the disk, annular cells colored by J(r) (log, 3 decades below its peak)
        rp = ar.horizons(a)[0]
        redge = np.geomspace(rp, 0.85 * box, 34)
        pedge = np.linspace(0, 2 * np.pi, 73)
        Jv = J(np.sqrt(redge[:-1] * redge[1:]), a)
        lv = lognorm(Jv, Jv.max())
        polys, cols = [], []
        for k in range(len(redge) - 1):
            r0, r1 = redge[k], redge[k + 1]
            for m in range(len(pedge) - 1):
                p0, p1 = pedge[m], pedge[m + 1]
                polys.append([(r0 * np.cos(p0), r0 * np.sin(p0), 0), (r1 * np.cos(p0), r1 * np.sin(p0), 0),
                              (r1 * np.cos(p1), r1 * np.sin(p1), 0), (r0 * np.cos(p1), r0 * np.sin(p1), 0)])
                c = list(CMAP(0.15 + 0.85 * lv[k])); c[3] = 0.08 + 0.4 * lv[k]
                cols.append(c)
        self.disk_polys, self.disk_cols = polys, np.array(cols)
        self.label = (f"AART, a = {a:g}, i = {inc:g} deg; emission J(r): gamma = -3/2, mu = r_-, sigma = 1/2, "
                      f"p = 3, f = 1.5; {len(paths)} rays on a {ngrid}x{ngrid} grid of +/-{fov:g} r_g")

    def axes(self, azim, elev=18.0, view=None):
        view = view or {}
        self.fade = fade = view.get("fade", 1.0)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=self.dpi, facecolor=BG)
        hh = 12.8 / 7.2
        ax = fig.add_axes([0, (1 - hh) / 2, 1, hh], projection="3d", facecolor=BG, computed_zorder=False)
        ax.set_axis_off()
        b = self.box
        c = view.get("center", self.center)
        ax.set_xlim(c[0] - b, c[0] + b); ax.set_ylim(c[1] - b, c[1] + b)
        ax.set_zlim(c[2] - b * 0.56, c[2] + b * 0.56)
        ax.set_box_aspect((1, 1, 0.56), zoom=view.get("zoom", self.zoom))
        ax.view_init(elev=elev, azim=azim)
        if fade > 0.005:
            # fixed order, back to front: hole and spin axis, disk, rays, photons, plane
            u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
            rp = ar.horizons(self.a)[0]
            hx, hy, hz = rp * np.cos(u) * np.sin(v), rp * np.sin(u) * np.sin(v), rp * np.cos(v)
            ax.plot_surface(hx, hy, hz, color="black", shade=False, zorder=1, alpha=fade)
            ax.plot_wireframe(hx, hy, hz, color="#e8ecf4", linewidth=0.5, alpha=0.85 * fade,
                              rstride=3, cstride=3, zorder=1.1)
            ax.plot([0, 0], [0, 0], [-0.45 * b, 0.45 * b], color="#8899aa", lw=0.8, alpha=0.6 * fade, zorder=1.2)
            ax.text(0, 0, 0.47 * b, "spin axis", color="#8899aa", fontsize=7, ha="center", zorder=7, alpha=fade)
            dc = self.disk_cols.copy(); dc[:, 3] *= fade
            ax.add_collection3d(Poly3DCollection(self.disk_polys, facecolors=dc, edgecolors="none", zorder=2))
        return fig, ax

    def plane(self, ax, image_alpha=0.0):
        n, ea, eb = self.frame
        d, f = self.plane_d, self.fov
        C = np.array([d * n + sa * f * ea + sb * f * eb for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
        if self.fade > 0.005:
            ax.plot(C[:, 0], C[:, 1], C[:, 2], color="#aab", lw=0.8, alpha=0.7 * self.fade, zorder=6)
        if image_alpha > 0:
            h = self.pix / 2
            polys, cols = [], []
            for p in self.paths:
                c0 = d * n + p["alpha"] * ea + p["beta"] * eb
                polys.append([c0 + sa * h * ea + sb * h * eb for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                rgba = list(CMAP(lognorm(np.array([p["I"]]), self.Imax)[0])); rgba[3] = image_alpha
                cols.append(rgba)
            ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="none", zorder=6.5))

    def flashes(self, ax, which):
        """The disk crossings in `which` (position, contribution), as dots
        colored by what was picked up there."""
        if not which or self.fade <= 0.005:
            return
        pos = np.array([w[0] for w in which]); lv = lognorm(np.array([w[1] for w in which]), self.Imax)
        lit = lv > 0
        if lit.any():
            rgba = CMAP(0.25 + 0.75 * lv[lit]); rgba[:, 3] = (0.35 + 0.6 * lv[lit]) * self.fade
            ax.scatter(pos[lit, 0], pos[lit, 1], pos[lit, 2], s=10 * self.dot, c=rgba, depthshade=False,
                       zorder=4.5, edgecolors="none")

    def text(self, fig, title, sub, key, clock=None, view=None):
        if view and view.get("phase") == "end":
            title, sub = "The image", "what the distant observer sees (alpha right, beta up)"
        fig.text(0.03, 0.94, title, color="white", fontsize=12, weight="bold")
        fig.text(0.03, 0.915, sub, color="#c8c8d0", fontsize=8.5)
        fig.text(0.03, 0.03, self.label, color="#9a9aa8", fontsize=7)
        f = self.fade
        if f > 0.005:
            fig.text(0.03, 0.89, "Disk: equatorial, colored by J(r) (log, 3 decades)", color="#c8c8d0",
                     fontsize=7.5, alpha=f)
            y = 0.13
            for txt, col, mark in key:
                fig.text(0.81, y, mark, color=col, fontsize=9, va="center", alpha=f)
                fig.text(0.835, y, txt, color="#c8c8d0", fontsize=7.5, va="center", alpha=f)
                y -= 0.025
            if clock is not None:
                fig.text(0.97, 0.945, "time before arrival at the image plane", color="#c8c8d0", fontsize=8.5,
                         ha="right", alpha=f)
                fig.text(0.97, 0.905, rf"$\Delta t$ = {clock:6.1f} $r_g/c$", color="white", fontsize=10.5,
                         ha="right", alpha=f)

    def backward(self, T, azim):
        fig, ax = self.axes(azim)
        self.plane(ax)
        segs, cols, heads, fl = [], [], [], []
        for p in self.paths:
            res = clip_path(p, -1e9, T)
            if res is None:
                continue
            pts, sidx = res
            lv = lognorm(p["Iback"][np.minimum(sidx + 1, len(p["Iback"]) - 1)], self.Imax)
            segs.extend(np.stack([pts[:-1], pts[1:]], 1)); cols.append(colors_for(lv, self.a_dim))
            if p["L"][-1] > T:
                heads.append(pts[-1])
            fl.extend((c[0], c[2]) for c in p["cross"] if c[1] <= T)
        if segs:
            ax.add_collection3d(Line3DCollection(segs, colors=np.vstack(cols), linewidths=0.75 * self.lw, zorder=4))
        self.flashes(ax, fl)
        if heads:
            H = np.array(heads)
            ax.scatter(H[:, 0], H[:, 1], H[:, 2], s=7 * self.dot, c="white", depthshade=False, alpha=0.95, zorder=5)
        self.text(fig, "Backward: how AART traces",
                  "one photon per pixel, followed back in time; it picks up light only where it crosses the disk",
                  [("nothing picked up yet", DIM, "━━"), ("total picked up: dim", CMAP(0.35), "━━"),
                   ("bright (log scale)", CMAP(0.95), "━━"), ("disk crossing (n = 0, 1, 2)", CMAP(0.8), "●"),
                   ("photon", "white", "●")], clock=T)
        return fig

    def forward(self, T, azim, trail, image_alpha, view=None):
        view = view or {}
        fig, ax = self.axes(azim, view.get("el", 18.0), view)
        self.last_ax = ax
        self.plane(ax, image_alpha)
        ghost, segs, cols, heads, hcols, fl = [], [], [], [], [], []
        for k, p in enumerate(self.paths):
            if k % self.ghost_stride == 0:
                ghost.extend(np.stack([p["P"][:-1], p["P"][1:]], 1))
            fl.extend((c[0], c[2]) for c in p["cross"] if c[1] >= T)
            res = clip_path(p, T, T + trail)
            if res is None:
                continue
            pts, sidx = res
            lv = lognorm(p["Ifwd"][np.minimum(sidx, len(p["Ifwd"]) - 1)], self.Imax)
            rgba = colors_for(lv, 0.22 * self.a_dim / 0.13)
            rgba[:, 3] *= np.linspace(1.0, 0.15, len(pts) - 1) * self.fade
            segs.extend(np.stack([pts[:-1], pts[1:]], 1)); cols.append(rgba)
            if T >= p["L"][0] - 1e-9:
                heads.append(pts[0]); hcols.append(colors_for(lv[:1], 0.6)[0])
        if self.fade > 0.005:
            ax.add_collection3d(Line3DCollection(ghost, colors=[(0.5, 0.55, 0.7, 0.05 * self.a_dim / 0.13 * self.fade)],
                                                 linewidths=0.5 * self.lw, zorder=3))
            if segs:
                ax.add_collection3d(Line3DCollection(segs, colors=np.vstack(cols), linewidths=1.4 * self.lw, zorder=4))
        self.flashes(ax, fl)
        if heads:
            H = np.array(heads); hc = np.array(hcols); hc[:, 3] *= self.fade
            ax.scatter(H[:, 0], H[:, 1], H[:, 2], s=6 * self.dot, c=hc, depthshade=False, zorder=5)
        self.text(fig, "Forward: the same photons in nature",
                  "they brighten at each disk crossing and arrive together; color = intensity they carry",
                  [("carrying no light yet", DIM, "━━"), ("dim", CMAP(0.35), "━━"),
                   ("bright (log scale)", CMAP(0.95), "━━"),
                   ("disk crossing (n = 0, 1, 2)", CMAP(0.8), "●")], clock=T, view=view)
        return fig

    def plane_bbox(self, fig, ax):
        from mpl_toolkits.mplot3d import proj3d
        n, ea, eb = self.frame
        C = np.array([self.plane_d * n + sa * self.fov * ea + sb * self.fov * eb
                      for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        fig.canvas.draw()
        x2, y2, _ = proj3d.proj_transform(C[:, 0], C[:, 1], C[:, 2], ax.get_proj())
        xy = ax.transData.transform(np.column_stack([x2, y2]))
        return xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()


SCENE = None


def render(job):
    kind, i, T, azim, extra = job
    if kind == "back":
        fig = SCENE.backward(T, azim)
    else:
        trail, img, view = extra
        fig = SCENE.forward(T, azim, trail, img, view)
    path = os.path.join(SCENE.frames, f"f{i:05d}.png")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def main():
    global SCENE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spin", type=float, default=0.9)
    ap.add_argument("--inc", type=float, default=60.0, help="inclination [deg]")
    ap.add_argument("--ngrid", type=int, default=31, help="rays per side of the image-plane grid")
    ap.add_argument("--fov", type=float, default=12.0, help="half-width of that grid [r_g]")
    ap.add_argument("--box", type=float, default=30.0, help="half-width of the scene [r_g]")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=11.0, help="length of the backward and forward parts")
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--zoom", type=float, default=0.97)
    ap.add_argument("--center", type=float, default=0.5,
                    help="view center, as a fraction of the way from the hole to the image plane")
    ap.add_argument("--ds-min", type=float, default=0.15, help="thinning of the paths [r_g]")
    ap.add_argument("--dpi", type=int, default=100, help="100: 1280x720; 50: 640x360")
    ap.add_argument("--test", type=int, nargs="*", help="render only these frame numbers")
    args = ap.parse_args()
    a, inc = args.spin, args.inc

    # pixel centers, as grtrans and movie3d.py: pixels 2 fov / n wide
    ax1 = (np.arange(args.ngrid) + 0.5) / args.ngrid * 2 * args.fov - args.fov
    A, B = np.meshgrid(ax1, ax1)
    alpha, beta = A.ravel(), B.ravel()
    with Pool(args.procs) as pool:
        rays = pool.map(trace_one, [(al, be, a, inc) for al, be in zip(alpha, beta)], chunksize=8)
    # what each crossing adds to its pixel, as in AART's image: I_n times the
    # fudge factor for n >= 1, counted only inside AART's n-th lensing band
    contrib = np.zeros((3, len(alpha)))
    for i, ray in enumerate(rays):
        k = min(3, len(ray["I"]))
        contrib[:k, i] = ray["I"][:k]
    contrib *= np.array([1.0, ar.FUDGE, ar.FUDGE])[:, None] * ar.band_masks(alpha, beta, a, inc)
    d_plane = args.box * 1.05
    paths, frame = build_paths(rays, alpha, beta, contrib, a, d_plane, r_clip=args.box * 1.1, ds_min=args.ds_min)
    # clock zero: the last photon lands on the image plane
    t0 = min(p["L"][0] for p in paths)
    for p in paths:
        p["L"] = p["L"] - t0
        p["cross"] = [(c[0], c[1] - t0, c[2]) for c in p["cross"]]

    SCENE = Scene(paths, frame, a, inc, args.box, args.fov, args.ngrid, args.dpi)
    SCENE.plane_d, SCENE.zoom = d_plane, args.zoom
    SCENE.center = args.center * d_plane * frame[0]
    tag = f"a{a:g}_i{inc:g}_g{args.ngrid}".replace(".", "p") + (f"_dpi{args.dpi}" if args.dpi != 100 else "")
    SCENE.frames = os.path.join(OUTDIR, "frames_" + tag)

    # the backward part runs until 98% of the escaping rays have left the scene
    ends = np.array([p["L"][-1] for p in paths if not p["horizon"]])
    T_end = float(np.percentile(ends, 98))
    trail = 0.12 * T_end
    nb, hold, fps = int(args.seconds * args.fps), int(args.fps), args.fps
    # the view: seen from the side (70 deg from the observer), turning one way
    # through the backward part and back through the forward part, easing
    # between them
    n = frame[0]
    az_obs, el_obs = np.degrees(np.arctan2(n[1], n[0])), np.degrees(np.arcsin(n[2]))
    total = 2 * nb + 3 * hold
    w0, w1 = nb - fps, nb + hold + fps
    e = np.array([ease((k - w0) / (w1 - w0)) for k in range(total - 1)])
    az_path = np.concatenate([[az_obs + 70.0], az_obs + 70.0 + np.cumsum(6.25 / fps * (1 - e) - 6.8 / fps * e)])

    jobs, i = [], 0
    for k in range(nb):
        jobs.append(("back", i, T_end * k / (nb - 1), az_path[i], None)); i += 1
    for k in range(hold):
        jobs.append(("back", i, T_end, az_path[i], None)); i += 1
    for k in range(nb):
        jobs.append(("fwd", i, T_end * (1 - k / (nb - 1)), az_path[i], (trail, 0.0, None))); i += 1
    for k in range(2 * hold):
        jobs.append(("fwd", i, 0.0, az_path[min(i, total - 1)], (trail, min(1.0, (k + 1) / hold), None))); i += 1

    # the ending: turn to the observer's line of sight, the view center
    # sliding onto the plane and the zoom closing in until the face-on plane
    # is 72% of the frame's height, the scene fading over the second half;
    # then hold
    c0, c1 = SCENE.center, d_plane * n
    SCENE.fade = 0.0
    fig, axx = SCENE.axes(az_obs, el_obs, dict(center=c1, zoom=1.0, fade=0.0))
    x0, y0, x1, y1 = SCENE.plane_bbox(fig, axx)
    plt.close(fig)
    zoom1 = 0.72 * 7.2 * args.dpi / (y1 - y0)
    az_last, n_turn, n_hold = az_path[-1], int(4 * fps), int(2 * fps)
    for k in range(n_turn + n_hold):
        s = ease(k / (n_turn - 1))
        view = dict(el=18.0 + s * (el_obs - 18.0), center=c0 + s * (c1 - c0),
                    zoom=args.zoom * (zoom1 / args.zoom) ** s, fade=1.0 - ease((k / (n_turn - 1) - 0.5) * 2),
                    phase="end" if k >= n_turn // 2 else "turn")
        jobs.append(("fwd", i, 0.0, az_last + s * (az_obs - az_last), (trail, 1.0, view))); i += 1

    if args.test is not None:
        os.makedirs(SCENE.frames, exist_ok=True)
        jobs = [j for j in jobs if j[1] in set(args.test)]
    else:
        shutil.rmtree(SCENE.frames, ignore_errors=True)
        os.makedirs(SCENE.frames)
    nh = sum(p["horizon"] for p in paths)
    print(f"{len(paths)} rays ({nh} end at the horizon), backward part to {T_end:.1f} r_g/c, "
          f"{len(jobs)} frames", flush=True)
    with Pool(args.procs) as pool:
        for _ in pool.imap_unordered(render, jobs, chunksize=4):
            pass
    if args.test is not None:
        print("test frames in", SCENE.frames)
        return
    os.makedirs(MOVDIR, exist_ok=True)
    mp4 = os.path.join(MOVDIR, f"raypaths_aart_{tag}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", os.path.join(SCENE.frames, "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4], check=True)
    print("wrote", mp4)


if __name__ == "__main__":
    main()
