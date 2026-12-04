"""Full paths of the rays AART traces, for the 3D movie (aart_movie3d.py).

AART computes, for each pixel, only where its ray crosses the equatorial disk
for the 1st, 2nd and 3rd time (n = 0, 1, 2) and the intensity picked up there,
I_n = g^p J(r_n).  It never follows the path in between.  This module
integrates the same null geodesics through Kerr numerically (Hamilton's
equations in Boyer-Lindquist coordinates, Mino time), so the paths can be
drawn, and takes the intensity at each crossing from AART itself.
check_against_aart() compares the crossing radii of the two.

Emission model (as in generating_images.ipynb): gamma = -3/2, mu = r_-,
sigma = 1/2, p = 3, Keplerian outside the ISCO and plunging inside,
fudge factor 1.5 on n >= 1.

Positions are Kerr-Schild (ingoing): t_KS = t_BL + ln(Delta) + ln[(r-r+)/(r-r-)]/s,
phi_KS = phi_BL + (a/2s) ln[(r-r+)/(r-r-)], s = sqrt(1-a^2), so rays that
fall toward the horizon do not wind up infinitely in phi.
"""
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AART_DIR = os.path.join(ROOT, "aart")

FUDGE = 1.5
R_START = 1e6         # where each ray starts (the camera is at infinity; Mino time beyond is ~1/R_START)
HORIZON_EPS = 0.02      # stop this far outside r+


# --- Kerr helpers -----------------------------------------------------------------
def horizons(a):
    s = np.sqrt(1 - a * a)
    return 1 + s, 1 - s


def r_isco(a):
    Z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    Z2 = np.sqrt(3 * a * a + Z1 * Z1)
    return 3 + Z2 - np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))


def to_ks(r, t, ph, a):
    rp, rm = horizons(a)
    s = np.sqrt(1 - a * a)
    lg = np.log(np.abs((r - rp) / (r - rm)))
    return t + np.log(np.abs(r * r - 2 * r + a * a)) + lg / s, ph + a / (2 * s) * lg


# --- AART ---------------------------------------------------------------------------
_AART = {}


def aart(a, inc):
    """AART's modules with the simulation's emission parameters set (as
    set_aart in generating_images.ipynb)."""
    if not _AART:
        cwd = os.getcwd()
        os.chdir(AART_DIR)
        sys.path.insert(0, AART_DIR)
        from aart_func import lb_f, raytracing_f, intensity_f, rprofs_f
        import params
        os.chdir(cwd)
        _AART.update(mods=[params, lb_f, raytracing_f, intensity_f, rprofs_f],
                     rt=raytracing_f, it=intensity_f)
    vals = dict(spin_case=a, i_case=inc, thetao=np.radians(inc), gammap=-1.5,
                mup=horizons(a)[1], sigmap=0.5, gfactor=3, sub_kep=1.0, betar=1.0,
                betaphi=1.0, fudge=FUDGE, isco=r_isco(a))
    for m in _AART["mods"]:
        for k, v in vals.items():
            setattr(m, k, v)
    return _AART["rt"], _AART["it"]


def aart_crossings(alpha, beta, a, inc):
    """AART's source radius r_n and intensity I_n (unweighted) for each pixel,
    n = 0, 1, 2.  Values for crossings that do not exist are meaningless;
    the geodesic integration decides which exist.

    AART takes the sign of p_theta at the camera as sign(beta), which is 0
    at beta = 0 exactly and gives a wrong r_n on that row (AART's own image
    grids have an even number of points, so they never contain beta = 0).
    beta = 0 is moved to 1e-9 here; r_n is continuous across it."""
    rt, it = aart(a, inc)
    beta = np.where(np.asarray(beta) == 0, 1e-9, beta)
    grid = np.column_stack([alpha, beta]).astype(float)
    mask = np.ones(len(alpha), bool)
    th = np.radians(inc)
    rs_all, I_all = [], []
    with np.errstate(all="ignore"):
        for n in range(3):
            rs, sign, _, _ = rt.calculate_observables(grid, mask, th, a, n, distance=1e5)
            I = it.bright_radial(grid, mask, sign, a, rs, r_isco(a), th)
            rs_all.append(np.real(rs)); I_all.append(np.nan_to_num(np.real(I)))
    return np.array(rs_all), np.array(I_all)


# --- the geodesic -------------------------------------------------------------------
def trace(alpha, beta, a, inc, r_out=R_START, n_samples=3000):
    """One ray, followed back in time from the camera (E = 1).

    Returns the samples (r, theta, phi_KS, t_KS) from the camera backward,
    the equatorial crossings (r, theta, phi_KS, t_KS) in order n = 0, 1, ...,
    and whether the ray ends at the horizon."""
    th_o = np.radians(inc)
    lam = -alpha * np.sin(th_o)
    eta = (alpha ** 2 - a ** 2) * np.cos(th_o) ** 2 + beta ** 2
    rp, _ = horizons(a)

    def rhs(_, y):
        r, th, ph, t, pr, pth = y
        D = r * r - 2 * r + a * a
        s, c = np.sin(th), np.cos(th)
        P = r * r + a * a - a * lam
        return [D * pr,
                pth,
                a * P / D + (lam - a * s * s) / (s * s),
                (r * r + a * a) * P / D + a * (lam - a * s * s),
                -(r - 1) * pr * pr + (2 * r * P * D - P * P * (r - 1)) / (D * D),
                lam * lam * c / s ** 3 - a * a * s * c]

    # at the camera: |p_theta| = |beta|; beta > 0 means the photon comes from
    # the north side, so theta was increasing (p_theta > 0) on arrival
    r0 = R_START
    D0 = r0 * r0 - 2 * r0 + a * a
    P0 = r0 * r0 + a * a - a * lam
    R0 = P0 * P0 - D0 * (eta + (lam - a) ** 2)
    pr0 = np.sqrt(R0) / D0                       # outgoing on arrival
    y0 = [r0, th_o, 0.0, 0.0, pr0, np.sign(beta) * abs(beta)]

    def horizon(_, y):
        return y[0] - (rp + HORIZON_EPS)
    horizon.terminal = True

    def escape(_, y):
        return y[0] - (r_out + 1e-6)
    escape.terminal = True
    escape.direction = 1

    def equator(_, y):
        # cos(theta), not theta - pi/2: a ray with lambda = 0 (alpha = 0) can
        # pass over a pole, after which theta runs negative and the equator
        # is at theta = -pi/2
        return np.cos(y[1])

    sol = solve_ivp(rhs, (0.0, -50.0), y0, method="DOP853", rtol=1e-10, atol=1e-12,
                    events=(horizon, escape, equator), dense_output=True)
    s_end = sol.t[-1]
    sig = np.linspace(0.0, s_end, n_samples)    # Mino time crowds the samples where r is small
    Y = sol.sol(sig)
    t_ks, ph_ks = to_ks(Y[0], Y[3], Y[2], a)
    cross = []
    for s_c, y_c in zip(sol.t_events[2], sol.y_events[2]):
        tk, pk = to_ks(y_c[0], y_c[3], y_c[2], a)
        cross.append((y_c[0], y_c[1], pk, tk, s_c, np.sign(y_c[4])))
    return dict(sigma=sig, r=Y[0], th=Y[1], ph=ph_ks, t=t_ks, cross=cross, lam=lam, eta=eta,
                horizon=len(sol.t_events[0]) > 0)


def crossing_intensity(ray, a, inc):
    """I_n = g^p J(r_n) at each of the ray's crossings, with AART's own
    redshift (gDisk outside the ISCO, gGas inside) and profile, unweighted.
    The sign AART calls redshift_sign is that of p^r at the source, which the
    integration knows; so this does not depend on AART's ray tracing, which
    fails near beta = 0."""
    _, it = aart(a, inc)
    isco, rp = r_isco(a), horizons(a)[0]
    out = []
    with np.errstate(all="ignore"):
        for c in ray["cross"]:
            r = np.array([c[0]]); b = np.array([c[5]])
            lam, eta = np.array([ray["lam"]]), np.array([ray["eta"]])
            g = it.gDisk(r, a, b, lam, eta) if c[0] >= isco else it.gGas(r, a, b, lam, eta)
            I = np.real(g[0]) ** 3 * it.ilp.profile(r, a, -1.5, horizons(a)[1], 0.5)[0]
            out.append(0.0 if (c[0] <= rp or not np.isfinite(I)) else float(I))
    return np.array(out)


def band_masks(alpha, beta, a, inc):
    """Which pixels AART counts crossing n in: inside the n-th lensing band,
    as lb_f.grid_mask decides it.  A ray outside the band can still cross the
    disk an (n+1)-th time (usually far out and faint); AART's image leaves
    that crossing out, and so does the movie."""
    aart(a, inc)
    lb_f, params = _AART["mods"][1], _AART["mods"][0]
    ac, bc = lb_f.spacedmarks(*lb_f.CritCurve(a, inc), params.npointsS)
    h = lb_f.hulls(ac, bc)
    pts = np.column_stack([alpha, beta])
    return np.array([~lb_f.in_hull(pts, h[2 * n]) & lb_f.in_hull(pts, h[2 * n + 1]) for n in range(3)])


def check_against_aart(a=0.9, inc=60.0, n=15, fov=12.0):
    """Relative differences between the geodesic and AART, over an n x n grid
    (rows and columns on the axes left out, where AART fails): crossing radius
    r_n and intensity I_n, as (count, median, max) for each n."""
    ax = (np.arange(n) + 0.5) / n * 2 * fov - fov
    ax = ax[np.abs(ax) > 1e-9]
    A, B = np.meshgrid(ax, ax)
    A, B = A.ravel(), B.ravel()
    rs, Is = aart_crossings(A, B, a, inc)
    er, ei = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
    for i in range(len(A)):
        ray = trace(A[i], B[i], a, inc)
        Ig = crossing_intensity(ray, a, inc)
        for k, c in enumerate(ray["cross"][:3]):
            if np.isfinite(rs[k, i]) and rs[k, i] > 0:
                er[k].append(abs(c[0] - rs[k, i]) / c[0])
                if Is[k, i] > 0:
                    ei[k].append(abs(Ig[k] - Is[k, i]) / Is[k, i])
    s = lambda v: (len(v), float(np.median(v)), float(np.max(v))) if v else None
    return {k: dict(r=s(er[k]), I=s(ei[k])) for k in range(3)}


if __name__ == "__main__":
    for a, inc in ((0.9, 60.0), (0.5, 17.0), (0.99, 80.0)):
        print(f"a={a}, i={inc}:", check_against_aart(a, inc), flush=True)
