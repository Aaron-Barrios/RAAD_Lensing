"""Fit and deploy the two-branch EHT estimator described in eht_hybrid_protocol.md."""
import argparse
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree


from . import eht_factorial as direct
from .data import load_dataset
from .eht_final import SPLITS, directional_folds
from .eht_rival import multiscale_features, read_split
from .eht_rival_score import RESULTS, write_csv

SETTINGS = list(product((2, 3, 4), (False, True)))


def pixels(images):
    images = np.asarray(images, dtype=float)
    if images.ndim != 3 or images.shape[1:] != (64, 64) or not np.isfinite(images).all():
        raise ValueError("Expected finite raw EHT images shaped (N,64,64)")
    return multiscale_features(images)


def coordinates(y, cosine):
    tilt = np.deg2rad(y[:, 1])
    return np.column_stack((np.arccos(y[:, 0]) * (2 / np.pi),
                            np.cos(tilt) if cosine else tilt * (2 / np.pi)))


def decode(u, cosine):
    return np.column_stack((np.cos(u[:, 0] * np.pi / 2),
                            np.rad2deg(np.arccos(u[:, 1])) if cosine else 90 * u[:, 1]))


def powers(u, exponents):
    return np.prod(u[:, None, :] ** exponents, axis=2)


def fit_forward(x, y, degree, cosine):
    center = x.mean(0)
    _, s, vt = np.linalg.svd(x - center, full_matrices=False)
    # Partial whitening retains amplitude information while exposing fainter modes.
    basis = vt[:24].T / np.sqrt(np.maximum(s[:24], s[0] * 1e-7))
    z = (x - center) @ basis
    sites = coordinates(y, cosine)
    exponents = np.array([(i, j) for i in range(degree+1) for j in range(degree+1-i)])
    origin, span = sites.mean(0), np.ptp(sites, axis=0)
    design = powers((sites-origin)/span, exponents)
    coef = np.linalg.lstsq(design, z, rcond=1e-9)[0]
    # Measure spacing per axis using only the levels present in this fit.
    width = 1.6 * np.array([np.median(np.diff(np.unique(v))) for v in sites.T])
    kernel = np.exp(-0.5 * cdist(sites/width, sites/width, "sqeuclidean"))
    weights = solve(kernel + 1e-4*np.eye(len(y)), z-design@coef, assume_a="pos")
    return dict(center=center, basis=basis, sites=sites, exponents=exponents, origin=origin,
                span=span, coef=coef, width=width, weights=weights, cosine=np.array(cosine))


def forward(u, m, jac=False):
    normalized = (u-m["origin"])/m["span"]
    exps = m["exponents"]
    k = np.exp(-0.5 * cdist(u/m["width"], m["sites"]/m["width"], "sqeuclidean"))
    value = powers(normalized, exps) @ m["coef"] + k @ m["weights"]
    if not jac:
        return value
    derivatives = []
    for axis in range(2):
        lowered = exps.copy()
        lowered[:, axis] = np.maximum(0, lowered[:, axis]-1)
        polynomial = (powers(normalized, lowered)*exps[:,axis]) @ m["coef"] / m["span"][axis]
        radial = k * (m["sites"][:,axis]-u[:,axis,None]) / m["width"][axis]**2
        derivatives.append(polynomial + radial @ m["weights"])
    return value, np.stack(derivatives, axis=2)


def invert(x, model):
    observed = (x-model["center"]) @ model["basis"]
    axis = np.linspace(0, 1, 41)
    grid = np.array(list(product(axis, axis)))
    start = cKDTree(forward(grid, model)).query(observed)[1]
    u = grid[start].copy()
    for _ in range(15):
        value, jac = forward(u, model, True)
        residual = value-observed
        jt = jac.transpose(0,2,1)
        step = np.linalg.solve(jt@jac + 1e-12*np.eye(2), jt@residual[:,:,None])[:,:,0]
        best, loss = u.copy(), (residual**2).sum(1)
        for damping in (1., .25, .0625):
            trial = (u-damping*step).clip(0,1)
            error = ((forward(trial,model)-observed)**2).sum(1)
            better = error<loss
            best[better], loss[better] = trial[better], error[better]
        if np.max(abs(best-u)) < 1e-8:
            break
        u = best
    return decode(u, bool(model["cosine"]))


def select(x, y, grid):
    held = (grid[:,0]+2*grid[:,1]) % 5 == 0
    folds = [(~held, held, "interior")]
    folds.extend((train,corner,"exterior") for train,_,corner in directional_folds(grid))
    rows = []
    for idx, (degree, cosine) in enumerate(SETTINGS):
        for fold, (train, test, region) in enumerate(folds):
            model = fit_forward(x[train],y[train],degree,cosine)
            mae = abs(invert(x[test],model)-y[test]).mean(0)
            rows.append(dict(setting=idx,degree=degree,cosine=cosine,fold=fold,region=region,
                             spin=mae[0],inclination=mae[1],n=int(test.sum())))
    selected = {}
    for region in ("interior","exterior"):
        ranking = [[np.mean([r[target] for r in rows if r["setting"]==idx and r["region"]==region])
                    for target in ("spin","inclination")] for idx in range(len(SETTINGS))]
        selected[region] = np.argmin(ranking,axis=0).tolist()
    return selected,rows


def components(images, folder):
    folder = Path(folder)
    cfg = json.loads((folder/"config.json").read_text())
    d = (direct.predict(images,folder/"control")+direct.predict(images,folder/"combined"))/2
    x = pixels(images)
    choices = cfg["choices"]
    estimates = {}
    for idx in set(choices["interior"]+choices["exterior"]):
        with np.load(folder/f"forward_{idx}.npz") as archive:
            estimates[idx] = invert(x,dict(archive))
    lo, hi = np.array(cfg["bounds"])
    distance = np.max(
        np.maximum(lo-d,d-hi).clip(0)/(hi-lo),axis=1)
    gate = np.minimum(distance/.12,1)[:,None]
    def branch(region):
        return np.column_stack([estimates[idx][:,axis] for axis,idx in enumerate(choices[region])])
    f = (1-gate)*branch("interior") + gate*branch("exterior")
    direct_weight = (1-gate)/3 + gate*np.array([1/3,.1])
    return {"hybrid":direct_weight*d+(1-direct_weight)*f,"forward":f,"direct_mean":d}


def predict(images, folder):
    return components(images,folder)["hybrid"]


def run(out):
    data = load_dataset(RESULTS.parent/"dataset.zip")
    pending = []
    for split in SPLITS:
        ref = RESULTS/"eht-factorial"/"combined"/split
        tr,va,te = read_split(data,ref)
        folder = out/split
        folder.mkdir(parents=True,exist_ok=False)
        for arm in ("control","combined"):
            source = RESULTS/"eht-factorial"/arm/split
            if (source/"split.csv").read_bytes() != (ref/"split.csv").read_bytes():
                raise ValueError("Mismatched parent manifests")
            if json.loads((source/"config.json").read_text())["archive_sha256"] != data.archive_sha256:
                raise ValueError("Parent dataset mismatch")
            (folder/arm).mkdir()
            for name in ("model.npz","config.json"):
                shutil.copyfile(source/name,folder/arm/name)
        shutil.copyfile(ref/"split.csv",folder/"split.csv")
        x, y = pixels(data.images["eht"][tr]),data.targets[tr]
        choices, rows = select(x,y,data.grid[tr])
        write_csv(folder/"selection.csv",rows)
        for idx in set(choices["interior"]+choices["exterior"]):
            np.savez_compressed(folder/f"forward_{idx}.npz",**fit_forward(x,y,*SETTINGS[idx]))
        cfg = dict(choices=choices,bounds=[y.min(0).tolist(),y.max(0).tolist()],archive_sha256=data.archive_sha256)
        (folder/"config.json").write_text(json.dumps(cfg,indent=2))
        pending.append((folder,te))
        print("Fitted",split,choices,flush=True)
    infer(data, pending)


def infer(data, pending):
    for folder,te in pending:
        images = data.images["eht"][te]
        branches = components(images,folder)
        if not np.allclose(predict(images[:5],folder),branches["hybrid"][:5],atol=[1e-7,1e-5],rtol=0):
            raise ValueError("Batch replay exceeded physical-unit tolerance")
        write_csv(folder/"predictions.csv",[
            dict(method=name,simulation_id=data.ids[i],spin=data.targets[i,0],inclination_deg=data.targets[i,1],
                 spin_pred=p[0],inclination_pred_deg=p[1]) for name,preds in branches.items()
            for i,p in zip(te,preds,strict=True)])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-hybrid")
    run(parser.parse_args().out)
