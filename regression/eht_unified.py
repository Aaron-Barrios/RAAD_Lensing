"""Continuous EHT inverse regression with a validation-selected exterior continuation."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .data import load_dataset
from .eht_rival import kernel_fit, multiscale_features, projection, read_split
from .report import csv_write
from .run import ROOT, json_write


DIMS = (4, 8, 16, 32)
RIDGES = (1e-9, 1e-5, .001)
WIDTHS = (.1, .4, 1.)
CHANNELS = ((0, 1, 2), (3, 4))
MAXIMUM = np.array([1., 90.])


def responses(y):
    spin, inc = y.T
    z1 = 1 + np.cbrt(1-spin**2) * (np.cbrt(1+spin) + np.cbrt(1-spin))
    z2 = np.sqrt(3*spin**2 + z1**2)
    isco = 3 + z2 - np.sqrt(np.maximum(0, (3-z1)*(3+z1+2*z2)))
    return np.column_stack([spin, spin**3, isco, inc, np.cos(np.deg2rad(inc))])


def decode(value, channel):
    if channel == 1:
        return np.cbrt(value)
    if channel == 2:
        radius = value.clip(1, 6)
        return np.sqrt(radius) * (4 - np.sqrt(3*radius - 2)) / 3
    if channel == 4:
        return np.rad2deg(np.arccos(value.clip(0, 1)))
    return value


def cubic(x, model):
    z = (x - model["center"]) @ model["basis"]
    sites = model["sites"]
    linear = np.column_stack([np.ones(len(z)), z]) @ model["coef"][len(sites):]
    full = linear + cdist(z, sites)**3 @ model["coef"][:len(sites)]
    return full, linear, excess(z, sites.min(0), sites.max(0)).max(1)


def excess(query, low, high):
    return np.maximum(0, np.maximum(low-query, query-high)) / np.maximum(high-low, 1e-12)


def design(z, degree):
    if degree == 1:
        return z
    a, b = np.triu_indices(z.shape[1])
    return np.column_stack([z, z[:, a]*z[:, b]])


def tail_fit(x, targets, dim, degree, ridge):
    center, basis = projection(x, dim)
    z = (x-center) @ basis
    basis = basis / np.maximum(z.std(0), 1e-10)
    terms = design((x-center) @ basis, degree)
    mean = terms.mean(0)
    centered = terms - mean
    gram = centered.T @ centered
    coef = np.linalg.solve(gram + ridge * len(x) * np.eye(len(gram)), centered.T @ (targets-targets.mean(0)))
    return dict(center=center, basis=basis, degree=degree, mean=mean, coef=coef, intercept=targets.mean(0))


def tail_eval(x, model):
    terms = design((x-model["center"]) @ model["basis"], int(model["degree"]))
    return (terms-model["mean"]) @ model["coef"] + model["intercept"]


def base_outputs(x, ytrain, models, channels):
    full, linear, feature_distance = [], [], []
    for model, channel in zip(models, channels):
        values, affine, outside = cubic(x, model)
        full.append(decode(values[:, channel], channel))
        linear.append(decode(affine[:, channel], channel))
        feature_distance.append(outside)
    raw = np.column_stack(full)
    label_dist = excess(raw, ytrain.min(0), ytrain.max(0)).max(1)
    distance = np.maximum(np.column_stack(feature_distance), label_dist[:, None])
    return raw, np.column_stack(linear), distance


def blend(base, tail, distance, width):
    weight = -np.expm1(-np.square(distance/width))
    return base + weight*(tail-base)


def kernel_models(x, y, settings):
    return [kernel_fit(x, responses(y), min(dim,len(x)-3), ridge) for dim, ridge, _ in settings]


def base_select(x, y, vx, vy):
    trials = []
    best = [np.inf, np.inf]
    selected = [None, None]
    for dim, ridge in product(DIMS, RIDGES):
        model = kernel_fit(x, responses(y), dim, ridge)
        values = cubic(vx, model)[0]
        for axis, channels in enumerate(CHANNELS):
            for ch in channels:
                pred = decode(values[:, ch], ch).clip(0, MAXIMUM[axis])
                loss = abs(pred-vy[:, axis]).mean()
                trials.append(dict(dim=dim,ridge=ridge,channel=ch,validation_mae=loss))
                if loss < best[axis]:
                    best[axis], selected[axis] = loss, (dim,ridge,ch)
    return selected, trials


def alternatives(x, y, vx, raw, distance, axis):
    yield ("unchanged",), raw[:, axis]
    for dim, degree, ridge in product((4, 8, 16, 32), (1, 2), (1e-6, .001, .03)):
        model = tail_fit(x, responses(y), dim, degree, ridge)
        values = tail_eval(vx, model)
        for ch, width in product(CHANNELS[axis], WIDTHS):
            proposal = decode(values[:, ch], ch)
            yield (dim,degree,ridge,ch,width), blend(raw[:,axis],proposal,distance[:,axis],width)


def select_continuation(x, y, grid, settings, control):
    losses = [{}, {}]
    taper_losses = {w:0. for w in WIDTHS}
    counts = []
    for margin in (2, 3):
        inside = ((grid>=grid.min(0)+margin) & (grid<=grid.max(0)-margin)).all(1)
        if inside.sum() < 12 or inside.all():
            raise ValueError("Insufficient training IDs for inner strip")
        tx, ty, vx, vy = x[inside], y[inside], x[~inside], y[~inside]
        counts.append([len(tx),len(vx)])
        raw, _, distance = base_outputs(vx, ty, kernel_models(tx,ty,settings), [s[2] for s in settings])
        for axis in range(2):
            for key,pred in alternatives(tx,ty,vx,raw,distance,axis):
                loss = abs(pred.clip(0,MAXIMUM[axis])-vy[:,axis]).mean()
                losses[axis][key] = losses[axis].get(key,0.) + loss/2
        frozen = [(control[0],control[1],ch) for ch in (0,3)]
        r, affine, dist = base_outputs(vx,ty,kernel_models(tx,ty,frozen),(0,3))
        for w in WIDTHS:
            err = abs(blend(r,affine,dist,w).clip(0,MAXIMUM)-vy) / np.ptp(ty,axis=0)
            taper_losses[w] += err.mean()/2
    return [min(e,key=e.get) for e in losses], min(taper_losses,key=taper_losses.get), counts


def predict(images, folder):
    """Recover spin and inclination from an (N,64,64) batch of raw EHT reconstructions."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (64, 64) or not np.isfinite(images).all():
        raise ValueError("Expected finite images with shape (N,64,64)")
    x = multiscale_features(images / cfg["scale"])
    models = []
    for axis in range(2):
        with np.load(folder / f"base_{axis}.npz") as saved:
            models.append(dict(saved))
    estimates, _, distance = base_outputs(x, np.array(cfg["training_bounds"]), models,
                                          [s[2] for s in cfg["settings"]])
    for axis, key in enumerate(cfg["tails"]):
        if key != ["unchanged"]:
            with np.load(folder / f"tail_{axis}.npz") as model:
                proposal = decode(tail_eval(x, model)[:, key[3]], key[3])
            estimates[:, axis] = blend(estimates[:, axis], proposal, distance[:, axis], key[4])
    return estimates.clip(0, MAXIMUM)


def run(dataset, split, base, out):
    rect = split in ("central","shifted")
    if rect:
        ref = base/"eht-extrapolation"/split
    elif split=="random":
        ref = base/"eht-forward-search"
    else:
        ref = base/"archive-cnn"/split
    config=json.loads((ref/"config.json").read_text())
    if config["dataset_sha256"] != dataset.dataset_sha256 or config["archive_sha256"] != dataset.archive_sha256:
        raise ValueError("Archive identity mismatch")
    tr,va,te=read_split(dataset,ref)
    scale=config.get("scale",config.get("intensity_scale"))
    features=multiscale_features(dataset.images["eht"]/scale)
    x,y=features[tr],dataset.targets[tr]
    out.mkdir(parents=True, exist_ok=False)
    (out/"split.csv").write_bytes((ref/"split.csv").read_bytes())
    settings,trials=base_select(x,y,features[va],dataset.targets[va])
    csv_write(out/"validation.csv",trials)
    control=(32,.001) if rect else (8,1e-5)
    tails,width,counts=select_continuation(x,y,dataset.grid[tr],settings,control)
    json_write(out/"config.json",dict(settings=settings,tails=tails,taper_width=width,inner_counts=counts,
               control=control,archive_sha256=dataset.archive_sha256,scale=scale,training_bounds=[y.min(0).tolist(),y.max(0).tolist()]))
    vx=features[te]
    baseline=kernel_models(x,y,[(control[0],control[1],0)])[0]
    np.savez(out/"control.npz",**baseline)
    raw,affine,dist=base_outputs(vx,y,[baseline,baseline],[0,3])
    estimates={"kernel":raw,"taper":blend(raw,affine,dist,width)}
    models=kernel_models(x,y,settings)
    unified,_,distance=base_outputs(vx,y,models,[s[2] for s in settings])
    for axis,key in enumerate(tails):
        np.savez(out/f"base_{axis}.npz",**models[axis])
        if key==("unchanged",):
            continue
        dim,degree,ridge,ch,w=key
        model=tail_fit(x,responses(y),dim,degree,ridge)
        np.savez(out/f"tail_{axis}.npz",**model)
        proposal=decode(tail_eval(vx,model)[:,ch],ch)
        unified[:,axis]=blend(unified[:,axis],proposal,distance[:,axis],w)
    estimates["unified"]=unified
    rows=[]
    for method,values in estimates.items():
        values=values.clip(0,MAXIMUM)
        for idx,p in zip(te,values,strict=True):
            rows.append(dict(method=method,simulation_id=dataset.ids[idx],spin=dataset.targets[idx,0],
                        inclination_deg=dataset.targets[idx,1],spin_pred=p[0],inclination_pred_deg=p[1]))
    csv_write(out/"predictions.csv",rows)
    print(split,settings,tails,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"data/regression-results/eht-unified")
    args=parser.parse_args()
    ds=load_dataset(ROOT/"data/dataset.zip")
    for split in ("random","spin_gap","inclination_gap","central","shifted"):
        run(ds,split,ROOT/"data/regression-results",args.out/split)


if __name__=="__main__":
    main()
