"""Matched factorial study of ring descriptors and fold-local axial supervision."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import eht_final as base
from .data import load_dataset
from .eht_rival import read_split
from .report import csv_write
from .run import ROOT, json_write


ARMS = ("control", "ring", "neighbor", "combined")
RING_DIM = 10


def ring_features(images):
    y, x = np.indices((64, 64)) - 31.5
    radius = np.hypot(x, y)
    phi = np.arctan2(y, x)
    full = images.sum(axis=(1, 2))
    result = []
    for lo, hi in ((4, 8), (8, 12)):
        mask = (radius >= lo) & (radius < hi)
        values = images[:, mask]
        flux = values.sum(axis=1)
        result.append(np.divide(flux, full, out=np.zeros_like(flux), where=abs(full)>1e-15))
        for harmonic in (1, 2):
            amplitude = abs(values @ np.exp(1j * harmonic * phi[mask]))
            result.append(np.divide(amplitude, abs(flux), out=np.zeros_like(amplitude), where=abs(flux)>1e-15))
        positive = np.maximum(values, 0)
        weights = positive / np.maximum(positive.sum(1, keepdims=True), 1e-15)
        mean = weights @ radius[mask]
        sd = np.sqrt((weights*(radius[mask]-mean[:,None])**2).sum(1))
        result.extend([mean/12, sd/12])
    return np.column_stack(result)


def ring_views(images, scale):
    views = base.image_views(images, scale)
    ring = ring_features(np.asarray(images,dtype=float))
    return {key:np.column_stack((pixels,ring)) for key,pixels in views.items()}


def ring_projection(x):
    energy = x.var(axis=0)
    weight = np.sqrt(energy[:-RING_DIM].sum()/max(energy[-RING_DIM:].sum(),1e-15))
    scales = np.ones(x.shape[1])
    scales[-RING_DIM:] = weight
    _, basis = base.fit_projection(x*scales)
    return x.mean(axis=0), basis*scales[:,None]


def strict_edges(grid, labels):
    lookup = {tuple(key):i for i,key in enumerate(grid)}
    sources, destinations, factors, weights = [], [], [], []
    for axis in range(2):
        offset = np.eye(2,dtype=int)[axis]
        edges = [(i,lookup[tuple(key+offset)]) for i,key in enumerate(grid) if tuple(key+offset) in lookup]
        if not edges:
            raise ValueError("No within-fit axial pairs")
        a,b=np.asarray(edges).T
        spacing=abs(labels[b,axis]-labels[a,axis])
        sources.extend(a)
        destinations.extend(b)
        factors.extend(np.median(spacing)/spacing)
        weights.extend(np.full(len(a),.5/len(a)))
    return tuple(np.asarray(v) for v in (sources,destinations,factors,weights))


def smooth_decode(theta, limits, axis, channel):
    bounded=np.clip(theta,*limits)
    # Training coordinates are strictly interior to the physical domain.
    eps=1e-6
    deriv=(base.physical(bounded+eps,axis,channel)-base.physical(bounded-eps,axis,channel))/(2*eps)
    return base.physical(bounded,axis,channel)+(theta-bounded)*deriv,deriv


def edge_refiners(labels, grid):
    src,dst,spacing,mass=strict_edges(grid,labels)
    def make(axis,channel):
        target=labels[:,axis]
        scale=spacing/np.ptp(target)
        def refine(f,theta,origin,system,initial):
            limits=(theta.min(),theta.max())
            w=mass*len(f)*np.ptp(theta)**2
            def evaluate(coef, jacobian=False):
                sine,cosine=(f@coef.reshape(2,-1).T).T
                response,derivative=smooth_decode(origin+np.arctan2(sine,cosine),limits,axis,channel)
                residual=response-target
                err=(residual[dst]-residual[src])*scale
                if jacobian:
                    g=derivative/np.maximum(sine*sine+cosine*cosine,1e-12)
                    j=np.column_stack(((g*cosine)[:,None]*f,(-g*sine)[:,None]*f))
                    return err,(j[dst]-j[src])*scale[:,None]
                offset=coef-initial
                huber=np.where(abs(err)<=.05,err**2,.1*abs(err)-.0025)
                return offset@system@offset + w@huber
            coef=initial
            for _ in range(2):
                error,j=evaluate(coef,True)
                robust=w*np.minimum(1.,.05/np.maximum(abs(error),1e-15))
                gradient=system@(coef-initial)+j.T@(robust*error)
                step=cho_solve(cho_factor(system+j.T@(robust[:,None]*j)),gradient)
                previous=evaluate(coef)
                for damping in (1.,.5,.25,.125,.0625):
                    candidate=coef-damping*step
                    if evaluate(candidate)<previous:
                        coef=candidate
                        break
                else:
                    break
            return coef
        return refine
    return {(axis,ch):make(axis,ch) for axis in range(2) for ch in range(3)}


def predict(images, folder):
    import json
    arm=json.loads((Path(folder)/"config.json").read_text())["arm"]
    return base.predict(images,folder,ring_views if arm in ("ring","combined") else base.image_views)


def main():
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"data/regression-results/eht-factorial")
    args=parser.parse_args()
    dataset=load_dataset(ROOT/"data/dataset.zip")
    pending=[]
    for arm in ARMS:
        ring=arm in ("ring","combined")
        neighbor=arm in ("neighbor","combined")
        view_fn=ring_views if ring else base.image_views
        for split in base.SPLITS:
            ref=ROOT/"data/regression-results/eht-final"/split
            tr,va,te=read_split(dataset,ref)
            cfg=json.loads((ref/"config.json").read_text())
            if cfg["archive_sha256"]!=dataset.archive_sha256 or set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te):
                raise ValueError("Invalid archive or split")
            out=args.out/arm/split
            out.mkdir(parents=True,exist_ok=False)
            print("Fitting",arm,split,flush=True)
            scale=cfg["scale"]
            state,config,risks,candidates=base.fit(view_fn(dataset.images["eht"][tr],scale),dataset.targets[tr],
                view_fn(dataset.images["eht"][va],scale),dataset.targets[va],dataset.grid[tr],
                ring_projection if ring else base.fit_projection,edge_refiners if neighbor else None)
            config.update(arm=arm,scale=scale,archive_sha256=dataset.archive_sha256)
            json_write(out/"config.json",config)
            np.savez_compressed(out/"model.npz",**state)
            (out/"split.csv").write_bytes((ref/"split.csv").read_bytes())
            csv_write(out/"strip_scores.csv",[dict(axis=axis,setting=k,loss=v) for axis,risk in enumerate(risks)
                      for k,v in risk.items()])
            csv_write(out/"validation_scores.csv",[dict(setting=k,spin=v[0],inclination=v[1]) for k,v in candidates])
            pending.append((out,te))
    for out,te in pending:
        pred=predict(dataset.images["eht"][te],out)
        csv_write(out/"predictions.csv",[dict(method="direct",simulation_id=dataset.ids[i],spin=dataset.targets[i,0],
                  inclination_deg=dataset.targets[i,1],spin_pred=p[0],inclination_pred_deg=p[1])
                  for i,p in zip(te,pred,strict=True)])


if __name__=="__main__":
    main()
