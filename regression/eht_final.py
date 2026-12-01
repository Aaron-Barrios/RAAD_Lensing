"""Search-free inversion by projective regression and a support-weighted residual kernel."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from .eht_rival import multiscale_features, read_split
from .eht_unified import responses, decode
from .data import load_dataset
from .report import csv_write
from .run import ROOT, json_write


SPLITS = ("random", "spin_gap", "inclination_gap", "central", "shifted")
VIEWS = ("linear", "root", "log")
LIMIT = (1., 90.)


def image_views(images, scale):
    x = np.asarray(images, dtype=np.float64) / scale
    if x.ndim != 3 or x.shape[1:] != (64, 64) or not np.isfinite(x).all():
        raise ValueError("Expected finite EHT pixels of shape (N,64,64)")
    return {name: multiscale_features(pixels) for name, pixels in
            zip(VIEWS, (x, np.sign(x)*np.sqrt(abs(x)), np.arcsinh(50*x)), strict=True)}


def fit_projection(x):
    center = x.mean(0)
    _, singular, vectors = np.linalg.svd(x-center, full_matrices=False)
    n = min(48, len(x)-2)
    basis = vectors[:n].T * np.sqrt(len(x)-1) / np.maximum(singular[:n], singular[0]*1e-7)
    return center, basis


def design(z, dim, degree):
    features = z[:, :dim]
    if degree == 2:
        a,b = np.triu_indices(min(8, features.shape[1]))
        features = np.column_stack((features, features[:,a]*features[:,b]))
    return np.column_stack((np.ones(len(z)), features))


def angle(y, axis, coordinate):
    if axis == 0:
        if coordinate == 1:
            return np.arccos(y[:,0].clip(0,1))
        if coordinate == 2:
            return (6-responses(y)[:,2])/5
        return y[:,0]
    rad = np.deg2rad(y[:,1])
    return (rad, np.sin(rad), np.cos(rad))[coordinate]


def physical(theta, axis, coordinate):
    if coordinate == 0:
        values = theta if axis == 0 else np.rad2deg(theta)
    elif axis == 0:
        values = np.cos(theta.clip(0,np.pi/2)) if coordinate == 1 else decode(6-5*theta,2)
    else:
        inverse = np.arcsin if coordinate == 1 else np.arccos
        values = np.rad2deg(inverse(theta.clip(0,1)))
    return values.clip(0,LIMIT[axis])


def projective_fit(f, theta, ridge, radial, refine=None):
    origin = theta.mean()
    s,c = np.sin(theta-origin), np.cos(theta-origin)
    # The perpendicular component targets zero; the parallel component targets one.
    parallel = np.column_stack((s[:,None]*f,c[:,None]*f))
    normal = np.column_stack((c[:,None]*f,-s[:,None]*f))
    gram = normal.T@normal + radial*(parallel.T@parallel)
    penalty = np.full(gram.shape[0], ridge*len(f))
    penalty[[0,f.shape[1]]] = 1e-10
    system = gram + np.diag(penalty)
    coef = cho_solve(cho_factor(system), radial*parallel.sum(0))
    if refine is not None:
        coef = refine(f, theta, origin, system, coef)
    return origin,coef.reshape(2,-1).T


def projective_predict(f, origin, coef, axis, coordinate):
    v = f@coef
    return physical(origin+np.arctan2(v[:,0],v[:,1]),axis,coordinate)


def directional_folds(grid):
    lo,hi = grid.min(0),grid.max(0)
    margin = np.maximum(2, np.rint((hi-lo+1)*.30).astype(int))
    for signs in product((-1,1),repeat=2):
        outside = np.where(np.array(signs)<0,grid<lo+margin,grid>hi-margin)
        yield ~outside.any(1),outside.any(1),outside.all(1)


def select_trends(views,y,grid,projection_fn=fit_projection,pair_factory=None):
    folds = list(directional_folds(grid))
    counts = np.zeros((2,len(y)))
    for _,out,corner in folds:
        counts[0] += corner
        counts[1] += out & ~corner
    risks = [{},{}]
    for inner,out,corner in folds:
        weights = sum(mask[out] / np.maximum(count[out],1) / max(1,(count>0).sum()) / 2
                      for mask,count in zip((corner,out & ~corner), counts, strict=True))
        refiners = pair_factory(y[inner],grid[inner]) if pair_factory else {}
        for view,x in views.items():
            center,basis = projection_fn(x[inner])
            z = (x-center)@basis
            for dim,degree in product((4,12,32),(1,2)):
                f = design(z,dim,degree)
                for axis,coordinate in product(range(2),range(3)):
                    theta = angle(y[inner],axis,coordinate)
                    for ridge,radial in product((1e-6,.001,.03),(.03,1.)):
                        origin,coef = projective_fit(f[inner],theta,ridge,radial,refiners.get((axis,coordinate)))
                        pred = projective_predict(f[out],origin,coef,axis,coordinate)
                        key = (view,dim,degree,coordinate,ridge,radial)
                        risks[axis][key] = risks[axis].get(key,0.) + weights @ abs(pred-y[out,axis])
    selected = []
    for risk in risks:
        best = [min((k for k in risk if k[0]==v),key=risk.get) for v in VIEWS]
        selected.append(sorted(best,key=risk.get)[:2])
    return selected,risks


def trend_apply(z, state, spec, axis):
    values=[]
    for i,(view,dim,degree,coordinate,_,_) in enumerate(spec):
        prefix=f"t{axis}_{i}"
        values.append(projective_predict(design(z[view],dim,degree),state[prefix+"origin"],
                                         state[prefix+"coef"],axis,coordinate))
    return np.mean(values,axis=0)


def metric(z, coef, dim, mix):
    raw=z[:,:dim]/np.sqrt(dim)
    if mix==0:
        return raw
    supervised=z[:,:len(coef)]@coef
    return np.column_stack([np.sqrt(1-mix)*raw, np.sqrt(mix)*supervised])


def covariance(distance, family, width):
    r=distance/width
    if family=="gaussian":
        return np.exp(-.5*r*r)
    r=np.sqrt(5.)*r
    return (1+r+r*r/3)*np.exp(-r)


def gp(k, residual, ridge):
    factor=np.linalg.cholesky(k+ridge*np.eye(len(k)))
    return cho_solve((factor,True),residual),factor


def correction(k,coef,factor):
    coverage=np.einsum("ij,ij->i",k,cho_solve((factor,True),k.T).T).clip(0,1)
    return coverage[:,None]*(k@coef)


def fit(views,y,val_views,val_y,grid,projection_fn=fit_projection,pair_factory=None):
    trends,risks=select_trends(views,y,grid,projection_fn,pair_factory)
    refiners = pair_factory(y,grid) if pair_factory else {}
    state={}
    z,vz={},{}
    for view,x in views.items():
        center,basis=projection_fn(x)
        state[view+"center"],state[view+"basis"]=center,basis
        z[view]=(x-center)@basis
        vz[view]=(val_views[view]-center)@basis
    for axis,spec in enumerate(trends):
        for i,(view,dim,degree,coordinate,ridge,radial) in enumerate(spec):
            prefix=f"t{axis}_{i}"
            state[prefix+"origin"],state[prefix+"coef"]=projective_fit(
                design(z[view],dim,degree),angle(y,axis,coordinate),ridge,radial,refiners.get((axis,coordinate)))
    trend=np.column_stack([trend_apply(z,state,spec,axis) for axis,spec in enumerate(trends)])
    vtrend=np.column_stack([trend_apply(vz,state,spec,axis) for axis,spec in enumerate(trends)])
    # Supervised distances preserve smooth label changes that account for little image variance.
    u=(y-y.mean(0))/np.ptp(y,axis=0)
    h=np.column_stack([u,u**2,u[:,0]*u[:,1],u**3])
    h=(h-h.mean(0))/np.maximum(h.std(0),1e-8)/np.sqrt(h.shape[1])
    candidates=[]
    saved={}
    for view in VIEWS:
        pars=z[view][:,:32]
        metric_coef=np.linalg.solve(pars.T@pars+.02*len(y)*np.eye(pars.shape[1]),pars.T@h)
        state[view+"metric"]=metric_coef
        best=[np.inf,np.inf]
        for dim,mix in product((6,16,32),(0.,.7,.98)):
            sites=metric(z[view],metric_coef,dim,mix)
            query=metric(vz[view],metric_coef,dim,mix)
            dd=cdist(sites,sites)
            vd=cdist(query,sites)
            for family,width in product(("gaussian","matern"),(.35,1.,2.)):
                k=covariance(dd,family,width)
                vk=covariance(vd,family,width)
                for ridge in (1e-8,1e-5,.001):
                    coef,factor=gp(k,y-trend,ridge)
                    pred=(vtrend+correction(vk,coef,factor)).clip(0,LIMIT)
                    loss=abs(pred-val_y).mean(0)
                    key=(view,dim,mix,family,width,ridge)
                    candidates.append((key,loss.tolist()))
                    for axis in range(2):
                        if loss[axis]<best[axis]:
                            best[axis]=loss[axis]
                            saved[axis,view]=(best[axis],key,sites,coef[:,axis:axis+1],factor)
    kernels=[]
    for axis in range(2):
        chosen=sorted((saved[axis,v] for v in VIEWS),key=lambda row:row[0])[:2]
        kernels.append([item[1] for item in chosen])
        for i,(_,_,sites,coef,factor) in enumerate(chosen):
            p=f"k{axis}_{i}"
            state[p+"sites"],state[p+"coef"],state[p+"factor"]=sites,coef,factor
    return state,dict(trends=trends,kernels=kernels),risks,candidates


def predict(images,folder,view_fn=image_views):
    """Return physical spin and inclination for a batch of raw 64 by 64 EHT images."""
    folder=Path(folder)
    cfg=json.loads((folder/"config.json").read_text())
    with np.load(folder/"model.npz") as archive:
        state=dict(archive)
    x=view_fn(images,cfg["scale"])
    z={v:(x[v]-state[v+"center"])@state[v+"basis"] for v in VIEWS}
    result=[]
    for axis in range(2):
        base=trend_apply(z,state,cfg["trends"][axis],axis)
        adjustments=[]
        for i,(view,dim,mix,family,width,_) in enumerate(cfg["kernels"][axis]):
            p=f"k{axis}_{i}"
            query=metric(z[view],state[view+"metric"],dim,mix)
            k=covariance(cdist(query,state[p+"sites"]),family,width)
            adjustments.append(correction(k,state[p+"coef"],state[p+"factor"])[:,0])
        result.append(base+np.mean(adjustments,axis=0))
    return np.column_stack(result).clip(0,LIMIT)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"data/regression-results/eht-final")
    args=parser.parse_args()
    data=load_dataset(ROOT/"data/dataset.zip")
    pending=[]
    for split in SPLITS:
        ref=ROOT/"data/regression-results/eht-unified"/split
        tr,va,te=read_split(data,ref)
        assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        original=json.loads((ref/"config.json").read_text())
        if original["archive_sha256"]!=data.archive_sha256:
            raise ValueError("Archive mismatch")
        scale=original["scale"]
        folder=args.out/split
        folder.mkdir(parents=True,exist_ok=False)
        print("Selecting",split,flush=True)
        state,cfg,risks,candidates=fit(image_views(data.images["eht"][tr],scale),data.targets[tr],
            image_views(data.images["eht"][va],scale),data.targets[va],data.grid[tr])
        cfg.update(scale=scale,archive_sha256=data.archive_sha256)
        json_write(folder/"config.json",cfg)
        (folder/"split.csv").write_bytes((ref/"split.csv").read_bytes())
        csv_write(folder/"strip_scores.csv",[dict(axis=axis,setting=key,loss=loss)
                  for axis,risk in enumerate(risks) for key,loss in risk.items()])
        csv_write(folder/"validation_scores.csv",[dict(setting=key,spin=loss[0],inclination=loss[1])
                  for key,loss in candidates])
        np.savez_compressed(folder/"model.npz",**state)
        pending.append((folder,te))
    for folder,te in pending:
        pred=predict(data.images["eht"][te],folder)
        csv_write(folder/"predictions.csv",[dict(method="direct",simulation_id=data.ids[idx],
                  spin=data.targets[idx,0],inclination_deg=data.targets[idx,1],spin_pred=p[0],inclination_pred_deg=p[1])
                  for idx,p in zip(te,pred,strict=True)])


if __name__=="__main__":
    main()
