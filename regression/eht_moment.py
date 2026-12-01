"""Continuous likelihood inversion of smooth image moments with residual covariance calibration."""
import argparse
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve, cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.fft import dctn
from .eht_hybrid import RESULTS, SPLITS, load_dataset, read_split
from .eht_rival_score import write_csv


def features(images,view):
    pixels=np.asarray(images,dtype=float)*4096
    if pixels.ndim!=3 or pixels.shape[1:]!=(64,64) or not np.isfinite(pixels).all():
        raise ValueError("Expected finite 64 by 64 images")
    blocks=[]
    for exponent in ((1.,) if view==0 else (1.,.5,0.)):
        transformed=np.log(np.maximum(pixels,1e-7)) if exponent==0 else np.maximum(pixels,0)**exponent
        if view==2:
            # Retain resolution in the emitting region.
            transformed=transformed[:,8:56,8:56]
        coeff=dctn(transformed,axes=(1,2),norm="ortho")[:,:24,:24].reshape(len(pixels),-1)
        blocks.append(coeff)
    return np.column_stack(blocks)


def coords(y,chart):
    a=np.clip(y[:,0],0,1)
    i=np.deg2rad(y[:,1])
    if chart//3==0:
        spin=a
    elif chart//3==1:
        spin=np.sqrt(1-a*a)
    else:
        spin=np.cbrt(1-a)
    return np.column_stack((spin,(i,np.cos(i),np.sin(i))[chart%3]))


def decode(z,chart):
    u,v=z.T
    a=(u,np.sqrt(np.maximum(0,1-u*u)),1-u**3)[chart//3]
    i=(v,np.arccos(np.clip(v,0,1)),np.arcsin(np.clip(v,0,1)))[chart%3]
    return np.column_stack((a,np.rad2deg(i))).clip(0,[1.,90.])


def embedding(train,queries):
    center=train.mean(0)
    # Each frequency gets partial variance normalization.
    scale=np.maximum(train.std(0),1e-4)**-.6
    x=(train-center)*scale
    val,vec=eigh(x@x.T)
    cutoff=val>max(1e-12,val[-1]*1e-11)
    basis=(x.T@vec[:,cutoff])/np.sqrt(val[cutoff])
    return x@basis,(queries-center)*scale@basis,(center,scale,basis)


def terms(z,exps):
    return np.prod(z[:,None,:]**exps,axis=2)


def fit(x,y,chart,degree,ridge):
    z=coords(y,chart)
    center=z.mean(0)
    span=np.ptp(z,axis=0)
    exps=np.array([(p,q) for p in range(degree+1) for q in range(degree+1-p)])
    phi=terms((z-center)/span,exps)
    # Factor out arbitrary changes of polynomial basis when defining coefficient distances.
    _,s,vt=np.linalg.svd(phi,full_matrices=False)
    transform=vt.T/np.maximum(s,s[0]*1e-9)
    h=phi@transform
    coef=h.T@x
    residual=x-h@coef
    noise=residual.T@residual
    floor=ridge*max(np.trace(noise)/len(noise),1e-12)
    noise.flat[::len(noise)+1]+=floor
    dual=cho_solve(cho_factor(noise),coef.T)
    gram=coef@dual
    val,vec=eigh(gram)
    valid=val>max(1e-10,val[-1]*1e-11)
    map_obs=dual@vec[:,valid]/np.sqrt(val[valid])
    map_curve=transform@(vec[:,valid]*np.sqrt(val[valid]))
    return dict(center=center,span=span,exps=exps,map_obs=map_obs,map_curve=map_curve,chart=chart)


def invert(x,m):
    center,span,exps=m["center"],m["span"],m["exps"]
    chart=int(m["chart"])
    vlim=np.pi/2 if chart%3==0 else 1.
    upper=np.array([1.,vlim])
    grid=np.array(list(product(np.linspace(0,1,29),np.linspace(0,vlim,35))))
    obs=x@m["map_obs"]
    def encode(z):
        return terms((z-center)/span,exps)@m["map_curve"]
    z=grid[cKDTree(encode(grid)).query(obs)[1]].copy()
    for _ in range(14):
        r=encode(z)-obs
        jac=[]
        for k in range(2):
            reduced=exps.copy()
            reduced[:,k]=np.maximum(0,reduced[:,k]-1)
            jac.append((terms((z-center)/span,reduced)*exps[:,k])@m["map_curve"]/span[k])
        jac=np.stack(jac,axis=2)
        jt=jac.transpose(0,2,1)
        delta=np.linalg.solve(jt@jac+1e-9*np.eye(2),jt@r[:,:,None])[:,:,0]
        loss=np.square(r).sum(1)
        best=z.copy()
        for damp in (1.,.4,.15):
            new=(z-damp*delta).clip(0,upper)
            err=np.square(encode(new)-obs).sum(1)
            better=err<loss
            best[better],loss[better]=new[better],err[better]
        if np.max(abs(z-best))<1e-8:
            break
        z=best
    return decode(z,chart)


def settings():
    return list(product(range(3),range(9),(2,3,5),(.03,3.)))


def fit_candidates(images,y,query,specs):
    estimates={}
    for view in sorted({key[0] for key in specs}):
        x,v,_=embedding(features(images,view),features(query,view))
        for key in specs:
            if key[0]==view:
                estimates[key]=invert(v,fit(x,y,*key[1:]))
    return estimates


def prepare(data,out,split):
    ref=RESULTS/"eht-final"/split
    tr,va,te=read_split(data,ref)
    raw=data.images["eht"]
    y=data.targets[tr]
    grid=data.grid[tr]
    folder=out/split
    folder.mkdir(parents=True,exist_ok=False)
    specs=settings()
    # Directional corner holds mimic distance beyond the training range.
    forecasts=[fit_candidates(raw[tr],y,raw[va],specs)]
    truths=[data.targets[va]]
    for signs in product((-1,1),repeat=2):
        margin=np.maximum(2,np.rint(.34*(np.ptp(grid,axis=0)+1)).astype(int))
        outside=np.where(np.array(signs)<0,grid<grid.min(0)+margin,grid>grid.max(0)-margin)
        inside=~outside.any(1)
        test=outside.all(1)
        forecasts.append(fit_candidates(raw[tr[inside]],y[inside],raw[tr[test]],specs))
        truths.append(y[test])
    choices={}
    losses=[]
    for region,folds in (("interior",[0]),("exterior",[1,2,3,4])):
        risk=np.array([np.mean([abs(forecasts[f][key]-truths[f]).mean(0) for f in folds],axis=0) for key in specs])
        choices[region]=[]
        for axis in range(2):
            order=np.argsort(risk[:,axis])
            # Average five independently specified trend/representation combinations.
            best=[list(specs[idx]) for idx in order[:5]]
            choices[region].append(best)
        losses.extend(dict(region=region,setting=str(k),spin=r[0],inclination=r[1]) for k,r in zip(specs,risk))
    write_csv(folder/"selection.csv",losses)
    chosen={tuple(k) for pair in choices.values() for target in pair for k in target}
    for view in {k[0] for k in chosen}:
        xf=features(raw[tr],view)
        x,_,proj=embedding(xf,xf[:1])
        np.savez_compressed(folder/f"view{view}.npz",center=proj[0],scale=proj[1],basis=proj[2])
        for key in chosen:
            if key[0]==view:
                np.savez_compressed(folder/filename(key),**fit(x,y,*key[1:]))
    (folder/"config.json").write_text(json.dumps(dict(choices=choices,bounds=[y.min(0).tolist(),y.max(0).tolist()],
                                                   archive_sha256=data.archive_sha256)))
    shutil.copyfile(ref/"split.csv",folder/"split.csv")
    print("Selected",split,flush=True)


def filename(key):
    return "fit_"+"_".join(map(str,key))+".npz"


def components(images,folder):
    folder=Path(folder)
    cfg=json.loads((folder/"config.json").read_text())
    chosen={tuple(k) for pair in cfg["choices"].values() for target in pair for k in target}
    preds={}
    for view in {k[0] for k in chosen}:
        with np.load(folder/f"view{view}.npz") as p:
            x=((features(images,view)-p["center"])*p["scale"])@p["basis"]
        for key in chosen:
            if key[0]==view:
                with np.load(folder/filename(key)) as m:
                    preds[key]=invert(x,dict(m))
    def branch(region):
        return np.column_stack([np.mean([preds[tuple(k)][:,axis] for k in group],axis=0)
                                for axis,group in enumerate(cfg["choices"][region])])
    inner,outer=branch("interior"),branch("exterior")
    lo,hi=np.array(cfg["bounds"])
    dist=(np.maximum(lo-outer,outer-hi).clip(0)/(hi-lo)).max(1)
    gate=(dist/.12).clip(0,1)[:,None]
    return dict(hybrid=inner*(1-gate)+outer*gate,forward=outer,direct_mean=inner)


def predict(images,folder):
    return components(images,folder)["hybrid"]


def run(out):
    data=load_dataset(RESULTS.parent/"dataset.zip")
    for split in SPLITS:
        prepare(data,out,split)
    for split in SPLITS:
        folder=out/split
        _,_,te=read_split(data,folder)
        branches=components(data.images["eht"][te],folder)
        write_csv(folder/"predictions.csv",[
            dict(method=name,simulation_id=data.ids[idx],spin=data.targets[idx,0],inclination_deg=data.targets[idx,1],
                 spin_pred=p[0],inclination_pred_deg=p[1]) for name,arr in branches.items()
            for idx,p in zip(te,arr,strict=True)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-moment")
    run(parser.parse_args().out)
