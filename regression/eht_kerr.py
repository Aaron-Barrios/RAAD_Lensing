"""Calibrate a Kerr emission likelihood on the EHT training images of one split."""
import argparse
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np
from scipy.fft import dctn
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from .eht_hybrid import RESULTS,SPLITS,read_split,load_dataset
from .eht_rival_score import write_csv


def coordinates(y):
    return np.column_stack((np.arccos(np.clip(y[:,0],0,1)),np.deg2rad(y[:,1])))


def labels(z):
    return np.column_stack((np.cos(z[:,0]),np.rad2deg(z[:,1])))


def coeffs(images):
    x=np.asarray(images,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(64,64) or not np.isfinite(x).all():
        raise ValueError("Expected a finite batch of 64 by 64 flux images")
    return dctn(x,axes=(1,2),norm="ortho")[:,:24,:24]


def columns(dim):
    v,u=np.indices((24,24))
    return (u*u+v*v<=dim**2)&(u+v>0)


def matern(dist, width):
    r=np.sqrt(5.)*dist/width
    return (1+r+r*r/3)*np.exp(-r)


def setup(operator,obs,y,dim):
    ang,inc,full=operator
    grid=np.stack(np.meshgrid(ang,inc,indexing="ij"),axis=-1).reshape(-1,2)
    select=columns(dim)
    table=full[:,:,select].reshape(len(grid),-1)
    train=coordinates(y)
    physical=RegularGridInterpolator((ang,inc),full[:,:,select])(train)
    images=obs[:,select]
    scale=np.maximum(images.std(0),1e-5)**-.65
    table=table*scale
    physical=physical*scale
    images=images*scale
    # Projection fitted exclusively on the current training observations.
    center=images.mean(0)
    _,s,v=np.linalg.svd(images-center,full_matrices=False)
    projection=v[:min(45,len(y)-10)].T
    x=(images-center)@projection
    ptr=(physical-center)@projection
    pg=(table-center)@projection
    pcenter=physical.mean(0)
    denom=np.square(physical-pcenter).sum()/len(y)
    train_linear=(physical-pcenter)@(physical-pcenter).T/denom
    grid_linear=(table-pcenter)@(physical-pcenter).T/denom
    return dict(x=x,ptr=ptr,pg=pg,dd=cdist(train,train),gd=cdist(grid,train),train_linear=train_linear,
             grid_linear=grid_linear,center=center,scale=scale,proj=projection,ang=ang,inc=inc,dim=dim)


def fit(ctx,strength,width,noise):
    x=ctx["x"]
    k=strength*ctx["train_linear"]+np.ones((len(x),len(x)))*10
    g=strength*ctx["grid_linear"]+10
    if width>0:
        k=k+matern(ctx["dd"],width)
        g=g+matern(ctx["gd"],width)
    k.flat[::len(k)+1]+=noise
    precision=cho_solve(cho_factor(k),np.eye(len(k)))
    weights=precision@(x-ctx["ptr"])
    pred=ctx["pg"]+g@weights
    # Kernel leave-one-out residuals conditional on the full fit's preprocessing.
    loo=weights/np.diag(precision)[:,None]
    covariance=loo.T@loo/len(x)
    val,v=eigh(covariance)
    floor=max(.015*val.mean(),1e-16)
    whitener=v/np.sqrt(np.maximum(val,0)+floor)
    template=(pred@whitener).reshape(len(ctx["ang"]),len(ctx["inc"]),-1)
    return dict(dim=ctx["dim"],ang=ctx["ang"],inc=ctx["inc"],center=ctx["center"],
        basis=ctx["scale"][:,None]*(ctx["proj"]@whitener),offset=ctx["center"]@ctx["proj"]@whitener,
        template=template.astype(np.float32))


def invert(obs,m):
    feats=obs[:,columns(int(m["dim"]))]@m["basis"]-m["offset"]
    ang,inc,template=m["ang"],m["inc"],m["template"]
    xx,yy=np.meshgrid(ang,inc,indexing="ij")
    knots=np.stack((xx,yy),axis=-1).reshape(-1,2)
    q=knots[cKDTree(template.reshape(len(knots),-1)).query(feats)[1]]
    table=RegularGridInterpolator((ang,inc),template)
    bounds=np.array([[ang[0],inc[0]],[ang[-1],inc[-1]]])
    for _ in range(8):
        r=table(q)-feats
        jac=[]
        for off in np.eye(2)*1e-5:
            a,b=(q+off).clip(*bounds),(q-off).clip(*bounds)
            jac.append((table(a)-table(b))/(a-b).sum(1)[:,None])
        j=np.stack(jac,axis=2)
        jt=j.transpose(0,2,1)
        step=np.linalg.solve(jt@j+1e-10*np.eye(2),jt@r[:,:,None])[:,:,0]
        best,loss=q.copy(),np.square(r).sum(1)
        for damp in (1.,.35):
            update=(q-damp*step).clip(*bounds)
            err=np.square(table(update)-feats).sum(1)
            good=err<loss
            best[good],loss[good]=update[good],err[good]
        if np.max(abs(q-best))<1e-9:
            break
        q=best
    return labels(q)


def specs():
    return list(product((10,18,26),(.1,10.),(0.,.25,.6),(1e-6,.001)))


def evaluate_fold(operator,x,y,q,keys):
    preds={}
    for dim in sorted({k[0] for k in keys}):
        ctx=setup(operator,x,y,dim)
        for key in keys:
            if key[0]==dim:
                preds[key]=invert(q,fit(ctx,*key[1:]))
    return preds


def filename(key):
    return "cal_"+"_".join(map(str,key))+".npz"


def train(operator,x,d,split,out):
    ref=RESULTS/"eht-final"/split
    tr,va,_=read_split(d,ref)
    folder=out/split
    folder.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(ref/"split.csv",folder/"split.csv")
    y=d.targets[tr]
    grid=d.grid[tr]
    keys=specs()
    # Use the same operator at a modest knot spacing throughout fold selection.
    coarse=operator[0][::2],operator[1][::2],operator[2][::2,::2]
    pred=[evaluate_fold(coarse,x[tr],y,x[va],keys)]
    truths=[d.targets[va]]
    for sign in product((-1,1),repeat=2):
        margin=np.maximum(2,np.rint(.33*(np.ptp(grid,axis=0)+1)).astype(int))
        outside=np.where(np.array(sign)<0,grid<grid.min(0)+margin,grid>grid.max(0)-margin)
        inside=~outside.any(1)
        test=outside.all(1)
        pred.append(evaluate_fold(coarse,x[tr[inside]],y[inside],x[tr[test]],keys))
        truths.append(y[test])
    choices={}
    rows=[]
    for area,folds in (("in",[0]),("out",range(1,5))):
        risk=np.array([np.mean([abs(pred[f][key]-truths[f]).mean(0) for f in folds],axis=0) for key in keys])
        choices[area]=[[keys[i] for i in np.argsort(risk[:,j])[:4]] for j in range(2)]
        rows.extend(dict(region=area,key=str(k),spin=r[0],inclination=r[1]) for k,r in zip(keys,risk))
    write_csv(folder/"validation.csv",rows)
    selected={tuple(k) for pair in choices.values() for target in pair for k in target}
    for dim in {k[0] for k in selected}:
        ctx=setup(operator,x[tr],y,dim)
        for key in selected:
            if key[0]==dim:
                np.savez_compressed(folder/filename(key),**fit(ctx,*key[1:]))
    (folder/"config.json").write_text(json.dumps(dict(choices=choices,bounds=[y.min(0).tolist(),y.max(0).tolist()],
                                                    archive_sha256=d.archive_sha256)))
    print("Fitted",split,flush=True)


def components(images,folder):
    cfg=json.loads((folder/"config.json").read_text())
    x=coeffs(images)
    if len(x) == 0:
        return {name: np.empty((0, 2), dtype=float) for name in ("hybrid", "forward", "direct_mean")}
    pred={}
    for key in {tuple(k) for pair in cfg["choices"].values() for target in pair for k in target}:
        with np.load(folder/filename(key)) as m:
            pred[key]=invert(x,dict(m))
    def branch(area):
        return np.column_stack([np.mean([pred[tuple(k)][:,j] for k in keys],axis=0)
                                for j,keys in enumerate(cfg["choices"][area])])
    inside,outside=branch("in"),branch("out")
    lo,hi=np.array(cfg["bounds"])
    gate=((np.maximum(lo-outside,outside-hi).clip(0)/(hi-lo)).max(1)/.12).clip(0,1)[:,None]
    return dict(hybrid=(1-gate)*inside+gate*outside,forward=outside,direct_mean=inside)


def predict(images,folder):
    return components(images,Path(folder))["hybrid"]


def run(out,path):
    d=load_dataset(RESULTS.parent/"dataset.zip")
    with np.load(path) as source:
        operator=source["spin_angle"],source["inclination"],gaussian_filter(source["coefficients"],(.7,.7,0,0))
    x=coeffs(d.images["eht"])
    for split in SPLITS:
        train(operator,x,d,split,out)
    for split in SPLITS:
        folder=out/split
        _,_,te=read_split(d,folder)
        branches=components(d.images["eht"][te],folder)
        write_csv(folder/"predictions.csv",[
            dict(method=name,simulation_id=d.ids[idx],spin=d.targets[idx,0],inclination_deg=d.targets[idx,1],
                 spin_pred=p[0],inclination_pred_deg=p[1]) for name,arr in branches.items()
            for idx,p in zip(te,arr,strict=True)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-kerr-calibrated")
    parser.add_argument("--operator",type=Path,default=RESULTS/"eht-kerr"/"operator_fine.npz")
    args=parser.parse_args()
    run(args.out,args.operator)
