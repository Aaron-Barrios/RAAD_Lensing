"""Neural catalog inversion with residual whitening and a direct spin constraint."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from . import eht_factorial, eht_unified
from .catalog import pooled
from .eht_hybrid import RESULTS, SPLITS, load_dataset, read_split
from .eht_rival import multiscale_features
from .eht_rival_score import write_csv

ARMS = ("control","combined","neighbor","ring")


def direct_bank(images, folder):
    preds = [eht_factorial.predict(images,folder/a) for a in ARMS]
    ref = folder/"unified"
    preds.append(eht_unified.predict(images,ref))
    cfg = json.loads((ref/"config.json").read_text())
    x = multiscale_features(images/cfg["scale"])
    with np.load(ref/"control.npz") as model:
        values = eht_unified.cubic(x,model)[0]
    preds.append(np.column_stack([eht_unified.decode(values[:,i],i) for i in (0,3)]).clip(0,[1,90]))
    return np.stack(preds,axis=2)


def stack_weights(bank, truth):
    # Minimize validation MAE plus 5% of typical component MAE per unit L1 departure from uniform.
    n,m = bank.shape
    error = bank-truth[:,None]
    scale = max(np.abs(error).mean(),1e-12)
    error /= scale
    eye = np.eye(m)
    constraints = np.block([[error,-np.eye(n),np.zeros((n,m))],
                            [-error,-np.eye(n),np.zeros((n,m))],
                            [eye,np.zeros((m,n)),-eye],
                            [-eye,np.zeros((m,n)),-eye]])
    result = linprog(np.r_[np.zeros(m),np.full(n,1/n),np.full(m,.05)],A_ub=constraints,
                     b_ub=np.r_[np.zeros(2*n),np.full(m,1/m),np.full(m,-1/m)],
                     A_eq=np.r_[np.ones(m),np.zeros(n+m)][None,:],b_eq=[1.],bounds=(0,None))
    if not result.success:
        raise ValueError(result.message)
    return result.x[:m]


def pixel_features(raw, m):
    return (pooled(raw/m["scale"])-m["feature_center"]) @ m["feature_basis"]


def fit_metric(source, raw, y, target):
    with np.load(source) as arrays:
        m = {k:arrays[k] for k in ("feature_center","feature_basis","scale","low","span")}
        grid,templates = arrays["grid"],arrays["templates"]
    a,i = np.unique(grid[:,0]),np.unique(grid[:,1])
    np.testing.assert_array_equal(grid,np.stack(np.meshgrid(a,i),axis=-1).reshape(-1,2))
    values = templates.reshape(len(i),len(a),-1).transpose(1,0,2)
    # Keep the catalog boundaries and every other knot to reduce the deployment footprint.
    aidx = np.unique(np.r_[np.arange(0,len(a),2),len(a)-1])
    iidx = np.unique(np.r_[np.arange(0,len(i),2),len(i)-1])
    a,i,values = a[aidx],i[iidx],values[np.ix_(aidx,iidx)]
    table = RegularGridInterpolator((a,i),values)
    resid = pixel_features(raw,m)-table((y-m["low"])/m["span"])
    cov = np.cov(resid.T)
    eig,vec = np.linalg.eigh(cov)
    whitening = vec / np.sqrt(np.maximum(eig,0)+.05*eig.mean()+1e-15)
    templates = (values+resid.mean(0))@whitening
    deriv = np.diff(templates,axis=0)/np.diff(a)[:,None,None]
    inside = (a[:-1]>=0)&(a[1:]<=1)
    strength = np.median(np.linalg.norm(deriv[inside][:,(i>=0)&(i<=1)],axis=2))
    np.savez_compressed(target,**m,a=a,i=i,whitening=whitening,templates=templates.astype("float32"),
                        strength=strength)


def neural_pair(images, prior, path):
    """Return unconstrained inversion and, if given a prior, spin-conditioned inversion."""
    with np.load(path) as archive:
        m = dict(archive)
    a,i = m["a"],m["i"]
    knots = np.stack(np.meshgrid(a,i,indexing="ij"),axis=-1).reshape(-1,2)
    vals = m["templates"].reshape(len(knots),-1)
    obs = pixel_features(images,m)@m["whitening"]
    spin = np.zeros(len(images)) if prior is None else (prior-m["low"][0])/m["span"][0]
    table = RegularGridInterpolator((a,i),m["templates"])
    bounds = np.array([[a[0],i[0]],[a[-1],i[-1]]])
    predictions = []
    strengths = (0.,) if prior is None else (0., float(m["strength"]))
    for strength in strengths:
        targets = np.column_stack((obs,strength*spin))
        augmented = np.column_stack((vals,strength*knots[:,0]))
        u = knots[cKDTree(augmented).query(targets)[1]]
        def evaluate(q):
            return np.column_stack((table(q),strength*q[:,0]))
        for _ in range(6):
            value = evaluate(u)
            columns = []
            for off in np.eye(2)*1e-4:
                up,down = (u+off).clip(*bounds),(u-off).clip(*bounds)
                columns.append((evaluate(up)-evaluate(down))/((up-down).sum(1)[:,None]))
            jac = np.stack(columns,axis=2)
            jt = jac.transpose(0,2,1)
            diff = value-targets
            step = np.linalg.solve(jt@jac+1e-8*np.eye(2),jt@diff[:,:,None])[:,:,0]
            candidate = (u-step).clip(*bounds)
            better = ((evaluate(candidate)-targets)**2).sum(1)<(diff**2).sum(1)
            u = np.where(better[:,None],candidate,u)
        predictions.append((u*m["span"]+m["low"]).clip(0,[1,90]))
    return predictions


def neural(images, prior, folder):
    return np.mean([neural_pair(images,prior,folder/f"seed{s}.npz") for s in range(3)],axis=0)


def components(images,folder):
    folder = Path(folder)
    cfg = json.loads((folder/"config.json").read_text())
    bank = direct_bank(images,folder)
    d = (bank*np.array(cfg["direct_weights"])).sum(2)
    free,constrained = neural(images,d[:,0],folder)
    w = np.array(cfg["forward_weight"])
    inside = (1-w)*d+w*constrained
    outside = np.column_stack((.5*(d[:,0]+bank[:,0,4]),constrained[:,1]))
    lo,hi = np.array(cfg["bounds"])
    distance = np.maximum(lo-d,d-hi).clip(0)/(hi-lo)
    gate = (distance.max(1)/.12).clip(0,1)[:,None]
    return {"hybrid":(1-gate)*inside+gate*outside,"direct_mean":d,"forward":free}


def predict(images,folder):
    return components(images,folder)["hybrid"]


def run(out, catalog_root):
    d = load_dataset(RESULTS.parent/"dataset.zip")
    raw = d.images["eht"]
    pending = []
    for split in SPLITS:
        folder = out/split
        folder.mkdir(parents=True,exist_ok=False)
        ref = RESULTS/"eht-unified"/split
        tr,va,te = read_split(d,ref)
        source = RESULTS/"eht-forward-search" if split=="random" else RESULTS/"eht-extrapolation"/split
        if split.endswith("_gap"):
            source = RESULTS/"eht-gap-forward"/split
        original = (ref/"split.csv").read_bytes()
        if original!=(source/"split.csv").read_bytes():
            raise ValueError("Parent split mismatch")
        shutil.copyfile(ref/"split.csv",folder/"split.csv")
        for arm in (*ARMS,"unified"):
            parent = ref if arm=="unified" else RESULTS/"eht-factorial"/arm/split
            if original!=(parent/"split.csv").read_bytes() or json.loads((parent/"config.json").read_text())["archive_sha256"]!=d.archive_sha256:
                raise ValueError("Direct parent provenance mismatch")
            (folder/arm).mkdir()
            for p in [parent/"config.json",*parent.glob("*.npz")]:
                shutil.copyfile(p,folder/arm/p.name)
        cat = catalog_root/split if split.endswith("_gap") else source
        for seed in range(3):
            fit_metric(cat/f"neural_forward_{seed}_catalog.npz",raw[tr],d.targets[tr],folder/f"seed{seed}.npz")
        bank = direct_bank(raw[va],folder)
        weights = np.stack([stack_weights(bank[:,axis,:],d.targets[va,axis]) for axis in range(2)])
        direct = (bank*weights).sum(2)
        _,conditioned = neural(raw[va],direct[:,0],folder)
        w = [stack_weights(np.column_stack((direct[:,j],conditioned[:,j])),d.targets[va,j])[1] for j in range(2)]
        cfg = dict(direct_weights=weights.tolist(),forward_weight=w,bounds=[d.targets[tr].min(0).tolist(),
                   d.targets[tr].max(0).tolist()],archive_sha256=d.archive_sha256)
        (folder/"config.json").write_text(json.dumps(cfg,indent=2))
        pending.append((folder,te))
        print("Fitted",split,flush=True)
    for folder,te in pending:
        branches = components(raw[te],folder)
        np.testing.assert_allclose(predict(raw[te[:5]],folder),branches["hybrid"][:5],rtol=1e-6,atol=1e-7)
        write_csv(folder/"predictions.csv",[
            dict(method=name,simulation_id=d.ids[i],spin=d.targets[i,0],inclination_deg=d.targets[i,1],
                 spin_pred=p[0],inclination_pred_deg=p[1]) for name,arr in branches.items()
            for i,p in zip(te,arr,strict=True)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-hybrid-neural")
    parser.add_argument("--gap-catalogs",type=Path,default=RESULTS/"eht-hybrid-neural"/"catalogs")
    args=parser.parse_args()
    run(args.out,args.gap_catalogs)
