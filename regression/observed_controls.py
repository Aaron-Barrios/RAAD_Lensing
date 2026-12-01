"""Run the archived angular and weighted-chart controls, and rank both-source fits."""
import csv
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from . import eht_unified as u, eht_unified_angular as ang, eht_kerr as k, eht_rival as r
from .observed_sources import D,R,OUT,SOURCES,config,weights,write,load_dataset


def controls(d,obs):
    with np.load(R/"eht-kerr"/"operator_fine.npz") as f:
        dims=k.columns(10)
        table=gaussian_filter(f["coefficients"],(.7,.7,0,0))[:,:,dims]
        yield "physics_only_kerr",k.invert(k.coeffs(obs),dict(dim=10,ang=f["spin_angle"],inc=f["inclination"],
                    template=table,basis=np.eye(dims.sum()),offset=np.zeros(dims.sum())))
    for split in ("random","spin_gap","inclination_gap","central","shifted"):
        folder=R/"eht-unified"/split
        cfg=config(folder)
        tr,_,_=r.read_split(d,folder)
        images=np.concatenate([d.images["eht"],obs])/cfg["scale"]
        x=r.multiscale_features(images)
        y=d.targets
        with np.load(folder/"control.npz") as f:
            base,linear,dist=u.base_outputs(x[-2:],y[tr],[f,f],[0,3])
        for name,p in [("kernel",base),("taper",u.blend(base,linear,dist,cfg["taper_width"]))]:
            yield (folder/name).relative_to(D).as_posix(),p.clip(0,[1,90])
        settings=[row["setting"] for row in config(folder,"angular_selection.json")[:5]]
        root=r.multiscale_features(np.sign(images)*np.sqrt(abs(images)))
        candidates=ang.candidates(x,root,y,tr,[-2,-1],cfg["settings"],cfg["tails"][1])
        estimates=[pred for key,pred in candidates if list(key) in settings]
        p=u.predict(obs,folder)
        p[:,1]=np.mean(estimates,axis=0)
        yield (folder/"angular").relative_to(D).as_posix(),p
        if split.endswith("gap"):
            continue
        folder=R/"eht-rival-final"/split
        cfg=config(folder)
        refs=np.array(cfg["refs"])
        labels=(y-cfg["low"])/cfg["span"]
        delta=labels[tr][None]-labels[refs,None]
        w=np.exp(-np.square(delta).sum(axis=2)/.32)+.015
        trials=config(folder,"trials.json")
        for seed in range(3):
            net=r.Encoder().eval()
            net.load_state_dict(weights(folder/f"encoder_{seed}.pt"))
            with torch.inference_mode():
                feat=net.features(torch.from_numpy(images[:,None])).numpy().astype(float)
            with np.load(folder/f"chart_{seed}.npz") as f:
                z=(feat-f["center"])@f["basis"]
            a=(z[tr][None]-z[refs,None]).reshape(-1,z.shape[1])
            b=delta.reshape(-1,2)
            gram=a.T@(w.ravel()[:,None]*a)
            best=min((v for v in trials if v["method"]=="chart" and v["seed"]==seed),key=lambda v:v["loss"])
            slope=np.linalg.solve(gram+np.eye(len(gram))*best["ridge"]*np.trace(gram)/len(gram),a.T@(w.ravel()[:,None]*b))
            p=r.chart_predict(z[-2:],z[refs],labels[refs],np.stack([slope]*len(refs)))*cfg["span"]+cfg["low"]
            yield (folder/f"weighted_tied_{seed}").relative_to(D).as_posix(),p if split=="random" else p.clip(0,[1,90])


def audit_templates(d,obs):
    from scipy.interpolate import RBFInterpolator
    from scipy.linalg import eigh
    from scipy.spatial.distance import cdist
    from .catalog import pooled
    grid=np.stack(np.meshgrid(np.linspace(0,1,281),np.linspace(0,1,281)),axis=-1).reshape(-1,2)
    selected={"inclination_gap":.001,"random":.001,"spin_gap":1e-5}
    for split,smoothing in selected.items():
        path=D/"autoencoder-results"/split
        tr,_,_=r.read_split(d,path)
        scale=config(path)["scale"]
        views=[]
        for width in (15,20,25):
            sigma=width/(2*np.sqrt(2*np.log(2))*d.psize_uas[0])
            views.append(pooled(gaussian_filter(d.images["clean"][tr],(0,sigma,sigma),mode="reflect"))/scale)
        x=np.stack(views)
        flat=x.reshape(-1,400)
        center=flat.mean(0)
        flat=flat-center
        _,basis=eigh(flat.T@flat,subset_by_index=(376,399))
        low=d.targets[tr].min(0)
        span=np.ptp(d.targets[tr],axis=0)
        q=(pooled(obs)/scale-center)@basis
        distances=[]
        for view in (x-center)@basis:
            f=RBFInterpolator((d.targets[tr]-low)/span,view,smoothing=smoothing)
            distances.append(np.concatenate([cdist(q,f(batch)) for batch in np.array_split(grid,40)],axis=1))
        idx=np.concatenate(distances,axis=1).argmin(1)%len(grid)
        yield (path/"audit_template_281").relative_to(D).as_posix(),grid[idx]*span+low


def main():
    torch.set_num_threads(1)
    d=load_dataset(D/"dataset.zip")
    obs=np.stack([np.load(D/(n+".npz"))["image"] for n in SOURCES])
    labels=d.targets.reshape(25,25,2)
    axes=labels[:,0,0],labels[0,:,1]
    render=RegularGridInterpolator(axes,d.images["eht"].reshape(25,25,64,64),bounds_error=False,fill_value=np.nan)
    with (OUT/"predictions.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    extra=dict(controls(d,obs)) | dict(audit_templates(d,obs))
    rows=[row for row in rows if row["model"] not in extra and "eht-hybrid-neural/catalogs/" not in row["model"]]
    for model,p in extra.items():
        for n,(a,i) in zip(SOURCES,p):
            rows.append(dict(model=model,source=n,spin=a,inclination_deg=i))
    # Treat floating-point roundoff at a grid edge as exactly on the edge.
    pairs={}
    low,high=d.targets.min(0),d.targets.max(0)
    for row in rows:
        index=SOURCES.index(row["source"])
        q=np.array([float(row["spin"]),float(row["inclination_deg"])])
        row["relative_image_error"]=""
        if np.all(q>=low-1e-12) and np.all(q<=high+1e-12):
            row["relative_image_error"]=np.linalg.norm(render([q.clip(low,high)])[0]-obs[index])/np.linalg.norm(obs[index])
        entry=pairs.setdefault(row["model"],{"model":row["model"]})
        for col in ("spin","inclination_deg","relative_image_error"):
            entry[SOURCES[index]+"_"+col]=row[col]
    for p in pairs.values():
        errors=[p[n+"_relative_image_error"] for n in SOURCES]
        p["mean_relative_image_error"]=np.mean(errors) if "" not in errors else ""
    sorted_pairs=sorted(pairs.values(),key=lambda p:float(p["mean_relative_image_error"]) if p["mean_relative_image_error"]!="" else np.inf)
    write("predictions.csv",rows)
    write("rankings.csv",sorted_pairs)
    print(len(sorted_pairs),"configurations;",sum(p["mean_relative_image_error"]!="" for p in sorted_pairs),"scorable pairs")
    print(*sorted_pairs[:4],sep="\n")


if __name__=="__main__":
    main()
