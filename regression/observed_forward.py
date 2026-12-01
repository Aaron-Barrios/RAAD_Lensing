"""Replay the selected forward recipes and the downstream restored-image experiments."""
from dataclasses import replace
import numpy as np
import torch
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist
from .observed_sources import D, R, ae, config, network, weights, FittedRegressor
from . import eht_kerr, eht_unified, eht_rival, eht_search_features as features
from .catalog import candidate_grid, pooled
from .autoencoder_run import controlled_images
from .eht_kerr_restoration import recover, recalibrate
from .extrapolation_models import fit_features, neural_forward, polynomial_models, tangent_extension
from .model import _deterministic_algorithms


def selected(folder, file):
    return [r for r in features.read_rows(folder/file) if r["selected"]=="True"]


def run(d, obs, record):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    axis = np.linspace(0,1,401)
    full = np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)

    def fit(x,y,r):
        if r["method"]=="thin_plate":
            models = [RBFInterpolator(x,t,smoothing=float(r["smoothing"])) for t in y]
            return lambda q: np.stack([m(q) for m in models],axis=1)
        with torch.inference_mode(False), torch.enable_grad(), _deterministic_algorithms(device):
            return next(neural_forward(x,y,int(r["seed"]),device,width=int(r["width"]),checkpoints=(int(r["steps"]),)))[1]

    def search(grid, model, query, metric):
        dist = np.full(len(query),np.inf)
        result = np.zeros((len(query),2))
        for chunk in np.array_split(grid,max(1,len(grid)//2048)):
            template = model(chunk)
            err = cdist(query*metric,template.reshape(-1,template.shape[-1])*metric)
            idx = err.argmin(1)
            loss = err[np.arange(len(query)),idx]
            improved = loss<dist
            result[improved] = chunk[idx[improved]//template.shape[1]]
            dist = np.minimum(dist,loss)
        return result

    for split in ("random","spin_gap","inclination_gap","central","shifted"):
        print("Additional forward fits",split,flush=True)
        ref = R/"eht-kerr-calibrated"/split
        tr,va,te = eht_rival.read_split(d,ref)
        low,high = d.targets[tr].min(0),d.targets[tr].max(0)
        span = high-low
        coords = (d.targets[tr]-low)/span
        rect = split in ("central","shifted")
        grid = candidate_grid(low,high)[1] if rect else full
        clean_scale = np.median(d.images["clean"][tr].max(axis=(1,2)))
        if split.endswith("gap"):
            folder = R/"eht-gap-forward"/split
            values,encode,_,_ = fit_features([d.images["eht"][tr]/clean_scale])
            for r in selected(folder,"validation_candidates.csv"):
                net = fit(coords,values,r)
                w = np.maximum(values[0].std(0),1e-12)**-float(r["weighting_power"])
                record(folder/(r["method"]+r["seed"]),search(grid,net,encode(obs/clean_scale),w)*span+low)
        else:
            folder = R/"eht-search-feature-study-v1"/split
            rival = R/"eht-rival-final"/split
            x = eht_rival.multiscale_features(np.concatenate([d.images["eht"][tr],obs])/clean_scale)
            center=x[:-2].mean(0)
            _,_,vt=np.linalg.svd(x[:-2]-center,full_matrices=False)
            with np.load(rival/"kernel.npz") as k:
                views={"multiscale24":(x-center)@vt[:24].T,"kernel_projection":(x-k["center"])@k["basis"]}
                initial=eht_rival.kernel_predict(x[-2:],**dict(k))*span+low
            if rect:
                initial=initial.clip(0,[1,90])
            correction=selected(folder,"correction_validation.csv")[0]
            for r in selected(folder,"feature_validation.csv"):
                values=views[r["arm"]]
                net=fit(coords,values[None,:-2],r)
                w=np.maximum(values[:-2].std(0),1e-12)**-float(r["weighting_power"])
                stem=r["arm"]+"_"+r["method"]+r["seed"]
                record(folder/stem,(search(grid,net,values[-2:],w)*span+low).clip(0,[1,90]))
                if rect and r["method"]=="neural_forward":
                    record(folder/(stem+"_tangent"),(search(grid,lambda q:tangent_extension(net,q),values[-2:],w)*span+low).clip(0,[1,90]))
                if r["arm"]=="kernel_projection" and r["method"]=="neural_forward":
                    local=features.correction_geometry(net,(initial-low)/span,values[-2:],w,-low/span,([1,90]-low)/span)
                    q,ok,_,_=features.one_correction(local,float(correction["ridge"]),float(correction["damping"]))
                    record(folder/(stem+"_corrected"),np.where(ok[:,None],q*span+low,initial))
        if rect:
            folder = D/"extrapolation-challenge"/split
            blurred,_=controlled_images(d,tr)
            values,encode,_,_=fit_features([v[tr]/clean_scale for v in blurred.values()])
            query=encode(obs/clean_scale)
            bounded,extended=candidate_grid(low,high)
            for stem in ["thin_plate","quadratic",*(f"forward_mlp_{i}" for i in range(3))]:
                choice=config(folder,stem+".json")["selected"]
                if stem=="quadratic":
                    net=dict(polynomial_models(coords,values))[choice]
                elif stem=="thin_plate":
                    net=fit(coords,values,dict(method="thin_plate",smoothing=choice))
                else:
                    net=fit(coords,values,dict(method="neural_forward",width=96,seed=stem[-1],steps=choice))
                record(folder/stem,search(extended,net,query,1)*span+low)
                if stem=="thin_plate" and split=="central":
                    record(folder/"bounded_catalog",search(bounded,net,query,1)*span+low)
                if stem.startswith("forward_mlp"):
                    record(folder/(stem+"_tangent"),search(extended,lambda q:tangent_extension(net,q),query,1)*span+low)
        for seed in (0,1):
            dest=R/"eht-recovered-scratch"/str(seed)/split
            enlarged=replace(d,images={**d.images,"eht":np.concatenate([d.images["eht"],obs])})
            with torch.inference_mode(False),torch.enable_grad():
                images=recover(enlarged,split,ref,device,seed)
            restored=images[-2:]
            record(dest/"kerr",eht_kerr.predict(restored,dest/"kerr"/split))
            record(dest/"unified",eht_unified.predict(restored,dest/"unified"))
            cnn=FittedRegressor.from_state_dict(weights(dest/"cnn.pt"))
            pred=cnn.predict(restored/clean_scale)
            record(dest/"cnn.pt",pred.clip(0,[1,90]) if rect else pred)
            x,encode,_,_=fit_features([images[tr]/clean_scale])
            setting=config(dest,"settings.json")["search"]
            net=fit(coords,x,dict(method="thin_plate",**setting))
            w=np.maximum(x[0].std(0),1e-12)**-setting["weighting_power"]
            record(dest/"search",search(grid,net,encode(restored/clean_scale),w)*span+low)
            record(dest/"restored_frozen_kerr",eht_kerr.predict(restored,ref))
            from scipy.ndimage import gaussian_filter
            with np.load(R/"eht-kerr"/"operator_fine.npz") as f:
                op=f["spin_angle"],f["inclination"],gaussian_filter(f["coefficients"],(.7,.7,0,0))
            record(dest/"restored_recalibrated_kerr",recalibrate(op,images,tr,np.arange(len(images)-2,len(images)),d.targets,ref))
