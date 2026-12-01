"""Evaluate archived estimators on the two flux-normalized observed reconstructions."""
from pathlib import Path
import csv
import json


import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist
from . import autoencoder as ae, baselines, eht_final, eht_unified, eht_factorial
from . import eht_kerr, eht_hybrid, eht_hybrid_neural, eht_moment, eht_rival
from .catalog import pooled
from .data import load_dataset
from .extrapolation_models import make_mlp
from .model import FittedRegressor

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
R = D / "regression-results"
OUT = ROOT / "report" / "observed_sources"
SOURCES = ("m87_101", "sgra_097_avg")


def config(folder, name="config.json"):
    return json.loads((folder / name).read_text())


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def network(method, seed, state):
    model = ae.make_model(method, seed, "cpu").eval()
    model.load_state_dict(state)
    return model


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    dataset = load_dataset(D / "dataset.zip")
    obs = []
    with np.load(D / "dataset/EHTblurred_imgs/img_000000.npz") as ref:
        for name in SOURCES:
            with np.load(D / (name + ".npz")) as f:
                for axis in ("alpha_rg", "beta_rg"):
                    np.testing.assert_allclose(f[axis], ref[axis])
                np.testing.assert_allclose(f["image"].sum(), 1, atol=1e-6)
                obs.append(f["image"])
    obs = np.stack(obs)
    sims = dataset.images["eht"]
    axes = [dataset.targets.reshape(25, 25, 2)[:, 0, 0], dataset.targets.reshape(25, 25, 2)[0, :, 1]]
    renderer = RegularGridInterpolator(axes, sims.reshape(25, 25, 64, 64), bounds_error=False, fill_value=np.nan)
    rows, restoration = [], []

    def record(path, pred):
        key = str(path.relative_to(D)).replace("\\", "/")
        for j, (a, i) in enumerate(np.asarray(pred).reshape(2, 2)):
            rendered = renderer([[a, i]])[0]
            err = np.linalg.norm(rendered-obs[j]) / np.linalg.norm(obs[j])
            rows.append(dict(model=key, source=SOURCES[j], spin=a, inclination_deg=i,
                             relative_image_error=err if np.isfinite(err) else ""))

    def image_record(path, restored):
        for name, image, fitted in zip(SOURCES, obs, restored):
            restoration.append(dict(model=path.relative_to(D).as_posix(), source=name,
                                    change_relative_to_input=np.linalg.norm(fitted-image)/np.linalg.norm(image)))

    distances = cdist(obs.reshape(2,-1), sims.reshape(len(sims),-1))
    closest = distances.argmin(1)
    record(D/"exhaustive_625_eht_images", dataset.targets[closest])
    calibration = cdist(sims.reshape(len(sims),-1), sims.reshape(len(sims),-1))
    np.fill_diagonal(calibration,np.inf)
    sim_errors = calibration.min(1)/np.linalg.norm(sims.reshape(len(sims),-1),axis=1)
    print("grid IDs", closest, "observed errors", [r["relative_image_error"] for r in rows],
          "simulation nearest neighbor p50/p95/max",np.percentile(sim_errors,[50,95,100]),flush=True)
    for split in ("random","spin_gap","inclination_gap","central","shifted"):
        tr, _, _ = eht_rival.read_split(dataset,R/"eht-final"/split)
        for condition, pixels in dataset.images.items():
            for method in ("median","nearest","moments","corners","asymmetry","shape"):
                record(D/"baselines"/split/condition/method,
                       baselines.fit_predict(method,pixels[tr],dataset.targets[tr],obs,train_ids=tr))
        for module, directory in [(eht_final,"eht-final"),(eht_unified,"eht-unified"),
                                  (eht_kerr,"eht-kerr-calibrated"),(eht_hybrid,"eht-hybrid"),
                                  (eht_hybrid_neural,"eht-hybrid-neural-final"),(eht_moment,"eht-moment")]:
            path = R/directory/split
            if hasattr(module,"components"):
                for branch, pred in module.components(obs,path).items():
                    record(path/branch,pred)
            else:
                record(path,module.predict(obs,path))
        for arm in eht_hybrid_neural.ARMS:
            path = R/"eht-factorial"/arm/split
            record(path,eht_factorial.predict(obs,path))
    print("Deployed EHT estimators complete",flush=True)
    for path in sorted(R.rglob("*_catalog.npz")):
        with np.load(path) as f:
            if "weights" not in f:
                continue  # Intermediate hybrid catalog; its fitted metric runs through components().
            metric = f["weights"]
            feats = ((pooled(obs/f["scale"])-f["feature_center"])@f["feature_basis"])*metric
            grid = f["grid"]
            distances = cdist(feats,f["templates"]*metric,"sqeuclidean")
            coord = grid[distances.argmin(1)]
            record(path,coord*f["span"]+f["low"])
            if "eht-extrapolation" in path.parts and "tangent" not in path.name:
                keep = ((grid>=0)&(grid<=1)).all(1)
                record(path.with_suffix(".bounded"),grid[keep][distances[:,keep].argmin(1)]*f["span"]+f["low"])
    print("Saved forward catalogs complete",flush=True)
    standard_scale = config(R/"cnn-tuning")["scale"]
    for path in sorted(D.rglob("*.pt")):
        if any(s in path.parts for s in ("critique","autoencoder-smoke","runtime-torch","eht-recovered-scratch")):
            continue
        folder = path.parent
        cfg = config(folder) if (folder/"config.json").exists() else {}
        scale = cfg.get("scale",cfg.get("intensity_scale",standard_scale))
        x = torch.from_numpy(obs[:,None]/scale)
        state = weights(path) if not path.stem.startswith("feature_mlp") else torch.load(path,map_location="cpu",weights_only=False)
        if path.stem.startswith("encoder_"):
            net = eht_rival.Encoder().eval()
            net.load_state_dict(state)
            seed = path.stem.split("_")[-1]
            def rival_output(p, values):
                physical = values*np.array(cfg["span"])+cfg["low"]
                record(p,physical if folder.name=="random" else physical.clip(0,[1,90]))
            rival_output(path,net(x).numpy())
            features = net.features(x).numpy().astype(float)
            for branch in ("chart","tied"):
                p = folder/f"{branch}_{seed}.npz"
                with np.load(p) as m:
                    rival_output(p,eht_rival.chart_predict((features-m["center"])@m["basis"],m["ref_x"],m["ref_y"],m["slopes"]))
            if seed=="0":
                p = folder/"kernel.npz"
                with np.load(p) as m:
                    rival_output(p,eht_rival.kernel_predict(eht_rival.multiscale_features(obs/scale),**dict(m)))
            continue
        if "config" in state:
            if "eht-restoration" in path.parts and path.name.startswith("restored"):
                rest = network("restore",0,weights(folder/"restorer.pt")["model_state"])
                x = rest(x)[1]
            pred = FittedRegressor.from_state_dict(state).predict(x[:,0].numpy())
            if "eht-extrapolation" in path.parts:
                pred = pred.clip(0,[1,90])
            record(path,pred)
            continue
        seed = state.get("seed",int(path.stem[-1]) if path.stem[-1].isdigit() else 0)
        method = state.get("method",path.stem.rsplit("_",1)[0])
        if method=="feature_mlp":
            with np.load(folder/"pca.npz") as f:
                feats = (pooled(obs/scale)-f["center"])@f["basis"]
            net = make_mlp(24,96,2,seed)
            net.load_state_dict(state["state"])
            norm = net(torch.tensor((feats-state["center"])/state["scale"],dtype=torch.float32)).numpy()
            low,high = np.array(cfg["physical_bounds"])
            record(path,norm*(high-low)+low)
            continue
        architecture = {"restorer":"restore","cnn_60":"direct","cnn_300":"direct","joint_60":"joint_01"}.get(method,method)
        model = network(architecture,seed,state.get("model_state",state.get("state")))
        if method in ("restored","fusion_ae","fusion_random"):
            enc = ae.make_model("restore",seed,"cpu").eval()
            if method!="fusion_random":
                enc.load_state_dict(weights(folder/f"restore_{seed}.pt")["model_state"])
            if method=="restored":
                pred, restored = model(enc(x)[1])
            else:
                pred, restored = model(x,enc.features(enc.encode(x)[0]))
        else:
            pred,restored = model(x)
        if restored is not None:
            image_record(path,restored[:,0].numpy()*scale)
        if pred is not None:
            record(path,pred.numpy()*np.array(state.get("std",state.get("target_std")))+state.get("mean",state.get("target_mean")))
    from .observed_forward import run
    run(dataset,obs,record)
    write("predictions.csv",rows)
    write("restorations.csv",restoration)
    print(len(rows),"prediction rows;",len(restoration),"restoration rows",flush=True)


if __name__=="__main__":
    main()
