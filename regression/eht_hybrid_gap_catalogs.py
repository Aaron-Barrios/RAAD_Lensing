"""Prepare the two missing neural catalogs using archived validation-selected gap recipes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


from .eht_hybrid import RESULTS, read_split, load_dataset
from .eht_rival_score import rows
from .extrapolation_models import fit_features, neural_forward
from .model import _deterministic_algorithms


def prepare(out):
    d = load_dataset(RESULTS.parent/"dataset.zip")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    for split in ("spin_gap","inclination_gap"):
        folder = RESULTS/"eht-gap-forward"/split
        target = out/split
        target.mkdir(parents=True,exist_ok=True)
        cfg = json.loads((folder/"config.json").read_text())
        tr,_,_ = read_split(d,folder)
        if cfg["archive_sha256"] != d.archive_sha256:
            raise ValueError("Gap archive mismatch")
        scale,low,span = cfg["scale"],np.array(cfg["low"]),np.array(cfg["span"])
        feats,_,center,basis = fit_features([d.images["eht"][tr]/scale])
        axis = np.linspace(0,1,201)
        grid = np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
        for r in rows(folder/"validation_candidates.csv"):
            if r["method"]!="neural_forward" or r["selected"]!="True":
                continue
            seed,step,width = (int(r[k]) for k in ("seed","steps","width"))
            path = target/f"neural_forward_{seed}_catalog.npz"
            with _deterministic_algorithms(device):
                _,model = next(neural_forward((d.targets[tr]-low)/span,feats,seed,device,
                                   width=width,checkpoints=(step,)))
                templates = model(grid)[:,0,:]
            np.savez_compressed(path,grid=grid,templates=templates,feature_center=center,
                       feature_basis=basis,scale=scale,low=low,span=span)
            print(split,seed,device,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS/"eht-hybrid-neural"/"catalogs")
    prepare(parser.parse_args().out)
