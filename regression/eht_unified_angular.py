"""Exploratory search-free angular continuation chosen on pseudo-exterior training IDs."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from .data import load_dataset
from .eht_rival import multiscale_features, read_split
from .eht_unified import (MAXIMUM, base_outputs, blend, decode, kernel_models, responses,
                          tail_eval, tail_fit)
from .report import csv_write
from .run import ROOT, json_write


def candidates(raw, transformed, y, train, query, settings, original):
    train_y = y[train]
    base, _, distance = base_outputs(raw[query], train_y,
        kernel_models(raw[train],train_y,settings), [s[2] for s in settings])
    initial, dist = base[:, 1], distance[:, 1]
    previous = initial
    if original != ["unchanged"]:
        dim, degree, ridge, ch, width = original
        m = tail_fit(raw[train],responses(train_y),dim,degree,ridge)
        previous = blend(initial,decode(tail_eval(raw[query],m)[:,ch],ch),dist,width)
    yield ("previous",), previous.clip(0,90)
    angular = train_y[:,1]
    target = np.column_stack([angular,np.cos(np.deg2rad(angular)),np.sin(np.deg2rad(angular))])
    for name, features in (("signed",raw),("root",transformed)):
        for dim,degree,ridge in product((4,8,16),(1,2),(.0001,.01)):
            model = tail_fit(features[train],target,dim,degree,ridge)
            v = tail_eval(features[query],model)
            angles = [v[:,0], np.rad2deg(np.arccos(v[:,1].clip(0,1))),np.rad2deg(np.arcsin(v[:,2].clip(0,1)))]
            for channel, angle in enumerate(angles):
                for width in (.1,.4,1.):
                    yield (name,dim,degree,ridge,channel,width),blend(initial,angle,dist,width).clip(0,90)


def run(ds, folder):
    import csv
    with (folder/"predictions.csv").open() as stream:
        prior = {int(r["simulation_id"]):float(r["spin_pred"]) for r in csv.DictReader(stream) if r["method"]=="unified"}
    cfg=json.loads((folder/"config.json").read_text())
    tr,_,te=read_split(ds,folder)
    pixels=ds.images["eht"]/cfg["scale"]
    raw=multiscale_features(pixels)
    root=multiscale_features(np.sign(pixels)*np.sqrt(abs(pixels)))
    losses={}
    for margin in (2,3):
        grid=ds.grid[tr]
        beyond=(grid<grid.min(0)+margin)|(grid>grid.max(0)-margin)
        outside=beyond.any(1)
        corner=beyond[outside].all(1)
        query=tr[outside]
        for key,v in candidates(raw,root,ds.targets,tr[~outside],query,cfg["settings"],cfg["tails"][1]):
            error=abs(v-ds.targets[query,1])
            losses[key]=losses.get(key,0.)+(error[corner].mean()+error[~corner].mean())/4
    winners=sorted(losses,key=losses.get)[:5]
    json_write(folder/"angular_selection.json", [dict(setting=k,strip_loss=losses[k]) for k in sorted(losses,key=losses.get)])
    selected=[v for key,v in candidates(raw,root,ds.targets,tr,te,cfg["settings"],cfg["tails"][1]) if key in winners]
    values=np.mean(selected,axis=0)
    csv_write(folder/"angular_predictions.csv",[dict(method="angular",simulation_id=ds.ids[i],spin=ds.targets[i,0],
              inclination_deg=ds.targets[i,1],spin_pred=prior[int(ds.ids[i])],inclination_pred_deg=v)
              for i,v in zip(te,values,strict=True)])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"data/regression-results/eht-unified")
    args=parser.parse_args()
    ds=load_dataset(ROOT/"data/dataset.zip")
    for split in ("random","spin_gap","inclination_gap","central","shifted"):
        run(ds,args.out/split)
