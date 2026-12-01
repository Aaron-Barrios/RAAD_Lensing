"""Replay saved EHT fits and independently check paired gains and the physical-only control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from . import eht_kerr as model
from .eht_rival_score import RESULTS, TARGETS, write_csv
from .eht_unified_score import manifest_panel, compact_panel
from .eht_final_score import references
from .eht_hybrid_score import direct_family


def audit(out, operator):
    d=model.load_dataset(RESULTS.parent/"dataset.zip")
    with np.load(operator) as src:
        raw=gaussian_filter(src["coefficients"],(.7,.7,0,0))
        dim=10
        selected=model.columns(dim)
        template=raw[:,:,selected]
        physics=dict(dim=dim,ang=src["spin_angle"],inc=src["inclination"],template=template,
                     basis=np.eye(selected.sum()),offset=np.zeros(selected.sum()))
    comparisons,replay,controls=[],[],[]
    for split in model.SPLITS:
        folder=out/split
        ref=RESULTS/"eht-final"/split
        if (folder/"split.csv").read_bytes()!=(ref/"split.csv").read_bytes():
            raise ValueError("Manifest mismatch")
        cfg=json.loads((folder/"config.json").read_text())
        if cfg["archive_sha256"]!=d.archive_sha256:
            raise ValueError("Archive mismatch")
        tr,va,te=model.read_split(d,folder)
        if len(set(tr)&set(va) | set(tr)&set(te) | set(va)&set(te)):
            raise ValueError("Overlapping partitions")
        ids,truth,masks=manifest_panel(RESULTS,split)
        lookup=dict(zip(d.ids,range(len(d.ids))))
        ix=np.array([lookup[s] for s in ids])
        np.testing.assert_allclose(truth,d.targets[ix],atol=1e-12,rtol=0)
        images=d.images["eht"][ix]
        saved=compact_panel(folder/"predictions.csv",("hybrid","forward","direct_mean"),ids,truth)["hybrid"][0]
        # Reorder rows and use independent batch boundaries, then restore manifest order.
        shuffled=np.random.default_rng(913).permutation(len(ids))
        p=np.empty_like(saved)
        for chunk in np.array_split(shuffled,3):
            p[chunk]=model.predict(images[chunk],folder)
        delta=abs(p-saved).max(0)
        if np.any(delta>[1e-7,1e-5]):
            raise ValueError(f"{split}: replay {delta}")
        replay.append(dict(split=split,n=len(ids),max_spin_delta=delta[0],max_deg_delta=delta[1],
                           split_sha256=hashlib.sha256((folder/"split.csv").read_bytes()).hexdigest()))
        mask=masks["far_both" if split in ("central","shifted") else "all"]
        refs=references(RESULTS,split,ids,truth)|direct_family(split,ids,truth)
        history={}
        for experiment in ("eht-hybrid","eht-hybrid-neural-final","eht-moment"):
            history[experiment]=compact_panel(RESULTS/experiment/split/"predictions.csv",
                                        ("hybrid","forward","direct_mean"),ids,truth)["hybrid"]
        phys=model.invert(model.coeffs(images),physics)
        for axis,target in enumerate(TARGETS):
            loss=abs(p[mask,axis]-truth[mask,axis])
            controls.append(dict(split=split,target=target,n=len(loss),hybrid=loss.mean(),
                                 physics_only=abs(phys[mask,axis]-truth[mask,axis]).mean(),
                                 previous_neural_hybrid=abs(history["eht-hybrid-neural-final"][0,mask,axis]-truth[mask,axis]).mean()))
            n=len(loss)
            # Multinomial counts are an independent implementation of sampling IDs with replacement.
            counts=np.random.default_rng(10871).multinomial(n,np.full(n,1/n),size=20000)
            for group,methods in (("original",refs),("including_previous_hybrids",refs|history)):
                names=list(methods)
                errors=np.stack([abs(methods[k][:,mask,axis]-truth[mask,axis]).mean(0) for k in names])
                best=errors.mean(1).argmin()
                gains=(counts@errors.T).min(1)/n-counts@loss/n
                lo,hi=np.percentile(gains,[2.5,97.5])
                lower_joint=np.percentile(gains,.25)
                comparisons.append(dict(split=split,target=target,group=group,n=n,hybrid=loss.mean(),
                    reference=names[best],reference_mae=errors[best].mean(),gain=errors[best].mean()-loss.mean(),
                    lo95=lo,hi95=hi,bonferroni_lower=lower_joint))
        print("Replayed",split,flush=True)
    write_csv(out/"replay.csv",replay)
    write_csv(out/"audit.csv",comparisons)
    write_csv(out/"ablation.csv",controls)
    print("Positive conservative bounds:",sum(r["bonferroni_lower"]>0 for r in comparisons),"/",len(comparisons))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-kerr-calibrated")
    parser.add_argument("--operator",type=Path,default=RESULTS/"eht-kerr"/"operator_fine.npz")
    args=parser.parse_args()
    audit(args.out,args.operator)
