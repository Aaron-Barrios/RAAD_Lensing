"""Score hybrid and branch ablations on matched archived EHT simulation IDs."""
import argparse
from pathlib import Path

import numpy as np

from .eht_final_score import DRAW_COUNT, DRAW_SEED, references, summarize_contrast, raw_index
from .eht_factorial_score import ARMS, load_manifest, shifted_turnover
from .eht_rival_score import TARGETS, RESULTS, rows, write_csv, SEEDS
from .eht_unified_score import SPLITS, ARMS as UNIFIED, archived_panels, compact_panel, manifest_panel


def direct_family(split, ids, truth):
    directory = RESULTS/"eht-unified"/split
    panel = compact_panel(directory/"predictions.csv", UNIFIED, ids, truth)
    panel.update(compact_panel(directory/"angular_predictions.csv", ("angular",), ids, truth))
    for arm in ARMS:
        path = RESULTS/"eht-factorial"/arm/split/"predictions.csv"
        panel[arm] = compact_panel(path, ("direct",), ids, truth)["direct"]
    if split.endswith("_gap"):
        source = RESULTS/"archive-cnn"/split/"predictions.csv"
        index = {(r["model_seed"],int(r["simulation_id"])):r for r in rows(source)
                 if r["method"]=="cnn" and r["train_on"]==r["test_on"]=="eht"}
        panel["cnn"] = np.array([[[float(index[s,sid][k]) for k in ("spin_pred","inclination_pred_deg")]
                                  for sid in ids] for s in SEEDS])
    else:
        archive = archived_panels(RESULTS,split,ids,truth)
        for name in ("historical_kernel","direct","chart","tied","cnn"):
            panel["archived_"+name] = archive[name]
    return panel


def evaluate(out):
    contrasts, diagnostics, tail = [], [], []
    labels = raw_index(RESULTS.parent/"dataset.zip")
    for split in SPLITS:
        folder = out/split
        ids,truth,masks = manifest_panel(RESULTS,split)
        manifest = load_manifest(folder/"split.csv",labels)
        if {i for i,(role,_) in manifest.items() if role=="test"} != set(ids):
            raise ValueError("Test IDs differ")
        np.testing.assert_allclose(truth,[labels[i] for i in ids],rtol=0,atol=1e-12)
        branches = compact_panel(folder/"predictions.csv",("hybrid","forward","direct_mean"),ids,truth)
        searches = references(RESULTS,split,ids,truth)
        direct = direct_family(split,ids,truth)
        panels = branches | searches | direct
        panels["archived_neural_ensemble"] = searches["neural_forward"].mean(axis=0,keepdims=True)
        group = "far_both" if split in ("central","shifted") else "all"
        mask = masks[group]
        if split=="shifted":
            grid = np.array([manifest[i][1] for i in ids])
            tail.extend(shifted_turnover(ids,grid,truth,mask,branches))
        size = mask.sum()
        draws = np.random.default_rng(DRAW_SEED).integers(size,size=(DRAW_COUNT,size))
        counts = np.stack([np.bincount(row,minlength=size) for row in draws])
        for axis,target in enumerate(TARGETS):
            losses = {k:abs(p[:,mask,axis]-truth[mask,axis]).mean(0) for k,p in panels.items()}
            losses["direct"] = losses["hybrid"]  # Generic contrast helper's candidate key.
            for family,names in (("prior_search",searches),("prior_direct",direct),("all_prior",searches|direct),
                                 ("forward_only",["forward"]),("direct_only",["direct_mean"]),
                                 ("archived_neural_ensemble",["archived_neural_ensemble"])):
                contrasts.append(summarize_contrast(split,group,target,family,sorted(names),losses,draws,counts))
            for name,p in branches.items():
                for g,m in masks.items():
                    if not m.any():
                        continue
                    err = p[0,m,axis]-truth[m,axis]
                    diagnostics.append(dict(split=split,group=g,target=target,branch=name,n=len(err),
                        mae=abs(err).mean(),bias=err.mean(),p90=np.percentile(abs(err),90),under=int((err<0).sum())))
    write_csv(out/"comparisons.csv",contrasts)
    write_csv(out/"diagnostics.csv",diagnostics)
    write_csv(out/"shifted_turnover.csv",tail)
    for r in contrasts:
        if r["comparison"]=="all_prior":
            print(r["split"],r["target"],r["candidate_mae"],r["winner"],r["lo95"],r["hi95"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-hybrid")
    evaluate(parser.parse_args().out)
