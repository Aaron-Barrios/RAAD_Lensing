"""Replay each saved hybrid checkpoint on all test images using different batch boundaries."""
import json
import numpy as np

from . import eht_hybrid, eht_hybrid_neural
from .eht_hybrid import RESULTS, SPLITS, load_dataset, read_split
from .eht_unified_score import compact_panel


def run():
    data = load_dataset(RESULTS.parent/"dataset.zip")
    for project,module in (("eht-hybrid",eht_hybrid),("eht-hybrid-neural-final",eht_hybrid_neural)):
        out = RESULTS/project
        stats = {}
        for split in SPLITS:
            folder = out/split
            _,_,te = read_split(data,folder)
            saved = compact_panel(folder/"predictions.csv",("hybrid","forward","direct_mean"),
                                  data.ids[te],data.targets[te])["hybrid"][0]
            p = np.concatenate([module.predict(data.images["eht"][chunk],folder)
                                for chunk in np.array_split(te,2)])
            delta = abs(p-saved).max(0)
            if np.any(delta>[1e-7,1e-5]):
                raise ValueError(f"{project} {split} replay delta {delta}")
            stats[split] = dict(n=len(te),max_spin_delta=delta[0],max_deg_delta=delta[1])
        (out/"replay.json").write_text(json.dumps(stats,indent=2))
        print(project,stats,flush=True)


if __name__=="__main__":
    run()
