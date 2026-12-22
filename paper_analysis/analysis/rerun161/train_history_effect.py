"""Does adding pre-2002 pairs to the training set change the M1 forecast on the SAME test pairs (t>=2002)?
MAE(M1 trained on all history) - MAE(M1 trained on t>=2002), paired country-clustered bootstrap (2000, seed 0).
usage: python train_history_effect.py <project root> <results dir>"""
import sys, os
root, R = sys.argv[1:3]
sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "notebooks", "Angles"))
import numpy as np, pandas as pd
from angle1_fixes import cluster_bootstrap
KEY = ["target", "ISO code", "Year_t", "Year_t1"]
pm = pd.read_csv(os.path.join(R, "preds_matched.csv")); pf = pd.read_csv(os.path.join(R, "preds_full.csv"))
pf = pf[pf.Year_t >= 2002]


def col(d, fs, v):
    d = d[(d.feature_set == fs) & (d.variant == v)].copy(); d["ae"] = (d.y_true - d.y_pred).abs()
    return d.groupby(KEY, as_index=False).agg(ae=("ae", "mean"))


rows = []
for fs in ("M1_Baseline", "M4_Base+WB"):
    for v in ("Ridge[Δ]", "RF[Δ]"):
        a, b = col(pf, fs, v), col(pm, fs, v)
        w = a.merge(b, on=KEY, suffixes=("_full", "_m"))
        assert len(w) == len(a) == len(b)
        for t in sorted(w.target.unique()):
            g = w[w.target == t]
            z = pd.DataFrame({"ISO code": g["ISO code"], "d": g.ae_full - g.ae_m})
            e, lo, hi = cluster_bootstrap(z, "ISO code", ["d"], lambda S: S[..., 0] / S[..., 1], 2000, 0)
            rows.append(dict(fs=fs, model=v, target=t, n=len(g), diff=float(e), lo=float(lo), hi=float(hi), worse=bool(lo > 0), better=bool(hi < 0)))
D = pd.DataFrame(rows); D.to_csv(os.path.join(R, "S_train_history_effect.csv"), index=False)
print(D.round(3).to_string(index=False))
for fs, g in D.groupby("fs"): print(fs, "full-history training worse:", int(g.worse.sum()), "better:", int(g.better.sum()), "of", len(g))
