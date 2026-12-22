"""Stage 6: what carries the M1 skill? Feature-subset ablation of M1 on the paper's matched pairs/protocol (ridge and random forest, change target).
usage: python run_ablation.py <project root> <out dir>
Variants: Own+h (own indicator + horizon), Own (own indicator), Honly (horizon only), plus constant-shift baselines
MeanDelta (y_t + mean training change) and MeanRate (y_t + h * mean training annual rate). M1 / M1noh are re-run as references."""
import sys, os
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); os.makedirs(out, exist_ok=True)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from mal_pipeline import (TARGETS, build_pairs, infer_feature_cols, temporal_splits, assert_no_leak, Preprocessor, MODELS)
ORIGINS = [2010, 2013, 2016, 2019]
IND = [f"{t}_t" for t in TARGETS]
df = pd.read_csv(os.path.join(root, "dataset_files", "df_master_02_with_fs.csv")).sort_values(["ISO code", "Year*"]).reset_index(drop=True)
wb_cols, fs_cols = infer_feature_cols(df)
V = {"M1[delta]": ["horizon"] + IND, "M1noh[delta]": IND, "OwnH[delta]": ["horizon", "OWN"], "Own[delta]": ["OWN"], "Honly[delta]": ["horizon"]}

def run_split(sid, tr, te, target):
    meta = pd.DataFrame({"split": sid, "target": target, "ISO code": te["ISO code"].values, "Year_t": te["Year_t"].values, "Year_t1": te["Year_t1"].values,
                         "horizon": te["horizon"].values, "y_true": te["y_t1"].values, "y_naive": te[f"{target}_t"].values})
    parts = []
    def put(var, model, p):
        d = meta.copy(); d["variant"], d["model"] = var, model; d["y_pred"] = np.clip(np.asarray(p, float), 0, 100); parts.append(d)
    yt_tr, yt_te = tr[f"{target}_t"].values, te[f"{target}_t"].values
    h_tr, h_te = tr["horizon"].values, te["horizon"].values
    groups = tr["ISO code"].values
    ytr = tr["y_t1"].values - yt_tr
    for vn, base in V.items():
        base = [f"{target}_t" if c == "OWN" else c for c in base]
        prep = Preprocessor(base, []).fit(tr); Xtr, Xte = prep.transform(tr), prep.transform(te)
        for m in ("Ridge", "RF"):
            put(vn, m, yt_te + MODELS[m](Xtr, ytr, groups).predict(Xte))
    put("MeanDelta", "Const", yt_te + ytr.mean())
    put("MeanRate", "Const", yt_te + h_te * np.mean(ytr / h_tr))
    d = meta.copy(); d["variant"], d["model"], d["y_pred"] = "Naive", "Naive", yt_te; parts.append(d)
    return pd.concat(parts, ignore_index=True)

jobs = []
for t in TARGETS:
    full = build_pairs(df, t, ext_cols=wb_cols); pairs = full[full["Year_t"] >= 2002].reset_index(drop=True)
    for sid, tr, te, origin in temporal_splits(pairs, ORIGINS):
        if len(tr) < 100 or len(te) < 15: continue
        assert_no_leak("temporal", tr, te, origin); jobs.append((sid, tr, te, t))
res = pd.concat(Parallel(n_jobs=2)(delayed(run_split)(*j) for j in jobs), ignore_index=True)
res.to_csv(os.path.join(out, "R6_preds_ablation.csv"), index=False); print("done", len(res))
