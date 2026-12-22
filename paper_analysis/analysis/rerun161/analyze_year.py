import sys, os
root, res = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, "notebooks", "Angles"))
import numpy as np, pandas as pd
from angle1_fixes import cluster_bootstrap
KEY = ["target", "ISO code", "Year_t", "Year_t1"]
rows = []
for cfg, f, fy, tmin in (("matched", "R_preds_matched.csv", "R_preds_matched_year.csv", None), ("full_matchedtest", "R_preds_full.csv", "R_preds_full_year.csv", 2002), ("full", "R_preds_full.csv", "R_preds_full_year.csv", None)):
    A = pd.read_csv(os.path.join(res, f)); B = pd.read_csv(os.path.join(res, fy))
    for v in ("M1[delta]", "L5[delta]"):   # reproducibility of the shared variants
        a = A[A.variant == v].merge(B[B.variant == v], on=KEY + ["split", "model"]); assert len(a) == len(A[A.variant == v]) and np.abs(a.y_pred_x - a.y_pred_y).max() < 1e-9, v
    P = pd.concat([A[A.variant.isin(["M1[delta]", "L5[delta]"])], B[B.variant.isin(["M1Y[delta]", "L5Y[delta]"])]])
    if tmin: P = P[P.Year_t >= tmin]
    P = P.assign(ae=(P.y_true - P.y_pred).abs()).groupby(KEY + ["variant", "model"], as_index=False).agg(ae=("ae", "mean"), y_true=("y_true", "first"), y_naive=("y_naive", "first"), horizon=("horizon", "first"))
    W = P.pivot_table(index=KEY, columns=["variant", "model"], values="ae")
    W.columns = [f"{a}|{b}" for a, b in W.columns]; W = W.reset_index()
    for m in ("Ridge", "RF"):
        for t in sorted(W.target.unique()):
            g = W[W.target == t]
            for a, b in (("M1Y[delta]", "M1[delta]"), ("L5[delta]", "M1Y[delta]"), ("L5Y[delta]", "M1Y[delta]"), ("L5Y[delta]", "L5[delta]")):
                z = pd.DataFrame({"ISO code": g["ISO code"], "d": g[f"{a}|{m}"] - g[f"{b}|{m}"]})
                e, lo, hi = cluster_bootstrap(z, "ISO code", ["d"], lambda S: S[..., 0] / S[..., 1], 2000, 0)
                rows.append(dict(config=cfg, model=m, target=t, A=a, B=b, n_pairs=len(g), B_MAE=g[f"{b}|{m}"].mean(), diff=float(e), lo=float(lo), hi=float(hi), A_better=hi < 0, B_better=lo > 0))
D = pd.DataFrame(rows); D.to_csv(os.path.join(res, "S5_year_contrasts.csv"), index=False)
print(D.groupby(["config", "A", "B"]).agg(n=("diff", "size"), A_better=("A_better", "sum"), B_better=("B_better", "sum"), mean_diff=("diff", "mean")).round(3).to_string())
