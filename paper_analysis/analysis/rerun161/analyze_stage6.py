"""Stage 6 analyses (ablation, relative-error skill and by-region skill, split-conformal intervals).
usage: python analyze_stage6.py <project root> <stage5 results dir (R_preds_matched.csv)> <stage6 results dir>"""
import sys, os
ROOT, R5, R6 = sys.argv[1:4]
sys.path.insert(0, os.path.join(ROOT, "notebooks", "Angles"))
import numpy as np, pandas as pd
from angle1_fixes import cluster_bootstrap
KEY = ["target", "ISO code", "Year_t", "Year_t1"]; TG = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]
BS = dict(B=2000, seed=0)
def bs(z, cols, f): return cluster_bootstrap(z, "ISO code", cols, f, BS["B"], BS["seed"])
A = pd.read_csv(os.path.join(R5, "R_preds_matched.csv")); B = pd.read_csv(os.path.join(R6, "R6_preds_ablation.csv"))
# reproduction check: M1[delta] in the ablation run equals Stage 5 exactly
j = A[A.variant == "M1[delta]"].merge(B[B.variant == "M1[delta]"], on=["split", "target", "ISO code", "Year_t", "Year_t1", "model"])
assert len(j) == 2 * 1651  # ridge and forest, 1651 test rows each
print("M1 reproduces Stage 5: rows", len(j), "max abs diff", float(np.abs(j.y_pred_x - j.y_pred_y).max()))
assert np.abs(j.y_pred_x - j.y_pred_y).max() < 1e-9
P = B.assign(ae=(B.y_true - B.y_pred).abs(), nm=B.variant + "|" + B.model)
c = P.groupby(KEY + ["nm"], as_index=False).agg(ae=("ae", "mean"), y_true=("y_true", "first"), y_naive=("y_naive", "first"), h=("horizon", "first"))
W = c.pivot_table(index=KEY + ["y_true", "y_naive", "h"], columns="nm", values="ae").reset_index(); W["nv"] = (W.y_true - W.y_naive).abs()
# ---- 1. ablation: skill and paired difference to M1
rows = []
names = ["M1[delta]|Ridge", "M1[delta]|RF", "M1noh[delta]|Ridge", "M1noh[delta]|RF", "OwnH[delta]|Ridge", "OwnH[delta]|RF", "Own[delta]|Ridge", "Own[delta]|RF", "Honly[delta]|Ridge", "Honly[delta]|RF", "MeanDelta|Const", "MeanRate|Const"]
for t in TG:
    g = W[W.target == t]
    for nm in names:
        z = pd.DataFrame({"ISO code": g["ISO code"], "ae": g[nm], "nv": g.nv})
        e, lo, hi = bs(z, ["ae", "nv"], lambda S: 1 - S[..., 0] / S[..., 1])
        r = dict(target=t, name=nm, skill=float(e), lo=float(lo), hi=float(hi), MAE=g[nm].mean())
        ref = "M1[delta]|RF" if "RF" in nm else "M1[delta]|Ridge"
        z = pd.DataFrame({"ISO code": g["ISO code"], "d": g[nm] - g[ref]})
        e, lo, hi = bs(z, ["d"], lambda S: S[..., 0] / S[..., 1]); r.update(d=float(e), dlo=float(lo), dhi=float(hi)); rows.append(r)
ab = pd.DataFrame(rows); ab.to_csv(os.path.join(R6, "S6_ablation.csv"), index=False)
# ---- 2. relative-error skill (log scale) and by-region skill, ridge/RF M1
reg = pd.read_csv(os.path.join(ROOT, "dataset_files", "df_master_02_with_fs.csv"), usecols=["ISO code", "United Nations Region"]).drop_duplicates("ISO code").set_index("ISO code")["United Nations Region"]
A1 = A[A.variant == "M1[delta]"].copy(); A1["nm"] = "M1|" + A1.model
A1["lae"] = (np.log(A1.y_pred + 0.5) - np.log(A1.y_true + 0.5)).abs(); A1["lnv"] = (np.log(A1.y_naive + 0.5) - np.log(A1.y_true + 0.5)).abs()
A1["ae"] = (A1.y_pred - A1.y_true).abs(); A1["nv"] = (A1.y_naive - A1.y_true).abs()
U = A1.groupby(KEY + ["nm"], as_index=False).agg(ae=("ae", "mean"), nv=("nv", "first"), lae=("lae", "mean"), lnv=("lnv", "first"))
U["reg"] = U["ISO code"].map(reg).fillna("Other"); U.loc[U.reg.isin(["Europe", "Oceania"]), "reg"] = "Europe and Oceania"
rows = []
for t in TG:
    for m in ("Ridge", "RF"):
        g = U[(U.target == t) & (U.nm == f"M1|{m}")]
        for lab, cols, mk in (("MAE skill", ["ae", "nv"], g), ("log-error skill", ["lae", "lnv"], g)):
            z = pd.DataFrame({"ISO code": mk["ISO code"], "a": mk[cols[0]], "b": mk[cols[1]]})
            e, lo, hi = bs(z, ["a", "b"], lambda S: 1 - S[..., 0] / S[..., 1]); rows.append(dict(target=t, model=m, group="all", metric=lab, skill=float(e), lo=float(lo), hi=float(hi), n=len(g)))
        for rg, gg in g.groupby("reg"):
            if gg["ISO code"].nunique() < 8: continue
            z = pd.DataFrame({"ISO code": gg["ISO code"], "a": gg.ae, "b": gg.nv})
            e, lo, hi = bs(z, ["a", "b"], lambda S: 1 - S[..., 0] / S[..., 1]); rows.append(dict(target=t, model=m, group=rg, metric="MAE skill", skill=float(e), lo=float(lo), hi=float(hi), n=len(gg)))
rg = pd.DataFrame(rows); rg.to_csv(os.path.join(R6, "S6_scaled_region.csv"), index=False)
# ---- 3. split-conformal intervals for Ridge[delta] M1: calibrate on earlier origins' errors for targets already observed at the origin
O = {"origin_2010": 2010, "origin_2013": 2013, "origin_2016": 2016, "origin_2019": 2019}
M = A[(A.variant == "M1[delta]") & (A.model == "Ridge")].copy(); M["ae"] = (M.y_pred - M.y_true).abs(); M["Tor"] = M.split.map(O)
HB = lambda h: np.where(h <= 2, "1-2", np.where(h <= 5, "3-5", "6+"))
def conformal(level, mondrian):
    out = []
    for t in TG:
        for sp, T in O.items():
            if T == 2010: continue
            te = M[(M.target == t) & (M.split == sp)]
            cal = M[(M.target == t) & (M.Tor < T) & (M.Year_t1 <= T)].sort_values("Tor").drop_duplicates(["ISO code", "Year_t", "Year_t1"], keep="last")
            assert (cal.Year_t1 <= T).all() and not te.merge(cal, on=["ISO code", "Year_t", "Year_t1"]).shape[0]
            for rowh, g in te.groupby(HB(te.horizon.values)):
                pool = cal[HB(cal.horizon.values) == rowh] if mondrian else cal
                if len(pool) < 20: pool = cal
                n = len(pool); q = np.quantile(pool.ae.values, min(1.0, np.ceil((n + 1) * level) / n), method="higher")
                d = g[["ISO code", "ae"]].copy(); d["cover"] = (g.ae.values <= q).astype(float); d["width"] = 2 * q; d["hb"] = rowh; d["target"] = t; out.append(d)
    return pd.concat(out)
rows = []
for level in (0.8,):
    for mond in (False, True):
        D = conformal(level, mond)
        for lab, g in [("all", D)] + [(h, D[D.hb == h]) for h in ("1-2", "3-5", "6+")]:
            z = g[["ISO code", "cover"]].assign(one=1.0)
            e, lo, hi = bs(z, ["cover", "one"], lambda S: S[..., 0] / S[..., 1]); wd = g.width.mean()
            rows.append(dict(level=level, scheme="by horizon" if mond else "pooled", horizon=lab, coverage=float(e), lo=float(lo), hi=float(hi), width=float(wd), n=len(g)))
cf = pd.DataFrame(rows); cf.to_csv(os.path.join(R6, "S6_conformal.csv"), index=False)
pd.set_option("display.width", 220)
print(ab.round(3).to_string()); print(rg.round(3).to_string()); print(cf.round(3).to_string())
