"""usage: python analyze_redesign.py <project root> <results dir> [extra preds csv ...]   -> S5_skill.csv, S5_contrasts.csv"""
import sys, os
root, res = sys.argv[1], sys.argv[2]; extra = sys.argv[3:]
sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "notebooks", "Angles"))
import numpy as np, pandas as pd
from angle1_fixes import cluster_bootstrap
N_BOOT, SEED = 2000, 0
KEY = ["target", "ISO code", "Year_t", "Year_t1"]
TARGETS = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]
BUCKETS = ["1-2y", "3-5y", "6y+", "All"]

def collapse(P):
    P = P.copy(); P["ae"] = (P.y_true - P.y_pred).abs()
    c = P.groupby(KEY + ["variant", "model"], as_index=False).agg(ae=("ae", "mean"), horizon=("horizon", "first"), y_true=("y_true", "first"), y_naive=("y_naive", "first"))
    c["name"] = c.variant + "|" + c.model
    return c

REF = {"Ridge": "M1[delta]|Ridge", "RF": "M1[delta]|RF"}
FORMS = ["M4", "M1T22", "M4T22", "L5", "L5T5", "L5T5hx"]
CONTR = {  # (A, B): every covariate variant (either target form) against the paper's reference M1[delta]
    "cov": [(f"{v}[{md}]", "M1[delta]") for md in ("delta", "rate") for v in FORMS],
    "hx": [("M1hx[delta]", "M1[delta]"), ("M1[rate]", "M1[delta]")],
    "noh": [("M1noh[delta]", "M1[delta]")],
}
def run(cfg, P, tmin):
    if tmin: P = P[P.Year_t >= tmin]
    c = collapse(P)
    wide = c.pivot_table(index=KEY + ["horizon", "y_naive", "y_true"], columns="name", values="ae").reset_index()
    wide["ae_naive"] = (wide.y_true - wide.y_naive).abs()
    wide["h_bucket"] = pd.cut(wide.horizon, [0, 2, 5, 100], labels=BUCKETS[:3])
    rows, con = [], []
    names = [n for n in wide.columns if "|" in n]
    for t in TARGETS:
        wt = wide[wide.target == t]
        for b in BUCKETS:
            g = wt if b == "All" else wt[wt.h_bucket == b]
            if g["ISO code"].nunique() < 10: continue
            for nm in names:
                z = g[["ISO code", nm, "ae_naive"]].rename(columns={nm: "ae"}).dropna()
                if len(z) < 10: continue
                e, lo, hi = cluster_bootstrap(z, "ISO code", ["ae", "ae_naive"], lambda S: 1 - S[..., 0] / S[..., 1], N_BOOT, SEED)
                rows.append(dict(config=cfg, target=t, bucket=b, name=nm, n_pairs=len(z), MAE=z.ae.mean(), skill=float(e), skill_lo=float(lo), skill_hi=float(hi)))
            pairs = []
            for m in ("Ridge", "RF"):
                for grp in CONTR.values():
                    pairs += [(f"{a}|{m}", f"{bb}|{m}") for a, bb in grp]
                pairs += [(f"M1noh[delta]|{m}", f"M1[delta]|{m}")]
                for base in ("LastTwo|LT", "Damped|DT"):
                    pairs += [(f"M1[delta]|{m}", base), (base, f"M1[delta]|{m}")] if False else [(f"M1[delta]|{m}", base)]
            pairs += [("LastTwo|LT", "Naive"), ("Damped|DT", "Naive")] if False else []
            seen = set()
            for A, B in pairs:
                if (A, B) in seen or A not in g.columns or B not in g.columns: continue
                seen.add((A, B))
                z = g[["ISO code", A, B]].dropna()
                if len(z) < 10 or z["ISO code"].nunique() < 10: continue
                zz = pd.DataFrame({"ISO code": z["ISO code"], "d": z[A] - z[B]})
                e, lo, hi = cluster_bootstrap(zz, "ISO code", ["d"], lambda S: S[..., 0] / S[..., 1], N_BOOT, SEED)
                con.append(dict(config=cfg, target=t, bucket=b, A=A, B=B, n_pairs=len(z), B_MAE=z[B].mean(), diff=float(e), lo=float(lo), hi=float(hi),
                                A_better=bool(hi < 0), B_better=bool(lo > 0)))
    return pd.DataFrame(rows), pd.DataFrame(con)

R, C = [], []
for cfg, f, tmin in (("matched", "R_preds_matched.csv", None), ("full_matchedtest", "R_preds_full.csv", 2002), ("full", "R_preds_full.csv", None)):
    p = os.path.join(res, f)
    if not os.path.exists(p): print("missing", f); continue
    P = pd.read_csv(p)
    for x in extra:
        P = pd.concat([P, pd.read_csv(x)], ignore_index=True) if cfg == "matched" else P
    r, c = run(cfg, P, tmin); R.append(r); C.append(c)
pd.concat(R).to_csv(os.path.join(res, "S5_skill.csv"), index=False); pd.concat(C).to_csv(os.path.join(res, "S5_contrasts.csv"), index=False)
print("saved")
