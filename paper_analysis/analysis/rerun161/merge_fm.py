"""Merge the Colab foundation-model predictions with the paper's matched-sample predictions.
usage: python merge_fm.py <project root> <results dir (has R_preds_matched.csv)> <fm_preds.csv> <out dir>
Writes S5_fm_skill.csv, S5_fm_contrasts.csv and tab_fm.tex (skill vs persistence and paired MAE difference to Ridge/RF M1, 95% country-clustered intervals)."""
import sys, os
ROOT, R, FM, OUT = sys.argv[1:5]
sys.path.insert(0, os.path.join(ROOT, "notebooks", "Angles"))
import numpy as np, pandas as pd
from angle1_fixes import cluster_bootstrap
KEY = ["target", "ISO code", "Year_t", "Year_t1"]; TG = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]
A = pd.read_csv(os.path.join(R, "R_preds_matched.csv")); F = pd.read_csv(FM)
A = A[A.variant.isin(["M1[delta]"])]
ref = A[["split", "target", "ISO code", "Year_t", "Year_t1", "y_true"]].drop_duplicates()
chk = F.merge(ref, on=["split", "target", "ISO code", "Year_t", "Year_t1"], suffixes=("", "_r"))
assert len(chk) == len(F) and np.allclose(chk.y_true, chk.y_true_r), "FM predictions do not match the paper's test rows"
for v, g in F.groupby("variant"): assert len(g) == 1651, (v, len(g))
P = pd.concat([A, F]); P = P.assign(ae=(P.y_true - P.y_pred).abs(), nm=P.variant + "|" + P.model)
c = P.groupby(KEY + ["nm"], as_index=False).agg(ae=("ae", "mean"), y_true=("y_true", "first"), y_naive=("y_naive", "first"))
W = c.pivot_table(index=KEY + ["y_true", "y_naive"], columns="nm", values="ae").reset_index(); W["nv"] = (W.y_true - W.y_naive).abs()
fm = sorted(x for x in W.columns if x.endswith("|FM"))
sk, ct = [], []
for t in TG:
    g = W[W.target == t]
    for nm in fm + ["M1[delta]|Ridge", "M1[delta]|RF"]:
        z = pd.DataFrame({"ISO code": g["ISO code"], "ae": g[nm], "nv": g.nv})
        e, lo, hi = cluster_bootstrap(z, "ISO code", ["ae", "nv"], lambda S: 1 - S[..., 0] / S[..., 1], 2000, 0)
        sk.append(dict(target=t, name=nm, skill=float(e), lo=float(lo), hi=float(hi), MAE=g[nm].mean()))
    for nm in fm:
        for m in ("Ridge", "RF"):
            z = pd.DataFrame({"ISO code": g["ISO code"], "d": g[nm] - g[f"M1[delta]|{m}"]})
            e, lo, hi = cluster_bootstrap(z, "ISO code", ["d"], lambda S: S[..., 0] / S[..., 1], 2000, 0)
            ct.append(dict(target=t, A=nm, B=f"M1[delta]|{m}", diff=float(e), lo=float(lo), hi=float(hi), A_better=hi < 0, B_better=lo > 0))
sk, ct = pd.DataFrame(sk), pd.DataFrame(ct); sk.to_csv(os.path.join(OUT, "S5_fm_skill.csv"), index=False); ct.to_csv(os.path.join(OUT, "S5_fm_contrasts.csv"), index=False)
def cell(r):
    s = f"{r.skill:+.2f}\\,[{r.lo:+.2f},{r.hi:+.2f}]".replace("-", "$-$")
    return r"\textbf{" + s + "}" if r.lo > 0 else (s + r"$^{\downarrow}$" if r.hi < 0 else s)
lab = {"chronos2|FM": "Chronos-2 (zero-shot)", "timesfm25|FM": "TimesFM 2.5 (zero-shot)", "TabPFN_M1|FM": "TabPFN, M1", "TabPFN_M4|FM": "TabPFN, M1 + WB (M4)", "M1[delta]|Ridge": "Ridge$[\\Delta]$, M1", "M1[delta]|RF": "Random forest$[\\Delta]$, M1"}
L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Method & Severe wasting & Wasting & Underweight & Stunting \\", r"\midrule"]
for nm in fm + ["M1[delta]|Ridge", "M1[delta]|RF"]:
    L.append(lab.get(nm, nm) + " & " + " & ".join(cell(sk[(sk.target == t) & (sk.name == nm)].iloc[0]) for t in TG) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(OUT, "tab_fm.tex"), "w").write("\n".join(L) + "\n")
print(sk.pivot_table(index="name", columns="target", values="skill").round(3)); print(ct.groupby(["A", "B"]).agg(n=("diff", "size"), A_better=("A_better", "sum"), B_better=("B_better", "sum")))
