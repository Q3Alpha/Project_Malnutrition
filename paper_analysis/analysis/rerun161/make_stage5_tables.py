"""usage: python make_stage5_tables.py <results dir> <paper results dir> -> tab_redesign.tex, tab_baselines.tex; prints numbers quoted in the text"""
import sys, os
res, out = sys.argv[1], sys.argv[2]
import numpy as np, pandas as pd
C = pd.read_csv(os.path.join(res, "S5_contrasts.csv")); S = pd.read_csv(os.path.join(res, "S5_skill.csv"))
Y = pd.read_csv(os.path.join(res, "S5_year_contrasts.csv"))
Ca = C[C.bucket == "All"]; Sa = S[S.bucket == "All"]
T = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]
def cnt(cfg, A):
    g = Ca[(Ca.config == cfg) & (Ca.A.str.split("|").str[0] == A) & (Ca.B.str.split("|").str[0] == "M1[delta]")]
    assert len(g) == 8, (cfg, A, len(g)); return int(g.A_better.sum()), int(g.B_better.sum())
rows = [("22 WB levels (M4)", "M4"), ("22 WB trends", "M1T22"), ("22 levels + trends", "M4T22"), ("5 levels (L5)", "L5"), ("5 levels + 5 trends", "L5T5"), ("L5 + trends + $h$ interactions", "L5T5hx")]
L = [r"\begin{tabular}{lcccc}", r"\toprule", r" & \multicolumn{2}{c}{Matched training} & \multicolumn{2}{c}{Full-history training} \\", r"Added to M1 & Target: $\Delta$ & Target: rate & Target: $\Delta$ & Target: rate \\", r"\midrule"]
tot = {"matched": [0, 0, 0], "full_matchedtest": [0, 0, 0]}
for lab, k in rows:
    cells = []
    for cfg in ("matched", "full_matchedtest"):
        for md in ("delta", "rate"):
            a, b = cnt(cfg, f"{k}[{md}]"); cells.append(f"{a} / {b}"); tot[cfg][0] += a; tot[cfg][1] += b; tot[cfg][2] += 8
    L.append(f"{lab} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} \\\\")
L += [r"\midrule", f"All 12 variants (96 contrasts) & \\multicolumn{{2}}{{c}}{{{tot['matched'][0]} / {tot['matched'][1]}}} & \\multicolumn{{2}}{{c}}{{{tot['full_matchedtest'][0]} / {tot['full_matchedtest'][1]}}} \\\\"]
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_redesign.tex"), "w").write("\n".join(L) + "\n")
print("redesign totals", tot)
# other variants vs M1[delta]
for cfg in ("matched", "full_matchedtest", "full"):
    print(cfg, {k: cnt(cfg, k) for k in ("M1noh[delta]", "M1hx[delta]", "M1[rate]", "M4[delta]", "L5[delta]")})
    g = Ca[(Ca.config == cfg) & Ca.A.str.contains("T22|L5|M4") & Ca.B.str.startswith("M1[delta]")]
    print("  all cov contrasts", len(g), int(g.A_better.sum()), int(g.B_better.sum()), "| delta form", int(g[g.A.str.contains("delta")].A_better.sum()), int(g[g.A.str.contains("delta")].B_better.sum()), "| rate form", int(g[~g.A.str.contains("delta")].A_better.sum()), int(g[~g.A.str.contains("delta")].B_better.sum()), "| min hi", g.hi.min().round(3))
# baselines table (matched sample)
def cell(r):
    s = f"{r.skill:+.2f}\\,[{r.skill_lo:+.2f},{r.skill_hi:+.2f}]".replace("-", "$-$")
    if r.skill_lo > 0: s = r"\textbf{" + s + "}"
    elif r.skill_hi < 0: s += r"$^{\downarrow}$"
    return s
sm = Sa[Sa.config == "matched"]
mae0 = {t: float(sm[(sm.target == t) & (sm.name == "Naive|Naive")].MAE.iloc[0]) for t in T}
L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Method & Severe wasting & Wasting & Underweight & Stunting \\", r"\midrule",
     "Persistence MAE (pp) & " + " & ".join(f"{mae0[t]:.2f}" for t in T) + r" \\", r"\midrule"]
for lab, nm in (("Last-two-surveys extrapolation", "LastTwo|LT"), ("Damped trend (last two surveys)", "Damped|DT"), ("Ridge$[\\Delta]$, M1", "M1[delta]|Ridge"), ("Ridge$[\\Delta]$, M1 without $h$", "M1noh[delta]|Ridge"),
                ("Random forest$[\\Delta]$, M1", "M1[delta]|RF"), ("Random forest$[\\Delta]$, M1 without $h$", "M1noh[delta]|RF")):
    L.append(lab + " & " + " & ".join(cell(sm[(sm.target == t) & (sm.name == nm)].iloc[0]) for t in T) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_baselines.tex"), "w").write("\n".join(L) + "\n")
# numbers for the text
b = sm
for nm in ("LastTwo|LT", "Damped|DT"):
    print(nm, [round(float(b[(b.target == t) & (b.name == nm)].skill.iloc[0]), 3) for t in T])
g = Ca[(Ca.config == "matched") & (Ca.A.str.startswith("M1[delta]")) & Ca.B.isin(["LastTwo|LT", "Damped|DT"])]
print("M1 vs last-two/damped: n", len(g), "M1 better", int(g.A_better.sum()))
# h ablation: share of >=3y gain retained (pooled over targets and both models)
bk = S[(S.config == "matched") & S.bucket.isin(["3-5y", "6y+"]) & S.name.isin(["M1[delta]|Ridge", "M1noh[delta]|Ridge", "M1[delta]|RF", "M1noh[delta]|RF"])]
p = bk.pivot_table(index=["target", "bucket"], columns="name", values="skill")
for m in ("Ridge", "RF"):
    print(m, "mean skill >=3y: with h", p[f"M1[delta]|{m}"].mean().round(3), "without h", p[f"M1noh[delta]|{m}"].mean().round(3), "share", (p[f"M1noh[delta]|{m}"].mean() / p[f"M1[delta]|{m}"].mean()).round(2))
ab = S[(S.config == "matched") & (S.bucket == "All") & S.name.isin(["M1[delta]|Ridge", "M1noh[delta]|Ridge", "M1[delta]|RF", "M1noh[delta]|RF"])].pivot_table(index="target", columns="name", values="skill")
print(ab.round(3)); print("noh sig better than persistence:", int(S[(S.config=="matched")&(S.bucket=="All")&S.name.isin(["M1noh[delta]|Ridge","M1noh[delta]|RF"])&(S.skill_lo>0)].shape[0]), "of 8")
nh = Ca[(Ca.config == "matched") & Ca.A.str.startswith("M1noh")]; print("noh vs M1 diff pp range", nh["diff"].min().round(3), nh["diff"].max().round(3), "hi max", nh.hi.max().round(3), "lo min", nh.lo.min().round(3))
# year diagnostics (matched / full-train matched test / full)
for cfg in ("matched", "full_matchedtest", "full"):
    for a, bb in (("M1Y[delta]", "M1[delta]"), ("L5[delta]", "M1Y[delta]"), ("L5Y[delta]", "M1Y[delta]")):
        g = Y[(Y.config == cfg) & (Y.A == a) & (Y.B == bb)]; print(cfg, a, "vs", bb, len(g), int(g.A_better.sum()), int(g.B_better.sum()))
