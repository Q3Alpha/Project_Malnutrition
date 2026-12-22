"""usage: python make_stage6_tables.py <stage6 results dir> <paper results dir>  -> tab_app_ablation.tex, tab_app_region.tex, tab_app_conformal.tex"""
import sys, os
R6, OUT = sys.argv[1:3]
import pandas as pd
TG = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]
def num(x): return f"{x:+.2f}".replace("-", "$-$")
def cell(r, bold=True):
    s = f"{num(r.skill)}\\,[{num(r.lo)},{num(r.hi)}]"
    return "\\textbf{" + s + "}" if (r.lo > 0 and bold) else s
ab = pd.read_csv(os.path.join(R6, "S6_ablation.csv"))
lab = [("M1[delta]", "M1: four indicators and $h$"), ("M1noh[delta]", "Four indicators, no $h$"), ("OwnH[delta]", "Own indicator and $h$"), ("Own[delta]", "Own indicator only"), ("Honly[delta]", "$h$ only")]
L = [r"\begin{tabular}{llcccc}", r"\toprule", r"Inputs & Model & Severe wasting & Wasting & Underweight & Stunting \\", r"\midrule"]
for v, name in lab:
    for m, mn in (("Ridge", "Ridge"), ("RF", "Forest")):
        r = [ab[(ab.target == t) & (ab.name == f"{v}|{m}")].iloc[0] for t in TG]
        L.append((name if m == "Ridge" else "") + f" & {mn} & " + " & ".join(cell(x) for x in r) + r" \\")
L.append(r"\midrule")
for v, name in (("MeanDelta|Const", "Mean change: $y_t+\\bar\\Delta$"), ("MeanRate|Const", "Mean annual rate: $y_t+h\\bar r$")):
    r = [ab[(ab.target == t) & (ab.name == v)].iloc[0] for t in TG]; L.append(name + " & --- & " + " & ".join(cell(x) for x in r) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(OUT, "tab_app_ablation.tex"), "w").write("\n".join(L) + "\n")
rg = pd.read_csv(os.path.join(R6, "S6_scaled_region.csv"))
rows = [("Ridge", "all", "MAE skill", "Ridge, MAE skill, all pairs"), ("Ridge", "all", "log-error skill", "Ridge, log-error skill"), ("RF", "all", "log-error skill", "Forest, log-error skill")]
rows += [("Ridge", g, "MAE skill", f"Ridge MAE skill: {n}") for g, n in (("Africa", "Africa"), ("Asia", "Asia"), ("Latin America and the Caribbean", "Latin America and Caribbean"), ("Europe and Oceania", "Europe and Oceania"))]
L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Score and group & Severe wasting & Wasting & Underweight & Stunting \\", r"\midrule"]
for m, g, mt, name in rows:
    if g == "Africa": L.append(r"\midrule")
    cs = []
    for t in TG:
        x = rg[(rg.target == t) & (rg.model == m) & (rg.group == g) & (rg.metric == mt)]
        if len(x) == 0: cs.append("---"); continue
        r = x.iloc[0]; s = cell(r) if True else ""
        if r.hi < 0: s += r"$^{\downarrow}$"
        cs.append(s)
    L.append(name + " & " + " & ".join(cs) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(OUT, "tab_app_region.tex"), "w").write("\n".join(L) + "\n")
cf = pd.read_csv(os.path.join(R6, "S6_conformal.csv"))
L = [r"\begin{tabular}{lcccc}", r"\toprule", r"80\% interval & All & 1--2 years & 3--5 years & 6+ years \\", r"\midrule"]
for sc, name in (("pooled", "One quantile for all horizons"), ("by horizon", "One quantile per horizon group")):
    cs = []; ws = []
    for h in ("all", "1-2", "3-5", "6+"):
        r = cf[(cf.scheme == sc) & (cf.horizon == h)].iloc[0]; cs.append(f"{r.coverage:.2f}\\,[{r.lo:.2f},{r.hi:.2f}]"); ws.append(f"{r.width:.1f}")
    L.append(name + " (coverage) & " + " & ".join(cs) + r" \\"); L.append("\\quad mean width (pp) & " + " & ".join(ws) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(os.path.join(OUT, "tab_app_conformal.tex"), "w").write("\n".join(L) + "\n")
