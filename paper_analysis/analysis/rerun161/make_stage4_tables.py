"""Build the Stage 4 LaTeX tables from S_contrasts.csv / S_skill.csv (output of run_full_sample.py).
usage: python make_stage4_tables.py <results dir> <out dir>"""
import sys, os
import pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
C = pd.read_csv(os.path.join(R, "S_contrasts.csv"))
C = C[(C.bucket == "All") & (C.metric == "MAE")]
TG = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]; AB = ["SW", "W", "UW", "St"]
CFG = [("C0_matched", "Paper sample", "$\\ge$2002", "301--310"),
       ("C1_fulltrain_matchedtest", "Full history, same test pairs", "all", "301--310"),
       ("C2_full", "Full history, origins 2010--19", "all", "306--323"),
       ("C3_full_wide_origins", "Full history, origins 2004--19", "all", "447--480")]
CMP = [("M4", "M1"), ("M1Y", "M1"), ("M4", "M1Y")]


def f(x):
    return f"{x:+.3f}".replace("-", "$-$")


# ---- main-text count table (single column: keep narrow)
LAB = {"C0_matched": "Paper sample", "C1_fulltrain_matchedtest": "Full, same test pairs",
       "C2_full": "Full, origins 2010--19", "C3_full_wide_origins": "Full, origins 2004--19"}
L = ["\\begin{tabular}{lccc}", "\\toprule",
     "Setting & WB vs M1 & Year vs M1 & WB vs Year \\\\", "\\midrule"]
for cfg, name, tr, npairs in CFG:
    g = C[C.config == cfg]
    cells = []
    for A, B in CMP:
        h = g[(g.A == A) & (g.B == B)]
        assert len(h) == 8, (cfg, A, B, len(h))
        cells.append(f"{int(h.A_better.sum())} / {int(h.B_better.sum())}")
    L.append(f"{LAB[cfg]} & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "tab_full_counts.tex"), "w").write("\n".join(L) + "\n")

# ---- appendix table: per-cell contrasts for the two full-history settings that use the paper's test pairs / wider origins
L = ["\\begin{tabular}{llcccc}", "\\toprule",
     "Model & Target & WB $-$ M1 & Year $-$ M1 & WB $-$ Year \\\\", "\\midrule"]
L[2] = "Model & Target & WB $-$ M1 & Year $-$ M1 & WB $-$ Year \\\\"
L[0] = "\\begin{tabular}{llccc}"
for k, (cfg, name, tr, npairs) in enumerate([CFG[1], CFG[3]]):
    L.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{name} ({npairs} test pairs)}}}} \\\\")
    g = C[C.config == cfg]
    for v, vn in (("Ridge[Δ]", "Ridge$[\\Delta]$"), ("RF[Δ]", "RF$[\\Delta]$")):
        for t, ab in zip(TG, AB):
            cells = []
            for A, B in CMP:
                r = g[(g.model == v) & (g.target == t) & (g.A == A) & (g.B == B)].iloc[0]
                s = f"{f(r['diff'])} [{f(r.lo)}, {f(r.hi)}]"
                if r.lo > 0 or r.hi < 0:
                    s = "\\textbf{" + s + "}"
                cells.append(s)
            L.append(f"{vn} & {ab} & " + " & ".join(cells) + " \\\\")
    if k == 0:
        L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "tab_app_full.tex"), "w").write("\n".join(L) + "\n")
print("ok")
