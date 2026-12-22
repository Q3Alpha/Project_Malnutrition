"""usage: python make_year_table.py <results dir with S5_year_contrasts.csv> <out dir> -> tab_app_year.tex"""
import sys, os, pandas as pd
res, out = sys.argv[1:3]
Y = pd.read_csv(os.path.join(res, "S5_year_contrasts.csv"))
rows = [("M1+Year vs M1", "M1Y[delta]", "M1[delta]"), ("5 levels vs M1+Year", "L5[delta]", "M1Y[delta]"),
        ("5 levels + Year vs M1+Year", "L5Y[delta]", "M1Y[delta]"), ("5 levels + Year vs 5 levels", "L5Y[delta]", "L5[delta]")]
L = [r"\begin{tabular}{lccc}", r"\toprule", r"Contrast & Matched & Full, paper's & Full, all \\", r"\midrule"]
for lab, a, b in rows:
    cells = []
    for cfg in ("matched", "full_matchedtest", "full"):
        g = Y[(Y.config == cfg) & (Y.A == a) & (Y.B == b)]; assert len(g) == 8
        cells.append(f"{int(g.A_better.sum())} / {int(g.B_better.sum())}")
    L.append(f"{lab} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_app_year.tex"), "w").write("\n".join(L) + "\n")
