"""Native 80% predictive intervals of the main HB model (Task 5 Colab run).
Usage: python3 -I analysis/hb_interval_table.py <project root>   (reads results/task5/T6_*.csv, writes results/tab_app_hb_interval.tex and results/hb_interval_numbers.json)"""
import sys, json, pandas as pd
root = sys.argv[1]
t = pd.read_csv(f"{root}/results/task5/T6_interval_coverage_width.csv")
order = ["Severe Wasting", "Wasting", "Underweight", "Stunting", "All four"]
bk = ["All", "1-2y", "3-5y", "6y+"]
def cell(r, p): return f"{r.coverage80:.2f}\\,[{r.cov_lo:.2f},{r.cov_hi:.2f}]"
L = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r"Indicator & Pairs & All & 1--2 years & 3--5 years & 6+ years & Width (pp) \\", r"\midrule"]
for k in order:
    g = t[t.target == k].set_index("bucket")
    L.append(f"{k} & {int(g.loc['All'].n_pairs)} & " + " & ".join(cell(g.loc[b], 0) for b in bk)
             + f" & {g.loc['All'].width_pp:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{root}/results/tab_app_hb_interval.tex", "w").write("\n".join(L) + "\n")
a = t[(t.target == "All four")].set_index("bucket")
out = {"cov_all": round(a.loc["All"].coverage80, 3), "cov_lo": round(a.loc["All"].cov_lo, 3), "cov_hi": round(a.loc["All"].cov_hi, 3),
       "cov_by_h": [round(a.loc[b].coverage80, 2) for b in bk[1:]], "width_all": round(a.loc["All"].width_pp, 2),
       "cov_mean_only": round(a.loc["All"].coverage_mean_only, 2),
       "cov_stunting": round(t[(t.target == "Stunting") & (t.bucket == "All")].coverage80.iloc[0], 3)}
json.dump(out, open(f"{root}/results/hb_interval_numbers.json", "w"), indent=1)
print(out)
