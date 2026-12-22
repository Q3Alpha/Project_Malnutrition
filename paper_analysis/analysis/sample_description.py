"""Appendix descriptives: (1) the 39 covariates (availability and age of the carried-forward value), (2) the gap h of the test pairs against all pairs.
usage: python -I analysis/sample_description.py <project root (mal_pipeline.py, dataset_files/)> <nb10b dir (hb_preds.csv)>
Writes results/tab_app_covlist.tex, results/tab_app_gaps.tex and results/sample_description.json."""
import sys, json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJ, D10B = map(pathlib.Path, sys.argv[1:3])
sys.path.insert(0, str(PROJ))
from mal_pipeline import TARGETS, build_pairs, infer_feature_cols
df = pd.read_csv(PROJ / 'dataset_files/df_master_02_with_fs.csv').sort_values(['ISO code', 'Year*']).reset_index(drop=True)
wb, fs = infer_feature_cols(df)
FIES = ['fs_modsev_fi', 'fs_severe_fi']            # food-insecurity scales start in 2014 and are not used (as in covariate_target_corr.py)
fs = [c for c in fs if c not in FIES]
assert (len(wb), len(fs)) == (22, 17)
KEY = ['target', 'ISO code', 'Year_t', 'Year_t1']
# ---------- (1) covariates on the matched pairs of the four indicators (Year_t >= 2002), pooled
P = pd.concat([build_pairs(df, t, ext_cols=wb + fs, min_year_t=2002).assign(target=t) for t in TARGETS], ignore_index=True)
FAO = {'anemia_women': 'Anaemia among women of reproductive age (\\%)', 'animal_protein': 'Supply of protein of animal origin (g/cap/day)', 'basic_sanitation': 'Population using at least basic sanitation (\\%)',
       'basic_water': 'Population using at least basic drinking water (\\%)', 'cereal_import_dep': 'Cereal import dependency ratio (\\%)', 'cereal_share': 'Dietary energy from cereals, roots and tubers (\\%)',
       'energy_adequacy': 'Dietary energy supply adequacy (\\%)', 'excl_breastfeeding': 'Exclusive breastfeeding, infants 0--5 months (\\%)', 'fat_supply': 'Fat supply (g/cap/day)',
       'food_imports_share': 'Food imports in merchandise exports (\\%)', 'irrigation': 'Arable land equipped for irrigation (\\%)', 'low_birthweight': 'Low birthweight (\\%)',
       'pou': 'Prevalence of undernourishment (\\%)', 'protein_supply': 'Protein supply (g/cap/day)', 'safe_sanitation': 'Population using safely managed sanitation (\\%)',
       'safe_water': 'Population using safely managed drinking water (\\%)', 'supply_variability': 'Per capita food supply variability (kcal/cap/day)'}
rows = []
for src, cols in (('WB', wb), ('FAO', fs)):
    for c in cols:
        v = P[c]; a = P[f'{c}_age']
        rows.append(dict(src=src, name=c if src == 'WB' else FAO[c[3:]], code=c, avail=float(v.notna().mean()), same_year=float((a == 0).mean()),
                         med_age=float(a.dropna().median()), p90_age=float(a.dropna().quantile(0.9)), first_year=int(df.loc[df[c].notna(), 'Year*'].min())))
CV = pd.DataFrame(rows)
esc = lambda s: s.replace('\\%', '%').replace('%', '\\%').replace('$', '\\$').replace('&', '\\&')
L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Indicator & Source & Value available (\\%) & Observed in the survey year (\\%) & Median age (y) & 90th percentile age (y) \\\\', '\\midrule']
for src in ('WB', 'FAO'):
    for _, r in CV[CV.src == src].iterrows():
        L.append(f'{esc(r["name"])} & {src} & {100 * r.avail:.0f} & {100 * r.same_year:.0f} & {r.med_age:.0f} & {r.p90_age:.0f} \\\\')
    if src == 'WB': L.append('\\addlinespace[2pt]')
L += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_covlist.tex').write_text('\n'.join(L) + '\n')
# ---------- (2) gaps of the test pairs against all pairs
H = pd.read_csv(D10B / 'hb_preds.csv')
T = H.drop_duplicates(KEY)[KEY + ['horizon']]                                   # one record per test pair
allp = pd.concat([build_pairs(df, t, min_year_t=2002).assign(target=t) for t in TARGETS], ignore_index=True)
late = allp[allp.Year_t1 >= 2010]                                               # pairs whose next survey could fall in a test window
def stats(g):
    h = g.horizon.astype(float); return dict(n=int(len(g)), mean=float(h.mean()), median=float(h.median()), share6=float((h >= 6).mean()))
GAP = {}
for t in TARGETS:
    GAP[t] = dict(all=stats(allp[allp.target == t]), late=stats(late[late.target == t]), test=stats(T[T.target == t]))
GAP['All four'] = dict(all=stats(allp), late=stats(late), test=stats(T))
L = ['\\begin{tabular}{lccccccccc}', '\\toprule', ' & \\multicolumn{3}{c}{All consecutive pairs, $t\\ge2002$} & \\multicolumn{3}{c}{Next survey in 2010 or later} & \\multicolumn{3}{c}{Test pairs} \\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}', ' & $n$ & Mean gap & $\\ge$6 y (\\%) & $n$ & Mean gap & $\\ge$6 y (\\%) & $n$ & Mean gap & $\\ge$6 y (\\%) \\\\', '\\midrule']
for k, nm in zip(TARGETS + ['All four'], ['Severe wasting', 'Wasting', 'Underweight', 'Stunting', 'All four']):
    cells = []
    for grp in ('all', 'late', 'test'):
        s = GAP[k][grp]; cells += [str(s['n']), f"{s['mean']:.1f}", f"{100 * s['share6']:.0f}"]
    L.append(f'{nm} & ' + ' & '.join(cells) + ' \\\\')
    if k == 'Stunting': L.append('\\addlinespace[2pt]')
L += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_gaps.tex').write_text('\n'.join(L) + '\n')
json.dump(dict(covariates=CV.round(4).to_dict('records'), gaps=GAP), open(ROOT / 'results/sample_description.json', 'w'), indent=1, ensure_ascii=False)
print(pd.DataFrame({k: {g: f"{v['mean']:.2f}/{100*v['share6']:.0f}%/n{v['n']}" for g, v in d.items()} for k, d in GAP.items()}).T.to_string())
print(CV[['name', 'avail', 'same_year', 'med_age', 'p90_age', 'first_year']].round(2).to_string())
