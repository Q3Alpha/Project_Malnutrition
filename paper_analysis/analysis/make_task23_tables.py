"""Appendix tables from the Task 2 (history-aware Ridge/forest) and Task 3 (pooling variants) Colab runs.
Usage: python3 -I analysis/make_task23_tables.py <project root>   (reads results/task2/*.csv, results/task3/*.csv;
writes results/tab_app_history.tex and results/tab_app_pooling.tex and results/task23_numbers.json)"""
import sys, re, json, pandas as pd
R = sys.argv[1]; T = ['Severe Wasting', 'Wasting', 'Underweight', 'Stunting']
def tex(x): return f'{x:+.2f}'.replace('-', '$-$')
def cell(e, lo, hi):
    s = f'{tex(e)}\\,[{tex(lo)},{tex(hi)}]'
    return '\\textbf{' + s + '}' if lo > 0 else (s + '$^{\\downarrow}$' if hi < 0 else s)
def dcell(e, lo, hi):   # MAE difference: bold when the whole interval is below zero (first-named model better)
    s = f'{tex(e)}\\,[{tex(lo)},{tex(hi)}]'
    return '\\textbf{' + s + '}' if hi < 0 else (s + '$^{\\dagger}$' if lo > 0 else s)
out = {}
# ---- history-aware baselines
s = pd.read_csv(f'{R}/results/task2/T1_hist_skill.csv'); s = s[s.bucket == 'All']
c = pd.read_csv(f'{R}/results/task3/HB_nb10b_vs_task2_models.csv').set_index('model')
LAB = {'M1': 'latest survey (M1)', 'M1+SR': 'M1 + sub-region', 'H1': 'M1 + history features', 'H2': 'M1 + history + sub-region'}
L = ['\\begin{tabular}{llcccc}', '\\toprule', 'Model & Inputs & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule',
     '\\multicolumn{6}{l}{\\emph{MAE skill relative to persistence}} \\\\']
sig = 0; n = 0
for m in ['Ridge[Δ]', 'RF[Δ]']:
    for k in ['M1', 'M1+SR', 'H1', 'H2']:
        key = f'{k}|{m}'
        cells = []
        for t in T:
            r = s[(s.method == key) & (s.target == t)].iloc[0]; cells.append(cell(r.skill_MAE, r.lo, r.hi)); out[f'skill|{key}|{t}'] = round(r.skill_MAE, 6)
        L.append(f"{'Ridge$[\\Delta]$' if m.startswith('Ridge') else 'Random forest$[\\Delta]$'} & {LAB[k]} & " + ' & '.join(cells) + ' \\\\')
L.append('\\addlinespace[2pt]'); L.append('\\multicolumn{6}{l}{\\emph{Main model (HB-trend, from 2002) minus the model: MAE difference (pp)}} \\\\')
for m in ['Ridge[Δ]', 'RF[Δ]']:
    for k in ['M1', 'M1+SR', 'H1', 'H2']:
        key = f'{k}|{m}'; cells = []
        for t in T:
            mm = re.match(r'([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]', c.loc[key, t]); e, lo, hi = map(float, mm.groups())
            cells.append(dcell(e, lo, hi)); n += 1; sig += hi < 0; out[f'hbminus|{key}|{t}'] = e
        L.append(f"{'Ridge$[\\Delta]$' if m.startswith('Ridge') else 'Random forest$[\\Delta]$'} & {LAB[k]} & " + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{R}/results/tab_app_history.tex', 'w').write('\n'.join(L) + '\n'); out['hb_sig'] = [int(sig), n]
# ---- pooling variants
v = pd.read_csv(f'{R}/results/task3/T1_hb_variants_skill.csv'); v = v[v.bucket == 'All']
d = pd.read_csv(f'{R}/results/task3/T2_hb_variant_contrasts_vs_full.csv'); d = d[d.bucket == 'All']
NAME = {'full': 'Main model (country, sub-region and global levels)', 'global_pool': 'No sub-region level (countries pooled to the global mean)',
        'no_pool': 'No pooling (independent country priors)', 'intercept_only': 'No country trends ($\\beta_c=0$)',
        'gaussian': 'Gaussian instead of Student-$t$ noise', 'prior_wide': 'All prior scales doubled'}
L = ['\\begin{tabular}{lcccc}', '\\toprule', 'Variant & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule',
     '\\multicolumn{5}{l}{\\emph{MAE skill relative to persistence}} \\\\']
for k in NAME:
    L.append(NAME[k] + ' & ' + ' & '.join(cell(*v[(v.variant == k) & (v.target == t)].iloc[0][['skill_MAE', 'lo', 'hi']].astype(float)) for t in T) + ' \\\\')
    for t in T: out[f'pool_skill|{k}|{t}'] = round(float(v[(v.variant == k) & (v.target == t)].skill_MAE.iloc[0]), 6)
L += ['\\addlinespace[2pt]', '\\multicolumn{5}{l}{\\emph{Variant minus main model: MAE difference (pp; positive = variant worse)}} \\\\']
for k in list(NAME)[1:]:
    cells = []
    for t in T:
        r = d[(d.variant_minus_full == k) & (d.target == t)].iloc[0]; e, lo, hi = float(r.dMAE), float(r.lo), float(r.hi)
        s_ = f'{e:+.2f}\\,[{lo:+.2f},{hi:+.2f}]'.replace('-', '$-$'); cells.append(s_ + ('$^{\\dagger}$' if lo > 0 else ''))
        out[f'pool_diff|{k}|{t}'] = [round(e, 4), round(lo, 4), round(hi, 4)]
    L.append(NAME[k] + ' & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{R}/results/tab_app_pooling.tex', 'w').write('\n'.join(L) + '\n')
json.dump(out, open(f'{R}/results/task23_numbers.json', 'w'), indent=1)
print('history: main model lower MAE in', sig, 'of', n, 'contrasts')
