"""Task 4: is the choice of the headline model (HB-trend, history from 2002, level read-out) robust to having been made after seeing the results?
Usage: python -I analysis/selection_check.py <dir of notebook 10 outputs> <dir of notebook 10b outputs>
Reads hb_preds.csv from both. Writes results/tab_app_selection.tex and results/selection_numbers.json.
Design: choose among the 8 Bayesian variants (trend/drift x all history/from 2002 x level/anchored) using ONLY the test pairs of the
2010 and 2013 origins; evaluate the choice on test pairs of the 2016 and 2019 origins that are NOT among the selection pairs
(a pair can span several origins, so overlapping pairs are removed from the held-out set). One record per pair (errors averaged over origins)."""
import sys, json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
D10, D10B = map(pathlib.Path, sys.argv[1:3])
T = ['Severe Wasting', 'Wasting', 'Underweight', 'Stunting']
EARLY, LATE = ['origin_2010', 'origin_2013'], ['origin_2016', 'origin_2019']
KEY = ['target', 'ISO code', 'Year_t', 'Year_t1']
B, SEED = 2000, 0

def cluster_bootstrap(d, cols, stat_fn, n_boot=B, seed=SEED):   # identical to make_tables_v2.py and the notebooks
    agg = d.groupby('ISO code')[list(cols)].sum(); agg['__n__'] = d.groupby('ISO code').size()
    M = agg.to_numpy(dtype=float)
    est = np.asarray(stat_fn(M.sum(axis=0)), dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(M), size=(n_boot, len(M)))
    boot = np.concatenate([np.asarray(stat_fn(M[idx[s:s + 400]].sum(axis=1)), dtype=float) for s in range(0, n_boot, 400)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return float(est), float(lo), float(hi)

HBV = ['HB-trend (level)', 'HB-drift (level)', 'HB-trend (anchored)', 'HB-drift (anchored)']
A = pd.read_csv(D10 / 'hb_preds.csv'); Bp = pd.read_csv(D10B / 'hb_preds.csv')
A = A[A.variant.isin(HBV + ['Ridge[Δ]', 'RF[Δ]', 'Naive'])].copy(); Bp = Bp[Bp.variant.isin(HBV)].copy()
# Ridge, RF and persistence are identical in the two runs
for m in ['Ridge[Δ]', 'RF[Δ]']:
    a = A[A.variant == m].sort_values(KEY + ['split']); b = pd.read_csv(D10B / 'hb_preds.csv').query('variant == @m').sort_values(KEY + ['split'])
    assert np.allclose(a.y_pred.values, b.y_pred.values), m
A['name'] = np.where(A.variant.isin(HBV), A.variant + ' all', A.variant); Bp['name'] = Bp.variant + ' 2002'
P = pd.concat([A, Bp]); P['ae'] = (P.y_true - P.y_pred).abs()
sh = lambda s: s.replace(' (level)', '').replace(' (anchored)', ' anchored') if s.startswith('HB') else ('persist' if s == 'Naive' else s)
P['name'] = P.name.map(sh)
CAND = sorted(n for n in P.name.unique() if n.startswith('HB')); assert len(CAND) == 8, CAND
REF = ['Ridge[Δ]', 'RF[Δ]']
M = P.pivot_table(index=['target', 'split', 'ISO code', 'Year_t', 'Year_t1'], columns='name', values='ae').reset_index()
assert not M.isna().any().any()
def pairs(splits): return M[M.split.isin(splits)].groupby(KEY, as_index=False)[CAND + REF + ['persist']].mean()
E, L, ALL = pairs(EARLY), pairs(LATE), pairs(EARLY + LATE)
ek = set(map(tuple, E[KEY].values)); H = L[[tuple(r) not in ek for r in L[KEY].values]].copy()   # held-out: late pairs not used for selection
n = lambda g: {t: int((g.target == t).sum()) for t in T}
NUM = {'n_early': n(E), 'n_late_all': n(L), 'n_heldout': n(H), 'n_all': n(ALL)}
assert NUM['n_all'] == {'Severe Wasting': 301, 'Wasting': 310, 'Underweight': 304, 'Stunting': 310}
sk = lambda g, m: 1 - g[m].mean() / g['persist'].mean()
def skills(g):
    S = pd.DataFrame({m: {t: sk(g[g.target == t], m) for t in T} for m in CAND + REF}).loc[T]; S.loc['mean'] = S.mean(); return S
SE, SH, SA = skills(E), skills(H), skills(ALL)
rule = SE.loc['mean', CAND].idxmax()
picks = {}
for t in T:
    p = SE.loc[t, CAND].idxmax(); b = SH.loc[t, CAND].idxmax()
    picks[t] = dict(pick=p, heldout_skill_pick=SH.loc[t, p], best_heldout=b, best_heldout_skill=SH.loc[t, b], regret=SH.loc[t, b] - SH.loc[t, p])
NUM.update(rule_one_variant=rule, picks=picks,
           heldout_mean_rule=SH.loc['mean', rule], heldout_mean_per_indicator=float(np.mean([picks[t]['heldout_skill_pick'] for t in T])),
           heldout_mean_oracle=float(np.mean([picks[t]['best_heldout_skill'] for t in T])),
           heldout_mean_ridge=SH.loc['mean', 'Ridge[Δ]'], heldout_mean_rf=SH.loc['mean', 'RF[Δ]'],
           early=SE.round(4).to_dict(), heldout=SH.round(4).to_dict(), allpairs=SA.round(4).to_dict())
LV = ['HB-trend 2002', 'HB-drift 2002', 'HB-trend all', 'HB-drift all']
C = {}
for v in LV:
    for b in REF:
        for t in T:
            g = H[H.target == t]; z = pd.DataFrame({'ISO code': g['ISO code'], 'd': g[v] - g[b]})
            C[(v, b, t)] = cluster_bootstrap(z, ['d'], lambda S: S[..., 0] / S[..., 1])
NUM['heldout_contrasts'] = {f'{v}|{b}|{t}': [round(x, 4) for x in c] for (v, b, t), c in C.items()}
NUM['heldout_sig_better'] = {f'{v}|{b}': int(sum(C[(v, b, t)][2] < 0 for t in T)) for v in LV for b in REF}
NUM['heldout_sig_worse'] = {f'{v}|{b}': int(sum(C[(v, b, t)][1] > 0 for t in T)) for v in LV for b in REF}
NUM['heldout_all_point_negative'] = bool(all(C[k][0] < 0 for k in C))
# all-history contrasts of the two all-history level variants vs Ridge/RF (all test pairs, as in the notebook 10 CSV) for the main text
c10 = pd.read_csv(D10 / 'hb_contrasts.csv')
NUM['allhist_sig_better_of_8'] = {m: int(((c10.method == m) & c10.vs.isin(REF) & (c10.hi < 0)).sum()) for m in ['HB-trend (level)', 'HB-drift (level)']}
NUM['allhist_sig_worse_of_8'] = {m: int(((c10.method == m) & c10.vs.isin(REF) & (c10.lo > 0)).sum()) for m in ['HB-trend (level)', 'HB-drift (level)']}

# ---------- table
f2 = lambda x: f'{x:+.2f}'
tx = lambda x: f2(x).replace('-', '$-$')
LAB = {'HB-trend 2002': ('HB-trend (main)', 'From 2002'), 'HB-drift 2002': ('HB-drift', 'From 2002'), 'HB-trend all': ('HB-trend', 'All'), 'HB-drift all': ('HB-drift', 'All'),
       'Ridge[Δ]': ('Ridge$[\\Delta]$', 'Latest'), 'RF[Δ]': ('Random forest$[\\Delta]$', 'Latest')}
def panel(S, title, sel=None):
    out = [f'\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\']
    for m in LV + REF:
        nm, h = LAB[m]; lab = '\\textbf{' + nm + '}' if m == sel else nm
        out.append(f'{lab} & {h} & ' + ' & '.join(tx(S.loc[t, m]) for t in T) + f' & {tx(S.loc["mean", m])} \\\\')
    return out
cn = lambda d: f'{min(d.values())}--{max(d.values())}'
cc = lambda e, lo, hi: ('\\textbf{' if hi < 0 else '') + f'{tx(e)}\\,[{tx(lo)},{tx(hi)}]' + ('}' if hi < 0 else '')
tab = ['\\begin{tabular}{llccccc}', '\\toprule', 'Model & History & Severe wasting & Wasting & Underweight & Stunting & Mean \\\\', '\\midrule']
tab += panel(SE, f'A. Selection: MAE skill on the 2010 and 2013 origins ({cn(NUM["n_early"])} pairs per indicator)', sel=rule)
tab += ['\\addlinespace[3pt]'] + panel(SH, f'B. Held out: MAE skill on 2016 and 2019 pairs not used in A ({cn(NUM["n_heldout"])} pairs)', sel=rule)
tab += ['\\addlinespace[3pt]', f'\\multicolumn{{7}}{{l}}{{\\emph{{C. Held out: {LAB[rule][0].replace(" (main)", "")} ({LAB[rule][1].lower()}) minus reference, MAE (pp), 95\\% interval}}}} \\\\']
for b in REF:
    tab.append(f'vs {LAB[b][0]} & & ' + ' & '.join(cc(*C[(rule, b, t)]) for t in T) + ' & \\\\')
tab += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_selection.tex').write_text('\n'.join(tab) + '\n')
json.dump(NUM, open(ROOT / 'results/selection_numbers.json', 'w'), indent=1, ensure_ascii=False, default=float)
print('rule:', rule); print('n:', NUM['n_early'], NUM['n_heldout'])
for nme, S in [('early', SE), ('heldout', SH), ('all pairs', SA)]: print(nme); print(S.round(3).T.to_string())
print(json.dumps({k: NUM[k] for k in ['picks', 'heldout_mean_rule', 'heldout_mean_per_indicator', 'heldout_mean_oracle', 'heldout_mean_ridge', 'heldout_mean_rf', 'heldout_sig_better', 'heldout_sig_worse', 'heldout_all_point_negative', 'allhist_sig_better_of_8', 'allhist_sig_worse_of_8']}, indent=1, default=float))
