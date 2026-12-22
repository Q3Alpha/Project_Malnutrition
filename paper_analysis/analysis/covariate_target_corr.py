"""Descriptive relation between each national covariate and the target (reviewer request).

For each indicator, on the matched sample of consecutive-survey pairs (t >= 2002), covariates as aligned in the
paper (causal LOCF, at most 5 years), we report Spearman correlations of each covariate at survey t with
  (a) the level at t (y_t),
  (b) the change to the next survey (Delta = y_{t+h} - y_t),
  (c) the part of Delta not explained by y_t and h (OLS residual of Delta on y_t and h; what a covariate must carry
      to improve on the latest-survey model),
  (d) the part of Delta not explained by y_t, h and the calendar year of the latest survey (tests whether the
      association in (c) is a calendar-time proxy, as the paper's full-history check suggests).
Intervals for (c): country-clustered percentile bootstrap, 2000 draws, seed 0 (same scheme as the paper).
This is descriptive: it uses all matched pairs, not the rolling-origin splits, and no multiplicity correction.

Usage: python3 analysis/covariate_target_corr.py <Project_malnutration dir> ; writes results/tab_app_corr_*.tex and results/corr_numbers.json
"""
import sys, json, pathlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

PROJ = pathlib.Path(sys.argv[1]); ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from mal_pipeline import TARGETS, build_pairs, infer_feature_cols, FIES_COLS

df = pd.read_csv(PROJ / 'dataset_files/df_master_02_with_fs.csv').sort_values(['ISO code', 'Year*']).reset_index(drop=True)
wb, fs = infer_feature_cols(df); fs = [c for c in fs if c not in FIES_COLS]
assert (len(wb), len(fs)) == (22, 17), (len(wb), len(fs))
COV = wb + fs
EXPECT = {'Severe Wasting': 575, 'Wasting': 611, 'Underweight': 593, 'Stunting': 608}
B, SEED = 2000, 0

def resid(d, y, h, yr=None):
    X = np.column_stack([np.ones(len(y)), y, h] + ([] if yr is None else [yr])); b, *_ = np.linalg.lstsq(X, d, rcond=None); return d - X @ b

def rho(a, b):
    ra, rb = rankdata(a), rankdata(b); ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))

res, rows = {}, []
for t in TARGETS:
    P = build_pairs(df, t, ext_cols=COV, min_year_t=2002)
    assert len(P) == EXPECT[t], (t, len(P))
    P = P.dropna(subset=[f'{t}_t', 'y_t1', 'horizon']).reset_index(drop=True)
    y0 = P[f'{t}_t'].to_numpy(float); h = P.horizon.to_numpy(float); delta = P.y_t1.to_numpy(float) - y0
    r_delta = resid(delta, y0, h); r_year = resid(delta, y0, h, P.Year_t.to_numpy(float))
    cty = P['ISO code'].to_numpy(); u = np.unique(cty); where = {c: np.where(cty == c)[0] for c in u}
    rng = np.random.default_rng(SEED); draws = [np.concatenate([where[c] for c in rng.choice(u, len(u))]) for _ in range(B)]
    for c in COV:
        x = P[c].to_numpy(float); ok = ~np.isnan(x)
        a = spearmanr(x[ok], y0[ok])[0]; b_ = spearmanr(x[ok], delta[ok])[0]; r = spearmanr(x[ok], r_delta[ok])[0]
        ry = spearmanr(x[ok], r_year[ok])[0]
        bs, bsy = [], []
        for dr in draws:
            s = dr[ok[dr]]
            if len(s) > 30: bs.append(rho(x[s], r_delta[s])); bsy.append(rho(x[s], r_year[s]))
        lo, hi = np.percentile(bs, [2.5, 97.5]); lo2, hi2 = np.percentile(bsy, [2.5, 97.5])
        rows.append(dict(target=t, cov=c, n=int(ok.sum()), rho_level=a, rho_delta=b_, rho_resid=r, lo=lo, hi=hi,
                         sig=bool(lo > 0 or hi < 0), rho_year=ry, lo_y=lo2, hi_y=hi2, sig_y=bool(lo2 > 0 or hi2 < 0)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / 'results/corr_all.csv', index=False)

def nice(c):
    c = c.replace('fs_', 'FAO: ').replace('_', ' ')
    for ch, rp in [('&', '\\&'), ('%', '\\%'), ('$', '\\$'), ('#', '\\#')]: c = c.replace(ch, rp)
    return c
def f(x): return f'{x:+.2f}'.replace('-', '$-$')
L = ['\\begin{tabular}{lccccc}', '\\toprule',
     'Indicator & with $y_t$ & with $\\Delta$ & with residual $\\Delta$ (a) & with residual $\\Delta$ (b) & largest $|\\rho|$ in (b) \\\\', '\\midrule']
summ = {}
for t in TARGETS:
    g = R[R.target == t]; k = g.rho_year.abs().idxmax()
    summ[t] = dict(med_level=float(g.rho_level.abs().median()), med_delta=float(g.rho_delta.abs().median()),
                   med_res=float(g.rho_resid.abs().median()), nsig=int(g.sig.sum()),
                   med_res_y=float(g.rho_year.abs().median()), nsig_y=int(g.sig_y.sum()),
                   max_res_y=float(g.loc[k, 'rho_year']), max_cov_y=g.loc[k, 'cov'], ncov=len(g),
                   n_min=int(g.n.min()), n_max=int(g.n.max()))
    s_ = summ[t]
    L.append(f"{t.replace('Severe Wasting','Severe wasting')} & {s_['med_level']:.2f} & {s_['med_delta']:.2f} & "
             f"{s_['med_res']:.2f} ({s_['nsig']}) & {s_['med_res_y']:.2f} ({s_['nsig_y']}) & {f(s_['max_res_y'])} ({nice(s_['max_cov_y'])}) \\\\")
L += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_corr_summary.tex').write_text('\n'.join(L) + '\n')

T3 = ['\\begin{tabular}{llcccc}', '\\toprule', 'Indicator & Covariate & $\\rho$ with $y_t$ & $\\rho$ with residual $\\Delta$ (a) & $\\rho$ with residual $\\Delta$ (b) [95\\% CI] & $n$ \\\\', '\\midrule']
for i, t in enumerate(TARGETS):
    g = R[R.target == t].reindex(R[R.target == t].rho_year.abs().sort_values(ascending=False).index).head(3)
    if i: T3.append('\\addlinespace[2pt]')
    for j, (_, r) in enumerate(g.iterrows()):
        T3.append(f"{t.replace('Severe Wasting','Severe wasting') if j == 0 else ''} & {nice(r['cov'])} & {f(r.rho_level)} & {f(r.rho_resid)} & {f(r.rho_year)} [{f(r.lo_y)}, {f(r.hi_y)}] & {r.n} \\\\")
T3 += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_corr_top.tex').write_text('\n'.join(T3) + '\n')
(ROOT / 'results/corr_numbers.json').write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
