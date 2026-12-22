"""Holm-adjusted check of the main-model contrasts. usage: python -I analysis/holm_check.py <nb10b dir>  -> results/holm_check.json
Family: HB-trend (from 2002, level) minus ridge, minus random forest, and minus persistence; MAE, four indicators = 12 paired contrasts.
Same pairs and country-clustered bootstrap as the paper, with 20000 draws (seed 0); two-sided bootstrap p = 2 min(P(d<=0), P(d>=0)) with a +1 correction."""
import sys, json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
D10B = pathlib.Path(sys.argv[1]); T = ['Severe Wasting', 'Wasting', 'Underweight', 'Stunting']; KEY = ['target', 'ISO code', 'Year_t', 'Year_t1']; B = 20000
P = pd.read_csv(D10B / 'hb_preds.csv'); P['ae'] = (P.y_true - P.y_pred).abs()
U = P[P.variant.isin(['HB-trend (level)', 'Ridge[Δ]', 'RF[Δ]', 'Naive'])].groupby(KEY + ['variant'], as_index=False).ae.mean()
W = U.pivot_table(index=KEY, columns='variant', values='ae').reset_index().rename(columns={'HB-trend (level)': 'HB', 'Naive': 'persist'})
rows = []
for ref in ['Ridge[Δ]', 'RF[Δ]', 'persist']:
    for t in T:
        g = W[W.target == t]; z = pd.DataFrame({'c': g['ISO code'], 'd': g.HB - g[ref]})
        agg = z.groupby('c').d.agg(['sum', 'size']); S = agg.to_numpy(dtype=float)
        est = S[:, 0].sum() / S[:, 1].sum()
        idx = np.random.default_rng(0).integers(0, len(S), size=(B, len(S)))
        boot = np.concatenate([S[idx[s:s + 500], 0].sum(axis=1) / S[idx[s:s + 500], 1].sum(axis=1) for s in range(0, B, 500)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = min(1.0, 2 * min((np.sum(boot >= 0) + 1) / (B + 1), (np.sum(boot <= 0) + 1) / (B + 1)))
        rows.append(dict(ref=ref, target=t, d=float(est), lo=float(lo), hi=float(hi), p=float(p)))
R = pd.DataFrame(rows).sort_values('p').reset_index(drop=True); m = len(R)
R['p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * R.p.to_numpy()))
R['sig_raw'] = R.hi < 0; R['sig_holm'] = R.p_holm < 0.05
print(R.round(4).to_string())
out = dict(n=m, all_raw_sig=bool(R.sig_raw.all()), n_holm_sig=int(R.sig_holm.sum()), max_p_holm=float(R.p_holm.max()), rows=R.round(5).to_dict('records'))
json.dump(out, open(ROOT / 'results/holm_check.json', 'w'), indent=1)
print('Holm significant:', out['n_holm_sig'], 'of', m, '| max adjusted p', round(out['max_p_holm'], 4))
