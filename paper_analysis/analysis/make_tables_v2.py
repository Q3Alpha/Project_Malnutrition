"""Build the LaTeX tables of the revised paper from the saved result files of notebooks 10, 10b and 11.

Usage:  python3 analysis/make_tables_v2.py <nb10_dir> <nb10b_dir> <nb11_dir> <task8_dir>
(task8_dir = unzipped task8_grud_2002_results.zip: GRU-D trained on surveys from 2002 on only.)
Each dir is an unzipped results zip (hb_*.csv or gru_*.csv). Writes results/tab_*_v2-family files and
results/numbers_v2.json (every number printed in the new tables, for verify_numbers_v2.py).
The bootstrap below is a copy of cluster_bootstrap in the notebooks (2000 draws, seed 0), so contrasts
computed here from the prediction files use the same resamples as the notebooks.
results/kalman_full_pair_ae.csv holds the per-pair absolute error of the Kalman filter tuned on all training pairs
(from the consolidation notebook's common_pairs_wide.csv, column ae__KF_full); it is used for the HB-trend (2002) minus Kalman contrast.
results/country_region.csv gives each country's UN region group for the regional skill rows of results/tab_app_region.tex.
"""
import sys, json, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
D10, D10B, D11, D11B = map(pathlib.Path, sys.argv[1:5])
T = ['Severe Wasting', 'Wasting', 'Underweight', 'Stunting']
KEY = ['target', 'ISO code', 'Year_t', 'Year_t1']
B, SEED = 2000, 0

def cluster_bootstrap(d, cols, stat_fn, n_boot=B, seed=SEED):   # identical to the notebooks
    agg = d.groupby('ISO code')[list(cols)].sum(); agg['__n__'] = d.groupby('ISO code').size()
    M = agg.to_numpy(dtype=float)
    est = np.asarray(stat_fn(M.sum(axis=0)), dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(M), size=(n_boot, len(M)))
    boot = np.concatenate([np.asarray(stat_fn(M[idx[s:s + 400]].sum(axis=1)), dtype=float) for s in range(0, n_boot, 400)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return float(est), float(lo), float(hi)

def wide(pred_csv, tag=''):
    P = pd.read_csv(pred_csv); P['ae'] = (P.y_true - P.y_pred).abs()
    U = P.groupby(KEY + ['variant'], as_index=False).agg(ae=('ae', 'mean'), y_true=('y_true', 'first'), y_naive=('y_naive', 'first'))
    W = U.pivot_table(index=KEY + ['y_true', 'y_naive'], columns='variant', values='ae').reset_index()
    W['nv'] = (W.y_true - W.y_naive).abs()
    return W.rename(columns={c: c + tag for c in W.columns if c.startswith('HB') or c.startswith('GRU')})

def contrast(g, a, b):
    z = pd.DataFrame({'ISO code': g['ISO code'], 'd': g[a] - g[b]})
    return cluster_bootstrap(z, ['d'], lambda S: S[..., 0] / S[..., 1])

# ---------- skill tables from the notebooks' own CSVs
s10, s10b, s11, s11b = (pd.read_csv(d / f) for d, f in [(D10, 'hb_skill.csv'), (D10B, 'hb_skill.csv'), (D11, 'gru_skill.csv'), (D11B, 'gru_skill.csv')])
def sk(S, m, t):
    r = S[(S.method == m) & (S.target == t)]; assert len(r) == 1, (m, t)
    return r.iloc[0][['skill', 'lo', 'hi']].astype(float).tolist()

ROWS = {  # label -> (source frame, method name)
    'Sub-regional drift': (s10, 'Drift'), 'Kalman filter': (s10, 'Kalman'),
    'Ridge': (s10, 'Ridge[Δ]'), 'RF': (s10, 'RF[Δ]'),
    'GRU-D consecutive': (s11, 'GRU-D (consecutive)'), 'GRU-D all later': (s11, 'GRU-D (all later)'),
    'GRU-D consecutive 2002': (s11b, 'GRU-D (consecutive)'), 'GRU-D all later 2002': (s11b, 'GRU-D (all later)'),
    'HB-trend all level': (s10, 'HB-trend (level)'), 'HB-drift all level': (s10, 'HB-drift (level)'),
    'HB-trend 2002 level': (s10b, 'HB-trend (level)'), 'HB-drift 2002 level': (s10b, 'HB-drift (level)'),
    'HB-trend all anchored': (s10, 'HB-trend (anchored)'), 'HB-drift all anchored': (s10, 'HB-drift (anchored)'),
    'HB-trend 2002 anchored': (s10b, 'HB-trend (anchored)'), 'HB-drift 2002 anchored': (s10b, 'HB-drift (anchored)'),
}
NUM = {k: {t: sk(S, m, t) for t in T} for k, (S, m) in ROWS.items()}
# shared baselines must agree across the three runs
for m in ['Drift', 'Ridge[Δ]', 'RF[Δ]']:
    for t in T:
        a, b, c, d_ = sk(s10, m, t), sk(s10b, m, t), sk(s11, m, t), sk(s11b, m, t)
        assert np.allclose(a, b) and np.allclose(a, c) and np.allclose(a, d_), (m, t, a, b, c, d_)

def f2(x):
    return f'{x:+.2f}'   # keeps the sign of values that round to 0.00, so a bound like -0.002 shows as -0.00
def tex(x): return f2(x).replace('-', '$-$')
def cell(v, bold_sig=True):
    e, lo, hi = v
    s = f'{tex(e)}\\,[{tex(lo)},{tex(hi)}]'
    if lo > 0 and bold_sig: return '\\textbf{' + s + '}'
    if hi < 0: return s + '$^{\\downarrow}$'
    return s

# persistence MAE (same in every run)
pm = {}
W10 = wide(D10 / 'hb_preds.csv'); W10b = wide(D10B / 'hb_preds.csv'); W11 = wide(D11 / 'gru_preds.csv'); W11B = wide(D11B / 'gru_preds.csv')
for t in T:
    pm[t] = W10[W10.target == t].nv.mean()
    assert abs(pm[t] - W11[W11.target == t].nv.mean()) < 1e-9 and abs(pm[t] - W11B[W11B.target == t].nv.mean()) < 1e-9 and abs(pm[t] - W10b[W10b.target == t].nv.mean()) < 1e-9
NPAIRS = {t: int((W10.target == t).sum()) for t in T}
assert NPAIRS == {'Severe Wasting': 301, 'Wasting': 310, 'Underweight': 304, 'Stunting': 310}, NPAIRS

def row(label, hist, key, bold_label=False):
    lab = '\\textbf{' + label + '}' if bold_label else label
    return f'{lab} & {hist} & ' + ' & '.join(cell(NUM[key][t]) for t in T) + ' \\\\'

main = ['\\begin{tabular}{llcccc}', '\\toprule',
        'Method & History & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule',
        'Persistence MAE (pp) & -- & ' + ' & '.join(f'{pm[t]:.2f}' for t in T) + ' \\\\', '\\midrule',
        '\\multicolumn{6}{l}{\\emph{Baselines}} \\\\',
        row('Sub-regional drift', 'Latest', 'Sub-regional drift'),
        row('Kalman filter', 'All', 'Kalman filter'),
        '\\addlinespace[2pt]', '\\multicolumn{6}{l}{\\emph{Machine learning on the latest survey}} \\\\',
        row('Ridge$[\\Delta]$', 'Latest', 'Ridge'), row('Random forest$[\\Delta]$', 'Latest', 'RF'),
        '\\addlinespace[2pt]', '\\multicolumn{6}{l}{\\emph{Neural model for irregular series}} \\\\',
        row('GRU-D, consecutive pairs', 'All', 'GRU-D consecutive'),
        row('GRU-D, all later surveys', 'All', 'GRU-D all later'),
        row('GRU-D, consecutive pairs', 'From 2002', 'GRU-D consecutive 2002'),
        row('GRU-D, all later surveys', 'From 2002', 'GRU-D all later 2002'),
        '\\addlinespace[2pt]', '\\multicolumn{6}{l}{\\emph{Bayesian hierarchical model (level read-out)}} \\\\',
        row('HB-drift', 'All', 'HB-drift all level'),
        row('HB-trend (main model)', 'From 2002', 'HB-trend 2002 level', bold_label=True),
        '\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_main_v2.tex').write_text('\n'.join(main) + '\n')

var = ['\\begin{tabular}{lllcccc}', '\\toprule',
       'Variant & History & Read-out & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule']
for v in ['trend', 'drift']:
    for h, hl in [('all', 'All'), ('2002', 'From 2002')]:
        for ro in ['level', 'anchored']:
            name = f'HB-{v}' + (' (main)' if (v, h, ro) == ('trend', '2002', 'level') else '')
            var.append(f'{name} & {hl} & {ro} & ' + ' & '.join(cell(NUM[f"HB-{v} {h} {ro}"][t]) for t in T) + ' \\\\')
    if v == 'trend': var.append('\\addlinespace[2pt]')
var += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_hb_variants.tex').write_text('\n'.join(var) + '\n')

# ---------- paired contrasts: from the notebooks' CSVs, plus HB vs GRU-D computed here
c10, c10b, c11, c11b = (pd.read_csv(d / f) for d, f in [(D10, 'hb_contrasts.csv'), (D10B, 'hb_contrasts.csv'), (D11, 'gru_contrasts.csv'), (D11B, 'gru_contrasts.csv')])
def ct(C, m, vs, t):
    r = C[(C.method == m) & (C.vs == vs) & (C.target == t)]; assert len(r) == 1, (m, vs, t)
    return r.iloc[0][['dMAE', 'lo', 'hi']].astype(float).tolist()

# HB (2002 and all) vs GRU-D: merge pair-level errors; check the merge reproduces a contrast already in the CSVs
KF = pd.read_csv(ROOT / 'results/kalman_full_pair_ae.csv').rename(columns={'ae_Kalman': 'Kalman'})
M = W10b.merge(W11[KEY + ['GRU-D (consecutive)', 'GRU-D (all later)']], on=KEY, how='inner') \
        .merge(W11B[KEY + ['GRU-D (consecutive)', 'GRU-D (all later)']].rename(columns=lambda c: c + ' 2002' if c.startswith('GRU') else c), on=KEY, how='inner') \
        .merge(KF, on=KEY, how='inner') \
        .merge(W10[KEY + ['HB-drift (level)']].rename(columns={'HB-drift (level)': 'HB-drift all (level)'}), on=KEY, how='inner')
assert {t: int((M.target == t).sum()) for t in T} == NPAIRS
for t in T:
    g = M[M.target == t]
    assert np.allclose(contrast(g, 'HB-trend (level)', 'Ridge[Δ]'), ct(c10b, 'HB-trend (level)', 'Ridge[Δ]', t)), t
    # the Kalman file reproduces the notebook's own contrast of HB-drift (all history) against the Kalman filter
    assert np.allclose(contrast(g, 'HB-drift all (level)', 'Kalman'), ct(c10, 'HB-drift (level)', 'Kalman', t)), t

CON = {}
for t in T:
    g = M[M.target == t]
    CON[('HB-trend 2002', 'Ridge', t)] = ct(c10b, 'HB-trend (level)', 'Ridge[Δ]', t)
    CON[('HB-trend 2002', 'RF', t)] = ct(c10b, 'HB-trend (level)', 'RF[Δ]', t)
    CON[('HB-trend 2002', 'Kalman', t)] = contrast(g, 'HB-trend (level)', 'Kalman')
    CON[('HB-trend 2002', 'GRU-D consecutive', t)] = contrast(g, 'HB-trend (level)', 'GRU-D (consecutive)')
    CON[('HB-trend 2002', 'GRU-D all later', t)] = contrast(g, 'HB-trend (level)', 'GRU-D (all later)')
    CON[('HB-trend 2002', 'GRU-D consecutive 2002', t)] = contrast(g, 'HB-trend (level)', 'GRU-D (consecutive) 2002')
    CON[('HB-trend 2002', 'GRU-D all later 2002', t)] = contrast(g, 'HB-trend (level)', 'GRU-D (all later) 2002')
    CON[('GRU-D consecutive 2002', 'GRU-D consecutive', t)] = contrast(g, 'GRU-D (consecutive) 2002', 'GRU-D (consecutive)')
    CON[('GRU-D all later 2002', 'GRU-D all later', t)] = contrast(g, 'GRU-D (all later) 2002', 'GRU-D (all later)')
    CON[('HB-drift 2002', 'Ridge', t)] = ct(c10b, 'HB-drift (level)', 'Ridge[Δ]', t)
    CON[('HB-drift 2002', 'RF', t)] = ct(c10b, 'HB-drift (level)', 'RF[Δ]', t)
    CON[('HB-drift all', 'Ridge', t)] = ct(c10, 'HB-drift (level)', 'Ridge[Δ]', t)
    CON[('HB-drift all', 'RF', t)] = ct(c10, 'HB-drift (level)', 'RF[Δ]', t)
    CON[('HB-drift all', 'Kalman', t)] = ct(c10, 'HB-drift (level)', 'Kalman', t)
    CON[('HB-drift all', 'GRU-D all later', t)] = contrast(g, 'HB-drift all (level)', 'GRU-D (all later)')
    CON[('HB-trend all', 'Ridge', t)] = ct(c10, 'HB-trend (level)', 'Ridge[Δ]', t)
    CON[('HB-trend all', 'RF', t)] = ct(c10, 'HB-trend (level)', 'RF[Δ]', t)
    CON[('HB-trend all', 'Kalman', t)] = ct(c10, 'HB-trend (level)', 'Kalman', t)
    for gm in ['consecutive', 'all later']:
        CON[(f'GRU-D {gm}', 'Ridge', t)] = ct(c11, f'GRU-D ({gm})', 'Ridge[Δ]', t)
        CON[(f'GRU-D {gm}', 'RF', t)] = ct(c11, f'GRU-D ({gm})', 'RF[Δ]', t)
        CON[(f'GRU-D {gm} 2002', 'Ridge', t)] = ct(c11b, f'GRU-D ({gm})', 'Ridge[Δ]', t)
        CON[(f'GRU-D {gm} 2002', 'RF', t)] = ct(c11b, f'GRU-D ({gm})', 'RF[Δ]', t)

def dcell(v):
    e, lo, hi = v
    s = f'{tex(e)}\\,[{tex(lo)},{tex(hi)}]'
    return '\\textbf{' + s + '}' if hi < 0 else (s + '$^{\\dagger}$' if lo > 0 else s)
def f3(x): return (f'{x:+.2f}' if abs(x) >= 0.005 else '+0.00')
LAB = {'Ridge': 'Ridge$[\\Delta]$', 'RF': 'Random forest$[\\Delta]$', 'Kalman': 'Kalman filter',
       'GRU-D consecutive': 'GRU-D, consecutive', 'GRU-D all later': 'GRU-D, all later',
       'GRU-D consecutive 2002': 'GRU-D, consecutive, from 2002', 'GRU-D all later 2002': 'GRU-D, all later, from 2002',
       'GRU-D consecutive vs': 'GRU-D, consecutive, all history', 'GRU-D all later vs': 'GRU-D, all later, all history'}
BLOCKS = [('HB-trend (main), from 2002', 'HB-trend 2002', ['Ridge', 'RF', 'Kalman', 'GRU-D consecutive', 'GRU-D all later', 'GRU-D consecutive 2002', 'GRU-D all later 2002']),
          ('HB-drift, from 2002', 'HB-drift 2002', ['Ridge', 'RF']),
          ('HB-drift, all history', 'HB-drift all', ['Ridge', 'RF', 'Kalman', 'GRU-D all later']),
          ('HB-trend, all history', 'HB-trend all', ['Ridge', 'RF', 'Kalman']),
          ('GRU-D, consecutive', 'GRU-D consecutive', ['Ridge', 'RF']),
          ('GRU-D, all later', 'GRU-D all later', ['Ridge', 'RF']),
          ('GRU-D, consecutive, from 2002', 'GRU-D consecutive 2002', ['Ridge', 'RF']),
          ('GRU-D, all later, from 2002', 'GRU-D all later 2002', ['Ridge', 'RF'])]
ctab = ['\\begin{tabular}{lcccc}', '\\toprule', 'Contrast & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule']
for i, (title, a, refs) in enumerate(BLOCKS):
    if i: ctab.append('\\addlinespace[2pt]')
    ctab.append(f'\\multicolumn{{5}}{{l}}{{\\emph{{{title} minus}}}} \\\\')
    for r in refs:
        ctab.append(f'\\quad {LAB[r]} & ' + ' & '.join(dcell(CON[(a, r, t)]) for t in T) + ' \\\\')
ctab += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_contrasts.tex').write_text('\n'.join(ctab) + '\n')

# ---------- skill by horizon
h10, h10b = pd.read_csv(D10 / 'hb_skill_by_horizon.csv'), pd.read_csv(D10B / 'hb_skill_by_horizon.csv')
HZ = ['1-2y', '3-5y', '6y+']
def hz(Hd, m, t, h):
    r = Hd[(Hd.method == m) & (Hd.target == t) & (Hd.horizon == h)]; assert len(r) == 1, (m, t, h)
    return r.iloc[0][['skill', 'lo', 'hi']].astype(float).tolist(), int(r.iloc[0]['n'])
HROWS = [('Ridge$[\\Delta]$', h10b, 'Ridge[Δ]', 'Ridge'), ('HB-trend (main), from 2002', h10b, 'HB-trend (level)', 'HB-trend 2002'),
         ('HB-drift, from 2002', h10b, 'HB-drift (level)', 'HB-drift 2002'), ('HB-drift, all history', h10, 'HB-drift (level)', 'HB-drift all')]
HNUM = {}
htab = ['\\begin{tabular}{llcccc}', '\\toprule', 'Horizon & Method & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule']
for j, h in enumerate(HZ):
    if j: htab.append('\\addlinespace[2pt]')
    ns = [hz(h10b, 'Ridge[Δ]', t, h)[1] for t in T]
    for i, (lab, Hd, m, key) in enumerate(HROWS):
        vals = [hz(Hd, m, t, h)[0] for t in T]
        for t, v in zip(T, vals): HNUM[f'{key}|{h}|{t}'] = v
        hl = f'{h.replace("y", " y").replace("-", "--")} ({min(ns)}--{max(ns)})' if i == 0 else ''
        htab.append(f'{hl} & {lab} & ' + ' & '.join(cell(v) for v in vals) + ' \\\\')
htab += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_horizon_v2.tex').write_text('\n'.join(htab) + '\n')


# ---------- extra checks for the main model on the notebooks' own predictions (nb10b): MSE skill, log-error skill, MAE skill by UN region
REGION = pd.read_csv(ROOT / 'results/country_region.csv').set_index('ISO code')['region']
PB = pd.read_csv(D10B / 'hb_preds.csv')
def pair_errors(variant):
    d = PB[PB.variant == variant].copy()
    d['ae'] = (d.y_true - d.y_pred).abs(); d['se'] = (d.y_true - d.y_pred) ** 2
    d['le'] = (np.log(d.y_pred.clip(0, 100) + 0.5) - np.log(d.y_true + 0.5)).abs()
    d['ae0'] = (d.y_true - d.y_naive).abs(); d['se0'] = (d.y_true - d.y_naive) ** 2
    d['le0'] = (np.log(d.y_naive + 0.5) - np.log(d.y_true + 0.5)).abs()
    u = d.groupby(KEY, as_index=False).agg(**{c: (c, 'mean') for c in ['ae', 'se', 'le', 'ae0', 'se0', 'le0']})
    u['region'] = u['ISO code'].map(REGION)
    return u
PE = {'Ridge': pair_errors('Ridge[\u0394]'), 'RF': pair_errors('RF[\u0394]'), 'HB': pair_errors('HB-trend (level)')}
def skill_ci(u, m):
    z = u[['ISO code', m, m + '0']]
    return cluster_bootstrap(z, [m, m + '0'], lambda S: 1 - S[..., 0] / S[..., 1])
CHK, RG = {}, ['Africa', 'Asia', 'Latin America and the Caribbean', 'Europe and Oceania']
for mdl, u in PE.items():
    for t in T:
        ut = u[u.target == t]
        for m in ['ae', 'se', 'le']: CHK[f'{mdl}|{m}|All|{t}'] = skill_ci(ut, m)
        for r in RG: CHK[f'{mdl}|ae|{r}|{t}'] = skill_ci(ut[ut.region == r], 'ae')
assert [int((PE['HB'][(PE['HB'].target == t) & (PE['HB'].region == 'Africa')]).shape[0]) for t in T] == [131] * 4
def crow(label, mdl, m, grp='All'):
    return f'{label} & ' + ' & '.join(cell(CHK[f'{mdl}|{m}|{grp}|{t}']) for t in T) + ' \\\\'
reg_tab = ['\\begin{tabular}{lcccc}', '\\toprule', 'Score and group & Severe wasting & Wasting & Underweight & Stunting \\\\', '\\midrule',
           crow('Ridge, MAE skill, all pairs', 'Ridge', 'ae'), crow('HB-trend (main), MAE skill, all pairs', 'HB', 'ae'), '\\midrule',
           crow('Ridge, MSE skill', 'Ridge', 'se'), crow('Forest, MSE skill', 'RF', 'se'), crow('HB-trend (main), MSE skill', 'HB', 'se'), '\\midrule',
           crow('Ridge, log-error skill', 'Ridge', 'le'), crow('Forest, log-error skill', 'RF', 'le'), crow('HB-trend (main), log-error skill', 'HB', 'le'), '\\midrule']
for mdl, nm in [('Ridge', 'Ridge'), ('HB', 'HB-trend (main)')]:
    for r in RG: reg_tab.append(crow(f'{nm} MAE skill: {r}', mdl, 'ae', r))
    if mdl == 'Ridge': reg_tab.append('\\midrule')
reg_tab += ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_region.tex').write_text('\n'.join(reg_tab) + '\n')

# ---------- diagnostics
d10, d10b, d11 = pd.read_csv(D10 / 'hb_diagnostics.csv'), pd.read_csv(D10B / 'hb_diagnostics.csv'), pd.read_csv(D11 / 'gru_diagnostics.csv')
DIAG = dict(div10=int(d10.divergences.sum()), div10b=int(d10b.divergences.sum()),
            rhat10=float(d10.max_rhat.max()), rhat10b=float(d10b.max_rhat.max()),
            fits10=len(d10), fits10b=len(d10b), fits11=len(d11),
            nobs10=[int(d10.n_obs.min()), int(d10.n_obs.max())], nobs10b=[int(d10b.n_obs.min()), int(d10b.n_obs.max())],
            gru_train=[int(d11.n_train_samples.min()), int(d11.n_train_samples.max())])
P11 = pd.read_csv(D11 / 'gru_preds.csv'); g = P11[P11.variant.str.startswith('GRU')]
DIAG.update(gru_rows=g.groupby('variant').size().to_dict(), gru_min=float(g.y_pred.min()), gru_max=float(g.y_pred.max()),
            gru_na=int(g.y_pred.isna().sum()))

out = dict(persistence_mae={t: round(pm[t], 2) for t in T}, npairs=NPAIRS,
           skill={k: {t: [round(x, 4) for x in v] for t, v in d.items()} for k, d in NUM.items()},
           contrasts={'|'.join(k): [round(x, 4) for x in v] for k, v in CON.items()},
           horizon={k: [round(x, 4) for x in v] for k, v in HNUM.items()},
           checks={k: [round(x, 4) for x in v] for k, v in CHK.items()}, diag=DIAG)
(ROOT / 'results/numbers_v2.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print('tables written; HB vs GRU-D:')
for t in T:
    for k in [('HB-trend 2002', 'GRU-D consecutive', t), ('HB-trend 2002', 'GRU-D all later', t), ('HB-drift all', 'GRU-D all later', t)]:
        print(' ', k, [round(x, 3) for x in CON[k]])
print(DIAG)
