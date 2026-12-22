"""Main-text figure: MAE skill by gap for the main model, GRU-D (consecutive, all history), Ridge[Delta] (M1) and the Kalman filter;
and the RF M4/M5 rows of the appendix random-forest table.
Usage: python3 -I analysis/make_fig_horizon_main.py <common_pairs_wide.csv> <nb10b_dir> <nb11_dir>
Writes results/fig_main_horizon.pdf/png, results/tab_app_rf_cov_only.tex, results/main_horizon_numbers.json.
Bootstrap = the notebooks' country-clustered percentile bootstrap (2000 draws, seed 0)."""
import sys, json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent
CW, D10B, D11 = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
T = ['Severe Wasting', 'Wasting', 'Underweight', 'Stunting']; KEY = ['target', 'ISO code', 'Year_t', 'Year_t1']
def cb(d, cols, f, n=2000, seed=0):
    agg = d.groupby('ISO code')[list(cols)].sum(); agg['__n__'] = d.groupby('ISO code').size(); M = agg.to_numpy(float)
    est = np.asarray(f(M.sum(0)), float); idx = np.random.default_rng(seed).integers(0, len(M), size=(n, len(M)))
    b = np.concatenate([np.asarray(f(M[idx[s:s + 400]].sum(1)), float) for s in range(0, n, 400)]); lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return float(est), float(lo), float(hi)
skill = lambda S: 1 - S[..., 0] / S[..., 1]
def wide(f, names):
    P = pd.read_csv(f); P['ae'] = (P.y_true - P.y_pred).abs()
    U = P.groupby(KEY + ['variant'], as_index=False).agg(ae=('ae', 'mean'), y_true=('y_true', 'first'), y_naive=('y_naive', 'first'))
    W = U.pivot_table(index=KEY + ['y_true', 'y_naive'], columns='variant', values='ae').reset_index()
    W['nv'] = (W.y_true - W.y_naive).abs(); return W[KEY + ['nv'] + names]
A = wide(D10B / 'hb_preds.csv', ['HB-trend (level)', 'Ridge[Δ]'])
G = wide(D11 / 'gru_preds.csv', ['GRU-D (consecutive)'])[KEY + ['GRU-D (consecutive)']]
C = pd.read_csv(CW)
K = pd.read_csv(ROOT / 'results/kalman_full_pair_ae.csv')
M = A.merge(G, on=KEY).merge(K, on=KEY)
assert len(M) == 1225
C2 = C[KEY + ['ae__M1|RF[Δ]', 'ae__M4|RF[Δ]', 'ae__M5|RF[Δ]', 'ae__Naive']]
Mc = M.merge(C2, on=KEY); assert len(Mc) == 1225 and np.allclose(Mc.nv, Mc['ae__Naive'])
Mc['gap'] = Mc.Year_t1 - Mc.Year_t
bucket = lambda h: '1-2y' if h <= 2 else ('3-5y' if h <= 5 else '6y+')
Mc['hb'] = Mc.gap.map(bucket)
SER = [('Main model (HB-trend)', 'HB-trend (level)', '#257de0', 'o', '-'), ('GRU-D (consecutive)', 'GRU-D (consecutive)', '#f47230', 's', '-'),
       ('Ridge$[\\Delta]$', 'Ridge[Δ]', '#6a4ce2', '^', '-'), ('Kalman filter', 'ae_Kalman', '#666666', 'D', '--')]
BK = ['1-2y', '3-5y', '6y+']; NUM = {}
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.9), sharey=True)
for ax, t in zip(axs, T):
    g = Mc[Mc.target == t]
    for j, (lab, col, c, mk, ls) in enumerate(SER):
        xs, ys, lo, hi = [], [], [], []
        for i, b in enumerate(BK):
            gg = g[g.hb == b]; z = pd.DataFrame({'ISO code': gg['ISO code'], 'a': gg[col], 'b': gg.nv})
            e, l, h = cb(z, ['a', 'b'], skill); xs.append(i + (j - 1.5) * 0.14); ys.append(e); lo.append(l); hi.append(h)
            NUM[f'{lab}|{t}|{b}'] = [round(e, 3), round(l, 3), round(h, 3)]
        ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], fmt=mk, color=c, ms=4.2, lw=1, capsize=0, label=lab,
                    mec='white', mew=0.6, elinewidth=1.1)
    ax.axhline(0, color='#999999', lw=0.7); ax.set_xticks(range(3)); ax.set_xticklabels(['1–2 y', '3–5 y', '6+ y'], fontsize=7.5)
    ax.set_title(t, fontsize=8.5, color='#191919'); ax.tick_params(axis='y', labelsize=7.5); ax.set_xlim(-0.5, 2.5)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']: ax.spines[s].set_color('#999999')
axs[0].set_ylabel('MAE skill vs persistence', fontsize=8)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=7.8, frameon=False, handletextpad=0.3, columnspacing=1.4)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(ROOT / 'results/fig_main_horizon.pdf'); fig.savefig(ROOT / 'results/fig_main_horizon.png', dpi=200)
json.dump(NUM, open(ROOT / 'results/main_horizon_numbers.json', 'w'), indent=1)
# ---- RF M4 / M5 rows for the appendix table (same bootstrap, one record per pair)
def tex(x): return f'{x:+.2f}'.replace('-', '$-$')
rows = ['\\begin{tabular}{lcccc}', '\\toprule', 'Random forest & SW & W & UW & St \\\\', '\\midrule']
old = (ROOT / 'results/tab_app_rf_cov_only.tex').read_text().splitlines()
keep = [l for l in old if l.startswith('M2') or l.startswith('M3')]
assert len(keep) == 2
for lab, col in [('M4 (M1 + WB)', 'ae__M4|RF[Δ]'), ('M5 (M1 + FAO)', 'ae__M5|RF[Δ]')]:
    cells = []
    for t in T:
        gg = Mc[Mc.target == t]; z = pd.DataFrame({'ISO code': gg['ISO code'], 'a': gg[col], 'b': gg.nv}); e, l, h = cb(z, ['a', 'b'], skill)
        s = f'{tex(e)} [{tex(l)}, {tex(h)}]'; cells.append('\\textbf{' + s + '}' if l > 0 else (s + '$^{\\downarrow}$' if h < 0 else s)); NUM[f'RF {lab}|{t}'] = [round(e, 3), round(l, 3), round(h, 3)]
    rows.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
rows += keep + ['\\bottomrule', '\\end{tabular}']
(ROOT / 'results/tab_app_rf_cov_only.tex').write_text('\n'.join(rows) + '\n')
json.dump(NUM, open(ROOT / 'results/main_horizon_numbers.json', 'w'), indent=1)
print('ok'); print(rows[4:6])
