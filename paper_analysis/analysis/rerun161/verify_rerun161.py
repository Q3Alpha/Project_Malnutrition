"""Checks the numbers quoted in the appendix text against results/rerun161/*.csv.   usage: python -I verify_rerun161.py <paper folder>"""
import sys, pathlib, numpy as np, pandas as pd
P = pathlib.Path(sys.argv[1]); R = P / 'results/rerun161'; ok = True
def chk(n, c):
    global ok; print(('PASS ' if c else 'FAIL ') + n); ok &= bool(c)
H = pd.read_csv(R / 'S_train_history_effect.csv'); m1 = H[(H.fs == 'M1_Baseline') & (H.model == 'Ridge[Δ]')].set_index('target')
chk('history effect ridge M1: SW 0.05 [0.02,0.07], W 0.12 [0.04,0.20], St 0.15 [0.04,0.25]', all((round(m1.loc[t, 'diff'], 2), round(m1.loc[t, 'lo'], 2), round(m1.loc[t, 'hi'], 2)) == v for t, v in [('Severe Wasting', (0.05, 0.02, 0.07)), ('Wasting', (0.12, 0.04, 0.2)), ('Stunting', (0.15, 0.04, 0.25))]))
chk('M1: 3 significant of 8, all worse; M4: 0 worse, 3 better', int(H[H.fs == 'M1_Baseline'].worse.sum()) == 3 and int(H[H.fs == 'M1_Baseline'].better.sum()) == 0 and int(H[H.fs == 'M4_Base+WB'].worse.sum()) == 0 and int(H[H.fs == 'M4_Base+WB'].better.sum()) == 3)
m4 = H[(H.fs == 'M4_Base+WB') & H.better].set_index(['model', 'target'])['diff'].round(2)
chk('M4 improves: ridge UW -0.08, forest St -0.15, forest UW -0.09', m4.to_dict() == {('Ridge[Δ]', 'Underweight'): -0.08, ('RF[Δ]', 'Stunting'): -0.15, ('RF[Δ]', 'Underweight'): -0.09})
C = pd.read_csv(R / 'S_contrasts.csv'); a = C[(C.bucket == 'All') & (C.metric == 'MAE')]
cnt = lambda cfg, A, B: (int(a[(a.config == cfg) & (a.A == A) & (a.B == B)].A_better.sum()), int(a[(a.config == cfg) & (a.A == A) & (a.B == B)].B_better.sum()))
chk('Table full counts', [[cnt(c, 'M4', 'M1'), cnt(c, 'M1Y', 'M1'), cnt(c, 'M4', 'M1Y')] for c in ['C0_matched', 'C1_fulltrain_matchedtest', 'C2_full', 'C3_full_wide_origins']] == [[(0, 5), (0, 3), (0, 3)], [(0, 0), (6, 0), (0, 2)], [(0, 0), (6, 0), (0, 2)], [(0, 1), (6, 0), (0, 3)]])
y = a[(a.config == 'C1_fulltrain_matchedtest') & (a.A == 'M1Y') & (a.B == 'M1') & a.A_better]; chk('year lowers MAE 0.03 to 0.13 pp in 6', len(y) == 6 and round(-y['diff'].max(), 2) == 0.03 and round(-y['diff'].min(), 2) == 0.13)
S5 = pd.read_csv(R / 'S5_contrasts.csv'); S5 = S5[S5.bucket == 'All']
g = S5[(S5.config == 'matched') & S5.A.str.contains('T22|L5|M4') & S5.B.str.startswith('M1[delta]')]
chk('redesign matched: 96 contrasts, 0 favour covariates, 51 favour M1, widest admitted gain 0.24 pp (8%)', len(g) == 96 and g.A_better.sum() == 0 and g.B_better.sum() == 51 and round((-g.lo).max(), 2) == 0.24 and round(100 * (-g.lo / g.B_MAE).max()) == 8)
Y = pd.read_csv(R / 'S5_year_contrasts.csv'); yc = lambda cfg, A, B: (int(Y[(Y.config == cfg) & (Y.A == A) & (Y.B == B)].A_better.sum()), int(Y[(Y.config == cfg) & (Y.A == A) & (Y.B == B)].B_better.sum()))
chk('year table', [yc('matched', 'M1Y[delta]', 'M1[delta]'), yc('full_matchedtest', 'L5[delta]', 'M1Y[delta]'), yc('full', 'L5[delta]', 'M1Y[delta]')] == [(0, 3), (0, 1), (0, 1)])
ab = pd.read_csv(R / 'S6_ablation.csv'); own = ab[ab.name.str.startswith('Own[') & (ab.dlo > 0)]; oh = ab[ab.name.str.startswith('OwnH[') & (ab.dlo > 0)]
chk('own alone worse in 6/8, 0.04 to 0.15', len(own) == 6 and round(own.d.min(), 2) == 0.04 and round(own.d.max(), 2) == 0.15)
chk('own+h worse in 3/8, 0.03 to 0.09', len(oh) == 3 and round(oh.d.min(), 2) == 0.03 and round(oh.d.max(), 2) == 0.09)
cs = ab[ab.name.isin(['MeanDelta|Const', 'MeanRate|Const'])]; chk('constant shifts worse than M1 in 7/8, exception rate shift for stunting', int((cs.dlo > 0).sum()) == 7 and cs[cs.dlo <= 0][['target', 'name']].values.tolist() == [['Stunting', 'MeanRate|Const']])
ho = ab[ab.name.str.startswith('Honly[')]; chk('h alone worse in 7/8, exception forest stunting', int((ho.dlo > 0).sum()) == 7 and ho[ho.dlo <= 0][['target', 'name']].values.tolist() == [['Stunting', 'Honly[delta]|RF']])
cf = pd.read_csv(R / 'S6_conformal.csv'); gg = lambda sc, h: cf[(cf.scheme == sc) & (cf.horizon == h)].iloc[0]
chk('conformal by horizon 0.82 / 0.90 / 0.81 and pooled width 5.6, n 1179', [round(gg('by horizon', h).coverage, 2) for h in ('1-2', '3-5', '6+')] == [0.82, 0.90, 0.81] and round(gg('pooled', 'all').width, 1) == 5.6 and int(gg('pooled', 'all').n) == 1179)
print('ALL PASS' if ok else 'FAILURES'); sys.exit(0 if ok else 1)
