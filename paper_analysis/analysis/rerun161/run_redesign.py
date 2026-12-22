"""Stage 5: covariate redesign, known-gap (no-h) ablation, and cheap per-country baselines, on the paper's pairs/protocol.

usage: python run_redesign.py <project root> <out dir>

New feature variants (ridge and random forest; origins 2010/13/16/19; training-only preprocessing, as mal_pipeline):
  M1          latest-survey inputs (4 indicators + h), target = change              (reference, as in the paper)
  M1_noh      M1 without the horizon h                                              (known-gap ablation)
  M1_hx       M1 + h x (4 latest-survey indicators) interactions
  M4          M1 + 22 WB levels                                                     (as in the paper)
  M1_T22      M1 + 22 WB trends                                                     (trend = OLS slope per year of the annual
                                                                                      WDI series over the 8 years up to t, >=2 obs, span >=3 y)
  M4_T22      M1 + 22 WB levels + 22 WB trends
  L5, L5T5    M1 + 5 pre-specified WB levels (under-5 mortality, GDP per capita, female secondary enrolment,
              skilled birth attendance, electricity access) / + their 5 trends
  L5T5_hx     L5T5 + h x (5 levels, 5 trends) interactions
Each covariate variant is run with two target forms: change  (y_{t+h}-y_t)  and annual rate  ((y_{t+h}-y_t)/h, forecast y_t + h*rate).
Per-country baselines from the last two surveys: linear extrapolation (LT) and damped trend (DT, damping tuned on training pairs).
"""
import sys, os
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
os.makedirs(out, exist_ok=True)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from mal_pipeline import (TARGETS, build_pairs, infer_feature_cols, temporal_splits, assert_no_leak, Preprocessor, MODELS)

ORIGINS = [2010, 2013, 2016, 2019]
WB_CODES = {  # code -> column name used in df_master (copied from NB01)
    'NY.GDP.PCAP.KD': 'GDP per capita, constant 2015 US$', 'NY.GDP.MKTP.KD.ZG': 'GDP growth (annual %)',
    'SI.POV.DDAY': 'Poverty headcount ratio at $3.00/day', 'SI.POV.GINI': 'Gini index',
    'SL.UEM.TOTL.ZS': 'Unemployment, total (% of labor force)', 'FP.CPI.TOTL.ZG': 'Inflation, consumer prices (annual %)',
    'SP.URB.TOTL.IN.ZS': 'Urban population (% of total)', 'SP.POP.GROW': 'Population growth (annual %)',
    'SP.DYN.TFRT.IN': 'Fertility rate, total (births per woman)', 'SP.ADO.TFRT': 'Adolescent fertility rate',
    'SE.ADT.LITR.FE.ZS': 'Female literacy rate, adult', 'SE.SEC.ENRR.FE': 'School enrollment, secondary, female',
    'SH.STA.BRTC.ZS': 'Births attended by skilled health staff', 'SH.STA.ANVC.ZS': 'Antenatal care coverage (at least 1 visit)',
    'SH.IMM.IDPT': 'DPT immunization (% children 12-23 months)', 'SH.IMM.MEAS': 'Measles immunization (% children 12-23 months)',
    'SH.DYN.MORT': 'Mortality rate, under-5', 'AG.PRD.FOOD.XD': 'Food production index',
    'NV.AGR.TOTL.ZS': 'Agriculture, value added (% of GDP)', 'EG.ELC.ACCS.ZS': 'Access to electricity (% of population)',
    'SH.XPD.CHEX.PC.CD': 'Current health expenditure per capita (US$)', 'SL.TLF.CACT.FE.ZS': 'Labor force participation rate, female'}
L5 = ['Mortality rate, under-5', 'GDP per capita, constant 2015 US$', 'School enrollment, secondary, female',
      'Births attended by skilled health staff', 'Access to electricity (% of population)']   # fixed before any result was seen
IND = [f"{t}_t" for t in TARGETS]
TREND_WIN, TREND_MIN_OBS, TREND_MIN_SPAN = 8, 2, 3

df = pd.read_csv(os.path.join(root, "dataset_files", "df_master_02_with_fs.csv")).sort_values(["ISO code", "Year*"]).reset_index(drop=True)
wb_cols, fs_cols = infer_feature_cols(df)
assert set(wb_cols) == set(WB_CODES.values())

# ---- causal covariate trends from the annual WDI cache (only observations dated <= t)
ann = {}
for code, name in WB_CODES.items():
    w = pd.read_csv(os.path.join(root, "dataset_files", "wdi_cache", f"{code}.csv")).drop(columns="series").set_index("economy")
    w.columns = w.columns.astype(int)
    ann[name] = w


def slope(iso, name, t):
    w = ann[name]
    if iso not in w.index:
        return np.nan
    s = w.loc[iso]
    s = s[(s.index >= t - TREND_WIN) & (s.index <= t)].dropna()
    if len(s) < TREND_MIN_OBS or s.index.max() - s.index.min() < TREND_MIN_SPAN:
        return np.nan
    return np.polyfit(s.index.values.astype(float), s.values.astype(float), 1)[0]


tr_cols = {}
for name in wb_cols:
    c = f"{name} [trend]"
    df[c] = [slope(i, name, int(y)) for i, y in zip(df["ISO code"], df["Year*"])]
    df[f"{c}_age"] = 0.0
    tr_cols[name] = c
print("trend availability (share non-missing):", round(float(np.mean([df[c].notna().mean() for c in tr_cols.values()])), 2))
T22 = list(tr_cols.values()); T5 = [tr_cols[n] for n in L5]

# ---- variants
BASE = ["horizon"] + IND
V = {}
def add(name, base, ext, mode, hx=()):
    V[name] = dict(base=base, ext=ext, mode=mode, hx=list(hx))
add("M1[delta]", BASE, [], "delta")
add("M1[rate]", BASE, [], "rate")
add("M1noh[delta]", IND, [], "delta")
add("M1hx[delta]", BASE, [], "delta", hx=IND)
for mode in ("delta", "rate"):
    add(f"M4[{mode}]", BASE, wb_cols, mode)
    add(f"M1T22[{mode}]", BASE, T22, mode)
    add(f"M4T22[{mode}]", BASE, wb_cols + T22, mode)
    add(f"L5[{mode}]", BASE, L5, mode)
    add(f"L5T5[{mode}]", BASE, L5 + T5, mode)
    add(f"L5T5hx[{mode}]", BASE, L5 + T5, mode, hx=L5 + T5)


add("M1Y[delta]", BASE, ["Year_t"], "delta")
add("L5Y[delta]", BASE, L5 + ["Year_t"], "delta")
if os.environ.get("ONLY"):
    keep = os.environ["ONLY"].split(","); V = {k: v for k, v in V.items() if k in keep}
SUFFIX = os.environ.get("SUFFIX", "")


def run_split(split_id, tr, te, target):
    meta = pd.DataFrame({"split": split_id, "target": target, "ISO code": te["ISO code"].values, "Year_t": te["Year_t"].values,
                         "Year_t1": te["Year_t1"].values, "horizon": te["horizon"].values, "y_true": te["y_t1"].values,
                         "y_naive": te[f"{target}_t"].values})
    parts = []

    def put(var, model, p):
        d = meta.copy(); d["variant"], d["model"] = var, model; d["y_pred"] = np.clip(np.asarray(p, float), 0, 100); parts.append(d)

    yt_tr, yt_te = tr[f"{target}_t"].values, te[f"{target}_t"].values
    h_tr, h_te = tr["horizon"].values, te["horizon"].values
    groups = tr["ISO code"].values
    for vn, sp in V.items():
        prep = Preprocessor(sp["base"], sp["ext"]).fit(tr)
        Xtr, Xte = prep.transform(tr), prep.transform(te)
        if sp["hx"]:
            ih = prep.cols.index("horizon"); ix = [prep.cols.index(c) for c in sp["hx"]]
            Itr, Ite = Xtr[:, [ih]] * Xtr[:, ix], Xte[:, [ih]] * Xte[:, ix]
            sc = StandardScaler().fit(Itr)
            Xtr, Xte = np.hstack([Xtr, sc.transform(Itr)]), np.hstack([Xte, sc.transform(Ite)])
        if sp["mode"] == "delta":
            ytr = tr["y_t1"].values - yt_tr
        else:
            ytr = (tr["y_t1"].values - yt_tr) / h_tr
        for m in ("Ridge", "RF"):
            p = MODELS[m](Xtr, ytr, groups).predict(Xte)
            put(vn, m, yt_te + (p if sp["mode"] == "delta" else p * h_te))
    if os.environ.get("ONLY"):
        return pd.concat(parts, ignore_index=True)
    # per-country baselines from the last two surveys (prev survey known at t)
    ok = tr["y_prev"].notna().values
    if ok.sum() >= 10:
        sl_tr = ((yt_tr - tr["y_prev"].values) / (tr["Year_t"].values - tr["Year_prev"].values))[ok]
        def damp(sl, h, phi):
            return sl * (phi * (1 - phi ** h) / (1 - phi))
        grid = [0.3, 0.5, 0.7, 0.9]
        errs = [np.mean(np.abs(tr["y_t1"].values[ok] - np.clip(yt_tr[ok] + damp(sl_tr, h_tr[ok], f), 0, 100))) for f in grid]
        phi = grid[int(np.argmin(errs))]
    else:
        phi = 0.5
    has = te["y_prev"].notna().values
    sl_te = np.where(has, (yt_te - te["y_prev"].values) / np.where(has, te["Year_t"].values - te["Year_prev"].values, 1), 0.0)
    put("LastTwo", "LT", yt_te + sl_te * h_te)
    put("Damped", "DT", yt_te + damp(sl_te, h_te, phi))
    d = meta.copy(); d["variant"], d["model"], d["y_pred"] = "Naive", "Naive", yt_te; parts.append(d)
    return pd.concat(parts, ignore_index=True)


def make_pairs(min_year_t):
    res = {}
    for t in TARGETS:
        full = build_pairs(df, t, ext_cols=wb_cols + T22)
        prev = full[["ISO code", "Year_t1", "Year_t", f"{t}_t"]].rename(columns={"Year_t1": "Year_t", "Year_t": "Year_prev", f"{t}_t": "y_prev"})
        assert not prev.duplicated(["ISO code", "Year_t"]).any()
        full = full.merge(prev, on=["ISO code", "Year_t"], how="left")
        full["Year_t_age"] = 0.0
        res[t] = full if min_year_t is None else full[full["Year_t"] >= min_year_t].reset_index(drop=True)
        print(f"[{min_year_t}] {t:<15} pairs={len(res[t]):>4} with prev survey={int(res[t]['y_prev'].notna().sum())}")
    return res


def evaluate(pairs_by_target):
    jobs = []
    for target, pairs in pairs_by_target.items():
        for sid, tr, te, origin in temporal_splits(pairs, ORIGINS):
            if len(tr) < 100 or len(te) < 15:
                print("[skip]", target, sid, len(tr), len(te)); continue
            assert_no_leak("temporal", tr, te, origin)
            jobs.append((sid, tr, te, target))
    res = pd.concat(Parallel(n_jobs=2)(delayed(run_split)(*j) for j in jobs), ignore_index=True)
    return res


evaluate(make_pairs(2002)).to_csv(os.path.join(out, f"R_preds_matched{SUFFIX}.csv"), index=False)
evaluate(make_pairs(None)).to_csv(os.path.join(out, f"R_preds_full{SUFFIX}.csv"), index=False)
print("done")
