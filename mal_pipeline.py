"""
mal_pipeline.py -- shared, leakage-safe utilities for the child-malnutrition project.

Design rules enforced here
--------------------------
1. Targets are NEVER imputed. A pair (t -> t+1) exists for a target only if the target is
   observed at BOTH surveys.
2. Every statistic used to clean/scale features (clip bounds, medians, scaler, drift rates)
   is fitted on TRAIN pairs only (see `Preprocessor`, `DriftBaseline`).
3. Annual covariates are carried forward only (LOCF, past -> present), never interpolated,
   and carry an `_age` column (years since the last real observation).
4. Two validation schemes, with explicit leakage assertions:
     * temporal (primary)  : rolling-origin, "predict each country's next survey after origin T"
     * spatial  (secondary): repeated country-held-out splits (new-country generalisation;
                             NOT temporally controlled)
5. Predictions are stored row-by-row; every metric (overall, by horizon, paired bootstrap)
   is computed from that single table.
"""
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV, ElasticNetCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover
    LGBMRegressor = None

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- constants
TARGETS = ["Severe Wasting", "Wasting", "Underweight", "Stunting"]
GROUP_KEYS = ["UN Sub-Region", "Income Class"]
LOCF_LIMIT = 5                    # max years a last observation may be carried forward
AGE_FILL = LOCF_LIMIT + 1         # constant used when no observation exists within the limit
CLIP_Q = (0.01, 0.99)
FIES_COLS = ("fs_modsev_fi", "fs_severe_fi")          # ~89% missing at t -> excluded
FS_CIRCULAR = ("fs_anemia_women", "fs_excl_breastfeeding", "fs_low_birthweight")
# ^ UNICEF/WHO outcomes often modelled from the same DHS/MICS surveys as the targets (sensitivity run)


# --------------------------------------------------------------------------- 1. causal LOCF
def add_locf_features(panel, id_col, year_col, cols, limit=LOCF_LIMIT):
    """
    Causal last-observation-carried-forward on an annual panel.
    For each column c: c is forward-filled for at most `limit` years and `c_age` stores the
    number of years since the last REAL observation (NaN if none within `limit`).
    Uses only past/present values -> no information from the future.
    """
    panel = panel.sort_values([id_col, year_col]).reset_index(drop=True).copy()
    for c in cols:
        obs_year = panel[year_col].where(panel[c].notna())
        last_obs = obs_year.groupby(panel[id_col]).ffill()
        age = panel[year_col] - last_obs
        filled = panel.groupby(id_col)[c].ffill()
        valid = age <= limit                      # NaN age -> False
        panel[f"{c}_age"] = age.where(valid)
        panel[c] = filled.where(valid)
    return panel


def infer_feature_cols(df):
    """Return (wb_cols, fs_cols): value columns that have an `_age` partner."""
    vals = [c[:-4] for c in df.columns if c.endswith("_age")]
    fs = [c for c in vals if c.startswith("fs_")]
    wb = [c for c in vals if not c.startswith("fs_")]
    return wb, fs


# --------------------------------------------------------------------------- 2. pairs
def build_pairs(df, target, ext_cols=(), targets=TARGETS, min_year_t=None):
    """
    One row per consecutive pair of OBSERVED surveys of the same country, for ONE target.
    All predictors come from survey t only. `horizon` = Year_t1 - Year_t is treated as an
    explicit forecast-horizon input ("what will the value be in year t+h?").
    """
    d = df.dropna(subset=[target]).sort_values(["ISO code", "Year*"]).copy()   # observed targets only
    g = d.groupby("ISO code")
    out = pd.DataFrame({
        "ISO code": d["ISO code"],
        "UN Region": d["United Nations Region"],
        "UN Sub-Region": d["United Nations Sub-Region"],
        "Income Class": d["World Bank Income Classification"],
        "Year_t": d["Year*"],
        "Year_t1": g["Year*"].shift(-1),
        "y_t1": g[target].shift(-1),
    })
    out["horizon"] = out["Year_t1"] - out["Year_t"]
    for t in targets:                                   # self-history at t (may be NaN for non-target indicators)
        out[f"{t}_t"] = d[t]
    for c in ext_cols:
        out[c] = d[c]
        out[f"{c}_age"] = d[f"{c}_age"]
    out = out[out["Year_t1"].notna()]
    if min_year_t is not None:
        out = out[out["Year_t"] >= min_year_t]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- 3. splits
def temporal_splits(pairs, origins):
    """
    Rolling origin T: train = pairs whose target year <= T (everything known at T);
    test = each country's NEXT survey after T (Year_t <= T < Year_t1).
    """
    for T in origins:
        tr = pairs[pairs["Year_t1"] <= T].reset_index(drop=True)
        te = pairs[(pairs["Year_t"] <= T) & (pairs["Year_t1"] > T)].reset_index(drop=True)
        yield f"origin_{T}", tr, te, T


def spatial_splits(pairs, seeds, test_size=0.2):
    for s in seeds:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=s)
        tr_i, te_i = next(gss.split(pairs, groups=pairs["ISO code"]))
        yield f"spatial_{s}", pairs.iloc[tr_i].reset_index(drop=True), pairs.iloc[te_i].reset_index(drop=True), None


def assert_no_leak(scheme, tr, te, origin=None):
    if scheme == "temporal":
        assert tr["Year_t1"].max() <= origin, "train target year after origin"
        assert te["Year_t"].max() <= origin < te["Year_t1"].min(), "test pair not a post-origin forecast"
    else:
        assert not (set(tr["ISO code"]) & set(te["ISO code"])), "country in both train and test"


# --------------------------------------------------------------------------- 4. preprocessing
class Preprocessor:
    """
    clip(ext) -> group-median impute(ext) -> median impute(base) -> constant fill(age) -> standardise.
    EVERY statistic is learned from the training pairs passed to `fit`.
    """
    def __init__(self, base, ext, group_keys=GROUP_KEYS):
        self.base, self.ext, self.group_keys = list(base), list(ext), list(group_keys)
        self.aux = [f"{c}_age" for c in self.ext]
        self.cols = self.base + self.ext + self.aux

    def _prep(self, d):
        X = d[self.cols].copy()
        if self.ext:
            X[self.ext] = X[self.ext].clip(self.lo, self.hi, axis=1)
            med = self.med.reset_index()
            merged = d[self.group_keys].merge(med, on=self.group_keys, how="left")
            for c in self.ext:
                X[c] = X[c].fillna(pd.Series(merged[c].values, index=X.index))
            X[self.ext] = X[self.ext].fillna(self.gmed)
            X[self.aux] = X[self.aux].fillna(AGE_FILL)
        if self.base:
            X[self.base] = X[self.base].fillna(self.bmed)
        return X.fillna(0.0)

    def fit(self, tr):
        if self.ext:
            self.lo = tr[self.ext].quantile(CLIP_Q[0])
            self.hi = tr[self.ext].quantile(CLIP_Q[1])
            trc = tr[self.ext].clip(self.lo, self.hi, axis=1)
            self.med = trc.join(tr[self.group_keys]).groupby(self.group_keys)[self.ext].median()
            self.gmed = trc.median()
        if self.base:
            self.bmed = tr[self.base].median()
        self.scaler = StandardScaler().fit(self._prep(tr))
        return self

    def transform(self, d):
        return self.scaler.transform(self._prep(d))


class DriftBaseline:
    """M0b: y_hat = y_t + (TRAIN mean annual change of the sub-region) * horizon."""
    def fit(self, tr, target):
        self.target = target
        rate = (tr["y_t1"] - tr[f"{target}_t"]) / tr["horizon"]
        self.sub = rate.groupby(tr["UN Sub-Region"]).mean()
        self.glob = rate.mean()
        return self

    def predict(self, te):
        rate = te["UN Sub-Region"].map(self.sub).fillna(self.glob)
        return te[f"{self.target}_t"].values + (rate * te["horizon"]).values


# --------------------------------------------------------------------------- 5. models
def _folds(X, y, g, k=5):
    return list(GroupKFold(n_splits=min(k, len(np.unique(g)))).split(X, y, g))


def _linear(X, y, g): return LinearRegression().fit(X, y)
def _ridge(X, y, g): return RidgeCV(alphas=np.logspace(-2, 3, 14), cv=_folds(X, y, g)).fit(X, y)
def _enet(X, y, g):
    return ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 1.0], n_alphas=25, cv=_folds(X, y, g),
                        max_iter=20000, random_state=0).fit(X, y)
def _rf(X, y, g):
    return RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=5, max_features=0.5,
                                 random_state=0, n_jobs=1).fit(X, y)
def _xgb(X, y, g):
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                        min_child_weight=5, reg_lambda=5.0, random_state=0, n_jobs=1, verbosity=0).fit(X, y)
def _lgbm(X, y, g):
    return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=15, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=0, n_jobs=1,
                         verbose=-1).fit(X, y)


MODELS = {"Linear": _linear, "Ridge": _ridge, "ElasticNet": _enet, "RF": _rf}
if XGBRegressor is not None:
    MODELS["XGB"] = _xgb
if LGBMRegressor is not None:
    MODELS["LGBM"] = _lgbm

# Pre-declared headline models (NOT chosen on test performance -> no selection leakage)
PRIMARY = {"with_base": ["Ridge[Δ]", "RF[Δ]"], "no_base": ["Ridge", "RF"]}


def make_feature_sets(wb_cols, fs_cols):
    return {
        "M1_Baseline": dict(use_base=True, ext=[]),
        "M2_WB": dict(use_base=False, ext=list(wb_cols)),
        "M3_FS": dict(use_base=False, ext=list(fs_cols)),
        "M4_Base+WB": dict(use_base=True, ext=list(wb_cols)),
        "M5_Base+FS": dict(use_base=True, ext=list(fs_cols)),
        "M6_Full": dict(use_base=True, ext=list(wb_cols) + list(fs_cols)),
    }


# --------------------------------------------------------------------------- 6. evaluation
def run_split(split_id, tr, te, target, feature_sets, model_names=None):
    model_names = model_names or list(MODELS)
    base_cols = ["horizon"] + [f"{t}_t" for t in TARGETS]
    meta = pd.DataFrame({
        "split": split_id, "target": target,
        "ISO code": te["ISO code"].values, "Year_t": te["Year_t"].values,
        "Year_t1": te["Year_t1"].values, "horizon": te["horizon"].values,
        "y_true": te["y_t1"].values, "y_naive": te[f"{target}_t"].values,
    })
    parts = []

    def add(fs, variant, p):
        d = meta.copy()
        d["feature_set"], d["variant"], d["y_pred"] = fs, variant, np.clip(np.asarray(p, float), 0, 100)
        parts.append(d)

    add("M0_Naive", "Naive", te[f"{target}_t"].values)
    add("M0b_Drift", "Drift", DriftBaseline().fit(tr, target).predict(te))

    groups = tr["ISO code"].values
    y_tr = tr["y_t1"].values
    for fs_name, spec in feature_sets.items():
        base = base_cols if spec["use_base"] else []
        prep = Preprocessor(base, spec["ext"]).fit(tr)
        Xtr, Xte = prep.transform(tr), prep.transform(te)
        modes = ["level", "delta"] if spec["use_base"] else ["level"]
        for mode in modes:
            ytr = y_tr - tr[f"{target}_t"].values if mode == "delta" else y_tr
            off = te[f"{target}_t"].values if mode == "delta" else 0.0
            for m in model_names:
                if mode == "delta" and m == "Linear":
                    continue                 # OLS with y_t as a feature is identical in level/delta form
                p = MODELS[m](Xtr, ytr, groups).predict(Xte) + off
                add(fs_name, m + ("[Δ]" if mode == "delta" else ""), p)
    return pd.concat(parts, ignore_index=True)


def evaluate(pairs_by_target, feature_sets, scheme, origins=None, seeds=None, model_names=None,
             n_jobs=-1, min_train=100, min_test=15):
    """scheme: 'temporal' (primary) or 'spatial' (secondary). Returns the row-level predictions table."""
    assert scheme in ("temporal", "spatial")
    jobs = []
    for target, pairs in pairs_by_target.items():
        gen = temporal_splits(pairs, origins) if scheme == "temporal" else spatial_splits(pairs, seeds)
        for sid, tr, te, origin in gen:
            if len(tr) < min_train or len(te) < min_test:
                print(f"[skip] {target} {sid}: train={len(tr)} test={len(te)}")
                continue
            assert_no_leak(scheme, tr, te, origin)
            jobs.append((sid, tr, te, target))
    out = Parallel(n_jobs=n_jobs)(
        delayed(run_split)(sid, tr, te, tg, feature_sets, model_names) for sid, tr, te, tg in jobs)
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "scheme", scheme)
    return res


# --------------------------------------------------------------------------- 7. metrics
def summarise(preds, by=("scheme", "target", "feature_set", "variant"), extra=()):
    """Per-split MAE, skill vs persistence (1 - MAE/MAE_naive) and R2 of the CHANGE; then mean over splits."""
    d = preds.copy()
    d["ae"] = (d["y_true"] - d["y_pred"]).abs()
    d["ae_naive"] = (d["y_true"] - d["y_naive"]).abs()
    d["se"] = (d["y_true"] - d["y_pred"]) ** 2
    d["dt"] = d["y_true"] - d["y_naive"]
    d["dt2"] = d["dt"] ** 2
    keys = list(by) + list(extra) + ["split"]
    per = d.groupby(keys).agg(MAE=("ae", "mean"), MAE_naive=("ae_naive", "mean"), se=("se", "sum"),
                              dt=("dt", "sum"), dt2=("dt2", "sum"), n=("ae", "size")).reset_index()
    per["skill"] = 1 - per["MAE"] / per["MAE_naive"]
    ss_tot = per["dt2"] - per["dt"] ** 2 / per["n"]
    per["R2_change"] = 1 - per["se"] / ss_tot.replace(0, np.nan)
    return (per.groupby(list(by) + list(extra))
               .agg(MAE=("MAE", "mean"), skill=("skill", "mean"), R2_change=("R2_change", "mean"),
                    n_test=("n", "mean"), n_splits=("split", "nunique")).reset_index())


def add_horizon_bucket(preds, bins=(0, 2, 5, 100), labels=("1-2y", "3-5y", "6y+")):
    preds = preds.copy()
    preds["h_bucket"] = pd.cut(preds["horizon"], bins=list(bins), labels=list(labels))
    return preds


def headline(summary, feature_sets):
    """Keep only the pre-declared headline variants (no best-of-N selection on test data)."""
    keep = []
    for fs, spec in feature_sets.items():
        names = PRIMARY["with_base"] if spec["use_base"] else PRIMARY["no_base"]
        keep.append(summary[(summary["feature_set"] == fs) & (summary["variant"].isin(names))])
    ref = summary[summary["feature_set"].isin(["M0_Naive", "M0b_Drift"])]
    return pd.concat([ref] + keep, ignore_index=True)


def paired_country_bootstrap(preds, scheme, target, fs_a, var_a, fs_b, var_b, n_boot=2000, seed=0):
    """
    Mean(|err_a| - |err_b|) with a 95% CI from resampling COUNTRIES (negative = A better than B).
    """
    def pick(fs, var):
        return preds[(preds["scheme"] == scheme) & (preds["target"] == target) &
                     (preds["feature_set"] == fs) & (preds["variant"] == var)]
    a, b = pick(fs_a, var_a), pick(fs_b, var_b)
    m = a.merge(b, on=["split", "ISO code", "Year_t"], suffixes=("_a", "_b"))
    m["d"] = (m["y_true_a"] - m["y_pred_a"]).abs() - (m["y_true_b"] - m["y_pred_b"]).abs()
    pc = m.groupby("ISO code")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pc), size=(n_boot, len(pc)))
    boots = pc["sum"].values[idx].sum(1) / pc["count"].values[idx].sum(1)
    return dict(target=target, A=f"{fs_a}|{var_a}", B=f"{fs_b}|{var_b}", n_countries=len(pc),
                dMAE=m["d"].mean(), ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5),
                A_better=bool(np.percentile(boots, 97.5) < 0), B_better=bool(np.percentile(boots, 2.5) > 0))
