#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NB6b -- Angle 1 remediation: identifying what the JME survey "noise floor" can and cannot support
================================================================================================

Purpose
-------
NB6 estimated the irreducible noise of JME survey values with three estimators (A: analytic
sampling error, B: same-year replicate surveys, C: variogram nugget) and compared the resulting
floors with forecast errors.  Two problems were identified:

  (P1) A and B/C disagree by a factor 4-17 in variance, so the floor is not identified.
  (P2) At the 1-2y horizon the empirical floor *exceeds* the error it is meant to lower-bound
       (e.g. persistence-noise / persistence-MSE = 1.4-2.1 for severe wasting and wasting),
       which is logically impossible for a valid floor.

The most probable cause is that the nugget is dominated by CROSS-PROGRAMME, same-year pairs
(house effects, coverage and seasonal-timing differences) whereas the evaluated forecast pairs are
mostly consecutive surveys of the same programme.  This module tests that explanation directly and
replaces the single "floor" by a bounded interval.

Mapping of fixes to code
------------------------
  Fix 1  Persistence/model error split by programme type (decisive test) .. `kind_contrast_table`
  Fix 2  Same-programme nugget from the H5 regression (c0, beta) ......... `nugget_regression_table`
  Fix 3  Comparable replicates (fieldwork <= m months, footnote screen) .. `replicate_table`
  Fix 4  Error-correlation (rho) sensitivity of the persistence floor .... `floor_vs_error_table`
  Fix 5  Floor as an interval, validity flags, exploratory hypotheses .... `floor_interval_table`,
                                                                          `hypotheses_exploratory`
  Fix 7  Kalman baseline: wider kappa grid, drift, convergence flags ..... `run_kalman`
  Fix 8  Housekeeping: duplicate sources, unique-pair restatement, MAE ... `dedupe_sources`,
                                                                          `restated_headlines`
  Decision rule (pre-declared constants in `Config`) ..................... `decision_rule`

(Fix 6, anchoring the design effect on published DHS/MICS standard errors, requires external
documents and cannot be automated; see the printed note at the end of a run.)

Usage
-----
    python angle1_fixes.py --root /path/to/Project_malnutration          # full run (n_boot=2000)
    python angle1_fixes.py --root ... --fast                             # quick check
    %run angle1_fixes.py --root /content/drive/MyDrive/Project_malnutration   # Colab

Conventions
-----------
* All variances are in percentage-point^2 (JME prevalence is in percent).
* "Pair-level" quantities describe a pair of surveys: sigma^2_a + sigma^2_b.  "Per-survey" = half.
* All CIs are 95% percentile intervals from a COUNTRY-CLUSTERED bootstrap.
* Nothing is selected on test performance; every analysis choice is a constant in `Config`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import nnls

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)


# =============================================================================================
# 0. CONFIGURATION (all analysis choices live here and are fixed before looking at new results)
# =============================================================================================
@dataclass
class Config:
    # ---- paths -------------------------------------------------------------------------------
    root: str = os.environ.get("NB6_ROOT", "/content/drive/MyDrive/Project_malnutration")
    raw_rel: str = "dataset_files/JME_Database_March_2026_with_stunting.csv"
    pred_rel: Dict[str, str] = field(default_factory=lambda: {
        "nb02": "results_nb02_baseline_preds.csv",
        "nb03": "results_nb03_wb_preds.csv",
        "nb05": "results_nb05/predictions_all.csv",
    })
    out_rel: str = "results_nb06b"

    # ---- data ----------------------------------------------------------------------------------
    targets: Tuple[str, ...] = ("Severe Wasting", "Wasting", "Underweight", "Stunting")
    unit: float = 100.0              # prevalence unit (percent)
    n_cap: float = 100_000           # sample sizes above this are treated as erroneous
    p_min: float = 0.002             # clip for p in p(1-p)
    impute_n: bool = True            # impute missing/erroneous N with programme-family median
    max_gap: int = 15                # largest gap (years) in pair tables

    # Programme families.  KEYS ARE UPPER-CASED when applied.  Review against the JME documentation.
    # Heterogeneous / unknown sources go to "OTHER"; pairs involving OTHER or MIXED are labelled
    # "unclear" and are EXCLUDED from same-vs-cross contrasts (an OTHER-OTHER pair is not
    # evidence of a common programme).
    family_map: Dict[str, str] = field(default_factory=lambda: {
        "DHS": "DHS", "DHS-Style": "DHS", "CDHS": "DHS", "IDHS": "DHS", "SDHS": "DHS",
        "MICS": "MICS", "MICS-Style": "MICS",
        "MICS-DHS": "MIXED",
        "SMART": "SMART", "NNS": "NNS",
        "Admin": "ADMIN_SURV", "Surveillance": "ADMIN_SURV",
        "LSMS": "LSMS",
    })
    undefined_families: Tuple[str, ...] = ("OTHER", "MIXED")

    # Footnote tokens (single letters or "num:<k>") to exclude AFTER you have looked their meaning up
    # in the JME documentation.  Left empty on purpose: this code never interprets footnotes.
    footnote_exclude: Tuple[str, ...] = ()

    # ---- noise estimation -----------------------------------------------------------------------
    deff_grid: Tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
    deff_ref: float = 2.0
    h5_maxh: int = 3                              # max gap for the same/cross regression
    nugget_hmax_grid: Tuple[int, ...] = (2, 3, 5)  # sensitivity of the regression nugget to max gap
    repl_months: Tuple[int, ...] = (3, 6)          # fieldwork-midpoint proximity filters (months)
    b_ref_months: int = 3                          # reference filter used as "B comparable"
    min_rep_pairs: int = 8
    b_ref_min_pairs: int = 20                      # B reference must rest on at least this many pairs
    low_n_flag: int = 20                           # estimates on fewer pairs are flagged unstable
    min_pairs_kind: int = 15                       # min pairs per kind for contrasts
    rho_grid: Tuple[float, ...] = (0.0, 0.25, 0.5)

    # ---- evaluation ------------------------------------------------------------------------------
    bucket_bins: Tuple[int, ...] = (0, 2, 5, 100)
    bucket_labels: Tuple[str, ...] = ("1-2y", "3-5y", "6y+")
    min_countries: int = 10
    n_boot: int = 2000
    seed: int = 0
    primary_src: str = "nb02"                       # prediction file used for the decision rule
    primary_scheme: str = "temporal"
    m1_feature_set: str = "M1_Baseline"
    m1_variant: str = "Ridge[Δ]"

    # ---- Kalman (Fix 7) ------------------------------------------------------------------------------
    kf_origins: Tuple[int, ...] = (2008, 2011, 2014, 2017, 2020)
    kf_q_grid: Tuple[float, ...] = tuple(np.logspace(-4, -0.5, 14))
    kf_kappa_grid: Tuple[float, ...] = tuple(np.geomspace(0.125, 64.0, 10))  # NB6 grid: 0.25-4, edge hit
    kf_drift_grid: Tuple[float, ...] = (0.0, 0.5, 1.0)                     # multiplier on sub-regional drift
    kf_drift_prior_n: float = 10.0                                         # shrinkage of sub-region drift
    kf_min_train: int = 100
    kf_min_test: int = 15

    # ---- decision rule (pre-declared) ---------------------------------------------------------------------
    rule_nugget_ratio: float = 0.75      # same-programme nugget < ratio * all-pairs nugget
    rule_min_targets_hold: int = 2       # targets that must satisfy BOTH criteria
    rule_min_targets_null: int = 3       # targets with a credible NULL -> "no support"
    rule_null_margin: float = 0.5        # a null needs CI upper bound < margin * same-programme MSE

    @property
    def raw_path(self) -> str:
        return os.path.join(self.root, self.raw_rel)

    @property
    def out_dir(self) -> str:
        return os.path.join(self.root, self.out_rel)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================================
# 1. STATISTICAL UTILITIES (country-clustered bootstrap)
# =============================================================================================
def cluster_bootstrap(df: pd.DataFrame, cluster: str, cols: Sequence[str],
                      stat_fn: Callable[[np.ndarray], np.ndarray], n_boot: int, seed: int):
    """
    Cluster bootstrap for any function of cluster-summed quantities.

    `cols` are summed within cluster; a row count is appended as the LAST column.  `stat_fn`
    receives an array S whose last axis indexes [cols..., 'n'] and returns a scalar or vector
    (vectorised over leading axes).  Returns (estimate, lo, hi) with 95% percentile limits.
    Using the same `seed` and the same clusters yields identical resamples, hence paired CIs.
    """
    agg = df.groupby(cluster)[list(cols)].sum()
    agg["__n__"] = df.groupby(cluster).size()
    M = agg.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = np.asarray(stat_fn(M.sum(axis=0)), dtype=float)
        idx = np.random.default_rng(seed).integers(0, len(M), size=(n_boot, len(M)))
        boots = [np.asarray(stat_fn(M[idx[s:s + 400]].sum(axis=1)), dtype=float)
                 for s in range(0, n_boot, 400)]
    boot = np.concatenate(boots, axis=0)
    boot = np.where(np.isfinite(boot), boot, np.nan)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return est, lo, hi


def boot_estimator(groups: Dict[str, Tuple[np.ndarray, ...]],
                   est_fn: Callable[[List[np.ndarray]], np.ndarray], n_boot: int, seed: int):
    """Cluster bootstrap for estimators that need the raw per-cluster arrays (regressions etc.)."""
    keys = list(groups)
    n_arr = len(groups[keys[0]])

    def cat(ks):
        return [np.concatenate([groups[k][j] for k in ks]) for j in range(n_arr)]

    point = np.atleast_1d(np.asarray(est_fn(cat(keys)), dtype=float))
    rng = np.random.default_rng(seed)
    boots = np.full((n_boot, point.size), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        boots[b] = est_fn(cat([keys[i] for i in pick]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return point, lo, hi


# =============================================================================================
# 2. RAW DATA: metadata, sample sizes, fieldwork timing, footnotes
# =============================================================================================
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_TOKEN = re.compile(
    r"(?P<m>\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)|(?P<y>\b(?:19|20)\d{2}\b)",
    re.IGNORECASE)


def parse_fieldwork(s, year_fallback: int) -> Tuple[float, bool, bool]:
    """
    Parse a JME 'Fieldwork period' string into (midpoint in fractional years, known, crosses_year).

    Handles 'September,2022-February,2023', 'Oct-Dec 2010', 'June 2011', '2013', '2012-2013'.
    `known` is True only when month-level information is available.  Assumption (flagged by
    design): if months wrap (end month < start month) and ONE year is given, that year is taken to
    be the END year.  Unparseable strings fall back to mid-year of `Year*` with known=False.
    """
    fallback = (float(year_fallback) + 0.5, False, False)
    if not isinstance(s, str) or not s.strip():
        return fallback
    toks = []
    for mt in _TOKEN.finditer(s):
        if mt.lastgroup == "m":
            toks.append((mt.start(), "m", _MONTHS[mt.group("m")[:3].lower()]))
        else:
            toks.append((mt.start(), "y", int(mt.group("y"))))
    months = [(p, v) for p, k, v in toks if k == "m"]
    years = [(p, v) for p, k, v in toks if k == "y"]
    if not years:
        return fallback
    if not months:
        ys = [v for _, v in years]
        return ((min(ys) + max(ys)) / 2.0 + 0.5, False, len(set(ys)) > 1)

    def year_for(pos: int) -> int:
        after = [v for p, v in years if p > pos]
        return after[0] if after else [v for p, v in years if p < pos][-1]

    dated = [(year_for(p), m) for p, m in months]
    (y1, m1), (y2, m2) = dated[0], dated[-1]
    if (y2, m2) < (y1, m1):
        if y1 == y2:
            y1 -= 1
        else:
            return fallback
    t1, t2 = y1 + (m1 - 0.5) / 12.0, y2 + (m2 - 0.5) / 12.0
    return ((t1 + t2) / 2.0, True, y1 != y2)


def parse_footnote_tokens(values) -> frozenset:
    """
    Tokenise footnote strings WITHOUT interpreting them: letters become single-letter tokens
    ('rs' -> {'r','s'}), numbers become 'num:<k>' tokens.  Interpretation requires the JME docs.
    """
    toks = set()
    for v in values:
        if not isinstance(v, str) or not v.strip():
            continue
        for part in v.split():
            part = re.sub(r"\.0+$", "", part)
            toks.update(ch.lower() for ch in re.findall(r"[A-Za-z]", part))
            toks.update(f"num:{k}" for k in re.findall(r"\d+", part))
    return frozenset(toks)


def _find_n_col(columns: Sequence[str], key: str) -> Optional[str]:
    cand = [c for c in columns if key.lower() in c.lower() and "sample" in c.lower()]
    return cand[0] if cand else None


def load_raw(cfg: Config) -> pd.DataFrame:
    """Load the raw JME file and attach all survey metadata needed by the remediation."""
    raw = pd.read_csv(cfg.raw_path, low_memory=False)
    raw = raw.dropna(subset=["ISO code", "Year*"]).copy()
    raw["Year*"] = raw["Year*"].astype(int)
    raw = raw.reset_index(drop=True)
    raw["rid"] = raw.index

    # ---- programme and family -------------------------------------------------------------------
    src_col = next((c for c in raw.columns if c.lower().replace(" ", "") == "shortsource"), None)
    raw["src"] = raw[src_col].fillna("Unknown").astype(str).str.strip() if src_col else "Unknown"
    fmap = {k.upper(): v for k, v in cfg.family_map.items()}
    raw["family"] = raw["src"].str.upper().map(fmap).fillna("OTHER")
    raw["subr"] = (raw["United Nations Sub-Region"].fillna("NA").astype(str)
                   if "United Nations Sub-Region" in raw.columns else "NA")

    # ---- fieldwork timing ---------------------------------------------------------------------------
    fw = raw["Fieldwork period"] if "Fieldwork period" in raw.columns else pd.Series([None] * len(raw))
    parsed = [parse_fieldwork(s, y) for s, y in zip(fw, raw["Year*"])]
    raw["fw_mid"] = [p[0] for p in parsed]
    raw["fw_known"] = [p[1] for p in parsed]
    raw["fw_crosses_year"] = [p[2] for p in parsed]

    # ---- footnotes (tokenised, never interpreted) ----------------------------------------------------
    foot_cols = [c for c in raw.columns if "foot" in c.lower()]
    raw["fn_tokens"] = [parse_footnote_tokens(row) for row in raw[foot_cols].itertuples(index=False)] \
        if foot_cols else [frozenset()] * len(raw)
    excl = set(cfg.footnote_exclude)
    raw["flagged"] = [bool(t & excl) for t in raw["fn_tokens"]]

    # ---- sample sizes: one column per indicator (WHZ / WAZ / HAZ) -------------------------------------
    key = {"Severe Wasting": "WHZ", "Wasting": "WHZ", "Underweight": "WAZ", "Stunting": "HAZ"}
    for t in cfg.targets:
        col = _find_n_col(raw.columns, key[t])
        if col is None and t == "Stunting":
            col = _find_n_col(raw.columns, "WAZ")
            log(f"WARNING: no HAZ sample column; using WAZ as a proxy for {t}")
        if col is None:
            raise ValueError(f"No sample-size column found for {t}")
        n = raw[col] if raw[col].dtype.kind in "fi" else pd.to_numeric(
            raw[col].astype(str).str.replace(",", "").str.strip(), errors="coerce")
        bad = (n <= 0) | (n > cfg.n_cap)
        raw[f"N_{t}"] = n.where(~bad)
        raw[f"N_{t}_status"] = np.select(
            [n.isna(), bad, (n % 1) != 0], ["missing", "erroneous", "non-integer"], "ok")
        raw[f"N_{t}_imputed"] = raw[f"N_{t}"].isna()
        if cfg.impute_n:
            fam_med = raw.groupby("family")[f"N_{t}"].transform("median")
            raw[f"N_{t}"] = raw[f"N_{t}"].fillna(fam_med).fillna(raw[f"N_{t}"].median())
    return raw


def sample_size_audit(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Share of rows by sample-size status per indicator (documents how much of A rests on imputed N)."""
    return pd.concat({t: raw[f"N_{t}_status"].value_counts() for t in cfg.targets}, axis=1).fillna(0).astype(int)


def build_rows(raw: pd.DataFrame, cfg: Config) -> Dict[str, pd.DataFrame]:
    """Per-indicator tables of raw survey rows (duplicates kept)."""
    out = {}
    for t in cfg.targets:
        d = raw.loc[raw[t].notna(), ["rid", "ISO code", "Year*", "src", "family", "subr", t,
                                     f"N_{t}", f"N_{t}_imputed", "fw_mid", "fw_known", "flagged"]]
        d = d.rename(columns={t: "y", f"N_{t}": "n", f"N_{t}_imputed": "n_imp"})
        d = d[d["n"].notna()].copy()
        # prevalence in p(1-p) is the COUNTRY mean (not the survey's own value) to avoid correlating
        # the noise scale with the realised error
        d["p_ctry"] = (d.groupby("ISO code")["y"].transform("mean") / cfg.unit).clip(cfg.p_min, 1 - cfg.p_min)
        out[t] = d.reset_index(drop=True)
    return out


def row_var(d: pd.DataFrame, deff: float, unit: float) -> pd.Series:
    """Analytic sampling variance (pp^2) of ONE survey row."""
    return deff * d["p_ctry"] * (1 - d["p_ctry"]) / d["n"] * unit ** 2


def cell_var(d: pd.DataFrame, deff: float, unit: float) -> pd.Series:
    """Analytic variance of the country-year VALUE FED TO THE MODELS (mean of k duplicate rows)."""
    g = row_var(d, deff, unit).groupby([d["ISO code"], d["Year*"]])
    return g.sum() / g.count() ** 2


def build_cells(rows: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Per (country, year): tuple of programme families present and number of duplicate rows k."""
    return {t: d.groupby(["ISO code", "Year*"]).agg(
        fam=("family", lambda s: tuple(sorted(set(s)))), k=("y", "size")) for t, d in rows.items()}


# =============================================================================================
# 3. PAIR TABLE (raw rows) WITH PROGRAMME KIND AND TIMING
# =============================================================================================
def make_pair_table(d: pd.DataFrame, cfg: Config, drop_flagged: bool = False) -> pd.DataFrame:
    """
    All within-country pairs of raw rows with gap h <= max_gap.  Orientation is canonical
    (family_a <= family_b) so that mean differences are interpretable as house effects.
    kind: 'same' (same defined family), 'cross' (different defined families), 'unclear' otherwise.
    """
    if drop_flagged:
        d = d[~d["flagged"]]
    cols = ["rid", "ISO code", "Year*", "src", "family", "y", "n", "fw_mid", "fw_known", "flagged"]
    a = d[cols]
    m = a.merge(a, on="ISO code", suffixes=("_a", "_b"))
    m = m[m["rid_a"] < m["rid_b"]].copy()
    m["h"] = (m["Year*_a"] - m["Year*_b"]).abs()
    m = m[m["h"] <= cfg.max_gap]
    dup = ((m["h"] == 0) & (m["src_a"] == m["src_b"]) & (m["n_a"] == m["n_b"])
           & np.isclose(m["y_a"], m["y_b"]))                 # same survey listed twice
    m = m[~dup].copy()

    swap = m["family_a"] > m["family_b"]
    for c in ["src", "family", "y", "n", "fw_mid", "fw_known", "flagged"]:
        A, B = m[f"{c}_a"], m[f"{c}_b"]
        na, nb = A.where(~swap, B), B.where(~swap, A)
        m[f"{c}_a"], m[f"{c}_b"] = na, nb

    und = set(cfg.undefined_families)
    defined = ~m["family_a"].isin(und) & ~m["family_b"].isin(und)
    m["kind"] = np.where(~defined, "unclear", np.where(m["family_a"] == m["family_b"], "same", "cross"))
    m["d"] = m["y_a"] - m["y_b"]
    m["d2"] = m["d"] ** 2
    m["ds2"] = (np.sqrt(m["y_a"].clip(lower=0)) - np.sqrt(m["y_b"].clip(lower=0))) ** 2
    m["pbar"] = (m["y_a"] + m["y_b"]) / 2.0
    both_known = m["fw_known_a"].astype(bool) & m["fw_known_b"].astype(bool)
    m["fw_known_both"] = both_known
    m["dt_months"] = np.where(both_known, (m["fw_mid_a"] - m["fw_mid_b"]).abs() * 12.0, np.nan)
    m["flag_any"] = m["flagged_a"].astype(bool) | m["flagged_b"].astype(bool)
    return m[["ISO code", "h", "family_a", "family_b", "kind", "d", "d2", "ds2", "pbar",
              "dt_months", "fw_known_both", "flag_any", "rid_a", "rid_b"]].reset_index(drop=True)


def footnote_screen(rows: pd.DataFrame, pairs: pd.DataFrame, raw: pd.DataFrame, min_rows: int = 20,
                    max_h: int = 1) -> pd.DataFrame:
    """
    Descriptive screen (NOT an interpretation): for each footnote token, mean squared difference of
    short-gap pairs involving a row carrying the token vs pairs involving none.  Use it to decide
    which codes to look up first in the JME documentation before filling `Config.footnote_exclude`.
    """
    tok = raw.set_index("rid")["fn_tokens"].to_dict()
    p = pairs[pairs["h"] <= max_h].copy()
    ta = [tok.get(r, frozenset()) for r in p["rid_a"]]
    tb = [tok.get(r, frozenset()) for r in p["rid_b"]]
    p["tok_union"] = [a | b for a, b in zip(ta, tb)]
    freq: Dict[str, int] = {}
    for s in raw["fn_tokens"]:
        for k in s:
            freq[k] = freq.get(k, 0) + 1
    base = p.loc[p["tok_union"].map(len) == 0, "d2"]
    out = []
    for k, f in sorted(freq.items(), key=lambda kv: -kv[1]):
        if f < min_rows:
            continue
        has = p.loc[p["tok_union"].map(lambda s: k in s), "d2"]
        if len(has) < 10:
            continue
        out.append(dict(token=k, n_rows=f, n_pairs_with=len(has), msd_with=has.mean(),
                        msd_without_any_footnote=base.mean(), ratio=has.mean() / base.mean()))
    return pd.DataFrame(out)


# =============================================================================================
# 4. PREDICTION FILES: loading, de-duplication, unique-pair collapsing
# =============================================================================================
KEY = ["src_file", "scheme", "target", "feature_set", "variant", "ISO code", "Year_t", "Year_t1"]


def load_predictions(cfg: Config) -> pd.DataFrame:
    parts = []
    for k, rel in cfg.pred_rel.items():
        f = os.path.join(cfg.root, rel)
        if os.path.exists(f):
            x = pd.read_csv(f)
            x["src_file"] = k
            parts.append(x)
        else:
            log(f"missing prediction file: {f}")
    if not parts:
        raise FileNotFoundError("no prediction files found")
    return pd.concat(parts, ignore_index=True)


def dedupe_sources(preds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fix 8a.  NB3 re-runs M0/M1 with the same seeds as NB2, so identical blocks appear twice and
    inflate the number of apparently independent comparisons.  A (src_file, scheme, target,
    feature_set, variant) block is dropped if its content hash equals that of an earlier source.
    NOTE: an identical block is analysed once, under the EARLIEST source; dropped blocks are listed in
    00_duplicate_blocks_dropped.csv so nothing disappears silently.
    """
    def block_hash(g: pd.DataFrame) -> str:
        z = g.sort_values(["split", "ISO code", "Year_t", "Year_t1"])[
            ["split", "ISO code", "Year_t", "Year_t1", "y_pred"]].round(6)
        return hashlib.md5(pd.util.hash_pandas_object(z, index=False).values.tobytes()).hexdigest()

    seen: Dict[Tuple, str] = {}
    drop_rows, report = [], []
    order = list(dict.fromkeys(preds["src_file"]))
    for src in order:
        for key, g in preds[preds["src_file"] == src].groupby(["scheme", "target", "feature_set", "variant"]):
            h = block_hash(g)
            if key in seen and seen[key][0] == h:
                drop_rows.append(g.index)
                report.append(dict(src_file=src, duplicate_of=seen[key][1], scheme=key[0], target=key[1],
                                   feature_set=key[2], variant=key[3], n_rows=len(g)))
            else:
                seen.setdefault(key, (h, src))
    rep = pd.DataFrame(report)
    if drop_rows:
        preds = preds.drop(index=np.concatenate([np.asarray(ix) for ix in drop_rows]))
    return preds, rep


def headline_mask(d: pd.DataFrame) -> pd.Series:
    """Pre-declared headline variants (mal_pipeline.PRIMARY); no best-of-N selection."""
    base_sets = {"M1_Baseline", "M4_Base+WB", "M5_Base+FS", "M6_Full"}
    wb = d["feature_set"].isin(base_sets)
    return (d["variant"].isin(["Naive", "Drift", "LocalLevel", "KF"])
            | (wb & d["variant"].isin(["Ridge[Δ]", "RF[Δ]"]))
            | (~wb & d["variant"].isin(["Ridge", "RF"])))


def collapse_pairs(preds: pd.DataFrame, cfg: Config, mask_fn=headline_mask) -> pd.DataFrame:
    """
    Fix 8b.  Collapse repeated scoring (rolling origins / spatial seeds) to ONE record per unique
    (t -> t+1) pair per (file, scheme, target, feature set, variant).  Repeated scoring over-weights
    long horizons (mean horizon 6.0 row-weighted vs 4.6 unique in nb02/temporal).
    """
    d = preds[mask_fn(preds)].copy()
    d["Year_t"], d["Year_t1"] = d["Year_t"].astype(int), d["Year_t1"].astype(int)
    d["se"] = (d["y_true"] - d["y_pred"]) ** 2
    d["ae"] = (d["y_true"] - d["y_pred"]).abs()
    d["se_naive"] = (d["y_true"] - d["y_naive"]) ** 2
    d["ae_naive"] = (d["y_true"] - d["y_naive"]).abs()
    out = d.groupby(KEY, as_index=False).agg(
        se=("se", "mean"), ae=("ae", "mean"), se_naive=("se_naive", "mean"), ae_naive=("ae_naive", "mean"),
        horizon=("horizon", "first"), y_true=("y_true", "first"), y_naive=("y_naive", "first"),
        n_origins=("se", "size"))
    out["h_bucket"] = pd.cut(out["horizon"], bins=list(cfg.bucket_bins), labels=list(cfg.bucket_labels))
    return out


def horizon_mix_audit(preds: pd.DataFrame) -> pd.DataFrame:
    """Row-weighted vs unique-pair horizon mix (documents the repeated-scoring distortion)."""
    nv = preds[preds["variant"] == "Naive"]
    rows = []
    for (s, sc), g in nv.groupby(["src_file", "scheme"]):
        u = g.drop_duplicates(["target", "ISO code", "Year_t", "Year_t1"])
        rows.append(dict(src_file=s, scheme=sc, rows=len(g), unique_pairs=len(u),
                         mean_h_rows=g["horizon"].mean(), mean_h_unique=u["horizon"].mean()))
    return pd.DataFrame(rows)


def cell_kind(fa, fb, undefined: set) -> str:
    """Programme kind of an EVALUATED pair, from the families present in its two country-year cells."""
    if not (isinstance(fa, tuple) and isinstance(fb, tuple)):
        return "unclear"
    if any(f in undefined for f in fa + fb):
        return "unclear"
    if len(fa) > 1 or len(fb) > 1:
        return "multi"
    return "same" if fa == fb else "cross"


def attach_cell_info(pp: pd.DataFrame, cells: Dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    und = set(cfg.undefined_families)
    parts = []
    for t, g in pp.groupby("target"):
        g = g.copy()
        c = cells[t]
        mi_t = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t"]])
        mi_1 = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t1"]])
        ft, f1 = c["fam"].reindex(mi_t).values, c["fam"].reindex(mi_1).values
        g["k_t"], g["k_t1"] = c["k"].reindex(mi_t).values, c["k"].reindex(mi_1).values
        g["kind"] = [cell_kind(a, b, und) for a, b in zip(ft, f1)]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


# =============================================================================================
# 5. FIX 1 -- DOES PERSISTENCE ERROR DIFFER BY PROGRAMME TYPE?  (the decisive test)
# =============================================================================================
def kind_counts(ppk: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Number of evaluated (unique) persistence pairs by programme kind, target and horizon bucket."""
    base = ppk[(ppk["scheme"] == cfg.primary_scheme) & (ppk["variant"] == "Naive")]
    rows = []
    for (src, t), g in base.groupby(["src_file", "target"]):
        for b in list(cfg.bucket_labels) + ["All"]:
            gg = g if b == "All" else g[g["h_bucket"] == b]
            vc = gg["kind"].value_counts()
            rows.append(dict(src_file=src, target=t, bucket=b, n=len(gg),
                             **{f"n_{k}": int(vc.get(k, 0)) for k in ["same", "cross", "multi", "unclear"]},
                             share_cross=vc.get("cross", 0) / max(len(gg), 1)))
    return pd.DataFrame(rows)


def _adjusted_cross_effect(g: pd.DataFrame, metric: str, cfg: Config):
    """OLS coefficient on 'cross' in  err ~ 1 + cross + h + level  (cluster-bootstrap CI)."""
    groups = {iso: (x[metric].values, (x["kind"] == "cross").values.astype(float),
                    x["horizon"].values.astype(float), x["y_naive"].values.astype(float))
              for iso, x in g.groupby("ISO code")}

    def est(a):
        y, c, h, lv = a
        X = np.column_stack([np.ones_like(y), c, h, lv])
        if np.linalg.matrix_rank(X) < 4:
            return np.array([np.nan])
        return np.array([np.linalg.lstsq(X, y, rcond=None)[0][1]])

    p, lo, hi = boot_estimator(groups, est, max(200, cfg.n_boot // 4), cfg.seed)
    return float(p[0]), float(lo[0]), float(hi[0])


def kind_contrast_table(ppk: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Error of persistence (and of the M1 model) for same-programme vs cross-programme consecutive
    surveys, by horizon bucket, with country-clustered CIs on the difference and ratio, plus a
    covariate-adjusted effect (controls for horizon and prevalence level, which differ by kind).
    """
    predictors = {"persistence": ("M0_Naive", "Naive"), "M1": (cfg.m1_feature_set, cfg.m1_variant)}
    metrics = {"MSE": "se", "MAE": "ae"}
    rows = []
    sub = ppk[ppk["scheme"] == cfg.primary_scheme]
    for (src, t), g_t in sub.groupby(["src_file", "target"]):
        for pname, (fs, var) in predictors.items():
            g_p = g_t[(g_t["feature_set"] == fs) & (g_t["variant"] == var) & g_t["kind"].isin(["same", "cross"])]
            for b in list(cfg.bucket_labels) + ["All"]:
                g = g_p if b == "All" else g_p[g_p["h_bucket"] == b]
                ns, nc = int((g["kind"] == "same").sum()), int((g["kind"] == "cross").sum())
                for mname, col in metrics.items():
                    rec = dict(src_file=src, target=t, predictor=pname, bucket=b, metric=mname,
                               n_same=ns, n_cross=nc,
                               n_ctry_same=g.loc[g["kind"] == "same", "ISO code"].nunique(),
                               n_ctry_cross=g.loc[g["kind"] == "cross", "ISO code"].nunique(),
                               mean_h_same=g.loc[g["kind"] == "same", "horizon"].mean(),
                               mean_h_cross=g.loc[g["kind"] == "cross", "horizon"].mean(),
                               mean_level_same=g.loc[g["kind"] == "same", "y_naive"].mean(),
                               mean_level_cross=g.loc[g["kind"] == "cross", "y_naive"].mean())
                    if min(ns, nc) < cfg.min_pairs_kind or g["ISO code"].nunique() < cfg.min_countries:
                        rec["note"] = "insufficient pairs"
                        rows.append(rec)
                        continue
                    z = g.assign(xs=g[col] * (g["kind"] == "same"), cs=(g["kind"] == "same").astype(float),
                                 xc=g[col] * (g["kind"] == "cross"), cc=(g["kind"] == "cross").astype(float))
                    cols = ["xs", "cs", "xc", "cc"]
                    for nm, fn in (("same", lambda S: S[..., 0] / S[..., 1]),
                                   ("cross", lambda S: S[..., 2] / S[..., 3]),
                                   ("diff", lambda S: S[..., 2] / S[..., 3] - S[..., 0] / S[..., 1]),
                                   ("ratio", lambda S: (S[..., 2] / S[..., 3]) / (S[..., 0] / S[..., 1]))):
                        e, lo, hi = cluster_bootstrap(z, "ISO code", cols, fn, cfg.n_boot, cfg.seed)
                        rec[nm], rec[f"{nm}_lo"], rec[f"{nm}_hi"] = float(e), float(lo), float(hi)
                    a, alo, ahi = _adjusted_cross_effect(g, col, cfg)
                    rec.update(adj_diff=a, adj_lo=alo, adj_hi=ahi, cross_higher=bool(rec["diff_lo"] > 0),
                               adj_cross_higher=bool(alo > 0))
                    rows.append(rec)
    return pd.DataFrame(rows)


# =============================================================================================
# 6. FIX 2 -- NUGGET BY PROGRAMME KIND (same-programme intercept) AND NB6-STYLE ALL-PAIRS NUGGET
# =============================================================================================
def nugget_regression_table(pairs: Dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    """
    E[Delta^2] = c0 + c1*h + c2*h^2 + beta*cross  on pairs with gap <= hmax.
      c0          : pair-level nugget for SAME-programme pairs (sigma^2_a + sigma^2_b, no house effect)
      beta        : excess squared difference of cross-programme pairs (house effect + coverage + timing)
      c0 + beta   : pair-level discrepancy of cross-programme pairs at h -> 0
    Estimated on the raw scale and on the sqrt scale (delta-method back-transform 4*pbar).
    CAUTION: same-programme pairs at h = 0 are very rare, so c0 is an extrapolation from h = 1..hmax.
    """
    rows = []
    for t, P0 in pairs.items():
        for hmax in cfg.nugget_hmax_grid:
            P = P0[(P0["h"] <= hmax) & P0["kind"].isin(["same", "cross"])]
            if P["kind"].nunique() < 2:
                continue
            for scale in ("raw", "sqrt"):
                resp = "d2" if scale == "raw" else "ds2"
                mult = 1.0 if scale == "raw" else 4.0 * P["pbar"].mean()
                groups = {iso: (g["h"].values.astype(float), g[resp].values,
                                (g["kind"] == "cross").values.astype(float))
                          for iso, g in P.groupby("ISO code")}

                def est(a, mult=mult):
                    h, y, x = a
                    X = np.column_stack([np.ones_like(h), h, h ** 2, x])
                    if np.linalg.matrix_rank(X) < 4:
                        return np.full(3, np.nan)
                    b = np.linalg.lstsq(X, y, rcond=None)[0]
                    return mult * np.array([b[0], b[3], b[0] + b[3]])

                pt, lo, hi = boot_estimator(groups, est, cfg.n_boot, cfg.seed)
                n_same, n_cross = int((P["kind"] == "same").sum()), int((P["kind"] == "cross").sum())
                n_same_h0 = int(((P["kind"] == "same") & (P["h"] == 0)).sum())
                rows.append(dict(
                    target=t, hmax=hmax, scale=scale, n_pairs=len(P), n_same=n_same, n_cross=n_cross,
                    n_same_h0=n_same_h0, n_countries=P["ISO code"].nunique(),
                    c0_same=pt[0], c0_same_lo=lo[0], c0_same_hi=hi[0],
                    beta_cross=pt[1], beta_lo=lo[1], beta_hi=hi[1],
                    c0_cross=pt[2], c0_cross_lo=lo[2], c0_cross_hi=hi[2],
                    sigma_same=np.sqrt(max(pt[0], 0.0) / 2.0), sigma_cross=np.sqrt(max(pt[2], 0.0) / 2.0),
                    c0_same_negative=bool(pt[0] < 0)))
    return pd.DataFrame(rows)


def _fit_nnls(h: np.ndarray, d2: np.ndarray) -> np.ndarray:
    w = 1.0 / (1.0 + h) ** 2
    X = np.column_stack([np.ones_like(h), h, h ** 2]) * np.sqrt(w)[:, None]
    return nnls(X, d2 * np.sqrt(w))[0]


def nnls_nugget_all_pairs(pairs: Dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    """NB6's C estimator (NNLS quadratic variogram on ALL pairs, any programme) for side-by-side comparison."""
    rows = []
    for t, P in pairs.items():
        groups = {iso: (g["h"].values.astype(float), g["d2"].values) for iso, g in P.groupby("ISO code")}
        est = lambda a: np.array([_fit_nnls(a[0], a[1])[0]])
        pt, lo, hi = boot_estimator(groups, est, cfg.n_boot, cfg.seed)
        rows.append(dict(target=t, n_pairs=len(P), c0_all=pt[0], c0_all_lo=lo[0], c0_all_hi=hi[0],
                         sigma_all=np.sqrt(pt[0] / 2.0)))
    return pd.DataFrame(rows)


# =============================================================================================
# 7. FIX 3 -- COMPARABLE REPLICATES (timing, programme, footnote screens)
# =============================================================================================
def _within_var(d: np.ndarray, lab: np.ndarray) -> float:
    """
    Variance of pair differences around their programme-pair mean (cross pairs, label >= 0).
    Same-programme pairs (label = -1) are NOT centred: by symmetry their mean difference is 0.
    """
    n = len(d)
    if n == 0:
        return np.nan
    cross = lab >= 0
    resid = d.copy()
    n_groups = 0
    if cross.any():
        cnt = np.bincount(lab[cross])
        mean = np.bincount(lab[cross], weights=d[cross]) / np.maximum(cnt, 1)
        resid[cross] = d[cross] - mean[lab[cross]]
        n_groups = int((cnt > 0).sum())
    dof = n - n_groups
    return float((resid ** 2).sum() / dof) if dof > 0 else np.nan


def replicate_table(pairs: Dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    """
    Re-estimate B (pair-level variance of near-simultaneous surveys) on progressively more comparable
    pairs.  A pair is "near-simultaneous" if it has the same Year* (h = 0) or adjacent years whose
    fieldwork midpoints are within m months.  Reports 'cross', 'same' and 'both' kinds separately.
    """
    rows = []
    for t, P in pairs.items():
        base = P["kind"].isin(["same", "cross"])
        flt = [("h0_all_defined", (P["h"] == 0) & base),
               ("h0_fieldwork_known", (P["h"] == 0) & base & P["fw_known_both"])]
        for m in cfg.repl_months:
            close = P["fw_known_both"] & (P["dt_months"] <= m)
            flt.append((f"h0_mid<={m}m", (P["h"] == 0) & base & close))
            flt.append((f"h<=1_mid<={m}m", (P["h"] <= 1) & base & close))
        if cfg.footnote_exclude:
            flt.append(("h0_no_flagged_footnotes", (P["h"] == 0) & base & ~P["flag_any"]))
        for fname, mask in flt:
            for kind in ("cross", "same", "both"):
                r = P[mask] if kind == "both" else P[mask & (P["kind"] == kind)]
                rec = dict(target=t, filter=fname, kind=kind, n_pairs=len(r), n_countries=r["ISO code"].nunique())
                if len(r) < cfg.min_rep_pairs or r["ISO code"].nunique() < 5:
                    rec["note"] = "too few pairs"
                    rows.append(rec)
                    continue
                pl = (r["family_a"] + "|" + r["family_b"]).where(r["kind"] == "cross")
                codes = pd.Series(pd.factorize(pl)[0], index=r.index).where(pl.notna(), -1).astype(int)
                groups = {iso: (g["d"].values, codes.loc[g.index].values) for iso, g in r.groupby("ISO code")}
                pt, lo, hi = boot_estimator(groups, lambda a: np.array([_within_var(a[0], a[1])]),
                                            cfg.n_boot, cfg.seed)
                msd = float((r["d"] ** 2).mean())
                rec["low_n"] = bool(len(r) < cfg.low_n_flag)
                rec.update(var_pair=pt[0], var_pair_lo=lo[0], var_pair_hi=hi[0],
                           sigma2_per_survey=pt[0] / 2.0, msd_incl_house=msd,
                           house_share=1.0 - pt[0] / msd if msd > 0 else np.nan,
                           mean_dt_months=r["dt_months"].mean(), ci_ratio=hi[0] / lo[0] if lo[0] > 0 else np.nan)
                rows.append(rec)
    return pd.DataFrame(rows)


def pick_b_reference(rep: pd.DataFrame, target: str, cfg: Config) -> Tuple[float, str]:
    """Reference B (per-survey sigma^2): near-simultaneous pairs, close fieldwork, both kinds, n >= b_ref_min_pairs."""
    r = rep[(rep["target"] == target) & (rep["kind"] == "both") & rep["sigma2_per_survey"].notna()
            & (rep["n_pairs"] >= cfg.b_ref_min_pairs)]
    for name in (f"h<=1_mid<={cfg.b_ref_months}m", f"h0_mid<={cfg.b_ref_months}m",
                 "h0_fieldwork_known", "h0_all_defined"):
        q = r[r["filter"] == name]
        if len(q):
            return float(q["sigma2_per_survey"].iloc[0]), name
    return np.nan, "none"


# =============================================================================================
# 8. FIX 4 / FIX 5 -- FLOORS vs ERRORS WITH RHO SENSITIVITY; FLOOR AS AN INTERVAL
# =============================================================================================
def attach_floors(pp: pd.DataFrame, rows: Dict[str, pd.DataFrame], scalar_sig2: Dict[str, Dict[str, float]],
                  cfg: Config) -> pd.DataFrame:
    """
    Per evaluated pair floors (pp^2) for every noise SOURCE:
      A_d<deff>  : analytic, cell variance at each deff (cells averaging k rows have variance sum/k^2)
      B_comp, C_same, C_all : empirical per-survey sigma^2 divided by k (independent duplicates)
    model floor  fl__<s>        = v(t+1)
    persistence  pf__<s>__r<rho> = v(t) + v(t+1) - 2*rho*sqrt(v(t) v(t+1))
    """
    parts = []
    for t, g in pp.groupby("target"):
        g = g.copy()
        d = rows[t]
        mi_t = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t"]])
        mi_1 = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t1"]])
        sources = {}
        for deff in cfg.deff_grid:
            cv = cell_var(d, deff, cfg.unit)
            sources[f"A_d{deff:g}"] = (cv.reindex(mi_t).values, cv.reindex(mi_1).values)
        for s, sig2 in scalar_sig2.get(t, {}).items():
            if np.isfinite(sig2):
                sources[s] = (sig2 / g["k_t"].values, sig2 / g["k_t1"].values)
        for s, (v0, v1) in sources.items():
            g[f"fl__{s}"] = v1
            for rho in cfg.rho_grid:
                g[f"pf__{s}__r{rho:g}"] = v0 + v1 - 2.0 * rho * np.sqrt(v0 * v1)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def floor_vs_error_table(ppf: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Noise share = floor / error, per source, rho and horizon bucket, for persistence and for M1.
    `invalid` flags a share > 1 (a floor above the error it should bound); `invalid_strict` flags a
    bootstrap CI lying entirely above 1.
    """
    out = []
    sub = ppf[(ppf["scheme"] == cfg.primary_scheme) & (ppf["feature_set"] == cfg.m1_feature_set)
              & (ppf["variant"] == cfg.m1_variant)]
    fcols = [c for c in sub.columns if c.startswith(("fl__", "pf__"))]
    for (src, t), g_t in sub.groupby(["src_file", "target"]):
        for b in list(cfg.bucket_labels) + ["All"]:
            g = g_t if b == "All" else g_t[g_t["h_bucket"] == b]
            use = [c for c in fcols if g[c].notna().mean() >= 0.95]
            g = g.dropna(subset=use)
            if g["ISO code"].nunique() < cfg.min_countries or not use:
                continue
            cols = ["se_naive", "se"] + use                # S indices: 0 naive MSE, 1 model MSE, 2.. floors

            def stat(S):
                num = np.stack([S[..., 2 + i] for i in range(len(use))], axis=-1)
                den = np.stack([S[..., 0] if u.startswith("pf__") else S[..., 1] for u in use], axis=-1)
                return num / den

            est, lo, hi = cluster_bootstrap(g, "ISO code", cols, stat, cfg.n_boot, cfg.seed)
            n = len(g)
            mse_naive, mse_model = g["se_naive"].mean(), g["se"].mean()
            for i, u in enumerate(use):
                kind = "persistence" if u.startswith("pf__") else "model"
                source = u.split("__")[1]
                rho = float(u.split("__r")[1]) if kind == "persistence" else np.nan
                out.append(dict(src_file=src, target=t, bucket=b, kind=kind, source=source, rho=rho, n_pairs=n,
                                error_mean=mse_naive if kind == "persistence" else mse_model,
                                floor_mean=g[u].mean(), share=est[i], share_lo=lo[i], share_hi=hi[i],
                                invalid=bool(est[i] > 1.0), invalid_strict=bool(lo[i] > 1.0)))
    return pd.DataFrame(out)


def floor_interval_table(fve: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Fix 5.  Replace the single "empirical floor" by an interval: the persistence-noise share at
    rho = 0 ranges from the sampling-only (A) lower end to the highest empirical source.  Reports
    which sources give shares above 1 (invalid for these pairs).
    """
    rows = []
    p = fve[(fve["kind"] == "persistence") & (fve["rho"] == 0.0)]
    for (src, t, b), g in p.groupby(["src_file", "target", "bucket"]):
        lo_row, hi_row = g.loc[g["share"].idxmin()], g.loc[g["share"].idxmax()]
        a = g[g["source"].str.startswith("A_")]
        rows.append(dict(src_file=src, target=t, bucket=b, n_pairs=int(g["n_pairs"].iloc[0]),
                         persistence_mse=g["error_mean"].iloc[0],
                         share_min=lo_row["share"], source_min=lo_row["source"],
                         share_max=hi_row["share"], source_max=hi_row["source"],
                         share_A_deff1=a.loc[a["source"] == "A_d1", "share"].max(),
                         share_A_deff3=a.loc[a["source"] == "A_d3", "share"].max(),
                         sources_invalid=",".join(sorted(g.loc[g["invalid"], "source"])),
                         width=hi_row["share"] - lo_row["share"]))
    return pd.DataFrame(rows)


def floor_bounds_table(a_tab: pd.DataFrame, rep: pd.DataFrame, nug: pd.DataFrame, nnls_tab: pd.DataFrame,
                       cfg: Config) -> pd.DataFrame:
    """Per-survey sigma^2 (pp^2) from every estimator side by side, with the implied design effect."""
    rows = []
    for t in cfg.targets:
        rec = dict(target=t)
        for deff in cfg.deff_grid:
            v = a_tab[(a_tab["target"] == t) & (a_tab["deff"] == deff)]
            rec[f"A_deff{deff:g}"] = float(v["rms_se_sq"].iloc[0]) if len(v) else np.nan
        b, bname = pick_b_reference(rep, t, cfg)
        rec["B_comparable"], rec["B_filter"] = b, bname
        b_all = rep[(rep["target"] == t) & (rep["filter"] == "h0_all_defined") & (rep["kind"] == "both")]
        rec["B_h0_all"] = float(b_all["sigma2_per_survey"].iloc[0]) if len(b_all) and "sigma2_per_survey" in b_all else np.nan
        n = nug[(nug["target"] == t) & (nug["hmax"] == cfg.h5_maxh) & (nug["scale"] == "raw")]
        rec["C_same_prog"] = float(max(n["c0_same"].iloc[0], 0.0) / 2.0) if len(n) else np.nan
        rec["C_cross_prog"] = float(max(n["c0_cross"].iloc[0], 0.0) / 2.0) if len(n) else np.nan
        nn = nnls_tab[nnls_tab["target"] == t]
        rec["C_all_pairs_nnls"] = float(nn["c0_all"].iloc[0] / 2.0) if len(nn) else np.nan
        a1 = rec.get("A_deff1", np.nan)
        for k in ("B_comparable", "B_h0_all", "C_same_prog", "C_all_pairs_nnls"):
            rec[f"implied_deff_{k}"] = rec[k] / a1 if a1 and np.isfinite(a1) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def analytic_table(rows: Dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    out = []
    for t, d in rows.items():
        for deff in cfg.deff_grid:
            v = row_var(d, deff, cfg.unit)
            out.append(dict(target=t, deff=deff, n_rows=len(d), median_se=np.sqrt(v.median()),
                            rms_se=np.sqrt(v.mean()), rms_se_sq=v.mean(),
                            share_n_imputed=float(d["n_imp"].mean())))
    return pd.DataFrame(out)


# =============================================================================================
# 9. HYPOTHESES (EXPLORATORY) AND PRE-DECLARED DECISION RULE
# =============================================================================================
def hypotheses_exploratory(fve: pd.DataFrame, nug: pd.DataFrame, kind_tbl: pd.DataFrame,
                           cfg: Config) -> pd.DataFrame:
    """
    Re-statement of the NB6 hypotheses WITHOUT pass/fail verdicts that depend on a single floor.
    H1 : persistence-noise share at 1-2y reported at BOTH ends of the floor interval.
    H4 : dropped (reducible error = MSE - floor cannot fail and includes true change).
    H5 : cross-programme excess squared difference (beta) with its full CI, plus the direct
         same-vs-cross error contrast from `kind_contrast_table`.
    All hypotheses are labelled EXPLORATORY: they were formulated after earlier runs.
    """
    rows = []
    p = fve[(fve["kind"] == "persistence") & (fve["rho"] == 0.0) & (fve["bucket"] == "1-2y")]
    for (src, t), g in p.groupby(["src_file", "target"]):
        lo, hi = g.loc[g["share"].idxmin()], g.loc[g["share"].idxmax()]
        verdict = (f"floor-dependent: {lo['share']:.2f} ({lo['source']}) to {hi['share']:.2f} ({hi['source']})"
                   + ("; upper end > 1 => invalid for these pairs" if hi["share"] > 1 else ""))
        rows.append(dict(H="H1", src_file=src, target=t, statistic="persistence-noise share at 1-2y (rho=0)",
                         value=hi["share"], ci_lo=hi["share_lo"], ci_hi=hi["share_hi"], status="exploratory",
                         verdict=verdict))
    n = nug[(nug["hmax"] == cfg.h5_maxh) & (nug["scale"] == "raw")]
    for _, r in n.iterrows():
        rows.append(dict(H="H5a", src_file="-", target=r["target"],
                         statistic="beta: excess pair-level squared difference, cross vs same programme (pp^2)",
                         value=r["beta_cross"], ci_lo=r["beta_lo"], ci_hi=r["beta_hi"], status="exploratory",
                         verdict="CI excludes 0" if r["beta_lo"] > 0 else "CI includes 0"))
    k = kind_tbl[(kind_tbl["predictor"] == "persistence") & (kind_tbl["metric"] == "MSE")
                 & (kind_tbl["bucket"] == "1-2y") & kind_tbl["diff"].notna()]
    for _, r in k.iterrows():
        rows.append(dict(H="H5b", src_file=r["src_file"], target=r["target"],
                         statistic="persistence MSE at 1-2y: cross minus same programme (pp^2)",
                         value=r["diff"], ci_lo=r["diff_lo"], ci_hi=r["diff_hi"], status="exploratory",
                         verdict=("cross higher (CI excludes 0)" if r["diff_lo"] > 0 else
                                  "same higher (CI excludes 0)" if r["diff_hi"] < 0 else "no clear difference")))
    return pd.DataFrame(rows)


def decision_rule(kind_tbl: pd.DataFrame, nug: pd.DataFrame, nnls_tab: pd.DataFrame, cfg: Config) -> Tuple[str, pd.DataFrame]:
    """
    Pre-declared rule (constants in Config).  Per target (primary source, persistence, MSE, 1-2y):
      HOLDS  if the cross-minus-same contrast CI excludes 0 (positive) AND the same-programme
             nugget c0 < rule_nugget_ratio * the all-pairs nugget.
      NULL   if the contrast CI includes 0 AND its upper limit is below rule_null_margin x the
             same-programme MSE, i.e. a LARGE house effect is ruled out.  A CI that includes 0 but is
             too wide to rule out a large effect is low power, not evidence of absence.
    Overall:  >= rule_min_targets_hold targets HOLD          -> HOUSE-EFFECT STORY HOLDS
              >= rule_min_targets_null targets with a NULL   -> NO SUPPORT FOR A FLOOR STORY
              otherwise                                      -> INCONCLUSIVE (report ranges, move on)
    """
    k = kind_tbl[(kind_tbl["src_file"] == cfg.primary_src) & (kind_tbl["predictor"] == "persistence")
                 & (kind_tbl["metric"] == "MSE") & (kind_tbl["bucket"] == "1-2y")]
    n = nug[(nug["hmax"] == cfg.h5_maxh) & (nug["scale"] == "raw")]
    recs = []
    for t in cfg.targets:
        kr, nr, ar = k[k["target"] == t], n[n["target"] == t], nnls_tab[nnls_tab["target"] == t]
        if kr.empty or "diff" not in kr or kr["diff"].isna().all() or nr.empty or ar.empty:
            recs.append(dict(target=t, status="insufficient data"))
            continue
        kr, nr, ar = kr.iloc[0], nr.iloc[0], ar.iloc[0]
        cross_higher = bool(kr["diff_lo"] > 0)
        # a credible null must include 0 AND rule out a large effect (otherwise: low power, not "no effect")
        null_ci = bool(kr["diff_lo"] <= 0 <= kr["diff_hi"] and kr["diff_hi"] < cfg.rule_null_margin * kr["same"])
        same_lower = bool(nr["c0_same"] < cfg.rule_nugget_ratio * ar["c0_all"])
        recs.append(dict(target=t, status="ok", contrast=kr["diff"], contrast_lo=kr["diff_lo"],
                         contrast_hi=kr["diff_hi"], c0_same=nr["c0_same"], c0_all=ar["c0_all"],
                         cross_higher=cross_higher, same_nugget_lower=same_lower,
                         holds=cross_higher and same_lower, null_contrast=null_ci))
    tab = pd.DataFrame(recs)
    ok = tab[tab["status"] == "ok"]
    if len(ok) < 3:
        return "INSUFFICIENT DATA (fewer than 3 targets testable)", tab
    if int(ok["holds"].sum()) >= cfg.rule_min_targets_hold:
        verdict = "BRANCH 1 - HOUSE-EFFECT STORY HOLDS: keep Angle 1 as a short survey-discrepancy section; add survey-switch/programme features to Angle 2."
    elif int(ok["null_contrast"].sum()) >= cfg.rule_min_targets_null:
        verdict = "BRANCH 2 - NO SUPPORT: do not claim a noise floor; demote Angle 1 to a bounded appendix (A..B range)."
    else:
        verdict = ("BRANCH 3 - INCONCLUSIVE (low power or mixed): report the ranges as they are and move on "
                   "to Angle 2 (stop rule).")
    return verdict, tab


# =============================================================================================
# 10. FIX 7 -- NOISE-AWARE KALMAN BASELINE (wider grid, drift, convergence diagnostics)
# =============================================================================================
def kalman_cells(d: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Country-year cells (duplicates averaged, as NB1) with a CAUSAL prevalence scale for R_k."""
    c = (d.groupby(["ISO code", "Year*"])
         .agg(y=("y", "mean"), k=("y", "size"), inv_n=("n", lambda s: (1.0 / s).mean()), subr=("subr", "first"))
         .reset_index().sort_values(["ISO code", "Year*"]).reset_index(drop=True))
    p = (c.groupby("ISO code")["y"].transform(lambda s: s.expanding().mean()) / cfg.unit).clip(cfg.p_min, 1 - cfg.p_min)
    c["r0"] = cfg.deff_ref * p * (1 - p) * c["inv_n"] / c["k"] * cfg.unit ** 2
    return c


def kf_filter(iso, yr, y, r0, dr, mult, q, kappa, mu0, P0) -> np.ndarray:
    """
    Forward local-level filter with optional drift.
        predict:  m += mult*drift*dt ;  P += q*dt*max(m, 0.5)^2        (multiplicative process noise)
        update :  K = P/(P + kappa*R0) ; m += K*(y - m) ; P *= (1-K)
    Strictly causal: the state at cell i depends only on cells <= i of the same country.
    """
    n = len(y)
    out = [0.0] * n
    prev, m, P = None, 0.0, 0.0
    for i in range(n):
        if iso[i] != prev:
            m, P, prev = mu0, P0, iso[i]
        else:
            dt = yr[i] - yr[i - 1]
            m += mult * dr[i] * dt
            P += q * dt * max(m, 0.5) ** 2
        r = kappa * r0[i]
        K = P / (P + r)
        m += K * (y[i] - m)
        P *= (1.0 - K)
        out[i] = m
    return np.array(out)


def run_kalman(rows: Dict[str, pd.DataFrame], cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rolling-origin evaluation identical to mal_pipeline.temporal_splits.  Per (target, origin) the
    process-noise q, observation-noise multiplier kappa and drift multiplier are chosen on TRAINING
    pairs only (one-step-ahead SSE).  Returns (row-level predictions, tuning diagnostics).
    `at_edge` flags q or kappa on the boundary of its grid and `*_edge` says which side (the NB6 run
    had kappa at its maximum in 20 of 20 fits, i.e. the tuning was not converged).
    """
    preds, diag = [], []
    qg, kg, dg = list(cfg.kf_q_grid), list(cfg.kf_kappa_grid), list(cfg.kf_drift_grid)
    for t, d in rows.items():
        c = kalman_cells(d, cfg)
        iso, yr = c["ISO code"].tolist(), c["Year*"].to_numpy()
        y, r0, subr = c["y"].to_numpy(), c["r0"].to_numpy(), c["subr"].to_numpy()
        yl, r0l, yrl = y.tolist(), r0.tolist(), yr.tolist()
        nxt_ok = np.r_[np.array(iso[1:]) == np.array(iso[:-1]), False]
        yr1, y1 = np.r_[yr[1:], 0], np.r_[y[1:], np.nan]
        h_next = yr1 - yr
        for T in cfg.kf_origins:
            tr = nxt_ok & (yr1 <= T)
            te = nxt_ok & (yr <= T) & (yr1 > T)
            if tr.sum() < cfg.kf_min_train or te.sum() < cfg.kf_min_test:
                continue
            known = c[c["Year*"] <= T]
            mu0, P0 = float(known["y"].mean()), max(float(known["y"].var()), 1.0)
            # drift from TRAINING pairs only, shrunk toward the global mean
            rate = (y1[tr] - y[tr]) / h_next[tr]
            g0 = float(rate.mean())
            st = pd.DataFrame({"s": subr[tr], "r": rate}).groupby("s")["r"].agg(["sum", "count"])
            dmap = ((st["sum"] + cfg.kf_drift_prior_n * g0) / (st["count"] + cfg.kf_drift_prior_n)).to_dict()
            dr = np.array([dmap.get(s, g0) for s in subr])
            drl = dr.tolist()
            best = (np.inf, None)
            for mult in dg:
                for q in qg:
                    for kap in kg:
                        m = kf_filter(iso, yrl, yl, r0l, drl, mult, q, kap, mu0, P0)
                        fc = m + mult * dr * h_next
                        sse = float(np.nansum((y1[tr] - fc[tr]) ** 2))
                        if sse < best[0]:
                            best = (sse, (mult, q, kap))
            mult, q, kap = best[1]
            m = kf_filter(iso, yrl, yl, r0l, drl, mult, q, kap, mu0, P0)
            fc = np.clip(m + mult * dr * h_next, 0.0, cfg.unit)
            side = lambda v, g: "low" if v == g[0] else ("high" if v == g[-1] else "")
            sq, sk = side(q, qg), side(kap, kg)
            # Convergence concerns q and kappa only.  The drift multiplier is a damping factor whose
            # upper value (1.0 = full estimated drift) is a modelling bound, not a tuning limit.
            diag.append(dict(target=t, origin=T, q=q, kappa=kap, drift_mult=mult, train_pairs=int(tr.sum()),
                             test_pairs=int(te.sum()), q_edge=sq, kappa_edge=sk,
                             at_edge_q=bool(sq), at_edge_kappa=bool(sk), at_edge=bool(sq or sk)))
            for i in np.where(te)[0]:
                rec = dict(scheme="temporal", split=f"origin_{T}", target=t, **{"ISO code": iso[i]},
                           Year_t=int(yr[i]), Year_t1=int(yr1[i]), horizon=int(h_next[i]),
                           y_true=float(y1[i]), y_naive=float(y[i]), src_file="kalman")
                preds.append(dict(rec, feature_set="M7_Kalman", variant="KF", y_pred=float(fc[i])))
                preds.append(dict(rec, feature_set="M0_Naive", variant="Naive", y_pred=float(y[i])))
    return pd.DataFrame(preds), pd.DataFrame(diag)


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, metric: str, cfg: Config) -> Optional[dict]:
    """Mean(metric_a - metric_b) over matched unique pairs; negative = A better.  Country-clustered CI."""
    m = a.merge(b, on=["scheme", "target", "ISO code", "Year_t", "Year_t1"], suffixes=("_a", "_b"))
    if m["ISO code"].nunique() < cfg.min_countries:
        return None
    m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    e, lo, hi = cluster_bootstrap(m, "ISO code", ["d"], lambda S: S[..., 0] / S[..., 1], cfg.n_boot, cfg.seed)
    return dict(n=len(m), diff=float(e), lo=float(lo), hi=float(hi))


def kalman_comparison_table(ppk_all: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """KF vs persistence and vs M1 (primary source), by horizon bucket, MSE and MAE."""
    kf = ppk_all[(ppk_all["src_file"] == "kalman") & (ppk_all["variant"] == "KF")]
    nv = ppk_all[(ppk_all["src_file"] == "kalman") & (ppk_all["variant"] == "Naive")]
    m1 = ppk_all[(ppk_all["src_file"] == cfg.primary_src) & (ppk_all["scheme"] == cfg.primary_scheme)
                 & (ppk_all["feature_set"] == cfg.m1_feature_set) & (ppk_all["variant"] == cfg.m1_variant)]
    rows = []
    for t in cfg.targets:
        for b in list(cfg.bucket_labels) + ["All"]:
            sel = lambda x: x[(x["target"] == t)] if b == "All" else x[(x["target"] == t) & (x["h_bucket"] == b)]
            for cname, ref in (("KF - persistence", nv), ("KF - M1", m1)):
                for mname, col in (("MSE", "se"), ("MAE", "ae")):
                    col_ref = "se_naive" if (cname == "KF - persistence" and col == "se") else col
                    a = sel(kf)[["scheme", "target", "ISO code", "Year_t", "Year_t1", col]]
                    r = sel(ref)[["scheme", "target", "ISO code", "Year_t", "Year_t1", col_ref]].rename(columns={col_ref: col})
                    res = paired_diff(a, r, col, cfg)
                    if res:
                        rows.append(dict(target=t, bucket=b, contrast=cname, metric=mname, **res,
                                         kalman_better=bool(res["hi"] < 0), kalman_worse=bool(res["lo"] > 0)))
    return pd.DataFrame(rows)


# =============================================================================================
# 11. FIX 8c -- RESTATED HEADLINE METRICS ON UNIQUE PAIRS (MSE AND MAE)
# =============================================================================================
def restated_headlines(ppk: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Unique-pair headline metrics with country-clustered CIs on the skill scores.  Replaces the
    row-weighted (origin-averaged) numbers of NB2/NB3/NB5, which over-weight long horizons.
    """
    out = []
    gcols = ["src_file", "scheme", "target", "feature_set", "variant"]
    for keys, g_all in ppk.groupby(gcols):
        for b in list(cfg.bucket_labels) + ["All"]:
            g = g_all if b == "All" else g_all[g_all["h_bucket"] == b]
            if len(g) == 0:
                continue
            rec = dict(zip(gcols, keys), bucket=b, n_pairs=len(g), n_countries=g["ISO code"].nunique(),
                       MSE=g["se"].mean(), MAE=g["ae"].mean(), MSE_naive=g["se_naive"].mean(),
                       MAE_naive=g["ae_naive"].mean())
            if g["ISO code"].nunique() >= cfg.min_countries:
                est, lo, hi = cluster_bootstrap(
                    g, "ISO code", ["se", "ae", "se_naive", "ae_naive"],
                    lambda S: np.stack([1 - S[..., 0] / S[..., 2], 1 - S[..., 1] / S[..., 3]], axis=-1),
                    max(500, cfg.n_boot // 2), cfg.seed)
                rec.update(skill_MSE=est[0], skill_MSE_lo=lo[0], skill_MSE_hi=hi[0],
                           skill_MAE=est[1], skill_MAE_lo=lo[1], skill_MAE_hi=hi[1])
            out.append(rec)
    return pd.DataFrame(out)


# =============================================================================================
# 12. FIGURES
# =============================================================================================
def fig_kind_contrast(kind_tbl: pd.DataFrame, path: str, cfg: Config) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    k = kind_tbl[(kind_tbl["src_file"] == cfg.primary_src) & (kind_tbl["predictor"] == "persistence")
                 & (kind_tbl["metric"] == "MSE") & kind_tbl["same"].notna()]
    for ax, t in zip(axes.ravel(), cfg.targets):
        q = k[k["target"] == t].set_index("bucket").reindex(list(cfg.bucket_labels))
        x = np.arange(len(q))
        for off, name, col in ((-0.18, "same", "#1f77b4"), (0.18, "cross", "#d62728")):
            y = q[name].values
            err = np.vstack([y - q[f"{name}_lo"].values, q[f"{name}_hi"].values - y])
            ax.bar(x + off, y, 0.34, yerr=np.nan_to_num(err), color=col, alpha=0.85, capsize=3,
                   label=f"{name}-programme pairs")
        for i, (_, r) in enumerate(q.iterrows()):
            if pd.notna(r.get("n_same")):
                ax.text(i, 0, f"n={int(r['n_same'])}/{int(r['n_cross'])}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(q.index)
        ax.set_title(t)
        ax.set_ylabel("persistence MSE (pp$^2$)")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Persistence error: same- vs cross-programme consecutive surveys (95% country-cluster CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_floor_interval(fve: pd.DataFrame, path: str, cfg: Config) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    p = fve[(fve["src_file"] == cfg.primary_src) & (fve["kind"] == "persistence") & (fve["rho"] == 0.0)]
    marks = {"A_d1": ("v", "#7f7f7f"), "A_d3": ("^", "#7f7f7f"), "B_comp": ("s", "#ff7f0e"),
             "C_same": ("D", "#2ca02c"), "C_all": ("o", "#9467bd")}
    for ax, t in zip(axes.ravel(), cfg.targets):
        q = p[p["target"] == t]
        x = np.arange(len(cfg.bucket_labels))
        mse = [q.loc[q["bucket"] == b, "error_mean"].mean() for b in cfg.bucket_labels]
        ax.bar(x, mse, 0.5, color="#c7c7c7", label="persistence MSE")
        for s, (mk, col) in marks.items():
            y = [q.loc[(q["bucket"] == b) & (q["source"] == s), "floor_mean"].mean() for b in cfg.bucket_labels]
            if np.isfinite(y).any():
                ax.plot(x, y, mk, color=col, ms=8, ls="none", label=f"floor: {s}")
        ax.set_xticks(x)
        ax.set_xticklabels(cfg.bucket_labels)
        ax.set_title(t)
        ax.set_ylabel("pp$^2$")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Persistence noise floor (rho = 0) by source vs persistence MSE; floor above bar = invalid")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_nugget_comparison(bounds: pd.DataFrame, nug: pd.DataFrame, nnls_tab: pd.DataFrame,
                          rep: pd.DataFrame, path: str, cfg: Config) -> None:
    """Pair-level variances (sigma^2_a + sigma^2_b): sampling-only vs empirical estimators, with CIs."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(cfg.targets))
    series = []
    for t in cfg.targets:
        n = nug[(nug["target"] == t) & (nug["hmax"] == cfg.h5_maxh) & (nug["scale"] == "raw")]
        nn = nnls_tab[nnls_tab["target"] == t]
        b = rep[(rep["target"] == t) & (rep["filter"] == f"h<=1_mid<={cfg.b_ref_months}m") & (rep["kind"] == "both")]
        a = bounds[bounds["target"] == t]
        series.append(dict(
            A=(2 * a["A_deff2"].iloc[0], np.nan, np.nan),
            same=(n["c0_same"].iloc[0], n["c0_same_lo"].iloc[0], n["c0_same_hi"].iloc[0]) if len(n) else (np.nan,) * 3,
            cross=(n["c0_cross"].iloc[0], n["c0_cross_lo"].iloc[0], n["c0_cross_hi"].iloc[0]) if len(n) else (np.nan,) * 3,
            nnls=(nn["c0_all"].iloc[0], nn["c0_all_lo"].iloc[0], nn["c0_all_hi"].iloc[0]) if len(nn) else (np.nan,) * 3,
            B=(b["var_pair"].iloc[0], b["var_pair_lo"].iloc[0], b["var_pair_hi"].iloc[0]) if len(b) and "var_pair" in b else (np.nan,) * 3))
    labels = {"A": "A: sampling only (deff 2)", "same": "regression c0, same programme",
              "cross": "regression c0+beta, cross programme", "nnls": "NB6 NNLS nugget, all pairs",
              "B": f"B: replicates, fieldwork <= {cfg.b_ref_months}m"}
    cols = {"A": "#7f7f7f", "same": "#2ca02c", "cross": "#d62728", "nnls": "#9467bd", "B": "#ff7f0e"}
    for j, k in enumerate(labels):
        v = np.array([s[k] for s in series], dtype=float)
        err = np.vstack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])
        ax.errorbar(x + (j - 2) * 0.13, v[:, 0], yerr=np.nan_to_num(err), fmt="o", capsize=3,
                    color=cols[k], label=labels[k])
    ax.set_xticks(x)
    ax.set_xticklabels(cfg.targets)
    ax.set_yscale("log")
    ax.set_ylabel("pair-level variance (pp$^2$, log scale)")
    ax.set_title("Is the nugget a house effect?  Same- vs cross-programme noise estimates")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# =============================================================================================
# 13. ORCHESTRATION
# =============================================================================================
def run(cfg: Config, skip_kalman: bool = False) -> Dict[str, pd.DataFrame]:
    os.makedirs(cfg.out_dir, exist_ok=True)
    save = lambda df, name: df.to_csv(os.path.join(cfg.out_dir, name), index=False)
    res: Dict[str, pd.DataFrame] = {}

    # ---- data --------------------------------------------------------------------------------------
    log("loading raw JME data and metadata")
    raw = load_raw(cfg)
    rows = build_rows(raw, cfg)
    cells = build_cells(rows)
    audit = sample_size_audit(raw, cfg)
    log(f"raw rows={len(raw)}  country-years={raw.groupby(['ISO code', 'Year*']).ngroups}  "
        f"fieldwork parsed (month-level)={raw['fw_known'].mean():.0%}")
    if raw["fw_known"].mean() < 0.9 and "Fieldwork period" in raw.columns:
        bad = raw.loc[~raw["fw_known"], "Fieldwork period"].dropna().astype(str).value_counts().head(12)
        print("\nMost common fieldwork strings WITHOUT month-level parsing (check the parser on these):\n",
              bad.to_string())
    print("\nSample-size status (rows):\n", audit)
    fam_counts = raw["family"].value_counts()
    print("\nProgramme families (rows):\n", fam_counts.to_string())
    pairs = {t: make_pair_table(rows[t], cfg) for t in cfg.targets}
    pairs_nf = {t: make_pair_table(rows[t], cfg, drop_flagged=True) for t in cfg.targets} if cfg.footnote_exclude else None
    kc = pd.concat({t: p["kind"].value_counts() for t, p in pairs.items()}, axis=1).fillna(0).astype(int)
    print("\nRaw-row pair kinds (all gaps):\n", kc)
    h0 = pd.concat({t: p[p["h"] == 0]["kind"].value_counts() for t, p in pairs.items()}, axis=1).fillna(0).astype(int)
    print("\nSame-year (h=0) pair kinds -- same-programme replicates are rare:\n", h0)
    save(audit.reset_index(), "00_sample_size_audit.csv")

    # footnote screen (descriptive)
    fs_parts = []
    for t in cfg.targets:
        z = footnote_screen(rows[t], pairs[t], raw)
        if len(z):
            fs_parts.append(z.assign(target=t))
    if fs_parts:
        fsc = pd.concat(fs_parts, ignore_index=True)
        save(fsc, "00_footnote_screen.csv")
        print("\nFootnote screen (descriptive; look up codes in the JME documentation before excluding):")
        print(fsc.groupby("token")[["ratio"]].mean().round(2).T.to_string())

    # ---- predictions ----------------------------------------------------------------------------------
    log("loading and de-duplicating prediction files")
    preds = load_predictions(cfg)
    audit_h = horizon_mix_audit(preds)
    preds, dups = dedupe_sources(preds)
    print("\nHorizon mix, repeated scoring vs unique pairs:\n", audit_h.round(2).to_string(index=False))
    print(f"\nDuplicate prediction blocks dropped: {len(dups)}")
    save(audit_h, "00_horizon_mix_audit.csv")
    save(dups, "00_duplicate_blocks_dropped.csv")
    ppk = attach_cell_info(collapse_pairs(preds, cfg), cells, cfg)
    save(kind_counts(ppk, cfg), "01_kind_counts.csv")
    print("\nEvaluated persistence pairs by programme kind (primary source, temporal):")
    kcnt = kind_counts(ppk, cfg)
    print(kcnt[(kcnt["src_file"] == cfg.primary_src) & (kcnt["bucket"].isin(["1-2y", "All"]))]
          .round(3).to_string(index=False))

    # ---- Fix 1 ----------------------------------------------------------------------------------------
    log("Fix 1: same- vs cross-programme error contrast")
    kind_tbl = kind_contrast_table(ppk, cfg)
    save(kind_tbl, "01_kind_contrast.csv")
    show = kind_tbl[(kind_tbl["predictor"] == "persistence") & (kind_tbl["metric"] == "MSE")
                    & kind_tbl["diff"].notna()][["src_file", "target", "bucket", "n_same", "n_cross", "same", "cross",
                                                 "diff", "diff_lo", "diff_hi", "adj_diff", "adj_lo", "adj_hi"]]
    print(show.round(3).to_string(index=False))
    res["kind_contrast"] = kind_tbl

    # ---- Fix 2 ----------------------------------------------------------------------------------------
    log("Fix 2: same-programme nugget (regression) and NB6 all-pairs nugget")
    nug = nugget_regression_table(pairs, cfg)
    nnls_tab = nnls_nugget_all_pairs(pairs, cfg)
    save(nug, "02_nugget_regression.csv")
    save(nnls_tab, "02_nugget_nnls_all_pairs.csv")
    print(nug[(nug["scale"] == "raw")][["target", "hmax", "n_same", "n_cross", "n_same_h0", "c0_same", "c0_same_lo",
                                        "c0_same_hi", "beta_cross", "beta_lo", "beta_hi"]].round(3).to_string(index=False))
    print("\nNB6-style all-pairs NNLS nugget:\n", nnls_tab.round(3).to_string(index=False))
    res["nugget"], res["nnls"] = nug, nnls_tab

    # ---- Fix 3 ----------------------------------------------------------------------------------------
    log("Fix 3: comparable replicates")
    rep = replicate_table(pairs, cfg)
    save(rep, "03_replicates_comparable.csv")
    cols_rep = [c for c in ["target", "filter", "kind", "n_pairs", "n_countries", "var_pair", "var_pair_lo",
                            "var_pair_hi", "msd_incl_house", "house_share", "low_n", "note"] if c in rep.columns]
    print(rep[rep["kind"] == "both"][cols_rep].round(3).to_string(index=False))
    res["replicates"] = rep

    # ---- A, bounds ------------------------------------------------------------------------------------
    a_tab = analytic_table(rows, cfg)
    save(a_tab, "04_analytic_sampling.csv")
    bounds = floor_bounds_table(a_tab, rep, nug, nnls_tab, cfg)
    save(bounds, "04_floor_bounds_per_survey_sigma2.csv")
    print("\nPer-survey sigma^2 (pp^2) by estimator and implied design effect (vs A at deff=1):")
    print(bounds.round(3).to_string(index=False))

    # ---- Fix 4 / 5 ---------------------------------------------------------------------------------------
    log("Fix 4/5: floors vs errors, rho sensitivity, interval")
    scalar = {}
    for t in cfg.targets:
        b, _ = pick_b_reference(rep, t, cfg)
        br = bounds[bounds["target"] == t].iloc[0]
        scalar[t] = {"B_comp": b, "C_same": br["C_same_prog"], "C_all": br["C_all_pairs_nnls"]}
    ppf = attach_floors(ppk, rows, scalar, cfg)
    fve = floor_vs_error_table(ppf, cfg)
    save(fve, "05_floor_vs_error_rho.csv")
    interval = floor_interval_table(fve, cfg)
    save(interval, "05_floor_interval.csv")
    print(interval[interval["bucket"].isin(["1-2y", "All"])].round(3).to_string(index=False))
    hyp = hypotheses_exploratory(fve, nug, kind_tbl, cfg)
    save(hyp, "05_hypotheses_exploratory.csv")
    res["floor_vs_error"], res["interval"], res["hypotheses"] = fve, interval, hyp

    # ---- decision rule -------------------------------------------------------------------------------------
    verdict, rule_tab = decision_rule(kind_tbl, nug, nnls_tab, cfg)
    save(rule_tab, "06_decision_rule.csv")
    print("\n" + "=" * 100 + "\nDECISION RULE (pre-declared)\n" + "=" * 100)
    print(rule_tab.round(3).to_string(index=False))
    print("\n>>>", verdict)

    # ---- Fix 7 -----------------------------------------------------------------------------------------------
    kf_note = "skipped"
    if not skip_kalman:
        log("Fix 7: Kalman baseline (wider kappa grid, drift)")
        kf_preds, kf_diag = run_kalman(rows, cfg)
        if len(kf_diag):
            save(kf_diag, "07_kalman_tuning_diagnostics.csv")
            ppk_kf = attach_cell_info(collapse_pairs(kf_preds, cfg), cells, cfg)
            ppk_all = pd.concat([ppk, ppk_kf], ignore_index=True)
            kf_cmp = kalman_comparison_table(ppk_all, cfg)
            save(kf_cmp, "07_kalman_comparison.csv")
            conv = 1.0 - kf_diag["at_edge"].mean()
            print("\nKalman tuning at a grid edge in "
                  f"{int(kf_diag['at_edge'].sum())}/{len(kf_diag)} fits "
                  f"(kappa: {int(kf_diag['at_edge_kappa'].sum())} "
                  f"[low={int((kf_diag['kappa_edge'] == 'low').sum())}, high={int((kf_diag['kappa_edge'] == 'high').sum())}], "
                  f"q: {int(kf_diag['at_edge_q'].sum())})")
            print(kf_cmp[(kf_cmp["metric"] == "MSE") & kf_cmp["bucket"].isin(["1-2y", "All"])]
                  .round(3).to_string(index=False))
            kf_note = ("converged" if conv >= 0.8 else
                       "NOT converged (>20% of fits at a grid edge): move the Kalman section to an appendix")
            res["kalman"] = kf_cmp
        else:
            kf_note = "not enough pairs per origin"
    print("\nKalman status:", kf_note)

    # ---- Fix 8 ----------------------------------------------------------------------------------------------------
    log("Fix 8: restated unique-pair headline metrics (MSE and MAE)")
    rh = restated_headlines(ppk, cfg)
    save(rh, "08_restated_headlines_unique_pairs.csv")
    res["restated"] = rh

    # ---- figures --------------------------------------------------------------------------------------------------
    log("figures")
    fig_kind_contrast(kind_tbl, os.path.join(cfg.out_dir, "fig_A1_kind_contrast.png"), cfg)
    fig_floor_interval(fve, os.path.join(cfg.out_dir, "fig_A2_floor_interval.png"), cfg)
    fig_nugget_comparison(bounds, nug, nnls_tab, rep, os.path.join(cfg.out_dir, "fig_A3_nugget_comparison.png"), cfg)

    # ---- summary --------------------------------------------------------------------------------------------------
    summary = [
        "ANGLE 1 REMEDIATION -- SUMMARY", "=" * 60,
        f"Decision rule outcome: {verdict}", f"Kalman status: {kf_note}", "",
        "What can be claimed, regardless of branch:",
        "  * persistence error at 1-2y vs disagreement between simultaneous surveys (tables 01, 03, 05);",
        "  * the noise floor lies in an INTERVAL (table 04/05), not at a point; shares above 1 are invalid;",
        "  * hypotheses are exploratory; H4 (reducible error) is dropped.",
        "",
        "Not automated (Fix 6): anchor the design effect on published DHS/MICS standard errors or design",
        "effects for 20-30 surveys; look up the footnote codes in the JME documentation and then fill",
        "Config.footnote_exclude; verify Config.family_map.",
        "", "Stop rule: if not resolved after 5 working days, freeze these outputs and start Angle 2.",
    ]
    with open(os.path.join(cfg.out_dir, "SUMMARY.txt"), "w") as fh:
        fh.write("\n".join(summary))
    print("\n" + "\n".join(summary))
    log(f"all outputs in {cfg.out_dir}")
    return res


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, pd.DataFrame]:
    ap = argparse.ArgumentParser(description="Angle 1 remediation (NB6b)")
    ap.add_argument("--root", default=os.environ.get("NB6_ROOT", Config().root))
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="small bootstrap and grids (for checking only)")
    ap.add_argument("--skip-kalman", action="store_true")
    args, _ = ap.parse_known_args(argv)         # parse_known_args keeps this Colab/Jupyter-safe
    cfg = Config(root=args.root)
    if args.fast:
        cfg.n_boot = 150
        cfg.kf_q_grid = tuple(np.logspace(-4, -0.5, 5))
        cfg.kf_kappa_grid = tuple(np.geomspace(0.125, 64.0, 5))
        cfg.kf_drift_grid = (0.0, 1.0)
    if args.n_boot:
        cfg.n_boot = args.n_boot
    return run(cfg, skip_kalman=args.skip_kalman)


if __name__ == "__main__":
    main()
