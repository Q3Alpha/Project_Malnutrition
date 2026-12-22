#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NB6c -- Angle 1 follow-up checks (extends `angle1_fixes.py`, which must sit in the same folder)
=============================================================================================

The NB6b run left three questions that decide what the paper may claim:

  CHECK 1  Where does the Kalman gain come from?  (noise-awareness vs. drift vs. generic smoothing)
  CHECK 2  Is the cross-programme effect real once the heterogeneous sources are removed?
           (DHS/MICS-only same- vs cross-programme test)
  CHECK 3  Do the footnote-flagged rows drive the discrepancies?  (audit, near-duplicate inspection of
           a suspicious token, and an exclusion-sensitivity analysis)

Design principles
-----------------
* `angle1_fixes.py` is NOT modified: the NB6b results stay reproducible.  Everything here imports from it.
* Every analysis choice is a field of `ExtConfig` (a subclass of `Config`), fixed before looking at results.
* Nothing here tunes on test data.  Kalman hyper-parameters are chosen on TRAINING pairs only, exactly as in
  `angle1_fixes.run_kalman`.
* Footnote codes are NEVER interpreted by this code.  `--exclude-tokens` must come from the JME documentation.

CHECK 1 -- ablation design (what each variant isolates)
-------------------------------------------------------
    Naive              persistence (reference)
    Drift_pipeline     mal_pipeline.DriftBaseline: y_t + (TRAIN sub-regional mean annual change) * horizon
    M1_Ridge           the M1 Ridge[Δ] model (reference)
    KF_level           local-level filter, kappa and q tuned, NO drift     -> noise-aware smoothing alone
    KF_level_homosc    as KF_level but constant observation noise          -> does the survey-specific (N-based)
                                                                              noise matter, or is it just smoothing?
    KF_level_analytic  kappa fixed at 1 (analytic noise, deff = deff_ref)  -> does inflating the noise matter?
    KF_drift_only      observations treated as exact, drift tuned          -> drift alone (a shrunk Drift baseline)
    KF_full            kappa, q and drift tuned                            -> what NB6b ran
    KF_full_homosc     as KF_full with constant observation noise

How to read the contrasts (negative MSE difference = first variant better):
    KF_drift_only ~ KF_full >> KF_level   -> the gain is DRIFT, not noise-awareness.  Say so in the paper.
    KF_level ~ KF_full  >  KF_drift_only  -> noise-aware smoothing carries the gain.
    KF_level ~ KF_level_homosc            -> survey-specific noise adds nothing beyond generic smoothing.
    KF_drift_only ~ Drift_pipeline        -> sanity check: the filter's drift arm reproduces the pipeline baseline.

Usage
-----
    python angle1_extensions.py --root /path/to/Project_malnutration
    python angle1_extensions.py --root ... --checks 1,3 --exclude-tokens b,c
    python angle1_extensions.py --root ... --fast            # quick check, small bootstrap and grids
    %run angle1_extensions.py --root /content/drive/MyDrive/Project_malnutration      # Colab
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:                                     # make `import angle1_fixes` work under %run and from any cwd
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
except NameError:                        # interactive session without __file__
    pass
import angle1_fixes as a1                # noqa: E402
from angle1_fixes import Config, cluster_bootstrap, log, paired_diff   # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)


# =============================================================================================
# 0. CONFIGURATION
# =============================================================================================
@dataclass
class ExtConfig(Config):
    out_rel: str = "results_nb06c"

    # ---- check 2 -------------------------------------------------------------------------------------
    core_families: Tuple[str, ...] = ("DHS", "MICS")
    # 'family' : DHS family = DHS + DHS-Style + CDHS + IDHS + SDHS, MICS family = MICS + MICS-Style
    # 'strict' : exact source strings 'DHS' and 'MICS' only (tests the family-mapping assumption)
    core_definitions: Tuple[str, ...] = ("family", "strict")

    # ---- check 3 -------------------------------------------------------------------------------------
    exclude_tokens: Tuple[str, ...] = ()      # DOC-BASED tokens only, e.g. ("b", "c", "num:45")
    fn_min_rows: int = 15                     # tokens rarer than this (per indicator) are not audited
    fn_max_h: int = 1                         # audit uses near-simultaneous raw pairs (gap <= this)
    inspect_tokens: Tuple[str, ...] = ("num:45",)   # token flagged as a possible duplicate series in NB6b
    near_dup_tol: float = 0.1                 # |difference| (pp) below which two rows count as near-identical
    near_dup_years: int = 1                   # ... if within this many years

    # ---- check 1 -------------------------------------------------------------------------------------
    kf_drift_only_kappa: float = 1e-8         # observation noise ~ 0  =>  filter state == observation


# =============================================================================================
# 1. SHARED CONTEXT (raw data, per-indicator footnotes, unique-pair predictions)
# =============================================================================================
@dataclass
class Context:
    cfg: ExtConfig
    raw: pd.DataFrame
    rows: Dict[str, pd.DataFrame]
    ppk: pd.DataFrame


def footnote_columns(raw: pd.DataFrame, cfg: Config) -> Dict[str, Optional[str]]:
    """Footnotes are INDICATOR-SPECIFIC columns ('<indicator> Footnote'); None if the file has none."""
    low = {c.lower().strip(): c for c in raw.columns}
    return {t: low.get(f"{t} footnote".lower()) for t in cfg.targets}


def attach_target_footnotes(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per-indicator footnote token sets (`fn_<indicator>`), replacing the pooled tokens of angle1_fixes."""
    cols = footnote_columns(raw, cfg)
    for t, c in cols.items():
        raw[f"fn_{t}"] = ([a1.parse_footnote_tokens([v]) for v in raw[c]] if c is not None
                          else [frozenset()] * len(raw))
    return raw


def attach_row_footnotes(d: pd.DataFrame, raw: pd.DataFrame, target: str, cfg: Config) -> pd.DataFrame:
    d = d.copy()
    d["fn_tokens"] = raw.loc[d["rid"].values, f"fn_{target}"].values
    col = footnote_columns(raw, cfg)[target]
    d["fn_raw"] = raw.loc[d["rid"].values, col].values if col is not None else None
    d["flagged"] = False
    return d


def flag_rows(rows: Dict[str, pd.DataFrame], mode: str, tokens: Sequence[str] = ()) -> Dict[str, pd.DataFrame]:
    """mode: 'none' (nothing flagged) | 'any' (any footnote token) | 'tokens' (intersection with `tokens`)."""
    tok = set(tokens)
    out = {}
    for t, d in rows.items():
        d = d.copy()
        if mode == "none":
            d["flagged"] = False
        elif mode == "any":
            d["flagged"] = d["fn_tokens"].map(lambda s: len(s) > 0)
        elif mode == "tokens":
            d["flagged"] = d["fn_tokens"].map(lambda s: bool(s & tok))
        else:
            raise ValueError(mode)
        out[t] = d
    return out


def build_cells_flagged(rows: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Per country-year: tuple of families, number of rows k, and whether ANY row in the cell is flagged."""
    return {t: d.groupby(["ISO code", "Year*"]).agg(
        fam=("family", lambda s: tuple(sorted(set(s)))), k=("y", "size"), flagged=("flagged", "max"))
        for t, d in rows.items()}


def attach_cell_flags(ppk: pd.DataFrame, cells: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for t, g in ppk.groupby("target"):
        g = g.copy()
        c = cells[t]
        mi_t = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t"]])
        mi_1 = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t1"]])
        g["flag_t"] = c["flagged"].reindex(mi_t).fillna(False).astype(bool).values
        g["flag_t1"] = c["flagged"].reindex(mi_1).fillna(False).astype(bool).values
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_context(cfg: ExtConfig) -> Context:
    log("loading raw data, per-indicator footnotes and predictions")
    raw = attach_target_footnotes(a1.load_raw(cfg), cfg)
    rows = {t: attach_row_footnotes(d, raw, t, cfg) for t, d in a1.build_rows(raw, cfg).items()}
    preds, _ = a1.dedupe_sources(a1.load_predictions(cfg))
    ppk = a1.attach_cell_info(a1.collapse_pairs(preds, cfg), a1.build_cells(rows), cfg)
    fcols = footnote_columns(raw, cfg)
    print("\nFootnote columns per indicator:", {t: (c or "NONE") for t, c in fcols.items()})
    if "United Nations Sub-Region" not in raw.columns:
        log("WARNING: 'United Nations Sub-Region' missing -> sub-regional drift degrades to the global mean")
    return Context(cfg=cfg, raw=raw, rows=rows, ppk=ppk)


# =============================================================================================
# 2. CHECK 1 -- KALMAN ABLATION
# =============================================================================================
@dataclass(frozen=True)
class KFSpec:
    name: str
    kappa_grid: Tuple[float, ...]
    q_grid: Tuple[float, ...]
    drift_grid: Tuple[float, ...]
    homoscedastic: bool = False


def ablation_specs(cfg: ExtConfig) -> List[KFSpec]:
    qg, kg, dg = tuple(cfg.kf_q_grid), tuple(cfg.kf_kappa_grid), tuple(cfg.kf_drift_grid)
    assert 0.0 in dg, "the drift grid must contain 0 so that KF_full nests KF_level"
    return [
        KFSpec("KF_level", kg, qg, (0.0,), False),
        KFSpec("KF_level_homosc", kg, qg, (0.0,), True),
        KFSpec("KF_level_analytic", (1.0,), qg, (0.0,), False),
        KFSpec("KF_drift_only", (cfg.kf_drift_only_kappa,), (qg[0],), dg, False),
        KFSpec("KF_full", kg, qg, dg, False),
        KFSpec("KF_full_homosc", kg, qg, dg, True),
    ]


def _edge(v: float, grid: Sequence[float]) -> str:
    """'low'/'high' if v sits on a boundary of a TUNED grid (grids with one value are not tuned)."""
    if len(grid) < 2:
        return ""
    return "low" if v == grid[0] else ("high" if v == grid[-1] else "")


def run_kalman_ablation(rows: Dict[str, pd.DataFrame], cfg: ExtConfig,
                        specs: Sequence[KFSpec]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rolling-origin evaluation identical to `angle1_fixes.run_kalman` (same cells, origins, train/test
    definition, drift estimation and selection criterion) but for every ablation variant.
    Hyper-parameters are selected by one-step-ahead SSE on TRAINING pairs only.
    Returns (row-level predictions incl. persistence, tuning diagnostics).
    """
    preds, diag = [], []
    for t, d in rows.items():
        c = a1.kalman_cells(d, cfg)
        iso, yr = c["ISO code"].tolist(), c["Year*"].to_numpy()
        y, r0, subr = c["y"].to_numpy(), c["r0"].to_numpy(), c["subr"].to_numpy()
        yl, yrl = y.tolist(), yr.tolist()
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
            # drift from TRAINING pairs only, shrunk toward the global mean (as in angle1_fixes)
            rate = (y1[tr] - y[tr]) / h_next[tr]
            g0 = float(rate.mean())
            st = pd.DataFrame({"s": subr[tr], "r": rate}).groupby("s")["r"].agg(["sum", "count"])
            dmap = ((st["sum"] + cfg.kf_drift_prior_n * g0) / (st["count"] + cfg.kf_drift_prior_n)).to_dict()
            dr = np.array([dmap.get(s, g0) for s in subr])
            drl = dr.tolist()
            idx = np.where(te)[0]
            meta = dict(scheme="temporal", split=f"origin_{T}", target=t,
                        **{"ISO code": [iso[i] for i in idx]}, Year_t=yr[idx], Year_t1=yr1[idx],
                        horizon=h_next[idx], y_true=y1[idx], y_naive=y[idx], src_file="kalman_ablation")
            preds.append(pd.DataFrame(dict(meta, feature_set="M0_Naive", variant="Naive", y_pred=y[idx])))
            for spec in specs:
                r_arr = (np.full(len(r0), float(np.median(r0[yr <= T]))) if spec.homoscedastic else r0)
                r_l = r_arr.tolist()
                best = (np.inf, None)
                for mult in spec.drift_grid:
                    for q in spec.q_grid:
                        for kap in spec.kappa_grid:
                            m = a1.kf_filter(iso, yrl, yl, r_l, drl, mult, q, kap, mu0, P0)
                            sse = float(np.nansum((y1[tr] - (m + mult * dr * h_next)[tr]) ** 2))
                            if sse < best[0]:
                                best = (sse, (mult, q, kap))
                mult, q, kap = best[1]
                m = a1.kf_filter(iso, yrl, yl, r_l, drl, mult, q, kap, mu0, P0)
                fc = np.clip(m + mult * dr * h_next, 0.0, cfg.unit)
                preds.append(pd.DataFrame(dict(meta, feature_set="M7_KalmanAblation", variant=spec.name,
                                               y_pred=fc[idx])))
                qe, ke = _edge(q, spec.q_grid), _edge(kap, spec.kappa_grid)
                diag.append(dict(variant=spec.name, target=t, origin=T, q=q, kappa=kap, drift_mult=mult,
                                 train_pairs=int(tr.sum()), test_pairs=int(te.sum()), q_edge=qe, kappa_edge=ke,
                                 at_edge=bool(qe or ke)))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(diag)


def unify_for_contrasts(abl: pd.DataFrame, ppk: pd.DataFrame, cfg: ExtConfig) -> pd.DataFrame:
    """Unique-pair table with a `name` column: ablation variants + the two pipeline references."""
    a = abl.copy()
    a["name"] = a["variant"]
    ref_src = ppk[(ppk["src_file"] == cfg.primary_src) & (ppk["scheme"] == cfg.primary_scheme)]
    drift = ref_src[(ref_src["feature_set"] == "M0b_Drift") & (ref_src["variant"] == "Drift")].assign(name="Drift_pipeline")
    m1 = ref_src[(ref_src["feature_set"] == cfg.m1_feature_set) & (ref_src["variant"] == cfg.m1_variant)].assign(name="M1_Ridge")
    cols = ["scheme", "target", "ISO code", "Year_t", "Year_t1", "horizon", "h_bucket", "name", "se", "ae"]
    return pd.concat([a[cols], drift[cols], m1[cols]], ignore_index=True)


ABLATION_CONTRASTS: List[Tuple[str, str, str]] = [
    ("KF_level", "Naive", "noise-aware smoothing alone vs persistence"),
    ("KF_drift_only", "Naive", "drift alone vs persistence"),
    ("KF_full", "Naive", "full filter vs persistence"),
    ("KF_full", "KF_level", "added value of drift (on top of smoothing)"),
    ("KF_full", "KF_drift_only", "added value of smoothing (on top of drift)"),
    ("KF_level", "KF_level_homosc", "survey-specific noise vs constant noise (no drift)"),
    ("KF_full", "KF_full_homosc", "survey-specific noise vs constant noise (with drift)"),
    ("KF_level", "KF_level_analytic", "tuned noise inflation vs analytic noise"),
    ("KF_drift_only", "Drift_pipeline", "SANITY: filter drift arm vs pipeline Drift baseline"),
    ("KF_full", "Drift_pipeline", "full filter vs pipeline Drift baseline"),
    ("KF_full", "M1_Ridge", "full filter vs M1 Ridge[Δ]"),
    ("Drift_pipeline", "Naive", "pipeline Drift baseline vs persistence"),
    ("M1_Ridge", "Naive", "M1 Ridge[Δ] vs persistence"),
]


def ablation_contrast_table(U: pd.DataFrame, cfg: ExtConfig) -> pd.DataFrame:
    """Paired, country-clustered contrasts (negative difference = first variant better) by bucket and metric."""
    rows = []
    for A, B, label in ABLATION_CONTRASTS:
        for t in cfg.targets:
            ua, ub = U[(U["name"] == A) & (U["target"] == t)], U[(U["name"] == B) & (U["target"] == t)]
            for b in list(cfg.bucket_labels) + ["All"]:
                sa = ua if b == "All" else ua[ua["h_bucket"] == b]
                sb = ub if b == "All" else ub[ub["h_bucket"] == b]
                for mname, col in (("MSE", "se"), ("MAE", "ae")):
                    keys = ["scheme", "target", "ISO code", "Year_t", "Year_t1"]
                    res = paired_diff(sa[keys + [col]], sb[keys + [col]], col, cfg)
                    if res is None:
                        continue
                    m = sa[keys + [col]].merge(sb[keys + [col]], on=keys, suffixes=("_a", "_b"))
                    rows.append(dict(contrast=f"{A} - {B}", meaning=label, target=t, bucket=b, metric=mname,
                                     mean_first=m[f"{col}_a"].mean(), mean_second=m[f"{col}_b"].mean(), **res,
                                     first_better=bool(res["hi"] < 0), first_worse=bool(res["lo"] > 0)))
    return pd.DataFrame(rows)


def ablation_level_table(U: pd.DataFrame, cfg: ExtConfig) -> pd.DataFrame:
    """Descriptive MSE / MAE of every variant by indicator and horizon bucket (unique pairs)."""
    rows = []
    for (t, name), g in U.groupby(["target", "name"]):
        for b in list(cfg.bucket_labels) + ["All"]:
            gg = g if b == "All" else g[g["h_bucket"] == b]
            if len(gg):
                rows.append(dict(target=t, variant=name, bucket=b, n_pairs=len(gg), MSE=gg["se"].mean(),
                                 MAE=gg["ae"].mean()))
    return pd.DataFrame(rows)


def print_ablation_readout(tbl: pd.DataFrame, cfg: ExtConfig) -> None:
    """MSE reduction (positive = better) vs persistence and the decomposition of the full-filter gain."""
    print("\nKALMAN ABLATION READOUT -- MSE reduction vs persistence (pp^2; positive = better; * = CI excludes 0)")
    print(f"{'target':15s} {'bucket':6s} {'smoothing':>12s} {'drift':>12s} {'full':>12s} {'drift|+smooth':>14s} "
          f"{'smooth|+drift':>14s}")

    def get(c, t, b):
        r = tbl[(tbl["contrast"] == c) & (tbl["target"] == t) & (tbl["bucket"] == b) & (tbl["metric"] == "MSE")]
        if r.empty:
            return None
        r = r.iloc[0]
        return -r["diff"], bool(r["lo"] > 0 or r["hi"] < 0)

    fmt = lambda v: "n/a".rjust(12) if v is None else f"{v[0]:+9.3f}{'*' if v[1] else ' '}  "
    for t in cfg.targets:
        for b in ("1-2y", "All"):
            vals = [get(c, t, b) for c in ("KF_level - Naive", "KF_drift_only - Naive", "KF_full - Naive",
                                           "KF_full - KF_level", "KF_full - KF_drift_only")]
            print(f"{t:15s} {b:6s} " + " ".join(fmt(v) for v in vals))
    print("  smoothing = KF_level, drift = KF_drift_only, full = KF_full;  drift|+smooth = KF_full vs KF_level;"
          "  smooth|+drift = KF_full vs KF_drift_only")


def check1_kalman_ablation(ctx: Context, save: Callable) -> Dict[str, pd.DataFrame]:
    cfg = ctx.cfg
    log("CHECK 1: Kalman ablation")
    specs = ablation_specs(cfg)
    preds, diag = run_kalman_ablation(ctx.rows, cfg, specs)
    save(diag, "C1_kalman_ablation_tuning.csv")
    summ = diag.groupby("variant").agg(fits=("at_edge", "size"), at_edge=("at_edge", "sum"),
                                       kappa_low=("kappa_edge", lambda s: int((s == "low").sum())),
                                       kappa_high=("kappa_edge", lambda s: int((s == "high").sum())),
                                       q_edge=("q_edge", lambda s: int((s != "").sum())),
                                       median_kappa=("kappa", "median"), mean_drift_mult=("drift_mult", "mean"))
    print("\nTuning diagnostics by variant (fixed-grid parameters are not tuned and cannot be at an edge):")
    print(summ.round(3).to_string())
    save(summ.reset_index(), "C1_kalman_ablation_tuning_summary.csv")
    abl = a1.collapse_pairs(preds, cfg, mask_fn=lambda d: pd.Series(True, index=d.index))
    U = unify_for_contrasts(abl, ctx.ppk, cfg)
    levels, tbl = ablation_level_table(U, cfg), ablation_contrast_table(U, cfg)
    save(levels, "C1_kalman_ablation_levels.csv")
    save(tbl, "C1_kalman_ablation_contrasts.csv")
    print_ablation_readout(tbl, cfg)
    san = tbl[(tbl["contrast"] == "KF_drift_only - Drift_pipeline") & (tbl["metric"] == "MSE") & (tbl["bucket"] == "All")]
    if len(san):
        print("\nSANITY (KF_drift_only vs pipeline Drift, All horizons, MSE diff): "
              + "; ".join(f"{r.target}: {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for _, r in san.iterrows())
              + "\n  (should be close to 0: the filter's drift arm differs only by shrinkage and the tuned multiplier)")
    fig_kalman_ablation(tbl, f"{cfg.out_dir}/fig_C1_kalman_ablation.png", cfg)
    return dict(contrasts=tbl, levels=levels, diag=diag)


def fig_kalman_ablation(tbl: pd.DataFrame, path: str, cfg: ExtConfig) -> None:
    variants = [("KF_level - Naive", "KF smoothing only", "#1f77b4"), ("KF_drift_only - Naive", "KF drift only", "#2ca02c"),
                ("KF_full - Naive", "KF full", "#d62728"), ("Drift_pipeline - Naive", "pipeline Drift", "#ff7f0e"),
                ("M1_Ridge - Naive", "M1 Ridge[Δ]", "#7f7f7f")]
    buckets = list(cfg.bucket_labels) + ["All"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, t in zip(axes.ravel(), cfg.targets):
        for j, (c, lab, col) in enumerate(variants):
            r = tbl[(tbl["contrast"] == c) & (tbl["target"] == t) & (tbl["metric"] == "MSE")].set_index("bucket").reindex(buckets)
            y = r["diff"].values
            err = np.vstack([y - r["lo"].values, r["hi"].values - y])
            ax.errorbar(np.arange(len(buckets)) + (j - 2) * 0.13, y, yerr=np.nan_to_num(err), fmt="o", capsize=3,
                        color=col, label=lab)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels(buckets)
        ax.set_title(t)
        ax.set_ylabel("MSE difference vs persistence (pp$^2$)")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Kalman ablation: below zero = better than persistence (95% country-cluster CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# =============================================================================================
# 3. CHECK 2 -- DHS/MICS-ONLY SAME vs CROSS-PROGRAMME TEST
# =============================================================================================
def family_audit(raw: pd.DataFrame) -> pd.DataFrame:
    """Which source strings sit in which family (inspect 'OTHER' before trusting any same/cross split)."""
    return (raw.groupby(["family", "src"]).size().rename("n_rows").reset_index()
            .sort_values(["family", "n_rows"], ascending=[True, False]).reset_index(drop=True))


def core_rows(rows: Dict[str, pd.DataFrame], cfg: ExtConfig, definition: str) -> Dict[str, pd.DataFrame]:
    """Relabel `family` so that only the core programmes are 'defined' (everything else becomes OTHER)."""
    core = {c.upper() for c in cfg.core_families}
    out = {}
    for t, d in rows.items():
        d = d.copy()
        if definition == "strict":
            up = d["src"].str.upper()
            d["family"] = np.where(up.isin(core), up, "OTHER")
        elif definition == "family":
            d["family"] = np.where(d["family"].isin(core), d["family"], "OTHER")
        else:
            raise ValueError(definition)
        out[t] = d
    return out


def core_label(fa, fb, core: set) -> Optional[str]:
    """Label of an EVALUATED pair from its two country-year cells (single core family each, else None)."""
    if not (isinstance(fa, tuple) and isinstance(fb, tuple)) or len(fa) != 1 or len(fb) != 1:
        return None
    a, b = fa[0], fb[0]
    if a not in core or b not in core:
        return None
    return f"same_{a}" if a == b else "cross"


def attach_core_label(ppk: pd.DataFrame, cells: Dict[str, pd.DataFrame], cfg: ExtConfig) -> pd.DataFrame:
    core = {c.upper() for c in cfg.core_families}
    parts = []
    for t, g in ppk.groupby("target"):
        g = g.copy()
        c = cells[t]
        mi_t = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t"]])
        mi_1 = pd.MultiIndex.from_arrays([g["ISO code"], g["Year_t1"]])
        ft, f1 = c["fam"].reindex(mi_t).values, c["fam"].reindex(mi_1).values
        g["core"] = [core_label(a, b, core) for a, b in zip(ft, f1)]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _bucket_frame(g: pd.DataFrame, b: str, cfg: ExtConfig) -> pd.DataFrame:
    """Horizon bucket selector with a pooled '1-5y' bucket (= 1-2y + 3-5y), used as a power fallback."""
    if b == "All":
        return g
    if b == "1-5y":
        return g[g["h_bucket"].isin(list(cfg.bucket_labels[:2]))]
    return g[g["h_bucket"] == b]


CORE_BUCKETS = ("1-2y", "3-5y", "6y+", "1-5y", "All")

_COMPARISONS: Dict[str, Tuple[Callable, Callable]] = {
    "cross_vs_same_pooled": (lambda s: s.isin(["same_DHS", "same_MICS"]), lambda s: s == "cross"),
    "cross_vs_same_DHS": (lambda s: s == "same_DHS", lambda s: s == "cross"),
    "cross_vs_same_MICS": (lambda s: s == "same_MICS", lambda s: s == "cross"),
}


def core_contrast_table(ppc: pd.DataFrame, cfg: ExtConfig) -> pd.DataFrame:
    """
    Error of persistence (and M1) for same-programme vs cross-programme consecutive surveys restricted to
    DHS/MICS pairs.  Columns `same` (reference mean), `cross`, `diff` follow angle1_fixes' conventions so
    that `angle1_fixes.decision_rule` can be re-applied to the core-only results.
    """
    predictors = {"persistence": ("M0_Naive", "Naive"), "M1": (cfg.m1_feature_set, cfg.m1_variant)}
    metrics = {"MSE": "se", "MAE": "ae"}
    sub = ppc[(ppc["scheme"] == cfg.primary_scheme) & ppc["core"].notna()]
    rows = []
    for (src, t), g_t in sub.groupby(["src_file", "target"]):
        for pname, (fs, var) in predictors.items():
            g_p = g_t[(g_t["feature_set"] == fs) & (g_t["variant"] == var)]
            for b in CORE_BUCKETS:
                g = _bucket_frame(g_p, b, cfg)
                for cname, (fa, fb) in _COMPARISONS.items():
                    ma, mb = fa(g["core"]).values, fb(g["core"]).values
                    na, nb = int(ma.sum()), int(mb.sum())
                    for mname, col in metrics.items():
                        rec = dict(src_file=src, target=t, predictor=pname, bucket=b, metric=mname,
                                   comparison=cname, n_same=na, n_cross=nb,
                                   n_ctry_same=g.loc[ma, "ISO code"].nunique(),
                                   n_ctry_cross=g.loc[mb, "ISO code"].nunique(),
                                   mean_h_same=g.loc[ma, "horizon"].mean(), mean_h_cross=g.loc[mb, "horizon"].mean())
                        if min(na, nb) < cfg.min_pairs_kind or g.loc[ma | mb, "ISO code"].nunique() < cfg.min_countries:
                            rec["note"] = "insufficient pairs"
                            rows.append(rec)
                            continue
                        z = g.assign(xa=g[col] * ma, ca=ma.astype(float), xb=g[col] * mb, cb=mb.astype(float))
                        cols = ["xa", "ca", "xb", "cb"]
                        for nm, fn in (("same", lambda S: S[..., 0] / S[..., 1]), ("cross", lambda S: S[..., 2] / S[..., 3]),
                                       ("diff", lambda S: S[..., 2] / S[..., 3] - S[..., 0] / S[..., 1]),
                                       ("ratio", lambda S: (S[..., 2] / S[..., 3]) / (S[..., 0] / S[..., 1]))):
                            e, lo, hi = cluster_bootstrap(z, "ISO code", cols, fn, cfg.n_boot, cfg.seed)
                            rec[nm], rec[f"{nm}_lo"], rec[f"{nm}_hi"] = float(e), float(lo), float(hi)
                        gg = g[ma | mb].copy()
                        gg["kind"] = np.where(mb[ma | mb], "cross", "same")
                        a, alo, ahi = a1._adjusted_cross_effect(gg, col, cfg)
                        half = (rec["diff_hi"] - rec["diff_lo"]) / 2.0
                        rec.update(adj_diff=a, adj_lo=alo, adj_hi=ahi, cross_higher=bool(rec["diff_lo"] > 0),
                                   adj_cross_higher=bool(alo > 0), ci_halfwidth=half, rel_halfwidth=half / rec["same"],
                                   null_credible=bool(rec["diff_lo"] <= 0 <= rec["diff_hi"]
                                                      and rec["diff_hi"] < cfg.rule_null_margin * rec["same"]))
                        rows.append(rec)
    return pd.DataFrame(rows)


def core_kind_counts(ppc: pd.DataFrame, cfg: ExtConfig) -> pd.DataFrame:
    base = ppc[(ppc["scheme"] == cfg.primary_scheme) & (ppc["variant"] == "Naive") & (ppc["feature_set"] == "M0_Naive")]
    rows = []
    for (src, t), g in base.groupby(["src_file", "target"]):
        for b in CORE_BUCKETS:
            gg = _bucket_frame(g, b, cfg)
            vc = gg["core"].value_counts(dropna=False)
            rows.append(dict(src_file=src, target=t, bucket=b, n_evaluated=len(gg),
                             n_same_DHS=int(vc.get("same_DHS", 0)), n_same_MICS=int(vc.get("same_MICS", 0)),
                             n_cross=int(vc.get("cross", 0)), n_excluded=int(gg["core"].isna().sum())))
    return pd.DataFrame(rows)


def check2_core_programmes(ctx: Context, save: Callable) -> Dict[str, pd.DataFrame]:
    cfg = ctx.cfg
    log("CHECK 2: DHS/MICS-only same vs cross-programme test")
    fa = family_audit(ctx.raw)
    save(fa, "C2_family_audit.csv")
    print("\nSources inside each family (rows):")
    print(fa.groupby("family").apply(lambda g: ", ".join(f"{r.src}={r.n_rows}" for r in g.itertuples())).to_string())
    all_kind, all_nug, all_rep, all_rule, all_cnt = [], [], [], [], []
    for definition in cfg.core_definitions:
        log(f"  core definition = {definition}")
        rc = core_rows(ctx.rows, cfg, definition)
        cells_c = a1.build_cells(rc)
        ppc = attach_core_label(ctx.ppk, cells_c, cfg)
        cnt = core_kind_counts(ppc, cfg).assign(core_def=definition)
        all_cnt.append(cnt)
        kt = core_contrast_table(ppc, cfg).assign(core_def=definition)
        all_kind.append(kt)
        # raw-row analyses on DHS/MICS pairs only (everything else is 'unclear' and ignored)
        und = tuple(sorted((set(ctx.raw["family"].unique()) | {"OTHER"}) - {c.upper() for c in cfg.core_families}))
        cfg_core = dataclasses.replace(cfg, undefined_families=und)
        pairs = {t: a1.make_pair_table(rc[t], cfg_core) for t in cfg.targets}
        nug = a1.nugget_regression_table(pairs, cfg_core).assign(core_def=definition)
        rep = a1.replicate_table(pairs, cfg_core).assign(core_def=definition)
        nn = a1.nnls_nugget_all_pairs({t: P[P["kind"].isin(["same", "cross"])] for t, P in pairs.items()},
                                      cfg_core).assign(core_def=definition)
        all_nug.append(nug)
        all_rep.append(rep)
        pooled = kt[kt["comparison"] == "cross_vs_same_pooled"]
        verdict, rule_tab = a1.decision_rule(pooled, nug, nn, cfg)
        rule_tab = rule_tab.assign(core_def=definition, bucket_used="1-2y", verdict=verdict)
        if verdict.startswith("INSUFFICIENT"):
            # pre-declared power fallback: relabel the pooled 1-5y bucket as the rule's bucket
            alt = pooled[pooled["bucket"] == "1-5y"].assign(bucket="1-2y")
            v2, t2 = a1.decision_rule(alt, nug, nn, cfg)
            verdict = f"{verdict}  |  FALLBACK (1-5y pooled): {v2}"
            rule_tab = pd.concat([rule_tab, t2.assign(core_def=definition, bucket_used="1-5y", verdict=v2)],
                                 ignore_index=True)
        all_rule.append(rule_tab)
        print(f"\n--- core definition: {definition} ---")
        print("Evaluated pairs by label (primary source, 1-2y and All):")
        print(cnt[(cnt["src_file"] == cfg.primary_src) & cnt["bucket"].isin(["1-2y", "All"])].to_string(index=False))
        show = pooled[(pooled["metric"] == "MSE") & (pooled["predictor"] == "persistence") & pooled["diff"].notna()
                      & pooled["bucket"].isin(["1-2y", "1-5y", "All"])]
        print("\nPersistence MSE, cross minus same (pooled DHS-DHS / MICS-MICS), pp^2:")
        print(show[["src_file", "target", "bucket", "n_same", "n_cross", "same", "cross", "diff", "diff_lo", "diff_hi",
                    "adj_diff", "adj_lo", "adj_hi", "rel_halfwidth", "null_credible"]].round(3).to_string(index=False))
        print("\nRegression nugget (hmax = %d, raw scale):" % cfg.h5_maxh)
        print(nug[(nug["hmax"] == cfg.h5_maxh) & (nug["scale"] == "raw")][
            ["target", "n_same", "n_cross", "n_same_h0", "c0_same", "c0_same_lo", "c0_same_hi", "beta_cross",
             "beta_lo", "beta_hi"]].round(3).to_string(index=False))
        print("\nDecision rule on DHS/MICS only:", verdict)
    out = dict(kind=pd.concat(all_kind, ignore_index=True), nugget=pd.concat(all_nug, ignore_index=True),
               replicates=pd.concat(all_rep, ignore_index=True), rule=pd.concat(all_rule, ignore_index=True),
               counts=pd.concat(all_cnt, ignore_index=True))
    save(out["kind"], "C2_core_kind_contrast.csv")
    save(out["nugget"], "C2_core_nugget_regression.csv")
    save(out["replicates"], "C2_core_replicates.csv")
    save(out["rule"], "C2_core_decision_rule.csv")
    save(out["counts"], "C2_core_kind_counts.csv")
    fig_core_contrast(out["kind"], f"{cfg.out_dir}/fig_C2_core_contrast.png", cfg)
    return out


def fig_core_contrast(kt: pd.DataFrame, path: str, cfg: ExtConfig) -> None:
    """Persistence MSE difference (cross - same) for DHS/MICS-only vs the NB6b all-defined-families result."""
    prev_path = os.path.join(cfg.root, "results_nb06b", "01_kind_contrast.csv")
    prev = pd.read_csv(prev_path) if os.path.exists(prev_path) else None
    buckets = ["1-2y", "3-5y", "6y+"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, t in zip(axes.ravel(), cfg.targets):
        series = []
        if prev is not None:
            p = prev[(prev["src_file"] == cfg.primary_src) & (prev["target"] == t) & (prev["predictor"] == "persistence")
                     & (prev["metric"] == "MSE")].set_index("bucket").reindex(buckets)
            series.append(("NB6b: all defined families", p[["diff", "diff_lo", "diff_hi"]], "#7f7f7f"))
        for k, (definition, col) in enumerate((("family", "#d62728"), ("strict", "#1f77b4"))):
            q = kt[(kt["core_def"] == definition) & (kt["src_file"] == cfg.primary_src) & (kt["target"] == t)
                   & (kt["predictor"] == "persistence") & (kt["metric"] == "MSE")
                   & (kt["comparison"] == "cross_vs_same_pooled")].set_index("bucket").reindex(buckets)
            if "diff" in q:
                series.append((f"DHS/MICS only ({definition})", q[["diff", "diff_lo", "diff_hi"]], col))
        for j, (lab, s, col) in enumerate(series):
            y = s["diff"].values.astype(float)
            err = np.vstack([y - s["diff_lo"].values, s["diff_hi"].values - y])
            ax.errorbar(np.arange(len(buckets)) + (j - 1) * 0.15, y, yerr=np.nan_to_num(err), fmt="o", capsize=3,
                        color=col, label=lab)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels(buckets)
        ax.set_title(t)
        ax.set_ylabel("cross minus same (pp$^2$)")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Persistence MSE: cross- minus same-programme pairs (95% country-cluster CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# =============================================================================================
# 4. CHECK 3 -- FOOTNOTES (audit, token inspection, exclusion sensitivity)
# =============================================================================================
def footnote_raw_strings(raw: pd.DataFrame, cfg: ExtConfig, top: int = 40) -> pd.DataFrame:
    """Raw footnote strings by indicator column, for MANUAL lookup in the JME documentation."""
    rows = []
    for t, c in footnote_columns(raw, cfg).items():
        if c is None:
            continue
        vc = raw[c].dropna().astype(str).str.strip()
        vc = vc[vc != ""].value_counts().head(top)
        rows += [dict(indicator=t, column=c, footnote=k, n_rows=int(v)) for k, v in vc.items()]
    return pd.DataFrame(rows)


def footnote_audit_table(rows: Dict[str, pd.DataFrame], pairs: Dict[str, pd.DataFrame], cfg: ExtConfig) -> pd.DataFrame:
    """
    For each indicator and token: ratio of the mean squared difference of near-simultaneous raw pairs involving a
    row that carries the token to that of pairs involving NO footnoted row (country-clustered CI).  Reported
    within SAME-programme pairs (primary: footnotes correlate with programme type, which would confound the
    all-pairs ratio) and for ALL pairs.  Descriptive only: a ratio > 1 is not evidence of what the code means.
    """
    out = []
    for t, d in rows.items():
        tok = d.set_index("rid")["fn_tokens"]
        freq: Dict[str, int] = {}
        for s in tok:
            for k in s:
                freq[k] = freq.get(k, 0) + 1
        rid_any = set(tok.index[tok.map(len) > 0])
        P = pairs[t]
        P = P[P["h"] <= cfg.fn_max_h]
        base = ~(P["rid_a"].isin(rid_any) | P["rid_b"].isin(rid_any))
        for k, f in sorted(freq.items(), key=lambda kv: -kv[1]):
            if f < cfg.fn_min_rows:
                continue
            rid_k = set(tok.index[tok.map(lambda s: k in s)])
            has = P["rid_a"].isin(rid_k) | P["rid_b"].isin(rid_k)
            for stratum in ("same", "all"):
                m = (P["kind"] == "same") if stratum == "same" else pd.Series(True, index=P.index)
                n_has, n_base = int((has & m).sum()), int((base & m).sum())
                rec = dict(target=t, token=k, stratum=stratum, n_rows=f, n_pairs_with=n_has, n_pairs_baseline=n_base)
                if n_has < 10 or n_base < 10:
                    rec["note"] = "too few pairs"
                    out.append(rec)
                    continue
                z = P[m].assign(xh=P.loc[m, "d2"] * has[m], ch=has[m].astype(float),
                                xb=P.loc[m, "d2"] * base[m], cb=base[m].astype(float))
                e, lo, hi = cluster_bootstrap(
                    z, "ISO code", ["xh", "ch", "xb", "cb"],
                    lambda S: (S[..., 0] / S[..., 1]) / (S[..., 2] / S[..., 3]), cfg.n_boot, cfg.seed)
                rec.update(msd_with=float(z["xh"].sum() / z["ch"].sum()), msd_baseline=float(z["xb"].sum() / z["cb"].sum()),
                           ratio=float(e), ratio_lo=float(lo), ratio_hi=float(hi), ratio_gt1=bool(lo > 1))
                out.append(rec)
    return pd.DataFrame(out)


def inspect_token(rows: Dict[str, pd.DataFrame], pairs: Dict[str, pd.DataFrame], token: str,
                  cfg: ExtConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Is `token` a duplicate-series marker?  Lists every row carrying it with its nearest counterpart (same country,
    within `near_dup_years`) and compares, per indicator, the share of tagged rows that have a NEAR-IDENTICAL
    counterpart (|difference| < `near_dup_tol` pp) with the share among untagged rows.  A much higher share among
    tagged rows supports a duplicate/re-analysis reading; it does not prove it.
    """
    detail, summ = [], []
    for t, d in rows.items():
        tagged_ids = set(d.loc[d["fn_tokens"].map(lambda s: token in s), "rid"])
        if not tagged_ids:
            continue
        P = pairs[t]
        near = P[(P["h"] <= cfg.near_dup_years) & (P["d"].abs() < cfg.near_dup_tol)]
        near_ids = set(near["rid_a"]) | set(near["rid_b"])
        rid_to_row = d.set_index("rid")
        for rid in sorted(tagged_ids):
            r = rid_to_row.loc[rid]
            oth = d[(d["ISO code"] == r["ISO code"]) & (d["rid"] != rid) & ((d["Year*"] - r["Year*"]).abs() <= cfg.near_dup_years)]
            if len(oth):
                j = (oth["y"] - r["y"]).abs().idxmin()
                nearest = dict(nearest_src=oth.loc[j, "src"], nearest_year=int(oth.loc[j, "Year*"]),
                               nearest_abs_diff=float(abs(oth.loc[j, "y"] - r["y"])))
            else:
                nearest = dict(nearest_src=None, nearest_year=np.nan, nearest_abs_diff=np.nan)
            detail.append(dict(target=t, rid=rid, **{"ISO code": r["ISO code"]}, year=int(r["Year*"]), src=r["src"],
                               family=r["family"], value=float(r["y"]), n=float(r["n"]), footnote_raw=r["fn_raw"], **nearest))
        untagged = set(d["rid"]) - tagged_ids
        summ.append(dict(target=t, token=token, n_tagged=len(tagged_ids),
                         share_tagged_with_near_identical=len(tagged_ids & near_ids) / len(tagged_ids),
                         n_untagged=len(untagged),
                         share_untagged_with_near_identical=len(untagged & near_ids) / max(len(untagged), 1)))
    return pd.DataFrame(detail), pd.DataFrame(summ)


def sensitivity_modes(cfg: ExtConfig) -> List[Tuple[str, str, Tuple[str, ...]]]:
    modes = [("baseline", "none", ()), ("drop_any_footnote", "any", ())]
    if cfg.exclude_tokens:
        modes.append(("drop_doc_tokens", "tokens", tuple(cfg.exclude_tokens)))
    return modes


def _headline_stats(ctx: Context, label: str, mode: str, tokens: Sequence[str]) -> pd.DataFrame:
    """Key NB6b statistics recomputed after dropping flagged rows / evaluated pairs touching flagged cells."""
    cfg = ctx.cfg
    rows_f = flag_rows(ctx.rows, mode, tokens)
    cells_f = build_cells_flagged(rows_f)
    base = ctx.ppk[(ctx.ppk["src_file"] == cfg.primary_src) & (ctx.ppk["scheme"] == cfg.primary_scheme)
                   & (ctx.ppk["feature_set"] == "M0_Naive") & (ctx.ppk["variant"] == "Naive")]
    ppf = attach_cell_flags(base, cells_f)
    kept = ppf[~(ppf["flag_t"] | ppf["flag_t1"])]
    out = []
    for t in cfg.targets:
        out.append(dict(mode=label, target=t, statistic="share_evaluated_pairs_kept",
                        value=float((~(ppf[ppf["target"] == t]["flag_t"] | ppf[ppf["target"] == t]["flag_t1"])).mean()),
                        n=int((ppf["target"] == t).sum())))
    kt = a1.kind_contrast_table(kept, cfg) if len(kept) else pd.DataFrame()
    if len(kt) and "diff" in kt:
        k = kt[(kt["predictor"] == "persistence") & (kt["metric"] == "MSE") & kt["diff"].notna()]
        for _, r in k.iterrows():
            if r["bucket"] in ("1-2y", "All"):
                for stat, v, lo, hi in (("persMSE_same", r["same"], r["same_lo"], r["same_hi"]),
                                        ("persMSE_cross", r["cross"], r["cross_lo"], r["cross_hi"]),
                                        ("persMSE_cross_minus_same", r["diff"], r["diff_lo"], r["diff_hi"])):
                    out.append(dict(mode=label, target=r["target"], statistic=f"{stat}_{r['bucket']}", value=v,
                                    lo=lo, hi=hi, n=int(r["n_same"] + r["n_cross"])))
    pairs = {t: a1.make_pair_table(rows_f[t], cfg, drop_flagged=True) for t in cfg.targets}
    cfg_h = dataclasses.replace(cfg, nugget_hmax_grid=(cfg.h5_maxh,))
    nug = a1.nugget_regression_table(pairs, cfg_h)
    for _, r in nug[nug["scale"] == "raw"].iterrows():
        out.append(dict(mode=label, target=r["target"], statistic="c0_same_hmax3", value=r["c0_same"], lo=r["c0_same_lo"],
                        hi=r["c0_same_hi"], n=int(r["n_pairs"])))
        out.append(dict(mode=label, target=r["target"], statistic="beta_cross_hmax3", value=r["beta_cross"],
                        lo=r["beta_lo"], hi=r["beta_hi"], n=int(r["n_pairs"])))
    rep = a1.replicate_table(pairs, cfg)
    for t in cfg.targets:
        b, fname = a1.pick_b_reference(rep, t, cfg)
        out.append(dict(mode=label, target=t, statistic="B_comparable_sigma2", value=b, n=np.nan, detail=fname))
    return pd.DataFrame(out)


def check3_footnotes(ctx: Context, save: Callable) -> Dict[str, pd.DataFrame]:
    cfg = ctx.cfg
    log("CHECK 3: footnotes")
    raw_str = footnote_raw_strings(ctx.raw, cfg)
    save(raw_str, "C3_footnote_raw_strings.csv")
    print("\nMost common RAW footnote strings per indicator (look these up in the JME documentation):")
    if len(raw_str):
        print(raw_str.groupby("indicator").head(12).to_string(index=False))
    share = {t: float((d["fn_tokens"].map(len) > 0).mean()) for t, d in ctx.rows.items()}
    print("\nShare of rows carrying any footnote:", {t: f"{v:.0%}" for t, v in share.items()})
    pairs = {t: a1.make_pair_table(ctx.rows[t], cfg) for t in cfg.targets}
    audit = footnote_audit_table(ctx.rows, pairs, cfg)
    save(audit, "C3_footnote_audit.csv")
    if len(audit) and "ratio" in audit:
        a = audit[(audit["stratum"] == "same") & audit["ratio"].notna()]
        print("\nFootnote audit (same-programme near-simultaneous pairs): ratio of mean squared difference, token vs no footnote")
        print(a[["target", "token", "n_rows", "n_pairs_with", "ratio", "ratio_lo", "ratio_hi", "ratio_gt1"]]
              .round(2).to_string(index=False))
    details, summaries = [], []
    for tok in cfg.inspect_tokens:
        det, sm = inspect_token(ctx.rows, pairs, tok, cfg)
        details.append(det)
        summaries.append(sm)
        safe = tok.replace(":", "_")
        save(det, f"C3_token_{safe}_rows.csv")
        print(f"\nToken '{tok}': near-identical-counterpart share (|diff| < {cfg.near_dup_tol} pp, within "
              f"{cfg.near_dup_years} y), tagged vs untagged rows")
        print(sm.round(3).to_string(index=False) if len(sm) else "  (token not present)")
    if summaries:
        save(pd.concat(summaries, ignore_index=True), "C3_token_summary.csv")
    sens_parts = []
    for label, mode, toks in sensitivity_modes(cfg):
        log(f"  sensitivity mode: {label}")
        sens_parts.append(_headline_stats(ctx, label, mode, toks))
    sens = pd.concat(sens_parts, ignore_index=True)
    save(sens, "C3_footnote_sensitivity_long.csv")
    wide = sens.pivot_table(index=["target", "statistic"], columns="mode", values="value", aggfunc="first")
    if "baseline" in wide:
        for c in [c for c in wide.columns if c != "baseline"]:
            wide[f"delta_{c}"] = wide[c] - wide["baseline"]
    save(wide.reset_index(), "C3_footnote_sensitivity_wide.csv")
    print("\nFootnote-exclusion sensitivity (value by mode; delta = mode minus baseline):")
    print(wide.round(3).to_string())
    print("\nCaveat: 'drop_any_footnote' removes every footnoted row (large share of the data); evaluated pairs touching a "
          "removed row are dropped, but the models were trained on all rows, so this is a sensitivity analysis, not a re-run.")
    return dict(audit=audit, sensitivity=sens, raw_strings=raw_str)


# =============================================================================================
# 5. ORCHESTRATION
# =============================================================================================
def run(cfg: ExtConfig, checks: Sequence[int] = (1, 2, 3)) -> Dict[str, Dict[str, pd.DataFrame]]:
    os.makedirs(cfg.out_dir, exist_ok=True)

    def save(df: pd.DataFrame, name: str) -> None:
        df.to_csv(os.path.join(cfg.out_dir, name), index=False)

    ctx = build_context(cfg)
    res: Dict[str, Dict[str, pd.DataFrame]] = {}
    if 1 in checks:
        res["check1"] = check1_kalman_ablation(ctx, save)
    if 2 in checks:
        res["check2"] = check2_core_programmes(ctx, save)
    if 3 in checks:
        res["check3"] = check3_footnotes(ctx, save)
    notes = [
        "ANGLE 1 FOLLOW-UP CHECKS -- NOTES", "=" * 60,
        "Check 1: read the ablation table before writing ANY claim about noise-awareness; if KF_drift_only ~ KF_full,",
        "         the gain is drift, not noise-aware filtering.",
        "Check 2: DHS/MICS-only tests are lower-powered (fewer pairs); judge them by CI width, not only by sign.",
        "Check 3: footnote tokens were never interpreted by the code.  Fill --exclude-tokens ONLY from the JME",
        "         documentation, then re-run `--checks 3` and report the doc-based sensitivity next to the baseline.",
        f"All CIs: 95% percentile, country-clustered bootstrap (n_boot = {cfg.n_boot}).",
    ]
    with open(os.path.join(cfg.out_dir, "NOTES.txt"), "w") as fh:
        fh.write("\n".join(notes))
    print("\n" + "\n".join(notes))
    log(f"all outputs in {cfg.out_dir}")
    return res


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, pd.DataFrame]]:
    ap = argparse.ArgumentParser(description="Angle 1 follow-up checks (NB6c)")
    ap.add_argument("--root", default=os.environ.get("NB6_ROOT", ExtConfig().root))
    ap.add_argument("--checks", default="1,2,3", help="comma-separated subset of 1,2,3")
    ap.add_argument("--exclude-tokens", default="", help="DOC-BASED footnote tokens to drop, e.g. 'b,c,num:45'")
    ap.add_argument("--inspect-tokens", default=None, help="tokens to inspect for near-duplicate rows (default: num:45)")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="small bootstrap and grids (for checking only)")
    args, _ = ap.parse_known_args(argv)
    cfg = ExtConfig(root=args.root)
    if args.exclude_tokens:
        cfg.exclude_tokens = tuple(t.strip() for t in args.exclude_tokens.split(",") if t.strip())
    if args.inspect_tokens is not None:
        cfg.inspect_tokens = tuple(t.strip() for t in args.inspect_tokens.split(",") if t.strip())
    if args.fast:
        cfg.n_boot = 150
        cfg.kf_q_grid = tuple(np.logspace(-4, -0.5, 5))
        cfg.kf_kappa_grid = tuple(np.geomspace(0.125, 64.0, 5))
        cfg.kf_drift_grid = (0.0, 1.0)
    if args.n_boot:
        cfg.n_boot = args.n_boot
    return run(cfg, checks=tuple(int(c) for c in args.checks.split(",") if c.strip()))


if __name__ == "__main__":
    main()
