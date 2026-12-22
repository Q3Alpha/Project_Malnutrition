"""Stage 4, item 5: does adding World Bank covariates (M4) help beyond the latest survey (M1) when the
t>=2002 restriction (needed only for FAO) is dropped?

usage: python run_full_sample.py <project root> <out dir>

Runs the unchanged mal_pipeline evaluation (same origins 2010/13/16/19, training-only preprocessing,
Ridge and RF, headline [delta] form with the latest-survey inputs) for feature sets M1 and M4 only, in two ways:
  matched : pairs with Year_t >= 2002 (reference; same sample as the paper)
  full    : all pairs (Year_t >= 1983); training uses all history
Then (a) collapses to one record per (target, country, t, t+1) pair, (b) computes MAE skill vs persistence
and the paired country-clustered bootstrap contrast M4 - M1 (2000 draws, seed 0) as in the consolidation notebook.
Three configurations are reported:
  C0 matched     : train t>=2002, test t>=2002   (the paper's sample, local re-run)
  C1 full-train  : train all,     test t>=2002   (same test pairs as C0, more training data)
  C2 full        : train all,     test all       (more training data and more test pairs)
"""
import sys, os
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "notebooks", "Angles"))
os.makedirs(out, exist_ok=True)
import numpy as np, pandas as pd
from mal_pipeline import *
from angle1_fixes import cluster_bootstrap

ORIGINS = [2010, 2013, 2016, 2019]
N_BOOT, SEED = 2000, 0
KEY = ["target", "ISO code", "Year_t", "Year_t1"]
BUCKETS = ["1-2y", "3-5y", "6y+", "All"]

df = pd.read_csv(os.path.join(root, "dataset_files", "df_master_02_with_fs.csv")).sort_values(["ISO code", "Year*"]).reset_index(drop=True)
assert not df.duplicated(["ISO code", "Year*"]).any()
wb_cols, fs_cols = infer_feature_cols(df)
FS = {k: v for k, v in make_feature_sets(wb_cols, []).items() if k in ("M1_Baseline", "M4_Base+WB")}
FS["M1Y_Base+Year"] = dict(use_base=True, ext=["Year_t"])      # diagnostic: latest-survey inputs + calendar year of the latest survey


def run(min_year_t, tag, origins=ORIGINS):
    pairs = {t: build_pairs(df, t, ext_cols=wb_cols, min_year_t=min_year_t) for t in TARGETS}
    for p in pairs.values():
        p["Year_t_age"] = 0.0                                  # constant aux column required by Preprocessor
    for t, p in pairs.items():
        print(f"[{tag}] {t:<15} pairs={len(p):>4} countries={p['ISO code'].nunique():>3}")
    pr = evaluate(pairs, FS, "temporal", origins=origins, model_names=["Ridge", "RF"], n_jobs=2)
    pr.to_csv(os.path.join(out, f"preds_{tag}.csv"), index=False)
    return pr


p_matched = run(2002, "matched")
p_full = run(None, "full")
ORIGINS_WIDE = [2004, 2007, 2010, 2013, 2016, 2019]
p_wide = run(None, "fullwide", ORIGINS_WIDE)


def collapse(d0, fs, var):
    d = d0[(d0.feature_set == fs) & (d0.variant == var)].copy()
    d["ae"] = (d.y_true - d.y_pred).abs()
    d["se"] = (d.y_true - d.y_pred) ** 2
    return d.groupby(KEY, as_index=False).agg(ae=("ae", "mean"), se=("se", "mean"), horizon=("horizon", "first"),
                                              y_true=("y_true", "first"), y_naive=("y_naive", "first"))


FSN = {"M1": "M1_Baseline", "M4": "M4_Base+WB", "M1Y": "M1Y_Base+Year"}
COMPARE = [("M4", "M1"), ("M1Y", "M1"), ("M4", "M1Y")]


def table(preds, test_min_year, cfg):
    d0 = preds[preds.Year_t >= test_min_year] if test_min_year else preds
    rows, con = [], []
    for v in ("Ridge[Δ]", "RF[Δ]"):
        parts = {k: collapse(d0, fs, v) for k, fs in FSN.items()}
        w = parts["M1"].rename(columns={"ae": "ae_M1", "se": "se_M1"})
        for k in ("M4", "M1Y"):
            w = w.merge(parts[k][KEY + ["ae", "se"]].rename(columns={"ae": f"ae_{k}", "se": f"se_{k}"}), on=KEY)
            assert len(w) == len(parts["M1"]) == len(parts[k])
        w["ae_naive"] = (w.y_true - w.y_naive).abs()
        w["h_bucket"] = pd.cut(w.horizon, [0, 2, 5, 100], labels=BUCKETS[:3])
        for t in TARGETS:
            wt = w[w.target == t]
            for b in BUCKETS:
                g = wt if b == "All" else wt[wt.h_bucket == b]
                if g["ISO code"].nunique() < 10:
                    continue
                for nm in FSN:
                    z = g[["ISO code", f"ae_{nm}", "ae_naive"]].rename(columns={f"ae_{nm}": "ae"})
                    e, lo, hi = cluster_bootstrap(z, "ISO code", ["ae", "ae_naive"], lambda S: 1 - S[..., 0] / S[..., 1], N_BOOT, SEED)
                    rows.append(dict(config=cfg, model=v, target=t, bucket=b, fs=nm, n_pairs=len(g), n_countries=g["ISO code"].nunique(),
                                     MAE=g[f"ae_{nm}"].mean(), MAE_naive=g.ae_naive.mean(), skill=float(e), skill_lo=float(lo), skill_hi=float(hi)))
                for A, B in COMPARE:
                    for met in ("MAE", "MSE"):
                        pre = "ae" if met == "MAE" else "se"
                        z = pd.DataFrame({"ISO code": g["ISO code"], "d": g[f"{pre}_{A}"] - g[f"{pre}_{B}"]})
                        e, lo, hi = cluster_bootstrap(z, "ISO code", ["d"], lambda S: S[..., 0] / S[..., 1], N_BOOT, SEED)
                        con.append(dict(config=cfg, model=v, target=t, bucket=b, metric=met, A=A, B=B, n_pairs=len(g), n_countries=g["ISO code"].nunique(),
                                        B_MAE=g[f"ae_{B}"].mean(), diff=float(e), lo=float(lo), hi=float(hi),
                                        A_better=bool(hi < 0), B_better=bool(lo > 0)))
    return pd.DataFrame(rows), pd.DataFrame(con)


R, C = [], []
for preds, tmin, cfg in ((p_matched, None, "C0_matched"), (p_full, 2002, "C1_fulltrain_matchedtest"), (p_full, None, "C2_full"), (p_wide, None, "C3_full_wide_origins")):
    r, c = table(preds, tmin, cfg); R.append(r); C.append(c)
R = pd.concat(R, ignore_index=True); C = pd.concat(C, ignore_index=True)
R.to_csv(os.path.join(out, "S_skill.csv"), index=False)
C.to_csv(os.path.join(out, "S_contrasts.csv"), index=False)

# summary printout
for A, B in COMPARE:
    a = C[(C.bucket == "All") & (C.metric == "MAE") & (C.A == A) & (C.B == B)].copy()
    a["se"] = (a.hi - a.lo) / (2 * 1.96); a["mde"] = 2.8 * a.se; a["mde_rel"] = a.mde / a.B_MAE
    for cfg, g in a.groupby("config"):
        print(f"\n== {A} - {B} | {cfg}: {len(g)} contrasts | {A} better {int(g.A_better.sum())} | {B} better {int(g.B_better.sum())} | "
              f"pairs {g.n_pairs.min()}-{g.n_pairs.max()} | MDE {g.mde.min():.3f}-{g.mde.max():.3f} pp ({100*g.mde_rel.min():.1f}-{100*g.mde_rel.max():.1f}% of {B} MAE) | "
              f"largest admitted improvement {(-g.lo).max():.3f} pp")
        print(g[["model", "target", "n_pairs", "B_MAE", "diff", "lo", "hi"]].round(3).to_string(index=False))
