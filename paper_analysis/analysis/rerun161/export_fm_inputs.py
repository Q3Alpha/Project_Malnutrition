"""Export self-contained inputs for the Colab foundation-model run (matched sample, Year_t>=2002, origins 2010/13/16/19).
usage: python export_fm_inputs.py <project root> <out dir>
Writes fm_inputs.npz (preprocessed Ridge/RF-identical matrices for TabPFN) and fm_series.csv / fm_tests.csv (survey histories + test pairs)."""
import sys, os, json
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); os.makedirs(out, exist_ok=True)
import numpy as np, pandas as pd
from mal_pipeline import TARGETS, build_pairs, infer_feature_cols, temporal_splits, assert_no_leak, Preprocessor
ORIGINS = [2010, 2013, 2016, 2019]
df = pd.read_csv(os.path.join(root, "dataset_files", "df_master_02_with_fs.csv")).sort_values(["ISO code", "Year*"]).reset_index(drop=True)
wb_cols, _ = infer_feature_cols(df)
IND = [f"{t}_t" for t in TARGETS]; BASE = ["horizon"] + IND
arrs, tests, series = {}, [], []
for t in TARGETS:
    s = df[["ISO code", "Year*", t]].dropna().rename(columns={"Year*": "year", t: "value"}); s["target"] = t
    series.append(s)
    pairs = build_pairs(df, t, ext_cols=wb_cols, min_year_t=2002)
    for sid, tr, te, origin in temporal_splits(pairs, ORIGINS):
        if len(tr) < 100 or len(te) < 15: continue
        assert_no_leak("temporal", tr, te, origin)
        for vn, ext in (("M1", []), ("M4", wb_cols)):
            prep = Preprocessor(BASE, ext).fit(tr)
            k = f"{t}|{sid}|{vn}"
            arrs[k + "|Xtr"] = prep.transform(tr); arrs[k + "|ytr"] = (tr["y_t1"] - tr[f"{t}_t"]).values
            arrs[k + "|Xte"] = prep.transform(te)
        m = te[["ISO code", "Year_t", "Year_t1", "horizon", "y_t1", f"{t}_t"]].rename(columns={"y_t1": "y_true", f"{t}_t": "y_naive"})
        m["split"], m["target"] = sid, t; tests.append(m)
np.savez_compressed(os.path.join(out, "fm_inputs.npz"), **arrs)
pd.concat(series).to_csv(os.path.join(out, "fm_series.csv"), index=False)
pd.concat(tests).to_csv(os.path.join(out, "fm_tests.csv"), index=False)
print({k: (len(v)) for k, v in list(arrs.items())[:3]}, len(arrs), "arrays;", sum(len(x) for x in tests), "test rows")
