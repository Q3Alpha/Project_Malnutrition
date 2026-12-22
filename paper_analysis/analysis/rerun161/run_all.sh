#!/bin/sh
# Re-runs the local analyses of Appendices A (full history, redesign, year, ablation, conformal) in the SAME library versions as the Colab runs.
# Environment: Python >= 3.11 with  numpy==2.4.6 pandas==2.2.3 scikit-learn==1.6.1 scipy matplotlib  (scikit-learn 1.9.1 gives different RidgeCV predictions).
# usage: sh run_all.sh <project root (mal_pipeline.py, dataset_files/, notebooks/Angles/)> <work dir> <fm_preds.csv from the Colab foundation-model notebook>
set -e
ROOT=$1; W=$2; FM=$3; HERE=$(dirname "$0"); mkdir -p $W/stage4 $W/stage5 $W/stage6 $W/tables
python $HERE/run_full_sample.py $ROOT $W/stage4
python $HERE/train_history_effect.py $ROOT $W/stage4
python $HERE/make_stage4_tables.py $W/stage4 $W/tables
python $HERE/run_redesign.py $ROOT $W/stage5
ONLY='M1[delta],L5[delta],M1Y[delta],L5Y[delta]' SUFFIX=_year python $HERE/run_redesign.py $ROOT $W/stage5
python $HERE/analyze_redesign.py $ROOT $W/stage5
python $HERE/analyze_year.py $ROOT $W/stage5
python $HERE/make_stage5_tables.py $W/stage5 $W/tables
python $HERE/make_year_table.py $W/stage5 $W/tables
cp $FM $W/stage5/fm_preds.csv; python $HERE/merge_fm.py $ROOT $W/stage5 $W/stage5/fm_preds.csv $W/tables
python $HERE/run_ablation.py $ROOT $W/stage6
python $HERE/analyze_stage6.py $ROOT $W/stage5 $W/stage6
python $HERE/make_stage6_tables.py $W/stage6 $W/tables   # NB: do not copy tab_app_region.tex from here; the paper's region table is built by make_tables_v2.py
# about 6 minutes on 2 CPU cores
