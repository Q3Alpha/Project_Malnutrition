# Project_Malnutrition

Code, notebooks and result tables for the paper

**Pooling Across Countries Beats Persistence: Forecasting Child Malnutrition from Irregular Surveys with a Leakage-Controlled Benchmark**
Syed Asif Johan, Rajshahi University of Engineering & Technology (RUET), Bangladesh.
Contact: 2103033@student.ruet.ac.bd, connect.syedasifjohan@gmail.com

The task: given the latest national survey of child malnutrition, predict the value at the next survey (irregular gaps), for four indicators (severe wasting, wasting, underweight, stunting). Skill is `1 - MAE / MAE_persistence`, with a rolling-origin protocol (origins 2010, 2013, 2016, 2019) and a country-clustered bootstrap (2000 draws, seed 0).

## What is here

```
mal_pipeline.py            core pipeline: pairs, leakage-free splits, preprocessing, Ridge/RF, metrics
notebooks/                 notebooks 01-11 (executed, outputs kept)
notebooks/Tasks/           Task 2, 3, 5, 8, 9 notebooks (extra analyses)
notebooks/Angles/          survey-noise-floor analysis (Angle 1)
results_*/                 small result tables from those notebooks (no prediction dumps over 5 MB)
paper_analysis/analysis/   scripts that build the paper's tables, figures and numbers
paper_analysis/analysis/rerun161/   local re-runs under scikit-learn 1.6.1 (appendix tables)
paper_analysis/results/    the generated tables (.tex), figures and JSON numbers
DATA.md                    where to get the data (not included)
requirements.txt           pinned versions
```

## Data

No data is included. See [DATA.md](DATA.md). Create `dataset_files/` next to `mal_pipeline.py` and put `df_master_02_with_fs.csv` there (notebooks 01 and 04 build it from the public JME, WDI and FAOSTAT sources).

## Environment

The reported numbers come from Google Colab (Python 3.12/3.13) with `numpy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `numpyro 0.22.0`, `jax 0.11.1`, `torch 2.14.1`. **Use scikit-learn 1.6.1**: version 1.9.1 gives different RidgeCV predictions. See `requirements.txt`.

## Order to reproduce

Run the notebooks in Colab (they are written for Google Drive; each starts with a cell that mounts Drive and sets the project folder, `/content/drive/MyDrive/Project_malnutration` in the early notebooks; change it to your folder). Notebooks 10, 10b, 11 and the Tasks find the project folder themselves (they need `mal_pipeline.py` and `dataset_files/df_master_02_with_fs.csv`).

| Step | Notebook | What it does | Runtime |
|---|---|---|---|
| 1 | `01_Data_preparation` | JME + WDI -> `df_master_01.csv` | CPU |
| 2 | `02_Baseline_t1` | persistence and ML baselines | CPU |
| 3 | `03_WorldBank_Features` | adds World Bank covariates to the baselines | CPU |
| 4 | `04_FAO_Data_Preparing` | FAOSTAT covariates -> `df_master_02_with_fs.csv` | CPU |
| 5 | `05_FAO_Data_Work` | evaluates all feature sets | CPU |
| 6 | `06_consolidation` | one record per country pair, unique-pair tables, Kalman rows (`results_ai4ts/`) | CPU |
| 7 | `07_foundation_models_colab`, `09_fm_locf_colab` | zero-shot foundation models. Inputs are made by `paper_analysis/analysis/rerun161/export_fm_inputs.py <project root> <out dir>` | GPU (T4) |
| 8 | `10_bayesian_hierarchical_colab` (all history), `10b_bayesian_fairness_check_hist2002` (from 2002) | main HB-trend model (NumPyro NUTS) | CPU or GPU |
| 9 | `11_grud_irregular_colab_kaggle` | GRU-D style model, all history | GPU |
| 10 | `Tasks/Task2` history-aware Ridge/RF; `Task3` HB pooling variants; `Task5` HB 80% intervals; `Task8` GRU-D on the 2002 window; `Task9` four-chain MCMC diagnostics | reviewer-requested checks | CPU or GPU |
| 11 | `Angles/` | survey-noise floor | CPU |
| 12 | `paper_analysis/analysis/*.py`, `rerun161/run_all.sh` | tables, figures, numbers | CPU, local |

Each script in `paper_analysis/analysis/` states its arguments in its header (project root, and the folders of the downloaded notebook results). `rerun161/run_all.sh <project root> <work dir> <fm_preds.csv>` re-runs the local analyses in about 6 minutes on 2 cores.

## Where the headline numbers are

Main model: HB-trend (hierarchical Bayesian, logit scale, country intercept and slope pooled to sub-region then global, Student-t noise), history from 2002, level read-out. Skill against persistence: +0.26 (severe wasting), +0.21 (wasting), +0.22 (underweight), +0.29 (stunting). Tables: `paper_analysis/results/tab_main_v2.tex`, `tab_baselines.tex`, `tab_app_*.tex`; raw summaries in `results_nb10b/hb_skill.csv`, `results_task3_hb_pooling/`, `results_task9_mcmc_4chains/`.

## Notes

- The HB-trend model was chosen after looking at results (post hoc); the held-out check is in `paper_analysis/results/selection_numbers.json`.
- Large prediction files and checkpoints are not stored here; rerunning the notebooks recreates them.

## Licence and citation

Code: MIT (`LICENSE`). Result tables and figures: CC-BY-4.0. Please cite via `CITATION.cff`.
