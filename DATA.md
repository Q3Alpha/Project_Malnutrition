# Data

No data is stored in this repository. Download the public sources below and place them as shown.

## Folder to create (next to `mal_pipeline.py`)

```
Project_Malnutrition/
  mal_pipeline.py
  dataset_files/            <- you create this (it is git-ignored)
    JME_Database_March_2026.csv
    df_master_01.csv                (built by notebook 01)
    df_master_02_with_fs.csv        (built by notebook 04; 1164 rows x 92 columns)
```

## Sources

| Source | What | Used for |
|---|---|---|
| UNICEF / WHO / World Bank **Joint Child Malnutrition Estimates (JME)**, March 2026 release | survey-based prevalence of stunting, wasting, severe wasting, underweight (country x survey year) | targets (the file `JME_Database_March_2026.csv`) |
| **World Bank WDI** (World Development Indicators) | national covariates (GDP, mortality, immunisation, etc.) | notebook 01 downloads it through the WDI API |
| **FAOSTAT** Food Security and Nutrition indicators (`Food_Security_Data_E_All_Data_Normalized.csv`) | food-security covariates (prefix `fs_`) | notebook 04 |

## How the master table is built

1. Notebook `01_Data_preparation` reads the JME file, pulls the World Bank WDI covariates through the WDI API (`wbgapi`), merges them, and writes `df_master_01.csv` (one row per country x survey: targets, WDI covariates and their `*_age` columns, UN region, sub-region, income class). The raw WDI pulls were cached as `wdi_raw_*.csv`.
2. Notebook `04_FAO_Data_Preparing` reads the FAOSTAT file, builds the `fs_*` covariates and writes `df_master_02_with_fs.csv`.
3. Notebooks `02`, `03` and `05` evaluate baselines on these tables (they do not create new data files).

All later notebooks read `dataset_files/df_master_02_with_fs.csv`.

Please follow the terms of use of each provider. JME, WDI and FAOSTAT are public.
