# Phase 1 – Reproduction of "An IoT enabled system for enhanced air quality monitoring and prediction on the edge"

**Course:** Machine Learning, FAST-NUCES Islamabad – Semester Project, Phase 1 (Base Paper Implementation)
**Group 43:** Imtishal Haq (24I-2556), Laiba Basharat (24I-2041)

**Base paper:** Moursi, A.S., El-Fishawy, N., Djahel, S., Shouman, M.A. (2021). *Complex & Intelligent Systems* 7, 2923–2947.
DOI: https://doi.org/10.1007/s40747-021-00476-w

## What this code does

It reproduces the **cloud (PC) prediction side** of the paper: predicting the PM2.5 value of the next hour in Beijing with six
machine-learning models (LSTM, RF, ET, GB, XGB, XGBRF). Each model is used

- (a) alone on a 24-hour lag window of PM2.5, wind and rain (72 inputs), and
- (b) hosted inside a NARX structure with four exogenous (delay, order) settings: (0,1), (0,24), (8,1), (24,24).

That gives 6 models x 5 input settings = 30 combinations, evaluated with RMSE, NRMSE, R², index of agreement (IA) and training time.

**Not reproduced:** the Raspberry Pi / edge experiments, the IoT sensor hardware and the low-cost-sensor calibration.

## Folder structure

```
i242041_i242556_phase1/
├── README.md
├── requirements.txt
├── data/
│   └── PRSA_data_2010.1.1-2014.12.31.csv      dataset (see "Dataset"; can be re-downloaded)
├── src/
│   ├── download_data.py        downloads the dataset and checks it against Table 2 of the paper
│   ├── data_utils.py           cleaning + plain lag table + NARX table builder (Eq. 1 of the paper)
│   ├── models.py               the six models (LSTM in TensorFlow; RF, ET, GB in scikit-learn; XGB, XGBRF in XGBoost)
│   ├── metrics.py              RMSE, NRMSE, R², IA (Eqs. 10-13 of the paper)
│   ├── run_experiments.py      runs the experiments, appends results to results/fold_results.csv
│   ├── make_assets.py          builds the result tables and the basic figures from fold_results.csv
│   └── make_report_figures.py  builds the report-style figures from the result tables
└── results/
    ├── fold_results.csv            one row per (model, setting, fold): all metrics and times
    ├── fold5_predictions.csv       first 48 hours of fold 5 for every combination (for the real-vs-predicted plot)
    ├── table_main_common_folds.csv 30 combinations averaged over the same 3 folds (Tables 1-3 of the report)
    ├── table_main_std_over_folds.csv  standard deviation over folds
    ├── table_10fold_models.csv     10-fold averages (Table 4 of the report)
    ├── summary_checks.txt          best/worst model summary
    ├── figures/                    basic figures made by make_assets.py
    └── figures_report/             report figures made by make_report_figures.py (the ones used in the report)
```

## Setup

Tested with Python 3.12 (scikit-learn 1.9.1, xgboost 3.4.1, TensorFlow CPU 2.21, numpy 2.5.4, pandas 3.0.6, matplotlib).

```
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

**Source:** UCI Machine Learning Repository, "Beijing PM2.5 Data"
https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data (DOI 10.24432/C5JS49)

Hourly records, 1 Jan 2010 – 31 Dec 2014: 43,824 rows, 2,067 with missing PM2.5 (41,757 usable).
The code uses three columns: `pm2.5`, `Iws` (cumulated wind speed) and `Ir` (cumulated hours of rain).

A copy of the CSV is included in `data/` for convenience (about 2 MB). To download it again, run from the project root:

```
python src/download_data.py
```

The script tries the UCI link above first and falls back to a public GitHub copy of the same CSV only if UCI cannot be reached.
Whichever source is used, the script asserts that the file has 43,824 rows and 41,757 PM2.5 values (Table 2 of the paper) and stops with an error if not.

## Reproducing the results

Run every command from the project root.

```
python src/download_data.py          # optional if data/ already contains the CSV
python src/run_experiments.py        # default run (see "Fold policy"), about 75 minutes
python src/make_assets.py            # result tables + basic figures -> results/
python src/make_report_figures.py    # report figures -> results/figures_report/
```

Useful variants:

```
python src/run_experiments.py --folds all                                       # all 10 folds for every model (several hours)
python src/run_experiments.py --models XGB XGBRF                                # only some models
python src/run_experiments.py --models LSTM --configs NARX_d8_o1 --folds all    # the paper's headline model on 10 folds
```

Setting names: `none` (no NARX), `NARX_d0_o1`, `NARX_d0_o24`, `NARX_d8_o1`, `NARX_d24_o24` (d = delay, o = order).

**Important:** `results/fold_results.csv` is already filled with the results reported in the report. `run_experiments.py` **skips**
every (model, setting, fold) that is already in that file, so running it again does nothing. To redo the experiments from scratch,
delete `results/fold_results.csv` and `results/fold5_predictions.csv` first.

### Fold policy

- XGB and XGBRF use all 10 folds.
- RF, ET, GB and LSTM use 3 folds (fold numbers 2, 5 and 8; indices 1, 4, 7 in the code) because they are slow on one CPU core.
- The LSTM with NARX (delay 8, order 1), the paper's headline model, was additionally run on all 10 folds.
- All main comparison tables average every model over the same 3 folds so the models are compared fairly. Fold 5 is also the fold used for the 48-hour plots.

### Seeds and reproducibility

- `random_state=42` for all tree-based models and `tf.keras.utils.set_random_seed(42)` for the LSTM.
- KFold uses 10 splits **without shuffling**, as in the paper.
- Tree-based results should repeat exactly on the same library versions. LSTM results may differ slightly on a re-run because TensorFlow on CPU is not fully deterministic.
- Training times depend on the machine and will differ.

### Environment used for the reported results

Single CPU core, 4 GB RAM, no GPU. The default run takes about 75 minutes.

## How the paper was implemented

- Rows with missing PM2.5 are removed (43,824 → 41,757); no imputation.
- Plain models: 24 past hours x 3 variables = 72 inputs.
- NARX models: 24 past PM2.5 values + q past values each of wind and rain at delay d (Eq. 1 of the paper), so (0,1) has 26 inputs and (24,24) has 72.
- Target: PM2.5 of the next hour. All settings start at the same row (index 47), giving 41,709 samples, so every model is tested on exactly the same rows.
- RF, ET, GB, XGB, XGBRF use library defaults (as in the paper).
- LSTM: LSTM(128, ReLU) → Dense(50, ReLU) → Dense(1), Adam, MAE loss, batch size 72, 25 epochs; inputs and target standardised with the training part of each fold only, predictions converted back to µg/m³.

## Results summary (3-fold common comparison, from `results/table_main_common_folds.csv`)

| | Value |
|---|---|
| Best overall | GB with NARX (0,1): RMSE 21.264, IA 0.9833, R² 0.9362 |
| LSTM with NARX (8,1), 10 folds | RMSE 23.774, IA 0.9813 (paper: 23.6456, 0.9815) |
| Fastest | XGB with NARX (0,1): about 0.3 s per fold |

See the report for the full tables, figures and the comparison with the paper.

## Mapping between report and files

| Report item | File |
|---|---|
| Tables 1–3 (RMSE, IA, R², 3 folds) | `results/table_main_common_folds.csv` |
| Table 4 (10 folds) | `results/table_10fold_models.csv` |
| Table 5 (comparison with the paper) | LSTM NARX (8,1) rows of `results/fold_results.csv` |
| Figures 1–9 | `results/figures_report/` |
| Any single number | `results/fold_results.csv` |

## Differences from the paper (please read)

1. NARX is implemented in `src/data_utils.py` directly from Eq. (1), not with the `fireTS` library the authors used.
2. The LSTM layer layout is our reading of the paper's description (it is not fully specified).
3. Reduced folds (3 of 10) for RF, ET, GB and the LSTM, because of limited compute (see "Fold policy").
4. Training times come from our machine (1 CPU core, 4 GB RAM), not from the paper's PC or Raspberry Pi.
5. The Raspberry Pi edge experiments, the IoT sensor hardware and the sensor calibration were not reproduced.
6. Library versions differ from those of the authors; a single random seed (42) was used and no hyperparameter tuning was done.

## References

- Moursi et al. (2021), base paper, DOI 10.1007/s40747-021-00476-w.
- Liang, X. et al. (2015), Assessing Beijing's PM2.5 pollution, *Proc. R. Soc. A* 471(2182); dataset: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data
- scikit-learn, XGBoost, TensorFlow, pandas, NumPy, Matplotlib (listed in `requirements.txt`).

All code in `src/` was written by our group; no code from other repositories was copied.
