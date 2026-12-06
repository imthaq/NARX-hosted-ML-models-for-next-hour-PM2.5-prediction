# Phase 2: Does NARX Really Help? (Group 43, ML, FAST-NUCES)
Imtishal Haq (24I-2556), Laiba Basharat (24I-2041). Base paper: Moursi et al. (2021), *Complex & Intelligent Systems* 7:2923-2947.
Extends our Phase 1 reproduction (Phase 1 code in `src/` is ours: `data_utils.py`, `models.py`, `metrics.py` were extended, not copied from elsewhere).

Parts: **A** baselines + time-respecting protocols, **B** residual target, **C** per-variable NARX, **D** gap policies, **E** multi-horizon, **F** analysis (DM tests, error by bin/season, time-shift, permutation importance, SHAP).

## Layout
```
configs/   protocols.yaml  models.yaml (seeds, LSTM params)  narx_search.yaml (fixed settings, search space, selected (d,q) per variable)
src/       features.py (vectorised NARX builder: per-variable (d,q), extra variables, gap policies, horizons)
           splits.py (P0, P1 purge gap, P2)   models.py (6 models + PERSIST/SNAIVE/RIDGE + residual wrapper)
           run_phase2.py (resumable, shardable)   narx_search.py   merge_results.py   stats_tests.py   analysis.py
           make_tables.py   make_figures.py   sanity_checks.py   budget.py
shards.py  all shard commands (S1..S10)        notebooks/launcher.ipynb  Kaggle/Colab launcher
results/   phase1/fold_results.csv (E0 reference), shards/, preds/, tables/, figures/, all_results.csv
paper/     LaTeX source goes here (IEEEtran)
```

## Setup
```
pip install -r requirements.txt
python download_data.py            # checks 43,824 rows / 41,757 PM2.5 values
python src/sanity_checks.py        # run first: identical rows across settings, purge gap, year split, toy checks
python src/budget.py               # Step 0: core-hours per block from Phase 1 timings
```
Run everything from the project root.

## Protocols (all models/settings share the same test rows)
- **P0** unshuffled 10-fold (paper). **P1** forward chaining, 5 expanding splits, purge gap = 47 + h rows. **P2** train 2010-2013 / test 2014; 2013 is the inner validation year (used only by `narx_search.py`).
- All settings start at row 47, so every setting/model sees identical samples; `merge_results.py` asserts one test-row hash per (protocol, policy, horizon, fold).
- The LSTM scaler is fitted on training rows only (for the residual target, on delta).
- Note: setting `none` (24 lags of all three variables) carries the same information as `NARX_d0_o24`; it is kept because the paper reports it.

## Run order (priority; every shard is resumable, results are never overwritten)
```
python shards.py list            # shows commands; python shards.py S1 [--dry-run]
```
| Order | Shards | Experiment |
|---|---|---|
| 1 | S1, S2, S3 | E1 baselines, E2/E3 on P2 (trees, GB, LSTM) |
| 2 | S6a, S6c, S6b | E4 search (XGB proxy, val. year 2013) then PV evaluation on P2 and P1. **Copy the updated `configs/narx_search.yaml` into the sessions that run `PV` shards.** |
| 3 | E6 (below) | analysis on P2 outputs |
| 4 | S7a, S7b | E5 seeds 42, 43, 44 (stochastic models only) |
| 5 | S4a, S4b, S5 | E2/E3 on P1 |
| 6 | S8a, S8b | E7 gap policies, E8 horizons (setting NARX_d0_o1) |
| 7 | S9a, S9b | E9 combined (PV + residual + strict/impute) |
| 8 | S10 | P0 rows Phase 1 did not cover (`--skip-phase1`) |

Start S2 (GB, `--n-jobs 1`) and S3 (LSTM, GPU session) first. On Kaggle/Colab set `--n-jobs` to the session cores if you do not want `-1`.
Each session: open `notebooks/launcher.ipynb`, set `SHARD`, run, **download the zip of `results/` regularly**. Unzip all downloads into one `results/` folder.

## After the runs (Freeze = Gate B)
```
python src/merge_results.py      # -> results/all_results.csv (+ row-identity check, + Phase 1 rows as E0)
python src/stats_tests.py        # DM tests + block-bootstrap CIs -> results/tables/dm_tests.csv
python src/analysis.py           # error by bin/season/top-5%, permutation importance, SHAP (refits the best models once on P2)
python src/make_tables.py        # t1..t8 as CSV and LaTeX
python src/make_figures.py       # results/figures/
```
Every table and figure in the paper must come from these scripts.

## Outputs per table
t1 baselines + skill | t2 protocols + rank correlation | t3 absolute vs residual (+ time-shift) | t4 fixed vs per-variable | t5 gap policies (common rows) | t6 horizon skill | t7 ablation | t8 seed variability.
Tables t5 and t7 compare policies on the intersection of their test rows (the policies keep different samples).
`make_tables.py` aggregates P0 over folds 1, 4, 7 (the folds all models share) so models stay comparable.

## Seeds, determinism, honesty notes
- Seeds 42, 43, 44 for RF, ET, XGBRF, LSTM (P2); GB, XGB and baselines are deterministic. LSTM may differ slightly between runs/hardware.
- Search and tuning use only the 2013 validation year; the 2014 test year is never used for tuning, scaling or selection.
- Anything that did not finish before the freeze must be reported as incomplete in the paper (check `results/all_results.csv` counts printed by `merge_results.py`).
- Training times depend on the session hardware; report the hardware used.

## Not verified yet
This package was written without being executed. Run `src/sanity_checks.py` first and fix anything it reports before launching shards.
