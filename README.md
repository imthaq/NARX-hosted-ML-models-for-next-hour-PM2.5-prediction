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
paper/     paper.tex (IEEEtran), paper.pdf, tables/, figures/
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

## Outputs per table (updated)
t1 baselines + skill (oracle best fixed AND pre-specified NARX_d0_o1) | t2 protocols (oracle) + rank correlation (24 unique model/setting pairs) |
t2b RMSE and skill vs persistence per protocol (pre-specified setting; use this, not raw RMSE, to compare protocols) |
t3 absolute vs residual | t4 fixed vs per-variable (vs oracle and vs pre-specified) | t5 gap policies | t6 horizon skill |
t7 ablation (gap policy pre-specified = impute) | t8 seeds | t9 LSTM-PV diagnosis (after S12) | t10 change tracking | t12 PV disentangled (after S13) | t13 LSTM leave-one-group-out (after S14) | t11 errors by bin / top-5% hours.

## Outputs per table (original list)
t1 baselines + skill | t2 protocols + rank correlation | t3 absolute vs residual (+ time-shift) | t4 fixed vs per-variable | t5 gap policies (common rows) | t6 horizon skill | t7 ablation | t8 seed variability.
Tables t5 and t7 compare policies on the intersection of their test rows (the policies keep different samples).
`make_tables.py` aggregates P0 over all 10 folds (every model has all ten).

## Reading the tables correctly (put these in the paper)
- **Oracle vs pre-specified.** "Best fixed setting" is chosen on the test data, so it favours the fixed side; the per-variable (PV) setting was chosen on the 2013
  validation year only. Both comparisons are reported. The pre-specified setting is NARX_d0_o1.
- **`none` == `NARX_d0_o24`** (same 72 features): they give identical numbers, so there are 24 unique model/setting pairs (not 30). Rank correlations, t3, t8 and
  the DM tests use the unique ones.
- **Multiple testing.** `dm_tests.csv` has raw `p_value` and a Holm-adjusted `p_holm` per family (vs_persistence, residual_vs_absolute, pv_vs_best_fixed,
  top5_pairwise). Quote `significant_holm_5pct`, not `significant_5pct`. A single test year (8,661 hours, strongly autocorrelated) is the unit of evidence.
- **Seed noise.** Seed std of RMSE is up to about 0.3-0.5 for RF, XGBRF and LSTM (t8). Gaps between models of 0.1-0.3 are not interpretable. Tables on saved
  predictions (t5, t7, t9, t10) use seed 42 only; metric tables average seeds, so a number can differ slightly between t4 and t7 (e.g. XGBRF PV: seed mean vs seed 42).
- **Different test data per protocol.** RMSE is not comparable across P0, P1, P2; compare skill against persistence (t2b).
- **Time-shift lag** is an integer-hour measure and equals 1 h for every run, so it cannot rank models; use t10 (change tracking) instead.
- **Peak hours.** On the top-5% hours the ML models do not beat persistence and underpredict (t11, `error_analysis.csv`).

## Hardware and training time
Shards ran on different hardware (see `results/hardware_log.csv`, merged into `all_results.csv` as column `device`). All of Imtishal's shards ran in Kaggle GPU
sessions. Laiba's S9a, S9b and S10 used a GPU session; her S4a, S5, S6a, S8a and S8b ran on Kaggle **CPU**. Note that the GPU sessions only speed up the LSTM
(ReLU disables the cuDNN kernel, so gains are small); tree models run on the session's CPU cores in both cases. Training times are therefore only comparable within
one device: LSTM P2 (S3, GPU) vs LSTM P1 (S5, CPU) vs LSTM gap/horizon (S8b, CPU) are not comparable. LSTM predictions can also differ slightly between CPU and GPU.

## Known issues
- **LSTM + PV + absolute target collapses, and the cause is UNRESOLVED.** P2 RMSE is 31.6 (seeds 42/43/44: 29.5, 33.1, 32.3) versus about 21.9 for the fixed
  settings; the residual target is fine. The collapse is an optimisation failure, not a distribution shift: training RMSE is about 33, equal to the test RMSE,
  and 2014 inputs stay within the training range (`src/diagnose_lstm_pv.py`, `results/tables/lstm_pv_diagnosis.csv`). **Clipping the standardised inputs to +-5 sigma
  (S12, model `LSTMC`) did not fix it: mean RMSE 30.2 (28.4, 33.1, 29.2) against 31.6.** Report the original number as measured and the cause as unknown.
  `src/lstm_logo.py` (shard S14) runs a leave-one-variable-group-out / add-one-in study to locate the responsible input group; its result goes in
  `results/tables/lstm_logo.csv` and table t13.
- **PV bundles two changes** (extra variables and per-variable (d, q)). Shards S13a-c run `ALL7_d0_o1` (all seven variables, fixed (0,1)); table t12 and the
  DM families `extra_vars_vs_wind_rain` and `pv_dq_vs_all7_fixed` separate them. PV also drops some variables, so the second contrast mixes order and variable selection.
- Permutation-importance figure: the PM2.5 group is excluded because, for residual models, permuting it also scrambles the anchor y(t).
- Gap-policy (E7) and horizon (E8) experiments cover only setting NARX_d0_o1, one seed, P2.
- Phase 1 scripts (`make_assets.py`, `run_experiments.py`, `make_report_figures.py` and the loose `results/*.csv`, `results/figures_report`) are
  Phase 1 leftovers and are not used by Phase 2; `make_submission.py` leaves them out of the submission zip.

## Packaging
`python make_submission.py` builds `phase2_submission.zip` without `__pycache__`, `results/results_zip` and Phase 1 leftovers. Add `--no-preds` to also drop
`results/preds` (53 MB; then only `all_results.csv`-based tables can be rebuilt, not t5, t7, t9, t10, DM tests).

## Seeds, determinism, honesty notes
- Seeds 42, 43, 44 for RF, ET, XGBRF, LSTM (P2); GB, XGB and baselines are deterministic. LSTM may differ slightly between runs/hardware.
- Search and tuning use only the 2013 validation year; the 2014 test year is never used for tuning, scaling or selection.
- Anything that did not finish before the freeze must be reported as incomplete in the paper (check `results/all_results.csv` counts printed by `merge_results.py`).
- Training times depend on the session hardware; report the hardware used.

## Status
All shards S1-S12 have been run and merged (`results/all_results.csv`); S11 (P0 baselines) and S12 (LSTM clipping diagnostic) are done.
`src/sanity_checks.py` is the first thing to run on a fresh checkout. Remaining additions: **S13a-c** (ALL7 control) and **S14** (LSTM leave-one-group-out), see the
commands in `shards.py`. After running them: `merge_results.py`, `stats_tests.py`, `analysis.py`, `shap_extra.py` (writes `shap_importance.csv`; run it after `analysis.py`), `make_tables.py`, `make_figures.py`.


## Revision (final paper) - added scripts and how to run them
```
python src/ar_control.py            # S15: autoregressive-only control on P2 (ridge + trees; LSTM not run) -> results/shards/S15.csv, preds
python src/revision_tables.py       # -> results/tables/rev_ar_control.csv, rev_gap_all_rows.csv, rev_protocol_skill.csv, rev_setting_vs_seed.csv
python src/make_revision_tex.py paper/tables   # t2 (protocol skill), t5 (gap policies, all rows + gap rows), t8 (AR control)
python src/make_paper_tables.py ; python src/paper_numbers.py   # remaining paper tables / counts (t1, t3, t4, t7)
```
Notes: `revision_tables.py` reads `results/all_results.csv` plus `results/shards/S15.csv`. `all_results.csv` itself was not re-merged, so S15 rows live only in the shard file.
Skill in the protocol table is 1 - mean RMSE / mean persistence RMSE (Eq. 3), not a mean of per-fold skills.
Gap-policy comparison now uses all 8,661 rows (drop and impute share identical rows) plus the 711 gap rows; strict is reported on the 7,950 non-gap rows only.
Still open: S13a-c (ALL7 control), S14 (LSTM leave-one-group-out), LSTM in the AR control (needs TensorFlow).
