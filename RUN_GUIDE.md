# RUN GUIDE: full runs on Kaggle (6 accounts) — Group 43

Deadline: **Mon 7 Dec, 11:59 PM** (code zip + Overleaf PDF). Freeze experiments **Sun evening**. Everything below is for full runs only.

> Kaggle's rules say one account per person. Spreading work over 3 accounts each risks a ban mid-run. Safer: keep the plan below, but download results after every session and keep Colab as a fallback.

## 0. Roles and one rule
- **Imtishal** = code owner and the only person who merges results. **Laiba** only runs shards and uploads zips.
- **Code is frozen once `sanity_checks.py` passes.** If someone edits code after runs started, results are no longer comparable. Bug found -> tell the other person, rerun the affected shard only.
- **Never run the same shard on two accounts.** Shards are disjoint on purpose; sessions cannot see each other.

## 1. Shared folder (Google Drive, created by Imtishal, shared with Laiba as editor)
```
phase2_shared/
  code/phase2.zip              frozen code (include data/ CSV, so Kaggle needs no download)
  config/narx_search.yaml      uploaded after S6a finishes (per-variable selection)
  results_zips/                one zip per finished session, named  results_<SHARD>__<account>__<time>.zip
  merged/                      Imtishal's unzipped, merged results/ folder (final)
  LOG.md                       one line per session: account, shard, start, end, status
```
Kaggle cannot write to Drive. The path is: Kaggle Output tab -> download -> drop in `results_zips/`.

## 2. One-time setup per Kaggle account (6x, ~10 min each)
1. Verify phone (Settings). Without it there is no GPU and no internet.
2. **Datasets -> New Dataset** -> upload `phase2.zip` -> name `phase2-code` -> private. (Kaggle may auto-extract it; the launcher handles both.)
3. **New Notebook** -> File -> Import Notebook -> `notebooks/launcher.ipynb`. Add Data -> `phase2-code`.
4. Right panel: Accelerator = **GPU** only for LSTM shards (else None); Persistence = off. Internet can stay off.
5. Set `SHARD = '...'` in cell 1. **Save Version -> Save & Run All (Commit)**. It runs in the background (up to 12 h), the browser can be closed.
6. When done: notebook page -> **Output** tab -> download `results_<SHARD>.zip` -> Drive `results_zips/`.

Check each account's quota page once (GPU is about 30 h/week/account, sessions about 12 h; confirm in your account). Use CPU sessions for everything except LSTM.

## 3. Before launching anything (Imtishal, local or one Kaggle CPU session, 5 min)
```
pip install -r requirements.txt
python src/sanity_checks.py        # must print all OK lines
python src/budget.py               # core-hours per block
python shards.py S1 --dry-run      # prints how many fits are pending
```
Then zip the folder and upload to Drive; both members upload it to their accounts.

## 4. LSTM benchmark first (decides GPU vs CPU, 1 account, ~15-30 min)
The LSTM uses ReLU, which disables the fast cuDNN kernel, so a GPU may help little. Run once on a GPU session and read the time:
```
python src/run_phase2.py --shard BENCH --models LSTM --settings NARX_d0_o1 --protocols P2 --targets absolute
```
Look at `train_time_s` in `results/shards/BENCH.csv` (a valid P2 run, kept). Compare with `src/budget.py`'s Phase 1 LSTM time (1 CPU core).
- GPU at least 3x faster than the 4-core CPU estimate -> LSTM shards go on GPU accounts.
- Otherwise -> run LSTM on CPU sessions, split by setting/target into several shard names across accounts.

## 5. Distribution over 6 accounts (A1-A3 = Imtishal, B1-B3 = Laiba)

**Wave 1 — start tonight (Sat), no PV settings yet**
| Account | Type | Shard(s) | What |
|---|---|---|---|
| A1 | GPU | `S3` | LSTM P2 abs+resid (Gate A input) |
| A2 | CPU | `S1` | baselines + XGB/XGBRF/ET/RF on P2 |
| A3 | CPU | `S2p` | GB P2, 5 parallel processes (GB is single-threaded) |
| B1 | CPU | `S6a` | per-variable search (abs, resid) then trees PV on P2/P1. **Start first: everything PV waits for it.** |
| B2 | CPU | `S4a` | baselines + trees on P1 |
| B3 | GPU | `S5` | LSTM P1 abs+resid |

Gate A (late Sat): download S1 and S3 zips, merge, compare PERSIST vs models and P2 vs P0. The plan continues whatever the result.

**Wave 2 — Sunday morning, once `narx_search.yaml` exists**
Imtishal: take `configs/narx_search.yaml` from the finished S6a output, upload it to Drive `config/`, and create a Kaggle dataset **`phase2-config`** containing just that file on all accounts that need it (the launcher copies it automatically). Re-version it if it ever changes.

| Account | Shard(s) | What |
|---|---|---|
| A1 | `S6b` then `S7b` | LSTM PV (P2, P1), then LSTM seeds 42-44 |
| B3 | `S8b` then `S9b` | LSTM gap policies/horizons, LSTM combined |
| A2 | `S7a` | RF/ET/XGBRF seeds + PV |
| A3 | `S6cp` then `S4bp` | GB PV (2 procs), GB P1 (5 procs) |
| B1 (after S6a) | `S8a` | trees gap policies + horizons (+ persistence per policy/horizon) |
| B2 (after S4a) | `S9a` then `S10` | trees combined E9, then P0 rows Phase 1 missed |

`S8a` and `S9a` use the PV setting (`S9a`) only after the config dataset is attached. Order inside an account follows the E-priority: E1 -> E2/E3 P2 -> E4 -> E6 -> E5 -> P1 -> E7 -> E8 -> E9 -> P0.

## 6. If a session ends early or crashes
Runs are saved per fit. Re-run the same shard in a **new version of the same notebook**; add the previous version's output as input data (Add Data -> Notebook Output) so the launcher restores `results_*.zip` and skips finished fits. Do not rename shards. If an account loses quota, move its unfinished shard to another account (same shard name, restore the zip first).

## 7. Collecting and merging (Imtishal, after each wave and at the freeze)
```
unzip every results_zips/*.zip into one folder; keep one results/ tree
copy configs/narx_search.yaml from the S6a output into configs/
python src/merge_results.py      # fails loudly if test rows differ
python src/stats_tests.py
python src/analysis.py
python src/make_tables.py
python src/make_figures.py
```
Duplicates (same `run_id`, e.g. the BENCH run) are removed automatically. Laiba uses `results/tables/*.tex` and `results/figures/` in Overleaf.

## 8. Timeline
| When | Action |
|---|---|
| Sat now | sanity checks, budget, Drive, accounts set up, LSTM benchmark, **launch wave 1** |
| Sat late | Gate A, download first zips |
| Sun morning | S6a done -> config dataset -> **launch wave 2** (resume anything unfinished) |
| Sun midday | analysis on P2 outputs (`stats_tests`, `analysis`), tables for Laiba |
| **Sun ~6 PM** | **Freeze (Gate B).** Stop sessions, download everything, final merge. Unfinished shards are reported as incomplete in the paper |
| Mon | no new runs: verify numbers, clean-checkout test of the README, PDF + zip, submit early |

## 10. Post-run additions (cheap; code changes already in the package, no existing result is affected)
Run on any one account after the main shards, using the **same code dataset**, `phase2-config` and `results/shards/` restore as in section 6:
```
python shards.py S11     # persistence / seasonal-naive / ridge on P0 (10 folds): completes skill-vs-persistence on the paper protocol (seconds)
python shards.py S12     # LSTMC diagnostic: clipped-input LSTM on P2, NARX_d0_o1, NARX_d8_o1, PV, 3 seeds (9 fits)
```
Then, locally: `python src/diagnose_lstm_pv.py` (read-only), and rebuild (`merge_results.py`, `stats_tests.py`, `analysis.py`, `make_tables.py`, `make_figures.py`).
Fill the `TO CONFIRM` devices in `results/hardware_log.csv` after running. Actual hardware: all of Imtishal's shards GPU; Laiba's S9a, S9b, S10 GPU; Laiba's S4a, S5, S6a, S8a, S8b CPU.
Note: S5 and S8b (LSTM) ran on CPU while S3, S6b, S7b, S9b ran on GPU; state the real device per shard in the paper and do not compare LSTM training times across devices.
The code dataset given to Kaggle had an empty `selected:` in `configs/narx_search.yaml`; the per-variable selection used by every PV run is the one written by
S6a. Keep that file (the version in this package) with the submission.

## 9. Don'ts
- Don't change code, configs, seeds or shard commands after launch (except `narx_search.yaml` produced by S6a, once).
- Don't tune anything on 2014 (test) data.
- Don't delete any `results/shards/*.csv` (they are the raw record).
- Don't use a smoke-test subset for reported numbers; every number in the paper comes from `all_results.csv`.
