# Easy run guide: applying the Phase 2 fixes (about 30-45 minutes, local machine)

**Where to run:** your own computer, no GPU needed. S11 is seconds on CPU; S12 is 9 small LSTM fits (about 5-15 min on CPU); the rest are scripts that read
saved files. Use Kaggle only if TensorFlow will not install locally (see step 7).

## Step 1. Get the folder ready
1. Take your project folder that already holds the merged `results/` (it must contain `results/shards/`, `results/preds/`, `results/all_results.csv`).
2. Unzip `phase2_changes.zip` **on top of it** and choose "replace" for every file.
3. Open `configs/narx_search.yaml`: it must show `selected:` with `absolute:` and `residual:` blocks (not `selected: {}`). If it is empty, copy the file from S6a's output.
4. Terminal in the project root: `pip install -r requirements.txt` (and `pip install shap` if it is not already installed).

## Step 2. Check the code
`python src/sanity_checks.py`  ->  every line must say OK. If anything fails, stop and send me the message.

## Step 3. Persistence on the paper protocol (S11)
```
python shards.py S11 --dry-run     # prints how many fits are pending (about 120)
python shards.py S11               # takes seconds
```

## Step 4. Diagnose the LSTM failure (read-only)
`python src/diagnose_lstm_pv.py` -> read the printed "suspects" list and `results/tables/lstm_pv_diagnosis.csv`.

## Step 5. LSTM clipped-input test (S12)
```
python shards.py S12 --dry-run     # expect 9
python shards.py S12               # 5-15 min on CPU
```
Result: `results/tables/t9_lstm_pv_diagnosis.csv` (made in step 7). If LSTMC on PV is near 21-22 while LSTM on PV is 31.6, clipping explains the failure.

## Step 6. Merge
`python src/merge_results.py` -> must print "row-identity check passed" and about 1,420 rows. If it asserts that test rows differ, stop and send me the message.

## Step 7. Rebuild everything, in this order
```
python src/stats_tests.py
python src/analysis.py        # slow (refits the best models once, needs tensorflow and shap)
python src/make_tables.py
python src/make_figures.py
```
If TensorFlow does not install locally: run S12 and `analysis.py` on Kaggle instead (notebook `launcher.ipynb`, `SHARD = 'S12'`, attach the updated code zip
and `phase2-config`, GPU on or off both fine), download the results zip, unzip into `results/`, then continue from step 6.

## Step 8. Check the outputs
- `t2b_protocol_skill.csv`: the persistence row is filled for P0, P1 and P2.
- `dm_tests.csv`: has `p_holm`; quote `significant_holm_5pct` in the paper.
- `t4`, `t7`, `t9`, `t10`, `t11` exist; `all_results.csv` has a `device` column with no "unknown" entries.
- Open `results/hardware_log.csv` and set S11 and S12 to where you ran them (e.g. "Local CPU").

## Step 9. Package
`python make_submission.py` -> `phase2_submission.zip` (add `--no-preds` if it is too big). Add your `paper/` PDF and LaTeX.

## Hardware record (for the paper's setup section)
All of Imtishal's shards: Kaggle GPU. Laiba: S9a, S9b, S10 on GPU; S4a, S5, S6a, S8a, S8b on CPU. Trees use CPU cores in every session; GPU only speeds up the LSTM.
LSTM times from S3, S6b, S7b, S9b (GPU) are not comparable with S5 and S8b (CPU).
