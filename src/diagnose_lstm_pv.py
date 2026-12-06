"""Diagnose why LSTM + per-variable (PV) setting + absolute target collapses (RMSE ~31.6 on P2 vs ~21.9 for the fixed settings).
READ-ONLY: fits nothing, writes results/tables/lstm_pv_diagnosis.csv and prints a short report.

Checks (all on the P2 split: train <= 2013, test = 2014):
  1. For every input column of the PV 'absolute' setting: how far the 2014 test values fall outside the training range, and the
     largest |z| after StandardScaler fitted on the training rows (what the LSTM actually sees).
  2. For the saved LSTM predictions (PV vs fixed NARX_d8_o1, absolute): bias and the share of test hours with |error| > 100.
Run from the project root:  python src/diagnose_lstm_pv.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full
from features import build
from splits import get_splits
from experiment import resolve_setting

df = load_full()
data = build(df, "drop", resolve_setting("PV", "absolute"), 1)
(_, tr, te), = get_splits("P2", data, 1)
X, names = data["X"], data["names"]
sc = StandardScaler().fit(X[tr])
Z = sc.transform(X[te])
rows = []
for j, n in enumerate(names):
    lo, hi = X[tr, j].min(), X[tr, j].max()
    out = (X[te, j] < lo) | (X[te, j] > hi)
    rows.append({"column": n, "train_min": lo, "train_max": hi, "test_min": X[te, j].min(), "test_max": X[te, j].max(),
                 "train_std": X[tr, j].std(), "share_test_outside_train_range": out.mean(), "max_abs_z_test": np.abs(Z[:, j]).max(),
                 "mean_z_test": Z[:, j].mean()})
d = pd.DataFrame(rows)
os.makedirs("results/tables", exist_ok=True)
d.to_csv("results/tables/lstm_pv_diagnosis.csv", index=False)
print("Columns whose 2014 values leave the training range or give |z| > 5 (suspects):")
print(d[(d.share_test_outside_train_range > 0) | (d.max_abs_z_test > 5)].sort_values("max_abs_z_test", ascending=False).to_string(index=False))

R = pd.read_csv("results/all_results.csv")
for label, st in [("PV", "PV"), ("fixed NARX_d8_o1", "NARX_d8_o1")]:
    r = R[(R.protocol == "P2") & (R.policy == "drop") & (R.horizon == 1) & (R.model == "LSTM") &
          (R.target == "absolute") & (R.setting == st) & R.pred_path.notna()]
    for _, x in r.iterrows():
        z = np.load(x.pred_path); e = z["p"] - z["y"]
        print(f"LSTM abs {label} seed {int(x.seed)}: RMSE={x.RMSE:.2f} bias={e.mean():.2f} share |err|>100: {(np.abs(e) > 100).mean():.4f}")
print("If the suspects show large max_abs_z_test, run the LSTMC shard (S12) to confirm that clipping removes the failure.")
