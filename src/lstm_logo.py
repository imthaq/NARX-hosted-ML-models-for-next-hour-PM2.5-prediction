"""Leave-one-variable-group-out (LOGO) and add-one-in diagnostic for the LSTM + per-variable (PV) + ABSOLUTE failure
(P2 RMSE about 31.6 versus about 21.9 for the fixed settings).

Variants (all: model LSTM, protocol P2, policy drop, horizon 1, same test rows as the main study):
  full          every variable group of the PV setting (reproduces the failing run)
  pm25_only     PM2.5 history only (no exogenous input)
  drop_<g>      PV setting without group g            -> if RMSE falls to about 22, group g causes the collapse
  only_<g>      PM2.5 history + group g only          -> if RMSE is high, g alone is enough to break the LSTM
A group is a variable with its own (d, q) from PV (cbwd = its four one-hot columns). Output: results/tables/lstm_logo.csv
(resumable: finished (variant, seed) pairs are skipped). This is a diagnostic; it is not merged into all_results.csv.

Run from the project root:   python src/lstm_logo.py            (about 12 fits for the absolute PV setting; ~15 min on a GPU session)
Options:                     --seeds 42 43 44   --target absolute|residual   --setting PV
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full
from features import build
from splits import get_splits
from experiment import resolve_setting, fit_predict, test_hash
from metrics import rmse

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="absolute", choices=["absolute", "residual"])
ap.add_argument("--setting", default="PV")
ap.add_argument("--seeds", nargs="+", type=int, default=[42])
a = ap.parse_args()

OUT = "results/tables/lstm_logo.csv"
os.makedirs("results/tables", exist_ok=True)
full = resolve_setting(a.setting, a.target)["exog"]                    # {variable: (d, q)}
variants = {"full": full, "pm25_only": {}}
for v in full: variants[f"drop_{v}"] = {k: x for k, x in full.items() if k != v}
for v in full: variants[f"only_{v}"] = {v: full[v]}

done = set()
if os.path.exists(OUT):
    o = pd.read_csv(OUT); done = set(zip(o["variant"], o["seed"], o["target"]))
df = load_full()
for name, ex in variants.items():
    data = build(df, "drop", {"exog": ex}, 1)
    (_, tr, te), = get_splits("P2", data, 1)
    for seed in a.seeds:
        if (name, seed, a.target) in done:
            continue
        pred, t_tr, _, _ = fit_predict("LSTM", data, tr, te, a.target, seed, 1)
        y, p0 = data["y"][te], data["X"][te][:, 0]
        row = {"variant": name, "kept_groups": "+".join(["pm25"] + list(ex)), "n_features": data["X"].shape[1], "target": a.target,
               "setting": a.setting, "seed": seed, "RMSE": rmse(y, pred), "skill": 1 - rmse(y, pred) / rmse(y, p0),
               "train_time_s": t_tr, "test_hash": test_hash(data["tidx"][te])}
        pd.DataFrame([row]).to_csv(OUT, mode="a", index=False, header=not os.path.exists(OUT))
        print(f"{name:14s} seed {seed}  features {row['n_features']:3d}  RMSE {row['RMSE']:.3f}  skill {row['skill']:+.3f}", flush=True)
print("written to", OUT)
