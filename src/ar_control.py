"""Autoregressive-only control (24 PM2.5 lags, NO exogenous input) on P2, drop policy, h=1.
Answers: do wind/rain (NARX) inputs help at all?  Writes results/shards/S15.csv and predictions.
Usage: python src/ar_control.py"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full
from features import build
from splits import get_splits
from metrics import all_metrics
from experiment import seeds_for, test_hash, fit_predict

MODELS = ["RIDGE", "ET", "RF", "GB", "XGB", "XGBRF"]      # LSTM not run (TensorFlow unavailable in this session)
os.makedirs("results/shards", exist_ok=True); os.makedirs("results/preds", exist_ok=True)
out = "results/shards/S15.csv"
df = load_full(); data = build(df, "drop", {"exog": {}}, 1)
(_, tr, te), = get_splits("P2", data, 1)
pers = data["X"][te][:, 0]
done = set(pd.read_csv(out)["run_id"]) if os.path.exists(out) else set()
for target in ["absolute", "residual"]:
    for model in MODELS:
        for seed in seeds_for(model, [42, 43, 44]):
            rid = f"P2__drop__h1__{target}__{model}__AR__s{seed}__f0"
            if rid in done: continue
            pred, t_tr, t_pr, _ = fit_predict(model, data, tr, te, target, seed, 1, -1)
            row = {"run_id": rid, "shard": "S15", "protocol": "P2", "policy": "drop", "horizon": 1, "target": target,
                   "model": model, "setting": "AR", "seed": seed, "fold": 0, "n_train": len(tr), "n_test": len(te),
                   "test_hash": test_hash(data["tidx"][te]), "train_time_s": t_tr, "predict_time_s": t_pr,
                   "pred_path": f"results/preds/{rid}.npz", "device": "sandbox CPU"}
            row.update(all_metrics(data["y"][te], pred, pers))
            np.savez_compressed(row["pred_path"], y=data["y"][te], p=pred, tidx=data["tidx"][te])
            pd.DataFrame([row]).to_csv(out, mode="a", index=False, header=not os.path.exists(out))
            print(rid, round(row["RMSE"], 3), round(row["skill"], 4), flush=True)
