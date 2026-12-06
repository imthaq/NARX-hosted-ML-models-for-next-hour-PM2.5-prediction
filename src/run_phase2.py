"""Resumable, shardable runner. Each fit appends one row to results/shards/<shard>.csv and saves its predictions to
results/preds/<run_id>.npz. Finished run_ids (from ANY shard file present) are skipped, so re-running is safe.

Example:  python src/run_phase2.py --shard S1 --models XGB RF --protocols P2 --targets absolute residual
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full
from features import build
from splits import get_splits
from metrics import all_metrics
from models import PAPER_MODELS
from experiment import resolve_setting, seeds_for, test_hash, fit_predict

FIXED = ["none", "NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]
P1_FILE = "results/phase1/fold_results.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--models", nargs="+", default=PAPER_MODELS)
    ap.add_argument("--settings", nargs="+", default=FIXED, help="fixed setting names and/or PV")
    ap.add_argument("--protocols", nargs="+", default=["P2"])
    ap.add_argument("--policies", nargs="+", default=["drop"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1])
    ap.add_argument("--targets", nargs="+", default=["absolute"], choices=["absolute", "residual"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="restrict to these fold numbers")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--skip-phase1", action="store_true", help="P0: skip (model, setting, fold) already in Phase 1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    os.makedirs("results/shards", exist_ok=True); os.makedirs("results/preds", exist_ok=True)
    out_csv = f"results/shards/{a.shard}.csv"
    done = set()
    for f in glob.glob("results/shards/*.csv"):
        done |= set(pd.read_csv(f, usecols=["run_id"])["run_id"])
    p1 = set()
    if a.skip_phase1 and os.path.exists(P1_FILE):
        o = pd.read_csv(P1_FILE); p1 = set(zip(o["model"], o["config"], o["fold"]))

    df = load_full()
    n_fits = 0
    for policy in a.policies:
      for h in a.horizons:
        for target in a.targets:
          for sname in a.settings:
            data = build(df, policy, resolve_setting(sname, target), h)
            for protocol in a.protocols:
              splits = get_splits(protocol, data, h)
              for model in a.models:
                if model in ("PERSIST", "SNAIVE") and (sname != "none" or target == "residual"):
                    continue                      # these ignore the features / target type: run once
                for seed in seeds_for(model, a.seeds):
                  for fold, tr, te in splits:
                    if a.folds is not None and fold not in a.folds:
                        continue
                    rid = f"{protocol}__{policy}__h{h}__{target}__{model}__{sname}__s{seed}__f{fold}"
                    if rid in done:
                        continue
                    if (protocol == "P0" and policy == "drop" and h == 1 and target == "absolute"
                            and (model, sname, fold) in p1):
                        continue
                    n_fits += 1
                    if a.dry_run:
                        continue
                    pred, t_tr, t_pr, _ = fit_predict(model, data, tr, te, target, seed, h, a.n_jobs)
                    y_te, X_te = data["y"][te], data["X"][te]
                    row = {"run_id": rid, "shard": a.shard, "protocol": protocol, "policy": policy, "horizon": h,
                           "target": target, "model": model, "setting": sname, "seed": seed, "fold": fold,
                           "n_train": len(tr), "n_test": len(te), "test_hash": test_hash(data["tidx"][te]),
                           "train_time_s": t_tr, "predict_time_s": t_pr, "pred_path": f"results/preds/{rid}.npz"}
                    row.update(all_metrics(y_te, pred, X_te[:, 0]))
                    np.savez_compressed(row["pred_path"], y=y_te, p=pred, tidx=data["tidx"][te])
                    pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False, header=not os.path.exists(out_csv))
                    print(f"{rid}  RMSE={row['RMSE']:.3f} skill={row['skill']:.4f} shift={row['shift_lag']} "
                          f"train={t_tr:.1f}s", flush=True)
    print(("DRY RUN, fits still to do: " if a.dry_run else "fits done in this call: ") + str(n_fits))


if __name__ == "__main__":
    main()
