"""Run the experiments of the paper: 6 ML models, each (a) alone on the 24-hour lag
window and (b) hosted inside NARX with 4 exogenous (delay, order) settings.
Evaluation: 10-fold KFold WITHOUT shuffling (as in the paper).

Usage examples (run from the project root):
    python src/run_experiments.py                       # default: reduced folds for slow models
    python src/run_experiments.py --folds all           # all 10 folds for every model (slow)
    python src/run_experiments.py --models XGB XGBRF    # only some models

Results are appended to results/fold_results.csv, so an interrupted run can be resumed.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_clean_data, build_baseline, build_narx
from metrics import all_metrics
from models import get_model, MODEL_NAMES

RESULTS_FILE = "results/fold_results.csv"
PRED_FILE = "results/fold5_predictions.csv"

# (name, exogenous delay, exogenous order). None = plain model without NARX.
CONFIGS = [
    ("none", None, None),
    ("NARX_d0_o1", 0, 1),
    ("NARX_d0_o24", 0, 24),
    ("NARX_d8_o1", 8, 1),
    ("NARX_d24_o24", 24, 24),
]

# Folds (0-based) used for the slow models when --folds is not "all".
# Fold index 4 is the "fifth fold" that the paper uses for its 48-hour plots.
REDUCED_FOLDS = [1, 4, 7]
FAST_MODELS = ["XGB", "XGBRF"]          # cheap enough to always use all 10 folds


def get_data(config_name, delay, order, df):
    if config_name == "none":
        return build_baseline(df)
    return build_narx(df, delay, order)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["XGB", "XGBRF", "GB", "ET", "LSTM", "RF"])
    parser.add_argument("--folds", default="reduced", help="'reduced' or 'all'")
    parser.add_argument("--configs", nargs="+", default=None,
                        help="only run these configs, e.g. NARX_d8_o1 (default: all five)")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    df = load_clean_data()
    print("Rows after removing missing PM2.5:", len(df), flush=True)

    # Which (model, config, fold) combinations were already done?
    done = set()
    if os.path.exists(RESULTS_FILE):
        old = pd.read_csv(RESULTS_FILE)
        done = set(zip(old["model"], old["config"], old["fold"]))

    kfold = KFold(n_splits=10, shuffle=False)

    for model_name in args.models:
        if args.folds == "all" or model_name in FAST_MODELS:
            folds_to_run = list(range(10))
        else:
            folds_to_run = REDUCED_FOLDS

        for config_name, delay, order in CONFIGS:
            if args.configs is not None and config_name not in args.configs:
                continue
            X, y = get_data(config_name, delay, order, df)
            splits = list(kfold.split(X))

            for fold in folds_to_run:
                if (model_name, config_name, fold) in done:
                    continue
                train_idx, test_idx = splits[fold]
                X_train, y_train = X[train_idx], y[train_idx]
                X_test, y_test = X[test_idx], y[test_idx]

                model = get_model(model_name)
                start = time.time()
                model.fit(X_train, y_train)
                train_time = time.time() - start

                start = time.time()
                pred = model.predict(X_test)
                predict_time = time.time() - start

                row = {"model": model_name, "config": config_name, "fold": fold,
                       "train_time_s": train_time, "predict_time_s": predict_time}
                row.update(all_metrics(y_test, pred))
                pd.DataFrame([row]).to_csv(RESULTS_FILE, mode="a", index=False,
                                           header=not os.path.exists(RESULTS_FILE))

                if fold == 4:   # keep the first 48 hours of the fifth fold for the plots
                    p = pd.DataFrame({"model": model_name, "config": config_name,
                                      "step": np.arange(48), "actual": y_test[:48],
                                      "predicted": pred[:48]})
                    p.to_csv(PRED_FILE, mode="a", index=False, header=not os.path.exists(PRED_FILE))

                print(f"{model_name:6s} {config_name:13s} fold {fold}  "
                      f"RMSE={row['RMSE']:.3f}  R2={row['R2']:.4f}  IA={row['IA']:.4f}  "
                      f"train={train_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
