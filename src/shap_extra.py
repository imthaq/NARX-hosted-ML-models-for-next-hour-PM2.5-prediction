"""SHAP for the best XGB and the best GB run (P2, drop, h=1, first seed), for absolute and residual targets.
Writes results/tables/shap_importance.csv (mean |SHAP| grouped by variable; residual models explain delta)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import shap
from data_utils import load_full
from features import build
from splits import get_splits
from experiment import resolve_setting, fit_predict
from analysis import group_of

R = pd.read_csv("results/all_results.csv")
R = R[(R.protocol == "P2") & (R.policy == "drop") & (R.horizon == 1) & R.pred_path.notna()]
R = R[R.setting != "ALL7_d0_o1"]            # S13 control setting is not a candidate
df, rng, out = load_full(), np.random.default_rng(0), []
for model in ["XGB", "GB"]:
    for target in ["absolute", "residual"]:
        s = R[(R.model == model) & (R.target == target)]
        row = s.loc[s["RMSE"].idxmin()]
        data = build(df, "drop", resolve_setting(row["setting"], target), 1)
        _, tr, te = get_splits("P2", data, 1)[0]
        _, _, _, m = fit_predict(model, data, tr, te, target, int(row["seed"]), 1)
        X = data["X"][te]; Xs = X[rng.choice(len(X), min(2000, len(X)), replace=False)]
        sv = np.abs(shap.TreeExplainer(getattr(m, "m", m)).shap_values(Xs)).mean(0)
        agg = {}
        for n, v in zip(data["names"], sv):
            g = group_of(n)[0]; agg[g] = agg.get(g, 0) + float(v)
        out += [{"model": model, "target": target, "setting": row["setting"], "group": g, "mean_abs_shap": v} for g, v in agg.items()]
        print(model, target, row["setting"], "done", flush=True)
pd.DataFrame(out).to_csv("results/tables/shap_importance.csv", index=False)
print("wrote results/tables/shap_importance.csv")
