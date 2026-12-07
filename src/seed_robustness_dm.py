"""Robustness of the 'beats persistence' result across seeds (no training; uses saved P2 predictions).

For the stochastic models (LSTM, RF, ET, XGBRF) with the pre-specified setting NARX_d0_o1, run the Diebold-Mariano test against
persistence separately for every seed that has saved predictions (42, 43, 44), absolute and residual target.
Holm correction is applied within each seed (family = all model/target comparisons of that seed).
Output: results/tables/dm_seed_robustness.csv.   Run from the project root:  python src/seed_robustness_dm.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from stats_tests import dm_test, block_bootstrap, holm

MODELS = ["LSTM", "RF", "ET", "XGBRF"]
SETTING = "NARX_d0_o1"


def main():
    R = pd.read_csv("results/all_results.csv")
    R = R[(R.protocol == "P2") & (R.policy == "drop") & (R.horizon == 1) & R.pred_path.notna()]
    pers = R[(R.model == "PERSIST") & (R.target == "absolute")].iloc[0]
    zp = np.load(pers["pred_path"]); y, pp, tp = zp["y"], zp["p"], zp["tidx"]
    ep = pp - y
    rows = []
    for _, r in R[R.model.isin(MODELS) & (R.setting == SETTING)].sort_values(["model", "target", "seed"]).iterrows():
        z = np.load(r["pred_path"])
        assert np.array_equal(z["tidx"], tp), f"different test rows: {r['pred_path']}"
        e = z["p"] - z["y"]
        s, p = dm_test(e, ep); lo, hi = block_bootstrap(e, ep)
        rmse_m = float(np.sqrt(np.mean(e ** 2))); rmse_p = float(np.sqrt(np.mean(ep ** 2)))
        rows.append({"model": r["model"], "setting": SETTING, "target": r["target"], "seed": int(r["seed"]),
                     "RMSE_model": rmse_m, "RMSE_persistence": rmse_p, "diff": rmse_m - rmse_p,
                     "DM_stat": s, "p_value": p, "boot_lo": lo, "boot_hi": hi})
    o = pd.DataFrame(rows)
    o["p_holm_within_seed"] = np.nan
    for sd, g in o.groupby("seed"):
        o.loc[g.index, "p_holm_within_seed"] = holm(g["p_value"].values)
    o["significant_holm_5pct"] = o["p_holm_within_seed"] < 0.05
    os.makedirs("results/tables", exist_ok=True)
    o.to_csv("results/tables/dm_seed_robustness.csv", index=False)
    print(o.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
