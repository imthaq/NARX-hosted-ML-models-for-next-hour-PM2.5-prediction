"""E6: error by PM2.5 bin / season / top-5% hours, 72h series for plots, grouped permutation importance, SHAP.
Uses P2 / drop / h=1 results. Output -> results/tables/. The best models are refitted once (P2 split) for importance/SHAP."""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full
from features import build
from splits import get_splits
from metrics import rmse
from experiment import resolve_setting, fit_predict

TREES = ["RF", "ET", "GB", "XGB", "XGBRF"]
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}


def focus(R):
    f = {"PERSIST": R[R.model == "PERSIST"].iloc[0]}
    for t in ["absolute", "residual"]:
        for tag, ms in [("tree", TREES), ("LSTM", ["LSTM"])]:
            s = R[(R.target == t) & R.model.isin(ms)]
            if len(s): f[f"{tag}-{t[:3]}"] = s.loc[s["RMSE"].idxmin()]
    return f


def group_of(name):
    var = name.split("_lag")[0]
    var = "cbwd" if var.startswith("cbwd") else var
    if "_lag" not in name: return var, var
    k = int(name.split("_lag")[1]); b = "0-2" if k <= 2 else "3-11" if k <= 11 else "12+"
    return var, f"{var}[{b}]"


def main():
    argparse.ArgumentParser().parse_args()
    os.makedirs("results/tables", exist_ok=True)
    R = pd.read_csv("results/all_results.csv")
    R = R[(R.protocol == "P2") & (R.policy == "drop") & (R.horizon == 1) & R.pred_path.notna()]
    R = R[R.seed == R.groupby("model")["seed"].transform("min")]
    R = R[R.setting != "ALL7_d0_o1"]            # S13 control setting: not a candidate for the focus runs
    F = focus(R); df = load_full(); time = df["time"]
    errs, series = [], []
    for label, row in F.items():
        z = np.load(row["pred_path"]); y, p, tidx = z["y"], z["p"], z["tidx"]
        month = time.dt.month.values[tidx]; season = np.array([SEASON[m] for m in month])
        bins = np.where(y < 75, "<75", np.where(y <= 150, "75-150", ">150"))
        top = y >= np.percentile(y, 95)
        for gt, g in [("bin", bins), ("season", season), ("top5", np.where(top, "top5%", "rest"))]:
            for v in np.unique(g):
                m = g == v
                errs.append({"label": label, "model": row["model"], "setting": row["setting"], "group_type": gt,
                             "group": v, "n": int(m.sum()), "RMSE": rmse(y[m], p[m]),
                             "MAE": float(np.mean(np.abs(p[m] - y[m]))), "bias": float(np.mean(p[m] - y[m]))})
        series.append(pd.DataFrame({"label": label, "step": np.arange(72), "actual": y[:72], "pred": p[:72]}))
    pd.DataFrame(errs).to_csv("results/tables/error_analysis.csv", index=False)
    pd.concat(series).to_csv("results/tables/series_72h.csv", index=False)

    imp, shp = [], []
    rng = np.random.default_rng(0)
    for label, row in F.items():
        if row["model"] in ("PERSIST", "SNAIVE"): continue
        data = build(df, row["policy"], resolve_setting(row["setting"], row["target"]), int(row["horizon"]))
        _, tr, te = get_splits("P2", data, 1)[0]
        pred, _, _, m = fit_predict(row["model"], data, tr, te, row["target"], int(row["seed"]), 1)
        X, y = data["X"][te], data["y"][te]; base = rmse(y, pred)
        groups = {}
        for j, n in enumerate(data["names"]):
            v, vb = group_of(n)
            groups.setdefault(("variable", v), []).append(j); groups.setdefault(("variable_lag", vb), []).append(j)
        for (kind, g), cols in groups.items():
            d = []
            for _ in range(3):
                Xp = X.copy(); Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
                d.append(rmse(y, m.predict(Xp)) - base)
            imp.append({"label": label, "model": row["model"], "kind": kind, "group": g, "delta_RMSE": float(np.mean(d))})
        inner = getattr(m, "m", m)
        if row["model"] in ("GB", "XGB"):
            import shap
            Xs = X[rng.choice(len(X), min(2000, len(X)), replace=False)]
            sv = np.abs(shap.TreeExplainer(inner).shap_values(Xs)).mean(0)
            agg = {}
            for n, s in zip(data["names"], sv): agg[group_of(n)[0]] = agg.get(group_of(n)[0], 0) + float(s)
            shp += [{"label": label, "model": row["model"], "group": g, "mean_abs_shap": s} for g, s in agg.items()]
    pd.DataFrame(imp).to_csv("results/tables/permutation_importance.csv", index=False)
    if shp:   # SHAP is produced by src/shap_extra.py (best XGB and GB); never overwrite it with an empty file
        pd.DataFrame(shp).to_csv("results/tables/shap_importance.csv", index=False)
    print("analysis tables written to results/tables/")


if __name__ == "__main__":
    main()
