"""Greedy coordinate search of per-variable (delay d, order q), XGB proxy, scored on the 2013 validation year only.
Variables not selected (option 'off') are dropped. Result is written to configs/narx_search.yaml -> selected[target].
Usage: python src/narx_search.py --target absolute   (and --target residual)
"""
import argparse, os, sys
import numpy as np, pandas as pd, yaml
from xgboost import XGBRegressor
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full
from features import build
from splits import inner_split
from metrics import rmse
from experiment import cfg, CFG_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="absolute", choices=["absolute", "residual"])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    c = cfg("narx_search.yaml")
    space = [(d, q) for d in c["space"]["d"] for q in c["space"]["q"]]
    df = load_full()

    def score(exog):
        data = build(df, "drop", {"exog": exog}, 1)
        tr, va = inner_split(data)
        X, y = data["X"], data["y"]
        t = y - X[:, 0] if a.target == "residual" else y
        m = XGBRegressor(random_state=a.seed, n_jobs=-1).fit(X[tr], t[tr])
        p = m.predict(X[va]) + (X[va, 0] if a.target == "residual" else 0)
        return rmse(y[va], p)

    cur = {"Iws": (0, 1), "Ir": (0, 1)}
    best, log = score(cur), []
    print("start", cur, best, flush=True)
    for ps in range(a.passes):
        changed = False
        for var in c["variables"]:
            options = [None] + space
            for opt in options:
                trial = dict(cur)
                if opt is None: trial.pop(var, None)
                else: trial[var] = opt
                if trial == cur or not trial:
                    continue
                s = score(trial)
                log.append({"pass": ps, "var": var, "opt": str(opt), "val_rmse": s})
                if s < best - 1e-9:
                    best, cur, changed = s, trial, True
                    print(f"pass {ps} {var} -> {opt}  val RMSE {s:.4f}", flush=True)
        if not changed:
            break
    c.setdefault("selected", {})
    c["selected"] = c["selected"] or {}
    c["selected"][a.target] = {k: [int(v[0]), int(v[1])] for k, v in cur.items()}
    yaml.safe_dump(c, open(os.path.join(CFG_DIR, "narx_search.yaml"), "w"), sort_keys=False)
    os.makedirs("results/tables", exist_ok=True)
    pd.DataFrame(log).to_csv(f"results/tables/narx_search_log_{a.target}.csv", index=False)
    print("selected:", c["selected"][a.target], "val RMSE", best)


if __name__ == "__main__":
    main()
