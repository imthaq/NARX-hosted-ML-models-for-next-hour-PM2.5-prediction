"""Build every table used in the paper (CSV + LaTeX) from results/all_results.csv and saved predictions."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from metrics import rmse

OUT = "results/tables"; os.makedirs(OUT, exist_ok=True)
MODELS = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]
FIXED = ["none", "NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]
M = ["RMSE", "MAE", "R2", "IA", "skill", "shift_lag", "train_time_s"]
R = pd.read_csv("results/all_results.csv")


def save(df, name):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    df.to_latex(f"{OUT}/{name}.tex", index=False, float_format="%.3f", escape=True)
    print("wrote", name, df.shape)


def agg(df):
    return df.groupby(["protocol", "policy", "horizon", "target", "model", "setting"])[M].mean().reset_index()


def sel(A, **kw):
    for k, v in kw.items():
        A = A[A[k].isin(v) if isinstance(v, list) else A[k] == v]
    return A


def best(A, models=MODELS, fixed=True):
    out = []
    for m in models:
        s = sel(A, model=m)
        s = s[s.setting.isin(FIXED)] if fixed else s
        if len(s): out.append(s.loc[s["RMSE"].idxmin()])
    return pd.DataFrame(out)


R0 = R[~((R.protocol == "P0") & ~R.fold.isin([1, 4, 7]))]       # P0: same 3 folds as the Phase 1 main tables
A = agg(R0)
base = dict(policy="drop", horizon=1)

# T1 baselines and skill (P2)
a = sel(A, protocol="P2", target="absolute", **base)
t1 = pd.concat([sel(a, model=["PERSIST", "SNAIVE"]), sel(a, model="RIDGE", setting="none"), best(a)])
save(t1[["model", "setting"] + M], "t1_baselines_skill")

# T2 protocol comparison + rank correlation
rows, piv = [], {}
for p in ["P0", "P1", "P2"]:
    s = sel(A, protocol=p, target="absolute", **base)
    for _, r in best(s).iterrows(): rows.append({"protocol": p, "model": r.model, "setting": r.setting, "RMSE": r.RMSE, "skill": r.skill})
    pr = sel(s, model="PERSIST")
    if len(pr): rows.append({"protocol": p, "model": "PERSIST", "setting": "none", "RMSE": pr.RMSE.iloc[0], "skill": 0.0})
    piv[p] = sel(s, model=MODELS, setting=FIXED).set_index(["model", "setting"])["RMSE"]
save(pd.DataFrame(rows).pivot(index="model", columns="protocol", values="RMSE").reset_index(), "t2_protocol_rmse")
rk = []
for x, y in [("P0", "P1"), ("P0", "P2"), ("P1", "P2")]:
    j = pd.concat([piv[x], piv[y]], axis=1, join="inner").dropna()
    if len(j) > 2: rk.append({"A": x, "B": y, "n": len(j), "spearman": spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0]})
save(pd.DataFrame(rk), "t2_rank_correlation")

# T3 absolute vs residual (P2)
x = sel(A, protocol="P2", **base, model=MODELS, setting=FIXED)
ab, rs = sel(x, target="absolute"), sel(x, target="residual")
t3 = ab.merge(rs, on=["model", "setting"], suffixes=("_abs", "_res"))
t3["dRMSE"] = t3.RMSE_res - t3.RMSE_abs
save(t3[["model", "setting", "RMSE_abs", "RMSE_res", "dRMSE", "shift_lag_abs", "shift_lag_res", "skill_abs", "skill_res"]], "t3_residual")

# T4 fixed vs per-variable
rows = []
for m in MODELS:
    for t in ["absolute", "residual"]:
        s = sel(A, protocol="P2", **base, model=m, target=t)
        f, pv = s[s.setting.isin(FIXED)], s[s.setting == "PV"]
        if len(f): rows.append({"model": m, "target": t, "best_fixed": f.loc[f.RMSE.idxmin(), "setting"], "RMSE_fixed": f.RMSE.min(),
                                "RMSE_PV": pv.RMSE.iloc[0] if len(pv) else np.nan})
save(pd.DataFrame(rows), "t4_fixed_vs_pv")


def common_rmse(paths):
    z = [np.load(p) for p in paths]
    com = set(z[0]["tidx"])
    for q in z[1:]: com &= set(q["tidx"])
    out = []
    for q in z:
        m = np.isin(q["tidx"], list(com)); out.append(rmse(q["y"][m], q["p"][m]))
    return out, len(com)


def run_path(**kw):
    s = sel(R, protocol="P2", **kw)
    s = s[s.pred_path.notna()]
    return s.sort_values("seed").pred_path.iloc[0] if len(s) else None


# T5 gap policies on COMMON rows (setting NARX_d0_o1)
rows = []
for m in MODELS:
    for t in ["absolute", "residual"]:
        ps = {p: run_path(model=m, target=t, setting="NARX_d0_o1", policy=p, horizon=1) for p in ["drop", "strict", "impute"]}
        ps = {k: v for k, v in ps.items() if v}
        if len(ps) > 1:
            r, n = common_rmse(list(ps.values())); rows.append({"model": m, "target": t, "n_common": n, **dict(zip(ps, r))})
save(pd.DataFrame(rows), "t5_gap_policies_common_rows")

# T6 horizons: skill over persistence
s = sel(A, protocol="P2", policy="drop", setting="NARX_d0_o1", model=MODELS)
t6 = s.pivot_table(index=["model", "target"], columns="horizon", values="skill").reset_index()
save(t6, "t6_horizon_skill")

# T7 ablation (setting NARX_d0_o1 as baseline; same common test rows within each model)
rows = []
for m in MODELS:
    bp = {p: (run_path(model=m, target="absolute", setting="NARX_d0_o1", policy=p, horizon=1)) for p in ["drop", "strict", "impute"]}
    cfgs = {"baseline": ("absolute", "NARX_d0_o1", "drop"), "+residual": ("residual", "NARX_d0_o1", "drop"),
            "+per-variable": ("absolute", "PV", "drop")}
    cand = {p: v for p, v in bp.items() if v}
    if len(cand) > 1:
        r, _ = common_rmse(list(cand.values())); bestp = list(cand)[int(np.argmin(r))]
    else: bestp = "drop"
    cfgs["+gap policy"] = ("absolute", "NARX_d0_o1", bestp); cfgs["+all"] = ("residual", "PV", bestp)
    paths = {k: run_path(model=m, target=t, setting=st, policy=po, horizon=1) for k, (t, st, po) in cfgs.items()}
    paths = {k: v for k, v in paths.items() if v}
    if len(paths) > 1:
        r, n = common_rmse(list(paths.values()))
        rows += [{"model": m, "step": k, "RMSE": v, "n_common": n, "policy": cfgs[k][2]} for k, v in zip(paths, r)]
save(pd.DataFrame(rows), "t7_ablation")

# T8 seeds (mean +- std)
s = sel(R, protocol="P2", **base, model=["RF", "ET", "XGBRF", "LSTM"])
g = s.groupby(["model", "setting", "target"])["RMSE"].agg(["mean", "std", "count"]).reset_index()
save(g[g["count"] > 1], "t8_seed_variability")
