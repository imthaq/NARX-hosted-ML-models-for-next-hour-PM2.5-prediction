"""Build every table used in the paper (CSV + LaTeX) from results/all_results.csv and saved predictions.

Conventions (state them in the paper):
  * "oracle best-of-4/5" = for each model the fixed NARX setting with the lowest TEST RMSE. This is optimistic for the fixed
    settings (the choice uses test data) and is therefore a conservative reference when the per-variable (PV) setting, which was
    chosen on the 2013 validation year only, is compared against it. A pre-specified setting (NARX_d0_o1) is always reported next to it.
  * Setting "none" (24 lags of all three variables) is numerically identical to NARX_d0_o24 on P2/P1, so only FIXED_UNIQUE enters
    rank correlations, t3 and t8 (24 unique model/setting pairs, not 30).
  * Tables built on saved predictions (t5, t7, t9, t10) use seed 42 because the gap-policy / horizon / diagnostic runs have a single seed.
    Tables built on metrics (t1-t4, t6, t8) average over the available seeds. Seed std is up to 0.3-0.5 RMSE for RF/XGBRF/LSTM (t8):
    differences smaller than that are noise.
  * P0 rows use ALL 10 folds (every model and setting has all 10); P0 skill is the mean of per-fold skills against persistence on the same fold.
    (Phase 1 numbers such as GB 21.264 are 3-fold means and are NOT P0 results here.) RMSE is not comparable across P0/P1/P2: only skill is.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from metrics import rmse

OUT = "results/tables"; os.makedirs(OUT, exist_ok=True)
MODELS = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]
FIXED = ["none", "NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]
FIXED_UNIQUE = ["NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]     # "none" == NARX_d0_o24 (identical features)
PRESPEC = "NARX_d0_o1"                                                         # pre-specified setting (not chosen on test data)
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
    """ORACLE selection: per model, the fixed setting with the lowest RMSE on the same (test) data."""
    out = []
    for m in models:
        s = sel(A, model=m)
        s = s[s.setting.isin(FIXED_UNIQUE)] if fixed else s
        if len(s): out.append(s.loc[s["RMSE"].idxmin()])
    return pd.DataFrame(out)


# P0: all 10 folds. (An earlier version kept only folds 1, 4, 7 = the Phase 1 subset; that subset is easier than the full
# series, e.g. GB NARX(0,1) RMSE 21.26 on those 3 folds vs 24.28 on all 10, and it inflated skill vs persistence.)
assert all(R[(R.protocol == "P0") & (R.model == m)].fold.nunique() == 10 for m in ["PERSIST", "RIDGE", "LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]), \
    "P0 is missing folds for some model: check results/all_results.csv"
R0 = R
A = agg(R0)
base = dict(policy="drop", horizon=1)

# T1 baselines and skill (P2)
a = sel(A, protocol="P2", target="absolute", **base)
base_rows = pd.concat([sel(a, model=["PERSIST", "SNAIVE"]), sel(a, model="RIDGE", setting="none")]).assign(selection="-")
orc = best(a).assign(selection="oracle best-of-4 on TEST (upper bound)")
pre = sel(a, model=MODELS + ["RIDGE"], setting=PRESPEC).assign(selection=f"pre-specified {PRESPEC} (primary)")
# order: reference baselines, then the primary pre-specified rows, then the optimistic oracle rows last
base_rows = base_rows.assign(selection="baseline")
t1 = pd.concat([base_rows, pre, orc])
save(t1[["model", "setting", "selection"] + M], "t1_baselines_skill")

# T2 protocol comparison + rank correlation
rows, piv = [], {}
for p in ["P0", "P1", "P2"]:
    s = sel(A, protocol=p, target="absolute", **base)
    for _, r in best(s).iterrows(): rows.append({"protocol": p, "model": r.model, "setting": r.setting, "RMSE": r.RMSE, "skill": r.skill})
    pr = sel(s, model="PERSIST")
    if len(pr): rows.append({"protocol": p, "model": "PERSIST", "setting": "none", "RMSE": pr.RMSE.iloc[0], "skill": 0.0})
    piv[p] = sel(s, model=MODELS, setting=FIXED_UNIQUE).set_index(["model", "setting"])["RMSE"]
save(pd.DataFrame(rows).pivot(index="model", columns="protocol", values="RMSE").reset_index(), "t2_protocol_rmse")
rk = []
for x, y in [("P0", "P1"), ("P0", "P2"), ("P1", "P2")]:
    j = pd.concat([piv[x], piv[y]], axis=1, join="inner").dropna()
    if len(j) > 2: rk.append({"A": x, "B": y, "n": len(j), "spearman": spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0]})
save(pd.DataFrame(rk), "t2_rank_correlation")

# T2b: RMSE AND skill vs persistence per protocol for the pre-specified setting (RMSE across protocols is NOT comparable: different test data;
# skill against persistence on the same test rows is). Needs persistence on P0 (shard S11) to be complete.
rows = []
for p in ["P0", "P1", "P2"]:
    s = sel(A, protocol=p, target="absolute", **base)
    for m in MODELS + ["RIDGE"]:
        r = sel(s, model=m, setting=PRESPEC)
        if len(r): rows.append({"model": m, "protocol": p, "RMSE": r.RMSE.iloc[0], "skill": r.skill.iloc[0]})
    r = sel(s, model="PERSIST")
    if len(r): rows.append({"model": "PERSIST", "protocol": p, "RMSE": r.RMSE.iloc[0], "skill": 0.0})
t2b = pd.DataFrame(rows).pivot(index="model", columns="protocol", values=["RMSE", "skill"])
t2b.columns = [f"{b}_{a}" for a, b in t2b.columns]
save(t2b.reset_index(), "t2b_protocol_skill")

# T3 absolute vs residual (P2)
x = sel(A, protocol="P2", **base, model=MODELS, setting=FIXED_UNIQUE)
ab, rs = sel(x, target="absolute"), sel(x, target="residual")
t3 = ab.merge(rs, on=["model", "setting"], suffixes=("_abs", "_res"))
t3["dRMSE"] = t3.RMSE_res - t3.RMSE_abs
save(t3[["model", "setting", "RMSE_abs", "RMSE_res", "dRMSE", "shift_lag_abs", "shift_lag_res", "skill_abs", "skill_res"]], "t3_residual")

# T4 fixed vs per-variable. PV (chosen on the 2013 validation year only) is compared with BOTH the pre-specified setting and the
# oracle best fixed setting (chosen on test data, so favourable to the fixed side). RMSE = mean over seeds.
rows = []
for m in MODELS:
    for t in ["absolute", "residual"]:
        s = sel(A, protocol="P2", **base, model=m, target=t)
        f, pv = s[s.setting.isin(FIXED_UNIQUE)], s[s.setting == "PV"]
        pre_ = f[f.setting == PRESPEC]
        if len(f):
            rows.append({"model": m, "target": t, "best_fixed_oracle": f.loc[f.RMSE.idxmin(), "setting"], "RMSE_fixed_oracle": f.RMSE.min(),
                         "RMSE_fixed_prespec": pre_.RMSE.iloc[0] if len(pre_) else np.nan,
                         "RMSE_PV": pv.RMSE.iloc[0] if len(pv) else np.nan})
t4 = pd.DataFrame(rows)
t4["PV_minus_oracle"] = t4.RMSE_PV - t4.RMSE_fixed_oracle
t4["PV_minus_prespec"] = t4.RMSE_PV - t4.RMSE_fixed_prespec
save(t4, "t4_fixed_vs_pv")

# T12 the two changes inside PV, separated (needs shards S13a-c). Same model/target/seeds; RMSE = mean over seeds.
#   extra_vars_effect = ALL7_d0_o1 - NARX_d0_o1   (7 variables instead of wind+rain, same (d,q)=(0,1))
#   pv_dq_effect      = PV - ALL7_d0_o1           (per-variable (d,q); PV also DROPS some variables, e.g. TEMP and PRES for the absolute target)
if (A.setting == "ALL7_d0_o1").any():
    rows = []
    for m in MODELS:
        for t in ["absolute", "residual"]:
            s_ = sel(A, protocol="P2", **base, model=m, target=t)
            g_ = lambda st: s_[s_.setting == st].RMSE.iloc[0] if (s_.setting == st).any() else np.nan
            rows.append({"model": m, "target": t, "RMSE_wind_rain_d0o1": g_("NARX_d0_o1"), "RMSE_all7_d0o1": g_("ALL7_d0_o1"), "RMSE_PV": g_("PV")})
    t12 = pd.DataFrame(rows)
    t12["extra_vars_effect"] = t12.RMSE_all7_d0o1 - t12.RMSE_wind_rain_d0o1
    t12["pv_dq_effect"] = t12.RMSE_PV - t12.RMSE_all7_d0o1
    save(t12, "t12_pv_disentangled")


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

# T7 ablation (setting NARX_d0_o1 as baseline; same common test rows within each model; seed 42; gap policy PRE-SPECIFIED = impute, H5)
GAP = "impute"
rows = []
for m in MODELS:
    cfgs = {"baseline": ("absolute", "NARX_d0_o1", "drop"), "+residual": ("residual", "NARX_d0_o1", "drop"),
            "+per-variable": ("absolute", "PV", "drop"), f"+gap policy ({GAP})": ("absolute", "NARX_d0_o1", GAP),
            f"+all (residual, PV, {GAP})": ("residual", "PV", GAP), "+all but gap (residual, PV, drop)": ("residual", "PV", "drop")}
    paths = {k: run_path(model=m, target=t, setting=st, policy=po, horizon=1) for k, (t, st, po) in cfgs.items()}
    paths = {k: v for k, v in paths.items() if v}
    if len(paths) > 1:
        r, n = common_rmse(list(paths.values()))
        rows += [{"model": m, "step": k, "RMSE": v, "n_common": n, "policy": cfgs[k][2], "seed": 42} for k, v in zip(paths, r)]
save(pd.DataFrame(rows), "t7_ablation")

# T8 seeds (mean +- std)
s = sel(R, protocol="P2", **base, model=["RF", "ET", "XGBRF", "LSTM"])
s = s[~s.setting.isin(["none", "ALL7_d0_o1"])]                 # "none" duplicates NARX_d0_o24; ALL7 has its own table (t12)
g = s.groupby(["model", "setting", "target"])["RMSE"].agg(["mean", "std", "count"]).reset_index()
save(g[g["count"] > 1], "t8_seed_variability")


# T9 LSTM-PV diagnosis: LSTM vs LSTMC (inputs clipped to +-5 sigma), P2 absolute (needs shard S12)
if (R.model == "LSTMC").any():
    d = sel(R, protocol="P2", **base, target="absolute", model=["LSTM", "LSTMC"], setting=["NARX_d0_o1", "NARX_d8_o1", "PV"])
    g = d.groupby(["model", "setting"])["RMSE"].agg(["mean", "std", "count"]).reset_index()
    save(g, "t9_lstm_pv_diagnosis")

# T10 change tracking (P2, seed 42): does the model predict the CHANGE y(t+1) - y(t)?  The integer time-shift lag (shift_lag) is 1 h
# for every run and cannot separate models; these measures can. rapid = the 10% of test hours with the largest |true change|.
pp = run_path(model="PERSIST", target="absolute", setting="none", policy="drop", horizon=1)
rows = []
if pp:
    zp = np.load(pp)
    for m in MODELS:
        for t in ["absolute", "residual"]:
            for st in [PRESPEC, "PV"]:
                path = run_path(model=m, target=t, setting=st, policy="drop", horizon=1)
                if not path: continue
                z = np.load(path); assert np.array_equal(z["tidx"], zp["tidx"])
                dt, dpred = z["y"] - zp["p"], z["p"] - zp["p"]
                rapid = np.abs(dt) >= np.quantile(np.abs(dt), 0.90)
                rows.append({"model": m, "target": t, "setting": st, "corr_change": float(np.corrcoef(dt, dpred)[0, 1]),
                             "RMSE_rapid": rmse(z["y"][rapid], z["p"][rapid]), "RMSE_rapid_persist": rmse(z["y"][rapid], zp["p"][rapid]),
                             "RMSE_calm": rmse(z["y"][~rapid], z["p"][~rapid]), "RMSE_calm_persist": rmse(z["y"][~rapid], zp["p"][~rapid])})
    save(pd.DataFrame(rows), "t10_change_tracking")

# T11 errors by concentration bin / top-5% hours, persistence included (from results/tables/error_analysis.csv written by analysis.py)
if os.path.exists(f"{OUT}/error_analysis.csv"):
    ea = pd.read_csv(f"{OUT}/error_analysis.csv")
    ea = ea[ea.group_type.isin(["bin", "top5"])]
    t11 = ea.pivot_table(index=["label", "model", "setting"], columns="group", values="RMSE").reset_index()
    save(t11, "t11_peak_hours")


# T13 LSTM + PV + absolute: leave-one-group-out / add-one-in (written by src/lstm_logo.py, shard S14)
if os.path.exists(f"{OUT}/lstm_logo.csv"):
    save(pd.read_csv(f"{OUT}/lstm_logo.csv").groupby(["variant", "kept_groups", "n_features"])[["RMSE", "skill"]].mean().reset_index(), "t13_lstm_logo")
