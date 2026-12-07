"""Revision analyses: AR-only control, gap policies on ALL rows, consistent skill column, setting spread vs seed SD.
Writes CSVs to results/tables/rev_*.csv. Run after ar_control.py and merge_results.py (merge S15 first)."""
import os, glob, numpy as np, pandas as pd
from scipy import stats
T = "results/tables"; os.makedirs(T, exist_ok=True)
a = pd.concat([pd.read_csv("results/all_results.csv")] + [pd.read_csv(f) for f in glob.glob("results/shards/S15.csv")], ignore_index=True)
a = a.drop_duplicates("run_id")
b = a[(a.policy == "drop") & (a.horizon == 1)]
def P(pol, model, tgt, st, h=1, seed=42, proto="P2"):
    z = np.load(f"results/preds/{proto}__{pol}__h{h}__{tgt}__{model}__{st}__s{seed}__f0.npz", allow_pickle=True)
    return pd.DataFrame({"y": z["y"], "p": z["p"], "t": z["tidx"]})
rm = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
def dm(e1, e2, lags=24):
    d = e1 ** 2 - e2 ** 2; n = len(d); m = d.mean(); x = d - m; v = np.sum(x * x) / n
    for k in range(1, lags + 1): v += 2 * (1 - k / (lags + 1)) * np.sum(x[k:] * x[:-k]) / n
    s = m / np.sqrt(v / n); return m, 2 * (1 - stats.norm.cdf(abs(s)))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(1, run)
    return adj
# ---- 1. AR-only control ----
p2 = b[(b.protocol == "P2")]
pers = float(p2[p2.model == "PERSIST"].RMSE.iloc[0]); rows = []
for tgt in ["absolute", "residual"]:
    for m in ["RIDGE", "ET", "RF", "GB", "XGB", "XGBRF"]:
        g = p2[(p2.model == m) & (p2.target == tgt) & (p2.seed >= 42)]
        ar = g[g.setting == "AR"].RMSE.mean(); n01 = g[g.setting == "NARX_d0_o1"].RMSE.mean()
        fx = g[g.setting.isin(["NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"])].groupby("setting").RMSE.mean()
        if tgt == "residual" and m == "RIDGE": continue
        A, N = P("drop", m, tgt, "AR"), P("drop", m, tgt, "NARX_d0_o1")
        diff, pv = dm(N.y.values - N.p.values, A.y.values - A.p.values)
        rows.append(dict(model=m, target=tgt, AR=ar, NARX01=n01, delta=n01 - ar, best_fixed=fx.min(), best_setting=fx.idxmin(),
                         skill_AR=100 * (1 - ar / pers), skill_N01=100 * (1 - n01 / pers), dm_p=pv))
ar = pd.DataFrame(rows); ar["p_holm"] = holm(ar.dm_p.values); ar.to_csv(f"{T}/rev_ar_control.csv", index=False)
print(ar.round(3).to_string())
# ---- 2. gap policies on ALL rows (drop and impute share the same 8,661 test rows) ----
rows = []
for tgt in ["absolute", "residual"]:
    for m in ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]:
        D, I, S = P("drop", m, tgt, "NARX_d0_o1"), P("impute", m, tgt, "NARX_d0_o1"), P("strict", m, tgt, "NARX_d0_o1")
        assert np.array_equal(D.t.values, I.t.values)
        gap = ~D.t.isin(S.t).values; com = D.t.isin(S.t).values
        d_, p_ = dm(D.y.values - D.p.values, I.y.values - I.p.values)
        Sc = S[S.t.isin(D.t)]
        rows.append(dict(model=m, target=tgt, n_all=len(D), n_gap=int(gap.sum()), drop_all=rm(D.y, D.p), impute_all=rm(I.y, I.p),
                         drop_gap=rm(D.y[gap], D.p[gap]), impute_gap=rm(I.y[gap], I.p[gap]),
                         drop_rest=rm(D.y[com], D.p[com]), impute_rest=rm(I.y[com], I.p[com]), strict_rest=rm(Sc.y, Sc.p),
                         dm_p_drop_vs_impute=p_))
g = pd.DataFrame(rows); g["p_holm"] = holm(g.dm_p_drop_vs_impute.values); g.to_csv(f"{T}/rev_gap_all_rows.csv", index=False)
print(g.round(3).to_string())
# ---- 3. consistent skill (1 - mean RMSE / mean persistence RMSE), absolute target, NARX_d0_o1 ----
rows = []
for proto in ["P0", "P1", "P2"]:
    x = b[(b.protocol == proto) & (b.target == "absolute")]
    pp = x[x.model == "PERSIST"].RMSE.mean()
    rows.append(dict(model="PERSIST", protocol=proto, RMSE=pp, skill=0.0))
    for m in ["RIDGE", "LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]:
        r = x[(x.model == m) & (x.setting == "NARX_d0_o1")].RMSE.mean(); rows.append(dict(model=m, protocol=proto, RMSE=r, skill=100 * (1 - r / pp)))
sk = pd.DataFrame(rows); sk.to_csv(f"{T}/rev_protocol_skill.csv", index=False); print(sk.pivot(index="model", columns="protocol", values=["RMSE", "skill"]).round(2))
# ---- 4. setting range vs seed SD (absolute target, 4 fixed settings, P2) ----
rows = []
for m in ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF", "RIDGE"]:
    x = p2[(p2.model == m) & (p2.target == "absolute") & (p2.setting.isin(["NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]))]
    mean = x.groupby("setting").RMSE.mean(); sd = x.groupby("setting").RMSE.std().mean()
    rows.append(dict(model=m, setting_range=mean.max() - mean.min(), mean_seed_sd=sd if sd == sd else np.nan))
sp = pd.DataFrame(rows); sp.to_csv(f"{T}/rev_setting_vs_seed.csv", index=False); print(sp.round(3))
