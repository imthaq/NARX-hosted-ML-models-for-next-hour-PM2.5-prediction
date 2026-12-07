"""Extra numbers quoted in the paper that are not in t1..t11 (all derived from results/all_results.csv and results/tables/*.csv).
Run from the project root:  python src/paper_numbers.py   ->  results/tables/paper_numbers.txt"""
import numpy as np, pandas as pd
R = pd.read_csv("results/all_results.csv")
T = "results/tables/"
out = []
def say(s): out.append(s); print(s)

a = R[(R.target == "absolute") & (R.policy == "drop") & (R.horizon == 1)]
say("== Persistence / reference models per protocol (mean over folds; pre-specified NARX_d0_o1 for ML models) ==")
for p in ["P0", "P1", "P2"]:
    for m, st in [("PERSIST", "none"), ("RIDGE", "NARX_d0_o1"), ("LSTM", "NARX_d8_o1"), ("GB", "NARX_d0_o1")]:
        g = a[(a.protocol == p) & (a.model == m) & (a.setting == st)]
        say(f"{p} {m:8s} {st:12s} folds/runs={len(g):2d} RMSE={g.RMSE.mean():.3f} R2={g.R2.mean():.4f} IA={g.IA.mean():.4f} MAE={g.MAE.mean():.3f}")
say("P0 LSTM NARX_d8_o1 per-fold RMSE min/max: %.2f / %.2f" % (a[(a.protocol=='P0')&(a.model=='LSTM')&(a.setting=='NARX_d8_o1')].RMSE.min(), a[(a.protocol=='P0')&(a.model=='LSTM')&(a.setting=='NARX_d8_o1')].RMSE.max()))
say("P1 n_train per fold: %s ; n_test: %s" % (sorted(R[R.protocol=='P1'].n_train.dropna().unique()), R[R.protocol=='P1'].n_test.dropna().unique()))
say("P2 n_train/n_test (drop): %s / %s" % (R[(R.protocol=='P2')&(R.policy=='drop')].n_train.unique(), R[(R.protocol=='P2')&(R.policy=='drop')].n_test.unique()))

say("\n== Horizon: persistence RMSE and best model RMSE (P2, drop, NARX_d0_o1, seed-mean) ==")
H = R[(R.protocol == "P2") & (R.policy == "drop")]
for h in [1, 3, 6, 12, 24]:
    pr = H[(H.horizon == h) & (H.model == "PERSIST")].RMSE.mean()
    g = H[(H.horizon == h) & (H.setting == "NARX_d0_o1") & ~H.model.isin(["PERSIST", "SNAIVE", "RIDGE", "LSTMC"])].groupby(["model", "target"]).RMSE.mean()
    say(f"h={h:2d} persistence RMSE={pr:.2f}  best ML RMSE={g.min():.2f} ({g.idxmin()})  n_runs={len(H[(H.horizon==h)&(H.setting=='NARX_d0_o1')])}")

say("\n== Residual vs absolute (t3): pairs with lower RMSE for residual ==")
t3 = pd.read_csv(T + "t3_residual.csv"); say(f"{(t3.dRMSE < 0).sum()} of {len(t3)} model/setting pairs; mean dRMSE by model:")
say(t3.groupby("model").dRMSE.agg(["mean", "min", "max"]).round(3).to_string())
say("skill_res > 0: %d of %d ; skill_abs > 0: %d of %d" % ((t3.skill_res > 0).sum(), len(t3), (t3.skill_abs > 0).sum(), len(t3)))

say("\n== Per-variable vs fixed (t4) ==")
t4 = pd.read_csv(T + "t4_fixed_vs_pv.csv")
say(f"PV lower than pre-specified in {(t4.PV_minus_prespec < 0).sum()} of {len(t4)}; lower than oracle in {(t4.PV_minus_oracle < 0).sum()} of {len(t4)}")
x = t4[~((t4.model == 'LSTM') & (t4.target == 'absolute'))]
say(f"excluding LSTM-absolute: PV lower than pre-specified {(x.PV_minus_prespec < 0).sum()}/{len(x)}, than oracle {(x.PV_minus_oracle < 0).sum()}/{len(x)}; range vs oracle {x.PV_minus_oracle.min():.3f}..{x.PV_minus_oracle.max():.3f}")

say("\n== Diebold-Mariano families (seed 42, P2, drop, h=1) ==")
d = pd.read_csv(T + "dm_tests.csv")
for f, g in d.groupby("family"):
    say(f"{f:22s} tests={len(g):3d} raw p<0.05: {int(g.significant_5pct.sum()):2d}  Holm p<0.05: {int(g.significant_holm_5pct.sum()):2d}")
    for _, r in g[g.significant_holm_5pct].iterrows(): say(f"    Holm-significant: {r.A} vs {r.B}  diff={r['diff']:.3f} p_holm={r.p_holm:.4g}")
dd = pd.read_csv(T + "dm_seed_robustness.csv")
say("seed robustness (vs persistence, per seed): Holm-significant rows = %d of %d" % (dd.significant_holm_5pct.sum(), len(dd)))
say(dd[dd.significant_holm_5pct][["model","setting","target","seed","diff","p_holm_within_seed"]].round(4).to_string())

say("\n== Gap policies (t5): best policy count ==")
t5 = pd.read_csv(T + "t5_gap_policies_common_rows.csv")
say(t5[["drop", "strict", "impute"]].idxmin(axis=1).value_counts().to_string())
say("max |difference| between policies per row: %.3f" % (t5[["drop","strict","impute"]].max(axis=1) - t5[["drop","strict","impute"]].min(axis=1)).max())
say("median spread: %.3f" % (t5[["drop","strict","impute"]].max(axis=1) - t5[["drop","strict","impute"]].min(axis=1)).median())

say("\n== Seeds (t8): std of RMSE, absolute vs residual ==")
t8 = pd.read_csv(T + "t8_seed_variability.csv")
say(t8.groupby(["model", "target"])["std"].agg(["mean", "max"]).round(3).to_string())

say("\n== Horizon skill range (t6) ==")
t6 = pd.read_csv(T + "t6_horizon_skill.csv"); 
for h in ["1", "24"]: say(f"h={h}: min {t6[h].min():.4f} max {t6[h].max():.4f}")
say("skill at h=24 exceeds skill at h=1 for %d of %d rows" % ((t6["24"] > t6["1"]).sum(), len(t6)))
open(T + "paper_numbers.txt", "w").write("\n".join(out))

# ---- additions used in the Results text ----
t8 = pd.read_csv(T + "t8_seed_variability.csv"); x = t8[t8.setting != "PV"]
say("\n== Seed std of RMSE excluding PV (mean / max over settings), absolute vs residual ==")
say(x.groupby(["model", "target"])["std"].agg(["mean", "max"]).round(3).to_string())
t3 = pd.read_csv(T + "t3_residual.csv")
say("\n== Spread of absolute-target RMSE over the 4 fixed settings (max - min) ==")
say(t3.groupby("model").RMSE_abs.agg(lambda v: v.max() - v.min()).round(3).to_string())
t10 = pd.read_csv(T + "t10_change_tracking.csv")
say("\n== Change tracking (t10) ==")
say("corr_change max: %.3f ; residual rapid RMSE range %.1f..%.1f ; persistence rapid %.1f ; calm persistence %.2f ; learner calm range %.2f..%.2f" % (
    t10.corr_change.max(), t10[t10.target == 'residual'].RMSE_rapid.min(), t10[t10.target == 'residual'].RMSE_rapid.max(),
    t10.RMSE_rapid_persist.iloc[0], t10.RMSE_calm_persist.iloc[0], t10.RMSE_calm.min(), t10.RMSE_calm.max()))
p = t10[t10.setting == "NARX_d0_o1"].pivot(index="model", columns="target", values="corr_change")
say("corr_change NARX_d0_o1 (residual > absolute for %d of %d models):\n%s" % ((p.residual > p.absolute).sum(), len(p), p.round(3).to_string()))
open(T + "paper_numbers.txt", "w").write("\n".join(out))
