"""Compact IEEE-style LaTeX tables for the paper, built ONLY from results/tables/*.csv (no number is typed by hand).
Run from the project root after make_tables.py:  python src/make_paper_tables.py   ->  paper/tables/*.tex"""
import os
import numpy as np, pandas as pd
T, O = "results/tables/", "paper/tables/"
os.makedirs(O, exist_ok=True)
MODELS = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]
f2 = lambda x: f"{x:.2f}"
pc = lambda x: f"{100 * x:.1f}"
def lab(s):
    if s == "PV": return "PV"
    if s == "none": return "(0,24)"
    d, o = s.replace("NARX_d", "").split("_o"); return f"({d},{o})"
def write(name, lines): open(O + name + ".tex", "w").write("\n".join(lines) + "\n")
def best_bold(vals, fmt=f2, low=True):
    v = np.array(vals, float); b = np.nanargmin(v) if low else np.nanargmax(v)
    return [("\\textbf{%s}" % fmt(x)) if i == b else fmt(x) for i, x in enumerate(v)]

# ---- Table I: baselines and ML on P2 (absolute target) ----
t1 = pd.read_csv(T + "t1_baselines_skill.csv")
L = [r"\begin{tabular}{@{}lrrrrlrr@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{NARX (0,1)} & & \multicolumn{3}{c}{Best fixed on test (oracle)} \\",
     r"\cmidrule(lr){2-4}\cmidrule(l){6-8}",
     r"Model & RMSE & Skill\% & Time (s) & & Setting & RMSE & Skill\% \\", r"\midrule"]
p = t1[t1.model == "PERSIST"].iloc[0]; s = t1[t1.model == "SNAIVE"].iloc[0]
L.append(f"Persistence & {f2(p.RMSE)} & 0.0 & -- & & -- & -- & -- \\\\")
L.append(f"Seasonal-naive & {f2(s.RMSE)} & {pc(s.skill)} & -- & & -- & -- & -- \\\\")
r = t1[(t1.model == "RIDGE") & t1.selection.str.startswith("pre")].iloc[0]
L.append(f"Ridge & {f2(r.RMSE)} & {pc(r.skill)} & {r.train_time_s:.2f} & & -- & -- & -- \\\\")
for m in MODELS:
    a = t1[(t1.model == m) & t1.selection.str.startswith("pre")].iloc[0]; b = t1[(t1.model == m) & t1.selection.str.startswith("oracle")].iloc[0]
    L.append(f"{m} & {f2(a.RMSE)} & {pc(a.skill)} & {a.train_time_s:.1f} & & {lab(b.setting)} & {f2(b.RMSE)} & {pc(b.skill)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("t1", L)

# ---- Table II: protocols (NARX (0,1), absolute) ----
t2 = pd.read_csv(T + "t2b_protocol_skill.csv").set_index("model")
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{P0 (10-fold)} & \multicolumn{2}{c}{P1 (forward)} & \multicolumn{2}{c}{P2 (2014)} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
     r"Model & RMSE & Skill\% & RMSE & Skill\% & RMSE & Skill\% \\", r"\midrule"]
for m in ["PERSIST", "RIDGE"] + MODELS:
    x = t2.loc[m]; nm = {"PERSIST": "Persistence", "RIDGE": "Ridge"}.get(m, m)
    L.append(f"{nm} & {f2(x.P0_RMSE)} & {pc(x.P0_skill)} & {f2(x.P1_RMSE)} & {pc(x.P1_skill)} & {f2(x.P2_RMSE)} & {pc(x.P2_skill)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("t2", L)

# ---- Table III: residual vs absolute (P2) ----
t3 = pd.read_csv(T + "t3_residual.csv")
L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{NARX (0,1)} & $\Delta$RMSE over \\", r"\cmidrule(lr){2-4}",
     r"Model & Abs. & Res. & Skill\%$_\mathrm{res}$ & 4 settings \\", r"\midrule"]
for m in MODELS:
    g = t3[t3.model == m]; a = g[g.setting == "NARX_d0_o1"].iloc[0]
    L.append(f"{m} & {f2(a.RMSE_abs)} & {f2(a.RMSE_res)} & {pc(a.skill_res)} & {g.dRMSE.max():.2f} to {g.dRMSE.min():.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("t3", L)

# ---- Table IV: per-variable vs fixed (P2) ----
t4 = pd.read_csv(T + "t4_fixed_vs_pv.csv")
L = [r"\begin{tabular}{@{}llrlrrrr@{}}", r"\toprule",
     r"Model & Target & (0,1) & Oracle & RMSE & PV & $\Delta_{(0,1)}$ & $\Delta_\mathrm{orc}$ \\", r"\midrule"]
for m in MODELS:
    for t in ["absolute", "residual"]:
        x = t4[(t4.model == m) & (t4.target == t)].iloc[0]
        L.append(f"{m} & {t[:3]}. & {f2(x.RMSE_fixed_prespec)} & {lab(x.best_fixed_oracle)} & {f2(x.RMSE_fixed_oracle)} & {f2(x.RMSE_PV)} & {x.PV_minus_prespec:+.2f} & {x.PV_minus_oracle:+.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; write("t4", L)

# ---- Table V: gap policies on common rows ----
t5 = pd.read_csv(T + "t5_gap_policies_common_rows.csv")
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Absolute target} & \multicolumn{3}{c}{Residual target} \\",
     r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"Model & Drop & Strict & Impute & Drop & Strict & Impute \\", r"\midrule"]
for m in MODELS:
    a = t5[(t5.model == m) & (t5.target == "absolute")].iloc[0]; b = t5[(t5.model == m) & (t5.target == "residual")].iloc[0]
    A = best_bold([a['drop'], a['strict'], a['impute']]); B = best_bold([b['drop'], b['strict'], b['impute']])
    L.append(f"{m} & " + " & ".join(A + B) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; write("t5", L)

# ---- Table VI: ablation (seed 42, common rows) ----
t7 = pd.read_csv(T + "t7_ablation.csv")
steps = ["baseline", "+residual", "+per-variable", "+gap policy (impute)", "+all but gap (residual, PV, drop)", "+all (residual, PV, impute)"]
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r"Model & Base & +Res. & +PV & +Imp. & +Res.+PV & +All \\", r"\midrule"]
for m in MODELS:
    g = t7[t7.model == m].set_index("step").RMSE; v = [g[s] for s in steps]
    L.append(f"{m} & " + " & ".join(best_bold(v)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; write("t7", L)
print("n_common (ablation):", t7.n_common.unique(), "| gap-policy common rows:", t5.n_common.unique())
