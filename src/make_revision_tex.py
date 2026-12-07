"""LaTeX tables for the revised paper (t2 protocol skill, t5 gap policies on all rows, t8 AR-only control) from results/tables/rev_*.csv.
Run after revision_tables.py:  python src/make_revision_tex.py [outdir]"""
import sys, pandas as pd
out = sys.argv[1] if len(sys.argv) > 1 else "paper/tables"
T = "results/tables"
# t2
s = pd.read_csv(f"{T}/rev_protocol_skill.csv")
names = {"PERSIST": "Persistence", "RIDGE": "Ridge", "LSTM": "LSTM", "RF": "RF", "ET": "ET", "GB": "GB", "XGB": "XGB", "XGBRF": "XGBRF"}
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r" & \multicolumn{2}{c}{P0 (10-fold)} & \multicolumn{2}{c}{P1 (forward)} & \multicolumn{2}{c}{P2 (2014)} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", r"Model & RMSE & Skill\% & RMSE & Skill\% & RMSE & Skill\% \\", r"\midrule"]
for m, n in names.items():
    c = [n]
    for p in ["P0", "P1", "P2"]:
        r = s[(s.model == m) & (s.protocol == p)].iloc[0]; c += [f"{r.RMSE:.2f}", f"{r.skill:.1f}"]
    L.append(" & ".join(c) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{out}/t2.tex", "w").write("\n".join(L) + "\n")
# t5
g = pd.read_csv(f"{T}/rev_gap_all_rows.csv")
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r" & & \multicolumn{2}{c}{All 8,661 rows} & \multicolumn{2}{c}{711 gap rows} & \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r"Target & Model & Drop & Impute & Drop & Impute & $p$ \\", r"\midrule"]
for t in ["absolute", "residual"]:
    for _, r in g[g.target == t].iterrows():
        b1 = (r"\textbf{%.2f}", "%.2f"); 
        f = lambda a, b: (("\\textbf{%.2f}" % a, "%.2f" % b) if a < b else ("%.2f" % a, "\\textbf{%.2f}" % b))
        A = f(r.drop_all, r.impute_all); G = f(r.drop_gap, r.impute_gap)
        L.append(f"{t.capitalize()[:3]}. & {r.model} & {A[0]} & {A[1]} & {G[0]} & {G[1]} & {r.dm_p_drop_vs_impute:.2f} \\\\")
    if t == "absolute": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{out}/t5.tex", "w").write("\n".join(L) + "\n")
# t8
a = pd.read_csv(f"{T}/rev_ar_control.csv")
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r"Target & Model & AR only & NARX (0,1) & $\Delta$ & Skill\% (AR / NARX) & $p_\text{Holm}$ \\", r"\midrule"]
for t in ["absolute", "residual"]:
    for _, r in a[a.target == t].iterrows():
        L.append(f"{t.capitalize()[:3]}. & {r.model} & {r.AR:.2f} & {r.NARX01:.2f} & {r.delta:+.2f} & {r.skill_AR:.1f} / {r.skill_N01:.1f} & {r.p_holm:.3f} \\\\")
    if t == "absolute": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{out}/t8.tex", "w").write("\n".join(L) + "\n")
print("tables written to", out)
