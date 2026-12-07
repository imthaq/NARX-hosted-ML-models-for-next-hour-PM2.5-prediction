"""Figures for the paper, from results/tables/*.csv (run make_tables.py and analysis.py first)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = "results/tables"; OUT = "results/figures"; os.makedirs(OUT, exist_ok=True)
rd = lambda n: pd.read_csv(f"{T}/{n}.csv") if os.path.exists(f"{T}/{n}.csv") else None

# Fig 1: time-shift series + error by bin + top-5% hours (3 panels)
s, e = rd("series_72h"), rd("error_analysis")
if s is not None and e is not None:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for lab, g in s.groupby("label"):
        ax[0].plot(g.step, g.pred, lw=1, label=lab)
    ax[0].plot(s[s.label == "PERSIST"].step, s[s.label == "PERSIST"].actual, "k", lw=2, label="actual")
    ax[0].set_title("First 72 test hours (2014)"); ax[0].set_xlabel("hour"); ax[0].set_ylabel("PM2.5"); ax[0].legend(fontsize=6)
    b = e[e.group_type == "bin"].pivot(index="group", columns="label", values="RMSE").reindex(["<75", "75-150", ">150"])
    b.plot.bar(ax=ax[1], legend=True); ax[1].legend(fontsize=6, title="run", title_fontsize=6); ax[1].tick_params(axis="x", rotation=0)
    ax[1].set_title("RMSE by PM2.5 level"); ax[1].set_ylabel("RMSE")
    t = e[e.group_type == "top5"].pivot(index="group", columns="label", values="RMSE")
    t.plot.bar(ax=ax[2], legend=True); ax[2].legend(fontsize=6, title="run", title_fontsize=6); ax[2].tick_params(axis="x", rotation=0)
    ax[2].set_title("RMSE on top-5% hours")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_timeshift_errors.png", dpi=200); plt.close()

# Fig 2: skill vs horizon
h = rd("t6_horizon_skill")
if h is not None:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for _, r in h.iterrows():
        hs = [c for c in h.columns if c.isdigit()]
        ax.plot([int(c) for c in hs], [r[c] for c in hs], marker="o", ls="-" if r.target == "absolute" else "--",
                label=f"{r.model}-{r.target[:3]}")
    ax.set_xlabel("horizon (h)"); ax.set_ylabel("skill vs persistence"); ax.legend(fontsize=5, ncol=3); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_horizon_skill.png", dpi=200); plt.close()

# Fig 3: protocol comparison. RMSE is NOT comparable across P0/P1/P2 (different test rows), so the figure shows skill against
# persistence on the same rows (pre-specified NARX_d0_o1, absolute target, t2b). Above 0 = better than persistence.
p = rd("t2b_protocol_skill")
if p is not None:
    p = p[p.model != "PERSIST"].set_index("model")[["P0_skill", "P1_skill", "P2_skill"]] * 100
    p.columns = ["P0 (10-fold CV)", "P1 (forward chaining)", "P2 (train 2010-13, test 2014)"]
    ax = p.plot.bar(figsize=(6, 3.4), width=0.8)
    ax.axhline(0, color="k", lw=1); ax.set_ylabel("skill vs persistence (%)"); ax.set_xlabel("")
    ax.set_title("Skill over persistence by protocol (NARX (0,1), absolute target)", fontsize=9)
    ax.legend(fontsize=6, loc="lower left"); ax.grid(axis="y", alpha=.3); plt.setp(ax.get_xticklabels(), rotation=0)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_protocols.png", dpi=200); plt.close()

# Fig 4: importance
i = rd("permutation_importance")
if i is not None:
    v = i[i.kind == "variable"].pivot(index="group", columns="label", values="delta_RMSE").fillna(0)
    # PM2.5 history is excluded: for the residual models, permuting it also scrambles the anchor y(t) that is added back to the
    # prediction, so that bar is not feature importance. Quote the PM2.5 values from permutation_importance.csv for absolute models only.
    v = v.drop(index="pm25", errors="ignore")
    ax = v.plot.barh(figsize=(6, 3.6)); ax.set_xlabel("increase in RMSE when permuted")
    ax.set_title("Permutation importance of the exogenous variables\n(PM2.5 history excluded)", fontsize=9); ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_importance.png", dpi=200); plt.close()
print("figures written to", OUT)
