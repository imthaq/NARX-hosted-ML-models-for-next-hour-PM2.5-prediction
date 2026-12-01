"""Turn results/fold_results.csv into the tables and figures used in the report.

Run from the project root:  python src/make_assets.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_clean_data

MODEL_ORDER = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]
CONFIG_ORDER = ["none", "NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]
SHORT = {"none": "no NARX", "NARX_d0_o1": "(d0,o1)", "NARX_d0_o24": "(d0,o24)",
         "NARX_d8_o1": "(d8,o1)", "NARX_d24_o24": "(d24,o24)"}
COMMON_FOLDS = [1, 4, 7]       # folds that every model was run on
os.makedirs("results/figures", exist_ok=True)

res = pd.read_csv("results/fold_results.csv")
metrics = ["RMSE", "NRMSE", "R2", "IA", "train_time_s"]

# ---------- Table A: all 30 model/config pairs on the SAME folds ----------
common = res[res["fold"].isin(COMMON_FOLDS)]
main = common.groupby(["model", "config"])[metrics].mean().reset_index()
main["model"] = pd.Categorical(main["model"], MODEL_ORDER, ordered=True)
main["config"] = pd.Categorical(main["config"], CONFIG_ORDER, ordered=True)
main = main.sort_values(["model", "config"]).reset_index(drop=True)
main.to_csv("results/table_main_common_folds.csv", index=False)

# standard deviation over folds (shows how stable the numbers are)
spread = common.groupby(["model", "config"])[["RMSE", "R2", "IA"]].std().reset_index()
spread.to_csv("results/table_main_std_over_folds.csv", index=False)

# ---------- Table B: 10-fold results for the models that ran all 10 folds ----------
folds_per = res.groupby(["model", "config"])["fold"].nunique().reset_index(name="n_folds")
full = folds_per[folds_per["n_folds"] == 10][["model", "config"]]
tenfold = res.merge(full, on=["model", "config"]).groupby(["model", "config"])[metrics].mean().reset_index()
tenfold.to_csv("results/table_10fold_models.csv", index=False)

# ---------- Figure 1: dataset overview ----------
df = load_clean_data()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(df["pm2.5"].values[:24 * 60], lw=0.8)
ax[0].set_title("PM2.5 (first 60 days after cleaning)")
ax[0].set_xlabel("hour index"); ax[0].set_ylabel("PM2.5 (ug/m3)")
ax[1].hist(df["pm2.5"], bins=60)
ax[1].set_title("PM2.5 distribution"); ax[1].set_xlabel("PM2.5 (ug/m3)"); ax[1].set_ylabel("count")
plt.tight_layout(); plt.savefig("results/figures/fig_dataset.png", dpi=150); plt.close()

# ---------- Figure 2: workflow diagram ----------
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off")
steps = ["UCI Beijing\nPM2.5 CSV", "Remove rows with\nmissing PM2.5", "Build inputs:\n24 h PM2.5 + wind + rain\n(plain or NARX)",
         "10-fold KFold\n(no shuffle)", "Train model\n(LSTM, RF, ET, GB,\nXGB, XGBRF)", "Metrics:\nRMSE, NRMSE,\nR2, IA, time"]
for i, text in enumerate(steps):
    x = i * 1.0
    ax.text(x, 0.5, text, ha="center", va="center", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.5", fc="#e8f0fe", ec="#4a6fa5"))
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 0.68, 0.5), xytext=(x + 0.32, 0.5), arrowprops=dict(arrowstyle="->"))
ax.set_xlim(-0.5, len(steps) - 0.5); ax.set_ylim(0, 1)
plt.savefig("results/figures/fig_workflow.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- Figures 3-7: bar charts, like Figs. 19-23 of the paper ----------
labels = {"RMSE": "RMSE (ug/m3), lower is better", "NRMSE": "NRMSE, lower is better",
          "R2": "R2, higher is better", "IA": "Index of agreement, higher is better",
          "train_time_s": "Training time per fold (s), lower is better"}
colors = dict(zip(CONFIG_ORDER, ["#999999", "#4c72b0", "#55a868", "#c44e52", "#8172b2"]))
for metric in metrics:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    width = 0.16
    for j, config in enumerate(CONFIG_ORDER):
        vals = [main[(main.model == m) & (main.config == config)][metric].values[0] for m in MODEL_ORDER]
        ax.bar(np.arange(len(MODEL_ORDER)) + (j - 2) * width, vals, width, label=SHORT[config], color=colors[config])
    ax.set_xticks(np.arange(len(MODEL_ORDER))); ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylabel(labels[metric]); ax.legend(ncol=5, fontsize=8)
    if metric == "R2": ax.set_ylim(main["R2"].min() - 0.01, main["R2"].max() + 0.005)
    if metric == "IA": ax.set_ylim(main["IA"].min() - 0.003, main["IA"].max() + 0.002)
    if metric == "RMSE": ax.set_ylim(main["RMSE"].min() - 2, main["RMSE"].max() + 1)
    if metric == "NRMSE": ax.set_ylim(main["NRMSE"].min() - 0.003, main["NRMSE"].max() + 0.001)
    plt.tight_layout(); plt.savefig(f"results/figures/fig_bar_{metric}.png", dpi=150); plt.close()

# ---------- Figure 8: 48-hour real vs predicted (fifth fold), like Figs. 7-12 ----------
pred = pd.read_csv("results/fold5_predictions.csv")
fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
for ax, model in zip(axes.ravel(), MODEL_ORDER):
    sub = pred[pred.model == model]
    if sub.empty:
        ax.set_title(f"{model} (not run)"); continue
    actual = sub[sub.config == "none"].sort_values("step")
    ax.plot(actual["step"], actual["actual"], "k-", lw=2, label="Real")
    for config in CONFIG_ORDER:
        s = sub[sub.config == config].sort_values("step")
        if not s.empty:
            ax.plot(s["step"], s["predicted"], lw=1, label=SHORT[config], color=colors[config])
    ax.set_title(model); ax.set_ylabel("PM2.5 (ug/m3)")
axes[-1, 0].set_xlabel("hour (48 steps of fold 5)"); axes[-1, 1].set_xlabel("hour (48 steps of fold 5)")
axes[0, 0].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig("results/figures/fig_real_vs_pred_48h.png", dpi=150); plt.close()

# ---------- Automatic check of the paper's main claims ----------
def get(model, config, metric):
    return main[(main.model == model) & (main.config == config)][metric].values[0]

lines = []
best = main.loc[main["RMSE"].idxmin()]
lines.append(f"Lowest RMSE overall: {best['model']} / {best['config']} = {best['RMSE']:.3f}")
best_r2 = main.loc[main["R2"].idxmax()]
lines.append(f"Highest R2 overall: {best_r2['model']} / {best_r2['config']} = {best_r2['R2']:.4f}")
best_ia = main.loc[main["IA"].idxmax()]
lines.append(f"Highest IA overall: {best_ia['model']} / {best_ia['config']} = {best_ia['IA']:.4f}")
worst = main.loc[main["RMSE"].idxmax()]
lines.append(f"Highest RMSE overall: {worst['model']} / {worst['config']} = {worst['RMSE']:.3f}")
fast = main.loc[main["train_time_s"].idxmin()]
lines.append(f"Fastest training: {fast['model']} / {fast['config']} = {fast['train_time_s']:.2f}s")
for m in MODEL_ORDER:
    sub = main[main.model == m]
    b = sub.loc[sub["RMSE"].idxmin()]
    lines.append(f"Best config for {m}: {b['config']} (RMSE {b['RMSE']:.3f}); no-NARX RMSE {get(m,'none','RMSE'):.3f}")
lines.append(f"XGBRF vs XGB RMSE (no NARX): {get('XGBRF','none','RMSE'):.3f} vs {get('XGB','none','RMSE'):.3f}")
open("results/summary_checks.txt", "w").write("\n".join(lines))
print("\n".join(lines))
