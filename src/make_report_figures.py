"""Colourful, report-ready figures built from results/*.csv.
Run from the project root:  python src/make_report_figures.py
Output: results/figures_report/
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_clean_data

OUT = "results/figures_report"
os.makedirs(OUT, exist_ok=True)

MODELS = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]
CONFIGS = ["none", "NARX_d0_o1", "NARX_d0_o24", "NARX_d8_o1", "NARX_d24_o24"]
LABEL = {"none": "No NARX", "NARX_d0_o1": "NARX (0,1)", "NARX_d0_o24": "NARX (0,24)",
         "NARX_d8_o1": "NARX (8,1)", "NARX_d24_o24": "NARX (24,24)"}
COLORS = dict(zip(CONFIGS, ["#7f8c8d", "#e63946", "#f4a261", "#2a9d8f", "#6a4c93"]))

table = pd.read_csv("results/table_main_common_folds.csv")
folds = pd.read_csv("results/fold_results.csv")
pred = pd.read_csv("results/fold5_predictions.csv")


def value(model, config, column):
    return table[(table.model == model) & (table.config == config)][column].values[0]


# ---------- 1. Dataset overview ----------
df = load_clean_data()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(df["pm2.5"].values[:24 * 60], color="#e63946", lw=1)
ax[0].fill_between(range(24 * 60), df["pm2.5"].values[:24 * 60], color="#e63946", alpha=0.25)
ax[0].set_title("PM2.5 over the first 60 days (after cleaning)")
ax[0].set_xlabel("Hour index"); ax[0].set_ylabel("PM2.5 (µg/m³)")
ax[1].hist(df["pm2.5"], bins=60, color="#2a9d8f", edgecolor="white")
ax[1].set_title("Distribution of PM2.5 values")
ax[1].set_xlabel("PM2.5 (µg/m³)"); ax[1].set_ylabel("Number of hours")
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_dataset.png", dpi=170); plt.close()

# ---------- 2. Workflow diagram (two rows, no overlapping) ----------
steps = [
    ("1. Dataset", "UCI Beijing PM2.5\n43,824 hourly rows", "#cfe8ff"),
    ("2. Cleaning", "Remove rows with missing\nPM2.5 (41,757 remain)", "#d8f3dc"),
    ("3. Build inputs", "24 h of PM2.5, wind, rain\nplain table or NARX table", "#fff3bf"),
    ("4. Split", "10-fold cross-validation\n(no shuffling)", "#ffd8a8"),
    ("5. Train models", "LSTM, RF, ET, GB,\nXGB, XGBRF", "#e5dbff"),
    ("6. Evaluate", "RMSE, NRMSE, R², IA\nand training time", "#ffc9c9"),
]
centers = [(1.85, 3.5), (5.5, 3.5), (9.15, 3.5), (9.15, 1.1), (5.5, 1.1), (1.85, 1.1)]
fig, ax = plt.subplots(figsize=(11, 4.7))
ax.set_xlim(0, 11); ax.set_ylim(0.1, 4.7); ax.axis("off")
bw, bh = 3.2, 1.7
for (title, text, color), (cx, cy) in zip(steps, centers):
    ax.add_patch(FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=color, ec="#333333", lw=1.5))
    ax.text(cx, cy + 0.38, title, ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(cx, cy - 0.28, text, ha="center", va="center", fontsize=10.5, linespacing=1.4)
arrow = dict(arrowstyle="-|>", lw=2, color="#333333", mutation_scale=18)
ax.annotate("", xy=(3.9, 3.5), xytext=(3.5, 3.5), arrowprops=arrow)
ax.annotate("", xy=(7.55, 3.5), xytext=(7.15, 3.5), arrowprops=arrow)
ax.annotate("", xy=(9.15, 1.99), xytext=(9.15, 2.61), arrowprops=arrow)
ax.annotate("", xy=(7.15, 1.1), xytext=(7.55, 1.1), arrowprops=arrow)
ax.annotate("", xy=(3.5, 1.1), xytext=(3.9, 1.1), arrowprops=arrow)
plt.savefig(f"{OUT}/fig_workflow.png", dpi=170, bbox_inches="tight"); plt.close()


# ---------- 3 and 4. Grouped bars (RMSE, IA) and 5. heat map ----------
def grouped_bars(column, ylabel, filename, ylim, decimals):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    width = 0.16
    for j, config in enumerate(CONFIGS):
        vals = [value(m, config, column) for m in MODELS]
        pos = np.arange(len(MODELS)) + (j - 2) * width
        bars = ax.bar(pos, vals, width, label=LABEL[config], color=COLORS[config], edgecolor="white")
    ax.set_xticks(np.arange(len(MODELS))); ax.set_xticklabels(MODELS, fontsize=12)
    ax.set_ylabel(ylabel); ax.set_ylim(*ylim); ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    plt.tight_layout(); plt.savefig(f"{OUT}/{filename}", dpi=170); plt.close()


grouped_bars("RMSE", "RMSE (µg/m³), lower is better", "fig_bar_RMSE.png", (20.5, 24.0), 2)
grouped_bars("IA", "Index of agreement, higher is better", "fig_bar_IA.png", (0.979, 0.9838), 4)

matrix = np.array([[value(m, c, "RMSE") for c in CONFIGS] for m in MODELS])
fig, ax = plt.subplots(figsize=(8.5, 4.6))
im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(CONFIGS))); ax.set_xticklabels([LABEL[c] for c in CONFIGS], fontsize=10)
ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(MODELS, fontsize=11)
for i in range(len(MODELS)):
    for j in range(len(CONFIGS)):
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=11, color="black")
cb = plt.colorbar(im, ax=ax); cb.set_label("RMSE (µg/m³)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_heatmap_RMSE.png", dpi=170); plt.close()

# ---------- 6. Training time (log scale) ----------
fig, ax = plt.subplots(figsize=(11, 4.4))
width = 0.16
for j, config in enumerate(CONFIGS):
    vals = [value(m, config, "train_time_s") for m in MODELS]
    ax.bar(np.arange(len(MODELS)) + (j - 2) * width, vals, width, label=LABEL[config], color=COLORS[config], edgecolor="white")
ax.set_yscale("log"); ax.set_ylabel("Training time per fold (s), log scale")
ax.set_xticks(np.arange(len(MODELS))); ax.set_xticklabels(MODELS, fontsize=12)
ax.grid(axis="y", alpha=0.3, which="both")
ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_bar_train_time_s.png", dpi=170); plt.close()

# ---------- 7. LSTM NARX(8,1): RMSE of each of the 10 folds ----------
lstm = folds[(folds.model == "LSTM") & (folds.config == "NARX_d8_o1")].sort_values("fold")
colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(lstm)))
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.bar(lstm["fold"] + 1, lstm["RMSE"], color=colors, edgecolor="white")
for x, y in zip(lstm["fold"] + 1, lstm["RMSE"]):
    ax.text(x, y + 0.3, f"{y:.1f}", ha="center", fontsize=10)
ax.axhline(lstm["RMSE"].mean(), color="#e63946", ls="--", lw=2, label=f"Our mean = {lstm['RMSE'].mean():.2f}")
ax.axhline(23.6456, color="#1d3557", ls=":", lw=2.5, label="Paper = 23.6456")
ax.set_xticks(range(1, 11)); ax.set_xlabel("Fold"); ax.set_ylabel("RMSE (µg/m³)")
ax.set_ylim(0, 33); ax.grid(axis="y", alpha=0.3); ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_lstm_per_fold.png", dpi=170); plt.close()

# ---------- 8. 48 hours, real vs predicted (fold 5) ----------
line_colors = dict(zip(CONFIGS, ["#7f8c8d", "#e63946", "#f4a261", "#2a9d8f", "#6a4c93"]))
fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), sharex=True)
for ax, model in zip(axes.ravel(), MODELS):
    sub = pred[pred.model == model]
    actual = sub[sub.config == "none"].sort_values("step")
    ax.plot(actual["step"], actual["actual"], color="black", lw=2.5, label="Real")
    for config in CONFIGS:
        s = sub[sub.config == config].sort_values("step")
        ax.plot(s["step"], s["predicted"], lw=1.4, color=line_colors[config], label=LABEL[config])
    ax.set_title(model, fontsize=13, fontweight="bold"); ax.set_ylabel("PM2.5 (µg/m³)"); ax.grid(alpha=0.3)
axes[2, 0].set_xlabel("Hour (first 48 hours of fold 5)"); axes[2, 1].set_xlabel("Hour (first 48 hours of fold 5)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=6, loc="upper center", fontsize=10, frameon=False)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(f"{OUT}/fig_real_vs_pred_48h.png", dpi=170); plt.close()

# ---------- 9. Paper versus our results (10-fold RMSE) ----------
ten = pd.read_csv("results/table_10fold_models.csv")
best_xgb = ten[ten.model == "XGB"]["RMSE"].min()
best_xgbrf = ten[ten.model == "XGBRF"]["RMSE"].min()
names = ["Paper:\nNARX/LSTM (8,1)", "Ours:\nNARX/LSTM (8,1)", "APNet\n(from paper)", "Ours:\nbest XGBRF", "Ours:\nbest XGB"]
vals = [23.6456, float(ten[(ten.model == "LSTM")]["RMSE"].iloc[0]), 24.22874, best_xgbrf, best_xgb]
cols = ["#1d3557", "#e63946", "#8d99ae", "#2a9d8f", "#f4a261"]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.bar(names, vals, color=cols, edgecolor="white", width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.05, f"{v:.3f}", ha="center", fontsize=11)
ax.set_ylim(22.5, 25.7); ax.set_ylabel("RMSE (µg/m³), 10-fold average")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_paper_vs_ours.png", dpi=170); plt.close()
print("figures written to", OUT)
