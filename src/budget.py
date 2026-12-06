"""Step 0 of the run plan: estimate compute from Phase 1 timings (results/phase1/fold_results.csv).
Prints single-core hours per block. Divide by cores (trees) or by your measured GPU speed-up (LSTM)."""
import pandas as pd
p = pd.read_csv("results/phase1/fold_results.csv")
t = p.groupby("model")["train_time_s"].mean()
print("Phase 1 mean train seconds per fit (1 core):\n", t.round(1).to_string(), "\n")
st = {"RF", "ET", "XGBRF", "LSTM"}
blocks = {  # fits per model: (settings incl. PV) x targets x folds ...
    "E2/E3 P2 (6 settings x 2 targets x 1)": 12, "E2/E3 P1 (6 x 2 x 5)": 60, "E5 extra seeds (stochastic only: 6 x 2 x 2)": 24,
    "E7 gap (NARX_d0_o1 x 2 targets x 2 policies)": 4, "E8 horizons (NARX_d0_o1 x 2 targets x 4 h)": 8,
    "E9 combined (PV x residual x 2 policies)": 2, "P0 new folds (5 settings, ~7 folds/slow model)": 35}
rows = []
for b, n in blocks.items():
    r = {"block": b}
    for m in t.index:
        k = 0 if (b.startswith("E5") and m not in st) else n
        r[m] = round(k * t[m] / 3600, 2)
    rows.append(r)
r = pd.DataFrame(rows); r.loc[len(r)] = ["TOTAL (core-hours)"] + [r[m].sum() for m in t.index]
print(r.to_string(index=False))
print("\nTotal single-core hours:", round(r.iloc[-1, 1:].sum(), 1), "| LSTM on GPU is typically 5-20x faster than 1 CPU core; measure on S3 first.")
