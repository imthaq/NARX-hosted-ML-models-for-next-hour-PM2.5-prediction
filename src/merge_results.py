"""Merge shard CSVs (+ Phase 1 P0 reference rows, E0) into results/all_results.csv and verify test-row identity."""
import glob, os
import numpy as np, pandas as pd

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/shards/*.csv"))], ignore_index=True) \
    if glob.glob("results/shards/*.csv") else pd.DataFrame()
df = df.drop_duplicates("run_id")

# E0: Phase 1 results as the paper-protocol reference (no predictions saved in Phase 1)
p1 = pd.read_csv("results/phase1/fold_results.csv")
p1 = p1.rename(columns={"config": "setting"})
p1["run_id"] = ("P0__drop__h1__absolute__" + p1["model"] + "__" + p1["setting"] + "__s42__f" + p1["fold"].astype(str))
p1 = p1[~p1["run_id"].isin(df["run_id"] if len(df) else [])]
p1 = p1.assign(shard="phase1", protocol="P0", policy="drop", horizon=1, target="absolute", seed=42,
               test_hash=np.nan, pred_path=np.nan)
all_ = pd.concat([df, p1], ignore_index=True)

# row-identity check: one test_hash per (protocol, policy, horizon, fold) across ALL models/settings/targets/seeds
chk = all_.dropna(subset=["test_hash"]).groupby(["protocol", "policy", "horizon", "fold"])["test_hash"].nunique()
bad = chk[chk > 1]
assert bad.empty, f"TEST ROWS DIFFER within a protocol/policy/horizon/fold:\n{bad}"
all_.to_csv("results/all_results.csv", index=False)
print("rows:", len(all_)); print(all_.groupby(["protocol", "policy", "horizon", "target"]).size())
print("row-identity check passed")
