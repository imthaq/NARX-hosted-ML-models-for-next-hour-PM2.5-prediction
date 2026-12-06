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

# skill vs persistence for rows that lack it (Phase 1 reference rows have no persistence column): same test rows by construction,
# so skill = 1 - RMSE / RMSE_persistence of the same (protocol, policy, horizon, fold, seed-independent) block.
key = ["protocol", "policy", "horizon", "fold"]
pers = all_[all_.model == "PERSIST"].groupby(key)["RMSE"].mean().rename("RMSE_persist").reset_index()
all_ = all_.merge(pers, on=key, how="left")
if "skill" not in all_.columns: all_["skill"] = np.nan
miss = all_["skill"].isna() & all_["RMSE_persist"].notna()
all_.loc[miss, "skill"] = 1 - all_.loc[miss, "RMSE"] / all_.loc[miss, "RMSE_persist"]
all_ = all_.drop(columns="RMSE_persist")

# hardware the shard ran on (results/hardware_log.csv, filled by hand); training times are only comparable within one device
if os.path.exists("results/hardware_log.csv"):
    hw = pd.read_csv("results/hardware_log.csv").set_index("shard")["device"].to_dict()
    all_["device"] = all_["shard"].astype(str).str.split("_").str[0].map(hw).fillna("unknown")

# row-identity check: one test_hash per (protocol, policy, horizon, fold) across ALL models/settings/targets/seeds
chk = all_.dropna(subset=["test_hash"]).groupby(["protocol", "policy", "horizon", "fold"])["test_hash"].nunique()
bad = chk[chk > 1]
assert bad.empty, f"TEST ROWS DIFFER within a protocol/policy/horizon/fold:\n{bad}"
all_.to_csv("results/all_results.csv", index=False)
print("rows:", len(all_)); print(all_.groupby(["protocol", "policy", "horizon", "target"]).size())
print("row-identity check passed")
