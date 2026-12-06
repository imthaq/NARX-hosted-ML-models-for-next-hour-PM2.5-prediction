"""Data loading. load_clean_data = Phase 1 (drop rows); load_full = full 43,824-hour timeline."""
import numpy as np, pandas as pd
DATA_PATH = "data/PRSA_data_2010.1.1-2014.12.31.csv"
MAX_LAG = 47     # (d=24, q=24) needs 47 hours of history; every setting starts at the same row


def load_clean_data(path=DATA_PATH):
    df = pd.read_csv(path, na_values="NA")[["pm2.5", "Iws", "Ir"]]
    return df.dropna(subset=["pm2.5"]).reset_index(drop=True)


def load_full(path=DATA_PATH):
    df = pd.read_csv(path, na_values="NA")
    assert len(df) == 43824 and df["pm2.5"].count() == 41757, "dataset mismatch (Table 2 of the paper)"
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("time").reset_index(drop=True)
    assert (df["time"].diff().dropna() == pd.Timedelta(hours=1)).all(), "timeline has holes"
    for v in ["NE", "NW", "SE", "cv"]:
        df[f"cbwd_{v}"] = (df["cbwd"] == v).astype(float)
    return df
