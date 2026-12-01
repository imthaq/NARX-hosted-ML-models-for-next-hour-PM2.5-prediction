"""Data loading and feature building for the NARX PM2.5 reproduction.

Paper: Moursi et al. (2021), Complex & Intelligent Systems 7:2923-2947.
"""
import numpy as np
import pandas as pd

DATA_PATH = "data/PRSA_data_2010.1.1-2014.12.31.csv"

AUTO_ORDER = 24      # past 24 hours of PM2.5 (p in the paper)
MAX_LAG = 47         # biggest history needed by the (delay 24, order 24) NARX setting
                     # (24 + 24 - 1 = 47). We start every setting at the same row so
                     # all models are tested on exactly the same samples.


def load_clean_data(path=DATA_PATH):
    """Read the CSV, keep the 3 columns used by the paper, drop rows with missing PM2.5."""
    df = pd.read_csv(path, na_values="NA")
    df = df[["pm2.5", "Iws", "Ir"]]          # PM2.5, cumulated wind speed, cumulated rain hours
    df = df.dropna(subset=["pm2.5"])          # paper: "records missing PM2.5 were removed"
    df = df.reset_index(drop=True)
    return df


def build_baseline(df, n_lags=24):
    """Non-NARX input: all 3 variables for the last 24 hours (72 columns).
    Target = PM2.5 of the next hour."""
    values = df[["pm2.5", "Iws", "Ir"]].values
    rows, targets = [], []
    for t in range(MAX_LAG, len(df) - 1):                 # t = "now", target is t + 1
        window = values[t - n_lags + 1: t + 1]            # hours t-23 ... t
        rows.append(window.ravel())
        targets.append(values[t + 1, 0])
    return np.array(rows), np.array(targets)


def build_narx(df, exog_delay, exog_order, auto_order=AUTO_ORDER):
    """NARX input, Eq. (1) of the paper:
       y(t+1) = f( y(t) ... y(t-p+1),  X(t-d) ... X(t-d-q+1) )
       p = auto_order, d = exog_delay, q = exog_order (same d and q for wind and rain).
    """
    y = df["pm2.5"].values
    wind = df["Iws"].values
    rain = df["Ir"].values
    rows, targets = [], []
    for t in range(MAX_LAG, len(df) - 1):
        past_y = y[t - auto_order + 1: t + 1]                                 # 24 values
        past_wind = wind[t - exog_delay - exog_order + 1: t - exog_delay + 1]  # q values
        past_rain = rain[t - exog_delay - exog_order + 1: t - exog_delay + 1]  # q values
        rows.append(np.concatenate([past_y, past_wind, past_rain]))
        targets.append(y[t + 1])
    return np.array(rows), np.array(targets)
