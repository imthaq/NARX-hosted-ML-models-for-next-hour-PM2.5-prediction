"""Vectorised lag / NARX builder with per-variable (d, q), extra variables, gap policies and horizons.

Setting = {"exog": {var: (d, q)}}  ->  y(t+h) = f(y(t..t-23), X_v(t-d_v ... t-d_v-q_v+1) for each v)  (generalised Eq. 1).
Policies: drop (paper: remove rows with missing PM2.5, windows may span gaps), strict (full timeline, keep only
windows whose 24 PM2.5 hours exist), impute (forward fill + missingness indicators; target must be observed).
Column 0 of X is always y(t); lag k of PM2.5 is column k (used by the baselines and the residual wrapper).
"""
import numpy as np, pandas as pd
from data_utils import MAX_LAG

P = 24
EXOG_VARS = {"Iws": ["Iws"], "Ir": ["Ir"], "TEMP": ["TEMP"], "PRES": ["PRES"], "DEWP": ["DEWP"], "Is": ["Is"],
             "cbwd": ["cbwd_NE", "cbwd_NW", "cbwd_SE", "cbwd_cv"]}


def build(df, policy, setting, horizon=1):
    if policy == "drop":
        d_ = df[df["pm2.5"].notna()].reset_index()
        orig = d_["index"].values
    else:
        d_, orig = df, np.arange(len(df))
    n = len(d_)
    y = d_["pm2.5"].values.astype(float)
    yf = pd.Series(y).ffill().fillna(0).values if policy == "impute" else y   # causal fill only
    t = np.arange(MAX_LAG, n - horizon)
    target = y[t + horizon]
    keep = np.isfinite(target)
    lag_ix = t[:, None] - np.arange(P)[None, :]
    cols, names = [yf[lag_ix]], [f"pm25_lag{k}" for k in range(P)]
    for var, (d, q) in setting["exog"].items():
        if q <= 0:
            continue
        for col in EXOG_VARS[var]:
            a = d_[col].values.astype(float)
            cols.append(a[t[:, None] - np.arange(d, d + q)[None, :]])
            names += [f"{col}_lag{k}" for k in range(d, d + q)]
    if policy == "impute":
        miss = np.isnan(y).astype(float)
        cols += [miss[lag_ix].sum(1, keepdims=True), miss[t][:, None]]
        names += ["miss_count", "miss_last"]
    X = np.hstack(cols)
    if policy == "strict":
        keep &= ~np.isnan(y[lag_ix]).any(1)
    keep &= np.isfinite(X).all(1)
    tt = t + horizon
    return {"X": X[keep], "y": target[keep], "tidx": orig[tt][keep], "year": d_["year"].values[tt][keep],
            "month": d_["month"].values[tt][keep], "names": names, "policy": policy, "horizon": horizon}
