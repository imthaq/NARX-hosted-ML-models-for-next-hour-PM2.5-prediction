"""Phase 1 metrics (paper Eqs. 10-13) + MAE, skill score, time-shift lag."""
import numpy as np


def rmse(a, p): return float(np.sqrt(np.mean((p - a) ** 2)))
def mae(a, p): return float(np.mean(np.abs(p - a)))
def nrmse(a, p): return rmse(a, p) / float(a.max() - a.min())
def r2(a, p): return float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2))


def index_of_agreement(a, p):
    m = a.mean()
    return float(1 - np.sum((p - a) ** 2) / np.sum((np.abs(p - m) + np.abs(a - m)) ** 2))


def skill(a, p, p_persist):
    """1 - RMSE_model / RMSE_persistence (0 = no better than persistence)."""
    return 1 - rmse(a, p) / rmse(a, p_persist)


def time_shift_lag(actual, pred, max_lag=6):
    """Lag k maximising corr(actual[t], pred[t+k]). k=1 means the prediction trails the truth by one hour."""
    best, best_c = 0, -2.0
    for k in range(-max_lag, max_lag + 1):
        a, b = (actual[:len(actual) - k], pred[k:]) if k >= 0 else (actual[-k:], pred[:len(pred) + k])
        c = np.corrcoef(a, b)[0, 1]
        if c > best_c:
            best, best_c = k, c
    return best


def all_metrics(a, p, p_persist=None):
    out = {"RMSE": rmse(a, p), "NRMSE": nrmse(a, p), "MAE": mae(a, p), "R2": r2(a, p),
           "IA": index_of_agreement(a, p), "shift_lag": time_shift_lag(a, p)}
    if p_persist is not None:
        out["skill"] = skill(a, p, p_persist)
    return out
