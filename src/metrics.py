"""The four error/agreement metrics used in the paper (Eqs. 10-13)."""
import numpy as np


def rmse(actual, pred):
    return np.sqrt(np.mean((pred - actual) ** 2))


def nrmse(actual, pred):
    return rmse(actual, pred) / (actual.max() - actual.min())


def r2(actual, pred):
    ss_res = np.sum((actual - pred) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return 1 - ss_res / ss_tot


def index_of_agreement(actual, pred):
    """Willmott's index of agreement (0 to 1, higher is better)."""
    a_mean = actual.mean()
    top = np.sum((pred - actual) ** 2)
    bottom = np.sum((np.abs(pred - a_mean) + np.abs(actual - a_mean)) ** 2)
    return 1 - top / bottom


def all_metrics(actual, pred):
    return {
        "RMSE": rmse(actual, pred),
        "NRMSE": nrmse(actual, pred),
        "R2": r2(actual, pred),
        "IA": index_of_agreement(actual, pred),
    }
