"""Protocols P0 (paper 10-fold, unshuffled), P1 (forward chaining + purge gap), P2 (train <=2013, test 2014)."""
import numpy as np
from sklearn.model_selection import KFold, TimeSeriesSplit
from data_utils import MAX_LAG


def get_splits(protocol, data, horizon=1):
    n = len(data["y"])
    if protocol == "P0":
        return [(f, a, b) for f, (a, b) in enumerate(KFold(10, shuffle=False).split(np.arange(n)))]
    if protocol == "P1":
        gap = MAX_LAG + horizon          # >= 47 rows (longest lag window) plus the horizon
        return [(f, a, b) for f, (a, b) in enumerate(TimeSeriesSplit(5, gap=gap).split(np.arange(n)))]
    if protocol == "P2":
        yr = data["year"]
        return [(0, np.where(yr <= 2013)[0], np.where(yr == 2014)[0])]
    raise ValueError(protocol)


def inner_split(data):
    """Tuning / search only: train targets <=2012, validate on 2013. The 2014 test year is never touched."""
    yr = data["year"]
    return np.where(yr <= 2012)[0], np.where(yr == 2013)[0]
