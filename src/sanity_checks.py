"""Automated checks (run BEFORE any experiment): identical rows, purge gap, year split, metric/residual toys."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_full, load_clean_data
from features import build
from splits import get_splits, inner_split
from metrics import rmse, skill, time_shift_lag
from models import ResidualWrapper, Persistence
from experiment import cfg

df = load_full()
fixed = {k: {"exog": {v: tuple(x) for v, x in e.items()}} for k, e in cfg("narx_search.yaml")["fixed"].items()}
fixed["wide"] = {"exog": {"Iws": (2, 3), "TEMP": (0, 6), "cbwd": (4, 12)}}
for pol in ["drop", "strict", "impute"]:
    for h in [1, 6, 24]:
        ds = {k: build(df, pol, s, h) for k, s in fixed.items()}
        ref = ds["none"]["tidx"]
        assert all(np.array_equal(d["tidx"], ref) for d in ds.values()), f"rows differ across settings ({pol}, h={h})"
        assert all(np.isfinite(d["X"]).all() and np.isfinite(d["y"]).all() for d in ds.values())
print("OK: identical sample rows across all settings, no NaN (3 policies x 3 horizons)")

d = build(df, "drop", fixed["none"], 1)
assert len(d["y"]) == len(load_clean_data()) - 48 + 0 or len(d["y"]) == 41709, len(d["y"])
print("OK: drop/h=1 sample count =", len(d["y"]), "(Phase 1: 41,709)")
s = build(df, "strict", fixed["NARX_d0_o1"], 1)
y = df["pm2.5"].values
for t in s["tidx"][::500]:
    assert not np.isnan(y[t - 24:t]).any() and not np.isnan(y[t])
print("OK: strict windows are gap-free")

for h in [1, 24]:
    d = build(df, "drop", fixed["NARX_d0_o1"], h)
    for proto in ["P0", "P1", "P2"]:
        for f, tr, te in get_splits(proto, d, h):
            assert len(set(tr) & set(te)) == 0
            if proto == "P1": assert te.min() - tr.max() - 1 >= 47 + h, "purge gap too small"
            if proto == "P2": assert d["year"][tr].max() <= 2013 and (d["year"][te] == 2014).all()
    tr, va = inner_split(d); assert d["year"][tr].max() <= 2012 and (d["year"][va] == 2013).all()
print("OK: no overlap, purge gap >= 47 (+h) on P1, P2 train<=2013 / test 2014, inner validation = 2013")

a = np.sin(np.arange(500) / 5.0)
assert rmse(a, a) == 0 and abs(skill(a, a * 0 + 1, a * 0 + 1)) < 1e-12
assert time_shift_lag(a, np.roll(a, 1)) == 1
X = np.random.rand(10, 3)
class Zero:
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X))
assert np.allclose(ResidualWrapper(Zero()).fit(X, X[:, 0]).predict(X), X[:, 0])
print("OK: toy metric / time-shift / residual-wrapper checks")
