"""Six paper models (Phase 1) + baselines (persistence, seasonal-naive, ridge) + residual-target wrapper."""
import os, yaml
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBRFRegressor

_CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "models.yaml")))
PAPER_MODELS = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]
BASELINES = ["PERSIST", "SNAIVE", "RIDGE"]


class LSTMRegressor:
    """128 LSTM -> 50 Dense -> 1, ReLU, Adam, MAE, batch 72, 25 epochs; scalers fitted on the training part only."""
    def __init__(self, seed=42):
        self.seed, self.c = seed, _CFG["lstm"]

    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        self.xs = StandardScaler().fit(X)
        self.ys = StandardScaler().fit(y.reshape(-1, 1))      # for the residual target this is fitted on delta
        Xs = self.xs.transform(X).reshape(len(X), 1, X.shape[1])
        ys = self.ys.transform(y.reshape(-1, 1)).ravel()
        self.model = tf.keras.Sequential([tf.keras.layers.Input(shape=(1, X.shape[1])),
                                          tf.keras.layers.LSTM(self.c["units"], activation=self.c["activation"]),
                                          tf.keras.layers.Dense(self.c["dense"], activation=self.c["activation"]),
                                          tf.keras.layers.Dense(1)])
        self.model.compile(optimizer=self.c["optimizer"], loss=self.c["loss"])
        self.model.fit(Xs, ys, epochs=self.c["epochs"], batch_size=self.c["batch_size"], shuffle=False, verbose=0)
        return self

    def predict(self, X):
        Xs = self.xs.transform(X).reshape(len(X), 1, X.shape[1])
        return self.ys.inverse_transform(self.model.predict(Xs, verbose=0, batch_size=1024)).ravel()


class LSTMClipRegressor(LSTMRegressor):
    """DIAGNOSTIC ONLY (name LSTMC). Identical to LSTMRegressor except that standardised inputs are clipped to
    [-clip, +clip]. Used to test whether the LSTM's failure on the per-variable (PV) absolute setting comes from
    out-of-range test-year features being extrapolated by an unbounded ReLU network. The main LSTM is NOT changed,
    so all reported LSTM results stay comparable."""
    clip = 5.0

    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        self.xs = StandardScaler().fit(X)
        self.ys = StandardScaler().fit(y.reshape(-1, 1))
        Xs = np.clip(self.xs.transform(X), -self.clip, self.clip).reshape(len(X), 1, X.shape[1])
        ys = self.ys.transform(y.reshape(-1, 1)).ravel()
        self.model = tf.keras.Sequential([tf.keras.layers.Input(shape=(1, X.shape[1])),
                                          tf.keras.layers.LSTM(self.c["units"], activation=self.c["activation"]),
                                          tf.keras.layers.Dense(self.c["dense"], activation=self.c["activation"]),
                                          tf.keras.layers.Dense(1)])
        self.model.compile(optimizer=self.c["optimizer"], loss=self.c["loss"])
        self.model.fit(Xs, ys, epochs=self.c["epochs"], batch_size=self.c["batch_size"], shuffle=False, verbose=0)
        return self

    def predict(self, X):
        Xs = np.clip(self.xs.transform(X), -self.clip, self.clip).reshape(len(X), 1, X.shape[1])
        return self.ys.inverse_transform(self.model.predict(Xs, verbose=0, batch_size=1024)).ravel()


class Persistence:               # y(t+h) = y(t)  (column 0 of X)
    def fit(self, X, y): return self
    def predict(self, X): return X[:, 0].copy()


class SeasonalNaive:             # y(t+h) = y(t+h-24) = PM2.5 lag (24-h)  (h=1 -> y(t-23))
    def __init__(self, horizon): self.k = 24 - horizon
    def fit(self, X, y): return self
    def predict(self, X): return X[:, self.k].copy()


class ResidualWrapper:
    """Train on delta = y(t+h) - y(t); predict y(t) + f(x). y(t) is column 0 of X."""
    def __init__(self, model): self.m = model
    def fit(self, X, y):
        self.m.fit(X, y - X[:, 0]); return self
    def predict(self, X): return X[:, 0] + self.m.predict(X)


def get_model(name, seed=42, horizon=1, n_jobs=-1):
    if name == "LSTM": return LSTMRegressor(seed)
    if name == "LSTMC": return LSTMClipRegressor(seed)       # diagnostic variant, see class docstring
    if name == "RF": return RandomForestRegressor(random_state=seed, n_jobs=n_jobs)
    if name == "ET": return ExtraTreesRegressor(random_state=seed, n_jobs=n_jobs)
    if name == "GB": return GradientBoostingRegressor(random_state=seed)
    if name == "XGB": return XGBRegressor(random_state=seed, n_jobs=n_jobs)
    if name == "XGBRF": return XGBRFRegressor(random_state=seed, n_jobs=n_jobs)
    if name == "PERSIST": return Persistence()
    if name == "SNAIVE": return SeasonalNaive(horizon)
    if name == "RIDGE": return make_pipeline(StandardScaler(), Ridge(alpha=_CFG["ridge"]["alpha"]))
    raise ValueError(name)
