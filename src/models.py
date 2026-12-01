"""The six machine-learning models hosted by NARX in the paper.
All models except LSTM use library defaults, like the paper says."""
import numpy as np
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBRFRegressor

SEED = 42
MODEL_NAMES = ["LSTM", "RF", "ET", "GB", "XGB", "XGBRF"]


class LSTMRegressor:
    """LSTM with scaling, as described in the paper:
    128-node LSTM layer -> 50-node hidden layer -> 1 output node,
    ReLU, Adam, MAE loss, batch size 72, 25 epochs.
    Inputs and target are standardised using the TRAINING data only (no leakage)
    and the predictions are inverse-scaled back to ug/m3."""

    def __init__(self, epochs=25, batch_size=72):
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(SEED)
        self.x_scaler = StandardScaler().fit(X)
        self.y_scaler = StandardScaler().fit(y.reshape(-1, 1))
        Xs = self.x_scaler.transform(X).reshape(len(X), 1, X.shape[1])   # (samples, 1 step, features)
        ys = self.y_scaler.transform(y.reshape(-1, 1)).ravel()
        self.model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(1, X.shape[1])),
            tf.keras.layers.LSTM(128, activation="relu"),
            tf.keras.layers.Dense(50, activation="relu"),
            tf.keras.layers.Dense(1),
        ])
        self.model.compile(optimizer="adam", loss="mae")
        self.model.fit(Xs, ys, epochs=self.epochs, batch_size=self.batch_size,
                       shuffle=False, verbose=0)
        return self

    def predict(self, X):
        Xs = self.x_scaler.transform(X).reshape(len(X), 1, X.shape[1])
        ys = self.model.predict(Xs, verbose=0, batch_size=1024)
        return self.y_scaler.inverse_transform(ys).ravel()


def get_model(name):
    if name == "LSTM":
        return LSTMRegressor()
    if name == "RF":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1)
    if name == "ET":
        return ExtraTreesRegressor(random_state=SEED, n_jobs=-1)
    if name == "GB":
        return GradientBoostingRegressor(random_state=SEED)
    if name == "XGB":
        return XGBRegressor(random_state=SEED, n_jobs=-1)
    if name == "XGBRF":
        return XGBRFRegressor(random_state=SEED, n_jobs=-1)
    raise ValueError(name)
