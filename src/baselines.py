"""Baselines live in models.py (PERSIST, SNAIVE, RIDGE) so every runner treats them like any other model.
persistence      y_hat(t+h) = y(t)
seasonal-naive   y_hat(t+h) = y(t+h-24)   (h <= 24)
ridge            standardised ridge on the same lag table
skill score      1 - RMSE_model / RMSE_persistence  (metrics.skill)"""
from models import Persistence, SeasonalNaive, BASELINES, get_model  # noqa: F401
