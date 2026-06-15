"""Baseline forecasting models.

Provides simple reference models that any improved model should beat.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SeasonalNaive:
    """Forecast = same hour, same weekday, last week."""

    def __init__(self):
        self.name = "seasonal_naive"

    def predict(self, df: pd.DataFrame, train_end_idx: int, horizon: int = 168) -> np.ndarray:
        """Predict using last-week-same-hour values."""
        predictions = []
        for i in range(horizon):
            target_idx = train_end_idx + i
            # Look back 168 hours (one week)
            lookback_idx = target_idx - 168
            if lookback_idx >= 0 and lookback_idx < len(df):
                predictions.append(df["price_eur_mwh"].iloc[lookback_idx])
            else:
                # Fall back to 2-week lookback
                lookback_idx = target_idx - 336
                if lookback_idx >= 0:
                    predictions.append(df["price_eur_mwh"].iloc[lookback_idx])
                else:
                    predictions.append(df["price_eur_mwh"].iloc[:train_end_idx].mean())
        return np.array(predictions)


class DayOfWeekHourMean:
    """Forecast = historical mean for same (day-of-week, hour) combination."""

    def __init__(self):
        self.name = "dow_hour_mean"
        self.lookup = None

    def fit(self, df: pd.DataFrame):
        """Compute mean price for each (day_of_week, hour_local) pair."""
        self.lookup = df.groupby(["day_of_week", "hour_local"])["price_eur_mwh"].mean()
        return self

    def predict(self, df: pd.DataFrame, train_end_idx: int, horizon: int = 168) -> np.ndarray:
        """Predict using day-of-week and hour means."""
        predictions = []
        for i in range(horizon):
            target_idx = train_end_idx + i
            if target_idx < len(df):
                dow = df["day_of_week"].iloc[target_idx]
                hour = df["hour_local"].iloc[target_idx]
                if (dow, hour) in self.lookup.index:
                    predictions.append(self.lookup.loc[(dow, hour)])
                else:
                    predictions.append(self.lookup.mean())
            else:
                predictions.append(self.lookup.mean())
        return np.array(predictions)


class LastWeekSameDay:
    """Forecast = prices from same day last week (24-hour block)."""

    def __init__(self):
        self.name = "last_week_same_day"

    def predict(self, df: pd.DataFrame, train_end_idx: int, horizon: int = 168) -> np.ndarray:
        """Predict entire horizon using last week's same-day prices."""
        predictions = []
        for i in range(horizon):
            target_idx = train_end_idx + i
            lookback_idx = target_idx - 168
            if lookback_idx >= 0:
                predictions.append(df["price_eur_mwh"].iloc[lookback_idx])
            else:
                predictions.append(df["price_eur_mwh"].iloc[:train_end_idx].mean())
        return np.array(predictions)
