"""Feature engineering pipeline.

Creates all features from raw data: calendar, fundamentals, lags,
interactions, and weather-derived features.
"""

import logging

import holidays
import numpy as np
import pandas as pd

from power_forecast.config import PipelineConfig

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Builds the full feature matrix for modeling."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.tz = config.market.timezone
        self.german_holidays = holidays.Germany(years=range(2022, 2026))

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all features from the master dataset."""
        logger.info("Building features from %d rows", len(df))
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Calendar features
        df = self._add_calendar_features(df)

        # Fundamental features
        df = self._add_fundamental_features(df)

        # Lag features (IMPORTANT: only use past data)
        df = self._add_lag_features(df)

        # Interaction features
        df = self._add_interaction_features(df)

        # Weather-derived features
        df = self._add_weather_features(df)

        logger.info("Feature matrix: %d rows, %d columns", len(df), len(df.columns))
        return df

    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based cyclical and categorical features."""
        local_time = df["timestamp"].dt.tz_convert(self.tz)

        # Cyclical encoding (preserves continuity: hour 23 is close to hour 0)
        hour = local_time.dt.hour
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

        dow = local_time.dt.dayofweek
        df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

        month = local_time.dt.month
        df["month_sin"] = np.sin(2 * np.pi * month / 12)
        df["month_cos"] = np.cos(2 * np.pi * month / 12)

        # Binary features
        df["is_weekend"] = (dow >= 5).astype(int)

        # Holiday detection
        dates = local_time.dt.date
        df["is_holiday"] = dates.apply(lambda d: d in self.german_holidays).astype(int)

        # Bridge day: Friday after Thursday holiday, or Monday before Tuesday holiday
        df["is_bridge_day"] = self._detect_bridge_days(local_time)

        # Hour of day (for analysis, not for model — use sin/cos instead)
        df["hour_local"] = hour.values
        df["day_of_week"] = dow.values
        df["month"] = month.values
        df["week_of_year"] = local_time.dt.isocalendar().week.values

        return df

    def _add_fundamental_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add merit-order and fundamental driver features."""
        # Residual load = Total load - Wind - Solar (THE key driver)
        if all(c in df.columns for c in ["load_mw", "wind_mw", "solar_mw"]):
            df["residual_load_mw"] = df["load_mw"] - df["wind_mw"] - df["solar_mw"]

        # Renewable penetration ratios
        if "load_mw" in df.columns and "wind_mw" in df.columns:
            df["wind_penetration"] = df["wind_mw"] / df["load_mw"].clip(lower=1)
        if "load_mw" in df.columns and "solar_mw" in df.columns:
            df["solar_penetration"] = df["solar_mw"] / df["load_mw"].clip(lower=1)
        if "load_mw" in df.columns and "wind_mw" in df.columns and "solar_mw" in df.columns:
            df["renewable_penetration"] = (df["wind_mw"] + df["solar_mw"]) / df["load_mw"].clip(lower=1)

        # Use DA forecasts if available (these are known before auction)
        if "wind_forecast_mw" in df.columns:
            df["wind_forecast_penetration"] = df["wind_forecast_mw"] / df["load_mw"].clip(lower=1)
        if "solar_forecast_mw" in df.columns:
            df["solar_forecast_penetration"] = df["solar_forecast_mw"] / df["load_mw"].clip(lower=1)

        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lagged price and load features (no look-ahead bias)."""
        if "price_eur_mwh" not in df.columns:
            return df

        price = df["price_eur_mwh"]

        # Price lags
        df["price_lag_24h"] = price.shift(24)
        df["price_lag_48h"] = price.shift(48)
        df["price_lag_168h"] = price.shift(168)  # Same hour last week

        # Rolling statistics (past only)
        df["price_roll_24h_mean"] = price.shift(1).rolling(24, min_periods=12).mean()
        df["price_roll_24h_std"] = price.shift(1).rolling(24, min_periods=12).std()
        df["price_roll_168h_mean"] = price.shift(1).rolling(168, min_periods=48).mean()

        # Same-hour rolling average (last 7 days)
        df["price_same_hour_7d_mean"] = (
            price.shift(24) + price.shift(48) + price.shift(72) +
            price.shift(96) + price.shift(120) + price.shift(144) + price.shift(168)
        ) / 7

        # Load lags
        if "load_mw" in df.columns:
            df["load_lag_24h"] = df["load_mw"].shift(24)
            df["load_lag_168h"] = df["load_mw"].shift(168)

        # Wind/solar lags
        if "wind_mw" in df.columns:
            df["wind_lag_24h"] = df["wind_mw"].shift(24)
            df["wind_change_24h"] = df["wind_mw"].shift(1) - df["wind_mw"].shift(25)

        # Ramp features (change in load from previous hours)
        if "load_mw" in df.columns:
            df["load_ramp_1h"] = df["load_mw"].diff(1)
            df["load_ramp_3h"] = df["load_mw"].diff(3)

        if "wind_mw" in df.columns:
            df["wind_ramp_1h"] = df["wind_mw"].diff(1)

        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features that capture non-linear price drivers."""
        if "wind_mw" not in df.columns or "load_mw" not in df.columns:
            return df

        # Low wind + high load = price spike risk
        wind_q25 = df["wind_mw"].quantile(0.25)
        load_q75 = df["load_mw"].quantile(0.75)
        df["low_wind_high_load"] = (
            (df["wind_mw"] < wind_q25) & (df["load_mw"] > load_q75)
        ).astype(int)

        # Weekend + high solar = negative price risk
        if "solar_mw" in df.columns:
            solar_q75 = df["solar_mw"].quantile(0.75)
            df["weekend_high_solar"] = (
                (df["is_weekend"] == 1) & (df["solar_mw"] > solar_q75)
            ).astype(int)

        # Winter evening peak (high value hours)
        df["winter_evening_peak"] = (
            (df["month"].isin([11, 12, 1, 2])) & (df["hour_local"].isin([17, 18, 19, 20]))
        ).astype(int)

        # Wind ramp down event (sudden drop)
        if "wind_ramp_1h" in df.columns:
            df["wind_ramp_down_event"] = (df["wind_ramp_1h"] < -2000).astype(int)

        return df

    def _add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add weather-derived features."""
        if "temperature_2m" in df.columns:
            # Heating/cooling degree proxy
            # Below 15°C: heating demand increases
            # Above 25°C: cooling demand increases
            df["heating_demand_proxy"] = (15 - df["temperature_2m"]).clip(lower=0)
            df["cooling_demand_proxy"] = (df["temperature_2m"] - 25).clip(lower=0)

            # Temperature deviation from seasonal normal (rolling 30-day mean)
            seasonal_mean = df["temperature_2m"].shift(1).rolling(720, min_periods=168).mean()
            df["temp_deviation"] = df["temperature_2m"] - seasonal_mean

        return df

    def _detect_bridge_days(self, local_time: pd.Series) -> pd.Series:
        """Detect bridge days (between holiday and weekend)."""
        dates = local_time.dt.date
        dow = local_time.dt.dayofweek

        bridge = pd.Series(0, index=local_time.index)

        for i, (date, d) in enumerate(zip(dates, dow)):
            # Friday after Thursday holiday
            if d == 4:  # Friday
                prev_day = date - pd.Timedelta(days=1)
                if prev_day in self.german_holidays:
                    bridge.iloc[i] = 1
            # Monday before Tuesday holiday
            elif d == 0:  # Monday
                next_day = date + pd.Timedelta(days=1)
                if next_day in self.german_holidays:
                    bridge.iloc[i] = 1

        return bridge

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Return list of feature columns (excluding target and metadata)."""
        exclude = {"timestamp", "price_eur_mwh", "hour_local", "day_of_week", "month", "week_of_year"}
        numeric_types = [np.float64, np.int64, np.int32, np.float32]
        return [c for c in df.columns if c not in exclude and df[c].dtype in numeric_types]
