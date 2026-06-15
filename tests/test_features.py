"""Tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest


def make_sample_data(n_hours: int = 168) -> pd.DataFrame:
    """Create sample dataset for testing."""
    timestamps = pd.date_range("2024-01-01", periods=n_hours, freq="h", tz="UTC")
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "timestamp": timestamps,
        "price_eur_mwh": 50 + 20 * np.sin(np.arange(n_hours) * 2 * np.pi / 24) + rng.normal(0, 5, n_hours),
        "load_mw": 50000 + 10000 * np.sin(np.arange(n_hours) * 2 * np.pi / 24) + rng.normal(0, 2000, n_hours),
        "wind_mw": 15000 + rng.normal(0, 5000, n_hours),
        "solar_mw": np.maximum(0, 10000 * np.sin(np.arange(n_hours) * 2 * np.pi / 24 - np.pi/3) + rng.normal(0, 2000, n_hours)),
        "temperature_2m": 10 + 5 * np.sin(np.arange(n_hours) * 2 * np.pi / 24) + rng.normal(0, 2, n_hours),
        "wind_speed_100m": 8 + rng.normal(0, 3, n_hours),
    })


class TestFeatureEngineer:
    def test_build_features_adds_columns(self):
        from power_forecast.config import load_config
        from power_forecast.features.engineering import FeatureEngineer

        config = load_config()
        fe = FeatureEngineer(config)
        df = make_sample_data(720)  # 30 days
        result = fe.build_features(df)

        assert "hour_sin" in result.columns
        assert "hour_cos" in result.columns
        assert "residual_load_mw" in result.columns
        assert "price_lag_24h" in result.columns
        assert "is_weekend" in result.columns
        assert len(result.columns) > len(df.columns)

    def test_residual_load_calculation(self):
        from power_forecast.config import load_config
        from power_forecast.features.engineering import FeatureEngineer

        config = load_config()
        fe = FeatureEngineer(config)
        df = make_sample_data(48)
        result = fe.build_features(df)

        expected = df["load_mw"] - df["wind_mw"] - df["solar_mw"]
        np.testing.assert_array_almost_equal(
            result["residual_load_mw"].values,
            expected.values,
        )

    def test_no_future_leakage_in_lags(self):
        from power_forecast.config import load_config
        from power_forecast.features.engineering import FeatureEngineer

        config = load_config()
        fe = FeatureEngineer(config)
        df = make_sample_data(720)
        result = fe.build_features(df)

        # First 24 rows should have NaN for 24h lag
        assert result["price_lag_24h"].iloc[:24].isna().all()
        # First 168 rows should have NaN for 168h lag
        assert result["price_lag_168h"].iloc[:168].isna().all()

    def test_cyclical_encoding_range(self):
        from power_forecast.config import load_config
        from power_forecast.features.engineering import FeatureEngineer

        config = load_config()
        fe = FeatureEngineer(config)
        df = make_sample_data(48)
        result = fe.build_features(df)

        assert result["hour_sin"].between(-1, 1).all()
        assert result["hour_cos"].between(-1, 1).all()
        assert result["dow_sin"].between(-1, 1).all()
        assert result["dow_cos"].between(-1, 1).all()


class TestDataQuality:
    def test_qa_engine_runs(self):
        from power_forecast.config import load_config
        from power_forecast.quality.checks import DataQualityEngine

        config = load_config()
        engine = DataQualityEngine(config)
        df = make_sample_data(168)
        results = engine.run_all_checks(df)

        assert len(results) > 0
        assert all(hasattr(r, "passed") for r in results)

    def test_detects_duplicates(self):
        from power_forecast.config import load_config
        from power_forecast.quality.checks import DataQualityEngine

        config = load_config()
        engine = DataQualityEngine(config)
        df = make_sample_data(48)
        # Add duplicate
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        results = engine.run_all_checks(df)

        dupe_check = [r for r in results if r.check_name == "duplicates"][0]
        assert not dupe_check.passed
