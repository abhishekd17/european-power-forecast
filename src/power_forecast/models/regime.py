"""Market Regime Detection.

Classifies each hour into a market regime based on price level and volatility:
- Normal: standard conditions, model works well
- Stress: energy crisis / extreme prices, model may underperform
- Negative: renewable surplus, prices near or below zero

Also provides regime-conditional performance metrics.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RegimeDetector:
    """Detects market regimes from price and fundamental data."""

    def __init__(
        self,
        stress_threshold: float = 200.0,
        negative_threshold: float = 5.0,
        volatility_window: int = 168,
        volatility_threshold: float = 50.0,
    ):
        self.stress_threshold = stress_threshold
        self.negative_threshold = negative_threshold
        self.volatility_window = volatility_window
        self.volatility_threshold = volatility_threshold

    def detect_regimes(self, df: pd.DataFrame) -> pd.Series:
        """Classify each row into a market regime.

        Returns:
            Series with values: 'normal', 'stress', 'negative'
        """
        price = df["price_eur_mwh"]

        # Rolling volatility (standard deviation over 1 week)
        rolling_std = price.rolling(self.volatility_window, min_periods=24).std()

        # Regime classification
        regimes = pd.Series("normal", index=df.index)

        # Stress: price > 200 EUR/MWh OR rolling volatility very high
        stress_mask = (price > self.stress_threshold) | (rolling_std > self.volatility_threshold)
        regimes[stress_mask] = "stress"

        # Negative: price near or below zero (renewable surplus)
        negative_mask = price < self.negative_threshold
        regimes[negative_mask] = "negative"

        return regimes

    def regime_summary(self, df: pd.DataFrame, regimes: pd.Series) -> pd.DataFrame:
        """Compute summary statistics per regime."""
        df_with_regime = df.copy()
        df_with_regime["regime"] = regimes

        summary = df_with_regime.groupby("regime").agg(
            hours=("price_eur_mwh", "count"),
            pct_of_total=("price_eur_mwh", lambda x: len(x) / len(df) * 100),
            mean_price=("price_eur_mwh", "mean"),
            std_price=("price_eur_mwh", "std"),
            min_price=("price_eur_mwh", "min"),
            max_price=("price_eur_mwh", "max"),
            mean_wind=("wind_mw", "mean") if "wind_mw" in df.columns else ("price_eur_mwh", "count"),
            mean_load=("load_mw", "mean") if "load_mw" in df.columns else ("price_eur_mwh", "count"),
        ).round(1)

        return summary

    def model_performance_by_regime(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        regimes: np.ndarray,
    ) -> pd.DataFrame:
        """Compute model metrics separately per regime."""
        results = []

        for regime in ["normal", "stress", "negative"]:
            mask = regimes == regime
            if mask.sum() < 10:
                continue

            y_t = y_true[mask]
            y_p = y_pred[mask]

            mae = np.mean(np.abs(y_t - y_p))
            rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
            bias = np.mean(y_p - y_t)

            # Directional accuracy (did we get the direction right?)
            if len(y_t) > 1:
                actual_direction = np.diff(y_t) > 0
                pred_direction = np.diff(y_p) > 0
                min_len = min(len(actual_direction), len(pred_direction))
                directional_acc = (actual_direction[:min_len] == pred_direction[:min_len]).mean() * 100
            else:
                directional_acc = np.nan

            results.append({
                "regime": regime,
                "n_hours": int(mask.sum()),
                "pct_of_data": round(mask.sum() / len(y_true) * 100, 1),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "bias": round(bias, 2),
                "directional_accuracy_pct": round(directional_acc, 1),
                "mean_actual_price": round(y_t.mean(), 1),
            })

        return pd.DataFrame(results)


class SpikeAnalyzer:
    """Dedicated analysis for price spikes — the hours that matter most for P&L."""

    def __init__(self, spike_threshold: float = 200.0, negative_spike_threshold: float = -50.0):
        self.spike_threshold = spike_threshold
        self.negative_spike_threshold = negative_spike_threshold

    def analyze_spikes(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        timestamps: pd.Series | None = None,
    ) -> dict:
        """Comprehensive spike analysis."""
        # Positive spikes (price > threshold)
        pos_spike_mask = y_true > self.spike_threshold
        neg_spike_mask = y_true < self.negative_spike_threshold

        results = {
            "positive_spikes": self._analyze_spike_set(y_true, y_pred, pos_spike_mask, "positive"),
            "negative_spikes": self._analyze_spike_set(y_true, y_pred, neg_spike_mask, "negative"),
            "non_spike": self._analyze_spike_set(
                y_true, y_pred, ~pos_spike_mask & ~neg_spike_mask, "normal"
            ),
        }

        # Spike detection rate: did the model at least predict ABOVE average when a spike occurred?
        mean_price = y_true.mean()
        if pos_spike_mask.sum() > 0:
            model_predicted_above_avg = (y_pred[pos_spike_mask] > mean_price).sum()
            results["spike_detection_rate"] = round(
                model_predicted_above_avg / pos_spike_mask.sum() * 100, 1
            )
            # How many spikes did the model also predict as spikes?
            model_predicted_spike = (y_pred[pos_spike_mask] > self.spike_threshold).sum()
            results["spike_precision"] = round(
                model_predicted_spike / pos_spike_mask.sum() * 100, 1
            )
        else:
            results["spike_detection_rate"] = None
            results["spike_precision"] = None

        # False spike rate: model predicted spike but actual wasn't
        model_spike_mask = y_pred > self.spike_threshold
        if model_spike_mask.sum() > 0:
            false_spikes = model_spike_mask & ~pos_spike_mask
            results["false_spike_rate"] = round(false_spikes.sum() / model_spike_mask.sum() * 100, 1)
        else:
            results["false_spike_rate"] = 0

        return results

    def _analyze_spike_set(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        mask: np.ndarray,
        label: str,
    ) -> dict:
        """Compute metrics for a subset of spikes."""
        if mask.sum() == 0:
            return {"label": label, "count": 0, "mae": None, "rmse": None}

        y_t = y_true[mask]
        y_p = y_pred[mask]

        return {
            "label": label,
            "count": int(mask.sum()),
            "pct_of_total": round(mask.sum() / len(y_true) * 100, 2),
            "mae": round(np.mean(np.abs(y_t - y_p)), 2),
            "rmse": round(np.sqrt(np.mean((y_t - y_p) ** 2)), 2),
            "mean_actual": round(y_t.mean(), 2),
            "mean_predicted": round(y_p.mean(), 2),
            "under_prediction_bias": round(np.mean(y_t - y_p), 2),
        }

    def to_dataframe(self, results: dict) -> pd.DataFrame:
        """Convert spike analysis results to a clean DataFrame."""
        rows = []
        for key in ["positive_spikes", "negative_spikes", "non_spike"]:
            if key in results:
                rows.append(results[key])
        return pd.DataFrame(rows)
