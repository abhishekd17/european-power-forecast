"""Probabilistic Calibration Analysis.

Verifies that prediction intervals are well-calibrated:
- If we say "10% chance price is below P10", does that actually happen ~10% of the time?
- Computes calibration curve and reliability metrics.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    """Calibration analysis results."""

    nominal_coverage: float
    empirical_coverage: float
    calibration_error: float


class ProbabilisticCalibration:
    """Assesses whether prediction intervals are honest."""

    def __init__(self):
        self.results: list[dict] = []

    def assess_calibration(
        self,
        y_true: np.ndarray,
        quantile_predictions: dict[float, np.ndarray],
    ) -> pd.DataFrame:
        """Assess calibration for each predicted quantile.

        Args:
            y_true: Actual values
            quantile_predictions: {quantile: predictions} e.g. {0.1: [...], 0.5: [...], 0.9: [...]}

        Returns:
            DataFrame with calibration metrics per quantile
        """
        results = []

        for quantile, y_pred in sorted(quantile_predictions.items()):
            below = (y_true < y_pred).mean()

            results.append({
                "quantile": quantile,
                "nominal_coverage": quantile,
                "empirical_coverage": round(below, 4),
                "calibration_error": round(abs(below - quantile), 4),
                "n_samples": len(y_true),
            })

        # Interval coverage (P10 to P90 should contain ~80% of actuals)
        if 0.1 in quantile_predictions and 0.9 in quantile_predictions:
            p10 = quantile_predictions[0.1]
            p90 = quantile_predictions[0.9]
            in_interval = ((y_true >= p10) & (y_true <= p90)).mean()

            results.append({
                "quantile": "P10-P90 interval",
                "nominal_coverage": 0.80,
                "empirical_coverage": round(in_interval, 4),
                "calibration_error": round(abs(in_interval - 0.80), 4),
                "n_samples": len(y_true),
            })

        self.results = results
        return pd.DataFrame(results)

    def assess_calibration_by_regime(
        self,
        y_true: np.ndarray,
        quantile_predictions: dict[float, np.ndarray],
        regimes: np.ndarray,
    ) -> pd.DataFrame:
        """Assess calibration separately per regime."""
        all_results = []

        for regime in np.unique(regimes):
            mask = regimes == regime
            if mask.sum() < 50:
                continue

            y_regime = y_true[mask]
            preds_regime = {q: p[mask] for q, p in quantile_predictions.items()}

            for q, pred in sorted(preds_regime.items()):
                below = (y_regime < pred).mean()
                all_results.append({
                    "regime": regime,
                    "quantile": q,
                    "nominal_coverage": q,
                    "empirical_coverage": round(below, 4),
                    "calibration_error": round(abs(below - q), 4),
                    "n_samples": int(mask.sum()),
                })

        return pd.DataFrame(all_results)

    def compute_pinball_loss(
        self,
        y_true: np.ndarray,
        quantile_predictions: dict[float, np.ndarray],
    ) -> dict[float, float]:
        """Compute pinball (quantile) loss — the proper scoring rule for quantile forecasts."""
        losses = {}

        for q, y_pred in quantile_predictions.items():
            errors = y_true - y_pred
            loss = np.where(errors >= 0, q * errors, (q - 1) * errors)
            losses[q] = round(loss.mean(), 4)

        return losses

    def compute_winkler_score(
        self,
        y_true: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        alpha: float = 0.2,
    ) -> float:
        """Compute Winkler score for prediction intervals.

        Rewards narrow intervals, penalises non-coverage. Lower is better.
        """
        width = upper - lower
        below_lower = y_true < lower
        above_upper = y_true > upper

        score = width.copy()
        score[below_lower] += (2.0 / alpha) * (lower[below_lower] - y_true[below_lower])
        score[above_upper] += (2.0 / alpha) * (y_true[above_upper] - upper[above_upper])

        return round(score.mean(), 2)
