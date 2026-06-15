"""Trading signal generation.

Converts model forecasts into tradable views for prompt curve positioning.
Implements fair value calculation, signal generation, and invalidation logic.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from power_forecast.config import PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class TradingSignal:
    """A single trading signal output."""

    date: str
    product: str
    fair_value: float
    fair_value_p10: float
    fair_value_p90: float
    market_proxy: float
    signal_raw: float
    signal_normalized: float
    action: str
    confidence: str
    key_drivers: list[str]
    invalidation_conditions: list[str]


class SignalGenerator:
    """Generates trading signals from forecast output."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.trading = config.trading
        self.peak_hours = config.blocks.peak_hours
        self.peak_days = config.blocks.peak_days

    def generate_signals(
        self,
        forecasts: pd.DataFrame,
        actuals: pd.DataFrame,
        feature_df: pd.DataFrame,
    ) -> list[TradingSignal]:
        """Generate trading signals for week-ahead and month-ahead products.

        Args:
            forecasts: DataFrame with columns [timestamp, p10, p50, p90]
            actuals: DataFrame with actual prices (used as market proxy)
            feature_df: DataFrame with features for driver analysis
        """
        signals = []

        # Group forecasts into weekly blocks
        forecasts = forecasts.copy()
        forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True)
        forecasts["week"] = forecasts["timestamp"].dt.isocalendar().week
        forecasts["year"] = forecasts["timestamp"].dt.year

        for (year, week), group in forecasts.groupby(["year", "week"]):
            if len(group) < 48:  # Need at least 2 days of data
                continue

            # Week-Ahead Baseload
            signal = self._compute_block_signal(
                group, actuals, feature_df,
                product=f"Week-Ahead Baseload W{week} {year}",
                block_type="baseload",
            )
            if signal:
                signals.append(signal)

            # Week-Ahead Peak
            signal = self._compute_block_signal(
                group, actuals, feature_df,
                product=f"Week-Ahead Peak W{week} {year}",
                block_type="peak",
            )
            if signal:
                signals.append(signal)

        return signals

    def _compute_block_signal(
        self,
        forecast_group: pd.DataFrame,
        actuals: pd.DataFrame,
        feature_df: pd.DataFrame,
        product: str,
        block_type: str,
    ) -> TradingSignal | None:
        """Compute signal for a specific delivery block."""
        # Filter for peak hours if needed
        fg = forecast_group.copy()
        local_hour = fg["timestamp"].dt.tz_convert("Europe/Berlin").dt.hour
        local_dow = fg["timestamp"].dt.tz_convert("Europe/Berlin").dt.day_name()

        if block_type == "peak":
            mask = local_hour.isin(self.peak_hours) & local_dow.isin(self.peak_days)
            fg = fg[mask]
            if len(fg) < 12:
                return None

        # Fair value = mean of P50 forecasts for the block
        fair_value = fg["p50"].mean()
        fair_value_p10 = fg["p10"].mean()
        fair_value_p90 = fg["p90"].mean()

        # Market proxy: use recent actual prices as reference
        # (In production, this would be the live forward contract price)
        recent_actuals = actuals[
            actuals["timestamp"] < fg["timestamp"].min()
        ].tail(168)  # Last week's prices

        if block_type == "peak":
            recent_local_hour = recent_actuals["timestamp"].dt.tz_convert("Europe/Berlin").dt.hour
            recent_local_dow = recent_actuals["timestamp"].dt.tz_convert("Europe/Berlin").dt.day_name()
            mask = recent_local_hour.isin(self.peak_hours) & recent_local_dow.isin(self.peak_days)
            market_proxy = recent_actuals[mask]["price_eur_mwh"].mean()
        else:
            market_proxy = recent_actuals["price_eur_mwh"].mean()

        if np.isnan(market_proxy) or np.isnan(fair_value):
            return None

        # Signal computation
        signal_raw = fair_value - market_proxy
        forecast_uncertainty = (fair_value_p90 - fair_value_p10) / 2
        forecast_uncertainty = max(forecast_uncertainty, 1.0)  # Prevent division by zero

        signal_normalized = signal_raw / forecast_uncertainty

        # Classification
        action = self._classify_signal(signal_normalized)
        confidence = self._assess_confidence(signal_normalized, forecast_uncertainty, signal_raw)

        # Key drivers analysis
        key_drivers = self._identify_drivers(feature_df, fg["timestamp"].min())

        # Invalidation conditions
        invalidation = self._get_invalidation_conditions(
            signal_raw, forecast_uncertainty, feature_df
        )

        return TradingSignal(
            date=str(fg["timestamp"].min().date()),
            product=product,
            fair_value=round(fair_value, 2),
            fair_value_p10=round(fair_value_p10, 2),
            fair_value_p90=round(fair_value_p90, 2),
            market_proxy=round(market_proxy, 2),
            signal_raw=round(signal_raw, 2),
            signal_normalized=round(signal_normalized, 3),
            action=action,
            confidence=confidence,
            key_drivers=key_drivers,
            invalidation_conditions=invalidation,
        )

    def _classify_signal(self, normalized: float) -> str:
        """Classify signal into action categories."""
        if normalized > self.trading.strong_buy_threshold:
            return "STRONG BUY"
        elif normalized > self.trading.buy_threshold:
            return "BUY"
        elif normalized < self.trading.strong_sell_threshold:
            return "STRONG SELL"
        elif normalized < self.trading.sell_threshold:
            return "SELL"
        else:
            return "NEUTRAL"

    def _assess_confidence(self, normalized: float, uncertainty: float, raw: float) -> str:
        """Assess signal confidence based on uncertainty vs signal magnitude."""
        ratio = uncertainty / max(abs(raw), 0.1)
        if ratio > self.trading.max_uncertainty_ratio:
            return "LOW"
        elif abs(normalized) > 1.5:
            return "HIGH"
        elif abs(normalized) > 0.8:
            return "MEDIUM"
        else:
            return "LOW"

    def _identify_drivers(self, feature_df: pd.DataFrame, forecast_start: pd.Timestamp) -> list[str]:
        """Identify key price drivers from recent feature values."""
        drivers = []
        recent = feature_df[feature_df["timestamp"] < forecast_start].tail(24)

        if recent.empty:
            return ["Insufficient data for driver analysis"]

        if "wind_mw" in recent.columns:
            wind_avg = recent["wind_mw"].mean()
            wind_7d = feature_df[feature_df["timestamp"] < forecast_start].tail(168)["wind_mw"].mean()
            if wind_avg < wind_7d * 0.7:
                drivers.append(f"Wind below average: {wind_avg:.0f} MW vs 7d avg {wind_7d:.0f} MW")
            elif wind_avg > wind_7d * 1.3:
                drivers.append(f"Wind above average: {wind_avg:.0f} MW vs 7d avg {wind_7d:.0f} MW")

        if "temperature_2m" in recent.columns:
            temp = recent["temperature_2m"].mean()
            if temp < 5:
                drivers.append(f"Cold weather driving heating demand: {temp:.1f}°C")
            elif temp > 28:
                drivers.append(f"Hot weather driving cooling demand: {temp:.1f}°C")

        if "residual_load_mw" in recent.columns:
            rl = recent["residual_load_mw"].mean()
            if rl > 50000:
                drivers.append(f"High residual load: {rl:.0f} MW (gas on margin)")
            elif rl < 25000:
                drivers.append(f"Low residual load: {rl:.0f} MW (renewables dominant)")

        if not drivers:
            drivers.append("No extreme drivers identified — moderate conditions")

        return drivers

    def _get_invalidation_conditions(
        self, signal_raw: float, uncertainty: float, feature_df: pd.DataFrame
    ) -> list[str]:
        """Define conditions that would invalidate the current signal."""
        conditions = []

        # Wind revision threshold
        wind_threshold = self.trading.wind_revision_threshold_mw
        conditions.append(
            f"Wind forecast revision > {wind_threshold/1000:.0f} GW would flip signal"
        )

        # Uncertainty-based
        conditions.append(
            f"Signal invalid if forecast uncertainty exceeds {abs(signal_raw)*2:.1f} EUR/MWh"
        )

        # Model degradation
        conditions.append(
            "Invalidate if model MAE exceeds 2-sigma of historical MAE for 3+ consecutive days"
        )

        return conditions

    def signals_to_dataframe(self, signals: list[TradingSignal]) -> pd.DataFrame:
        """Convert signals to DataFrame for reporting."""
        records = []
        for s in signals:
            records.append({
                "date": s.date,
                "product": s.product,
                "fair_value": s.fair_value,
                "p10": s.fair_value_p10,
                "p90": s.fair_value_p90,
                "market_proxy": s.market_proxy,
                "signal_eur": s.signal_raw,
                "signal_normalized": s.signal_normalized,
                "action": s.action,
                "confidence": s.confidence,
                "drivers": "; ".join(s.key_drivers),
                "invalidation": "; ".join(s.invalidation_conditions),
            })
        return pd.DataFrame(records)
