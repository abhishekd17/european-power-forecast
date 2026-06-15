"""Automated daily market commentary generation.

Generates trader-readable market summaries using LLM,
grounded ONLY in computed metrics (no hallucination).
"""

import logging
import re

import pandas as pd

from power_forecast.config import EnvSettings, PipelineConfig
from power_forecast.llm.client import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a power market analyst at a European energy trading desk.
Write brief, factual daily market commentaries.

Rules:
1. Use ONLY the numbers provided in the metrics below. Do NOT invent any figures.
2. Keep commentary to 3-5 sentences maximum.
3. Explain WHY prices moved based on the fundamental drivers provided.
4. End with a brief forward outlook and one key risk.
5. Use trading desk language: "settled at", "driven by", "supported by", "weighted on".
6. Reference specific data points from the metrics.
"""

COMMENTARY_TEMPLATE = """Generate a daily market commentary based ONLY on these computed metrics:

## Market: Germany (DE-LU) Day-Ahead
## Date: {date}

### Price Metrics:
- DA average price: {da_avg:.1f} EUR/MWh
- DA peak price (08-20): {da_peak:.1f} EUR/MWh
- DA off-peak price: {da_offpeak:.1f} EUR/MWh
- Price vs previous day: {price_change:+.1f} EUR/MWh ({price_change_pct:+.1f}%)
- Price vs 7-day average: {vs_7d_avg:+.1f} EUR/MWh

### Fundamental Drivers:
- Wind generation: {wind_gw:.1f} GW ({wind_vs_avg:+.1f}% vs 7-day avg)
- Solar generation: {solar_gw:.1f} GW ({solar_vs_avg:+.1f}% vs seasonal norm)
- Total load: {load_gw:.1f} GW ({load_vs_avg:+.1f}% vs 7-day avg)
- Residual load: {residual_gw:.1f} GW
- Temperature: {temp:.1f}°C ({temp_vs_normal:+.1f}°C vs seasonal)

### Model Performance:
- Forecast was: {forecast:.1f} EUR/MWh
- Forecast error: {error:+.1f} EUR/MWh ({error_direction})

### Signal:
- Current signal: {signal_action} (confidence: {signal_confidence})

Write the commentary now. Remember: use ONLY the numbers above.
"""


class CommentaryGenerator:
    """Generates daily market commentary grounded in computed metrics."""

    def __init__(self, config: PipelineConfig, env: EnvSettings):
        self.config = config
        self.client = LLMClient(config, env)

    def generate_commentary(
        self,
        date: str,
        prices: pd.Series,
        features: pd.DataFrame,
        forecast_value: float,
        signal_action: str = "NEUTRAL",
        signal_confidence: str = "MEDIUM",
    ) -> dict:
        """Generate commentary for a specific day.

        Returns dict with 'commentary' text and 'metrics' used.
        """
        metrics = self._compute_metrics(date, prices, features, forecast_value, signal_action, signal_confidence)
        prompt = COMMENTARY_TEMPLATE.format(**metrics)

        commentary = self.client.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=self.config.llm.max_tokens_commentary,
            temperature=self.config.llm.temperature_commentary,
            component="daily_commentary",
        )

        # Validate: check that numbers in output match input metrics
        validation = self._validate_numbers(commentary, metrics)

        return {
            "date": date,
            "commentary": commentary,
            "metrics": metrics,
            "validation": validation,
        }

    def _compute_metrics(
        self,
        date: str,
        prices: pd.Series,
        features: pd.DataFrame,
        forecast_value: float,
        signal_action: str,
        signal_confidence: str,
    ) -> dict:
        """Compute all metrics needed for the commentary prompt."""
        # Current day prices
        da_avg = prices.mean()
        peak_mask = features["hour_local"].isin(self.config.blocks.peak_hours)
        da_peak = prices[peak_mask].mean() if peak_mask.any() else da_avg
        da_offpeak = prices[~peak_mask].mean() if (~peak_mask).any() else da_avg

        # Previous day comparison
        price_change = da_avg - features.get("price_lag_24h", pd.Series([da_avg])).mean()
        price_change_pct = (price_change / max(abs(da_avg - price_change), 1)) * 100

        # 7-day average comparison
        vs_7d_avg = da_avg - features.get("price_roll_168h_mean", pd.Series([da_avg])).mean()

        # Fundamentals
        wind_gw = features["wind_mw"].mean() / 1000 if "wind_mw" in features.columns else 0
        solar_gw = features["solar_mw"].mean() / 1000 if "solar_mw" in features.columns else 0
        load_gw = features["load_mw"].mean() / 1000 if "load_mw" in features.columns else 0
        residual_gw = features["residual_load_mw"].mean() / 1000 if "residual_load_mw" in features.columns else 0

        # Wind vs average
        wind_lag = features.get("wind_lag_24h", pd.Series([wind_gw * 1000]))
        wind_7d_avg = wind_lag.mean()
        wind_vs_avg = ((wind_gw * 1000 - wind_7d_avg) / max(wind_7d_avg, 1)) * 100

        # Solar vs seasonal (simplified)
        solar_vs_avg = 0.0  # Would compare to monthly seasonal normal

        # Load vs average
        load_lag = features.get("load_lag_24h", pd.Series([load_gw * 1000]))
        load_7d_avg = load_lag.mean()
        load_vs_avg = ((load_gw * 1000 - load_7d_avg) / max(load_7d_avg, 1)) * 100

        # Temperature
        temp = features["temperature_2m"].mean() if "temperature_2m" in features.columns else 15.0
        temp_vs_normal = features["temp_deviation"].mean() if "temp_deviation" in features.columns else 0.0

        # Forecast performance
        error = da_avg - forecast_value
        error_direction = "overshot" if error > 0 else "undershot" if error < 0 else "spot on"

        return {
            "date": date,
            "da_avg": da_avg,
            "da_peak": da_peak,
            "da_offpeak": da_offpeak,
            "price_change": price_change,
            "price_change_pct": price_change_pct,
            "vs_7d_avg": vs_7d_avg,
            "wind_gw": wind_gw,
            "wind_vs_avg": wind_vs_avg,
            "solar_gw": solar_gw,
            "solar_vs_avg": solar_vs_avg,
            "load_gw": load_gw,
            "load_vs_avg": load_vs_avg,
            "residual_gw": residual_gw,
            "temp": temp,
            "temp_vs_normal": temp_vs_normal,
            "forecast": forecast_value,
            "error": error,
            "error_direction": error_direction,
            "signal_action": signal_action,
            "signal_confidence": signal_confidence,
        }

    def _validate_numbers(self, commentary: str, metrics: dict) -> dict:
        """Validate that numbers in commentary match input metrics."""
        numbers_in_text = re.findall(r'[\d]+\.?\d*', commentary)
        input_numbers = set()
        for v in metrics.values():
            if isinstance(v, (int, float)):
                input_numbers.add(round(abs(v), 1))
                input_numbers.add(round(abs(v), 0))

        hallucinated = []
        for num_str in numbers_in_text:
            num = float(num_str)
            # Check if this number (or close to it) exists in input metrics
            if not any(abs(num - inp) < 0.5 for inp in input_numbers):
                if num > 5:  # Ignore small numbers like "3-5 sentences"
                    hallucinated.append(num_str)

        return {
            "numbers_found": len(numbers_in_text),
            "potentially_hallucinated": hallucinated,
            "is_valid": len(hallucinated) == 0,
        }
