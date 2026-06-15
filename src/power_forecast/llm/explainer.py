"""LLM-powered prediction explanations and error analysis.

Converts SHAP values into trader-readable explanations.
Analyzes large forecast errors to identify root causes.
"""

import logging

from power_forecast.config import EnvSettings, PipelineConfig
from power_forecast.llm.client import LLMClient

logger = logging.getLogger(__name__)

SHAP_SYSTEM_PROMPT = """You are a quantitative analyst at a power trading desk.
Your job is to explain model predictions to traders in plain English.

Rules:
1. Be concise - 3-4 sentences max.
2. Lead with the main driver (largest SHAP contribution).
3. Mention the regime (normal/stress/negative) and what it means for confidence.
4. Use trading language: "driven by", "supported by", "pressured by", "flags risk of".
5. End with one actionable insight.
"""

SHAP_PROMPT_TEMPLATE = """Explain this electricity price prediction to a trader.

## Prediction
- Predicted price: {predicted:.1f} EUR/MWh
- Actual price: {actual:.1f} EUR/MWh
- Base value (average): {base_value:.1f} EUR/MWh
- Regime: {regime}

## Top SHAP Drivers (what moved the prediction away from average):
{drivers_text}

## Context
- Hour: {hour}:00 (local time)
- Day: {day_name}
- Residual load: {residual_load:.0f} MW
- Wind generation: {wind:.0f} MW

Write a brief trader-readable explanation (3-4 sentences).
"""

ERROR_SYSTEM_PROMPT = """You are a model risk analyst at a power trading desk.
When the forecasting model makes a large error, you explain WHY it was wrong.

Rules:
1. Be factual - only reference the data provided.
2. Identify the most likely root cause from the metrics.
3. Suggest what signal/indicator would have warned the trader.
4. Keep it to 3-5 sentences.
5. Don't blame the model generically - be specific about what went wrong.
"""

ERROR_PROMPT_TEMPLATE = """The price forecast model had a large error. Explain why.

## Error Details
- Date/Hour: {timestamp}
- Predicted: {predicted:.1f} EUR/MWh
- Actual: {actual:.1f} EUR/MWh
- Error: {error:+.1f} EUR/MWh ({direction})
- Regime: {regime}

## What the model saw (features at prediction time):
- Residual load: {residual_load:.0f} MW
- Wind generation: {wind:.0f} MW
- Wind forecast (DA): {wind_forecast:.0f} MW
- Solar generation: {solar:.0f} MW
- Temperature: {temperature:.1f} C
- Previous day price (same hour): {price_lag_24h:.1f} EUR/MWh
- 7-day average price: {price_roll_7d:.1f} EUR/MWh

## Key Discrepancy
- Wind forecast vs actual: {wind_forecast:.0f} MW forecast vs {wind:.0f} MW actual ({wind_error:+.0f} MW)

Explain the root cause of this forecast error in 3-5 sentences.
"""


class PredictionExplainer:
    """Generates trader-readable explanations for model predictions using LLM."""

    def __init__(self, config: PipelineConfig, env: EnvSettings):
        self.config = config
        self.client = LLMClient(config, env)

    def explain_prediction(
        self,
        predicted: float,
        actual: float,
        base_value: float,
        shap_drivers: list[dict],
        hour: int,
        day_name: str,
        residual_load: float,
        wind: float,
        regime: str,
    ) -> str:
        """Generate a plain-English explanation of a single prediction."""
        drivers_text = "\n".join([
            f"- {d['feature']}: {d['shap_value']:+.1f} EUR "
            f"(value: {d['feature_value']:.1f}) -> {d['direction']}"
            for d in shap_drivers[:5]
        ])

        prompt = SHAP_PROMPT_TEMPLATE.format(
            predicted=predicted,
            actual=actual,
            base_value=base_value,
            regime=regime,
            drivers_text=drivers_text,
            hour=hour,
            day_name=day_name,
            residual_load=residual_load,
            wind=wind,
        )

        return self.client.generate(
            system_prompt=SHAP_SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=200,
            temperature=0.3,
            component="prediction_explanation",
        )

    def explain_error(
        self,
        timestamp: str,
        predicted: float,
        actual: float,
        regime: str,
        residual_load: float,
        wind: float,
        wind_forecast: float,
        solar: float,
        temperature: float,
        price_lag_24h: float,
        price_roll_7d: float,
    ) -> str:
        """Generate a root-cause explanation for a large forecast error."""
        error = actual - predicted
        direction = "under-predicted (actual was higher)" if error > 0 else "over-predicted (actual was lower)"

        prompt = ERROR_PROMPT_TEMPLATE.format(
            timestamp=timestamp,
            predicted=predicted,
            actual=actual,
            error=error,
            direction=direction,
            regime=regime,
            residual_load=residual_load,
            wind=wind,
            wind_forecast=wind_forecast,
            solar=solar,
            temperature=temperature,
            price_lag_24h=price_lag_24h,
            price_roll_7d=price_roll_7d,
            wind_error=wind - wind_forecast,
        )

        return self.client.generate(
            system_prompt=ERROR_SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=250,
            temperature=0.3,
            component="error_postmortem",
        )
