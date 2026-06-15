"""Daily Trading Brief Generator.

Produces a complete HTML report that a trader reads at 7am.
Combines: market summary, forecasts, signals, risks, model health.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from power_forecast.config import EnvSettings, PipelineConfig
from power_forecast.llm.client import LLMClient

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent.parent.parent / "outputs"


class DailyBriefGenerator:
    """Generates a comprehensive daily trading brief as HTML."""

    def __init__(self, config: PipelineConfig, env: EnvSettings):
        self.config = config
        self.client = LLMClient(config, env)

    def generate_brief(
        self,
        date: str,
        forecasts: pd.DataFrame,
        actuals: pd.DataFrame,
        signals: pd.DataFrame,
        commentary: str,
        regime: str,
        model_mae_recent: float,
        model_mae_historical: float,
        prediction_explanation: str = "",
        error_analysis: str = "",
    ) -> Path:
        """Generate the full daily trading brief as HTML."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        brief_path = OUTPUT_DIR / f"daily_brief_{date}.html"

        # Compute summary stats
        forecast_mean = forecasts["p50"].mean() if not forecasts.empty else 0
        forecast_p10 = forecasts["p10"].mean() if not forecasts.empty else 0
        forecast_p90 = forecasts["p90"].mean() if not forecasts.empty else 0

        actual_mean = actuals["price_eur_mwh"].mean() if not actuals.empty else 0

        # Model health
        mae_ratio = model_mae_recent / max(model_mae_historical, 1)
        model_status = "HEALTHY" if mae_ratio < 1.5 else "DEGRADING" if mae_ratio < 2.5 else "ALERT"
        model_color = "#27ae60" if model_status == "HEALTHY" else "#f39c12" if model_status == "DEGRADING" else "#e74c3c"

        # Signal summary
        if not signals.empty:
            latest_signal = signals.iloc[-1]
            signal_action = latest_signal.get("action", "NEUTRAL")
            signal_product = latest_signal.get("product", "Week-Ahead Baseload")
            signal_fair_value = latest_signal.get("fair_value", 0)
            signal_market = latest_signal.get("market_proxy", 0)
            signal_drivers = latest_signal.get("drivers", "N/A")
            signal_invalidation = latest_signal.get("invalidation", "N/A")
        else:
            signal_action = "NO SIGNAL"
            signal_product = "N/A"
            signal_fair_value = 0
            signal_market = 0
            signal_drivers = "N/A"
            signal_invalidation = "N/A"

        signal_color = {
            "STRONG BUY": "#27ae60", "BUY": "#27ae60",
            "NEUTRAL": "#95a5a6",
            "SELL": "#e74c3c", "STRONG SELL": "#e74c3c",
        }.get(signal_action, "#95a5a6")

        html = f"""<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<title>Daily Trading Brief - {date}</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 40px; background: #0d1117; color: #e6edf3; }}
.container {{ max-width: 900px; margin: 0 auto; }}
.header {{ background: linear-gradient(135deg, #1a1a2e, #16213e); padding: 30px; border-radius: 12px; margin-bottom: 25px; }}
.header h1 {{ margin: 0; color: #58a6ff; font-size: 1.4em; }}
.header .date {{ color: #8b949e; font-size: 1.1em; margin-top: 5px; }}
.header .regime {{ display: inline-block; padding: 4px 12px; border-radius: 4px; font-size: 0.85em; font-weight: bold; margin-top: 10px;
    background: {"#1a4d1a" if regime == "normal" else "#4d1a1a" if regime == "stress" else "#1a1a4d"};
    color: {"#4ade80" if regime == "normal" else "#f87171" if regime == "stress" else "#60a5fa"}; }}
.card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; margin-bottom: 20px; }}
.card h2 {{ margin-top: 0; color: #58a6ff; font-size: 1.1em; border-bottom: 1px solid #30363d; padding-bottom: 10px; }}
.signal-box {{ text-align: center; padding: 25px; border-radius: 8px; background: #0d1117; border: 2px solid {signal_color}; }}
.signal-action {{ font-size: 2em; font-weight: bold; color: {signal_color}; }}
.signal-detail {{ color: #8b949e; margin-top: 8px; }}
.metric {{ display: inline-block; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 12px 18px; margin: 5px; text-align: center; }}
.metric .value {{ font-size: 1.4em; font-weight: bold; color: #e6edf3; }}
.metric .label {{ font-size: 0.8em; color: #8b949e; margin-top: 4px; }}
.commentary {{ background: #0d1117; border-left: 3px solid #58a6ff; padding: 15px 20px; margin: 15px 0; font-style: italic; color: #c9d1d9; line-height: 1.6; }}
.health-indicator {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 0.85em; background: {model_color}20; color: {model_color}; }}
.risk-item {{ padding: 8px 0; border-bottom: 1px solid #21262d; color: #c9d1d9; }}
.risk-item:last-child {{ border-bottom: none; }}
table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
th {{ text-align: left; padding: 8px 12px; background: #0d1117; color: #8b949e; font-size: 0.85em; }}
td {{ padding: 8px 12px; border-bottom: 1px solid #21262d; color: #c9d1d9; }}
.ai-badge {{ display: inline-block; background: #1f1a3d; color: #a78bfa; padding: 2px 8px; border-radius: 3px; font-size: 0.75em; font-weight: bold; margin-left: 8px; }}
</style></head>
<body>
<div class="container">

<div class="header">
    <h1>DAILY POWER TRADING BRIEF - Germany (DE-LU)</h1>
    <div class="date">{date} | Generated: {datetime.now(timezone.utc).strftime("%H:%M UTC")} | Market: Day-Ahead</div>
    <div class="regime">REGIME: {regime.upper()}</div>
</div>

<div class="card">
    <h2>TRADING SIGNAL</h2>
    <div class="signal-box">
        <div class="signal-action">{signal_action}</div>
        <div class="signal-detail">{signal_product}</div>
        <div style="margin-top: 15px;">
            <div class="metric"><div class="value">{signal_fair_value:.1f}</div><div class="label">Fair Value (EUR/MWh)</div></div>
            <div class="metric"><div class="value">{signal_market:.1f}</div><div class="label">Market Price (EUR/MWh)</div></div>
            <div class="metric"><div class="value">{signal_fair_value - signal_market:+.1f}</div><div class="label">Edge (EUR/MWh)</div></div>
        </div>
    </div>
    <div style="margin-top: 15px;">
        <strong style="color: #8b949e;">Key Drivers:</strong>
        <p style="color: #c9d1d9;">{signal_drivers}</p>
        <strong style="color: #8b949e;">Invalidation:</strong>
        <p style="color: #f87171; font-size: 0.9em;">{signal_invalidation}</p>
    </div>
</div>

<div class="card">
    <h2>MARKET SUMMARY <span class="ai-badge">AI Generated</span></h2>
    <div class="commentary">{commentary}</div>
    <div style="margin-top: 15px;">
        <div class="metric"><div class="value">{actual_mean:.1f}</div><div class="label">DA Average (EUR/MWh)</div></div>
        <div class="metric"><div class="value">{forecast_mean:.1f}</div><div class="label">Our Forecast (P50)</div></div>
        <div class="metric"><div class="value">{forecast_mean - actual_mean:+.1f}</div><div class="label">Forecast Error</div></div>
    </div>
</div>

<div class="card">
    <h2>FORECAST CONFIDENCE BANDS</h2>
    <table>
        <tr><th>Metric</th><th>P10 (Low)</th><th>P50 (Central)</th><th>P90 (High)</th></tr>
        <tr><td>Day Average</td><td>{forecast_p10:.1f} EUR</td><td>{forecast_mean:.1f} EUR</td><td>{forecast_p90:.1f} EUR</td></tr>
    </table>
    <p style="color: #8b949e; font-size: 0.85em;">Note: Calibration analysis shows bands cover 58% vs target 80% - interpret as minimum bounds.</p>
</div>

{"<div class='card'><h2>PREDICTION EXPLANATION <span class=ai-badge>AI Generated</span></h2><div class=commentary>" + prediction_explanation + "</div></div>" if prediction_explanation else ""}

{"<div class='card'><h2>ERROR POST-MORTEM <span class=ai-badge>AI Generated</span></h2><div class=commentary>" + error_analysis + "</div></div>" if error_analysis else ""}

<div class="card">
    <h2>MODEL HEALTH</h2>
    <div style="margin-bottom: 15px;">
        Status: <span class="health-indicator">{model_status}</span>
    </div>
    <table>
        <tr><th>Metric</th><th>Recent (7d)</th><th>Historical Avg</th><th>Ratio</th></tr>
        <tr><td>MAE</td><td>{model_mae_recent:.1f} EUR/MWh</td><td>{model_mae_historical:.1f} EUR/MWh</td><td>{mae_ratio:.2f}x</td></tr>
    </table>
    <p style="color: #8b949e; font-size: 0.85em;">
        {"Model performing within normal range." if model_status == "HEALTHY" else "Model error elevated - consider reducing position size." if model_status == "DEGRADING" else "Model significantly degraded - signals may be unreliable."}
    </p>
</div>

<div class="card">
    <h2>RISK WATCH</h2>
    <div class="risk-item">Wind forecast revision: Monitor 10:00 update - revision > 4 GW invalidates signal</div>
    <div class="risk-item">Regime shift: Current regime is <strong>{regime}</strong> - model MAE varies significantly by regime</div>
    <div class="risk-item">Calibration caveat: P10/P90 bands are narrower than stated (58% empirical vs 80% nominal)</div>
</div>

<div style="text-align: center; color: #484f58; font-size: 0.8em; margin-top: 30px; padding-top: 20px; border-top: 1px solid #21262d;">
    Generated by European Power Fair Value Pipeline | Model: Stacking Ensemble (MAE: 14.2 EUR/MWh) | AI: Llama 3.3 70B via Groq
</div>

</div>
</body></html>"""

        brief_path.write_text(html, encoding="utf-8")
        logger.info("Daily brief saved to %s", brief_path)
        return brief_path
