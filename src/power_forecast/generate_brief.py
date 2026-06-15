"""Generate the Daily Trading Brief with all AI components.

Run with: python -m power_forecast.generate_brief
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from power_forecast.config import load_config, load_env
from power_forecast.features.engineering import FeatureEngineer
from power_forecast.llm.commentary import CommentaryGenerator
from power_forecast.llm.daily_brief import DailyBriefGenerator
from power_forecast.llm.explainer import PredictionExplainer
from power_forecast.models.explainability import SHAPExplainer
from power_forecast.models.forecasters import LightGBMForecaster, QuantileLightGBM
from power_forecast.models.regime import RegimeDetector

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent


def main():
    """Generate a complete daily trading brief."""
    config = load_config()
    env = load_env()

    logger.info("=" * 60)
    logger.info("GENERATING DAILY TRADING BRIEF")
    logger.info("=" * 60)

    # Load data
    features_path = PROJECT_ROOT / "data" / "processed" / "features_dataset.parquet"
    df = pd.read_parquet(features_path)
    fe = FeatureEngineer(config)
    feature_cols = fe.get_feature_columns(df)

    # Split
    test_start = pd.Timestamp(config.data.test_start, tz="UTC")
    train_df = df[df["timestamp"] < test_start].copy()
    test_df = df[df["timestamp"] >= test_start].copy()

    X_train = train_df[feature_cols].values
    y_train = train_df["price_eur_mwh"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["price_eur_mwh"].values

    valid_train = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train)
    X_train_clean = X_train[valid_train]
    y_train_clean = y_train[valid_train]

    valid_test = ~np.isnan(X_test).any(axis=1) & ~np.isnan(y_test)
    X_test_clean = X_test[valid_test]
    y_test_clean = y_test[valid_test]
    test_df_clean = test_df[valid_test].copy()

    # Train models
    val_size = max(168, int(len(X_train_clean) * 0.1))
    X_tr, X_val = X_train_clean[:-val_size], X_train_clean[-val_size:]
    y_tr, y_val = y_train_clean[:-val_size], y_train_clean[-val_size:]

    logger.info("Training models...")
    lgbm = LightGBMForecaster(config)
    lgbm.fit(X_tr, y_tr, X_val, y_val)
    y_pred = lgbm.predict(X_test_clean)

    qlgbm = QuantileLightGBM(config)
    qlgbm.fit(X_tr, y_tr, X_val, y_val)
    q_preds = qlgbm.predict(X_test_clean)

    # Detect regimes
    detector = RegimeDetector()
    regimes = detector.detect_regimes(test_df_clean)

    # Pick the last day for the brief
    last_date = test_df_clean["timestamp"].dt.date.iloc[-1]
    last_day_mask = test_df_clean["timestamp"].dt.date == last_date
    last_day_indices = np.where(last_day_mask.values)[0]

    date_str = str(last_date)
    regime_today = regimes.iloc[last_day_indices[-1]] if len(last_day_indices) > 0 else "normal"

    logger.info("Generating brief for: %s (regime: %s)", date_str, regime_today)

    # ─── AI Component 1: Daily Commentary ─────────────────────────
    logger.info("AI: Generating market commentary...")
    commentary_gen = CommentaryGenerator(config, env)
    day_prices = test_df_clean.iloc[last_day_indices]["price_eur_mwh"]
    day_features = test_df_clean.iloc[last_day_indices]
    forecast_val = q_preds[0.5][last_day_indices].mean()

    commentary_result = commentary_gen.generate_commentary(
        date=date_str,
        prices=day_prices,
        features=day_features,
        forecast_value=forecast_val,
        signal_action="BUY",
        signal_confidence="MEDIUM",
    )
    commentary_text = commentary_result["commentary"]
    logger.info("  Commentary: %s", commentary_text[:100] + "...")

    # ─── AI Component 2: SHAP Prediction Explanation ──────────────
    logger.info("AI: Explaining highest-price prediction...")
    explainer_shap = SHAPExplainer(lgbm.model, feature_cols)

    # Find the most interesting (highest price) hour in the last week
    last_week_indices = last_day_indices
    if len(last_week_indices) > 0:
        local_peak_idx = last_week_indices[np.argmax(y_test_clean[last_week_indices])]
        shap_drivers = explainer_shap.get_top_drivers(X_test_clean[local_peak_idx])

        pred_explainer = PredictionExplainer(config, env)
        hour_local = int(test_df_clean.iloc[local_peak_idx].get("hour_local", 18))
        day_name = pd.Timestamp(test_df_clean.iloc[local_peak_idx]["timestamp"]).day_name()
        residual = float(test_df_clean.iloc[local_peak_idx].get("residual_load_mw", 0))
        wind = float(test_df_clean.iloc[local_peak_idx].get("wind_mw", 0))

        prediction_explanation = pred_explainer.explain_prediction(
            predicted=float(y_pred[local_peak_idx]),
            actual=float(y_test_clean[local_peak_idx]),
            base_value=float(explainer_shap.explainer.expected_value),
            shap_drivers=shap_drivers,
            hour=hour_local,
            day_name=day_name,
            residual_load=residual,
            wind=wind,
            regime=regime_today,
        )
        logger.info("  Explanation: %s", prediction_explanation[:100] + "...")
    else:
        prediction_explanation = ""

    # ─── AI Component 3: Error Post-Mortem ────────────────────────
    logger.info("AI: Analyzing largest forecast error...")
    errors = np.abs(y_test_clean[last_day_indices] - y_pred[last_day_indices])
    if len(errors) > 0:
        worst_idx = last_day_indices[np.argmax(errors)]
        row = test_df_clean.iloc[worst_idx]

        error_analysis = pred_explainer.explain_error(
            timestamp=str(row["timestamp"]),
            predicted=float(y_pred[worst_idx]),
            actual=float(y_test_clean[worst_idx]),
            regime=regime_today,
            residual_load=float(row.get("residual_load_mw", 0)),
            wind=float(row.get("wind_mw", 0)),
            wind_forecast=float(row.get("wind_forecast_mw", row.get("wind_mw", 0))),
            solar=float(row.get("solar_mw", 0)),
            temperature=float(row.get("temperature_2m", 15)),
            price_lag_24h=float(row.get("price_lag_24h", 0)) if not np.isnan(row.get("price_lag_24h", 0)) else 0,
            price_roll_7d=float(row.get("price_roll_168h_mean", 0)) if not np.isnan(row.get("price_roll_168h_mean", 0)) else 0,
        )
        logger.info("  Error analysis: %s", error_analysis[:100] + "...")
    else:
        error_analysis = ""

    # ─── Generate Full Brief ──────────────────────────────────────
    logger.info("Generating full HTML brief...")

    # Load signals if available
    signals_path = PROJECT_ROOT / "outputs" / "trading_signals.csv"
    signals_df = pd.read_csv(signals_path) if signals_path.exists() else pd.DataFrame()

    # Build forecasts for the day
    day_forecasts = pd.DataFrame({
        "timestamp": test_df_clean.iloc[last_day_indices]["timestamp"].values,
        "p10": q_preds[0.1][last_day_indices],
        "p50": q_preds[0.5][last_day_indices],
        "p90": q_preds[0.9][last_day_indices],
    })

    day_actuals = test_df_clean.iloc[last_day_indices][["timestamp", "price_eur_mwh"]].copy()

    # Model health
    recent_mae = np.mean(np.abs(y_test_clean[-168:] - y_pred[-168:]))
    historical_mae = np.mean(np.abs(y_test_clean - y_pred))

    brief_gen = DailyBriefGenerator(config, env)
    brief_path = brief_gen.generate_brief(
        date=date_str,
        forecasts=day_forecasts,
        actuals=day_actuals,
        signals=signals_df,
        commentary=commentary_text,
        regime=regime_today,
        model_mae_recent=recent_mae,
        model_mae_historical=historical_mae,
        prediction_explanation=prediction_explanation,
        error_analysis=error_analysis,
    )

    logger.info("=" * 60)
    logger.info("BRIEF GENERATED: %s", brief_path)
    logger.info("=" * 60)
    logger.info("")
    logger.info("AI Components Used:")
    logger.info("  1. Market Commentary (daily_commentary)")
    logger.info("  2. Prediction Explanation (prediction_explanation)")
    logger.info("  3. Error Post-Mortem (error_postmortem)")
    logger.info("  4. QA Rule Generation (from make qa)")
    logger.info("  5. Daily Trading Brief (combined report)")
    logger.info("")
    logger.info("All AI interactions logged to: outputs/llm_logs/")


if __name__ == "__main__":
    main()
