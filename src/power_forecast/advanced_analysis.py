"""Advanced analysis: P&L backtest, calibration, SHAP, regimes, spike analysis.

Run with: python -m power_forecast.advanced_analysis
"""

import logging
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from power_forecast.config import load_config, load_env
from power_forecast.features.engineering import FeatureEngineer
from power_forecast.models.explainability import SHAPExplainer
from power_forecast.models.forecasters import LightGBMForecaster, QuantileLightGBM
from power_forecast.models.regime import RegimeDetector, SpikeAnalyzer
from power_forecast.trading.backtest_pnl import SignalBacktester
from power_forecast.validation.calibration import ProbabilisticCalibration

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"


def main():
    """Run all advanced analyses."""
    config = load_config()
    load_env()  # Validate env vars are present

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    features_path = PROJECT_ROOT / "data" / "processed" / "features_dataset.parquet"
    df = pd.read_parquet(features_path)
    fe = FeatureEngineer(config)
    feature_cols = fe.get_feature_columns(df)

    # Split train/test
    test_start = pd.Timestamp(config.data.test_start, tz="UTC")
    train_df = df[df["timestamp"] < test_start].copy()
    test_df = df[df["timestamp"] >= test_start].copy()

    X_train = train_df[feature_cols].values
    y_train = train_df["price_eur_mwh"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["price_eur_mwh"].values

    # Clean NaN
    valid_train = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train)
    X_train_clean = X_train[valid_train]
    y_train_clean = y_train[valid_train]

    valid_test = ~np.isnan(X_test).any(axis=1) & ~np.isnan(y_test)
    X_test_clean = X_test[valid_test]
    y_test_clean = y_test[valid_test]
    test_timestamps = test_df[valid_test]["timestamp"].values

    # Train models
    val_size = max(168, int(len(X_train_clean) * 0.1))
    X_tr, X_val = X_train_clean[:-val_size], X_train_clean[-val_size:]
    y_tr, y_val = y_train_clean[:-val_size], y_train_clean[-val_size:]

    logger.info("Training LightGBM point model...")
    lgbm = LightGBMForecaster(config)
    lgbm.fit(X_tr, y_tr, X_val, y_val)
    y_pred = lgbm.predict(X_test_clean)

    logger.info("Training Quantile LightGBM...")
    qlgbm = QuantileLightGBM(config)
    qlgbm.fit(X_tr, y_tr, X_val, y_val)
    q_preds = qlgbm.predict(X_test_clean)

    # ============================================================
    # 1. SIGNAL P&L BACKTEST
    # ============================================================
    logger.info("=" * 60)
    logger.info("1. SIGNAL P&L BACKTEST")
    logger.info("=" * 60)

    signals_path = OUTPUT_DIR / "trading_signals.csv"
    if signals_path.exists():
        signals_df = pd.read_csv(signals_path)
        actuals_df = test_df[["timestamp", "price_eur_mwh"]].copy()

        backtester = SignalBacktester(config, position_mw=50.0)
        trades, summary = backtester.run_backtest(signals_df, actuals_df)

        logger.info("  Total P&L: EUR %.0f", summary.total_pnl)
        logger.info("  Trades: %d (Wins: %d, Losses: %d)", summary.n_trades, summary.n_wins, summary.n_losses)
        logger.info("  Win Rate: %.1f%%", summary.win_rate)
        logger.info("  Sharpe Ratio: %.2f", summary.sharpe_ratio)
        logger.info("  Max Drawdown: EUR %.0f (%.1f%%)", summary.max_drawdown, summary.max_drawdown_pct)
        logger.info("  Profit Factor: %.2f", summary.profit_factor)

        # Save trade log
        trades_df = backtester.trades_to_dataframe(trades)
        trades_df.to_csv(OUTPUT_DIR / "pnl_backtest.csv", index=False)

        # Plot cumulative P&L
        _plot_cumulative_pnl(trades, summary)

    # ============================================================
    # 2. PROBABILISTIC CALIBRATION
    # ============================================================
    logger.info("=" * 60)
    logger.info("2. PROBABILISTIC CALIBRATION")
    logger.info("=" * 60)

    calibrator = ProbabilisticCalibration()
    cal_results = calibrator.assess_calibration(y_test_clean, q_preds)
    logger.info("\n%s", cal_results.to_string(index=False))

    # Pinball loss
    pinball = calibrator.compute_pinball_loss(y_test_clean, q_preds)
    logger.info("  Pinball losses: %s", pinball)

    # Winkler score
    winkler = calibrator.compute_winkler_score(
        y_test_clean, q_preds[0.1], q_preds[0.9], alpha=0.2
    )
    logger.info("  Winkler score (P10-P90): %.2f", winkler)

    cal_results.to_csv(OUTPUT_DIR / "calibration_results.csv", index=False)

    # Plot calibration
    _plot_calibration(cal_results)

    # ============================================================
    # 3. SHAP EXPLAINABILITY
    # ============================================================
    logger.info("=" * 60)
    logger.info("3. SHAP EXPLAINABILITY")
    logger.info("=" * 60)

    explainer = SHAPExplainer(lgbm.model, feature_cols)

    # Find an interesting prediction (highest price hour in test set)
    spike_idx = np.argmax(y_test_clean)
    logger.info("  Explaining spike prediction (hour %d, actual=%.1f, pred=%.1f)",
                spike_idx, y_test_clean[spike_idx], y_pred[spike_idx])

    explainer.explain_single_prediction(
        X_test_clean[spike_idx],
        actual_price=y_test_clean[spike_idx],
        prediction=y_pred[spike_idx],
        title=f"SHAP Explanation: Price Spike ({y_test_clean[spike_idx]:.0f} EUR/MWh)",
    )

    # Global SHAP summary
    explainer.explain_global(X_test_clean)

    # Top drivers for the spike
    drivers = explainer.get_top_drivers(X_test_clean[spike_idx])
    logger.info("  Top drivers for spike prediction:")
    for d in drivers:
        logger.info("    %s: %+.1f EUR (%s = %.1f)", d["feature"], d["shap_value"], d["feature"], d["feature_value"])

    # ============================================================
    # 4. REGIME DETECTION
    # ============================================================
    logger.info("=" * 60)
    logger.info("4. REGIME DETECTION")
    logger.info("=" * 60)

    detector = RegimeDetector()
    regimes_full = detector.detect_regimes(df)
    regimes_test = detector.detect_regimes(test_df)

    # Summary of regimes in full dataset
    regime_summary = detector.regime_summary(df, regimes_full)
    logger.info("\nFull dataset regime distribution:\n%s", regime_summary.to_string())

    # Model performance by regime
    test_regimes_aligned = regimes_test[valid_test].values
    perf_by_regime = detector.model_performance_by_regime(y_test_clean, y_pred, test_regimes_aligned)
    logger.info("\nModel performance by regime:\n%s", perf_by_regime.to_string(index=False))

    perf_by_regime.to_csv(OUTPUT_DIR / "regime_performance.csv", index=False)

    # Plot regime analysis
    _plot_regime_performance(perf_by_regime)

    # ============================================================
    # 5. PRICE SPIKE ANALYSIS
    # ============================================================
    logger.info("=" * 60)
    logger.info("5. PRICE SPIKE ANALYSIS")
    logger.info("=" * 60)

    spike_analyzer = SpikeAnalyzer(spike_threshold=200.0, negative_spike_threshold=-50.0)
    spike_results = spike_analyzer.analyze_spikes(y_test_clean, y_pred)

    logger.info("  Spike detection rate: %s%%", spike_results.get("spike_detection_rate"))
    logger.info("  Spike precision: %s%%", spike_results.get("spike_precision"))
    logger.info("  False spike rate: %s%%", spike_results.get("false_spike_rate"))

    spike_df = spike_analyzer.to_dataframe(spike_results)
    logger.info("\n%s", spike_df.to_string(index=False))
    spike_df.to_csv(OUTPUT_DIR / "spike_analysis.csv", index=False)

    # Plot actual vs predicted with regimes highlighted
    _plot_actual_vs_predicted_with_regimes(
        y_test_clean, y_pred, test_timestamps, test_regimes_aligned
    )

    logger.info("=" * 60)
    logger.info("ALL ADVANCED ANALYSES COMPLETE")
    logger.info("=" * 60)
    logger.info("Outputs saved to: %s", OUTPUT_DIR)


def _plot_cumulative_pnl(trades, summary):
    """Plot cumulative P&L over time."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))

    pnls = [t.total_pnl for t in trades]
    cumulative = np.cumsum(pnls)
    weeks = range(1, len(trades) + 1)

    ax.fill_between(weeks, 0, cumulative, where=np.array(cumulative) >= 0, alpha=0.3, color="#27ae60")
    ax.fill_between(weeks, 0, cumulative, where=np.array(cumulative) < 0, alpha=0.3, color="#e74c3c")
    ax.plot(weeks, cumulative, color="#2c3e50", linewidth=2)
    ax.axhline(0, color="black", linewidth=0.5)

    ax.set_xlabel("Trade Number")
    ax.set_ylabel("Cumulative P&L (EUR)")
    ax.set_title(
        f"Signal Backtest: Cumulative P&L\n"
        f"Total: EUR {summary.total_pnl:,.0f} | Win Rate: {summary.win_rate}% | "
        f"Sharpe: {summary.sharpe_ratio:.2f} | Profit Factor: {summary.profit_factor:.2f}"
    )

    # Add trade markers
    for i, t in enumerate(trades):
        color = "#27ae60" if t.won else "#e74c3c"
        marker = "^" if "BUY" in t.action else "v"
        ax.scatter(i + 1, cumulative[i], color=color, marker=marker, s=50, zorder=5)

    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "fig9_cumulative_pnl.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("  Saved: fig9_cumulative_pnl.png")


def _plot_calibration(cal_results):
    """Plot calibration curve."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 8))

    # Only plot quantile rows (not the interval row)
    quantile_rows = cal_results[cal_results["quantile"].apply(lambda x: isinstance(x, float))]

    nominal = quantile_rows["nominal_coverage"].values
    empirical = quantile_rows["empirical_coverage"].values

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.scatter(nominal, empirical, s=100, color="#3498db", zorder=5)
    ax.plot(nominal, empirical, color="#3498db", linewidth=2, label="Our model")

    for i, (n, e) in enumerate(zip(nominal, empirical)):
        ax.annotate(f"P{int(n*100)}", (n, e), textcoords="offset points",
                    xytext=(10, 5), fontsize=10)

    ax.set_xlabel("Nominal Coverage (Expected)")
    ax.set_ylabel("Empirical Coverage (Observed)")
    ax.set_title("Probabilistic Calibration: Are Our Confidence Bands Honest?")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "fig10_calibration.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("  Saved: fig10_calibration.png")


def _plot_regime_performance(perf_df):
    """Plot model MAE by regime."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart of MAE by regime
    ax = axes[0]
    colors = {"normal": "#27ae60", "stress": "#e74c3c", "negative": "#3498db"}
    bars = ax.bar(
        perf_df["regime"],
        perf_df["mae"],
        color=[colors.get(r, "#95a5a6") for r in perf_df["regime"]],
        alpha=0.8,
    )
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.set_title("Model Error by Market Regime")
    for bar, val in zip(bars, perf_df["mae"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=11)

    # Pie chart of regime distribution
    ax = axes[1]
    ax.pie(
        perf_df["pct_of_data"],
        labels=[f"{r}\n({p:.0f}%)" for r, p in zip(perf_df["regime"], perf_df["pct_of_data"])],
        colors=[colors.get(r, "#95a5a6") for r in perf_df["regime"]],
        autopct="",
        startangle=90,
    )
    ax.set_title("Test Period Regime Distribution")

    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "fig11_regime_analysis.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("  Saved: fig11_regime_analysis.png")


def _plot_actual_vs_predicted_with_regimes(y_true, y_pred, timestamps, regimes):
    """Plot actual vs predicted with regime highlighting."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), gridspec_kw={"height_ratios": [3, 1]})

    timestamps = pd.to_datetime(timestamps)

    # Top: Price with regime shading
    ax = axes[0]
    ax.plot(timestamps, y_true, label="Actual", color="#2c3e50", linewidth=0.7, alpha=0.8)
    ax.plot(timestamps, y_pred, label="Predicted (LightGBM)", color="#e74c3c", linewidth=0.7, alpha=0.7)

    # Shade regimes
    for i in range(len(timestamps) - 1):
        if regimes[i] == "stress":
            ax.axvspan(timestamps[i], timestamps[i+1], alpha=0.15, color="red")
        elif regimes[i] == "negative":
            ax.axvspan(timestamps[i], timestamps[i+1], alpha=0.15, color="blue")

    ax.axhline(200, color="red", linestyle=":", linewidth=0.8, alpha=0.5, label="Spike threshold (200)")
    ax.axhline(0, color="blue", linestyle=":", linewidth=0.8, alpha=0.5, label="Zero price")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Out-of-Sample Forecast: Actual vs Predicted (Oct-Dec 2024)\nRed shading = Stress regime | Blue shading = Negative price regime")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    # Bottom: Forecast error
    ax = axes[1]
    error = y_true - y_pred
    ax.bar(timestamps, error, width=0.04,
           color=np.where(error > 0, "#e74c3c", "#3498db"), alpha=0.5)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Error (EUR/MWh)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "fig12_actual_vs_predicted_regimes.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("  Saved: fig12_actual_vs_predicted_regimes.png")


if __name__ == "__main__":
    main()
