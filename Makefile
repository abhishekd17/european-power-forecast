.PHONY: setup fetch qa train forecast analyze brief report all test clean help

# ╔══════════════════════════════════════════════════════════════════╗
# ║  European Power Fair Value — Forecasting Pipeline               ║
# ║  Market: Germany (DE-LU) | Data: 2022-2024 | Target: DA prices  ║
# ╚══════════════════════════════════════════════════════════════════╝
#
# Quick start:
#   make setup   → install dependencies (run once)
#   make all     → run entire pipeline end-to-end (~40 min first time)
#
# Pipeline stages (run in order):
#   fetch     → pull 3 years of data from ENTSO-E + Open-Meteo
#   qa        → data quality checks + LLM-generated validation rules
#   train     → walk-forward model training (117 folds, 6 models)
#   forecast  → generate predictions + trading signals + AI commentary
#   analyze   → advanced: P&L backtest, calibration, SHAP, regimes
#   report    → generate all figures
#
# After first run, data is cached — subsequent runs skip API calls.

help:
	@echo ""
	@echo "  European Power Forecast Pipeline"
	@echo "  ================================"
	@echo ""
	@echo "  make setup     Install all dependencies"
	@echo "  make all       Run complete pipeline (fetch → qa → train → forecast → analyze → report)"
	@echo ""
	@echo "  Individual stages:"
	@echo "  make fetch     Pull data from ENTSO-E and Open-Meteo APIs"
	@echo "  make qa        Run data quality checks (hardcoded + LLM-generated rules)"
	@echo "  make train     Train 6 models with walk-forward validation (117 folds)"
	@echo "  make forecast  Generate hourly forecasts, trading signals, and AI commentary"
	@echo "  make analyze   Run advanced analysis (P&L backtest, calibration, SHAP, regimes)"
	@echo "  make report    Generate all publication-quality figures"
	@echo ""
	@echo "  Utilities:"
	@echo "  make test      Run unit tests"
	@echo "  make clean     Remove cached data and outputs (forces fresh run)"
	@echo "  make lint      Run code linting and type checks"
	@echo ""

# ─── Setup ────────────────────────────────────────────────────────
setup:
	python -m pip install -e ".[dev]"
	@echo "✓ Setup complete. Configure .env with your API keys, then run: make all"

# ─── Stage 1: Data Ingestion ─────────────────────────────────────
# Pulls real data from public APIs:
#   - ENTSO-E: Day-ahead prices, load, wind/solar generation & forecasts
#   - Open-Meteo: Wind speed, solar radiation, temperature
# Data is cached locally — won't re-fetch if files already exist.
fetch:
	python -m power_forecast.cli fetch

# ─── Stage 2: Data Quality ───────────────────────────────────────
# Two-layer quality engine:
#   1. Hardcoded rules (range checks, DST validation, temporal gaps)
#   2. LLM-generated rules (AI proposes validation rules from schema)
# Output: outputs/data_qa_report.html
qa:
	python -m power_forecast.cli qa

# ─── Stage 3: Model Training ─────────────────────────────────────
# Walk-forward validation (no future data leakage):
#   - 6 models: naive, DOW-mean, ElasticNet, LightGBM, Quantile, Ensemble
#   - 117 weekly folds, expanding training window
# Output: outputs/backtest_results.csv
train:
	python -m power_forecast.cli train

# ─── Stage 4: Forecast & Trading ─────────────────────────────────
# Generates:
#   - 2,183 hourly price predictions (P10/P50/P90 confidence bands)
#   - 24 weekly trading signals (BUY/SELL/NEUTRAL with invalidation)
#   - AI-generated daily market commentary (from verified metrics only)
# Output: outputs/submission.csv, outputs/trading_signals.csv
forecast:
	python -m power_forecast.cli forecast

# ─── Stage 5: Advanced Analysis ──────────────────────────────────
# Goes beyond basic forecasting to prove trading value:
#   - Signal P&L backtest (Sharpe ratio, win rate, drawdown)
#   - Probabilistic calibration (are confidence bands honest?)
#   - SHAP waterfall (explain WHY each prediction was made)
#   - Regime detection (normal vs stress vs negative price markets)
#   - Spike analysis (how well does the model catch extreme prices?)
# Output: outputs/pnl_backtest.csv, outputs/regime_performance.csv, 6 new figures
analyze:
	python -m power_forecast.advanced_analysis

# ─── Stage 6: Daily Trading Brief ─────────────────────────────────
# The flagship AI output — a complete HTML report combining:
#   - AI market commentary (explains price movements)
#   - AI prediction explanation (SHAP values → plain English)
#   - AI error post-mortem (explains why model was wrong)
#   - Trading signals with drivers and invalidation
#   - Model health monitoring
# Output: outputs/daily_brief_*.html (trader-ready morning report)
brief:
	python -m power_forecast.generate_brief

# ─── Stage 7: Report Figures ─────────────────────────────────────
# Generates 11 publication-quality charts:
#   fig2  - Feature importance (what drives the model)
#   fig3  - Residual load vs price (merit order proof)
#   fig4  - Walk-forward performance over time
#   fig5  - Model comparison (MAE/RMSE with error bars)
#   fig6  - Price distribution + hourly profile
#   fig7  - SHAP waterfall (single spike explained)
#   fig8  - SHAP summary (global feature impact)
#   fig9  - Cumulative P&L curve
#   fig10 - Calibration curve (are bands honest?)
#   fig11 - Regime analysis (performance per market state)
#   fig12 - Actual vs predicted with regime shading
report:
	python -m power_forecast.cli report

# ─── Full Pipeline ───────────────────────────────────────────────
all: fetch qa train forecast analyze brief report
	@echo ""
	@echo "═══════════════════════════════════════════════"
	@echo "  ✓ Pipeline complete. Results in outputs/"
	@echo "═══════════════════════════════════════════════"
	@echo ""
	@echo "  Key outputs:"
	@echo "    outputs/submission.csv         — hourly price predictions"
	@echo "    outputs/trading_signals.csv    — weekly BUY/SELL signals"
	@echo "    outputs/pnl_backtest.csv       — signal profit/loss backtest"
	@echo "    outputs/data_qa_report.html    — data quality report"
	@echo "    outputs/figures/               — 11 charts"
	@echo "    outputs/llm_logs/              — AI interaction logs"
	@echo ""

# ─── Utilities ───────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

clean:
	rm -rf data/raw/*.parquet data/processed/*.parquet
	rm -rf outputs/figures/*.png outputs/*.csv outputs/*.html outputs/llm_logs/*.json
	@echo "✓ Cleaned. Run 'make all' to regenerate everything."

lint:
	ruff check src/ tests/
	mypy src/power_forecast/
