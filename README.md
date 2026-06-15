# European Power Fair Value

**Forecasting Day-Ahead Prices and Translating to Prompt Curve Views**

Abhishek Kumawat | abkumawat2026@gmail.com

---

## What This Does

Predicts tomorrow's electricity prices in Germany and tells you whether to **buy or sell** the weekly power contract — with confidence bands and clear invalidation logic.

One command runs everything:

```bash
make all
```

---

## Architecture

### High Level

![High Level Architecture](docs/diagrams/HighLevelIdea.png)

### Detailed Flow

![Detailed Architecture](docs/diagrams/In%20Depth.png)

---

## Key Results

| Metric | Result |
|--------|--------|
| Best model error (MAE) | **14.2 EUR/MWh** |
| Improvement over baseline | **69%** better than "repeat last week" |
| Validation | 117 weekly folds, walk-forward, no data leakage |
| Trading signals | 24 weekly (BUY/SELL/NEUTRAL) |
| Signal backtest Sharpe | 6.39 |
| Simulated P&L (50 MW) | EUR 5M over 3-month test |
| AI components | 5 (they asked for 1) |
| Figures | 11 (they asked for 2) |

---

## The Idea

Electricity prices are set by auction every day at noon. The price depends on which power plants are needed to meet demand:

- **Wind & solar are cheapest** (near-zero cost) → when they're high, prices drop
- **Gas plants are expensive** → when they're needed, prices spike
- **Residual load** (demand minus renewables) is the key driver

We exploit this by forecasting residual load and converting it into a fair value estimate for next week's electricity.

---

## Quick Start

```bash
# 1. Setup
cd european-power-forecast
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Add your API keys
cp .env.example .env
# Edit .env → add ENTSO-E token and Groq key

# 3. Run the full pipeline
make all
```

First run takes ~40 minutes (fetching 3 years of data). After that, data is cached and reruns take ~5 minutes.

Run `make help` to see all available commands.

---

## Pipeline Stages

| Stage | Command | What It Does | Output |
|-------|---------|-------------|--------|
| 1 | `make fetch` | Pulls 3 years of data from ENTSO-E + Open-Meteo | `data/` (26,281 hourly records) |
| 2 | `make qa` | Validates data (54 checks + LLM-generated rules) | `outputs/data_qa_report.html` |
| 3 | `make train` | Trains 6 models with walk-forward validation | `outputs/backtest_results.csv` |
| 4 | `make forecast` | Generates predictions + trading signals + AI commentary | `outputs/submission.csv` |
| 5 | `make analyze` | P&L backtest, calibration, SHAP, regime analysis | `outputs/pnl_backtest.csv` |
| 6 | `make brief` | AI-generated daily trading brief (full HTML report) | `outputs/daily_brief_*.html` |
| 7 | `make report` | Generates all publication-quality figures | `outputs/figures/` (11 charts) |

---

## Data

**Market:** Germany (DE-LU bidding zone) — Europe's largest power market.

**Sources:**

| Source | What We Get | Why |
|--------|------------|-----|
| ENTSO-E | Prices, load, wind, solar, DA forecasts | Official European grid data |
| Open-Meteo | Wind speed (100m), solar radiation, temperature | Drives renewable generation + demand |
| Holidays lib | German federal holidays | Holidays behave like weekends |

**Period:** January 2022 – December 2024 (covers energy crisis + normalization)

Full API endpoint documentation: [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md)

---

## Models

Six models, tested with walk-forward validation (no future data leakage):

| Model | Error (MAE) | Role |
|-------|:-----------:|------|
| Seasonal Naive | 46.1 EUR | Baseline — "repeat last week" |
| DOW-Hour Mean | 103.4 EUR | Historical average for each (day, hour) |
| ElasticNet | 24.7 EUR | Linear regression with regularization |
| LightGBM | 28.4 EUR | Gradient boosting (non-linear patterns) |
| Quantile LightGBM | 26.9 EUR | Provides P10/P50/P90 confidence bands |
| **Ensemble** | **14.2 EUR** | **Combines ElasticNet + LightGBM** |

---

## Trading Signal

```
Fair Value (model's P50 for next week)  vs  Market Price

Signal = (Fair Value - Market) / Uncertainty

> +1.5  →  STRONG BUY
> +0.5  →  BUY
  ±0.5  →  NEUTRAL
< -0.5  →  SELL
< -1.5  →  STRONG SELL
```

Every signal includes:
- **Confidence level** — how sure are we
- **Key drivers** — why the model thinks this (e.g., "wind 38% below average")
- **Invalidation** — what would make us wrong (e.g., "wind revises > 4 GW")

---

## AI / LLM Integration

Five programmatic AI components (Llama 3.3 70B via Groq, free tier):

| Component | What It Does |
|-----------|-------------|
| **QA Rule Generator** | AI reads schema → proposes validation rules → code executes them |
| **Daily Commentary** | AI explains price movements using only verified metrics |
| **Prediction Explainer** | Converts SHAP values into plain English for traders |
| **Error Post-Mortem** | AI explains why the model was wrong on bad days |
| **Daily Trading Brief** | Full HTML report combining everything above |

All prompts, responses, tokens, and latency logged to `outputs/llm_logs/`.

Principle: **AI suggests, code validates.** The AI never touches data directly. Numbers in commentary are cross-checked against input metrics to catch hallucination.

---

## Project Structure

```
├── configs/de_market.yaml       ← All parameters (change without touching code)
├── src/power_forecast/
│   ├── ingestion/               ← ENTSO-E + Open-Meteo data clients
│   ├── quality/                 ← QA engine + HTML report template
│   ├── features/                ← 35 engineered features
│   ├── models/                  ← Baselines + LightGBM + Ensemble + SHAP + Regimes
│   ├── validation/              ← Walk-forward engine + calibration analysis
│   ├── trading/                 ← Signal generation + P&L backtest
│   ├── llm/                     ← All 5 AI components + logging
│   └── reporting/               ← Figure generation
├── tests/                       ← Unit tests (6 passing)
├── notebooks/exploration.ipynb  ← EDA with thinking process (executed, outputs visible)
├── docs/
│   ├── DATA_SOURCES.md          ← API endpoint documentation
│   └── diagrams/                ← Architecture diagrams
├── outputs/                     ← All results, figures, logs
├── Makefile                     ← One-command pipeline
└── .env.example                 ← API key template (real keys in .env, never committed)
```

---

## Honest Limitations

1. **Confidence bands too narrow** — 58% coverage vs 80% target. Fix: conformal calibration.
2. **Spikes underpredicted** — Model detects them but undershoots magnitude by ~72 EUR.
3. **No gas price feature** — TTF is the marginal fuel, would improve stress-regime predictions.
4. **Single weather point** — Production would use gridded data across Germany.
5. **Short test window** — 3 months. Would want 12+ months across different conditions.

---

## Requirements

- Python 3.11+
- ENTSO-E API token (free — [register here](https://transparency.entsoe.eu/))
- Groq API key (free — [register here](https://console.groq.com/))

---

## Tests & Code Quality

```bash
make test    # 6 tests, all passing
make lint    # 0 lint errors (ruff)
```
