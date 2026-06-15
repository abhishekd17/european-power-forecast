"""Command-line interface for the European Power Forecast pipeline."""

import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler

from power_forecast.config import load_config, load_env

console = Console()
PROJECT_ROOT = Path(__file__).parent.parent.parent


def setup_logging(verbose: bool = False):
    """Configure logging with rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging")
def main(verbose: bool):
    """European Power Fair Value Forecasting Pipeline."""
    setup_logging(verbose)


@main.command()
def fetch():
    """Fetch data from ENTSO-E and Open-Meteo APIs."""
    config = load_config()
    env = load_env()

    console.print("[bold blue]Stage 1: Data Ingestion[/bold blue]")

    from power_forecast.ingestion.entsoe import EntsoeIngestion
    from power_forecast.ingestion.weather import WeatherIngestion

    # Fetch ENTSO-E data
    console.print("  Fetching ENTSO-E data (prices, load, generation)...")
    entsoe = EntsoeIngestion(config, env)
    entsoe_df = entsoe.fetch_all()
    console.print(f"  [green]✓[/green] ENTSO-E: {len(entsoe_df)} rows, {len(entsoe_df.columns)} columns")

    # Fetch weather data
    console.print("  Fetching Open-Meteo weather data...")
    weather = WeatherIngestion(config)
    weather_df = weather.fetch_all()
    console.print(f"  [green]✓[/green] Weather: {len(weather_df)} rows")

    # Merge into master dataset
    master = entsoe_df.merge(weather_df, on="timestamp", how="left")
    master = master.sort_values("timestamp").reset_index(drop=True)

    output_path = PROJECT_ROOT / "data" / "processed" / "master_dataset.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(output_path, index=False)
    console.print(f"  [green]✓[/green] Master dataset: {len(master)} rows → {output_path}")


@main.command()
def qa():
    """Run data quality checks (including LLM-generated rules)."""
    config = load_config()
    env = load_env()

    console.print("[bold blue]Stage 2: Data Quality[/bold blue]")

    import pandas as pd

    from power_forecast.llm.qa_generator import QARuleGenerator
    from power_forecast.quality.checks import DataQualityEngine

    master_path = PROJECT_ROOT / "data" / "processed" / "master_dataset.parquet"
    if not master_path.exists():
        console.print("[red]Master dataset not found. Run 'fetch' first.[/red]")
        sys.exit(1)

    df = pd.read_parquet(master_path)
    console.print(f"  Loaded {len(df)} rows for QA")

    # Run hardcoded checks
    engine = DataQualityEngine(config)
    results = engine.run_all_checks(df)
    console.print(f"  [green]✓[/green] Ran {len(results)} hardcoded checks")

    # Generate and run LLM rules
    console.print("  Generating LLM-based QA rules...")
    qa_gen = QARuleGenerator(config, env)
    llm_rules = qa_gen.generate_rules(df)
    console.print(f"  [green]✓[/green] LLM proposed {len(llm_rules)} rules")

    llm_results = engine.execute_llm_rules(df, llm_rules)
    console.print(f"  [green]✓[/green] Executed LLM rules: {len(llm_results)} results")

    # Generate report
    output_dir = PROJECT_ROOT / "outputs"
    report_path = engine.generate_report(output_dir)
    console.print(f"  [green]✓[/green] QA report: {report_path}")

    # Summary
    errors = sum(1 for r in engine.results if r.severity == "error" and not r.passed)
    warnings = sum(1 for r in engine.results if r.severity == "warning" and not r.passed)
    console.print(f"\n  Summary: {errors} errors, {warnings} warnings, {len(engine.results)} total checks")


@main.command()
def train():
    """Train models with walk-forward validation."""
    config = load_config()

    console.print("[bold blue]Stage 3: Model Training & Validation[/bold blue]")

    import pandas as pd

    from power_forecast.features.engineering import FeatureEngineer
    from power_forecast.validation.backtest import WalkForwardValidator

    master_path = PROJECT_ROOT / "data" / "processed" / "master_dataset.parquet"
    if not master_path.exists():
        console.print("[red]Master dataset not found. Run 'fetch' first.[/red]")
        sys.exit(1)

    df = pd.read_parquet(master_path)
    console.print(f"  Loaded {len(df)} rows")

    # Feature engineering
    console.print("  Engineering features...")
    fe = FeatureEngineer(config)
    df_features = fe.build_features(df)
    feature_cols = fe.get_feature_columns(df_features)
    console.print(f"  [green]✓[/green] {len(feature_cols)} features created")

    # Drop rows with NaN target
    df_features = df_features.dropna(subset=["price_eur_mwh"]).reset_index(drop=True)

    # Walk-forward validation
    console.print("  Running walk-forward backtest (this may take a few minutes)...")
    validator = WalkForwardValidator(config)
    results_df = validator.run_backtest(df_features, feature_cols)

    # Save results
    output_path = PROJECT_ROOT / "outputs" / "backtest_results.csv"
    results_df.to_csv(output_path, index=False)
    console.print(f"  [green]✓[/green] Results saved to {output_path}")

    # Print summary
    summary = validator.summary_by_model()
    console.print("\n  [bold]Model Performance Summary:[/bold]")
    console.print(summary.to_string())

    # Save features for later use
    features_path = PROJECT_ROOT / "data" / "processed" / "features_dataset.parquet"
    df_features.to_parquet(features_path, index=False)


@main.command()
def forecast():
    """Generate forecasts and trading signals."""
    config = load_config()
    env = load_env()

    console.print("[bold blue]Stage 4: Forecast & Trading Signals[/bold blue]")

    import numpy as np
    import pandas as pd

    from power_forecast.features.engineering import FeatureEngineer
    from power_forecast.llm.commentary import CommentaryGenerator
    from power_forecast.models.forecasters import LightGBMForecaster, QuantileLightGBM
    from power_forecast.trading.signal import SignalGenerator

    features_path = PROJECT_ROOT / "data" / "processed" / "features_dataset.parquet"
    if not features_path.exists():
        console.print("[red]Features dataset not found. Run 'train' first.[/red]")
        sys.exit(1)

    df = pd.read_parquet(features_path)
    fe = FeatureEngineer(config)
    feature_cols = fe.get_feature_columns(df)

    # Split into train and hold-out test
    test_start = pd.Timestamp(config.data.test_start, tz="UTC")
    train_df = df[df["timestamp"] < test_start].copy()
    test_df = df[df["timestamp"] >= test_start].copy()

    console.print(f"  Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    # Train final models on full training data
    X_train = train_df[feature_cols].values
    y_train = train_df["price_eur_mwh"].values
    X_test = test_df[feature_cols].values

    # Remove NaN rows
    valid_train = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train)
    X_train_clean = X_train[valid_train]
    y_train_clean = y_train[valid_train]

    valid_test = ~np.isnan(X_test).any(axis=1)
    X_test_clean = X_test[valid_test]
    test_timestamps = test_df[valid_test]["timestamp"].values

    # Train quantile LightGBM for prediction intervals
    console.print("  Training quantile LightGBM...")
    val_size = max(168, int(len(X_train_clean) * 0.1))
    X_tr, X_val = X_train_clean[:-val_size], X_train_clean[-val_size:]
    y_tr, y_val = y_train_clean[:-val_size], y_train_clean[-val_size:]

    qlgbm = QuantileLightGBM(config)
    qlgbm.fit(X_tr, y_tr, X_val, y_val)
    q_preds = qlgbm.predict(X_test_clean)

    # Build forecast DataFrame
    forecasts = pd.DataFrame({
        "timestamp": test_timestamps,
        "p10": q_preds[0.1],
        "p50": q_preds[0.5],
        "p90": q_preds[0.9],
    })
    console.print(f"  [green]✓[/green] Generated {len(forecasts)} hourly forecasts")

    # Feature importance from point model
    lgbm = LightGBMForecaster(config)
    lgbm.fit(X_tr, y_tr, X_val, y_val)
    importance = lgbm.feature_importance(feature_cols)
    importance.to_csv(PROJECT_ROOT / "outputs" / "feature_importance.csv", index=False)

    # Generate trading signals
    console.print("  Generating trading signals...")
    signal_gen = SignalGenerator(config)
    actuals = test_df[["timestamp", "price_eur_mwh"]].copy()
    signals = signal_gen.generate_signals(forecasts, actuals, test_df)
    signals_df = signal_gen.signals_to_dataframe(signals)
    signals_df.to_csv(PROJECT_ROOT / "outputs" / "trading_signals.csv", index=False)
    console.print(f"  [green]✓[/green] Generated {len(signals)} trading signals")

    # Generate LLM commentary for last day
    console.print("  Generating AI commentary...")
    commentary_gen = CommentaryGenerator(config, env)
    last_day = test_df["timestamp"].dt.date.iloc[-1]
    last_day_mask = test_df["timestamp"].dt.date == last_day
    if last_day_mask.any():
        day_prices = test_df[last_day_mask]["price_eur_mwh"]
        day_features = test_df[last_day_mask]
        forecast_val = forecasts[forecasts["timestamp"].isin(test_df[last_day_mask]["timestamp"])]["p50"].mean()

        commentary = commentary_gen.generate_commentary(
            date=str(last_day),
            prices=day_prices,
            features=day_features,
            forecast_value=forecast_val if not np.isnan(forecast_val) else day_prices.mean(),
            signal_action=signals[-1].action if signals else "NEUTRAL",
            signal_confidence=signals[-1].confidence if signals else "MEDIUM",
        )
        console.print(f"\n  [bold]AI Commentary ({last_day}):[/bold]")
        console.print(f"  {commentary['commentary']}")

    # Save submission.csv
    submission = pd.DataFrame({
        "id": pd.to_datetime(forecasts["timestamp"]).dt.strftime("%Y-%m-%d_%H"),
        "y_pred": forecasts["p50"].values,
    })
    submission.to_csv(PROJECT_ROOT / "outputs" / "submission.csv", index=False)
    console.print(f"  [green]✓[/green] submission.csv: {len(submission)} predictions")


@main.command()
def report():
    """Generate figures and final report."""
    load_config()  # Validate config is parseable

    console.print("[bold blue]Stage 5: Report Generation[/bold blue]")

    import pandas as pd

    from power_forecast.reporting.figures import (
        plot_feature_importance,
        plot_model_comparison,
        plot_price_distribution,
        plot_residual_load_vs_price,
        plot_walk_forward_performance,
    )

    features_path = PROJECT_ROOT / "data" / "processed" / "features_dataset.parquet"
    backtest_path = PROJECT_ROOT / "outputs" / "backtest_results.csv"
    importance_path = PROJECT_ROOT / "outputs" / "feature_importance.csv"

    if not features_path.exists():
        console.print("[red]Features dataset not found. Run 'train' first.[/red]")
        sys.exit(1)

    df = pd.read_parquet(features_path)
    console.print(f"  Loaded feature dataset: {len(df)} rows")

    # Plot price distribution
    plot_price_distribution(df)
    console.print("  [green]✓[/green] Figure: Price distribution")

    # Plot residual load vs price
    if "residual_load_mw" in df.columns:
        valid = df.dropna(subset=["residual_load_mw", "price_eur_mwh"])
        plot_residual_load_vs_price(valid)
        console.print("  [green]✓[/green] Figure: Residual load vs price")

    # Plot walk-forward performance
    if backtest_path.exists():
        results = pd.read_csv(backtest_path)
        plot_walk_forward_performance(results)
        console.print("  [green]✓[/green] Figure: Walk-forward performance")

        # Model comparison
        summary = results.groupby("model").agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
        )
        plot_model_comparison(summary)
        console.print("  [green]✓[/green] Figure: Model comparison")

    # Feature importance
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        plot_feature_importance(importance)
        console.print("  [green]✓[/green] Figure: Feature importance")

    console.print("\n  [bold green]All figures saved to outputs/figures/[/bold green]")


@main.command()
def all():
    """Run the complete pipeline end-to-end."""
    console.print("[bold magenta]═══ European Power Fair Value Pipeline ═══[/bold magenta]\n")

    from click.testing import CliRunner
    runner = CliRunner()

    for cmd in [fetch, qa, train, forecast, report]:
        result = runner.invoke(cmd, catch_exceptions=False)
        if result.output:
            console.print(result.output)
        console.print()

    console.print("[bold green]═══ Pipeline Complete ═══[/bold green]")


if __name__ == "__main__":
    main()
