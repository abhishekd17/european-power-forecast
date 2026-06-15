"""Figure generation for the forecasting pipeline.

Produces publication-quality charts for the submission report.
"""

import logging
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FIGURE_DIR = Path(__file__).parent.parent.parent.parent / "outputs" / "figures"


def setup_style():
    """Configure matplotlib style for professional output."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "figure.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
    })


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.Series,
    model_name: str,
    output_path: Path | None = None,
) -> Path:
    """Plot actual vs predicted prices over time."""
    setup_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})

    # Top: Actual vs Predicted
    ax = axes[0]
    ax.plot(timestamps, y_true, label="Actual", color="#2c3e50", linewidth=0.8, alpha=0.8)
    ax.plot(timestamps, y_pred, label=f"Predicted ({model_name})", color="#e74c3c", linewidth=0.8, alpha=0.8)
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title(f"Day-Ahead Price: Actual vs {model_name} Forecast")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))

    # Bottom: Residuals
    ax = axes[1]
    residuals = y_true - y_pred
    ax.bar(timestamps, residuals, color=np.where(residuals > 0, "#27ae60", "#e74c3c"), alpha=0.6, width=0.04)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Error (EUR/MWh)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    plt.tight_layout()
    output_path = output_path or FIGURE_DIR / "fig1_actual_vs_predicted.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 15,
    output_path: Path | None = None,
) -> Path:
    """Plot top-N feature importance from LightGBM."""
    setup_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    top = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top)), top["importance"].values, color="#3498db", alpha=0.8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values)
    ax.set_xlabel("Feature Importance (split count)")
    ax.set_title("Top Features Driving Day-Ahead Price Forecast")
    ax.invert_yaxis()

    plt.tight_layout()
    output_path = output_path or FIGURE_DIR / "fig2_feature_importance.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path


def plot_residual_load_vs_price(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Scatter plot showing merit-order relationship: residual load vs price."""
    setup_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    scatter = ax.scatter(
        df["residual_load_mw"] / 1000,
        df["price_eur_mwh"],
        c=df["hour_local"],
        cmap="twilight",
        alpha=0.3,
        s=5,
    )

    ax.set_xlabel("Residual Load (GW)")
    ax.set_ylabel("Day-Ahead Price (EUR/MWh)")
    ax.set_title("Merit Order Effect: Residual Load vs Price (colored by hour)")
    ax.axhline(0, color="red", linestyle="--", linewidth=0.5, label="Zero price line")

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Hour of Day (CET)")
    ax.legend()

    plt.tight_layout()
    output_path = output_path or FIGURE_DIR / "fig3_residual_load_vs_price.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path


def plot_walk_forward_performance(
    results_df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Plot MAE over time for each model across walk-forward folds."""
    setup_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6))

    models = results_df["model"].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    for model, color in zip(models, colors):
        model_data = results_df[results_df["model"] == model]
        ax.plot(model_data["fold"], model_data["mae"], label=model, color=color, marker="o", markersize=3)

    ax.set_xlabel("Walk-Forward Fold")
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.set_title("Model Performance Across Walk-Forward Folds")
    ax.legend(loc="upper right")

    plt.tight_layout()
    output_path = output_path or FIGURE_DIR / "fig4_walk_forward_performance.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path


def plot_model_comparison(
    summary_df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Bar chart comparing model MAE and RMSE."""
    setup_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(summary_df))
    width = 0.35

    ax.bar(x - width/2, summary_df["mae_mean"], width, label="MAE", color="#3498db", alpha=0.8,
           yerr=summary_df["mae_std"], capsize=4)
    ax.bar(x + width/2, summary_df["rmse_mean"], width, label="RMSE", color="#e74c3c", alpha=0.8,
           yerr=summary_df["rmse_std"], capsize=4)

    ax.set_xlabel("Model")
    ax.set_ylabel("Error (EUR/MWh)")
    ax.set_title("Model Comparison: MAE and RMSE (±1 std across folds)")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df.index, rotation=30, ha="right")
    ax.legend()

    plt.tight_layout()
    output_path = output_path or FIGURE_DIR / "fig5_model_comparison.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path


def plot_price_distribution(
    df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Price distribution with peak/off-peak breakdown."""
    setup_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax = axes[0]
    ax.hist(df["price_eur_mwh"].dropna(), bins=100, color="#3498db", alpha=0.7, edgecolor="none")
    ax.axvline(0, color="red", linestyle="--", linewidth=1, label="Zero price")
    ax.set_xlabel("Price (EUR/MWh)")
    ax.set_ylabel("Frequency")
    ax.set_title("DA Price Distribution (2022-2024)")
    ax.legend()

    # Hourly profile
    ax = axes[1]
    hourly_mean = df.groupby("hour_local")["price_eur_mwh"].mean()
    hourly_q25 = df.groupby("hour_local")["price_eur_mwh"].quantile(0.25)
    hourly_q75 = df.groupby("hour_local")["price_eur_mwh"].quantile(0.75)

    ax.fill_between(hourly_q25.index, hourly_q25.values, hourly_q75.values, alpha=0.3, color="#3498db")
    ax.plot(hourly_mean.index, hourly_mean.values, color="#2c3e50", linewidth=2)
    ax.axvspan(8, 20, alpha=0.1, color="orange", label="Peak hours")
    ax.set_xlabel("Hour of Day (CET)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Average Hourly Price Profile")
    ax.legend()

    plt.tight_layout()
    output_path = output_path or FIGURE_DIR / "fig6_price_distribution.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path
