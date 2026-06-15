"""SHAP-based model explainability.

Generates waterfall plots explaining individual predictions
and global feature importance based on Shapley values.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)

FIGURE_DIR = Path(__file__).parent.parent.parent.parent / "outputs" / "figures"


class SHAPExplainer:
    """SHAP-based explanation of LightGBM predictions."""

    def __init__(self, model, feature_names: list[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(model)

    def explain_single_prediction(
        self,
        X_single: np.ndarray,
        actual_price: float | None = None,
        prediction: float | None = None,
        title: str = "Price Forecast Explanation",
        output_path: Path | None = None,
    ) -> Path:
        """Generate a waterfall plot for a single prediction."""
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)

        # Get SHAP values for this single prediction
        X_df = pd.DataFrame([X_single], columns=self.feature_names)
        shap_values = self.explainer.shap_values(X_df)

        # Create explanation object
        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=self.explainer.expected_value,
            data=X_single,
            feature_names=self.feature_names,
        )

        # Plot waterfall
        fig, ax = plt.subplots(figsize=(10, 8))
        plt.title(title, fontsize=13, fontweight="bold", pad=20)
        shap.plots.waterfall(explanation, max_display=12, show=False)

        if actual_price is not None and prediction is not None:
            error = prediction - actual_price
            label = f"Prediction: {prediction:.1f} | Actual: {actual_price:.1f} | Error: {error:+.1f} EUR/MWh"
            plt.figtext(0.5, 0.01, label, ha="center", fontsize=10, style="italic")

        output_path = output_path or FIGURE_DIR / "fig7_shap_waterfall.png"
        plt.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info("Saved SHAP waterfall to %s", output_path)
        return output_path

    def explain_global(
        self,
        X: np.ndarray,
        max_samples: int = 500,
        output_path: Path | None = None,
    ) -> Path:
        """Generate SHAP summary plot (beeswarm) for global importance."""
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)

        # Sample for speed if dataset is large
        if len(X) > max_samples:
            indices = np.random.default_rng(42).choice(len(X), max_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X

        X_df = pd.DataFrame(X_sample, columns=self.feature_names)
        shap_values = self.explainer.shap_values(X_df)

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_df,
            max_display=15,
            show=False,
            plot_size=(10, 8),
        )
        plt.title("SHAP Feature Impact on Price Prediction", fontsize=13, fontweight="bold")
        plt.tight_layout()

        output_path = output_path or FIGURE_DIR / "fig8_shap_summary.png"
        plt.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close()
        logger.info("Saved SHAP summary plot to %s", output_path)
        return output_path

    def get_top_drivers(self, X_single: np.ndarray, top_n: int = 5) -> list[dict]:
        """Get top-N features driving a single prediction."""
        X_df = pd.DataFrame([X_single], columns=self.feature_names)
        shap_values = self.explainer.shap_values(X_df)[0]

        # Sort by absolute SHAP value
        sorted_indices = np.argsort(np.abs(shap_values))[::-1][:top_n]

        drivers = []
        for idx in sorted_indices:
            drivers.append({
                "feature": self.feature_names[idx],
                "shap_value": round(float(shap_values[idx]), 2),
                "feature_value": round(float(X_single[idx]), 2),
                "direction": "increases price" if shap_values[idx] > 0 else "decreases price",
            })

        return drivers
