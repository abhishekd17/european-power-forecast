"""Advanced forecasting models: ElasticNet, LightGBM, Quantile, Ensemble."""

import logging
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from power_forecast.config import PipelineConfig

logger = logging.getLogger(__name__)


class ElasticNetForecaster:
    """Regularised linear regression with L1+L2 penalty."""

    def __init__(self, alpha: float = 0.1, l1_ratio: float = 0.5):
        self.name = "elasticnet"
        self.model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit model with feature scaling."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with scaling applied."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


class LightGBMForecaster:
    """Gradient boosted trees for point forecasting."""

    def __init__(self, config: PipelineConfig):
        self.name = "lightgbm"
        self.config = config
        self.model: Optional[lgb.LGBMRegressor] = None

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train LightGBM with optional early stopping on validation set."""
        params = self.config.models.lightgbm
        self.model = lgb.LGBMRegressor(
            n_estimators=params.n_estimators,
            learning_rate=params.learning_rate,
            max_depth=params.max_depth,
            min_child_samples=params.min_child_samples,
            subsample=params.subsample,
            colsample_bytree=params.colsample_bytree,
            random_state=42,
            verbosity=-1,
        )

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["callbacks"] = [lgb.early_stopping(params.early_stopping_rounds, verbose=False)]

        self.model.fit(X, y, **fit_params)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate point predictions."""
        return self.model.predict(X)

    def feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        """Return feature importance ranking."""
        importance = self.model.feature_importances_
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)


class QuantileLightGBM:
    """LightGBM with quantile regression for prediction intervals."""

    def __init__(self, config: PipelineConfig):
        self.name = "quantile_lgbm"
        self.config = config
        self.models: dict[float, lgb.LGBMRegressor] = {}

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train separate models for each quantile."""
        params = self.config.models.lightgbm
        quantiles = self.config.models.quantiles

        for q in quantiles:
            logger.info("Training quantile model for q=%.2f", q)
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=params.n_estimators,
                learning_rate=params.learning_rate,
                max_depth=params.max_depth,
                min_child_samples=params.min_child_samples,
                subsample=params.subsample,
                colsample_bytree=params.colsample_bytree,
                random_state=42,
                verbosity=-1,
            )

            fit_params = {}
            if X_val is not None and y_val is not None:
                fit_params["eval_set"] = [(X_val, y_val)]
                fit_params["callbacks"] = [lgb.early_stopping(params.early_stopping_rounds, verbose=False)]

            model.fit(X, y, **fit_params)
            self.models[q] = model

        return self

    def predict(self, X: np.ndarray) -> dict[float, np.ndarray]:
        """Return predictions for all quantiles."""
        return {q: model.predict(X) for q, model in self.models.items()}

    def predict_intervals(self, X: np.ndarray) -> pd.DataFrame:
        """Return predictions as DataFrame with P10, P50, P90 columns."""
        preds = self.predict(X)
        return pd.DataFrame({
            f"p{int(q*100)}": pred for q, pred in preds.items()
        })


class StackingEnsemble:
    """Stacking ensemble combining ElasticNet and LightGBM predictions."""

    def __init__(self):
        self.name = "stacking_ensemble"
        self.meta_model = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, predictions: dict[str, np.ndarray], y: np.ndarray):
        """Fit meta-learner on out-of-fold predictions from base models."""
        X_meta = np.column_stack([predictions[name] for name in sorted(predictions.keys())])
        X_scaled = self.scaler.fit_transform(X_meta)
        self.meta_model.fit(X_scaled, y)
        self.is_fitted = True
        logger.info("Ensemble weights: %s", dict(zip(sorted(predictions.keys()), self.meta_model.coef_)))
        return self

    def predict(self, predictions: dict[str, np.ndarray]) -> np.ndarray:
        """Combine base model predictions using meta-learner."""
        X_meta = np.column_stack([predictions[name] for name in sorted(predictions.keys())])
        X_scaled = self.scaler.transform(X_meta)
        return self.meta_model.predict(X_scaled)
