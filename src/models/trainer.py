"""
Model training and tracking with MLflow.
"""

from datetime import datetime
from typing import Any, Dict, Optional

import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

import mlflow

from ..utils.logger import LoggerMixin


class ModelTrainer(LoggerMixin):
    """
    Handle model training with MLflow tracking.
    """

    def __init__(
        self, experiment_name: str = "tellco_analysis", tracking_uri: Optional[str] = None
    ):
        """
        Initialize model trainer.

        Args:
            experiment_name: Name of MLflow experiment
        """
        self.experiment_name = experiment_name

        # Tracking URI: argument > MLFLOW_TRACKING_URI env var > local file store
        import os

        self.tracking_uri = (
            tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
        )
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(self.tracking_uri)

        # Create or get experiment
        self.experiment_id = self._setup_experiment()

    def _setup_experiment(self) -> str:
        """Set up MLflow experiment."""
        experiment = self.client.get_experiment_by_name(self.experiment_name)

        if experiment is None:
            experiment_id = self.client.create_experiment(self.experiment_name)
            self.logger.info(f"Created new experiment: {self.experiment_name}")
        else:
            experiment_id = experiment.experiment_id
            self.logger.info(f"Using existing experiment: {self.experiment_name}")

        return experiment_id

    def train_and_track(
        self,
        model,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        params: Dict[str, Any],
        model_name: str,
    ) -> Dict[str, Any]:
        """
        Train model and track with MLflow.

        Args:
            model: Model instance
            X_train: Training features
            X_test: Test features
            y_train: Training target
            y_test: Test target
            params: Model parameters
            model_name: Name of the model

        Returns:
            Dictionary with model and metrics
        """
        with mlflow.start_run(experiment_id=self.experiment_id) as run:
            # Log parameters
            mlflow.log_params(params)

            # Log tags
            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("training_time", datetime.now().isoformat())

            # Train model
            model.fit(X_train, y_train)

            # Make predictions
            y_pred = model.predict(X_test)

            # Calculate metrics
            from sklearn.metrics import (
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )

            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            # Log metrics
            mlflow.log_metrics({"mse": mse, "rmse": rmse, "mae": mae, "r2": r2})

            # Log model
            mlflow.sklearn.log_model(model, model_name)

            # Log feature importance if available
            if hasattr(model, "feature_importances_"):
                importance = pd.DataFrame(
                    {
                        "feature": X_train.columns,
                        "importance": model.feature_importances_,
                    }
                )
                importance.to_csv(f"{model_name}_feature_importance.csv", index=False)
                mlflow.log_artifact(f"{model_name}_feature_importance.csv")

            self.logger.info(f"Model trained. Run ID: {run.info.run_id}")

            return {
                "run_id": run.info.run_id,
                "model": model,
                "predictions": y_pred,
                "metrics": {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2},
            }

    def log_kmeans_model(
        self,
        model,
        metrics: Dict[str, Any],
        model_name: str,
        data: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        Log KMeans model to MLflow.

        Args:
            model: KMeans model instance
            metrics: Dictionary of metrics
            model_name: Name of the model
            data: Optional data to log as artifact

        Returns:
            Run ID
        """
        with mlflow.start_run(experiment_id=self.experiment_id) as run:
            mlflow.set_tag("model_type", "kmeans")
            mlflow.set_tag("model_name", model_name)

            # Log parameters
            mlflow.log_params(
                {
                    "n_clusters": model.n_clusters,
                    "random_state": model.random_state,
                    "n_init": model.n_init,
                }
            )

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model
            mlflow.sklearn.log_model(model, model_name)

            # Log data if provided
            if data is not None:
                data.to_csv(f"{model_name}_data.csv", index=False)
                mlflow.log_artifact(f"{model_name}_data.csv")

            self.logger.info(f"KMeans model logged. Run ID: {run.info.run_id}")
            return run.info.run_id

    def get_best_model(self, metric: str = "r2", ascending: bool = False) -> Dict[str, Any]:
        """
        Get the best model based on a metric.

        Args:
            metric: Metric to optimize
            ascending: Whether to sort in ascending order

        Returns:
            Dictionary with best model information
        """
        runs = self.client.search_runs(
            experiment_ids=[self.experiment_id],
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
        )

        if runs:
            best_run = runs[0]
            self.logger.info(
                f"Best model run: {best_run.info.run_id} with {metric}={best_run.data.metrics.get(metric, 'N/A')}"
            )

            return {
                "run_id": best_run.info.run_id,
                "metrics": best_run.data.metrics,
                "params": best_run.data.params,
            }

        return None
