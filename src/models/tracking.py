"""
Experiment tracking helpers (Task 5.7 - model deployment tracking).

Every run records: code version, start/end time, source, parameters, metrics
(including loss convergence per boosting iteration) and output artefacts.
"""

import hashlib
import subprocess
from pathlib import Path
from typing import Dict, Optional

import mlflow

from ..utils.logger import LoggerMixin


def code_version(root: Optional[Path] = None) -> str:
    """Git commit if available, otherwise a short hash of the ``src`` tree."""
    root = Path(root or Path(__file__).resolve().parents[2])
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        digest = hashlib.sha1()
        for path in sorted((root / "src").rglob("*.py")):
            digest.update(path.read_bytes())
        return "src-" + digest.hexdigest()[:10]


class RunTracker(LoggerMixin):
    """Thin MLflow wrapper that stamps every run with code version and source."""

    def __init__(self, experiment: str = "tellco_satisfaction", tracking_uri: Optional[str] = None):
        import os

        self.tracking_uri = (
            tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
        )
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(experiment)
        self.version = code_version()

    def log_run(
        self,
        name: str,
        params: Dict,
        metrics: Dict[str, float],
        curves: Optional[Dict[str, list]] = None,
        artifacts: Optional[list] = None,
        model=None,
        source: str = "src/pipeline.py",
    ) -> str:
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({"code_version": self.version, "source": source})
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for metric, values in (curves or {}).items():
                for step, value in enumerate(values):
                    mlflow.log_metric(metric, float(value), step=step)
            for path in artifacts or []:
                mlflow.log_artifact(str(path))
            if model is not None:
                try:
                    # The model was trained in this process, so the one tree type that
                    # scikit-learn ensembles serialize is trusted explicitly (MLflow >= 3).
                    mlflow.sklearn.log_model(
                        model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"]
                    )
                except TypeError:  # older MLflow without skops serialization
                    mlflow.sklearn.log_model(model, "model")
            self.logger.info(f"MLflow run '{name}' -> {run.info.run_id}")
            return run.info.run_id
