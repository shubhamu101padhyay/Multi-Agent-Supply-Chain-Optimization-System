"""
MLflow Integration Utilities
=============================
Centralised helpers that every training component can import to log
experiments, parameters, metrics, and model artefacts to MLflow.

Tracking URI  : ``mlruns/`` (local filesystem, relative to project root)
Experiments   : one experiment per pipeline stage (name passed by caller)

Usage
-----
    from src.pipeline.mlflow_utils import MLflowLogger

    with MLflowLogger("demand_forecasting", params={"epochs": 10}) as mlf:
        # ... training logic ...
        mlf.log_metrics({"rmse": 0.45, "mae": 0.31})
        mlf.log_artifact("/path/to/model.pth")

Design Notes
------------
* Wraps mlflow in a context manager so the run is always properly ended.
* All calls are **no-ops** if mlflow is not installed (graceful degradation).
* Uses ``autolog=False`` — all logging is explicit and controlled.
* Flattens nested dicts before calling mlflow (mlflow only accepts flat key→scalar).
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# ── Locate project root (Supply-Chain-Optimization/) ─────────────────────────
_HERE = Path(__file__).resolve().parent        # src/pipeline/
_ROOT = _HERE.parent.parent                    # Supply-Chain-Optimization/
MLRUNS_URI = str(_ROOT / "mlruns")
# ─────────────────────────────────────────────────────────────────────────────

try:
    import mlflow
    import mlflow.sklearn
    import mlflow.pytorch
    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False

from src.logger import logger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten(d: Dict, prefix: str = "", sep: str = ".") -> Dict[str, Any]:
    """
    Recursively flatten a nested dict into dot-separated key→scalar pairs.

    Only scalar values (int, float, str, bool) are kept.
    Lists and complex objects are converted to their string repr.

    Examples
    --------
    >>> _flatten({"a": {"b": 1}, "c": 2.0})
    {"a.b": 1, "c": 2.0}
    """
    out: Dict[str, Any] = {}
    for k, v in d.items():
        full_key = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, prefix=full_key, sep=sep))
        elif isinstance(v, (int, float, bool, str)):
            out[full_key] = v
        elif isinstance(v, list):
            out[full_key] = str(v)[:250]   # truncate long lists
        else:
            out[full_key] = str(v)[:250]
    return out


def _safe_metrics(metrics: Dict) -> Dict[str, float]:
    """Return only float-castable entries from metrics dict."""
    safe: Dict[str, float] = {}
    for k, v in metrics.items():
        try:
            safe[k] = float(v)
        except (TypeError, ValueError):
            pass
    return safe


# ---------------------------------------------------------------------------
# Context-Manager Logger
# ---------------------------------------------------------------------------

class MLflowLogger:
    """
    Context manager that wraps an MLflow run for a single pipeline stage.

    Parameters
    ----------
    experiment_name : str
        MLflow experiment name (created if it doesn't exist).
    run_name : str | None
        Human-readable name for this specific run.
    params : dict | None
        Hyper-parameters / config to log on entry.
    tracking_uri : str
        Path to the local ``mlruns/`` directory.
    tags : dict | None
        Arbitrary string tags attached to the run.

    Examples
    --------
    >>> with MLflowLogger("anomaly_detection", params=cfg) as mlf:
    ...     model = train()
    ...     mlf.log_metrics({"auc": 0.91})
    ...     mlf.log_artifact(model_path)
    """

    def __init__(
        self,
        experiment_name: str,
        run_name:        Optional[str]        = None,
        params:          Optional[Dict]       = None,
        tracking_uri:    str                  = MLRUNS_URI,
        tags:            Optional[Dict[str, str]] = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name        = run_name or experiment_name
        self.params          = params or {}
        self.tracking_uri    = tracking_uri
        self.tags            = tags or {}
        self._run            = None
        self._active         = False

    # ------------------------------------------------------------------

    def __enter__(self) -> "MLflowLogger":
        if not _MLFLOW_AVAILABLE:
            logger.warning("MLflow not installed — skipping experiment tracking.")
            return self
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)

            default_tags = {
                "project":   "supply_chain_optimization",
                "component": self.experiment_name,
                **self.tags,
            }
            self._run    = mlflow.start_run(run_name=self.run_name, tags=default_tags)
            self._active = True

            # Log flattened params
            flat_params = _flatten(self.params)
            if flat_params:
                # MLflow accepts max 500 params per batch; chunk if needed
                items = list(flat_params.items())
                for i in range(0, len(items), 100):
                    mlflow.log_params(dict(items[i:i + 100]))

            logger.info(
                "[MLflow] Run started | experiment='%s' | run_id=%s",
                self.experiment_name,
                self._run.info.run_id,
            )
        except Exception as exc:
            logger.warning("[MLflow] Failed to start run: %s", exc)
            self._active = False
        return self

    # ------------------------------------------------------------------

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            status = "FAILED" if exc_type is not None else "FINISHED"
            mlflow.end_run(status=status)
            logger.info(
                "[MLflow] Run ended | status=%s | run_id=%s",
                status,
                self._run.info.run_id if self._run else "unknown",
            )
        except Exception as exc:
            logger.warning("[MLflow] Failed to end run: %s", exc)

    # ------------------------------------------------------------------
    # Logging helpers (all no-ops when MLflow unavailable / run inactive)
    # ------------------------------------------------------------------

    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step:    Optional[int] = None,
    ) -> None:
        """Log scalar metrics to the active run."""
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            safe = _safe_metrics(_flatten(metrics))
            if safe:
                mlflow.log_metrics(safe, step=step)
            logger.debug("[MLflow] Logged %d metrics.", len(safe))
        except Exception as exc:
            logger.warning("[MLflow] log_metrics failed: %s", exc)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single scalar metric."""
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            mlflow.log_metric(key, float(value), step=step)
        except Exception as exc:
            logger.warning("[MLflow] log_metric(%s) failed: %s", key, exc)

    def log_artifact(self, path: str, artifact_subdir: Optional[str] = None) -> None:
        """Upload a local file or directory as a run artefact."""
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            p = Path(path)
            if p.is_file():
                mlflow.log_artifact(str(p), artifact_path=artifact_subdir)
                logger.debug("[MLflow] Artifact logged: %s", path)
            elif p.is_dir():
                mlflow.log_artifacts(str(p), artifact_path=artifact_subdir)
                logger.debug("[MLflow] Artifact dir logged: %s", path)
            else:
                logger.warning("[MLflow] Artefact path not found: %s", path)
        except Exception as exc:
            logger.warning("[MLflow] log_artifact(%s) failed: %s", path, exc)

    def log_sklearn_model(self, model: Any, artifact_path: str = "model") -> None:
        """Log a scikit-learn model with MLflow's native sklearn flavour."""
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            mlflow.sklearn.log_model(model, artifact_path=artifact_path)
            logger.debug("[MLflow] sklearn model logged to '%s'.", artifact_path)
        except Exception as exc:
            logger.warning("[MLflow] log_sklearn_model failed: %s", exc)

    def log_pytorch_model(
        self,
        model: Any,
        artifact_path:  str = "model",
        input_example:  Any = None,
    ) -> None:
        """Log a PyTorch model (state-dict + architecture) with the pytorch flavour."""
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            mlflow.pytorch.log_model(
                model,
                artifact_path = artifact_path,
                input_example = input_example,
            )
            logger.debug("[MLflow] PyTorch model logged to '%s'.", artifact_path)
        except Exception as exc:
            logger.warning("[MLflow] log_pytorch_model failed: %s", exc)

    def log_epoch_metrics(self, history: List[Dict], metric_keys: List[str]) -> None:
        """Log per-epoch metrics as a time series (one mlflow step per epoch)."""
        if not self._active or not _MLFLOW_AVAILABLE:
            return
        try:
            for record in history:
                epoch = int(record.get("epoch", 0))
                step_metrics = {k: float(record[k]) for k in metric_keys if k in record}
                if step_metrics:
                    mlflow.log_metrics(step_metrics, step=epoch)
            logger.debug("[MLflow] Logged %d epoch metric records.", len(history))
        except Exception as exc:
            logger.warning("[MLflow] log_epoch_metrics failed: %s", exc)

    @property
    def run_id(self) -> Optional[str]:
        """Active MLflow run ID, or None if no run is active."""
        if self._run is not None:
            return self._run.info.run_id
        return None

    @property
    def available(self) -> bool:
        """True if MLflow is installed and a run is active."""
        return _MLFLOW_AVAILABLE and self._active
