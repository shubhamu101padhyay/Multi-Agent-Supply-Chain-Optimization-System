"""
Anomaly Detection Component
============================
Detects **late-delivery risks** and **shipping anomalies** in supply-chain
order data using scikit-learn's ``IsolationForest``.

Why IsolationForest?
--------------------
* Unsupervised — no labelled anomaly dataset required.
* O(n log n) training complexity — scales to 100 k+ rows on a single CPU.
* Memory-efficient — uses a forest of shallow trees; configurable ``n_estimators``
  controls the RAM/accuracy trade-off.
* Produces a continuous *anomaly score* (lower → more anomalous) in addition
  to binary {-1, +1} predictions, enabling threshold tuning post-training.

Inputs
------
* ``artifacts/train_transformed.npy`` — transformed feature matrix from
  ``DataTransformation``.
* ``artifacts/test_transformed.npy``  — test feature matrix.
* ``artifacts/transformation_metadata.json`` — feature names, shape info.

Outputs
-------
* ``artifacts/anomaly_model.pkl``           — fitted IsolationForest.
* ``artifacts/anomaly_scores_train.npy``    — raw anomaly scores (train).
* ``artifacts/anomaly_scores_test.npy``     — raw anomaly scores (test).
* ``artifacts/anomaly_flags_test.npy``      — binary flags: 1=anomaly, 0=normal.
* ``artifacts/anomaly_metrics.json``        — evaluation metrics + config snapshot.

Usage
-----
    from src.components.anomaly_detection import AnomalyDetection, AnomalyDetectionConfig

    config = AnomalyDetectionConfig()
    detector = AnomalyDetection(config)
    result   = detector.run()
    print(result.n_anomalies_test)
"""

import gc
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import ensure_dir, load_json, load_object, save_json, save_object


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _artifacts_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AnomalyDetectionConfig:
    """
    Configurable knobs for the AnomalyDetection stage.

    Attributes
    ----------
    train_arr_path : str
        Path to ``train_transformed.npy``.
    test_arr_path : str
        Path to ``test_transformed.npy``.
    metadata_path : str
        Path to ``transformation_metadata.json``.
    model_path : str
        Destination for the serialised IsolationForest.
    scores_train_path : str
        Destination for raw anomaly scores on the training set.
    scores_test_path : str
        Destination for raw anomaly scores on the test set.
    flags_test_path : str
        Destination for binary anomaly flags on the test set.
    metrics_path : str
        Destination for the metrics JSON artefact.
    contamination : float | "auto"
        Expected proportion of anomalies.  ``"auto"`` lets sklearn decide
        (threshold = score at the training-set minimum).  For supply-chain
        data a value of 0.05–0.10 is typical.
    n_estimators : int
        Number of isolation trees.  100–200 is sufficient for most datasets.
    max_samples : int | "auto"
        Sub-sample size per tree.  ``"auto"`` uses min(256, n_samples).
        Lower values speed up training at the cost of some accuracy.
    max_features : float
        Fraction of features used per tree (1.0 = all features).
    random_state : int
        Global random seed.
    n_jobs : int
        Number of parallel jobs.  -1 = all cores; set to 1 for strict
        single-CPU environments.
    anomaly_score_threshold : float | None
        Custom decision threshold on the raw score (decision_function output).
        If ``None``, the IsolationForest's built-in threshold is used.
    """

    # --- paths ---
    train_arr_path: str = os.path.join(_artifacts_dir(), "train_transformed.npy")
    test_arr_path: str = os.path.join(_artifacts_dir(), "test_transformed.npy")
    metadata_path: str = os.path.join(_artifacts_dir(), "transformation_metadata.json")
    model_path: str = os.path.join(_artifacts_dir(), "anomaly_model.pkl")
    scores_train_path: str = os.path.join(_artifacts_dir(), "anomaly_scores_train.npy")
    scores_test_path: str = os.path.join(_artifacts_dir(), "anomaly_scores_test.npy")
    flags_test_path: str = os.path.join(_artifacts_dir(), "anomaly_flags_test.npy")
    metrics_path: str = os.path.join(_artifacts_dir(), "anomaly_metrics.json")

    # --- model hyper-parameters ---
    contamination: Any = 0.05        # 5 % of orders flagged as anomalous
    n_estimators: int = 100          # 100 trees — fast, RAM-light
    max_samples: Any = "auto"        # min(256, n_samples) per tree
    max_features: float = 1.0        # use all features
    random_state: int = 42
    n_jobs: int = -1                 # use all available CPU cores

    # --- decision ---
    anomaly_score_threshold: Optional[float] = None  # None → use built-in


# ---------------------------------------------------------------------------
# Result Container
# ---------------------------------------------------------------------------

@dataclass
class AnomalyDetectionResult:
    """
    Immutable result bag returned by ``AnomalyDetection.run()``.

    Attributes
    ----------
    n_anomalies_train : int
        Count of anomalies flagged in the training set.
    n_anomalies_test : int
        Count of anomalies flagged in the test set.
    anomaly_rate_train : float
        Fraction of training samples flagged as anomalies.
    anomaly_rate_test : float
        Fraction of test samples flagged as anomalies.
    scores_test : np.ndarray
        Raw anomaly decision scores (higher = more normal).
    flags_test : np.ndarray
        Binary array: 1 = anomaly, 0 = normal.
    metrics : dict
        Evaluation metrics dictionary.
    model_path : str
        Path to the saved model pickle.
    """

    n_anomalies_train: int
    n_anomalies_test: int
    anomaly_rate_train: float
    anomaly_rate_test: float
    scores_test: np.ndarray
    flags_test: np.ndarray
    metrics: Dict[str, Any]
    model_path: str


# ---------------------------------------------------------------------------
# Main Class
# ---------------------------------------------------------------------------

class AnomalyDetection:
    """
    Trains and evaluates an IsolationForest anomaly detector on the
    transformed supply-chain feature matrix.

    Parameters
    ----------
    config : AnomalyDetectionConfig
        Configuration object.

    Examples
    --------
    >>> detector = AnomalyDetection(AnomalyDetectionConfig())
    >>> result = detector.run()
    >>> print(f"Anomaly rate: {result.anomaly_rate_test:.2%}")
    """

    def __init__(self, config: AnomalyDetectionConfig) -> None:
        self.config = config
        logger.info("AnomalyDetection initialised.")
        logger.debug("Config: %s", config)

    # ------------------------------------------------------------------
    # Internal: Data Loading
    # ------------------------------------------------------------------

    def _load_arrays(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Load the pre-transformed feature arrays and metadata produced by
        ``DataTransformation``.

        Returns
        -------
        (X_train, X_test, metadata) : tuple
        """
        stage = "load_arrays"
        try:
            for path_attr, label in [
                ("train_arr_path", "train_transformed.npy"),
                ("test_arr_path", "test_transformed.npy"),
            ]:
                p = getattr(self.config, path_attr)
                if not Path(p).exists():
                    raise FileNotFoundError(
                        f"Transformed array not found: {p}\n"
                        "Run DataTransformation first."
                    )

            X_train = np.load(self.config.train_arr_path, allow_pickle=False)
            X_test  = np.load(self.config.test_arr_path,  allow_pickle=False)

            logger.info(
                "[%s] Arrays loaded | X_train=%s | X_test=%s | dtype=%s",
                stage, X_train.shape, X_test.shape, X_train.dtype,
            )

            # Load metadata (optional — for feature names)
            metadata: Dict = {}
            if Path(self.config.metadata_path).exists():
                metadata = load_json(self.config.metadata_path)
                logger.info("[%s] Metadata loaded | features=%d",
                            stage, metadata.get("n_features_out", "?"))
            else:
                logger.warning("[%s] Metadata file not found — skipping.", stage)

            return X_train, X_test, metadata
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Preprocessing Guard
    # ------------------------------------------------------------------

    def _sanitise_array(self, arr: np.ndarray, label: str) -> np.ndarray:
        """
        Replace NaN / Inf values that can cause IsolationForest to crash.

        Parameters
        ----------
        arr : np.ndarray
        label : str  — ``"train"`` / ``"test"`` for logging.

        Returns
        -------
        np.ndarray  — sanitised copy (no mutation of original).
        """
        stage = f"sanitise_array:{label}"
        try:
            n_nan = np.isnan(arr).sum()
            n_inf = np.isinf(arr).sum()

            if n_nan == 0 and n_inf == 0:
                logger.info("[%s] No NaN/Inf found in %s array.", stage, label)
                return arr

            logger.warning(
                "[%s] Found %d NaN and %d Inf values in %s array — replacing.",
                stage, n_nan, n_inf, label,
            )
            arr = arr.copy()
            col_medians = np.nanmedian(arr, axis=0)
            # Replace each bad cell with the column median
            nan_mask = ~np.isfinite(arr)
            inds = np.where(nan_mask)
            arr[inds] = np.take(col_medians, inds[1])
            logger.info("[%s] Sanitisation complete.", stage)
            return arr
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Model Training
    # ------------------------------------------------------------------

    def _train_model(self, X_train: np.ndarray) -> IsolationForest:
        """
        Instantiate and fit an IsolationForest on ``X_train``.

        Returns
        -------
        IsolationForest  — fitted model.
        """
        stage = "train_model"
        try:
            logger.info(
                "[%s] Training IsolationForest | n_estimators=%d | contamination=%s"
                " | max_samples=%s | n_jobs=%d",
                stage,
                self.config.n_estimators,
                self.config.contamination,
                self.config.max_samples,
                self.config.n_jobs,
            )

            model = IsolationForest(
                n_estimators=self.config.n_estimators,
                contamination=self.config.contamination,
                max_samples=self.config.max_samples,
                max_features=self.config.max_features,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs,
                warm_start=False,
            )

            t0 = time.perf_counter()
            model.fit(X_train)
            elapsed = time.perf_counter() - t0

            logger.info(
                "[%s] Training complete | elapsed=%.2f s | offset_=%.6f",
                stage, elapsed, model.offset_,
            )
            return model
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Scoring & Flagging
    # ------------------------------------------------------------------

    def _score_and_flag(
        self,
        model: IsolationForest,
        X: np.ndarray,
        label: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute anomaly *scores* and binary *flags* for an array ``X``.

        ``decision_function`` returns higher values for inliers (normal) and
        lower / negative values for outliers (anomalies).

        ``predict`` returns +1 for inliers and -1 for outliers; we remap to
        {0=normal, 1=anomaly} for clarity.

        Parameters
        ----------
        model : IsolationForest
        X : np.ndarray
        label : str

        Returns
        -------
        (scores, flags) : (np.ndarray, np.ndarray)
            ``scores`` — continuous decision scores.
            ``flags``  — binary array: 1=anomaly, 0=normal.
        """
        stage = f"score_and_flag:{label}"
        try:
            scores = model.decision_function(X)   # shape (n,) — higher = more normal

            if self.config.anomaly_score_threshold is not None:
                # Custom threshold: flag when score < threshold
                flags = (scores < self.config.anomaly_score_threshold).astype(np.int8)
                logger.info(
                    "[%s] Custom threshold=%.4f applied.",
                    stage, self.config.anomaly_score_threshold,
                )
            else:
                # Built-in threshold: predict() returns -1 for anomalies
                raw_preds = model.predict(X)          # +1 or -1
                flags = (raw_preds == -1).astype(np.int8)  # 1=anomaly, 0=normal

            n_anomalies = int(flags.sum())
            rate = n_anomalies / max(len(flags), 1)

            logger.info(
                "[%s] %s | n=%d | anomalies=%d (%.2f%%) | "
                "score_min=%.4f | score_max=%.4f | score_mean=%.4f",
                stage, label.upper(), len(X),
                n_anomalies, rate * 100,
                float(scores.min()), float(scores.max()), float(scores.mean()),
            )
            return scores, flags
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Evaluation Metrics
    # ------------------------------------------------------------------

    def _compute_metrics(
        self,
        scores_train: np.ndarray,
        scores_test: np.ndarray,
        flags_train: np.ndarray,
        flags_test: np.ndarray,
        X_train: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """
        Compute a rich set of evaluation metrics.

        Since anomaly detection is unsupervised (no ground-truth labels), we
        compute:
          - Distribution statistics of the anomaly scores.
          - Top-N features with the highest mean anomaly score magnitude
            (proxy for "which features drive anomalies").
          - Synthetic evaluation: treat the top-contamination-% as "true
            anomalies" and evaluate against a 50th-percentile threshold split
            to produce precision/recall/F1/AUC as indicative numbers.

        Parameters
        ----------
        scores_train : np.ndarray
        scores_test  : np.ndarray
        flags_train  : np.ndarray
        flags_test   : np.ndarray
        X_train      : np.ndarray  — used for per-feature importance proxy.
        feature_names : list[str]

        Returns
        -------
        dict — metrics ready for JSON serialisation.
        """
        stage = "compute_metrics"
        try:
            # --- Score distribution ---
            def _stats(arr: np.ndarray, lbl: str) -> Dict[str, float]:
                return {
                    f"{lbl}_mean":   float(np.mean(arr)),
                    f"{lbl}_std":    float(np.std(arr)),
                    f"{lbl}_min":    float(np.min(arr)),
                    f"{lbl}_p25":    float(np.percentile(arr, 25)),
                    f"{lbl}_p50":    float(np.percentile(arr, 50)),
                    f"{lbl}_p75":    float(np.percentile(arr, 75)),
                    f"{lbl}_max":    float(np.max(arr)),
                }

            metrics: Dict[str, Any] = {
                "n_train": int(len(scores_train)),
                "n_test":  int(len(scores_test)),
                "n_anomalies_train": int(flags_train.sum()),
                "n_anomalies_test":  int(flags_test.sum()),
                "anomaly_rate_train": float(flags_train.mean()),
                "anomaly_rate_test":  float(flags_test.mean()),
                **_stats(scores_train, "score_train"),
                **_stats(scores_test,  "score_test"),
            }

            # --- Synthetic precision / recall / F1 / AUC (indicative) ---
            # We treat predicted flags_test as predictions and use a
            # score-rank-based "ground truth" (top contamination-% of lowest
            # scores are labelled as true anomalies) to yield numeric metrics.
            try:
                contamination_rate = (
                    self.config.contamination
                    if isinstance(self.config.contamination, float)
                    else flags_test.mean()
                )
                n_true_anom = max(1, int(len(scores_test) * contamination_rate))
                # Label as "true anomaly" the n_true_anom rows with lowest scores
                threshold_score = np.sort(scores_test)[n_true_anom - 1]
                y_true_synth = (scores_test <= threshold_score).astype(np.int8)

                metrics["synthetic_precision"] = float(
                    precision_score(y_true_synth, flags_test, zero_division=0)
                )
                metrics["synthetic_recall"] = float(
                    recall_score(y_true_synth, flags_test, zero_division=0)
                )
                metrics["synthetic_f1"] = float(
                    f1_score(y_true_synth, flags_test, zero_division=0)
                )
                # AUC-ROC using continuous scores (inverted: lower score → more anomalous)
                metrics["synthetic_auc_roc"] = float(
                    roc_auc_score(y_true_synth, -scores_test)
                )
                metrics["synthetic_avg_precision"] = float(
                    average_precision_score(y_true_synth, -scores_test)
                )
                logger.info(
                    "[%s] Synthetic metrics | P=%.4f | R=%.4f | F1=%.4f | AUC=%.4f",
                    stage,
                    metrics["synthetic_precision"],
                    metrics["synthetic_recall"],
                    metrics["synthetic_f1"],
                    metrics["synthetic_auc_roc"],
                )
            except Exception as metric_err:
                logger.warning("[%s] Synthetic metric computation failed: %s", stage, metric_err)

            # --- Per-feature anomaly contribution (proxy) ---
            # For each feature, compare mean absolute value in anomalies vs. normals
            if len(feature_names) == X_train.shape[1]:
                anom_mask  = flags_train.astype(bool)
                norm_mask  = ~anom_mask
                feature_importance: List[Dict] = []
                for i, fname in enumerate(feature_names[:X_train.shape[1]]):
                    anom_mean = float(np.mean(np.abs(X_train[anom_mask, i]))) if anom_mask.any() else 0.0
                    norm_mean = float(np.mean(np.abs(X_train[norm_mask, i]))) if norm_mask.any() else 0.0
                    diff = anom_mean - norm_mean
                    feature_importance.append({
                        "feature": fname,
                        "anomaly_mean_abs": round(anom_mean, 6),
                        "normal_mean_abs":  round(norm_mean, 6),
                        "delta": round(diff, 6),
                    })
                # Sort by absolute delta — most discriminative features first
                feature_importance.sort(key=lambda x: abs(x["delta"]), reverse=True)
                metrics["top_15_anomaly_features"] = feature_importance[:15]
                logger.info(
                    "[%s] Top anomaly feature: %s (delta=%.4f)",
                    stage,
                    feature_importance[0]["feature"] if feature_importance else "N/A",
                    feature_importance[0]["delta"] if feature_importance else 0.0,
                )

            return metrics
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Save Arrays
    # ------------------------------------------------------------------

    def _save_array(self, arr: np.ndarray, path: str, label: str) -> None:
        """Persist a NumPy array to ``.npy`` format."""
        stage = f"save_array:{label}"
        try:
            ensure_dir(os.path.dirname(path))
            np.save(path, arr)
            size_kb = os.path.getsize(path) / 1024
            logger.info(
                "[%s] Saved %s | shape=%s | size=%.1f KB | path=%s",
                stage, label, arr.shape, size_kb, path,
            )
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> AnomalyDetectionResult:
        """
        Execute the full anomaly-detection pipeline end-to-end.

        Steps
        -----
        1. Load transformed arrays + metadata.
        2. Sanitise NaN / Inf values.
        3. Train IsolationForest on the *full* training set.
        4. Score + flag both train and test sets.
        5. Compute evaluation metrics (distribution stats, synthetic P/R/F1/AUC,
           per-feature anomaly contribution).
        6. Persist:
               - ``anomaly_model.pkl``
               - ``anomaly_scores_train.npy`` / ``anomaly_scores_test.npy``
               - ``anomaly_flags_test.npy``
               - ``anomaly_metrics.json``
        7. Return ``AnomalyDetectionResult``.

        Returns
        -------
        AnomalyDetectionResult

        Raises
        ------
        SupplyChainException  — on any pipeline error.
        """
        try:
            logger.info("=" * 60)
            logger.info("AnomalyDetection.run() — STARTED")
            logger.info("=" * 60)

            # 1. Load -------------------------------------------------------
            X_train, X_test, metadata = self._load_arrays()
            feature_names: List[str] = metadata.get("feature_names_out", [])

            # 2. Sanitise ---------------------------------------------------
            X_train = self._sanitise_array(X_train, "train")
            X_test  = self._sanitise_array(X_test,  "test")

            # 3. Train ------------------------------------------------------
            model = self._train_model(X_train)

            # 4. Score + flag -----------------------------------------------
            scores_train, flags_train = self._score_and_flag(model, X_train, "train")
            scores_test,  flags_test  = self._score_and_flag(model, X_test,  "test")

            # 5. Metrics ----------------------------------------------------
            logger.info("=== Computing evaluation metrics ===")
            metrics = self._compute_metrics(
                scores_train, scores_test,
                flags_train,  flags_test,
                X_train, feature_names,
            )

            # Release large arrays after metrics
            del X_train
            gc.collect()

            # 6. Persist ----------------------------------------------------
            logger.info("=== Saving artefacts ===")
            save_object(self.config.model_path, model)
            self._save_array(scores_train, self.config.scores_train_path, "anomaly_scores_train")
            self._save_array(scores_test,  self.config.scores_test_path,  "anomaly_scores_test")
            self._save_array(flags_test,   self.config.flags_test_path,   "anomaly_flags_test")

            # Attach config snapshot to metrics before saving
            metrics["config"] = {
                "n_estimators":  self.config.n_estimators,
                "contamination": str(self.config.contamination),
                "max_samples":   str(self.config.max_samples),
                "max_features":  self.config.max_features,
                "random_state":  self.config.random_state,
                "threshold_override": str(self.config.anomaly_score_threshold),
            }
            save_json(self.config.metrics_path, metrics)

            # 7. Build result -----------------------------------------------
            result = AnomalyDetectionResult(
                n_anomalies_train  = int(flags_train.sum()),
                n_anomalies_test   = int(flags_test.sum()),
                anomaly_rate_train = float(flags_train.mean()),
                anomaly_rate_test  = float(flags_test.mean()),
                scores_test        = scores_test,
                flags_test         = flags_test,
                metrics            = metrics,
                model_path         = self.config.model_path,
            )

            logger.info("=" * 60)
            logger.info("AnomalyDetection.run() — COMPLETED SUCCESSFULLY")
            logger.info("  Anomalies (train): %d / %d (%.2f%%)",
                        result.n_anomalies_train,
                        len(scores_train),
                        result.anomaly_rate_train * 100)
            logger.info("  Anomalies (test) : %d / %d (%.2f%%)",
                        result.n_anomalies_test,
                        len(scores_test),
                        result.anomaly_rate_test * 100)
            logger.info("  Model saved      : %s", self.config.model_path)
            logger.info("=" * 60)

            # 8. MLflow logging --------------------------------------------
            try:
                from src.pipeline.mlflow_utils import MLflowLogger
                mlf_params = {
                    "n_estimators":       self.config.n_estimators,
                    "contamination":      str(self.config.contamination),
                    "max_samples":        str(self.config.max_samples),
                    "max_features":       self.config.max_features,
                    "random_state":       self.config.random_state,
                    "n_jobs":             self.config.n_jobs,
                }
                mlf_metrics = {
                    "n_anomalies_train":   result.n_anomalies_train,
                    "n_anomalies_test":    result.n_anomalies_test,
                    "anomaly_rate_train":  result.anomaly_rate_train,
                    "anomaly_rate_test":   result.anomaly_rate_test,
                }
                # Add any scalar entries from the computed metrics dict
                for k, v in metrics.items():
                    if isinstance(v, (int, float)) and k != "config":
                        mlf_metrics[k] = float(v)

                with MLflowLogger(
                    "anomaly_detection",
                    run_name = "IsolationForest",
                    params   = mlf_params,
                ) as mlf:
                    mlf.log_metrics(mlf_metrics)
                    mlf.log_sklearn_model(model, artifact_path="isolation_forest")
                    mlf.log_artifact(self.config.model_path)
                    mlf.log_artifact(self.config.metrics_path)
            except Exception as _mlf_err:
                logger.warning("MLflow logging skipped: %s", _mlf_err)

            return result

        except SupplyChainException:
            raise
        except Exception as e:
            raise SupplyChainException(e, sys, context="AnomalyDetection.run") from e


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running AnomalyDetection as standalone script.")
    try:
        config  = AnomalyDetectionConfig()
        detector = AnomalyDetection(config)
        result   = detector.run()
        print(
            f"\nAnomaly Detection Complete\n"
            f"  Train anomalies : {result.n_anomalies_train} ({result.anomaly_rate_train:.2%})\n"
            f"  Test  anomalies : {result.n_anomalies_test} ({result.anomaly_rate_test:.2%})\n"
            f"  Model saved     : {result.model_path}"
        )
    except SupplyChainException as exc:
        logger.error("AnomalyDetection failed: %s", exc)
        sys.exit(1)
