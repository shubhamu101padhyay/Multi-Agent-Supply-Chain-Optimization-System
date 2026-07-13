"""
Utilities Module
================
Shared helper functions used across the Supply Chain Optimization project.

Includes:
  - File I/O helpers (pickle, JSON, YAML, CSV)
  - Memory-efficient DataFrame operations
  - Path management utilities
  - Type-checking / validation helpers

All functions log their actions and raise ``SupplyChainException`` on failure.
"""

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.exception import SupplyChainException
from src.logger import logger


# ---------------------------------------------------------------------------
# Path / Directory Utilities
# ---------------------------------------------------------------------------

def ensure_dir(path: Union[str, Path]) -> str:
    """
    Create ``path`` (and all parent directories) if they do not already exist.

    Parameters
    ----------
    path : str | Path
        Directory path to create.

    Returns
    -------
    str
        The resolved absolute path string.
    """
    try:
        abs_path = str(Path(path).resolve())
        os.makedirs(abs_path, exist_ok=True)
        logger.debug("Directory ensured: %s", abs_path)
        return abs_path
    except Exception as e:
        raise SupplyChainException(e, sys, context="ensure_dir") from e


# ---------------------------------------------------------------------------
# Pickle / Object Serialisation
# ---------------------------------------------------------------------------

def save_object(file_path: Union[str, Path], obj: Any) -> None:
    """
    Serialize ``obj`` to a pickle file at ``file_path``.

    Parameters
    ----------
    file_path : str | Path
        Destination pickle file path.
    obj : Any
        Python object to serialise.
    """
    try:
        file_path = Path(file_path)
        ensure_dir(file_path.parent)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Object saved → %s", file_path)
    except Exception as e:
        raise SupplyChainException(e, sys, context="save_object") from e


def load_object(file_path: Union[str, Path]) -> Any:
    """
    Deserialize a pickle file from ``file_path``.

    Parameters
    ----------
    file_path : str | Path
        Source pickle file path.

    Returns
    -------
    Any
        The deserialized Python object.
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Pickle file not found: {file_path}")
        with open(file_path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Object loaded ← %s", file_path)
        return obj
    except Exception as e:
        raise SupplyChainException(e, sys, context="load_object") from e


# ---------------------------------------------------------------------------
# JSON Helpers
# ---------------------------------------------------------------------------

def save_json(file_path: Union[str, Path], data: Dict) -> None:
    """Write a dictionary to a JSON file (UTF-8, pretty-printed)."""
    try:
        file_path = Path(file_path)
        ensure_dir(file_path.parent)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False, default=str)
        logger.info("JSON saved → %s", file_path)
    except Exception as e:
        raise SupplyChainException(e, sys, context="save_json") from e


def load_json(file_path: Union[str, Path]) -> Dict:
    """Read a JSON file and return its contents as a dict."""
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"JSON file not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("JSON loaded ← %s", file_path)
        return data
    except Exception as e:
        raise SupplyChainException(e, sys, context="load_json") from e


# ---------------------------------------------------------------------------
# DataFrame Helpers
# ---------------------------------------------------------------------------

def read_csv_chunked(
    file_path: Union[str, Path],
    chunk_size: int = 50_000,
    dtype: Optional[Dict[str, Any]] = None,
    usecols: Optional[List[str]] = None,
    encoding: str = "latin-1",
) -> pd.DataFrame:
    """
    Read a large CSV file in chunks and concatenate.

    Provides a lower-memory way to load wide datasets compared to reading the
    full file size.

    Parameters
    ----------
    file_path : str | Path
        Path to the CSV file.
    chunk_size : int
        Number of rows per chunk (default 50 000).
    dtype : dict, optional
        Column-level dtype overrides passed to ``pd.read_csv``.
    usecols : list[str], optional
        Subset of columns to load (reduces RAM when the CSV is very wide).
    encoding : str, optional
        File encoding. Defaults to latin-1 to handle DataCo.

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame.
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"CSV not found: {file_path}")

        logger.info("Reading CSV in chunks | file=%s | chunk_size=%d", file_path, chunk_size)

        chunks: List[pd.DataFrame] = []
        reader = pd.read_csv(
            file_path,
            chunksize=chunk_size,
            dtype=dtype,
            usecols=usecols,
            low_memory=True,  # infer per-chunk dtypes — less RAM
            encoding=encoding,
            on_bad_lines="warn",
        )
        for i, chunk in enumerate(reader):
            chunks.append(chunk)
            logger.debug("Chunk %d loaded | rows=%d", i, len(chunk))

        df = pd.concat(chunks, ignore_index=True)
        del chunks  # free chunk list immediately
        logger.info("CSV fully loaded | shape=%s", df.shape)
        return df
    except Exception as e:
        raise SupplyChainException(e, sys, context="read_csv_chunked") from e


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce DataFrame memory footprint by downcasting numeric columns and
    converting low-cardinality object columns to ``category``.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (mutated in-place for efficiency).

    Returns
    -------
    pd.DataFrame
        The downcasted DataFrame (same object, returned for chaining).
    """
    try:
        initial_mb = df.memory_usage(deep=True).sum() / 1024 ** 2

        # Downcast integer columns
        int_cols = df.select_dtypes(include=["int64", "int32"]).columns
        df[int_cols] = df[int_cols].apply(pd.to_numeric, downcast="integer")

        # Downcast float columns
        float_cols = df.select_dtypes(include=["float64", "float32"]).columns
        df[float_cols] = df[float_cols].apply(pd.to_numeric, downcast="float")

        # Convert low-cardinality object columns to category
        obj_cols = df.select_dtypes(include=["object"]).columns
        for col in obj_cols:
            n_unique = df[col].nunique()
            if n_unique / max(len(df), 1) < 0.5:  # <50% unique → category
                df[col] = df[col].astype("category")

        final_mb = df.memory_usage(deep=True).sum() / 1024 ** 2
        saved_pct = (1 - final_mb / initial_mb) * 100 if initial_mb > 0 else 0
        logger.info(
            "Downcast complete | before=%.2f MB | after=%.2f MB | saved=%.1f%%",
            initial_mb,
            final_mb,
            saved_pct,
        )
        return df
    except Exception as e:
        raise SupplyChainException(e, sys, context="downcast_dataframe") from e


def get_dataframe_summary(df: pd.DataFrame) -> Dict:
    """
    Return a lightweight summary dict for a DataFrame (useful for logging
    and artifact metadata without printing the whole frame).

    Returns
    -------
    dict
        Keys: rows, columns, dtypes_summary, missing_pct_top5, memory_mb.
    """
    try:
        missing = df.isnull().mean().mul(100).round(2)
        top5_missing = missing.nlargest(5).to_dict()

        return {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "dtypes_summary": df.dtypes.astype(str).value_counts().to_dict(),
            "missing_pct_top5": top5_missing,
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 ** 2, 3),
        }
    except Exception as e:
        raise SupplyChainException(e, sys, context="get_dataframe_summary") from e


# ---------------------------------------------------------------------------
# Metric Helpers
# ---------------------------------------------------------------------------

def evaluate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute common regression metrics.

    Returns
    -------
    dict
        Keys: rmse, mae, r2, mape (Mean Absolute Percentage Error).
    """
    try:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        # MAPE — guard against zero denominators
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else float("nan")

        metrics = {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}
        logger.debug("Regression metrics: %s", metrics)
        return metrics
    except Exception as e:
        raise SupplyChainException(e, sys, context="evaluate_regression_metrics") from e

# Alias for backwards compatibility / tests
regression_metrics = evaluate_regression_metrics
