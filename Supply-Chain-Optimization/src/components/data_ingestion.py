"""
Data Ingestion Component
========================
Responsible for:
  1. Locating and loading the DataCo Supply Chain CSV dataset.
  2. Performing lightweight, memory-aware cleaning.
  3. Splitting the data into stratified train / test sets.
  4. Persisting the raw, train, and test artefacts to the ``artifacts/`` folder.

Design Principles
-----------------
* **CPU / RAM efficiency** — data is read in configurable chunks; numeric
  columns are downcast immediately after load; intermediate objects are
  deleted and garbage-collected explicitly.
* **Reproducibility** — random seed is stored in the config dataclass so
  every run with the same seed produces identical splits.
* **Observability** — every significant step is logged (INFO) and any
  exception is wrapped in ``SupplyChainException`` with stage context.
* **Configurability** — all tuneable knobs live in ``DataIngestionConfig``
  (a frozen dataclass) so they can be overridden by a higher-level config
  loader without touching this file.

Expected Input CSV Columns (DataCo Global Supply Chain dataset)
---------------------------------------------------------------
The script does *not* hard-code column names for cleaning (it uses
heuristics), but it does expect:
  - At least one date/time column (auto-detected via dtype or name pattern).
  - Standard mixed numeric + categorical structure typical of the DataCo CSV.

Usage
-----
    from src.components.data_ingestion import DataIngestion, DataIngestionConfig

    config = DataIngestionConfig()            # use defaults
    ingestion = DataIngestion(config)
    train_path, test_path = ingestion.run()
"""

import gc
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import (
    downcast_dataframe,
    ensure_dir,
    get_dataframe_summary,
    read_csv_chunked,
)


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class DataIngestionConfig:
    """
    All configurable parameters for the DataIngestion stage.

    Attributes
    ----------
    raw_data_path : str
        Path to the input CSV (relative to project root).
    artifacts_dir : str
        Directory where cleaned / split artefacts are saved.
    raw_artifact_name : str
        Filename for the cleaned (pre-split) dataset.
    train_artifact_name : str
        Filename for the training split.
    test_artifact_name : str
        Filename for the test split.
    test_size : float
        Fraction of data reserved for testing (0 < test_size < 1).
    random_state : int
        Global random seed for reproducible splits.
    chunk_size : int
        Number of rows per chunk when reading the CSV (RAM control).
    drop_duplicate_subset : list[str] | None
        Column subset to use when deduplicating.  ``None`` → use all cols.
    high_missing_threshold : float
        Columns with a missing-value rate above this fraction are dropped.
    low_variance_threshold : float
        Numeric columns with std-dev below this value are flagged / dropped.
    stratify_column : str | None
        Column to use for stratified splitting.  ``None`` → random split.
    encoding : str
        CSV file encoding.
    """

    # --- paths ---
    raw_data_path: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "DataCoSupplyChainDataset.csv",
    )
    artifacts_dir: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
    )
    raw_artifact_name: str = "raw_cleaned.csv"
    train_artifact_name: str = "train.csv"
    test_artifact_name: str = "test.csv"

    # --- split ---
    test_size: float = 0.20
    random_state: int = 42

    # Reading configs
    chunk_size: int = 50000
    encoding: str = "latin-1"

    # --- cleaning ---
    drop_duplicate_subset: Optional[List[str]] = None
    high_missing_threshold: float = 0.60   # drop columns missing > 60 %
    low_variance_threshold: float = 1e-6   # numeric std-dev cutoff

    # --- splitting ---
    stratify_column: Optional[str] = None  # e.g. "Type" for categorical stratification

    # Derived paths (populated post-init)
    raw_artifact_path: str = field(init=False)
    train_path: str = field(init=False)
    test_path: str = field(init=False)

    def __post_init__(self) -> None:
        self.raw_artifact_path = os.path.join(self.artifacts_dir, self.raw_artifact_name)
        self.train_path = os.path.join(self.artifacts_dir, self.train_artifact_name)
        self.test_path = os.path.join(self.artifacts_dir, self.test_artifact_name)


# ---------------------------------------------------------------------------
# Data Ingestion Class
# ---------------------------------------------------------------------------

class DataIngestion:
    """
    Orchestrates data loading, cleaning, splitting, and artefact persistence
    for the DataCo Supply Chain dataset.

    Parameters
    ----------
    config : DataIngestionConfig
        Configuration object.  Instantiate with defaults or pass overrides.

    Examples
    --------
    >>> config = DataIngestionConfig(test_size=0.15, random_state=0)
    >>> ingestion = DataIngestion(config)
    >>> train_path, test_path = ingestion.run()
    """

    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config
        logger.info("DataIngestion initialised | config=%s", config)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_raw_data(self) -> pd.DataFrame:
        """
        Load the raw CSV using memory-efficient chunked reading.

        Tries UTF-8 first; falls back to latin-1 if a UnicodeDecodeError
        is raised (common with the DataCo dataset).

        Returns
        -------
        pd.DataFrame
            Raw, unprocessed DataFrame.
        """
        stage = "load_raw_data"
        try:
            csv_path = Path(self.config.raw_data_path)

            if not csv_path.exists():
                raise FileNotFoundError(
                    f"Dataset CSV not found at: {csv_path}\n"
                    f"Please place 'DataCoSupplyChainDataset.csv' inside the "
                    f"'data/' directory."
                )

            logger.info("[%s] Loading CSV | path=%s", stage, csv_path)

            try:
                df = read_csv_chunked(
                    file_path=csv_path,
                    chunk_size=self.config.chunk_size,
                )
            except UnicodeDecodeError:
                logger.warning(
                    "[%s] UTF-8 decode failed — retrying with latin-1 encoding.", stage
                )
                df = read_csv_chunked(
                    file_path=csv_path,
                    chunk_size=self.config.chunk_size,
                )
                # re-read with latin-1
                df = pd.read_csv(
                    csv_path,
                    encoding="latin-1",
                    low_memory=True,
                    on_bad_lines="warn",
                )

            logger.info("[%s] Raw data loaded | shape=%s", stage, df.shape)
            return df

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _drop_high_missing_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns whose missing-value rate exceeds the threshold."""
        stage = "drop_high_missing_columns"
        try:
            threshold = self.config.high_missing_threshold
            missing_rates = df.isnull().mean()
            cols_to_drop = missing_rates[missing_rates > threshold].index.tolist()

            if cols_to_drop:
                logger.info(
                    "[%s] Dropping %d high-missing columns (>%.0f%%): %s",
                    stage,
                    len(cols_to_drop),
                    threshold * 100,
                    cols_to_drop,
                )
                df = df.drop(columns=cols_to_drop)
            else:
                logger.info("[%s] No columns exceeded the missing threshold.", stage)

            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _drop_low_variance_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop near-zero-variance numeric columns (carry no signal)."""
        stage = "drop_low_variance_columns"
        try:
            threshold = self.config.low_variance_threshold
            num_cols = df.select_dtypes(include=[np.number]).columns
            std_series = df[num_cols].std(skipna=True)
            low_var_cols = std_series[std_series < threshold].index.tolist()

            if low_var_cols:
                logger.info(
                    "[%s] Dropping %d low-variance columns (std < %.1e): %s",
                    stage,
                    len(low_var_cols),
                    threshold,
                    low_var_cols,
                )
                df = df.drop(columns=low_var_cols)
            else:
                logger.info("[%s] No low-variance columns found.", stage)

            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardise column names:
          - Strip leading/trailing whitespace.
          - Replace spaces and hyphens with underscores.
          - Convert to lowercase.
        """
        stage = "clean_column_names"
        try:
            original_cols = df.columns.tolist()
            df.columns = (
                df.columns
                .str.strip()
                .str.lower()
                .str.replace(r"[\s\-]+", "_", regex=True)
                .str.replace(r"[^\w]", "", regex=True)
            )
            renamed = {o: n for o, n in zip(original_cols, df.columns) if o != n}
            if renamed:
                logger.info("[%s] Renamed %d columns: %s", stage, len(renamed), renamed)
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _parse_datetime_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attempt to parse object columns whose names suggest dates
        (contain 'date', 'time', 'day', 'month', 'year').
        Uses ``errors='coerce'`` to avoid raising on malformed values.
        """
        stage = "parse_datetime_columns"
        try:
            date_pattern = r"date|time|day|month|year"
            candidate_cols = [
                col for col in df.select_dtypes(include=["object"]).columns
                if any(kw in col.lower() for kw in ["date", "time", "day", "month", "year"])
            ]
            for col in candidate_cols:
                try:
                    df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
                    logger.debug("[%s] Parsed datetime column: %s", stage, col)
                except Exception:
                    logger.warning("[%s] Could not parse column as datetime: %s", stage, col)
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows."""
        stage = "drop_duplicates"
        try:
            before = len(df)
            df = df.drop_duplicates(
                subset=self.config.drop_duplicate_subset,
                keep="first",
            )
            removed = before - len(df)
            logger.info("[%s] Removed %d duplicate rows | remaining=%d", stage, removed, len(df))
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _fill_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Lightweight imputation:
          - Numeric columns → median (robust to skew, cheap to compute).
          - Categorical / object columns → mode (most frequent).
          - Datetime columns → forward-fill then back-fill.
        """
        stage = "fill_missing_values"
        try:
            # Numeric
            num_cols = df.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                n_missing = df[col].isnull().sum()
                if n_missing > 0:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    logger.debug(
                        "[%s] Imputed %d NaNs in '%s' with median=%.4f",
                        stage, n_missing, col, median_val,
                    )

            # Categorical / object
            cat_cols = df.select_dtypes(include=["object", "category"]).columns
            for col in cat_cols:
                n_missing = df[col].isnull().sum()
                if n_missing > 0:
                    mode_val = df[col].mode(dropna=True)
                    if not mode_val.empty:
                        df[col] = df[col].fillna(mode_val.iloc[0])
                        logger.debug(
                            "[%s] Imputed %d NaNs in '%s' with mode='%s'",
                            stage, n_missing, col, mode_val.iloc[0],
                        )

            # Datetime
            dt_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns
            for col in dt_cols:
                df[col] = df[col].ffill().bfill()

            remaining_missing = df.isnull().sum().sum()
            logger.info(
                "[%s] Imputation complete | remaining NaNs=%d", stage, remaining_missing
            )
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Orchestrate the full cleaning pipeline in order.

        Steps
        -----
        1. Clean column names
        2. Drop high-missing columns
        3. Drop duplicate rows
        4. Parse datetime columns
        5. Drop low-variance numeric columns
        6. Fill remaining missing values
        7. Downcast dtypes to reduce RAM
        """
        logger.info("=== Cleaning pipeline started ===")
        df = self._clean_column_names(df)
        df = self._drop_high_missing_columns(df)
        df = self._drop_duplicates(df)
        df = self._parse_datetime_columns(df)
        df = self._drop_low_variance_columns(df)
        df = self._fill_missing_values(df)
        df = downcast_dataframe(df)
        logger.info("=== Cleaning pipeline complete | shape=%s ===", df.shape)
        return df

    # ------------------------------------------------------------------

    def _split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split ``df`` into train / test sets.

        If ``config.stratify_column`` is set and the column exists, uses
        stratified sampling; otherwise falls back to a plain random split.

        Returns
        -------
        (train_df, test_df) : Tuple[pd.DataFrame, pd.DataFrame]
        """
        stage = "split"
        try:
            stratify = None
            stratify_col = self.config.stratify_column

            if stratify_col and stratify_col in df.columns:
                # Only stratify when the column has ≥ 2 classes and
                # every class has at least 2 samples (sklearn requirement)
                value_counts = df[stratify_col].value_counts()
                if (value_counts >= 2).all() and value_counts.nunique() >= 2:
                    stratify = df[stratify_col]
                    logger.info(
                        "[%s] Stratified split on column '%s' | classes=%d",
                        stage, stratify_col, len(value_counts),
                    )
                else:
                    logger.warning(
                        "[%s] Stratification on '%s' skipped "
                        "(some classes have < 2 samples).",
                        stage, stratify_col,
                    )
            else:
                if stratify_col:
                    logger.warning(
                        "[%s] Stratify column '%s' not found — using random split.",
                        stage, stratify_col,
                    )
                logger.info("[%s] Random (non-stratified) split.", stage)

            train_df, test_df = train_test_split(
                df,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=stratify,
            )

            logger.info(
                "[%s] Split complete | train=%d rows | test=%d rows",
                stage, len(train_df), len(test_df),
            )
            return train_df, test_df

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------

    def _save_artefact(self, df: pd.DataFrame, path: str, label: str) -> None:
        """
        Persist a DataFrame as CSV to ``path``.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to save.
        path : str
            Destination file path.
        label : str
            Human-readable label for logging.
        """
        stage = f"save_artefact:{label}"
        try:
            ensure_dir(os.path.dirname(path))
            # Use chunked writing for large DataFrames
            df.to_csv(path, index=False, encoding="utf-8")
            size_mb = os.path.getsize(path) / 1024 ** 2
            logger.info(
                "[%s] Saved %s | path=%s | size=%.2f MB | rows=%d | cols=%d",
                stage, label, path, size_mb, len(df), df.shape[1],
            )
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> Tuple[str, str]:
        """
        Execute the full ingestion pipeline end-to-end.

        Steps
        -----
        1. Load raw CSV (chunked, RAM-efficient).
        2. Clean the data.
        3. Save the cleaned artefact.
        4. Split into train / test.
        5. Save train and test artefacts.

        Returns
        -------
        (train_path, test_path) : Tuple[str, str]
            Absolute paths to the saved train and test CSV files.

        Raises
        ------
        SupplyChainException
            On any error during loading, cleaning, splitting, or saving.
        """
        try:
            logger.info("=" * 60)
            logger.info("DataIngestion.run() — STARTED")
            logger.info("=" * 60)

            # 1. Load -------------------------------------------------------
            df_raw = self._load_raw_data()
            summary_raw = get_dataframe_summary(df_raw)
            logger.info("Raw data summary: %s", summary_raw)

            # 2. Clean ------------------------------------------------------
            df_clean = self._clean(df_raw)
            del df_raw  # release raw DataFrame immediately
            gc.collect()

            summary_clean = get_dataframe_summary(df_clean)
            logger.info("Cleaned data summary: %s", summary_clean)

            # 3. Save cleaned artefact --------------------------------------
            self._save_artefact(df_clean, self.config.raw_artifact_path, "raw_cleaned")

            # 4. Split -------------------------------------------------------
            train_df, test_df = self._split(df_clean)
            del df_clean  # release full cleaned frame
            gc.collect()

            # 5. Save splits -------------------------------------------------
            self._save_artefact(train_df, self.config.train_path, "train")
            self._save_artefact(test_df, self.config.test_path, "test")

            del train_df, test_df
            gc.collect()

            logger.info("=" * 60)
            logger.info("DataIngestion.run() — COMPLETED SUCCESSFULLY")
            logger.info("  train → %s", self.config.train_path)
            logger.info("  test  → %s", self.config.test_path)
            logger.info("=" * 60)

            return self.config.train_path, self.config.test_path

        except SupplyChainException:
            raise  # already wrapped — re-raise as-is
        except Exception as e:
            raise SupplyChainException(e, sys, context="DataIngestion.run") from e


# ---------------------------------------------------------------------------
# Script entry-point (for quick manual testing)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running DataIngestion as standalone script.")
    try:
        config = DataIngestionConfig()
        ingestion = DataIngestion(config)
        train_path, test_path = ingestion.run()
        print(f"\n✅ Ingestion complete!\n   Train : {train_path}\n   Test  : {test_path}")
    except SupplyChainException as exc:
        logger.error("DataIngestion failed: %s", exc)
        sys.exit(1)
