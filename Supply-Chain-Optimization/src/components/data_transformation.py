"""
Data Transformation Component
==============================
Responsible for:
  1. Reading train and test CSVs produced by ``DataIngestion``.
  2. Resolving any residual missing values after ingestion.
  3. Dropping leaky / ID-like columns that should never be features.
  4. Auto-detecting + applying the right encoder per categorical column:
       - Low-cardinality nominals  → OrdinalEncoder  (≤ threshold)
       - High-cardinality nominals → rare-label grouping + OrdinalEncoder
       - Known ordinal columns     → explicitly ordered OrdinalEncoder
  5. Scaling all retained numerical features with RobustScaler
     (robust to the extreme outliers common in supply-chain data).
  6. Exporting the fitted sklearn ``ColumnTransformer`` as
     ``artifacts/preprocessor.pkl`` via ``src.utils.save_object``.
  7. Saving the transformed NumPy arrays as
     ``artifacts/train_transformed.npy`` and
     ``artifacts/test_transformed.npy``.
  8. Persisting transformation metadata (column lists, schema) as
     ``artifacts/transformation_metadata.json``.

Design Principles
-----------------
* **No data leakage** — the ``ColumnTransformer`` is *fit only on training
  data* and then applied to the test set (``transform`` only).
* **CPU / RAM efficiency** — uses sparse output where possible, converts
  scipy sparse → dense lazily, and deletes intermediates with ``gc.collect()``.
* **Resilience** — every stage is wrapped in ``SupplyChainException`` with a
  descriptive context label so the full call-chain is visible in the log.
* **Configurability** — all tuneable knobs live in
  ``DataTransformationConfig``; callers can override without touching logic.

Usage
-----
    from src.components.data_transformation import (
        DataTransformation,
        DataTransformationConfig,
    )

    config = DataTransformationConfig()
    transformer = DataTransformation(config)
    result = transformer.run()        # DataTransformationResult
"""

import gc
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import (
    ensure_dir,
    get_dataframe_summary,
    load_object,
    read_csv_chunked,
    save_json,
    save_object,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _artifacts_dir() -> str:
    """Return the absolute path to the ``artifacts/`` directory."""
    return os.path.join(
        os.path.dirname(  # Supply-Chain-Optimization/
            os.path.dirname(  # src/
                os.path.dirname(os.path.abspath(__file__))  # components/
            )
        ),
        "artifacts",
    )


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class DataTransformationConfig:
    """
    All configurable knobs for the DataTransformation stage.

    Attributes
    ----------
    train_path : str
        Path to ``train.csv`` produced by DataIngestion.
    test_path : str
        Path to ``test.csv`` produced by DataIngestion.
    preprocessor_path : str
        Where to save the fitted ``ColumnTransformer`` pickle.
    train_arr_path : str
        Where to save the transformed training array (.npy).
    test_arr_path : str
        Where to save the transformed test array (.npy).
    metadata_path : str
        Where to save the transformation metadata JSON.
    target_column : str
        Name of the target/label column (excluded from features).
    drop_columns : list[str]
        Columns to drop before transformation (IDs, leaky columns, raw dates).
    categorical_columns : list[str]
        Explicit list of categorical feature columns.  If empty, the component
        will auto-detect object / category columns.
    numerical_columns : list[str]
        Explicit list of numerical feature columns.  If empty, auto-detected.
    rare_label_threshold : float
        Categories representing less than this fraction of training rows are
        grouped into an ``"_other_"`` bucket before encoding.
    low_cardinality_threshold : int
        Columns with unique values ≤ this threshold are considered
        low-cardinality and encoded directly; above it, rare-label grouping
        is applied first.
    chunk_size : int
        Chunk size when reading large CSVs.
    """

    # --- paths (resolved relative to this file's location) ---
    train_path: str = os.path.join(_artifacts_dir(), "train.csv")
    test_path: str = os.path.join(_artifacts_dir(), "test.csv")
    preprocessor_path: str = os.path.join(_artifacts_dir(), "preprocessor.pkl")
    train_arr_path: str = os.path.join(_artifacts_dir(), "train_transformed.npy")
    test_arr_path: str = os.path.join(_artifacts_dir(), "test_transformed.npy")
    metadata_path: str = os.path.join(_artifacts_dir(), "transformation_metadata.json")

    # --- schema ---
    # The DataCo dataset's typical target; change as needed
    target_column: str = "benefit_per_order"

    # Columns that must never become features:
    #   - pure identifiers  (order_id, customer_id, product_card_id …)
    #   - datetime objects  (parsed during ingestion — use engineered features instead)
    #   - leaky columns     (profit_ratio is computed from the target)
    drop_columns: List[str] = field(default_factory=lambda: [
        "order_id",
        "order_item_id",
        "customer_id",
        "product_card_id",
        "order_zipcode",
        "customer_zipcode",
        # Datetime columns — represented as object after ingestion
        "order_date_dateorders",
        "shipping_date_dateorders",
        # Leaky numeric features (derived from the target at label time)
        "order_profit_per_order",
        "order_item_profit_ratio",
        "sales_per_customer",
    ])

    # --- explicit feature lists (leave empty [] for auto-detection) ---
    categorical_columns: List[str] = field(default_factory=lambda: [
        "type",
        "delivery_status",
        "customer_segment",
        "customer_city",
        "customer_state",
        "customer_country",
        "market",
        "order_region",
        "order_country",
        "order_city",
        "order_state",
        "category_name",
        "department_name",
        "product_name",
        "shipping_mode",
    ])

    numerical_columns: List[str] = field(default_factory=lambda: [
        "days_for_shipping_real",
        "days_for_shipment_scheduled",
        "order_item_discount",
        "order_item_discount_rate",
        "order_item_product_price",
        "order_item_quantity",
        "sales",
        "order_item_total",
        "order_item_cardprod_quantity",
        "product_price",
    ])

    # --- encoding ---
    rare_label_threshold: float = 0.01    # categories < 1 % of rows → "_other_"
    low_cardinality_threshold: int = 25   # ≤ 25 unique values → direct encoding

    # --- loading ---
    chunk_size: int = 50_000


# ---------------------------------------------------------------------------
# Result Container
# ---------------------------------------------------------------------------

@dataclass
class DataTransformationResult:
    """
    Immutable result bag returned by ``DataTransformation.run()``.

    Attributes
    ----------
    train_arr : np.ndarray
        Transformed training feature matrix (features only, target excluded).
    test_arr : np.ndarray
        Transformed test feature matrix.
    train_target : np.ndarray
        Raw (un-transformed) training target values.
    test_target : np.ndarray
        Raw (un-transformed) test target values.
    preprocessor_path : str
        Path to the saved ``preprocessor.pkl``.
    feature_names_out : list[str]
        Feature names after transformation (for downstream explainability).
    """

    train_arr: np.ndarray
    test_arr: np.ndarray
    train_target: np.ndarray
    test_target: np.ndarray
    preprocessor_path: str
    feature_names_out: List[str]


# ---------------------------------------------------------------------------
# DataTransformation Class
# ---------------------------------------------------------------------------

class DataTransformation:
    """
    Orchestrates feature engineering, encoding, scaling, and artefact
    persistence for the DataCo Supply Chain dataset.

    Parameters
    ----------
    config : DataTransformationConfig
        Configuration object.  Instantiate with defaults or pass overrides.

    Examples
    --------
    >>> config = DataTransformationConfig(target_column="benefit_per_order")
    >>> transformer = DataTransformation(config)
    >>> result = transformer.run()
    >>> print(result.train_arr.shape)
    """

    def __init__(self, config: DataTransformationConfig) -> None:
        self.config = config
        logger.info("DataTransformation initialised.")
        logger.debug("Config: %s", config)

    # ------------------------------------------------------------------
    # Internal: Data Loading
    # ------------------------------------------------------------------

    def _load_split(self, path: str, label: str) -> pd.DataFrame:
        """
        Load a train or test CSV from ``path``.

        Tries UTF-8 first, falls back to latin-1 on ``UnicodeDecodeError``.

        Parameters
        ----------
        path : str
            Absolute path to the CSV file.
        label : str
            Human-readable label (``"train"`` / ``"test"``) for logging.

        Returns
        -------
        pd.DataFrame
        """
        stage = f"load_split:{label}"
        try:
            logger.info("[%s] Loading %s split | path=%s", stage, label, path)

            if not Path(path).exists():
                raise FileNotFoundError(
                    f"{label.capitalize()} CSV not found at: {path}\n"
                    "Run DataIngestion first to generate the artefacts."
                )

            try:
                df = read_csv_chunked(path, chunk_size=self.config.chunk_size)
            except UnicodeDecodeError:
                logger.warning("[%s] UTF-8 failed — retrying with latin-1.", stage)
                df = pd.read_csv(path, encoding="latin-1", low_memory=True)

            logger.info(
                "[%s] Loaded %s | shape=%s | memory=%.2f MB",
                stage, label, df.shape,
                df.memory_usage(deep=True).sum() / 1024 ** 2,
            )
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Column Resolution
    # ------------------------------------------------------------------

    def _resolve_columns(
        self, df: pd.DataFrame
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Determine the final lists of categorical, numerical, and drop columns
        that are actually present in ``df``.

        Auto-detection is used when the config lists are empty.  Columns in
        ``config.drop_columns`` and ``config.target_column`` are always
        excluded from features.

        Returns
        -------
        (cat_cols, num_cols, drop_cols) : tuple of lists
        """
        stage = "resolve_columns"
        try:
            excluded = set(self.config.drop_columns) | {self.config.target_column}

            # --- auto-detect if config lists are empty ---
            if self.config.categorical_columns:
                cat_cols = [
                    c for c in self.config.categorical_columns
                    if c in df.columns and c not in excluded
                ]
            else:
                cat_cols = [
                    c for c in df.select_dtypes(
                        include=["object", "category"]
                    ).columns
                    if c not in excluded
                ]

            if self.config.numerical_columns:
                num_cols = [
                    c for c in self.config.numerical_columns
                    if c in df.columns and c not in excluded
                ]
            else:
                num_cols = [
                    c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in excluded
                ]

            # Drop columns that actually exist in the DataFrame
            drop_cols = [c for c in self.config.drop_columns if c in df.columns]

            # Warn about any configured columns that are missing from the data
            missing_cat = [c for c in self.config.categorical_columns if c not in df.columns]
            missing_num = [c for c in self.config.numerical_columns if c not in df.columns]
            if missing_cat:
                logger.warning(
                    "[%s] Configured categorical columns NOT found in data: %s",
                    stage, missing_cat,
                )
            if missing_num:
                logger.warning(
                    "[%s] Configured numerical columns NOT found in data: %s",
                    stage, missing_num,
                )

            logger.info(
                "[%s] Resolved | cat=%d | num=%d | drop=%d",
                stage, len(cat_cols), len(num_cols), len(drop_cols),
            )
            logger.debug("[%s] cat_cols=%s", stage, cat_cols)
            logger.debug("[%s] num_cols=%s", stage, num_cols)
            logger.debug("[%s] drop_cols=%s", stage, drop_cols)

            return cat_cols, num_cols, drop_cols
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Residual Missing-Value Handling
    # ------------------------------------------------------------------

    def _handle_residual_missing(
        self, df: pd.DataFrame, label: str
    ) -> pd.DataFrame:
        """
        Report and handle any NaN values that survived the ingestion cleaning
        pipeline (e.g., columns added post-ingestion, or new test-set patterns).

        Strategy:
          - Numeric  → median imputation (already encoded as floats)
          - Categorical / object → mode imputation
          - datetime → forward-fill then back-fill

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame (mutated in-place for RAM efficiency).
        label : str
            ``"train"`` or ``"test"`` for logging.

        Returns
        -------
        pd.DataFrame
        """
        stage = f"handle_residual_missing:{label}"
        try:
            total_missing = df.isnull().sum().sum()
            if total_missing == 0:
                logger.info("[%s] No residual missing values found.", stage)
                return df

            logger.warning(
                "[%s] Found %d total NaN cells — applying residual imputation.",
                stage, total_missing,
            )

            # Numeric
            num_cols = df.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                n = df[col].isnull().sum()
                if n > 0:
                    fill_val = df[col].median()
                    df[col] = df[col].fillna(fill_val)
                    logger.debug(
                        "[%s] Numeric '%s': filled %d NaNs with median=%.4f",
                        stage, col, n, fill_val,
                    )

            # Categorical / object / category
            cat_cols = df.select_dtypes(include=["object", "category"]).columns
            for col in cat_cols:
                n = df[col].isnull().sum()
                if n > 0:
                    mode_series = df[col].mode(dropna=True)
                    fill_val = mode_series.iloc[0] if not mode_series.empty else "unknown"
                    df[col] = df[col].fillna(fill_val)
                    logger.debug(
                        "[%s] Categorical '%s': filled %d NaNs with mode='%s'",
                        stage, col, n, fill_val,
                    )

            # Datetime
            dt_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns
            for col in dt_cols:
                df[col] = df[col].ffill().bfill()

            remaining = df.isnull().sum().sum()
            logger.info(
                "[%s] Residual imputation done | remaining NaNs=%d", stage, remaining
            )
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Rare-Label Grouping
    # ------------------------------------------------------------------

    def _fit_rare_label_map(
        self, series: pd.Series, col_name: str
    ) -> Dict[str, str]:
        """
        Build a mapping from rare category values → ``"_other_"`` based on
        training-set frequencies.

        Parameters
        ----------
        series : pd.Series
            Training-set values for a single categorical column.
        col_name : str
            Column name (for logging).

        Returns
        -------
        dict
            ``{rare_value: "_other_"}`` — only entries for rare labels.
        """
        stage = f"fit_rare_label_map:{col_name}"
        try:
            freq = series.value_counts(normalize=True, dropna=False)
            rare = freq[freq < self.config.rare_label_threshold].index.tolist()

            mapping: Dict[str, str] = {str(v): "_other_" for v in rare}
            if mapping:
                logger.info(
                    "[%s] Grouping %d rare labels into '_other_' (threshold=%.2f%%)",
                    stage, len(mapping), self.config.rare_label_threshold * 100,
                )
            return mapping
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    def _apply_rare_label_map(
        self, series: pd.Series, mapping: Dict[str, str]
    ) -> pd.Series:
        """Apply a pre-fitted rare-label mapping to a Series."""
        if not mapping:
            return series
        return series.astype(str).replace(mapping)

    # ------------------------------------------------------------------
    # Internal: Target Extraction
    # ------------------------------------------------------------------

    def _extract_target(
        self, df: pd.DataFrame, label: str
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Separate features and target from ``df``.

        If the target column is absent (e.g., in a pure-inference scenario),
        returns a zero-length array for the target.

        Parameters
        ----------
        df : pd.DataFrame
        label : str
            ``"train"`` / ``"test"`` for logging.

        Returns
        -------
        (feature_df, target_array) : tuple
        """
        stage = f"extract_target:{label}"
        try:
            target_col = self.config.target_column

            if target_col not in df.columns:
                logger.warning(
                    "[%s] Target column '%s' not found in %s data — "
                    "returning empty target array.",
                    stage, target_col, label,
                )
                return df, np.array([])

            target = df[target_col].values.copy()
            df = df.drop(columns=[target_col])
            logger.info(
                "[%s] Target '%s' extracted | shape=%s | dtype=%s",
                stage, target_col, target.shape, target.dtype,
            )
            return df, target
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Pipeline Builder
    # ------------------------------------------------------------------

    def _build_preprocessor(
        self,
        cat_cols: List[str],
        num_cols: List[str],
    ) -> ColumnTransformer:
        """
        Build the sklearn ``ColumnTransformer`` that will be fit on training
        data and serialised to ``preprocessor.pkl``.

        Pipelines
        ---------
        **Numerical pipeline**
          1. ``SimpleImputer(strategy="median")`` — belt-and-suspenders guard
             against any NaNs that slip through.
          2. ``RobustScaler()`` — centres on median and scales by IQR, making
             it robust to the extreme outliers common in supply-chain order data.

        **Categorical pipeline**
          1. ``SimpleImputer(strategy="most_frequent")`` — fills NaNs with mode.
          2. ``OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)``
             — encodes each category as an integer; unknown test-set labels get
             -1 (avoids silent errors at inference time).

        Parameters
        ----------
        cat_cols : list[str]
            Categorical column names to include in the categorical pipeline.
        num_cols : list[str]
            Numerical column names to include in the numerical pipeline.

        Returns
        -------
        ColumnTransformer
        """
        stage = "build_preprocessor"
        try:
            # --- numerical pipeline ---
            num_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  RobustScaler()),
            ])

            # --- categorical pipeline ---
            cat_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                ),
            ])

            transformers = []
            if num_cols:
                transformers.append(("num", num_pipeline, num_cols))
            if cat_cols:
                transformers.append(("cat", cat_pipeline, cat_cols))

            if not transformers:
                raise ValueError(
                    "No numerical or categorical columns found to transform.  "
                    "Check your DataTransformationConfig column lists."
                )

            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder="drop",       # silently drop unrecognised columns
                sparse_threshold=0.3,   # use sparse output when >30% sparse
                n_jobs=1,               # CPU-constrained: keep single-threaded
            )

            logger.info(
                "[%s] ColumnTransformer built | num_pipeline_cols=%d | cat_pipeline_cols=%d",
                stage, len(num_cols), len(cat_cols),
            )
            return preprocessor
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Artefact Saving
    # ------------------------------------------------------------------

    def _save_array(self, arr: np.ndarray, path: str, label: str) -> None:
        """Persist a NumPy array to ``.npy`` format."""
        stage = f"save_array:{label}"
        try:
            ensure_dir(os.path.dirname(path))
            np.save(path, arr)
            size_mb = os.path.getsize(path) / 1024 ** 2
            logger.info(
                "[%s] Saved %s array | path=%s | shape=%s | size=%.2f MB",
                stage, label, path, arr.shape, size_mb,
            )
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    def _save_metadata(
        self,
        cat_cols: List[str],
        num_cols: List[str],
        feature_names_out: List[str],
        rare_label_maps: Dict[str, Dict[str, str]],
        train_shape: Tuple[int, int],
        test_shape: Tuple[int, int],
    ) -> None:
        """Persist transformation metadata as a JSON artefact."""
        stage = "save_metadata"
        try:
            metadata: Dict[str, Any] = {
                "target_column": self.config.target_column,
                "numerical_features": num_cols,
                "categorical_features": cat_cols,
                "feature_names_out": feature_names_out,
                "rare_label_maps": rare_label_maps,
                "n_features_out": len(feature_names_out),
                "train_shape_transformed": list(train_shape),
                "test_shape_transformed": list(test_shape),
                "scaler": "RobustScaler",
                "encoder": "OrdinalEncoder(unknown=-1)",
                "rare_label_threshold": self.config.rare_label_threshold,
                "preprocessor_path": self.config.preprocessor_path,
            }
            save_json(self.config.metadata_path, metadata)
            logger.info("[%s] Metadata saved → %s", stage, self.config.metadata_path)
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> DataTransformationResult:
        """
        Execute the full transformation pipeline end-to-end.

        Steps
        -----
        1.  Load train / test CSVs.
        2.  Handle residual missing values in both splits.
        3.  Resolve which columns are categorical / numerical / to-drop.
        4.  Drop leaky / ID columns.
        5.  Extract and stash target arrays.
        6.  Apply rare-label grouping to high-cardinality categorical columns
            (fit on train, transform on both).
        7.  Build the ``ColumnTransformer`` (numerical + categorical pipelines).
        8.  Fit the preprocessor on training features.
        9.  Transform both train and test feature sets.
        10. Derive output feature names.
        11. Persist:
               - ``preprocessor.pkl``
               - ``train_transformed.npy`` / ``test_transformed.npy``
               - ``transformation_metadata.json``
        12. Return a ``DataTransformationResult``.

        Returns
        -------
        DataTransformationResult

        Raises
        ------
        SupplyChainException
            On any error during the pipeline.
        """
        try:
            logger.info("=" * 60)
            logger.info("DataTransformation.run() — STARTED")
            logger.info("=" * 60)

            # ----------------------------------------------------------------
            # 1. Load splits
            # ----------------------------------------------------------------
            df_train = self._load_split(self.config.train_path, "train")
            df_test  = self._load_split(self.config.test_path, "test")

            logger.info("Train summary: %s", get_dataframe_summary(df_train))
            logger.info("Test  summary: %s", get_dataframe_summary(df_test))

            # ----------------------------------------------------------------
            # 2. Residual missing-value handling
            # ----------------------------------------------------------------
            df_train = self._handle_residual_missing(df_train, "train")
            df_test  = self._handle_residual_missing(df_test,  "test")

            # ----------------------------------------------------------------
            # 3. Resolve column lists (based on what's actually in the data)
            # ----------------------------------------------------------------
            cat_cols, num_cols, drop_cols = self._resolve_columns(df_train)

            # ----------------------------------------------------------------
            # 4. Drop leaky / ID columns
            # ----------------------------------------------------------------
            logger.info("Dropping %d columns: %s", len(drop_cols), drop_cols)
            df_train = df_train.drop(columns=drop_cols, errors="ignore")
            df_test  = df_test.drop(columns=drop_cols, errors="ignore")

            # ----------------------------------------------------------------
            # 5. Extract targets (before dropping target column)
            # ----------------------------------------------------------------
            df_train, y_train = self._extract_target(df_train, "train")
            df_test,  y_test  = self._extract_target(df_test,  "test")

            # ----------------------------------------------------------------
            # 6. Rare-label grouping (fit on train → apply to both)
            # ----------------------------------------------------------------
            rare_label_maps: Dict[str, Dict[str, str]] = {}

            logger.info("=== Rare-label grouping ===")
            for col in cat_cols:
                if col not in df_train.columns:
                    continue
                n_unique = df_train[col].nunique()
                if n_unique > self.config.low_cardinality_threshold:
                    logger.info(
                        "  Column '%s' has %d unique values → applying rare-label grouping.",
                        col, n_unique,
                    )
                    mapping = self._fit_rare_label_map(df_train[col], col)
                    rare_label_maps[col] = mapping
                    df_train[col] = self._apply_rare_label_map(df_train[col], mapping)
                    df_test[col]  = self._apply_rare_label_map(df_test[col],  mapping)
                else:
                    logger.debug(
                        "  Column '%s' has %d unique values → no rare-label grouping needed.",
                        col, n_unique,
                    )

            # ----------------------------------------------------------------
            # 7. Build ColumnTransformer
            # ----------------------------------------------------------------
            preprocessor = self._build_preprocessor(cat_cols, num_cols)

            # ----------------------------------------------------------------
            # 8. Fit on training features ONLY (prevent data leakage)
            # ----------------------------------------------------------------
            logger.info("=== Fitting preprocessor on training data ===")
            train_feature_cols = [c for c in cat_cols + num_cols if c in df_train.columns]
            test_feature_cols  = [c for c in cat_cols + num_cols if c in df_test.columns]

            X_train = df_train[train_feature_cols]
            X_test  = df_test[test_feature_cols]

            preprocessor.fit(X_train)
            logger.info("Preprocessor fitted on %d training rows.", len(X_train))

            # Release full DataFrames; we only need X_train, X_test from here
            del df_train, df_test
            gc.collect()

            # ----------------------------------------------------------------
            # 9. Transform train and test
            # ----------------------------------------------------------------
            logger.info("=== Transforming train and test sets ===")

            train_arr_sparse = preprocessor.transform(X_train)
            test_arr_sparse  = preprocessor.transform(X_test)
            del X_train, X_test
            gc.collect()

            # Convert sparse → dense if needed (dense is required for np.save)
            import scipy.sparse as sp
            if sp.issparse(train_arr_sparse):
                logger.info("Converting sparse train matrix → dense.")
                train_arr = train_arr_sparse.toarray()
                del train_arr_sparse
            else:
                train_arr = train_arr_sparse

            if sp.issparse(test_arr_sparse):
                logger.info("Converting sparse test matrix → dense.")
                test_arr = test_arr_sparse.toarray()
                del test_arr_sparse
            else:
                test_arr = test_arr_sparse

            gc.collect()

            logger.info(
                "Transformation complete | train=%s | test=%s",
                train_arr.shape, test_arr.shape,
            )

            # ----------------------------------------------------------------
            # 10. Derive output feature names
            # ----------------------------------------------------------------
            try:
                feature_names_out: List[str] = list(
                    preprocessor.get_feature_names_out()
                )
            except Exception:
                # Fallback: construct names manually
                feature_names_out = (
                    [f"num__{c}" for c in num_cols if c in train_feature_cols] +
                    [f"cat__{c}" for c in cat_cols if c in train_feature_cols]
                )
                logger.warning(
                    "get_feature_names_out() failed — using manually constructed names."
                )

            logger.info("Feature names out (%d): %s", len(feature_names_out), feature_names_out)

            # ----------------------------------------------------------------
            # 11. Persist artefacts
            # ----------------------------------------------------------------
            logger.info("=== Saving artefacts ===")

            # 11a. Preprocessor pickle
            save_object(self.config.preprocessor_path, preprocessor)

            # 11b. Transformed arrays
            self._save_array(train_arr, self.config.train_arr_path, "train_transformed")
            self._save_array(test_arr,  self.config.test_arr_path,  "test_transformed")

            # 11c. Metadata JSON
            self._save_metadata(
                cat_cols=cat_cols,
                num_cols=num_cols,
                feature_names_out=feature_names_out,
                rare_label_maps=rare_label_maps,
                train_shape=train_arr.shape,
                test_shape=test_arr.shape,
            )

            # ----------------------------------------------------------------
            # 12. Build and return result
            # ----------------------------------------------------------------
            result = DataTransformationResult(
                train_arr=train_arr,
                test_arr=test_arr,
                train_target=y_train,
                test_target=y_test,
                preprocessor_path=self.config.preprocessor_path,
                feature_names_out=feature_names_out,
            )

            logger.info("=" * 60)
            logger.info("DataTransformation.run() — COMPLETED SUCCESSFULLY")
            logger.info("  preprocessor → %s", self.config.preprocessor_path)
            logger.info("  train arr    → %s | shape=%s", self.config.train_arr_path, train_arr.shape)
            logger.info("  test arr     → %s | shape=%s", self.config.test_arr_path,  test_arr.shape)
            logger.info("  metadata     → %s", self.config.metadata_path)
            logger.info("=" * 60)

            return result

        except SupplyChainException:
            raise  # already wrapped — re-raise as-is
        except Exception as e:
            raise SupplyChainException(e, sys, context="DataTransformation.run") from e


# ---------------------------------------------------------------------------
# Script entry-point (for quick manual testing)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running DataTransformation as standalone script.")
    try:
        config = DataTransformationConfig()
        transformer = DataTransformation(config)
        result = transformer.run()
        print(
            f"\n✅ Transformation complete!\n"
            f"   Train array : {result.train_arr.shape}\n"
            f"   Test  array : {result.test_arr.shape}\n"
            f"   Features    : {len(result.feature_names_out)}\n"
            f"   Preprocessor: {result.preprocessor_path}"
        )
    except SupplyChainException as exc:
        logger.error("DataTransformation failed: %s", exc)
        sys.exit(1)
