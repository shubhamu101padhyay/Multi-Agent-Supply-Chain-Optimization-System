"""
Demand Forecasting Component
=============================
Forecasts future order-quantity demand using a **lightweight LSTM** built
with PyTorch — designed for CPU execution on 16 GB RAM.

Architecture choices for hardware-constrained environments
----------------------------------------------------------
* **Micro LSTM** — 1 layer, hidden_size ≤ 64, sequences of length ≤ 30.
  Total parameter count is typically <20 k, so the model fits in <1 MB RAM.
* **Mini-batch training** — DataLoader with small batch sizes (default 64)
  keeps the active memory footprint flat.
* **float32 everywhere** — avoids the implicit double-precision copies that
  can double memory usage.
* **Max 10 epochs by default** — enough to show convergence direction without
  blocking the user for hours.
* **CPU-only** — no CUDA, no MPS; ``torch.set_num_threads()`` lets you cap
  CPU usage if needed.

Data flow
---------
1. Load ``train.csv`` and ``test.csv`` from ``artifacts/``.
2. Aggregate daily total order quantity (or use the column as-is).
3. Normalise with ``MinMaxScaler`` to [0, 1].
4. Build sliding-window sequences (look-back → next-step prediction).
5. Train the micro-LSTM.
6. Evaluate on the test window: RMSE, MAE, R², MAPE.
7. Save model weights (``demand_model.pth``), scaler pickle
   (``demand_scaler.pkl``), forecasts array (``demand_forecast.npy``),
   and a metrics JSON (``demand_metrics.json``).

Inputs
------
* ``artifacts/train.csv``  — raw (pre-transformation) training split.
* ``artifacts/test.csv``   — raw test split.

Outputs
-------
* ``artifacts/demand_model.pth``    — PyTorch state-dict.
* ``artifacts/demand_scaler.pkl``   — fitted MinMaxScaler.
* ``artifacts/demand_forecast.npy`` — forecasted values (test window).
* ``artifacts/demand_metrics.json`` — training loss history + eval metrics.

Usage
-----
    from src.components.demand_forecasting import DemandForecasting, DemandForecastingConfig

    config     = DemandForecastingConfig()
    forecaster = DemandForecasting(config)
    result     = forecaster.run()
    print(result.metrics)
"""

import gc
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import ensure_dir, read_csv_chunked, save_json, save_object

# ---------------------------------------------------------------------------
# Optional PyTorch import — fail fast with a clear message
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _artifacts_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
    )


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is not installed.  Run:\n"
            "    pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "or with conda:\n"
            "    conda install pytorch cpuonly -c pytorch"
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class DemandForecastingConfig:
    """
    All configurable knobs for the DemandForecasting stage.

    Attributes
    ----------
    train_path, test_path : str
        Raw CSV splits from DataIngestion.
    model_path : str
        Destination for PyTorch state-dict (.pth).
    scaler_path : str
        Destination for fitted MinMaxScaler pickle.
    forecast_path : str
        Destination for forecasted values (.npy).
    metrics_path : str
        Destination for training + evaluation metrics JSON.
    date_column : str
        Column containing order dates (used for time-series aggregation).
    quantity_column : str
        Target column to forecast (aggregated to daily totals).
    seq_len : int
        Look-back window length (number of time steps the LSTM sees).
    pred_len : int
        Number of future steps to predict in a single forward pass (1 =
        one-step-ahead; keep at 1 for simplicity).
    hidden_size : int
        LSTM hidden state size.  Keep ≤ 64 for CPU friendliness.
    num_layers : int
        Number of stacked LSTM layers.  1–2 is enough for tabular TS.
    dropout : float
        Dropout probability applied between LSTM layers (ignored if
        ``num_layers == 1``).
    batch_size : int
        Mini-batch size for training.
    epochs : int
        Number of training epochs.  5–10 for testing; 30–50 for production.
    learning_rate : float
        Adam optimiser learning rate.
    clip_grad_norm : float | None
        Max L2 norm for gradient clipping (prevents exploding gradients).
        ``None`` disables clipping.
    num_threads : int
        ``torch.set_num_threads()`` value — cap CPU usage.  -1 = PyTorch default.
    random_state : int
        Seed for NumPy and PyTorch RNGs.
    chunk_size : int
        Chunk size when reading large CSVs.
    freq : str
        Pandas offset alias for resampling (``"D"`` = daily, ``"W"`` = weekly).
    """

    # --- paths ---
    raw_data_path: str = os.path.join(os.path.dirname(_artifacts_dir()), "data", "DataCoSupplyChainDataset.csv")
    model_path:    str = os.path.join(_artifacts_dir(), "demand_model.pth")
    scaler_path:   str = os.path.join(_artifacts_dir(), "demand_scaler.pkl")
    forecast_path: str = os.path.join(_artifacts_dir(), "demand_forecast.npy")
    metrics_path:  str = os.path.join(_artifacts_dir(), "demand_metrics.json")

    # --- column schema ---
    date_column:     str = "order date (DateOrders)"    # raw dataset name
    quantity_column: str = "Order Item Quantity"        # raw dataset name

    # --- sequence ---
    seq_len:  int = 30    # 30-day look-back window
    pred_len: int = 1     # one-step-ahead forecast

    # --- model architecture ---
    hidden_size: int   = 64     # micro-LSTM — fits in <1 MB
    num_layers:  int   = 1      # single-layer LSTM for CPU speed
    dropout:     float = 0.0    # no dropout on single-layer LSTM

    # --- training ---
    batch_size:     int   = 64
    epochs:         int   = 50          # 50 epochs with early stopping
    learning_rate:  float = 1e-3
    clip_grad_norm: Optional[float] = 1.0   # prevent gradient explosion

    # --- hardware ---
    num_threads:  int = -1    # -1 = use PyTorch default (all logical CPUs)
    random_state: int = 42

    # --- data ---
    chunk_size: int = 50_000
    freq:       str = "D"       # daily aggregation


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class TimeSeriesDataset(Dataset):
    """
    Sliding-window Dataset for a univariate time series.

    Each sample ``(X, y)`` consists of:
      * ``X`` — a window of ``seq_len`` consecutive normalised values.
      * ``y`` — the next ``pred_len`` values immediately after ``X``.

    Parameters
    ----------
    series : np.ndarray  — shape (T,), already normalised.
    seq_len : int
    pred_len : int
    """

    def __init__(
        self, series: np.ndarray, seq_len: int, pred_len: int
    ) -> None:
        self.series   = torch.tensor(series, dtype=torch.float32).unsqueeze(-1)  # (T, 1)
        self.seq_len  = seq_len
        self.pred_len = pred_len
        self.n        = len(series) - seq_len - pred_len + 1
        if self.n <= 0:
            raise ValueError(
                f"Time series too short ({len(series)} steps) for "
                f"seq_len={seq_len} + pred_len={pred_len}."
            )

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple["torch.Tensor", "torch.Tensor"]:
        x = self.series[idx : idx + self.seq_len]              # (seq_len, 1)
        y = self.series[idx + self.seq_len :
                        idx + self.seq_len + self.pred_len]    # (pred_len, 1)
        return x, y.squeeze(-1)  # y → (pred_len,)


# ---------------------------------------------------------------------------
# Micro-LSTM Model
# ---------------------------------------------------------------------------

class MicroLSTM(nn.Module):
    """
    A minimal LSTM forecaster tuned for CPU execution.

    Architecture
    ------------
    Input  → LSTM(input_size=1, hidden=hidden_size, layers=num_layers)
           → take last hidden state
           → Linear(hidden_size → pred_len)
    Output → shape (batch, pred_len)

    Parameters
    ----------
    hidden_size : int
    num_layers  : int
    pred_len    : int
    dropout     : float
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers:  int = 1,
        pred_len:    int = 1,
        dropout:     float = 0.0,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, pred_len)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (batch, seq_len, 1)
        out, _ = self.lstm(x)          # out: (batch, seq_len, hidden)
        last   = out[:, -1, :]         # last time step: (batch, hidden)
        return self.head(last)         # (batch, pred_len)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Result Container
# ---------------------------------------------------------------------------

@dataclass
class DemandForecastingResult:
    """
    Immutable result bag returned by ``DemandForecasting.run()``.

    Attributes
    ----------
    forecast : np.ndarray
        Forecasted values (inverse-normalised) on the test window.
    actuals : np.ndarray
        Actual values (inverse-normalised) on the test window.
    metrics : dict
        Training loss history + evaluation metrics.
    model_path : str
        Path to the saved ``.pth`` state-dict.
    """

    forecast:    np.ndarray
    actuals:     np.ndarray
    metrics:     Dict[str, Any]
    model_path:  str


# ---------------------------------------------------------------------------
# Main Class
# ---------------------------------------------------------------------------

class DemandForecasting:
    """
    Trains a CPU-optimised micro-LSTM to forecast daily order-quantity demand.

    Parameters
    ----------
    config : DemandForecastingConfig

    Examples
    --------
    >>> config = DemandForecastingConfig(epochs=5)
    >>> forecaster = DemandForecasting(config)
    >>> result = forecaster.run()
    >>> print(result.metrics["test_rmse"])
    """

    def __init__(self, config: DemandForecastingConfig) -> None:
        _require_torch()
        self.config = config
        self._set_seeds()

        if config.num_threads > 0:
            torch.set_num_threads(config.num_threads)
            logger.info("PyTorch CPU threads set to %d.", config.num_threads)

        self.device = torch.device("cpu")
        logger.info("DemandForecasting initialised | device=cpu")
        logger.debug("Config: %s", config)

    # ------------------------------------------------------------------
    # Internal: Seed
    # ------------------------------------------------------------------

    def _set_seeds(self) -> None:
        np.random.seed(self.config.random_state)
        torch.manual_seed(self.config.random_state)

    # ------------------------------------------------------------------
    # Internal: Data Loading & Aggregation
    # ------------------------------------------------------------------

    def _load_and_aggregate(
        self, path: str, label: str
    ) -> pd.Series:
        """
        Load a CSV, parse dates, and aggregate ``quantity_column`` to a
        daily (or freq-based) total time series.

        Falls back gracefully if the date column is missing by using the
        row index as a synthetic time axis.

        Parameters
        ----------
        path : str
        label : str  — ``"train"`` / ``"test"`` for logging.

        Returns
        -------
        pd.Series  — index=DatetimeIndex (or RangeIndex), values=float.
        """
        stage = f"load_and_aggregate:{label}"
        try:
            logger.info("[%s] Loading %s | path=%s", stage, label, path)

            if not Path(path).exists():
                raise FileNotFoundError(
                    f"{label.capitalize()} CSV not found: {path}\n"
                    "Run DataIngestion first."
                )

            try:
                df = read_csv_chunked(path, chunk_size=self.config.chunk_size)
            except UnicodeDecodeError:
                logger.warning("[%s] UTF-8 failed — retrying with latin-1.", stage)
                df = pd.read_csv(path, encoding="latin-1", low_memory=True)

            # --- Resolve quantity column ---
            qty_col = self.config.quantity_column
            if qty_col not in df.columns:
                # Try common DataCo name variants
                candidates = [
                    c for c in df.columns
                    if "quantity" in c.lower() or "qty" in c.lower()
                ]
                if candidates:
                    qty_col = candidates[0]
                    logger.warning(
                        "[%s] '%s' not found — using '%s' instead.",
                        stage, self.config.quantity_column, qty_col,
                    )
                else:
                    raise KeyError(
                        f"Quantity column '{self.config.quantity_column}' not found in "
                        f"{label} CSV. Available columns: {df.columns.tolist()}"
                    )

            df[qty_col] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0.0)

            # --- Resolve date column ---
            date_col = self.config.date_column
            if date_col not in df.columns:
                candidates = [
                    c for c in df.columns
                    if "date" in c.lower() or "order" in c.lower()
                ]
                if candidates:
                    date_col = candidates[0]
                    logger.warning(
                        "[%s] Date column '%s' not found — using '%s'.",
                        stage, self.config.date_column, date_col,
                    )
                else:
                    date_col = None

            if date_col and date_col in df.columns:
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce", infer_datetime_format=True)
                df = df.dropna(subset=[date_col])
                df = df.set_index(date_col).sort_index()
                series = (
                    df[qty_col]
                    .resample(self.config.freq)
                    .sum()
                    .astype(np.float32)
                )
                logger.info(
                    "[%s] Aggregated to %s frequency | periods=%d | "
                    "date_range=[%s, %s]",
                    stage, self.config.freq, len(series),
                    series.index.min(), series.index.max(),
                )
            else:
                # No date column — treat rows as sequential time steps
                logger.warning(
                    "[%s] No usable date column found — using row index as time axis.",
                    stage,
                )
                series = df[qty_col].reset_index(drop=True).astype(np.float32)
                logger.info("[%s] Sequential series | length=%d", stage, len(series))

            return series

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Normalisation
    # ------------------------------------------------------------------

    def _fit_scaler(self, series: pd.Series) -> Tuple[np.ndarray, MinMaxScaler]:
        """
        Fit a MinMaxScaler on the training series and return normalised values.

        Returns
        -------
        (normalised_array, fitted_scaler) : tuple
        """
        stage = "fit_scaler"
        try:
            values = series.values.reshape(-1, 1).astype(np.float32)
            scaler = MinMaxScaler(feature_range=(0, 1))
            normalised = scaler.fit_transform(values).flatten()
            logger.info(
                "[%s] Scaler fitted | original range=[%.2f, %.2f] | "
                "normalised range=[%.4f, %.4f]",
                stage,
                float(values.min()), float(values.max()),
                float(normalised.min()), float(normalised.max()),
            )
            return normalised, scaler
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    def _transform_scaler(
        self, series: pd.Series, scaler: MinMaxScaler
    ) -> np.ndarray:
        """Apply a pre-fitted scaler to transform a series."""
        stage = "transform_scaler"
        try:
            values = series.values.reshape(-1, 1).astype(np.float32)
            return scaler.transform(values).flatten()
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: DataLoader Building
    # ------------------------------------------------------------------

    def _make_dataloader(
        self, series_norm: np.ndarray, shuffle: bool
    ) -> DataLoader:
        """
        Wrap a normalised series in a PyTorch DataLoader.

        Parameters
        ----------
        series_norm : np.ndarray
        shuffle : bool  — True for training, False for evaluation.

        Returns
        -------
        DataLoader
        """
        stage = "make_dataloader"
        try:
            dataset = TimeSeriesDataset(
                series=series_norm,
                seq_len=self.config.seq_len,
                pred_len=self.config.pred_len,
            )
            loader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=shuffle,
                drop_last=False,
                num_workers=0,   # 0 = main process only (safest on Windows/CPU)
                pin_memory=False,
            )
            logger.info(
                "[%s] DataLoader | samples=%d | batches=%d | shuffle=%s",
                stage, len(dataset), len(loader), shuffle,
            )
            return loader
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Model Initialisation
    # ------------------------------------------------------------------

    def _build_model(self) -> "MicroLSTM":
        """Instantiate the micro-LSTM and log its parameter count."""
        stage = "build_model"
        try:
            model = MicroLSTM(
                hidden_size=self.config.hidden_size,
                num_layers=self.config.num_layers,
                pred_len=self.config.pred_len,
                dropout=self.config.dropout,
            )
            n_params = model.count_parameters()
            logger.info(
                "[%s] MicroLSTM built | hidden=%d | layers=%d | "
                "pred_len=%d | trainable_params=%d",
                stage,
                self.config.hidden_size,
                self.config.num_layers,
                self.config.pred_len,
                n_params,
            )
            return model.to(self.device)
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Training Loop
    # ------------------------------------------------------------------

    def _train(
        self,
        model: "MicroLSTM",
        train_loader: DataLoader,
    ) -> List[float]:
        """
        Run the training loop and return per-epoch MSE loss history.

        Parameters
        ----------
        model : MicroLSTM
        train_loader : DataLoader

        Returns
        -------
        list[float]  — MSE loss per epoch (for plotting / logging).
        """
        stage = "train"
        try:
            criterion = nn.MSELoss()
            optimiser = torch.optim.Adam(
                model.parameters(), lr=self.config.learning_rate
            )

            loss_history: List[float] = []

            logger.info(
                "[%s] Training started | epochs=%d | lr=%.5f | batch_size=%d",
                stage, self.config.epochs, self.config.learning_rate,
                self.config.batch_size,
            )

            model.train()
            total_t0 = time.perf_counter()

            # --- Validation Split ---
            # Use chronological split for validation to prevent data leakage!
            # The last 15% of the sliding windows in the training set become the validation set.
            dataset_size = len(train_loader.dataset)
            val_size = int(0.15 * dataset_size)
            train_size = dataset_size - val_size
            
            train_indices = list(range(train_size))
            val_indices = list(range(train_size, dataset_size))
            
            train_subset = torch.utils.data.Subset(train_loader.dataset, train_indices)
            val_subset = torch.utils.data.Subset(train_loader.dataset, val_indices)
            
            # Recreate loaders for the subsets (shuffle training windows, keep val sequential)
            train_dl = DataLoader(train_subset, batch_size=self.config.batch_size, shuffle=True)
            val_dl = DataLoader(val_subset, batch_size=self.config.batch_size, shuffle=False)

            best_val_loss = float('inf')
            patience = 5
            patience_counter = 0
            best_model_state = None

            for epoch in range(1, self.config.epochs + 1):
                # --- Training ---
                model.train()
                epoch_loss = 0.0
                n_batches  = 0
                t0         = time.perf_counter()

                for X_batch, y_batch in train_dl:
                    X_batch = X_batch.to(self.device)   # (B, seq_len, 1)
                    y_batch = y_batch.to(self.device)   # (B, pred_len)

                    optimiser.zero_grad(set_to_none=True)
                    preds = model(X_batch)
                    loss  = criterion(preds, y_batch)
                    loss.backward()

                    if self.config.clip_grad_norm is not None:
                        nn.utils.clip_grad_norm_(
                            model.parameters(), self.config.clip_grad_norm
                        )

                    optimiser.step()
                    epoch_loss += loss.item()
                    n_batches  += 1

                avg_train_loss = epoch_loss / max(n_batches, 1)
                
                # --- Validation ---
                model.eval()
                val_loss = 0.0
                val_batches = 0
                with torch.no_grad():
                    for X_val, y_val in val_dl:
                        X_val = X_val.to(self.device)
                        y_val = y_val.to(self.device)
                        v_preds = model(X_val)
                        v_loss = criterion(v_preds, y_val)
                        val_loss += v_loss.item()
                        val_batches += 1
                
                avg_val_loss = val_loss / max(val_batches, 1)
                elapsed  = time.perf_counter() - t0
                loss_history.append(avg_train_loss)

                logger.info(
                    "[%s] Epoch %2d/%d | Train MSE=%.5f | Val MSE=%.5f | time=%.2f s",
                    stage, epoch, self.config.epochs,
                    avg_train_loss, avg_val_loss, elapsed,
                )

                # Early Stopping Logic
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    best_model_state = model.state_dict().copy()
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info("[%s] Early stopping triggered at epoch %d", stage, epoch)
                        break

            # Restore best weights
            if best_model_state is not None:
                model.load_state_dict(best_model_state)

            total_elapsed = time.perf_counter() - total_t0
            logger.info(
                "[%s] Training complete | total_time=%.2f s | "
                "best_val_loss=%.6f",
                stage, total_elapsed, best_val_loss,
            )
            return loss_history

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self, model: "MicroLSTM", test_loader: DataLoader, scaler: MinMaxScaler,
        last_known_values: np.ndarray, targets_orig: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Evaluate the trained model on the test dataloader.
        
        Since the model predicts differences (deltas), we invert the difference
        by adding the predicted delta to the last known absolute value.

        Returns
        -------
        (forecast_orig, actuals_orig, metrics_dict) : tuple
        """
        stage = "evaluate"
        try:
            model.eval()
            all_preds:   List[np.ndarray] = []
            naive_7d_avg: List[np.ndarray] = []

            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch = X_batch.to(self.device)
                    preds   = model(X_batch)              # (B, pred_len)
                    all_preds.append(preds.cpu().numpy())
                    
                    # 7-day average of past deltas
                    naive_7d_avg.append(X_batch[:, -7:, 0].mean(dim=1).cpu().numpy())

            preds_norm   = np.concatenate(all_preds,   axis=0).flatten()
            avg7d_norm   = np.concatenate(naive_7d_avg, axis=0).flatten()

            # Inverse-normalise back to original scale (these are predicted DELTAS)
            preds_delta = scaler.inverse_transform(
                preds_norm.reshape(-1, 1)
            ).flatten().astype(np.float32)
            
            avg7d_delta = scaler.inverse_transform(
                avg7d_norm.reshape(-1, 1)
            ).flatten().astype(np.float32)

            # Invert differencing: Absolute forecast = last known actual + predicted delta
            preds_orig = last_known_values + preds_delta
            
            # Baseline Persistence: prediction is just last known value (delta = 0)
            pers_orig = last_known_values
            
            # 7-day average baseline on deltas
            avg7d_orig = last_known_values + avg7d_delta

            # --- Metrics Function ---
            def calc_metrics(p, t):
                rmse = float(np.sqrt(np.mean((p - t) ** 2)))
                mae  = float(np.mean(np.abs(p - t)))
                ss_res = np.sum((t - p) ** 2)
                ss_tot = np.sum((t - np.mean(t)) ** 2)
                r2     = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
                mask = t != 0
                mape = float(np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100) if mask.any() else float("nan")
                return rmse, mae, r2, mape

            rmse, mae, r2, mape = calc_metrics(preds_orig, targets_orig)
            p_rmse, p_mae, p_r2, p_mape = calc_metrics(pers_orig, targets_orig)
            a_rmse, a_mae, a_r2, a_mape = calc_metrics(avg7d_orig, targets_orig)

            metrics = {
                "test_rmse": round(rmse, 6),
                "test_mae":  round(mae,  6),
                "test_r2":   round(r2,   6),
                "test_mape": round(mape, 4),
                "baseline_persistence_r2": round(p_r2, 6),
                "baseline_7d_avg_r2": round(a_r2, 6),
                "n_test_samples": int(len(preds_orig)),
            }

            logger.info(
                "[%s] LSTM Evaluation | RMSE=%.4f | MAE=%.4f | R2=%.4f | MAPE=%.2f%%",
                stage, rmse, mae, r2, mape,
            )
            logger.info(
                "[%s] Baseline Persistence (t-1) | RMSE=%.4f | R2=%.4f",
                stage, p_rmse, p_r2,
            )
            logger.info(
                "[%s] Baseline 7-Day Average | RMSE=%.4f | R2=%.4f",
                stage, a_rmse, a_r2,
            )
            return preds_orig, targets_orig, metrics

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Persistence
    # ------------------------------------------------------------------

    def _save_model(self, model: "MicroLSTM") -> None:
        """Save model weights as a PyTorch state-dict (.pth)."""
        stage = "save_model"
        try:
            ensure_dir(os.path.dirname(self.config.model_path))
            torch.save(model.state_dict(), self.config.model_path)
            size_kb = os.path.getsize(self.config.model_path) / 1024
            logger.info(
                "[%s] Model state-dict saved | path=%s | size=%.1f KB",
                stage, self.config.model_path, size_kb,
            )
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    def _save_forecast_array(
        self, forecast: np.ndarray, actuals: np.ndarray
    ) -> None:
        """Save forecast and actuals stacked as (2, N) .npy array."""
        stage = "save_forecast_array"
        try:
            ensure_dir(os.path.dirname(self.config.forecast_path))
            combined = np.stack([forecast, actuals], axis=0)   # (2, N)
            np.save(self.config.forecast_path, combined)
            size_kb = os.path.getsize(self.config.forecast_path) / 1024
            logger.info(
                "[%s] Forecast array saved | shape=%s | size=%.1f KB | path=%s",
                stage, combined.shape, size_kb, self.config.forecast_path,
            )
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> DemandForecastingResult:
        """
        Execute the full demand-forecasting pipeline end-to-end.

        Steps
        -----
        1.  Load and aggregate training / test CSVs to a time series.
        2.  Fit MinMaxScaler on training series; transform both splits.
        3.  Build sliding-window DataLoaders.
        4.  Instantiate the micro-LSTM.
        5.  Train for ``config.epochs`` epochs.
        6.  Evaluate on test set; compute RMSE, MAE, R², MAPE.
        7.  Persist:
               - ``demand_model.pth``
               - ``demand_scaler.pkl``
               - ``demand_forecast.npy``
               - ``demand_metrics.json``
        8.  Return ``DemandForecastingResult``.

        Returns
        -------
        DemandForecastingResult

        Raises
        ------
        SupplyChainException  — on any pipeline error.
        """
        try:
            logger.info("=" * 60)
            logger.info("DemandForecasting.run() — STARTED")
            logger.info("=" * 60)

            # 1. Load & aggregate ------------------------------------------
            full_series_raw = self._load_and_aggregate(self.config.raw_data_path, "raw_data")
            
            # The _load_and_aggregate method already resamples to daily freq, but let's 
            # make sure it is fully sorted chronologically and aggregated.
            full_series = full_series_raw.sort_index()
            
            # Split chronologically (80% train, 20% test)
            split_idx = int(len(full_series) * 0.8)
            train_series = full_series.iloc[:split_idx]
            test_series  = full_series.iloc[split_idx:]

            logger.info(
                "Train series | len=%d | sum=%.0f | mean=%.2f",
                len(train_series), float(train_series.sum()), float(train_series.mean()),
            )
            logger.info(
                "Test  series | len=%d | sum=%.0f | mean=%.2f",
                len(test_series), float(test_series.sum()), float(test_series.mean()),
            )
            logger.info(
                "Level Shift Check | Train last 30 days mean=%.2f | Test first 30 days mean=%.2f",
                float(train_series.iloc[-30:].mean()), float(test_series.iloc[:30].mean()),
            )

            # Guard against series too short for the chosen window
            min_len = self.config.seq_len + self.config.pred_len
            if len(train_series) < min_len:
                raise ValueError(
                    f"Training series is too short ({len(train_series)} steps) "
                    f"for seq_len={self.config.seq_len} + pred_len={self.config.pred_len}. "
                    f"Reduce seq_len or use a longer date range."
                )

            # --- DIFFERENCING FIX ---
            train_diff = train_series.diff().dropna()
            # For test_diff, prepend the last train value so we don't lose the first test day
            test_series_with_prev = pd.concat([train_series.iloc[-1:], test_series])
            test_diff = test_series_with_prev.diff().dropna()
            
            # The previous day's actual values (for inverting the difference later)
            last_known_values = test_series_with_prev.iloc[:-1].values.flatten().astype(np.float32)

            # 2. Normalise --------------------------------------------------
            train_norm, scaler = self._fit_scaler(train_diff)
            test_norm          = self._transform_scaler(test_diff, scaler)

            # 3. DataLoaders ------------------------------------------------
            train_loader = self._make_dataloader(train_norm, shuffle=True)

            # For proper forecasting, the test set needs the last seq_len days 
            # from train to predict the first day of test!
            eval_norm = np.concatenate([train_norm[-self.config.seq_len:], test_norm])
            test_loader = self._make_dataloader(eval_norm, shuffle=False)

            # 4. Build model ------------------------------------------------
            model = self._build_model()

            # 5. Train ------------------------------------------------------
            loss_history = self._train(model, train_loader)

            # Free training data from memory
            del train_norm, train_loader, train_diff
            gc.collect()

            # 6. Evaluate ---------------------------------------------------
            logger.info("=== Evaluating on test set ===")
            forecast, actuals, eval_metrics = self._evaluate(
                model, test_loader, scaler, last_known_values, test_series.values.flatten().astype(np.float32)
            )

            # 7. Persist ----------------------------------------------------
            logger.info("=== Saving artefacts ===")

            self._save_model(model)
            save_object(self.config.scaler_path, scaler)
            self._save_forecast_array(forecast, actuals)

            full_metrics: Dict[str, Any] = {
                **eval_metrics,
                "train_loss_history": [round(l, 8) for l in loss_history],
                "final_train_loss":   round(loss_history[-1], 8),
                "min_train_loss":     round(min(loss_history), 8),
                "n_train_steps":      int(len(train_series)),
                "n_test_steps":       int(len(test_series)),
                "config": {
                    "seq_len":      self.config.seq_len,
                    "pred_len":     self.config.pred_len,
                    "hidden_size":  self.config.hidden_size,
                    "num_layers":   self.config.num_layers,
                    "epochs":       self.config.epochs,
                    "batch_size":   self.config.batch_size,
                    "learning_rate": self.config.learning_rate,
                    "freq":         self.config.freq,
                    "quantity_col": self.config.quantity_column,
                    "date_col":     self.config.date_column,
                },
            }
            save_json(self.config.metrics_path, full_metrics)

            # 8. Build result -----------------------------------------------
            result = DemandForecastingResult(
                forecast   = forecast,
                actuals    = actuals,
                metrics    = full_metrics,
                model_path = self.config.model_path,
            )

            logger.info("=" * 60)
            logger.info("DemandForecasting.run() — COMPLETED SUCCESSFULLY")
            logger.info("  RMSE : %.4f", eval_metrics["test_rmse"])
            logger.info("  MAE  : %.4f", eval_metrics["test_mae"])
            logger.info("  R2   : %.4f", eval_metrics["test_r2"])
            logger.info("  MAPE : %.2f%%", eval_metrics["test_mape"])
            logger.info("  Model: %s", self.config.model_path)
            logger.info("=" * 60)

            # 9. MLflow logging --------------------------------------------
            try:
                from src.pipeline.mlflow_utils import MLflowLogger
                mlf_params = {
                    "seq_len":       self.config.seq_len,
                    "pred_len":      self.config.pred_len,
                    "hidden_size":   self.config.hidden_size,
                    "num_layers":    self.config.num_layers,
                    "dropout":       self.config.dropout,
                    "batch_size":    self.config.batch_size,
                    "epochs":        self.config.epochs,
                    "learning_rate": self.config.learning_rate,
                    "freq":          self.config.freq,
                    "quantity_col":  self.config.quantity_column,
                    "random_state":  self.config.random_state,
                }
                mlf_metrics = {
                    "test_rmse":        eval_metrics.get("test_rmse",  0.0),
                    "test_mae":         eval_metrics.get("test_mae",   0.0),
                    "test_r2":          eval_metrics.get("test_r2",    0.0),
                    "test_mape":        eval_metrics.get("test_mape",  0.0),
                    "final_train_loss": full_metrics.get("final_train_loss", 0.0),
                    "min_train_loss":   full_metrics.get("min_train_loss",   0.0),
                }
                # Build per-epoch history list for time-series logging
                epoch_history = [
                    {"epoch": i + 1, "train_loss": float(l)}
                    for i, l in enumerate(loss_history)
                ]
                with MLflowLogger(
                    "demand_forecasting",
                    run_name = "MicroLSTM",
                    params   = mlf_params,
                ) as mlf:
                    mlf.log_metrics(mlf_metrics)
                    mlf.log_epoch_metrics(epoch_history, ["train_loss"])
                    mlf.log_artifact(self.config.model_path)
                    mlf.log_artifact(self.config.scaler_path)
                    mlf.log_artifact(self.config.metrics_path)
            except Exception as _mlf_err:
                logger.warning("MLflow logging skipped: %s", _mlf_err)

            return result

        except SupplyChainException:
            raise
        except Exception as e:
            raise SupplyChainException(e, sys, context="DemandForecasting.run") from e


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running DemandForecasting as standalone script.")
    try:
        config     = DemandForecastingConfig()   # use defaults (epochs=30)
        forecaster = DemandForecasting(config)
        result     = forecaster.run()
        print(
            f"\nDemand Forecasting Complete\n"
            f"  RMSE : {result.metrics['test_rmse']:.4f}\n"
            f"  MAE  : {result.metrics['test_mae']:.4f}\n"
            f"  R2   : {result.metrics['test_r2']:.4f}\n"
            f"  MAPE : {result.metrics['test_mape']:.2f}%\n"
            f"  Model: {result.model_path}"
        )
    except SupplyChainException as exc:
        logger.error("DemandForecasting failed: %s", exc)
        sys.exit(1)
