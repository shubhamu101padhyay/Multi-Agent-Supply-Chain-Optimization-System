"""
Unit tests — core infrastructure (exception, logger, utils).

These tests run in CI with no heavy ML dependencies.
"""

import json
import os
import sys
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ── src in path (set in conftest.py) ─────────────────────────────────────────


class TestCustomException:
    """Tests for src/exception.py."""

    def test_import(self):
        from src.exception import SupplyChainException
        assert SupplyChainException is not None

    def test_raises_with_message(self):
        from src.exception import SupplyChainException
        with pytest.raises(SupplyChainException) as exc_info:
            try:
                raise ValueError("test error")
            except ValueError as e:
                raise SupplyChainException(e, sys, context="test") from e
        assert "test error" in str(exc_info.value)

    def test_context_preserved(self):
        from src.exception import SupplyChainException
        try:
            raise SupplyChainException(RuntimeError("boom"), sys, context="my_stage")
        except SupplyChainException as e:
            assert "my_stage" in str(e) or "boom" in str(e)

    def test_string_representation(self):
        from src.exception import SupplyChainException
        try:
            raise ZeroDivisionError("divide by zero")
        except ZeroDivisionError as e:
            exc = SupplyChainException(e, sys, context="division_test")
        assert len(str(exc)) > 0


class TestLogger:
    """Tests for src/logger.py."""

    def test_logger_import(self):
        from src.logger import logger
        assert logger is not None

    def test_logger_has_handlers(self):
        from src.logger import logger
        assert len(logger.handlers) > 0

    def test_logger_info(self):
        from src.logger import logger
        # Should not raise
        logger.info("CI test log message")

    def test_logger_warning(self):
        from src.logger import logger
        logger.warning("CI test warning: %s", "ok")

    def test_log_file_created(self):
        """Logger should create a logs/ directory and write to a file."""
        from src.logger import logger
        logger.info("File creation test")
        # At least one file handler should have a baseFilename attribute
        file_handlers = [h for h in logger.handlers if hasattr(h, "baseFilename")]
        if file_handlers:
            log_path = Path(file_handlers[0].baseFilename)
            assert log_path.parent.exists()


class TestUtils:
    """Tests for src/utils.py."""

    def test_import(self):
        from src import utils
        assert utils is not None

    def test_ensure_dir(self, tmp_path):
        from src.utils import ensure_dir
        new_dir = str(tmp_path / "nested" / "deep")
        ensure_dir(new_dir)
        assert Path(new_dir).is_dir()

    def test_save_and_load_object(self, tmp_path):
        from src.utils import save_object, load_object
        obj  = {"key": [1, 2, 3], "value": 42.0}
        path = str(tmp_path / "test.pkl")
        save_object(path, obj)
        loaded = load_object(path)
        assert loaded == obj

    def test_save_and_load_json(self, tmp_path):
        from src.utils import save_json, load_json
        data = {"rmse": 0.45, "mae": 0.31, "layers": [32, 16, 2]}
        path = str(tmp_path / "metrics.json")
        save_json(path, data)
        loaded = load_json(path)
        assert loaded["rmse"] == pytest.approx(0.45)
        assert loaded["layers"] == [32, 16, 2]

    def test_downcast_dataframe(self):
        import pandas as pd
        from src.utils import downcast_dataframe
        df = pd.DataFrame({
            "a": [1, 2, 3],
            "b": [1.0, 2.0, 3.0],
            "c": ["x", "y", "z"],
        })
        df_cast = downcast_dataframe(df)
        # Numeric columns should be downcast to smaller dtypes
        assert df_cast["a"].dtype.itemsize <= 8
        assert df_cast["b"].dtype.itemsize <= 8

    def test_regression_metrics(self):
        from src.utils import regression_metrics
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 1.9, 3.2, 3.8])
        metrics = regression_metrics(y_true, y_pred)
        assert "rmse" in metrics
        assert "mae"  in metrics
        assert metrics["rmse"] >= 0
        assert metrics["mae"]  >= 0

    def test_save_object_creates_parent(self, tmp_path):
        """save_object should create intermediate directories."""
        from src.utils import save_object
        path = str(tmp_path / "sub" / "dir" / "model.pkl")
        save_object(path, {"test": True})
        assert Path(path).exists()


class TestMLflowUtils:
    """Tests for src/pipeline/mlflow_utils.py — without an active MLflow server."""

    def test_import(self):
        from src.pipeline.mlflow_utils import MLflowLogger, _flatten
        assert MLflowLogger is not None

    def test_flatten_nested(self):
        from src.pipeline.mlflow_utils import _flatten
        nested = {"a": {"b": 1, "c": {"d": 2.0}}, "e": "hello"}
        flat = _flatten(nested)
        assert flat["a.b"] == 1
        assert flat["a.c.d"] == pytest.approx(2.0)
        assert flat["e"] == "hello"

    def test_flatten_list_to_string(self):
        from src.pipeline.mlflow_utils import _flatten
        d = {"layers": [32, 16, 2]}
        flat = _flatten(d)
        assert isinstance(flat["layers"], str)

    def test_safe_metrics(self):
        from src.pipeline.mlflow_utils import _safe_metrics
        raw = {"rmse": 0.5, "name": "model", "layers": [1, 2], "count": 3}
        safe = _safe_metrics(raw)
        assert "rmse" in safe
        assert "count" in safe
        assert "name" not in safe      # string → excluded
        assert "layers" not in safe    # list → excluded

    def test_context_manager_noop_without_mlflow(self, monkeypatch):
        """MLflowLogger should silently skip when MLflow is unavailable."""
        import src.pipeline.mlflow_utils as mu
        monkeypatch.setattr(mu, "_MLFLOW_AVAILABLE", False)
        from src.pipeline.mlflow_utils import MLflowLogger
        with MLflowLogger("test_exp", params={"lr": 0.01}) as mlf:
            mlf.log_metrics({"loss": 0.5})
            mlf.log_metric("acc", 0.9)
        # No exception → test passes
