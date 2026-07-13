"""
conftest.py — Shared pytest fixtures and markers.

Markers
-------
  slow            — tests that take > 10 s to run
  requires_torch  — tests needing PyTorch
  requires_pyg    — tests needing torch-geometric
  requires_sb3    — tests needing stable-baselines3

Run in CI (fast, no heavy deps):
    pytest tests/ -m "not slow and not requires_torch and not requires_pyg and not requires_sb3"

Run locally (full suite):
    pytest tests/
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ── Make src/ importable from tests/ ─────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent   # Supply-Chain-Optimization/
sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────


def pytest_configure(config):
    """Register custom markers so pytest doesn't warn about unknown marks."""
    config.addinivalue_line("markers", "slow: mark test as slow (>10 s)")
    config.addinivalue_line("markers", "requires_torch: test needs PyTorch")
    config.addinivalue_line("markers", "requires_pyg: test needs torch-geometric")
    config.addinivalue_line("markers", "requires_sb3: test needs stable-baselines3")


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tmp_artifacts(tmp_path_factory) -> Path:
    """Temporary directory that acts as the artifacts/ folder for tests."""
    return tmp_path_factory.mktemp("artifacts")


@pytest.fixture(scope="session")
def sample_demand_series() -> np.ndarray:
    """Deterministic 120-step sine-wave demand series."""
    t = np.linspace(0, 4 * np.pi, 120)
    return (50.0 + 15.0 * np.sin(t) + np.random.RandomState(42).normal(0, 3, 120)).clip(0).astype(np.float32)


@pytest.fixture(scope="session")
def sample_anomaly_scores() -> np.ndarray:
    """Deterministic 120-element anomaly score array (range roughly -0.3..0.3)."""
    rng = np.random.RandomState(7)
    return rng.normal(0.05, 0.15, 120).astype(np.float32)
