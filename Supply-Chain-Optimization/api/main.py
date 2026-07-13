"""
Supply Chain Optimization — FastAPI Backend
=============================================
Serves four ML-powered endpoints over HTTP, loading pre-trained model
artefacts from the ``artifacts/`` directory.

Endpoints
---------
GET  /health                      — liveness check
GET  /artifacts/status            — which artefact files exist
POST /forecast                    — demand forecast (N future steps)
POST /detect_anomaly              — IsolationForest anomaly scoring
POST /simulate_disruption         — SimPy What-If scenario engine
POST /optimize_inventory          — PPO reorder recommendation
GET  /network_health              — GNN node risk scores
GET  /metrics/all                 — aggregated metrics from all JSON artefacts

Design Principles
-----------------
* **Lazy model loading with in-process cache** — models are loaded on first
  request and cached in module-level singletons; subsequent requests are fast.
* **CPU-only** — no CUDA device referenced anywhere.
* **Graceful degradation** — each endpoint returns a meaningful error body
  (HTTP 422 / 503) when an artefact is missing, rather than crashing the server.
* **CORS enabled** — allows the Streamlit frontend (port 8501) to call the
  API (port 8000) from the browser.

Usage
-----
    cd Supply-Chain-Optimization
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

# FastAPI imports
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ── Make src/ importable ─────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent           # api/
_ROOT = _HERE.parent                               # Supply-Chain-Optimization/
sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from src.logger import logger
from src.utils import load_json, load_object

# ---------------------------------------------------------------------------
# Artefact directory helpers
# ---------------------------------------------------------------------------

ARTIFACTS = _ROOT / "artifacts"


def _art(name: str) -> Path:
    """Return the absolute path to an artefact file."""
    return ARTIFACTS / name


def _art_exists(name: str) -> bool:
    return _art(name).exists()


# ---------------------------------------------------------------------------
# Lazy model cache (module-level singletons)
# ---------------------------------------------------------------------------

_CACHE: Dict[str, Any] = {}


def _get(key: str, loader, *args, **kwargs) -> Any:
    """Load-once cache: call ``loader(*args)`` on first access, then cache."""
    if key not in _CACHE:
        logger.info("[API] Loading artefact into cache: %s", key)
        _CACHE[key] = loader(*args, **kwargs)
    return _CACHE[key]


def _load_npy(name: str) -> np.ndarray:
    return np.load(str(_art(name)), allow_pickle=False)


def _load_pkl(name: str) -> Any:
    return load_object(str(_art(name)))


def _load_json_art(name: str) -> Dict:
    return load_json(str(_art(name)))


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title        = "Supply Chain Optimization API",
    description  = (
        "Multi-Agent Supply Chain Optimization System — "
        "Demand Forecasting · Anomaly Detection · GNN Risk · RL Inventory · Simulation"
    ),
    version      = "1.0.0",
    docs_url     = "/docs",
    redoc_url    = "/redoc",
)

# CORS — allow Streamlit (any origin during development)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class ForecastRequest(BaseModel):
    n_steps: int = Field(default=30, ge=1, le=365, description="Number of future steps to return")
    use_actuals: bool = Field(default=False, description="Return actuals alongside forecast")


class ForecastResponse(BaseModel):
    steps: List[int]
    forecast: List[float]
    actuals: Optional[List[float]] = None
    units: str = "order_quantity"
    source: str


class AnomalyRequest(BaseModel):
    top_n: int = Field(default=20, ge=1, le=500, description="Number of highest-score samples to return")
    threshold: Optional[float] = Field(default=None, description="Custom flag threshold on decision score")


class AnomalyResponse(BaseModel):
    total_samples: int
    n_anomalies: int
    anomaly_rate: float
    anomaly_rate_pct: float
    top_anomaly_indices: List[int]
    top_anomaly_scores: List[float]
    score_stats: Dict[str, float]
    source: str


class SimulationRequest(BaseModel):
    scenario: Union[str, Dict[str, Any]] = Field(
        default="Supplier delayed by 2 weeks",
        description=(
            "Natural-language string or structured dict. "
            "Types: supplier_delay, demand_surge, warehouse_capacity_reduction, shipping_disruption"
        ),
    )
    sim_duration: int = Field(default=90, ge=7, le=730, description="Simulation horizon (days)")


class SimulationResponse(BaseModel):
    scenario_type: str
    kpis: Dict[str, Any]
    baseline_kpis: Dict[str, Any]
    delta_kpis: Dict[str, Any]
    gnn_impact: Dict[str, Any]
    rl_recommendation: Dict[str, Any]
    timeline_events: int
    wall_time_s: float


class InventoryOptRequest(BaseModel):
    current_inventory: float = Field(default=150.0, ge=0, description="Current inventory level (units)")
    demand_forecast:   float = Field(default=25.0,  ge=0, description="Forecasted demand for next step")
    anomaly_signal:    float = Field(default=0.0,   ge=0, le=1, description="Anomaly risk signal [0,1]")
    days_since_reorder: float = Field(default=7.0,  ge=0, description="Days since last reorder")
    in_transit:        float = Field(default=0.0,   ge=0, description="Units currently in transit")
    max_inventory:     float = Field(default=500.0, ge=1, description="Warehouse capacity")
    max_order_qty:     float = Field(default=200.0, ge=1, description="Maximum order quantity")


class InventoryOptResponse(BaseModel):
    should_reorder: bool
    recommended_qty: float
    qty_bin: Optional[int]
    reorder_flag: Optional[int]
    rl_available: bool
    rule_based_fallback: bool
    reasoning: str


# ---------------------------------------------------------------------------
# Startup / Shutdown Events
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def _startup() -> None:
    logger.info("=" * 55)
    logger.info("Supply Chain API — starting up")
    logger.info("Artefacts directory: %s", ARTIFACTS)
    existing = [f.name for f in ARTIFACTS.iterdir() if f.is_file()] if ARTIFACTS.exists() else []
    logger.info("Available artefacts: %s", existing)
    logger.info("=" * 55)


@app.on_event("shutdown")
async def _shutdown() -> None:
    _CACHE.clear()
    logger.info("Supply Chain API — shut down. Cache cleared.")


# ---------------------------------------------------------------------------
# Utility: artefact-not-found helper
# ---------------------------------------------------------------------------

def _missing(name: str) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error":   "artefact_not_found",
            "file":    name,
            "message": (
                f"Artefact '{name}' not found in artifacts/. "
                "Run the corresponding pipeline stage first."
            ),
        },
    )


# ---------------------------------------------------------------------------
# Endpoint: GET /health
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health() -> Dict[str, Any]:
    """Liveness check — always returns 200 OK if the server is running."""
    return {
        "status": "ok",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "1.0.0",
    }


# ---------------------------------------------------------------------------
# Endpoint: GET /artifacts/status
# ---------------------------------------------------------------------------

@app.get("/artifacts/status", tags=["System"])
async def artifacts_status() -> Dict[str, Any]:
    """Return existence status for every expected artefact file."""
    expected = [
        "train.csv", "test.csv", "raw_cleaned.csv",
        "preprocessor.pkl",
        "train_transformed.npy", "test_transformed.npy", "transformation_metadata.json",
        "anomaly_model.pkl", "anomaly_scores_test.npy", "anomaly_flags_test.npy", "anomaly_metrics.json",
        "demand_model.pth", "demand_scaler.pkl", "demand_forecast.npy", "demand_metrics.json",
        "gnn_model.pth", "gnn_graph.pkl", "gnn_pyg_data.pkl", "gnn_metrics.json", "gnn_node_predictions.npy",
        "rl_model/final.zip", "rl_metrics.json",
        "simulation_results.json", "simulation_timeline.json",
    ]
    status = {}
    for name in expected:
        p = ARTIFACTS / name
        status[name] = {
            "exists":   p.exists(),
            "size_kb":  round(p.stat().st_size / 1024, 1) if p.exists() else None,
        }
    n_present = sum(1 for v in status.values() if v["exists"])
    return {
        "total_expected":  len(expected),
        "total_present":   n_present,
        "readiness_pct":   round(n_present / len(expected) * 100, 1),
        "artefacts":       status,
    }


# ---------------------------------------------------------------------------
# Endpoint: GET /metrics/all
# ---------------------------------------------------------------------------

@app.get("/metrics/all", tags=["Metrics"])
async def metrics_all() -> Dict[str, Any]:
    """Return aggregated metrics from all available JSON artefact files."""
    metric_files = {
        "transformation": "transformation_metadata.json",
        "anomaly":        "anomaly_metrics.json",
        "demand":         "demand_metrics.json",
        "gnn":            "gnn_metrics.json",
        "rl":             "rl_metrics.json",
        "simulation":     "simulation_results.json",
    }
    result: Dict[str, Any] = {}
    for key, fname in metric_files.items():
        if _art_exists(fname):
            try:
                data = _get(f"json_{key}", _load_json_art, fname)
                # Return only top-level scalar/dict values (avoid huge lists)
                result[key] = {
                    k: v for k, v in data.items()
                    if not isinstance(v, list) or len(v) <= 10
                }
            except Exception as exc:
                result[key] = {"error": str(exc)}
        else:
            result[key] = {"status": "not_available"}
    return result


# ---------------------------------------------------------------------------
# Endpoint: POST /forecast
# ---------------------------------------------------------------------------

@app.post("/forecast", response_model=ForecastResponse, tags=["Demand Forecasting"])
async def forecast(req: ForecastRequest) -> ForecastResponse:
    """
    Return ``n_steps`` of forecasted demand values from the trained LSTM.

    Loads ``demand_forecast.npy`` (shape 2×N: row 0 = forecast, row 1 = actuals).
    If the file is unavailable returns HTTP 503.
    """
    if not _art_exists("demand_forecast.npy"):
        raise _missing("demand_forecast.npy")

    try:
        arr = _get("demand_forecast", _load_npy, "demand_forecast.npy")

        if arr.ndim == 2 and arr.shape[0] == 2:
            forecast_vals = arr[0].tolist()
            actual_vals   = arr[1].tolist()
        else:
            forecast_vals = arr.tolist()
            actual_vals   = []

        n = min(req.n_steps, len(forecast_vals))
        steps = list(range(1, n + 1))

        return ForecastResponse(
            steps    = steps,
            forecast = [round(float(v), 4) for v in forecast_vals[:n]],
            actuals  = [round(float(v), 4) for v in actual_vals[:n]] if (req.use_actuals and actual_vals) else None,
            source   = "demand_forecast.npy (LSTM)",
        )
    except Exception as exc:
        logger.error("/forecast error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Endpoint: POST /detect_anomaly
# ---------------------------------------------------------------------------

@app.post("/detect_anomaly", response_model=AnomalyResponse, tags=["Anomaly Detection"])
async def detect_anomaly(req: AnomalyRequest) -> AnomalyResponse:
    """
    Return anomaly flags and scores from the trained IsolationForest.

    Loads ``anomaly_scores_test.npy`` and ``anomaly_flags_test.npy``.
    """
    if not _art_exists("anomaly_scores_test.npy"):
        raise _missing("anomaly_scores_test.npy")

    try:
        scores = _get("anomaly_scores", _load_npy, "anomaly_scores_test.npy")

        if req.threshold is not None:
            flags = (scores < req.threshold).astype(np.int8)
        elif _art_exists("anomaly_flags_test.npy"):
            flags = _get("anomaly_flags", _load_npy, "anomaly_flags_test.npy")
        else:
            flags = (scores < 0).astype(np.int8)

        n_anom = int(flags.sum())
        rate   = float(flags.mean())

        # Top-N most anomalous by lowest score
        top_idx  = np.argsort(scores)[:req.top_n].tolist()
        top_scores = scores[top_idx].tolist()

        score_stats = {
            "min":  round(float(scores.min()),    6),
            "p25":  round(float(np.percentile(scores, 25)), 6),
            "mean": round(float(scores.mean()),   6),
            "p75":  round(float(np.percentile(scores, 75)), 6),
            "max":  round(float(scores.max()),    6),
        }

        return AnomalyResponse(
            total_samples       = int(len(scores)),
            n_anomalies         = n_anom,
            anomaly_rate        = round(rate, 6),
            anomaly_rate_pct    = round(rate * 100, 2),
            top_anomaly_indices = [int(i) for i in top_idx],
            top_anomaly_scores  = [round(float(s), 6) for s in top_scores],
            score_stats         = score_stats,
            source              = "IsolationForest (anomaly_scores_test.npy)",
        )
    except Exception as exc:
        logger.error("/detect_anomaly error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Endpoint: GET /network_health
# ---------------------------------------------------------------------------

@app.get("/network_health", tags=["GNN"])
async def network_health() -> Dict[str, Any]:
    """
    Return GNN node risk scores and graph statistics.

    Loads ``gnn_metrics.json`` and ``gnn_node_predictions.npy``.
    """
    if not _art_exists("gnn_metrics.json"):
        raise _missing("gnn_metrics.json")

    try:
        metrics = _get("gnn_metrics", _load_json_art, "gnn_metrics.json")

        # Build a concise node-risk table from metrics
        node_scores = metrics.get("config", {})
        top_risk    = sorted(
            [item for item in metrics.get("top_risk_nodes", [])],
            key=lambda x: x.get("risk_prob", 0),
            reverse=True,
        ) if "top_risk_nodes" in metrics else []

        return {
            "n_nodes":           metrics.get("n_nodes",         "N/A"),
            "n_edges":           metrics.get("n_edges",         "N/A"),
            "n_markets":         metrics.get("n_markets",       "N/A"),
            "n_regions":         metrics.get("n_regions",       "N/A"),
            "n_segments":        metrics.get("n_segments",      "N/A"),
            "n_high_risk_nodes": metrics.get("n_high_risk_nodes","N/A"),
            "test_accuracy":     metrics.get("test_accuracy",   "N/A"),
            "test_f1":           metrics.get("test_f1",         "N/A"),
            "test_precision":    metrics.get("test_precision",  "N/A"),
            "test_recall":       metrics.get("test_recall",     "N/A"),
            "top_risk_nodes":    top_risk[:15],
            "source":            "gnn_metrics.json (SupplyChainGCN)",
        }
    except Exception as exc:
        logger.error("/network_health error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Endpoint: POST /simulate_disruption
# ---------------------------------------------------------------------------

@app.post("/simulate_disruption", response_model=SimulationResponse, tags=["Simulation"])
async def simulate_disruption(req: SimulationRequest) -> SimulationResponse:
    """
    Run a What-If SimPy scenario and return network-wide impact metrics.

    Accepts natural-language strings or structured dicts.
    Integrates GNN + RL agent for enriched output.
    """
    try:
        from src.components.simulation import SimulationConfig, SimulationEngine

        config = SimulationConfig(sim_duration=req.sim_duration)
        engine = SimulationEngine(config)

        result = engine.run(req.scenario)

        return SimulationResponse(
            scenario_type    = result.scenario.get("type", "custom"),
            kpis             = result.kpis,
            baseline_kpis    = result.baseline_kpis,
            delta_kpis       = result.delta_kpis,
            gnn_impact       = {
                k: v for k, v in result.gnn_impact.items()
                if k != "node_risk_scores"
            },
            rl_recommendation = result.rl_recommendations,
            timeline_events   = len(result.timeline),
            wall_time_s       = result.wall_time_s,
        )
    except Exception as exc:
        logger.error("/simulate_disruption error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Endpoint: POST /optimize_inventory
# ---------------------------------------------------------------------------

@app.post("/optimize_inventory", response_model=InventoryOptResponse, tags=["RL Optimizer"])
async def optimize_inventory(req: InventoryOptRequest) -> InventoryOptResponse:
    """
    Query the trained PPO policy for a reorder recommendation.

    Falls back to a simple rule-based policy (reorder if inventory <
    20 % of capacity) when the RL model is unavailable.
    """
    try:
        from src.components.simulation import RLPolicyAdvisor

        rl_model_dir = str(ARTIFACTS / "rl_model")
        advisor      = _get(
            "rl_advisor",
            RLPolicyAdvisor,
            rl_model_dir,
        )
        advice = advisor.advise(
            inventory_level    = req.current_inventory,
            demand_forecast    = req.demand_forecast,
            anomaly_signal     = req.anomaly_signal,
            days_since_reorder = req.days_since_reorder,
            in_transit         = req.in_transit,
            max_inventory      = req.max_inventory,
            max_order_qty      = req.max_order_qty,
        )

        if advice.get("rl_available"):
            reasoning = (
                f"PPO policy recommends {'REORDER' if advice['should_reorder'] else 'HOLD'}. "
                f"Qty bin {advice.get('qty_bin', '?')}/9 → "
                f"{advice['recommended_qty']:.1f} units."
            )
            return InventoryOptResponse(
                should_reorder      = advice["should_reorder"],
                recommended_qty     = advice["recommended_qty"],
                qty_bin             = advice.get("qty_bin"),
                reorder_flag        = advice.get("reorder_flag"),
                rl_available        = True,
                rule_based_fallback = False,
                reasoning           = reasoning,
            )
        else:
            # Rule-based fallback
            threshold   = req.max_inventory * 0.20
            should_reorder = req.current_inventory < threshold
            qty          = req.max_order_qty * 0.5 if should_reorder else 0.0
            reasoning    = (
                f"RL model unavailable — using rule-based policy. "
                f"Inventory ({req.current_inventory:.0f}) "
                f"{'<' if should_reorder else '>='} 20% capacity ({threshold:.0f}). "
                f"{'Reorder' if should_reorder else 'Hold'}."
            )
            return InventoryOptResponse(
                should_reorder      = should_reorder,
                recommended_qty     = round(qty, 2),
                qty_bin             = None,
                reorder_flag        = None,
                rl_available        = False,
                rule_based_fallback = True,
                reasoning           = reasoning,
            )
    except Exception as exc:
        logger.error("/optimize_inventory error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Global exception handler — returns structured JSON on unhandled errors
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception at %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "detail": str(exc)},
    )


# ---------------------------------------------------------------------------
# Dev entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host    = "0.0.0.0",
        port    = 8000,
        reload  = True,
        workers = 1,   # single worker — CPU-only, model cache is in-process
    )
