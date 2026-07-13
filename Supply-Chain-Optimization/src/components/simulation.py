"""
What-If Scenario Simulation Engine
====================================
Uses SimPy (discrete-event simulation) to model the supply-chain network
and propagate user-defined disruption scenarios through the GNN + RL agent,
returning quantified network-wide impact metrics.

Architecture Overview
---------------------

    User Scenario Input (natural-language or structured dict)
              │
              ▼
    ScenarioParser.parse()     — maps text/dict → SimPy event parameters
              │
              ▼
    SupplyChainSimulation      — SimPy DES model with:
      ├── SupplierNode          (generates supply with optional delays)
      ├── WarehouseNode         (stores inventory, processes orders)
      └── CustomerNode          (generates demand, records service level)
              │
              ▼
    GNNImpactAnalyser.score()  — loads trained GCN to score disruption risk
                                  for affected graph nodes
              │
              ▼
    RLPolicyAdvisor.advise()   — loads trained PPO to recommend reorder
                                  actions under the disrupted scenario
              │
              ▼
    SimulationResult           — structured impact report:
      • KPIs (service level, stockout rate, total cost)
      • Per-node risk scores from GNN
      • RL-recommended reorder quantities
      • Timeline of SimPy events

Supported Scenario Types
------------------------
  "supplier_delay"       — supplier delayed by N days/weeks
  "demand_surge"         — demand spikes by X %
  "warehouse_capacity_reduction" — capacity drops by X %
  "shipping_disruption"  — shipping takes longer by N days
  "custom"               — pass any parameter dict directly

SimPy Model Detail
------------------
The simulation runs in discrete time (one SimPy "tick" = one day).
Entities: Supplier → Warehouse → Customer.

  • Supplier generates supply batches every `supply_interval` ticks.
  • A delay disruption adds `delay_days` ticks to the supplier process.
  • Warehouse holds stock, fills customer orders, triggers reorders when
    stock drops below the reorder point (computed by the RL policy).
  • Customer arrives every tick and requests `demand` units.

Outputs (saved to artifacts/)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  artifacts/simulation_results.json   — full impact report
  artifacts/simulation_timeline.json  — per-tick event log

Usage
-----
    from src.components.simulation import SimulationEngine, ScenarioConfig

    engine = SimulationEngine()

    # Natural-language scenario
    result = engine.run("Supplier delayed by 2 weeks")

    # Structured scenario
    result = engine.run({
        "type":        "supplier_delay",
        "delay_days":  14,
        "affected_nodes": ["MKT::Europe", "RGN::Western Europe"],
    })
    print(result.summary())
"""

import gc
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import numpy as np

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import ensure_dir, load_json, load_object, save_json

# ---------------------------------------------------------------------------
# Optional heavy imports
# ---------------------------------------------------------------------------

try:
    import simpy
    _SIMPY_AVAILABLE = True
except ImportError:
    _SIMPY_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from stable_baselines3 import PPO
    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False


def _require_simpy() -> None:
    if not _SIMPY_AVAILABLE:
        raise ImportError(
            "SimPy not installed.\n"
            "  pip install simpy"
        )


def _artifacts_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
    )


# ---------------------------------------------------------------------------
# Scenario Parser
# ---------------------------------------------------------------------------

class ScenarioParser:
    """
    Converts a user-supplied scenario (natural language string or dict) into
    a normalised parameter dictionary understood by the simulation engine.

    Supported natural-language patterns
    ------------------------------------
    • "Supplier delayed by 2 weeks"
    • "Demand surges by 30 percent"
    • "Warehouse capacity reduced by 40%"
    • "Shipping takes 5 extra days"
    • Any dict with key "type" is passed through unchanged.
    """

    # Regex patterns → (scenario_type, param_key, unit_multiplier)
    _PATTERNS: List[Tuple[re.Pattern, str, str, float]] = [
        (
            re.compile(r"supplier.*(delay|late|slow).*?(\d+\.?\d*)\s*(day|week|month)", re.I),
            "supplier_delay", "delay_days",
            {"day": 1.0, "week": 7.0, "month": 30.0},
        ),
        (
            re.compile(r"demand.*(surge|spike|increase|jump).*?(\d+\.?\d*)\s*(%|percent)", re.I),
            "demand_surge", "surge_pct", None,
        ),
        (
            re.compile(r"(warehouse|capacity).*(reduc|cut|drop|limit).*?(\d+\.?\d*)\s*(%|percent)", re.I),
            "warehouse_capacity_reduction", "reduction_pct", None,
        ),
        (
            re.compile(r"(ship|transit|transport).*?(\d+\.?\d*).*?(day|week)", re.I),
            "shipping_disruption", "extra_days",
            {"day": 1.0, "week": 7.0},
        ),
    ]

    @classmethod
    def parse(cls, scenario: Union[str, Dict]) -> Dict[str, Any]:
        """
        Parse a scenario into a normalised parameter dict.

        Parameters
        ----------
        scenario : str | dict
            Natural-language description or structured dict.

        Returns
        -------
        dict with at least keys: ``type``, plus scenario-specific params.
        """
        if isinstance(scenario, dict):
            if "type" not in scenario:
                scenario = {"type": "custom", **scenario}
            logger.info("ScenarioParser: dict input | type=%s", scenario.get("type"))
            return scenario

        text = str(scenario).strip()
        logger.info("ScenarioParser: parsing '%s'", text)

        # Try each pattern
        for pattern, sc_type, param_key, multipliers in cls._PATTERNS:
            m = pattern.search(text)
            if m:
                groups = [g for g in m.groups() if g is not None]
                # Extract numeric value
                num_str = next((g for g in groups if re.match(r"^\d+\.?\d*$", g)), None)
                if num_str is None:
                    continue
                value = float(num_str)

                # Apply unit multiplier if needed
                if multipliers:
                    unit_str = groups[-1].lower()
                    for unit_key, factor in multipliers.items():
                        if unit_str.startswith(unit_key):
                            value *= factor
                            break

                parsed = {
                    "type":    sc_type,
                    param_key: value,
                    "source_text": text,
                }
                logger.info("ScenarioParser: matched '%s' | params=%s", sc_type, parsed)
                return parsed

        # Fallback: treat as generic disruption
        logger.warning("ScenarioParser: no pattern matched — using generic disruption.")
        return {
            "type":       "custom",
            "description": text,
            "source_text": text,
        }


# ---------------------------------------------------------------------------
# SimPy Node Models
# ---------------------------------------------------------------------------

class SupplierNode:
    """
    SimPy process: generates supply batches at regular intervals.

    Parameters
    ----------
    env              : simpy.Environment
    warehouse        : simpy.Container  — destination for supply batches.
    supply_qty       : float  — units generated per interval.
    supply_interval  : int    — ticks between supply batches.
    delay_days       : int    — additional delay added to every batch (disruption).
    name             : str
    event_log        : list   — shared mutable log for timeline events.
    """

    def __init__(
        self,
        env:             "simpy.Environment",
        warehouse:       "simpy.Container",
        supply_qty:      float,
        supply_interval: int,
        delay_days:      int   = 0,
        name:            str   = "Supplier",
        event_log:       Optional[List[Dict]] = None,
    ) -> None:
        self.env             = env
        self.warehouse       = warehouse
        self.supply_qty      = supply_qty
        self.supply_interval = supply_interval
        self.delay_days      = delay_days
        self.name            = name
        self.event_log       = event_log if event_log is not None else []
        self.total_supplied  = 0.0
        self.n_deliveries    = 0

        # Kick off the process
        self.process = env.process(self._run())

    def _run(self) -> Generator:
        while True:
            # Wait for the supply interval
            yield self.env.timeout(self.supply_interval)

            # Apply disruption delay (if any)
            if self.delay_days > 0:
                self._log(f"DELAY: {self.name} delayed by {self.delay_days} days.")
                yield self.env.timeout(self.delay_days)

            # Deliver supply to warehouse (don't overflow)
            available_space = self.warehouse.capacity - self.warehouse.level
            delivered = min(self.supply_qty, available_space)
            if delivered > 0:
                yield self.warehouse.put(delivered)
                self.total_supplied += delivered
                self.n_deliveries   += 1
                self._log(
                    f"SUPPLY: {self.name} delivered {delivered:.1f} units "
                    f"(warehouse={self.warehouse.level:.1f})"
                )

    def _log(self, msg: str) -> None:
        self.event_log.append({"time": self.env.now, "source": self.name, "event": msg})
        logger.debug("[SimPy t=%d] %s", int(self.env.now), msg)


class WarehouseNode:
    """
    SimPy container + reorder logic.

    When inventory drops below the reorder point, a reorder request is
    generated.  If an RL policy is available, it computes the optimal
    reorder quantity; otherwise a fixed quantity is used.

    Parameters
    ----------
    env            : simpy.Environment
    container      : simpy.Container
    reorder_point  : float  — trigger threshold for reordering.
    reorder_qty    : float  — default fixed reorder quantity.
    rl_policy      : callable | None  — if provided, called with (inventory_level,
                       demand_forecast, anomaly_signal) → recommended_qty.
    name           : str
    event_log      : list
    """

    def __init__(
        self,
        env:           "simpy.Environment",
        container:     "simpy.Container",
        reorder_point: float,
        reorder_qty:   float,
        rl_policy:     Optional[Any] = None,
        name:          str = "Warehouse",
        event_log:     Optional[List[Dict]] = None,
    ) -> None:
        self.env           = env
        self.container     = container
        self.reorder_point = reorder_point
        self.reorder_qty   = reorder_qty
        self.rl_policy     = rl_policy
        self.name          = name
        self.event_log     = event_log if event_log is not None else []
        self.n_reorders    = 0
        self.total_reordered = 0.0

    def check_reorder(
        self,
        demand_forecast: float = 0.0,
        anomaly_signal:  float = 0.0,
    ) -> float:
        """
        Check inventory and place a reorder if below reorder point.

        Returns
        -------
        float — quantity recommended for reorder (0 if none).
        """
        if self.container.level <= self.reorder_point:
            if self.rl_policy is not None:
                try:
                    # Build obs vector matching InventoryOptimizationEnv
                    max_inv  = self.container.capacity
                    max_qty  = self.reorder_qty * 2
                    obs = np.array([
                        min(self.container.level / max(max_inv, 1), 1.0),
                        min(demand_forecast     / max(max_qty, 1),  1.0),
                        min(max(anomaly_signal, 0.0), 1.0),
                        0.5,  # days_since_last_reorder (unknown here — use mid)
                        0.0,  # in_transit (unknown here — assume 0)
                    ], dtype=np.float32)
                    action, _ = self.rl_policy.predict(obs, deterministic=True)
                    qty_bin   = int(action[0])
                    reorder_flag = int(action[1])
                    if reorder_flag == 1:
                        qty = (qty_bin / 9.0) * max_qty
                    else:
                        qty = 0.0
                    logger.debug(
                        "[Warehouse] RL policy recommends qty=%.1f (bin=%d, flag=%d)",
                        qty, qty_bin, reorder_flag,
                    )
                except Exception as rl_err:
                    logger.warning("RL policy query failed (%s) — using fixed qty.", rl_err)
                    qty = self.reorder_qty
            else:
                qty = self.reorder_qty

            if qty > 0:
                self.n_reorders += 1
                self.total_reordered += qty
                msg = (
                    f"REORDER: {self.name} triggered reorder of {qty:.1f} units "
                    f"(level={self.container.level:.1f} <= rop={self.reorder_point:.1f})"
                )
                self.event_log.append({"time": self.env.now, "source": self.name, "event": msg})
                logger.debug("[SimPy t=%d] %s", int(self.env.now), msg)
            return qty
        return 0.0


class CustomerNode:
    """
    SimPy process: generates demand every tick and records service level.

    Parameters
    ----------
    env          : simpy.Environment
    warehouse    : simpy.Container
    demand_series : np.ndarray  — per-tick demand values.
    surge_pct    : float  — demand multiplier (1.0 = no surge, 1.3 = +30%).
    name         : str
    event_log    : list
    """

    def __init__(
        self,
        env:           "simpy.Environment",
        warehouse:     "simpy.Container",
        demand_series: np.ndarray,
        surge_pct:     float = 1.0,
        name:          str   = "Customer",
        event_log:     Optional[List[Dict]] = None,
    ) -> None:
        self.env           = env
        self.warehouse     = warehouse
        self.demand_series = demand_series
        self.surge_pct     = surge_pct
        self.name          = name
        self.event_log     = event_log if event_log is not None else []

        self.total_demand    = 0.0
        self.total_fulfilled = 0.0
        self.total_stockout  = 0.0
        self.n_stockouts     = 0

        self.process = env.process(self._run())

    def _run(self) -> Generator:
        t = 0
        while True:
            yield self.env.timeout(1)  # arrive every tick

            # Demand at current tick (with optional surge)
            raw_demand = float(
                self.demand_series[t % len(self.demand_series)]
            ) * self.surge_pct
            t += 1

            self.total_demand += raw_demand

            # Fulfil from warehouse
            available  = self.warehouse.level
            fulfilled  = min(raw_demand, available)
            stockout   = raw_demand - fulfilled

            if fulfilled > 0:
                yield self.warehouse.get(fulfilled)
                self.total_fulfilled += fulfilled

            if stockout > 0:
                self.total_stockout += stockout
                self.n_stockouts    += 1
                msg = (
                    f"STOCKOUT: {self.name} | demand={raw_demand:.1f} | "
                    f"fulfilled={fulfilled:.1f} | stockout={stockout:.1f}"
                )
                self.event_log.append({"time": self.env.now, "source": self.name, "event": msg})
                logger.debug("[SimPy t=%d] %s", int(self.env.now), msg)

    @property
    def service_level(self) -> float:
        if self.total_demand == 0:
            return 1.0
        return self.total_fulfilled / self.total_demand

    @property
    def stockout_rate(self) -> float:
        if self.total_demand == 0:
            return 0.0
        return self.total_stockout / self.total_demand


# ---------------------------------------------------------------------------
# GNN Impact Analyser
# ---------------------------------------------------------------------------

class GNNImpactAnalyser:
    """
    Loads the trained GCN to score disruption risk for scenario-affected nodes.

    Falls back gracefully if the GNN artefacts are absent.

    Parameters
    ----------
    gnn_model_path  : str  — path to ``gnn_model.pth``.
    gnn_pyg_path    : str  — path to ``gnn_pyg_data.pkl``.
    gnn_metrics_path : str — path to ``gnn_metrics.json``.
    """

    def __init__(
        self,
        gnn_model_path:   str,
        gnn_pyg_path:     str,
        gnn_metrics_path: str,
    ) -> None:
        self.gnn_model_path   = gnn_model_path
        self.gnn_pyg_path     = gnn_pyg_path
        self.gnn_metrics_path = gnn_metrics_path
        self._model           = None
        self._pyg_data        = None
        self._metadata: Dict  = {}

    def _lazy_load(self) -> bool:
        """Load GNN artefacts on first call (lazy initialisation)."""
        if self._model is not None:
            return True

        missing = [
            p for p in [self.gnn_model_path, self.gnn_pyg_path]
            if not Path(p).exists()
        ]
        if missing:
            logger.warning(
                "GNNImpactAnalyser: missing artefacts %s — scoring unavailable.", missing
            )
            return False

        try:
            if not _TORCH_AVAILABLE:
                logger.warning("GNNImpactAnalyser: PyTorch not available.")
                return False

            # Load GCN metadata to reconstruct architecture
            if Path(self.gnn_metrics_path).exists():
                self._metadata = load_json(self.gnn_metrics_path)

            cfg       = self._metadata.get("config", {})
            in_feats  = int(cfg.get("in_feats",  8))
            hidden    = int(cfg.get("hidden_dim", 32))
            n_classes = int(cfg.get("num_classes", 2))

            # Import locally to avoid top-level dependency issues
            from src.components.network_gnn import SupplyChainGCN
            model = SupplyChainGCN(
                in_channels = in_feats,
                hidden_dim  = hidden,
                num_classes = n_classes,
            )
            state = torch.load(self.gnn_model_path, map_location="cpu")
            model.load_state_dict(state)
            model.eval()
            self._model = model

            self._pyg_data = load_object(self.gnn_pyg_path)
            logger.info("GNNImpactAnalyser: GCN loaded | in=%d | hidden=%d | classes=%d",
                        in_feats, hidden, n_classes)
            return True
        except Exception as err:
            logger.warning("GNNImpactAnalyser: failed to load GCN — %s", err)
            return False

    def score(
        self,
        affected_nodes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run inference on the supply-chain graph and return node risk scores.

        Parameters
        ----------
        affected_nodes : list[str] | None
            Node labels (e.g., ["MKT::Europe"]) that the scenario directly
            disrupts.  If None, returns scores for all nodes.

        Returns
        -------
        dict with keys:
          - ``node_risk_scores``  : list of {node, risk_prob, label}
          - ``high_risk_count``   : int
          - ``mean_risk_prob``    : float
          - ``affected_avg_risk`` : float (mean risk of directly affected nodes)
        """
        stage = "gnn_score"
        try:
            if not self._lazy_load():
                return {
                    "node_risk_scores":   [],
                    "high_risk_count":    0,
                    "mean_risk_prob":     0.0,
                    "affected_avg_risk":  0.0,
                    "gnn_available":      False,
                }

            with torch.no_grad():
                data      = self._pyg_data
                log_probs = self._model(data.x, data.edge_index)
                probs     = log_probs.exp()          # (N, num_classes)
                preds     = probs.argmax(dim=-1)     # (N,)
                risk_prob = probs[:, 1].cpu().numpy() # P(high_risk)
                preds_np  = preds.cpu().numpy()

            n = data.num_nodes
            # Try to get node labels from metadata
            node_labels = self._metadata.get("config", {}).get("node_labels", [])
            if not node_labels or len(node_labels) != n:
                node_labels = [f"node_{i}" for i in range(n)]

            scores_list = [
                {
                    "node":      node_labels[i],
                    "risk_prob": float(round(risk_prob[i], 4)),
                    "label":     int(preds_np[i]),
                }
                for i in range(n)
            ]

            high_risk_count = int((preds_np == 1).sum())
            mean_risk       = float(risk_prob.mean())

            # Score affected nodes specifically
            affected_risks = []
            if affected_nodes:
                for item in scores_list:
                    if item["node"] in affected_nodes:
                        affected_risks.append(item["risk_prob"])

            affected_avg = float(np.mean(affected_risks)) if affected_risks else mean_risk

            logger.info(
                "[%s] GNN scored %d nodes | high_risk=%d | mean_risk=%.4f | "
                "affected_avg=%.4f",
                stage, n, high_risk_count, mean_risk, affected_avg,
            )

            return {
                "node_risk_scores":   scores_list,
                "high_risk_count":    high_risk_count,
                "mean_risk_prob":     round(mean_risk, 4),
                "affected_avg_risk":  round(affected_avg, 4),
                "n_nodes_scored":     n,
                "gnn_available":      True,
            }
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e


# ---------------------------------------------------------------------------
# RL Policy Advisor
# ---------------------------------------------------------------------------

class RLPolicyAdvisor:
    """
    Loads the trained PPO model and provides action recommendations.

    Falls back gracefully if the RL artefacts are absent.

    Parameters
    ----------
    model_dir : str  — directory containing ``final.zip``.
    """

    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self._model    = None

    def _lazy_load(self) -> bool:
        """Load PPO model on first call."""
        if self._model is not None:
            return True

        zip_path = os.path.join(self.model_dir, "final.zip")
        if not Path(zip_path).exists():
            logger.warning(
                "RLPolicyAdvisor: %s not found — recommendations unavailable.", zip_path
            )
            return False

        if not _SB3_AVAILABLE:
            logger.warning("RLPolicyAdvisor: stable-baselines3 not available.")
            return False

        try:
            self._model = PPO.load(zip_path, device="cpu")
            logger.info("RLPolicyAdvisor: PPO model loaded from %s", zip_path)
            return True
        except Exception as err:
            logger.warning("RLPolicyAdvisor: failed to load PPO — %s", err)
            return False

    def advise(
        self,
        inventory_level:  float,
        demand_forecast:  float,
        anomaly_signal:   float,
        days_since_reorder: float = 0.5,
        in_transit:       float = 0.0,
        max_inventory:    float = 500.0,
        max_order_qty:    float = 200.0,
    ) -> Dict[str, Any]:
        """
        Query the PPO policy for a recommended action.

        Returns
        -------
        dict with keys: ``should_reorder``, ``recommended_qty``,
        ``confidence`` (proxy: abs deviation from 0.5 action probability).
        """
        stage = "rl_advise"
        try:
            if not self._lazy_load():
                return {
                    "should_reorder":   False,
                    "recommended_qty":  0.0,
                    "confidence":       0.0,
                    "rl_available":     False,
                }

            obs = np.array([
                min(inventory_level  / max(max_inventory, 1), 1.0),
                min(demand_forecast  / max(max_order_qty, 1), 1.0),
                min(max(anomaly_signal, 0.0), 1.0),
                min(max(days_since_reorder, 0.0), 1.0),
                min(max(in_transit / max(max_inventory, 1), 0.0), 1.0),
            ], dtype=np.float32)

            action, _ = self._model.predict(obs, deterministic=True)
            qty_bin      = int(action[0])
            reorder_flag = int(action[1])
            qty          = (qty_bin / 9.0) * max_order_qty if reorder_flag == 1 else 0.0

            logger.debug(
                "[%s] RL advice | bin=%d flag=%d qty=%.1f",
                stage, qty_bin, reorder_flag, qty,
            )
            return {
                "should_reorder":   bool(reorder_flag == 1),
                "recommended_qty":  round(qty, 2),
                "qty_bin":          qty_bin,
                "reorder_flag":     reorder_flag,
                "rl_available":     True,
            }
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e


# ---------------------------------------------------------------------------
# Simulation Configuration
# ---------------------------------------------------------------------------

@dataclass
class SimulationConfig:
    """
    Static configuration for the SimPy DES model.

    Attributes
    ----------
    sim_duration : int
        Number of simulation ticks (days) to run.
    initial_inventory : float
        Starting warehouse inventory.
    warehouse_capacity : float
        Maximum warehouse capacity.
    supply_qty : float
        Units supplied per supply interval.
    supply_interval : int
        Ticks between supplier deliveries (normal condition).
    reorder_point : float
        Inventory level that triggers a reorder.
    reorder_qty : float
        Default reorder quantity (used when RL policy is unavailable).
    base_demand_mean : float
        Mean demand per tick (used for synthetic demand when no artifact exists).
    base_demand_std : float
        Std deviation of synthetic demand.
    """

    sim_duration:          int   = 90     # 90-day horizon
    initial_inventory:     float = 250.0
    warehouse_capacity:    float = 500.0
    supply_qty:            float = 150.0
    supply_interval:       int   = 7      # weekly deliveries
    reorder_point:         float = 100.0
    reorder_qty:           float = 100.0
    base_demand_mean:      float = 20.0
    base_demand_std:       float = 5.0
    random_state:          int   = 42

    # Artefact paths (for loading prior-stage outputs)
    forecast_path:         str = os.path.join(_artifacts_dir(), "demand_forecast.npy")
    anomaly_scores_path:   str = os.path.join(_artifacts_dir(), "anomaly_scores_test.npy")
    gnn_model_path:        str = os.path.join(_artifacts_dir(), "gnn_model.pth")
    gnn_pyg_path:          str = os.path.join(_artifacts_dir(), "gnn_pyg_data.pkl")
    gnn_metrics_path:      str = os.path.join(_artifacts_dir(), "gnn_metrics.json")
    rl_model_dir:          str = os.path.join(_artifacts_dir(), "rl_model")

    # Output paths
    results_path:          str = os.path.join(_artifacts_dir(), "simulation_results.json")
    timeline_path:         str = os.path.join(_artifacts_dir(), "simulation_timeline.json")


# ---------------------------------------------------------------------------
# Simulation Result
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """
    Full impact report from a scenario simulation run.

    Attributes
    ----------
    scenario : dict
        The parsed scenario parameters.
    kpis : dict
        Key performance indicators (service level, stockout rate, total cost,
        number of reorders, etc.).
    baseline_kpis : dict
        KPIs from a baseline run (no disruption) for comparison.
    delta_kpis : dict
        Percentage change: (scenario - baseline) / |baseline| × 100.
    gnn_impact : dict
        Node-level risk scores from the GNN.
    rl_recommendations : dict
        RL policy action recommendation for the disrupted state.
    timeline : list[dict]
        Per-event log from SimPy.
    wall_time_s : float
        Wall-clock seconds for the simulation run.
    """

    scenario:          Dict[str, Any]
    kpis:              Dict[str, Any]
    baseline_kpis:     Dict[str, Any]
    delta_kpis:        Dict[str, Any]
    gnn_impact:        Dict[str, Any]
    rl_recommendations: Dict[str, Any]
    timeline:          List[Dict]
    wall_time_s:       float

    def summary(self) -> str:
        """Return a concise human-readable summary string."""
        lines = [
            "=" * 60,
            f"SCENARIO : {self.scenario.get('type', 'unknown')}",
            "=" * 60,
            "KPIs (Scenario vs Baseline):",
            f"  Service Level   : {self.kpis.get('service_level', 0):.2%}  "
                f"(baseline {self.baseline_kpis.get('service_level', 0):.2%}, "
                f"delta {self.delta_kpis.get('service_level_delta_pct', 0):+.1f}%)",
            f"  Stockout Rate   : {self.kpis.get('stockout_rate', 0):.2%}  "
                f"(baseline {self.baseline_kpis.get('stockout_rate', 0):.2%})",
            f"  Total Stockout  : {self.kpis.get('total_stockout', 0):.1f} units",
            f"  Reorders        : {self.kpis.get('n_reorders', 0)}",
            f"  Disruption Cost : {self.delta_kpis.get('estimated_disruption_cost', 0):.2f}",
            "",
            "GNN Network Impact:",
            f"  High-Risk Nodes : {self.gnn_impact.get('high_risk_count', 'N/A')}",
            f"  Mean Risk Score : {self.gnn_impact.get('mean_risk_prob', 'N/A')}",
            f"  Affected Nodes  : {self.gnn_impact.get('affected_avg_risk', 'N/A')}",
            "",
            "RL Recommendation:",
            f"  Should Reorder  : {self.rl_recommendations.get('should_reorder', 'N/A')}",
            f"  Recommended Qty : {self.rl_recommendations.get('recommended_qty', 'N/A')}",
            "",
            f"Wall-clock time   : {self.wall_time_s:.2f} s",
            "=" * 60,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Simulation Engine
# ---------------------------------------------------------------------------

class SimulationEngine:
    """
    Orchestrates What-If scenario simulation using SimPy, GNN, and RL.

    Parameters
    ----------
    config : SimulationConfig | None
        Configuration object.  Defaults to ``SimulationConfig()``.

    Examples
    --------
    >>> engine = SimulationEngine()
    >>> result = engine.run("Supplier delayed by 2 weeks")
    >>> print(result.summary())

    >>> result = engine.run({
    ...     "type": "demand_surge",
    ...     "surge_pct": 40,
    ...     "affected_nodes": ["MKT::Europe"],
    ... })
    """

    def __init__(self, config: Optional[SimulationConfig] = None) -> None:
        _require_simpy()
        self.config  = config or SimulationConfig()
        self._gnn    = GNNImpactAnalyser(
            gnn_model_path   = self.config.gnn_model_path,
            gnn_pyg_path     = self.config.gnn_pyg_path,
            gnn_metrics_path = self.config.gnn_metrics_path,
        )
        self._rl = RLPolicyAdvisor(model_dir=self.config.rl_model_dir)
        logger.info("SimulationEngine initialised.")

    # ------------------------------------------------------------------
    # Internal: Load Signals
    # ------------------------------------------------------------------

    def _load_demand(self) -> np.ndarray:
        """Load demand series from artifact; fall back to synthetic."""
        if Path(self.config.forecast_path).exists():
            raw = np.load(self.config.forecast_path, allow_pickle=False)
            series = raw[0] if raw.ndim == 2 else raw
            series = np.clip(series, 0, None).astype(np.float32)
            logger.info("Demand loaded from artifact | len=%d | mean=%.2f",
                        len(series), float(series.mean()))
            return series
        else:
            rng = np.random.RandomState(self.config.random_state)
            series = np.clip(
                rng.normal(self.config.base_demand_mean,
                           self.config.base_demand_std,
                           self.config.sim_duration),
                0, None,
            ).astype(np.float32)
            logger.warning("demand_forecast.npy not found — using synthetic demand (mean=%.1f).",
                           self.config.base_demand_mean)
            return series

    def _load_anomaly(self) -> np.ndarray:
        """Load anomaly scores from artifact; fall back to zeros."""
        if Path(self.config.anomaly_scores_path).exists():
            scores = np.load(self.config.anomaly_scores_path, allow_pickle=False).astype(np.float32)
            # Normalise to [0, 1]
            smin, smax = scores.min(), scores.max()
            scores = (scores - smin) / (smax - smin + 1e-8)
            logger.info("Anomaly scores loaded | len=%d", len(scores))
            return scores
        logger.warning("anomaly_scores_test.npy not found — using zero anomaly signal.")
        return np.zeros(self.config.sim_duration, dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal: Run One SimPy Simulation
    # ------------------------------------------------------------------

    def _run_simpy(
        self,
        demand_series:    np.ndarray,
        anomaly_scores:   np.ndarray,
        delay_days:       int   = 0,
        surge_pct:        float = 1.0,
        capacity_factor:  float = 1.0,
        extra_transit:    int   = 0,
        use_rl:           bool  = True,
    ) -> Tuple["CustomerNode", "WarehouseNode", List[Dict]]:
        """
        Build and run one SimPy simulation with the given disruption parameters.

        Returns
        -------
        (customer, warehouse, event_log) : tuple
        """
        event_log: List[Dict] = []

        env = simpy.Environment()

        # Warehouse container
        capacity   = self.config.warehouse_capacity * capacity_factor
        warehouse  = simpy.Container(
            env,
            capacity = capacity,
            init     = min(self.config.initial_inventory, capacity),
        )

        # RL policy (lazy-load once)
        rl_policy = self._rl._model if (use_rl and self._rl._lazy_load()) else None

        # Supplier
        SupplierNode(
            env             = env,
            warehouse       = warehouse,
            supply_qty      = self.config.supply_qty,
            supply_interval = self.config.supply_interval + extra_transit,
            delay_days      = delay_days,
            name            = "Supplier",
            event_log       = event_log,
        )

        # Customer
        customer = CustomerNode(
            env           = env,
            warehouse     = warehouse,
            demand_series = demand_series,
            surge_pct     = surge_pct,
            name          = "Customer",
            event_log     = event_log,
        )

        # Warehouse reorder manager
        wh_node = WarehouseNode(
            env           = env,
            container     = warehouse,
            reorder_point = self.config.reorder_point,
            reorder_qty   = self.config.reorder_qty,
            rl_policy     = rl_policy,
            name          = "Warehouse",
            event_log     = event_log,
        )

        # Periodic reorder check process
        def _reorder_checker():
            while True:
                yield env.timeout(1)
                tick_demand  = float(demand_series[int(env.now) % len(demand_series)])
                tick_anomaly = float(anomaly_scores[int(env.now) % len(anomaly_scores)])
                qty = wh_node.check_reorder(
                    demand_forecast = tick_demand,
                    anomaly_signal  = tick_anomaly,
                )
                # If reorder triggered, schedule supplier to deliver (simplified — direct put)
                if qty > 0:
                    available_space = warehouse.capacity - warehouse.level
                    actual_qty = min(qty, available_space)
                    if actual_qty > 0:
                        env.process(_delayed_put(env, warehouse, actual_qty, self.config.supply_interval))

        def _delayed_put(env, container, qty, delay):
            yield env.timeout(delay)
            available = container.capacity - container.level
            actual = min(qty, available)
            if actual > 0:
                yield container.put(actual)

        env.process(_reorder_checker())
        env.run(until=self.config.sim_duration)

        return customer, wh_node, event_log

    # ------------------------------------------------------------------
    # Internal: Compute KPIs
    # ------------------------------------------------------------------

    def _compute_kpis(
        self,
        customer:  "CustomerNode",
        warehouse: "WarehouseNode",
    ) -> Dict[str, Any]:
        return {
            "service_level":    round(customer.service_level, 6),
            "stockout_rate":    round(customer.stockout_rate, 6),
            "total_demand":     round(customer.total_demand, 2),
            "total_fulfilled":  round(customer.total_fulfilled, 2),
            "total_stockout":   round(customer.total_stockout, 2),
            "n_stockout_events": customer.n_stockouts,
            "n_reorders":       warehouse.n_reorders,
            "total_reordered":  round(warehouse.total_reordered, 2),
        }

    # ------------------------------------------------------------------
    # Internal: Delta KPIs
    # ------------------------------------------------------------------

    def _delta_kpis(
        self,
        scenario_kpis: Dict[str, Any],
        baseline_kpis: Dict[str, Any],
        stockout_unit_cost: float = 50.0,
    ) -> Dict[str, Any]:
        """Compute percentage changes and estimated disruption cost."""
        def _pct_change(s, b):
            return round((s - b) / max(abs(b), 1e-8) * 100, 2)

        additional_stockout = scenario_kpis["total_stockout"] - baseline_kpis["total_stockout"]
        return {
            "service_level_delta_pct":  _pct_change(
                scenario_kpis["service_level"], baseline_kpis["service_level"]),
            "stockout_rate_delta_pct":  _pct_change(
                scenario_kpis["stockout_rate"], baseline_kpis["stockout_rate"]),
            "additional_stockout_units": round(max(additional_stockout, 0.0), 2),
            "estimated_disruption_cost": round(max(additional_stockout, 0.0) * stockout_unit_cost, 2),
            "reorder_delta":            scenario_kpis["n_reorders"] - baseline_kpis["n_reorders"],
        }

    # ------------------------------------------------------------------
    # Public API: run()
    # ------------------------------------------------------------------

    def run(
        self,
        scenario: Union[str, Dict],
    ) -> SimulationResult:
        """
        Execute a What-If scenario simulation end-to-end.

        Parameters
        ----------
        scenario : str | dict
            Natural-language description or structured scenario dict.
            See module docstring for supported types and examples.

        Returns
        -------
        SimulationResult

        Raises
        ------
        SupplyChainException  — on any pipeline error.
        """
        try:
            logger.info("=" * 60)
            logger.info("SimulationEngine.run() — STARTED")
            logger.info("Scenario input: %s", scenario)
            logger.info("=" * 60)

            t0 = time.perf_counter()

            # 1. Parse scenario ---------------------------------------------
            parsed = ScenarioParser.parse(scenario)
            sc_type = parsed.get("type", "custom")
            logger.info("Parsed scenario: %s", parsed)

            # Extract disruption parameters
            delay_days      = int(parsed.get("delay_days",     0))
            surge_pct       = 1.0 + float(parsed.get("surge_pct", 0.0)) / 100.0
            reduction_pct   = float(parsed.get("reduction_pct", 0.0)) / 100.0
            capacity_factor = max(0.1, 1.0 - reduction_pct)
            extra_transit   = int(parsed.get("extra_days",     0))
            affected_nodes  = parsed.get("affected_nodes", None)

            logger.info(
                "Disruption params | delay=%d days | surge=%.2fx | "
                "cap_factor=%.2f | extra_transit=%d days",
                delay_days, surge_pct, capacity_factor, extra_transit,
            )

            # 2. Load signals -----------------------------------------------
            demand_series  = self._load_demand()
            anomaly_scores = self._load_anomaly()

            # 3. Baseline simulation (no disruption) -------------------------
            logger.info("=== Running BASELINE simulation ===")
            base_customer, base_wh, _ = self._run_simpy(
                demand_series  = demand_series,
                anomaly_scores = anomaly_scores,
                delay_days     = 0,
                surge_pct      = 1.0,
                capacity_factor= 1.0,
                extra_transit  = 0,
                use_rl         = True,
            )
            baseline_kpis = self._compute_kpis(base_customer, base_wh)
            logger.info("Baseline KPIs: %s", baseline_kpis)

            # 4. Scenario simulation -----------------------------------------
            logger.info("=== Running SCENARIO simulation ===")
            event_log: List[Dict] = []
            sc_customer, sc_wh, event_log = self._run_simpy(
                demand_series  = demand_series,
                anomaly_scores = anomaly_scores,
                delay_days     = delay_days,
                surge_pct      = surge_pct,
                capacity_factor= capacity_factor,
                extra_transit  = extra_transit,
                use_rl         = True,
            )
            scenario_kpis = self._compute_kpis(sc_customer, sc_wh)
            logger.info("Scenario KPIs: %s", scenario_kpis)

            # 5. Delta KPIs -------------------------------------------------
            deltas = self._delta_kpis(scenario_kpis, baseline_kpis)
            logger.info("Delta KPIs: %s", deltas)

            # 6. GNN impact analysis ----------------------------------------
            logger.info("=== GNN Impact Analysis ===")
            gnn_impact = self._gnn.score(affected_nodes=affected_nodes)

            # 7. RL recommendation for disrupted state ----------------------
            logger.info("=== RL Policy Recommendation ===")
            # Use mid-point demand and mean anomaly as representative state
            mid_demand  = float(demand_series[len(demand_series) // 2])
            mean_anomaly = float(anomaly_scores.mean())
            rl_rec = self._rl.advise(
                inventory_level    = self.config.initial_inventory * 0.4,  # disrupted low-stock
                demand_forecast    = mid_demand * surge_pct,
                anomaly_signal     = min(mean_anomaly + 0.2, 1.0),         # elevated risk
                days_since_reorder = 0.5,
                max_inventory      = self.config.warehouse_capacity * capacity_factor,
                max_order_qty      = self.config.reorder_qty * 2,
            )
            logger.info("RL recommendation: %s", rl_rec)

            wall_time = time.perf_counter() - t0

            # 8. Build result -----------------------------------------------
            result = SimulationResult(
                scenario           = parsed,
                kpis               = scenario_kpis,
                baseline_kpis      = baseline_kpis,
                delta_kpis         = deltas,
                gnn_impact         = gnn_impact,
                rl_recommendations = rl_rec,
                timeline           = event_log,
                wall_time_s        = round(wall_time, 3),
            )

            # 9. Persist ----------------------------------------------------
            ensure_dir(os.path.dirname(self.config.results_path))

            full_report = {
                "scenario":          parsed,
                "kpis":              scenario_kpis,
                "baseline_kpis":     baseline_kpis,
                "delta_kpis":        deltas,
                "gnn_impact":        {
                    k: v for k, v in gnn_impact.items() if k != "node_risk_scores"
                },
                "top_risk_nodes":    sorted(
                    gnn_impact.get("node_risk_scores", []),
                    key=lambda x: x["risk_prob"], reverse=True,
                )[:10],
                "rl_recommendation": rl_rec,
                "wall_time_s":       round(wall_time, 3),
            }
            save_json(self.config.results_path, full_report)

            # Save timeline (may be large — trim to 500 events)
            save_json(self.config.timeline_path, event_log[:500])

            logger.info("=" * 60)
            logger.info("SimulationEngine.run() — COMPLETED in %.2f s", wall_time)
            logger.info(
                "  Service level  : %.2f%% (baseline %.2f%%)",
                scenario_kpis["service_level"] * 100,
                baseline_kpis["service_level"] * 100,
            )
            logger.info(
                "  Disruption cost: %.2f", deltas["estimated_disruption_cost"]
            )
            logger.info("=" * 60)

            return result

        except SupplyChainException:
            raise
        except Exception as e:
            raise SupplyChainException(e, sys, context="SimulationEngine.run") from e


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running SimulationEngine as standalone script.")
    try:
        engine = SimulationEngine()

        # Demo: run two scenarios
        scenarios = [
            "Supplier delayed by 2 weeks",
            {"type": "demand_surge", "surge_pct": 30},
        ]

        for sc in scenarios:
            print(f"\nScenario: {sc}")
            result = engine.run(sc)
            print(result.summary())

    except SupplyChainException as exc:
        logger.error("SimulationEngine failed: %s", exc)
        sys.exit(1)
