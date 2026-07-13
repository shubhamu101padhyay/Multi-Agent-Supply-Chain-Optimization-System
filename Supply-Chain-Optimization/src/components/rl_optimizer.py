"""
Reinforcement Learning Inventory Optimizer
==========================================
Trains a PPO agent (Stable-Baselines3) on a custom Gymnasium environment
that models an inventory optimization problem for supply-chain management.

Environment: InventoryOptimizationEnv
--------------------------------------
The agent operates over a discrete time horizon (T steps). At each step it
observes the current system state and decides how much to reorder and when.

State Space (observation)
~~~~~~~~~~~~~~~~~~~~~~~~~
  [0] current_inventory          — units in stock (normalised 0..1)
  [1] demand_forecast            — predicted demand for the next step
                                    (loaded from demand_forecast.npy)
  [2] anomaly_signal             — float in [0,1] from IsolationForest scores
                                    (higher = more anomalous = riskier)
  [3] days_since_last_reorder    — time since last reorder (normalised)
  [4] in_transit_units           — units already ordered but not yet received

Action Space (MultiDiscrete)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  [0] reorder_quantity_bin  — one of N_Q bins (0 = no order, N_Q-1 = max order)
  [1] reorder_flag          — 0 = do not trigger reorder, 1 = trigger reorder
                                (both must align for an order to be placed)

Reward Function
~~~~~~~~~~~~~~~
  R = - holding_cost × inventory
      - stockout_cost × max(0, demand - inventory)
      - ordering_cost × order_placed
      + service_level_bonus × max(0, inventory - demand)

    Encourages the agent to:
      • Avoid stockouts (service-level bonus + stockout penalty)
      • Avoid excess holding (holding cost)
      • Avoid unnecessary orders (ordering cost)

Hardware Constraints
~~~~~~~~~~~~~~~~~~~~
  • CPU-only: no CUDA device referenced anywhere.
  • total_timesteps = 10_000 (default) — finishes in < 60 s on a modern CPU.
  • n_envs = 1 — single environment, no multiprocessing.
  • PPO batch_size = 64, n_steps = 128, n_epochs = 4 — minimal footprint.

Inputs (loaded from artifacts/)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  • demand_forecast.npy   — shape (2, N): [forecast, actuals] from DemandForecasting
  • anomaly_scores_test.npy — raw IsolationForest decision scores
  • demand_metrics.json   — used to log demand context

Outputs (saved to artifacts/)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  • rl_model/                   — SB3 saves a zip here (best_model.zip + final.zip)
  • rl_metrics.json             — training reward history + evaluation metrics
  • rl_policy_summary.json      — policy hyper-parameters snapshot

Usage
-----
    from src.components.rl_optimizer import RLOptimizer, RLConfig
    config = RLConfig()
    optimizer = RLOptimizer(config)
    result = optimizer.run()
    print(result.eval_mean_reward)
"""

import gc
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import ensure_dir, load_json, save_json

# ---------------------------------------------------------------------------
# Optional heavy imports — fail fast with clear install instructions
# ---------------------------------------------------------------------------

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        _GYM_AVAILABLE = True
    except ImportError:
        _GYM_AVAILABLE = False

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import (
        BaseCallback,
        EvalCallback,
        StopTrainingOnRewardThreshold,
    )
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
    _SB3_AVAILABLE = True
except ImportError:
    _SB3_AVAILABLE = False


def _require_libs() -> None:
    if not _GYM_AVAILABLE:
        raise ImportError(
            "gymnasium (or gym) not installed.\n"
            "  pip install gymnasium"
        )
    if not _SB3_AVAILABLE:
        raise ImportError(
            "stable-baselines3 not installed.\n"
            "  pip install stable-baselines3"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _artifacts_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
    )


# ---------------------------------------------------------------------------
# Custom Gymnasium Environment
# ---------------------------------------------------------------------------

class InventoryOptimizationEnv(gym.Env):
    """
    Custom Gymnasium environment for supply-chain inventory optimization.

    The agent learns to minimise total cost (holding + stockout + ordering)
    while maintaining adequate service levels across a simulated horizon.

    Parameters
    ----------
    demand_series : np.ndarray
        1-D array of demand values for each timestep.
    anomaly_scores : np.ndarray
        1-D array of anomaly signal values (same length or longer than horizon).
        Values are normalised to [0, 1] internally.
    max_inventory : float
        Maximum warehouse capacity (units). Inventory is clipped to this.
    lead_time : int
        Number of steps between placing an order and receiving it.
    holding_cost : float
        Cost per unit per step of holding inventory.
    stockout_cost : float
        Cost per unit of unmet demand.
    ordering_cost : float
        Fixed cost incurred each time an order is placed.
    max_order_quantity : float
        Maximum units that can be ordered per step.
    n_quantity_bins : int
        Discretisation of the order quantity (MultiDiscrete action space).
    service_level_bonus : float
        Reward per unit of fulfilled demand.
    seed : int
        RNG seed for reproducibility.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        demand_series:        np.ndarray,
        anomaly_scores:       np.ndarray,
        max_inventory:        float = 500.0,
        lead_time:            int   = 3,
        holding_cost:         float = 0.10,
        stockout_cost:        float = 2.00,
        ordering_cost:        float = 5.00,
        max_order_quantity:   float = 200.0,
        n_quantity_bins:      int   = 10,
        service_level_bonus:  float = 0.50,
        seed:                 int   = 42,
    ) -> None:
        super().__init__()

        self.demand_series       = demand_series.astype(np.float32)
        self.T                   = len(demand_series)
        self.max_inventory       = float(max_inventory)
        self.lead_time           = int(lead_time)
        self.holding_cost        = float(holding_cost)
        self.stockout_cost       = float(stockout_cost)
        self.ordering_cost       = float(ordering_cost)
        self.max_order_quantity  = float(max_order_quantity)
        self.n_quantity_bins     = int(n_quantity_bins)
        self.service_level_bonus = float(service_level_bonus)

        # --- Normalise anomaly scores to [0, 1] ---
        anom = anomaly_scores.astype(np.float32)
        amin, amax = anom.min(), anom.max()
        self.anomaly_scores = (anom - amin) / (amax - amin + 1e-8)

        # Pad anomaly scores if shorter than demand series
        if len(self.anomaly_scores) < self.T:
            self.anomaly_scores = np.pad(
                self.anomaly_scores,
                (0, self.T - len(self.anomaly_scores)),
                mode="edge",
            )

        self._seed = seed
        self._rng  = np.random.RandomState(seed)

        # ---- Action space: MultiDiscrete ----
        # [reorder_quantity_bin (0..n_bins-1), reorder_flag (0 or 1)]
        self.action_space = spaces.MultiDiscrete(
            [self.n_quantity_bins, 2],
        )

        # ---- Observation space: Box [0, 1]^5 ----
        self.observation_space = spaces.Box(
            low   = np.zeros(5, dtype=np.float32),
            high  = np.ones(5,  dtype=np.float32),
            dtype = np.float32,
        )

        # State variables (initialised in reset)
        self.t:               int   = 0
        self.inventory:       float = 0.0
        self.in_transit:      List[float] = []
        self.last_reorder_t:  int   = 0
        self.episode_rewards: List[float] = []
        self.total_cost:      float = 0.0

    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Build the 5-dimensional normalised observation vector."""
        inv_norm      = min(self.inventory / self.max_inventory, 1.0)
        demand_now    = self.demand_series[min(self.t, self.T - 1)]
        demand_norm   = min(demand_now / (self.max_order_quantity + 1e-8), 1.0)
        anomaly_now   = self.anomaly_scores[min(self.t, self.T - 1)]
        in_transit_sum = sum(self.in_transit)
        transit_norm  = min(in_transit_sum / (self.max_inventory + 1e-8), 1.0)
        days_since    = min((self.t - self.last_reorder_t) / max(self.T, 1), 1.0)

        return np.array(
            [inv_norm, demand_norm, anomaly_now, days_since, transit_norm],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------

    def reset(
        self,
        seed:    Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to the start of a new episode."""
        if seed is not None:
            self._rng = np.random.RandomState(seed)

        self.t              = 0
        self.inventory      = self.max_inventory * 0.5    # start at 50 % capacity
        self.in_transit     = [0.0] * self.lead_time      # empty transit pipeline
        self.last_reorder_t = 0
        self.episode_rewards = []
        self.total_cost     = 0.0

        obs  = self._get_obs()
        info = {}
        return obs, info

    # ------------------------------------------------------------------

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Advance the environment by one timestep.

        Parameters
        ----------
        action : np.ndarray  — [quantity_bin, reorder_flag]

        Returns
        -------
        (obs, reward, terminated, truncated, info)
        """
        quantity_bin  = int(action[0])
        reorder_flag  = int(action[1])

        # 1. Receive in-transit inventory (FIFO pipeline)
        received      = self.in_transit.pop(0)
        self.inventory = min(self.inventory + received, self.max_inventory)

        # 2. Current demand
        demand = float(self.demand_series[min(self.t, self.T - 1)])

        # 3. Fulfil demand
        fulfilled  = min(self.inventory, demand)
        stockout   = max(0.0, demand - fulfilled)
        self.inventory = max(0.0, self.inventory - fulfilled)

        # 4. Place order if agent decides to reorder
        order_placed  = False
        order_qty     = 0.0
        if reorder_flag == 1:
            # Map bin to quantity
            order_qty    = (quantity_bin / max(self.n_quantity_bins - 1, 1)) * self.max_order_quantity
            self.in_transit.append(order_qty)
            self.last_reorder_t = self.t
            order_placed = True
        else:
            self.in_transit.append(0.0)

        # 5. Compute reward / cost
        holding_cost  = self.holding_cost  * self.inventory
        stockout_cost = self.stockout_cost * stockout
        ord_cost      = self.ordering_cost if order_placed else 0.0
        svc_bonus     = self.service_level_bonus * fulfilled

        reward = svc_bonus - holding_cost - stockout_cost - ord_cost
        self.total_cost += holding_cost + stockout_cost + ord_cost
        self.episode_rewards.append(float(reward))

        # 6. Advance time
        self.t += 1
        terminated = self.t >= self.T
        truncated  = False

        obs = self._get_obs()
        info = {
            "inventory":    self.inventory,
            "demand":       demand,
            "fulfilled":    fulfilled,
            "stockout":     stockout,
            "order_qty":    order_qty,
            "order_placed": order_placed,
            "reward":       reward,
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------

    def render(self) -> None:
        """Print a compact one-line status (human mode)."""
        print(
            f"t={self.t:3d} | inv={self.inventory:7.1f} | "
            f"demand={self.demand_series[min(self.t, self.T-1)]:6.1f} | "
            f"in_transit={sum(self.in_transit):7.1f} | "
            f"total_cost={self.total_cost:8.2f}"
        )

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Custom SB3 Callback — logs episode reward to our logger
# ---------------------------------------------------------------------------

class LoggingCallback(BaseCallback):
    """
    Logs mean episode reward every ``log_every`` timesteps to the project
    logger (not just to tensorboard / stdout).
    """

    def __init__(self, log_every: int = 1000, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_every    = log_every
        self.reward_buffer: List[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [{}])
        for info in infos:
            if "episode" in info:
                ep_rew = info["episode"]["r"]
                self.reward_buffer.append(float(ep_rew))

        if self.num_timesteps % self.log_every == 0 and self.reward_buffer:
            mean_rew = np.mean(self.reward_buffer[-20:])   # last 20 episodes
            logger.info(
                "[PPO] timestep=%d | mean_ep_reward(last20)=%.4f",
                self.num_timesteps, mean_rew,
            )
        return True


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RLConfig:
    """
    All configurable knobs for the RL Optimizer stage.

    Attributes
    ----------
    forecast_path, anomaly_scores_path, anomaly_flags_path : str
        Input artefacts from prior pipeline stages.
    model_dir : str
        Directory where SB3 saves the model zip files.
    metrics_path, policy_summary_path : str
        Output JSON artefacts.

    max_inventory : float
        Warehouse capacity (units).
    lead_time : int
        Reorder lead time (steps).
    holding_cost, stockout_cost, ordering_cost : float
        Cost coefficients for the reward function.
    max_order_quantity : float
        Maximum units per order.
    n_quantity_bins : int
        Discretisation of the order quantity action.
    service_level_bonus : float
        Reward per fulfilled demand unit.

    total_timesteps : int
        PPO training budget.  Keep at 10_000–50_000 for CPU.
    n_steps : int
        SB3 PPO: steps collected per update (rollout buffer size).
    batch_size : int
        SB3 PPO: mini-batch size for policy gradient update.
    n_epochs : int
        SB3 PPO: number of gradient steps per policy update.
    learning_rate : float
    gamma : float
        Discount factor.
    ent_coef : float
        Entropy coefficient (encourages exploration).
    n_eval_episodes : int
        Number of evaluation episodes after training.
    random_state : int
    """

    # --- input paths ---
    forecast_path:      str = os.path.join(_artifacts_dir(), "demand_forecast.npy")
    anomaly_scores_path: str = os.path.join(_artifacts_dir(), "anomaly_scores_test.npy")
    anomaly_flags_path:  str = os.path.join(_artifacts_dir(), "anomaly_flags_test.npy")
    demand_metrics_path: str = os.path.join(_artifacts_dir(), "demand_metrics.json")

    # --- output paths ---
    model_dir:           str = os.path.join(_artifacts_dir(), "rl_model")
    metrics_path:        str = os.path.join(_artifacts_dir(), "rl_metrics.json")
    policy_summary_path: str = os.path.join(_artifacts_dir(), "rl_policy_summary.json")

    # --- environment parameters ---
    max_inventory:       float = 500.0
    lead_time:           int   = 3
    holding_cost:        float = 0.10
    stockout_cost:       float = 2.00
    ordering_cost:       float = 5.00
    max_order_quantity:  float = 200.0
    n_quantity_bins:     int   = 10
    service_level_bonus: float = 0.50

    # --- PPO hyper-parameters (CPU-safe: very small) ---
    total_timesteps: int   = 10_000   # CRITICAL: keep low for CPU
    n_steps:         int   = 128      # rollout buffer
    batch_size:      int   = 64
    n_epochs:        int   = 4
    learning_rate:   float = 3e-4
    gamma:           float = 0.99
    ent_coef:        float = 0.01

    # --- evaluation ---
    n_eval_episodes: int = 5
    random_state:    int = 42


# ---------------------------------------------------------------------------
# Result Container
# ---------------------------------------------------------------------------

@dataclass
class RLResult:
    """
    Immutable result bag returned by ``RLOptimizer.run()``.

    Attributes
    ----------
    eval_mean_reward : float
        Mean episodic reward over n_eval_episodes after training.
    eval_std_reward : float
        Standard deviation of episodic rewards.
    metrics : dict
        Full training + evaluation metrics.
    model_dir : str
        Directory containing the saved model zip.
    """

    eval_mean_reward: float
    eval_std_reward:  float
    metrics:          Dict[str, Any]
    model_dir:        str


# ---------------------------------------------------------------------------
# RL Optimizer
# ---------------------------------------------------------------------------

class RLOptimizer:
    """
    Trains a PPO agent on the InventoryOptimizationEnv using Stable-Baselines3.

    Parameters
    ----------
    config : RLConfig

    Examples
    --------
    >>> optimizer = RLOptimizer(RLConfig(total_timesteps=5_000))
    >>> result = optimizer.run()
    >>> print(f"Mean reward: {result.eval_mean_reward:.2f}")
    """

    def __init__(self, config: RLConfig) -> None:
        _require_libs()
        self.config = config
        np.random.seed(config.random_state)
        logger.info("RLOptimizer initialised.")
        logger.debug("Config: %s", config)

    # ------------------------------------------------------------------
    # Internal: Load Signals
    # ------------------------------------------------------------------

    def _load_signals(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load demand forecast and anomaly scores from prior pipeline stages.

        Falls back gracefully to synthetic signals if artefacts are absent
        (e.g., running in isolation without prior stages).

        Returns
        -------
        (demand_series, anomaly_scores) : tuple of 1-D float32 arrays.
        """
        stage = "load_signals"
        try:
            # --- Demand forecast ---
            if Path(self.config.forecast_path).exists():
                raw = np.load(self.config.forecast_path, allow_pickle=False)
                # Shape is (2, N): row 0 = forecasts, row 1 = actuals
                demand_series = raw[0].astype(np.float32) if raw.ndim == 2 else raw.astype(np.float32)
                demand_series = np.clip(demand_series, 0, None)   # no negative demand
                logger.info(
                    "[%s] Demand forecast loaded | len=%d | mean=%.2f | max=%.2f",
                    stage, len(demand_series), float(demand_series.mean()),
                    float(demand_series.max()),
                )
            else:
                logger.warning(
                    "[%s] demand_forecast.npy not found — using synthetic demand series.",
                    stage,
                )
                rng = np.random.RandomState(self.config.random_state)
                demand_series = (
                    50.0 + 20.0 * np.sin(np.linspace(0, 4 * np.pi, 365))
                    + rng.normal(0, 5, 365)
                ).clip(0).astype(np.float32)

            # --- Anomaly scores ---
            if Path(self.config.anomaly_scores_path).exists():
                anomaly_scores = np.load(self.config.anomaly_scores_path, allow_pickle=False).astype(np.float32)
                logger.info(
                    "[%s] Anomaly scores loaded | len=%d | mean=%.4f",
                    stage, len(anomaly_scores), float(anomaly_scores.mean()),
                )
            else:
                logger.warning(
                    "[%s] anomaly_scores_test.npy not found — using zero anomaly signal.",
                    stage,
                )
                anomaly_scores = np.zeros(len(demand_series), dtype=np.float32)

            return demand_series, anomaly_scores
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Environment Builder
    # ------------------------------------------------------------------

    def _make_env(
        self,
        demand_series:  np.ndarray,
        anomaly_scores: np.ndarray,
        monitor_path:   Optional[str] = None,
    ):
        """
        Factory function: build a (optionally monitored) environment.

        Returns a callable suitable for ``DummyVecEnv([fn])``.
        """
        cfg = self.config

        def _factory():
            env = InventoryOptimizationEnv(
                demand_series       = demand_series,
                anomaly_scores      = anomaly_scores,
                max_inventory       = cfg.max_inventory,
                lead_time           = cfg.lead_time,
                holding_cost        = cfg.holding_cost,
                stockout_cost       = cfg.stockout_cost,
                ordering_cost       = cfg.ordering_cost,
                max_order_quantity  = cfg.max_order_quantity,
                n_quantity_bins     = cfg.n_quantity_bins,
                service_level_bonus = cfg.service_level_bonus,
                seed                = cfg.random_state,
            )
            if monitor_path:
                ensure_dir(monitor_path)
                env = Monitor(env, monitor_path)
            return env

        return _factory

    # ------------------------------------------------------------------
    # Internal: Env Validation
    # ------------------------------------------------------------------

    def _validate_env(self, env: "InventoryOptimizationEnv") -> None:
        """Run SB3's built-in environment sanity checker."""
        stage = "validate_env"
        try:
            logger.info("[%s] Running SB3 env_checker...", stage)
            check_env(env, warn=True)
            logger.info("[%s] Env checker passed.", stage)
        except Exception as e:
            # Non-fatal — log the warning but continue
            logger.warning("[%s] Env checker warning (non-fatal): %s", stage, e)

    # ------------------------------------------------------------------
    # Internal: PPO Training
    # ------------------------------------------------------------------

    def _train(
        self,
        demand_series:  np.ndarray,
        anomaly_scores: np.ndarray,
    ) -> Tuple["PPO", List[float]]:
        """
        Instantiate and train a PPO agent.

        Returns
        -------
        (model, episode_rewards) : (PPO, list[float])
        """
        stage = "train_ppo"
        try:
            monitor_path = os.path.join(self.config.model_dir, "monitor")
            ensure_dir(self.config.model_dir)
            ensure_dir(monitor_path)

            # Validate a standalone env (not wrapped yet)
            bare_env = InventoryOptimizationEnv(
                demand_series       = demand_series,
                anomaly_scores      = anomaly_scores,
                max_inventory       = self.config.max_inventory,
                lead_time           = self.config.lead_time,
                holding_cost        = self.config.holding_cost,
                stockout_cost       = self.config.stockout_cost,
                ordering_cost       = self.config.ordering_cost,
                max_order_quantity  = self.config.max_order_quantity,
                n_quantity_bins     = self.config.n_quantity_bins,
                service_level_bonus = self.config.service_level_bonus,
                seed                = self.config.random_state,
            )
            self._validate_env(bare_env)
            bare_env.close()

            # Wrap in DummyVecEnv (required by SB3)
            vec_env = DummyVecEnv([
                self._make_env(demand_series, anomaly_scores, monitor_path)
            ])

            # PPO model — MlpPolicy for flat observation vectors
            model = PPO(
                policy         = "MlpPolicy",
                env            = vec_env,
                n_steps        = self.config.n_steps,
                batch_size     = self.config.batch_size,
                n_epochs       = self.config.n_epochs,
                learning_rate  = self.config.learning_rate,
                gamma          = self.config.gamma,
                ent_coef       = self.config.ent_coef,
                device         = "cpu",
                seed           = self.config.random_state,
                verbose        = 0,
            )

            n_params = sum(p.numel() for p in model.policy.parameters())
            logger.info(
                "[%s] PPO initialised | policy=MlpPolicy | n_params=%d | "
                "total_timesteps=%d",
                stage, n_params, self.config.total_timesteps,
            )

            callback = LoggingCallback(log_every=max(1000, self.config.total_timesteps // 10))

            logger.info(
                "[%s] Training started | timesteps=%d | n_steps=%d | "
                "batch_size=%d | n_epochs=%d",
                stage,
                self.config.total_timesteps,
                self.config.n_steps,
                self.config.batch_size,
                self.config.n_epochs,
            )

            t0 = time.perf_counter()
            model.learn(
                total_timesteps   = self.config.total_timesteps,
                callback          = callback,
                progress_bar      = False,
                reset_num_timesteps = True,
            )
            elapsed = time.perf_counter() - t0

            logger.info(
                "[%s] Training complete | elapsed=%.2f s | "
                "timesteps/s=%.0f",
                stage, elapsed,
                self.config.total_timesteps / max(elapsed, 1e-6),
            )
            vec_env.close()
            return model, callback.reward_buffer

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        model:          "PPO",
        demand_series:  np.ndarray,
        anomaly_scores: np.ndarray,
    ) -> Tuple[float, float, List[Dict]]:
        """
        Run deterministic evaluation episodes.

        Returns
        -------
        (mean_reward, std_reward, episode_infos) : tuple
        """
        stage = "evaluate"
        try:
            env = InventoryOptimizationEnv(
                demand_series       = demand_series,
                anomaly_scores      = anomaly_scores,
                max_inventory       = self.config.max_inventory,
                lead_time           = self.config.lead_time,
                holding_cost        = self.config.holding_cost,
                stockout_cost       = self.config.stockout_cost,
                ordering_cost       = self.config.ordering_cost,
                max_order_quantity  = self.config.max_order_quantity,
                n_quantity_bins     = self.config.n_quantity_bins,
                service_level_bonus = self.config.service_level_bonus,
                seed                = self.config.random_state + 99,
            )

            ep_rewards:     List[float] = []
            ep_total_costs: List[float] = []
            ep_infos:       List[Dict]  = []

            for ep in range(self.config.n_eval_episodes):
                obs, _ = env.reset()
                ep_reward   = 0.0
                done        = False
                step_count  = 0
                stockouts   = 0.0
                orders      = 0

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward  += reward
                    done        = terminated or truncated
                    step_count += 1
                    stockouts  += info.get("stockout", 0.0)
                    if info.get("order_placed", False):
                        orders += 1

                ep_rewards.append(ep_reward)
                ep_total_costs.append(env.total_cost)
                ep_info = {
                    "episode":    ep + 1,
                    "reward":     round(float(ep_reward), 4),
                    "total_cost": round(float(env.total_cost), 4),
                    "stockouts":  round(float(stockouts), 2),
                    "n_orders":   orders,
                    "steps":      step_count,
                }
                ep_infos.append(ep_info)
                logger.info(
                    "[%s] Eval ep %d/%d | reward=%.4f | cost=%.2f | "
                    "stockouts=%.1f | orders=%d",
                    stage, ep + 1, self.config.n_eval_episodes,
                    ep_reward, env.total_cost, stockouts, orders,
                )

            env.close()
            mean_r = float(np.mean(ep_rewards))
            std_r  = float(np.std(ep_rewards))
            logger.info(
                "[%s] Evaluation complete | mean_reward=%.4f | std=%.4f",
                stage, mean_r, std_r,
            )
            return mean_r, std_r, ep_infos

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Internal: Persistence
    # ------------------------------------------------------------------

    def _save_model(self, model: "PPO") -> Tuple[str, str]:
        """Save the PPO model as best_model.zip and final.zip."""
        stage = "save_model"
        try:
            ensure_dir(self.config.model_dir)
            final_path = os.path.join(self.config.model_dir, "final")
            model.save(final_path)
            final_zip = final_path + ".zip"
            size_kb = os.path.getsize(final_zip) / 1024
            logger.info(
                "[%s] PPO model saved | path=%s | size=%.1f KB",
                stage, final_zip, size_kb,
            )
            return self.config.model_dir, final_zip
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> RLResult:
        """
        Execute the full RL training + evaluation pipeline.

        Steps
        -----
        1. Load demand forecast and anomaly scores.
        2. Validate the custom Gym environment.
        3. Train PPO for ``total_timesteps`` steps.
        4. Evaluate trained policy over ``n_eval_episodes`` episodes.
        5. Save model (``rl_model/final.zip``).
        6. Save metrics JSON and policy summary JSON.
        7. Return ``RLResult``.

        Returns
        -------
        RLResult

        Raises
        ------
        SupplyChainException
        """
        try:
            logger.info("=" * 60)
            logger.info("RLOptimizer.run() — STARTED")
            logger.info("=" * 60)

            # 1. Load -------------------------------------------------------
            demand_series, anomaly_scores = self._load_signals()

            # 2+3. Train ----------------------------------------------------
            model, reward_buffer = self._train(demand_series, anomaly_scores)

            # 4. Evaluate ---------------------------------------------------
            logger.info("=== Evaluating trained PPO policy ===")
            mean_r, std_r, ep_infos = self._evaluate(model, demand_series, anomaly_scores)

            # 5. Save model -------------------------------------------------
            logger.info("=== Saving artefacts ===")
            model_dir, final_zip = self._save_model(model)

            # 6. Save metrics -----------------------------------------------
            metrics: Dict[str, Any] = {
                "eval_mean_reward":    round(mean_r, 6),
                "eval_std_reward":     round(std_r,  6),
                "eval_episodes":       ep_infos,
                "training_rewards":    [round(r, 4) for r in reward_buffer[-50:]],
                "total_timesteps":     self.config.total_timesteps,
                "demand_series_len":   int(len(demand_series)),
                "anomaly_signal_mean": float(anomaly_scores.mean()),
            }
            save_json(self.config.metrics_path, metrics)

            policy_summary: Dict[str, Any] = {
                "algorithm":      "PPO",
                "policy":         "MlpPolicy",
                "n_steps":        self.config.n_steps,
                "batch_size":     self.config.batch_size,
                "n_epochs":       self.config.n_epochs,
                "learning_rate":  self.config.learning_rate,
                "gamma":          self.config.gamma,
                "ent_coef":       self.config.ent_coef,
                "total_timesteps": self.config.total_timesteps,
                "device":         "cpu",
                "env_config": {
                    "max_inventory":       self.config.max_inventory,
                    "lead_time":           self.config.lead_time,
                    "n_quantity_bins":     self.config.n_quantity_bins,
                    "max_order_quantity":  self.config.max_order_quantity,
                    "holding_cost":        self.config.holding_cost,
                    "stockout_cost":       self.config.stockout_cost,
                    "ordering_cost":       self.config.ordering_cost,
                    "service_level_bonus": self.config.service_level_bonus,
                },
                "model_path": final_zip,
            }
            save_json(self.config.policy_summary_path, policy_summary)

            # 7. Result -----------------------------------------------------
            result = RLResult(
                eval_mean_reward = mean_r,
                eval_std_reward  = std_r,
                metrics          = metrics,
                model_dir        = model_dir,
            )

            logger.info("=" * 60)
            logger.info("RLOptimizer.run() — COMPLETED SUCCESSFULLY")
            logger.info("  Eval mean reward : %.4f +/- %.4f", mean_r, std_r)
            logger.info("  Model saved      : %s", final_zip)
            logger.info("=" * 60)

            # 8. MLflow logging --------------------------------------------
            try:
                from src.pipeline.mlflow_utils import MLflowLogger
                mlf_params = {
                    "algorithm":       "PPO",
                    "policy":          "MlpPolicy",
                    "total_timesteps": self.config.total_timesteps,
                    "n_steps":         self.config.n_steps,
                    "batch_size":      self.config.batch_size,
                    "n_epochs":        self.config.n_epochs,
                    "learning_rate":   self.config.learning_rate,
                    "gamma":           self.config.gamma,
                    "ent_coef":        self.config.ent_coef,
                    "max_inventory":   self.config.max_inventory,
                    "lead_time":       self.config.lead_time,
                    "n_quantity_bins": self.config.n_quantity_bins,
                    "holding_cost":    self.config.holding_cost,
                    "stockout_cost":   self.config.stockout_cost,
                    "ordering_cost":   self.config.ordering_cost,
                }
                mlf_metrics = {
                    "eval_mean_reward": mean_r,
                    "eval_std_reward":  std_r,
                    "demand_series_len": float(len(demand_series)),
                    "anomaly_signal_mean": float(anomaly_scores.mean()),
                }
                with MLflowLogger(
                    "rl_inventory",
                    run_name = "PPO_Inventory",
                    params   = mlf_params,
                ) as mlf:
                    mlf.log_metrics(mlf_metrics)
                    mlf.log_artifact(final_zip)
                    mlf.log_artifact(self.config.metrics_path)
                    mlf.log_artifact(self.config.policy_summary_path)
            except Exception as _mlf_err:
                logger.warning("MLflow logging skipped: %s", _mlf_err)

            return result

        except SupplyChainException:
            raise
        except Exception as e:
            raise SupplyChainException(e, sys, context="RLOptimizer.run") from e


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running RLOptimizer as standalone script.")
    try:
        config    = RLConfig(total_timesteps=5_000)  # quick smoke-test
        optimizer = RLOptimizer(config)
        result    = optimizer.run()
        print(
            f"\nRL Optimizer Complete\n"
            f"  Mean reward : {result.eval_mean_reward:.4f} +/- {result.eval_std_reward:.4f}\n"
            f"  Model dir   : {result.model_dir}"
        )
    except SupplyChainException as exc:
        logger.error("RLOptimizer failed: %s", exc)
        sys.exit(1)
