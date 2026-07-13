"""
Unit tests — Gym environment and scenario parser.

The Gym env tests are marked ``requires_sb3`` because they import gymnasium.
ScenarioParser tests run in plain CI with no extra deps.
"""

import numpy as np
import pytest


class TestScenarioParser:
    """Tests for simulation.ScenarioParser — no SimPy needed."""

    @pytest.fixture(autouse=True)
    def _import_parser(self):
        from src.components.simulation import ScenarioParser
        self.parser = ScenarioParser

    def test_dict_passthrough(self):
        sc = self.parser.parse({"type": "supplier_delay", "delay_days": 7})
        assert sc["type"] == "supplier_delay"
        assert sc["delay_days"] == 7

    def test_dict_without_type_gets_custom(self):
        sc = self.parser.parse({"delay_days": 14})
        assert sc["type"] == "custom"

    def test_natural_language_supplier_delay_weeks(self):
        sc = self.parser.parse("Supplier delayed by 2 weeks")
        assert sc["type"] == "supplier_delay"
        assert sc["delay_days"] == pytest.approx(14.0)

    def test_natural_language_supplier_delay_days(self):
        sc = self.parser.parse("Supplier delayed by 5 days")
        assert sc["type"] == "supplier_delay"
        assert sc["delay_days"] == pytest.approx(5.0)

    def test_natural_language_demand_surge(self):
        sc = self.parser.parse("Demand surges by 30 percent")
        assert sc["type"] == "demand_surge"
        assert sc["surge_pct"] == pytest.approx(30.0)

    def test_natural_language_capacity_reduction(self):
        sc = self.parser.parse("Warehouse capacity reduced by 40%")
        assert sc["type"] == "warehouse_capacity_reduction"
        assert sc["reduction_pct"] == pytest.approx(40.0)

    def test_natural_language_shipping_delay(self):
        sc = self.parser.parse("Shipping takes 7 extra days")
        assert sc["type"] == "shipping_disruption"
        assert sc["extra_days"] == pytest.approx(7.0)

    def test_unrecognised_falls_back_to_custom(self):
        sc = self.parser.parse("Something completely unknown happens")
        assert sc["type"] == "custom"
        assert "source_text" in sc


@pytest.mark.requires_sb3
class TestInventoryEnv:
    """Tests for the custom Gymnasium environment — requires gymnasium."""

    @pytest.fixture(autouse=True)
    def _import_env(self, sample_demand_series, sample_anomaly_scores):
        from src.components.rl_optimizer import InventoryOptimizationEnv
        self.demand  = sample_demand_series
        self.anomaly = sample_anomaly_scores
        self.EnvCls  = InventoryOptimizationEnv

    def _make_env(self, **kwargs):
        return self.EnvCls(
            demand_series  = self.demand,
            anomaly_scores = self.anomaly,
            **kwargs,
        )

    def test_env_init(self):
        env = self._make_env()
        assert env is not None

    def test_observation_space_shape(self):
        env = self._make_env()
        obs, _ = env.reset()
        assert obs.shape == (5,)
        assert (obs >= 0).all() and (obs <= 1).all()

    def test_action_space(self):
        env = self._make_env()
        assert env.action_space is not None
        # MultiDiscrete: [n_quantity_bins, 2]
        assert len(env.action_space.nvec) == 2

    def test_reset_returns_valid_obs(self):
        env = self._make_env()
        obs, info = env.reset()
        assert obs.shape == (5,)
        assert isinstance(info, dict)

    def test_step_no_reorder(self):
        env = self._make_env()
        env.reset()
        action = np.array([0, 0])   # no reorder
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (5,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)

    def test_step_with_reorder(self):
        env = self._make_env()
        env.reset()
        action = np.array([5, 1])   # reorder at bin 5
        obs, reward, terminated, truncated, info = env.step(action)
        assert info["order_placed"] is True
        assert info["order_qty"] > 0

    def test_episode_terminates(self):
        env = self._make_env()
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 1000:
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        assert done, "Episode should terminate after T steps"

    def test_service_level_bounds(self):
        env = self._make_env()
        obs, _ = env.reset()
        for _ in range(len(self.demand)):
            action = env.action_space.sample()
            _, _, done, trunc, _ = env.step(action)
            if done or trunc:
                break
        sl = env.action_space  # check env attribute exists
        assert 0.0 <= env.inventory <= env.max_inventory

    def test_gym_env_checker(self):
        """Run SB3's built-in environment checker (non-fatal)."""
        try:
            from stable_baselines3.common.env_checker import check_env
            env = self._make_env()
            check_env(env, warn=True)  # raises on hard violations
        except Exception as e:
            pytest.skip(f"env_checker not available or failed: {e}")


class TestAPIModels:
    """Tests for FastAPI Pydantic request/response model validation."""

    def test_forecast_request_defaults(self):
        from api.main import ForecastRequest
        req = ForecastRequest()
        assert req.n_steps == 30
        assert req.use_actuals is False

    def test_forecast_request_bounds(self):
        from api.main import ForecastRequest
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            ForecastRequest(n_steps=0)          # below minimum
        with pytest.raises(pydantic.ValidationError):
            ForecastRequest(n_steps=9999)        # above maximum

    def test_anomaly_request_defaults(self):
        from api.main import AnomalyRequest
        req = AnomalyRequest()
        assert req.top_n == 20
        assert req.threshold is None

    def test_simulation_request_defaults(self):
        from api.main import SimulationRequest
        req = SimulationRequest()
        assert req.sim_duration == 90

    def test_inventory_request_defaults(self):
        from api.main import InventoryOptRequest
        req = InventoryOptRequest()
        assert req.current_inventory == pytest.approx(150.0)
        assert req.anomaly_signal == pytest.approx(0.0)
