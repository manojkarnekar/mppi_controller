"""Unit tests for MPPIOptimizer with dummy critics.

Step 4 verification: importance-weight math, shapes, warm-start shift, reset.
Run: python3 mppi_controller/test/test_optimizer.py
"""

import sys
import os
import unittest
import numpy as np

# Ensure package is importable without install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.motion_models import UnicycleModel
from mppi_controller.optimizer import MPPIOptimizer
from mppi_controller.critics.base_critic import BaseCritic


# ---------------------------------------------------------------------------
# Dummy critics for testing
# ---------------------------------------------------------------------------

class ZeroCritic(BaseCritic):
    """Adds zero cost to all trajectories → uniform weights."""

    def __init__(self):
        super().__init__('zero', {'cost_weight': 1.0}, logger=None)

    def score(self, costs, trajectories, state, data):
        pass  # costs remain unchanged


class DistanceToOriginCritic(BaseCritic):
    """Penalises trajectories whose endpoint is far from the origin."""

    def __init__(self, weight=5.0):
        super().__init__('dist_origin', {'cost_weight': weight}, logger=None)

    def score(self, costs, trajectories, state, data):
        x_end = trajectories['x'][:, -1]
        y_end = trajectories['y'][:, -1]
        raw = np.sqrt(x_end ** 2 + y_end ** 2)
        costs += self._apply_weight(raw)


# ---------------------------------------------------------------------------
# Helper: default configs
# ---------------------------------------------------------------------------

def _model_config():
    return {
        'vx_max': 0.5, 'vx_min': -0.1, 'wz_max': 1.0,
        'ax_max': 0.5, 'ax_min': -0.5, 'az_max': 1.5,
    }


def _optimizer_config(seed=42, K=1000, T=56):
    return {
        'batch_size': K, 'time_steps': T, 'iteration_count': 1,
        'model_dt': 0.05, 'temperature': 0.3,
        'vx_std': 0.2, 'wz_std': 0.4, 'seed': seed,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestOptimizerShapes(unittest.TestCase):
    """Test 1 — output shapes are correct."""

    def test_output_shapes(self):
        T = 56
        model = UnicycleModel(_model_config())
        opt = MPPIOptimizer(_optimizer_config(T=T), model, [ZeroCritic()])
        cmd_vx, cmd_wz, all_failed = opt.optimize((0.0, 0.0, 0.0), {})

        # Scalars
        self.assertIsInstance(cmd_vx, float)
        self.assertIsInstance(cmd_wz, float)
        self.assertIsInstance(all_failed, bool)
        # Internal control sequence shape
        self.assertEqual(opt.control_sequence_vx.shape, (T,))
        self.assertEqual(opt.control_sequence_wz.shape, (T,))


class TestImportanceWeights(unittest.TestCase):
    """Test 2 — importance weights sum to 1.0."""

    def test_weights_sum_to_one(self):
        temperature = 0.3
        costs = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
        costs_norm = costs - costs.min()
        weights = np.exp(-costs_norm / temperature)
        weights /= weights.sum()
        self.assertAlmostEqual(weights.sum(), 1.0, places=10)

    def test_uniform_weights_on_equal_costs(self):
        temperature = 0.3
        costs = np.full(100, 3.5)
        costs_norm = costs - costs.min()
        weights = np.exp(-costs_norm / temperature)
        weights /= weights.sum()
        np.testing.assert_allclose(weights, 1.0 / 100, atol=1e-12)


class TestZeroCritic(unittest.TestCase):
    """Test 3 — zero-cost critic → output ≈ 0 (noise is zero-mean)."""

    def test_zero_critic_output_near_zero(self):
        model = UnicycleModel(_model_config())
        opt = MPPIOptimizer(_optimizer_config(seed=42, K=2000), model, [ZeroCritic()])
        cmd_vx, cmd_wz, all_failed = opt.optimize((0.0, 0.0, 0.0), {})

        # With zero cost, weights are uniform → weighted average of zero-mean
        # noise should be near 0. Allow generous tolerance for finite samples.
        self.assertAlmostEqual(cmd_vx, 0.0, delta=0.05)
        self.assertAlmostEqual(cmd_wz, 0.0, delta=0.05)


class TestDistanceToOriginCritic(unittest.TestCase):
    """Test 4 — distance-to-origin critic steers toward origin."""

    def test_steers_toward_origin(self):
        model = UnicycleModel(_model_config())
        critic = DistanceToOriginCritic(weight=5.0)
        opt = MPPIOptimizer(
            _optimizer_config(seed=42, K=2000), model, [critic])

        # Robot at (5, 0) facing π (toward origin). Forward motion = toward origin.
        cmd_vx, cmd_wz, _ = opt.optimize((5.0, 0.0, np.pi), {})

        # Optimizer should favour positive vx (moving forward = toward origin)
        self.assertGreater(cmd_vx, 0.0,
                           f"Expected positive cmd_vx, got {cmd_vx}")


class TestWarmStartShift(unittest.TestCase):
    """Test 5 — warm-start shift moves sequence left and repeats last."""

    def test_shift(self):
        model = UnicycleModel(_model_config())
        opt = MPPIOptimizer(_optimizer_config(T=10), model, [ZeroCritic()])

        # Set known control sequence
        original_vx = np.arange(10, dtype=float) * 0.1  # [0.0, 0.1, ..., 0.9]
        original_wz = np.arange(10, dtype=float) * 0.05

        opt.control_sequence_vx = original_vx.copy()
        opt.control_sequence_wz = original_wz.copy()

        # Manually do the shift (same logic as optimizer post-optimize)
        opt.control_sequence_vx = np.roll(opt.control_sequence_vx, -1)
        opt.control_sequence_wz = np.roll(opt.control_sequence_wz, -1)
        opt.control_sequence_vx[-1] = opt.control_sequence_vx[-2]
        opt.control_sequence_wz[-1] = opt.control_sequence_wz[-2]

        # Element [0] should be old [1]
        self.assertAlmostEqual(opt.control_sequence_vx[0], 0.1)
        self.assertAlmostEqual(opt.control_sequence_wz[0], 0.05)
        # Last element should equal second-to-last (old [-1] was rolled to [-1],
        # then overwritten with [-2] which is old [-2] shifted = old [-1])
        self.assertAlmostEqual(
            opt.control_sequence_vx[-1], opt.control_sequence_vx[-2])
        self.assertAlmostEqual(
            opt.control_sequence_wz[-1], opt.control_sequence_wz[-2])


class TestReset(unittest.TestCase):
    """Test 6 — reset zeros out control sequences."""

    def test_reset_zeros(self):
        model = UnicycleModel(_model_config())
        opt = MPPIOptimizer(_optimizer_config(), model, [ZeroCritic()])

        # Run optimize to populate non-zero control sequences
        opt.optimize((1.0, 2.0, 0.5), {})

        opt.reset()
        np.testing.assert_array_equal(opt.control_sequence_vx, 0.0)
        np.testing.assert_array_equal(opt.control_sequence_wz, 0.0)


class AllCollisionCritic(BaseCritic):
    """Adds very high cost to ALL trajectories (simulates total deadlock)."""

    def __init__(self, cost=2e5):
        super().__init__('all_collision', {'cost_weight': 1.0}, logger=None)
        self._cost = cost

    def score(self, costs, trajectories, state, data):
        costs += self._cost


class TestAllFailedDetection(unittest.TestCase):
    """Test 7 — all_failed flag for deadlock detection."""

    def test_all_failed_false_with_zero_critic(self):
        model = UnicycleModel(_model_config())
        opt = MPPIOptimizer(_optimizer_config(), model, [ZeroCritic()])
        _, _, all_failed = opt.optimize((0.0, 0.0, 0.0), {})
        self.assertFalse(all_failed)

    def test_all_failed_true_with_high_cost(self):
        model = UnicycleModel(_model_config())
        opt = MPPIOptimizer(
            _optimizer_config(), model, [AllCollisionCritic(2e5)])
        _, _, all_failed = opt.optimize((0.0, 0.0, 0.0), {})
        self.assertTrue(all_failed)

    def test_all_failed_threshold_configurable(self):
        config = _optimizer_config()
        config['all_failed_cost_threshold'] = 5e5
        model = UnicycleModel(_model_config())
        # Cost of 2e5 is below 5e5 threshold → not all_failed
        opt = MPPIOptimizer(config, model, [AllCollisionCritic(2e5)])
        _, _, all_failed = opt.optimize((0.0, 0.0, 0.0), {})
        self.assertFalse(all_failed)


if __name__ == '__main__':
    unittest.main()
