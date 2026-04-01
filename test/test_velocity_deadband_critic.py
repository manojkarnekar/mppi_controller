#!/usr/bin/env python3
"""Unit tests for VelocityDeadbandCritic."""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.velocity_deadband_critic import VelocityDeadbandCritic


class TestVelocityDeadbandCritic(unittest.TestCase):

    def _default_config(self, **overrides):
        cfg = {
            'cost_weight': 35.0,
            'cost_power': 1,
            'enabled': True,  # override default disabled for testing
            'deadband_velocities': [0.106, 0.0, 0.206],
        }
        cfg.update(overrides)
        return cfg

    def test_above_deadband_zero_cost(self):
        """Velocities above deadband produce zero cost."""
        critic = VelocityDeadbandCritic(self._default_config(cost_weight=1.0))
        K, T = 3, 10
        vx = np.full((K, T), 0.3)   # above 0.106
        wz = np.full((K, T), 0.5)   # above 0.206
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        np.testing.assert_array_almost_equal(costs, 0.0)

    def test_in_deadband_penalised(self):
        """Velocities in deadband produce penalty."""
        critic = VelocityDeadbandCritic(self._default_config(cost_weight=1.0))
        K, T = 1, 10
        vx = np.full((K, T), 0.05)  # below 0.106 → penalty = 0.106 - 0.05 = 0.056
        wz = np.full((K, T), 0.1)   # below 0.206 → penalty = 0.206 - 0.1 = 0.106
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        expected = 0.056 + 0.106  # mean over T is same since uniform
        self.assertAlmostEqual(costs[0], expected, places=3)

    def test_zero_velocity_no_penalty(self):
        """Stopped robot (both vx=0 and wz=0) not penalised."""
        critic = VelocityDeadbandCritic(self._default_config(cost_weight=1.0))
        K, T = 2, 10
        vx = np.zeros((K, T))
        wz = np.zeros((K, T))
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        np.testing.assert_array_almost_equal(costs, 0.0)

    def test_at_deadband_boundary_zero_cost(self):
        """Velocities at exactly the deadband boundary → zero cost."""
        critic = VelocityDeadbandCritic(self._default_config(cost_weight=1.0))
        K, T = 1, 10
        vx = np.full((K, T), 0.106)
        wz = np.full((K, T), 0.206)
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        np.testing.assert_array_almost_equal(costs, 0.0)

    def test_disabled_by_default(self):
        """Default config (no 'enabled' key) → disabled, no cost."""
        critic = VelocityDeadbandCritic({
            'cost_weight': 35.0,
            'deadband_velocities': [0.106, 0.0, 0.206],
        })
        self.assertFalse(critic.enabled)
        K, T = 2, 10
        vx = np.full((K, T), 0.01)  # deep in deadband
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.ones(K) * 3.0
        critic.score(costs, {}, state, {})
        np.testing.assert_array_equal(costs, 3.0)

    def test_weight_and_power(self):
        """Weight and power scale correctly."""
        critic = VelocityDeadbandCritic(self._default_config(
            cost_weight=2.0, cost_power=2))
        K, T = 1, 10
        vx = np.full((K, T), 0.05)  # penalty_vx = 0.056
        wz = np.full((K, T), 0.3)   # above deadband, penalty_wz = 0
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        raw = 0.056
        expected = (raw * 2.0) ** 2
        self.assertAlmostEqual(costs[0], expected, places=4)


if __name__ == '__main__':
    unittest.main()
