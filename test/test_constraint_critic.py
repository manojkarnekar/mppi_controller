#!/usr/bin/env python3
"""Unit tests for ConstraintCritic."""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.constraint_critic import ConstraintCritic


class TestConstraintCritic(unittest.TestCase):

    def _default_config(self, **overrides):
        cfg = {
            'cost_weight': 4.0,
            'cost_power': 1,
            'vx_max': 0.5,
            'vx_min': -0.1,
            'wz_max': 1.0,
        }
        cfg.update(overrides)
        return cfg

    def test_within_bounds_zero_cost(self):
        """Velocities within bounds produce zero cost."""
        critic = ConstraintCritic(self._default_config())
        K, T = 5, 10
        vx = np.full((K, T), 0.3)
        wz = np.full((K, T), 0.5)
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        np.testing.assert_array_almost_equal(costs, 0.0)

    def test_vx_exceeds_max(self):
        """vx above vx_max produces proportional penalty."""
        critic = ConstraintCritic(self._default_config(cost_weight=1.0))
        K, T = 2, 10
        vx = np.full((K, T), 0.7)  # 0.2 over max of 0.5
        wz = np.zeros((K, T))
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        expected = 0.2  # mean of 0.2 over all timesteps
        np.testing.assert_array_almost_equal(costs, expected)

    def test_vx_below_min(self):
        """vx below vx_min produces proportional penalty."""
        critic = ConstraintCritic(self._default_config(cost_weight=1.0))
        K, T = 2, 10
        vx = np.full((K, T), -0.3)  # 0.2 below min of -0.1
        wz = np.zeros((K, T))
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        expected = 0.2
        np.testing.assert_array_almost_equal(costs, expected)

    def test_wz_exceeds_max(self):
        """|wz| above wz_max produces proportional penalty."""
        critic = ConstraintCritic(self._default_config(cost_weight=1.0))
        K, T = 2, 10
        vx = np.zeros((K, T))
        wz = np.full((K, T), 1.5)  # 0.5 over max of 1.0
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        expected = 0.5
        np.testing.assert_array_almost_equal(costs, expected)

        # Negative wz should also be penalised
        wz_neg = np.full((K, T), -1.5)
        state_neg = {'vx': vx, 'wz': wz_neg}
        costs_neg = np.zeros(K)
        critic.score(costs_neg, {}, state_neg, {})
        np.testing.assert_array_almost_equal(costs_neg, expected)

    def test_weight_and_power(self):
        """Weight and power scale costs correctly."""
        critic = ConstraintCritic(self._default_config(
            cost_weight=2.0, cost_power=2))
        K, T = 1, 10
        vx = np.full((K, T), 0.8)  # 0.3 over max
        wz = np.zeros((K, T))
        state = {'vx': vx, 'wz': wz}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        # raw=0.3, weighted = (0.3 * 2.0)^2 = 0.36
        expected = (0.3 * 2.0) ** 2
        self.assertAlmostEqual(costs[0], expected, places=5)

    def test_disabled_noop(self):
        """Disabled critic does not modify costs."""
        critic = ConstraintCritic(self._default_config(enabled=False))
        K, T = 3, 10
        vx = np.full((K, T), 10.0)  # way over max
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.ones(K) * 7.0
        critic.score(costs, {}, state, {})
        np.testing.assert_array_equal(costs, 7.0)


if __name__ == '__main__':
    unittest.main()
