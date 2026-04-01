#!/usr/bin/env python3
"""Unit tests for PreferForwardCritic."""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.prefer_forward_critic import PreferForwardCritic


class MockPathHandler:
    def __init__(self, cx, cy, ds=0.1, furthest_reached_idx=0):
        self.cx = cx
        self.cy = cy
        self.ds = ds
        self.furthest_reached_idx = furthest_reached_idx

    def is_path_set(self):
        return self.cx is not None


class TestPreferForwardCritic(unittest.TestCase):

    def _default_config(self, **overrides):
        cfg = {
            'cost_weight': 5.0,
            'cost_power': 1,
            'threshold_to_consider': 0.5,
        }
        cfg.update(overrides)
        return cfg

    def test_all_forward_zero_cost(self):
        """All-forward velocities produce zero cost."""
        critic = PreferForwardCritic(self._default_config(cost_weight=1.0))
        K, T = 5, 10
        vx = np.full((K, T), 0.3)
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        np.testing.assert_array_almost_equal(costs, 0.0)

    def test_all_backward_penalised(self):
        """All-backward velocities produce proportional penalty."""
        critic = PreferForwardCritic(self._default_config(cost_weight=1.0))
        K, T = 2, 10
        vx = np.full((K, T), -0.2)
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        expected = 0.2  # mean(max(0.2, 0)) = 0.2
        np.testing.assert_array_almost_equal(costs, expected)

    def test_mixed_forward_backward(self):
        """Mixed velocities produce intermediate cost."""
        critic = PreferForwardCritic(self._default_config(cost_weight=1.0))
        K, T = 1, 10
        vx = np.zeros((K, T))
        vx[0, :5] = 0.3   # first 5 forward
        vx[0, 5:] = -0.1  # last 5 backward
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        # penalty per step: [0,0,0,0,0, 0.1,0.1,0.1,0.1,0.1]
        # mean = 0.5/10 = 0.05
        expected = 0.05
        self.assertAlmostEqual(costs[0], expected, places=5)

    def test_threshold_to_consider_deactivation(self):
        """Near goal → no penalty."""
        cx = np.linspace(0, 0.3, 3).tolist()
        cy = [0.0] * 3
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PreferForwardCritic(self._default_config(
            threshold_to_consider=0.5))
        K, T = 1, 10
        vx = np.full((K, T), -0.5)  # all backward
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {'path_handler': ph})
        self.assertAlmostEqual(costs[0], 0.0)

    def test_weight_and_power(self):
        """Weight and power scale correctly."""
        critic = PreferForwardCritic(self._default_config(
            cost_weight=2.0, cost_power=2))
        K, T = 1, 10
        vx = np.full((K, T), -0.3)
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.zeros(K)
        critic.score(costs, {}, state, {})
        # raw = 0.3, weighted = (0.3 * 2.0)^2 = 0.36
        expected = (0.3 * 2.0) ** 2
        self.assertAlmostEqual(costs[0], expected, places=5)

    def test_disabled_noop(self):
        """Disabled critic does not modify costs."""
        critic = PreferForwardCritic(self._default_config(enabled=False))
        K, T = 3, 10
        vx = np.full((K, T), -1.0)
        state = {'vx': vx, 'wz': np.zeros((K, T))}
        costs = np.ones(K) * 7.0
        critic.score(costs, {}, state, {})
        np.testing.assert_array_equal(costs, 7.0)


if __name__ == '__main__':
    unittest.main()
