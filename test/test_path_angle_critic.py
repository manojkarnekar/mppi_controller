#!/usr/bin/env python3
"""Unit tests for PathAngleCritic."""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.path_angle_critic import PathAngleCritic


class MockPathHandler:
    def __init__(self, cx, cy, ds=0.1, furthest_reached_idx=0):
        self.cx = cx
        self.cy = cy
        self.ds = ds
        self.furthest_reached_idx = furthest_reached_idx

    def is_path_set(self):
        return self.cx is not None


class TestPathAngleCritic(unittest.TestCase):

    def _default_config(self, **overrides):
        cfg = {
            'cost_weight': 2.2,
            'cost_power': 1,
            'offset_from_furthest': 4,
            'threshold_to_consider': 0.5,
            'max_angle_to_furthest': 0.785,  # ~45 deg
        }
        cfg.update(overrides)
        return cfg

    def _make_traj(self, yaw_values, T=10):
        """Build trajectories with specified final yaw values."""
        K = len(yaw_values)
        x = np.zeros((K, T))
        y = np.zeros((K, T))
        yaw = np.zeros((K, T))
        for k in range(K):
            yaw[k, :] = yaw_values[k]
        return {'x': x, 'y': y, 'yaw': yaw}

    def test_aligned_heading_zero_cost(self):
        """Heading aligned with path direction (within dead zone) → zero cost."""
        # Path along +x axis
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathAngleCritic(self._default_config(cost_weight=1.0))
        # Robot at origin, target at idx=4 (x≈0.408), direction ≈ 0 rad
        # Trajectory yaw = 0.0 → aligned
        traj = self._make_traj([0.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph,
            'robot_state': (0.0, 0.0, 0.0)
        })
        self.assertAlmostEqual(costs[0], 0.0, places=3)

    def test_90deg_deviation_penalised(self):
        """90° deviation from path direction → penalised."""
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathAngleCritic(self._default_config(cost_weight=1.0))
        # Path direction ≈ 0 rad, trajectory heading = pi/2
        traj = self._make_traj([np.pi / 2])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph,
            'robot_state': (0.0, 0.0, 0.0)
        })
        # penalty = |pi/2| - 0.785 ≈ 0.786
        expected = np.pi / 2 - 0.785
        self.assertAlmostEqual(costs[0], expected, places=2)

    def test_180deg_max_penalty(self):
        """180° deviation → maximum penalty."""
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathAngleCritic(self._default_config(cost_weight=1.0))
        traj = self._make_traj([np.pi])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph,
            'robot_state': (0.0, 0.0, 0.0)
        })
        # penalty = |pi| - 0.785 ≈ 2.357
        expected = np.pi - 0.785
        self.assertAlmostEqual(costs[0], expected, places=2)

    def test_dead_zone(self):
        """Angle within max_angle_to_furthest → zero cost."""
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathAngleCritic(self._default_config(
            cost_weight=1.0, max_angle_to_furthest=1.0))
        # 0.5 rad deviation < 1.0 dead zone → no penalty
        traj = self._make_traj([0.5])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph,
            'robot_state': (0.0, 0.0, 0.0)
        })
        self.assertAlmostEqual(costs[0], 0.0, places=3)

    def test_threshold_to_consider_deactivation(self):
        """Near goal (remaining < threshold) → no cost."""
        cx = np.linspace(0, 0.3, 3).tolist()  # 3 points, ds=0.1 → 0.3m
        cy = [0.0] * 3
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathAngleCritic(self._default_config(
            threshold_to_consider=0.5))
        traj = self._make_traj([np.pi])  # max deviation
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph,
            'robot_state': (0.0, 0.0, 0.0)
        })
        self.assertAlmostEqual(costs[0], 0.0)

    def test_no_path_graceful(self):
        """No path or no robot_state → costs unchanged."""
        critic = PathAngleCritic(self._default_config())
        traj = self._make_traj([1.0])
        costs = np.ones(1) * 5.0

        # No path_handler
        critic.score(costs, traj, {}, {})
        self.assertEqual(costs[0], 5.0)

        # No path set
        ph = MockPathHandler(None, None)
        critic.score(costs, traj, {}, {'path_handler': ph})
        self.assertEqual(costs[0], 5.0)

        # No robot_state
        ph2 = MockPathHandler([0, 1, 2, 3, 4], [0]*5, ds=0.1)
        critic.score(costs, traj, {}, {'path_handler': ph2})
        self.assertEqual(costs[0], 5.0)

    def test_weight_and_power(self):
        """Weight and power scale correctly."""
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathAngleCritic(self._default_config(
            cost_weight=3.0, cost_power=2, max_angle_to_furthest=0.0))
        angle = np.pi / 4  # 0.785 rad deviation
        traj = self._make_traj([angle])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph,
            'robot_state': (0.0, 0.0, 0.0)
        })
        # path direction ≈ 0, penalty = |0.785 - 0| = 0.785
        # weighted = (0.785 * 3.0)^2
        raw_penalty = angle  # dead zone is 0
        expected = (raw_penalty * 3.0) ** 2
        self.assertAlmostEqual(costs[0], expected, places=2)


if __name__ == '__main__':
    unittest.main()
