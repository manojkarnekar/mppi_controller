"""Unit tests for PathFollowCritic."""

import sys
import os
import unittest
import numpy as np

# Ensure package is importable without ROS2 install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.path_follow_critic import PathFollowCritic


class MockPathHandler:
    """Minimal PathHandler stub with the attributes PathFollowCritic needs."""

    def __init__(self, cx, cy, ds=0.1, furthest_reached_idx=0):
        self.cx = cx
        self.cy = cy
        self.ds = ds
        self.furthest_reached_idx = furthest_reached_idx

    def is_path_set(self):
        return self.cx is not None


def _make_trajectories(endpoints_x, endpoints_y, T=10):
    """Build trajectory dict where endpoints land at given positions.

    Linearly interpolates from origin to each endpoint over T steps.
    """
    K = len(endpoints_x)
    x = np.zeros((K, T))
    y = np.zeros((K, T))
    for k in range(K):
        x[k] = np.linspace(0.0, endpoints_x[k], T)
        y[k] = np.linspace(0.0, endpoints_y[k], T)
    return {'x': x, 'y': y, 'yaw': np.zeros((K, T))}


class TestPathFollowCritic(unittest.TestCase):
    """Tests for PathFollowCritic."""

    def _default_config(self, **overrides):
        cfg = {
            'cost_weight': 5.0,
            'cost_power': 1,
            'offset_from_furthest': 6,
            'threshold_to_consider': 1.4,
        }
        cfg.update(overrides)
        return cfg

    def test_further_trajectory_lower_cost(self):
        """Trajectory reaching closer to target gets lower cost."""
        # Path along x-axis, 50 points at ds=0.1 → 5 m
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathFollowCritic(self._default_config())
        # Target at index 0+6=6 → x=0.612...
        # Traj A endpoint at x=0.6 (close), Traj B at x=0.1 (far)
        traj = _make_trajectories([0.6, 0.1], [0.0, 0.0])
        costs = np.zeros(2)
        critic.score(costs, traj, {}, {'path_handler': ph})

        self.assertGreater(costs[1], costs[0],
                           "Further-reaching trajectory should have lower cost")

    def test_early_stopping_higher_cost(self):
        """Trajectory stopping early (near robot) gets higher cost."""
        cx = np.linspace(0, 10, 100).tolist()
        cy = [0.0] * 100
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathFollowCritic(self._default_config())
        # Target idx=6 → x≈0.606
        # Traj A near target, Traj B stays near origin
        traj = _make_trajectories([0.6, 0.0], [0.0, 0.0])
        costs = np.zeros(2)
        critic.score(costs, traj, {}, {'path_handler': ph})

        self.assertGreater(costs[1], costs[0])

    def test_offset_from_furthest_targeting(self):
        """Target point = furthest_reached + offset."""
        cx = np.linspace(0, 5, 50).tolist()
        cy = [0.0] * 50
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=10)

        critic = PathFollowCritic(self._default_config(offset_from_furthest=6))
        # Target idx=16 → x≈1.633
        target_x = cx[16]

        # Traj A endpoint near target, Traj B far away
        traj = _make_trajectories([target_x, 0.0], [0.0, 0.0])
        costs = np.zeros(2)
        critic.score(costs, traj, {}, {'path_handler': ph})

        # Traj A should have very low cost (near zero distance)
        self.assertAlmostEqual(costs[0], 0.0, places=1)
        self.assertGreater(costs[1], costs[0])

    def test_threshold_to_consider_deactivation(self):
        """Critic inactive when remaining path < threshold."""
        cx = np.linspace(0, 1, 10).tolist()  # 10 points, ds=0.1 → 1 m total
        cy = [0.0] * 10
        # furthest_reached=0, remaining = 10 * 0.1 = 1.0 < 1.4
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        critic = PathFollowCritic(self._default_config(threshold_to_consider=1.4))
        traj = _make_trajectories([0.5, 0.1], [0.0, 0.0])
        costs = np.zeros(2)
        critic.score(costs, traj, {}, {'path_handler': ph})

        np.testing.assert_array_equal(costs, [0.0, 0.0],
                                      "Costs should be unchanged when below threshold")

    def test_no_path_graceful_noop(self):
        """No path_handler or unset path → costs unchanged."""
        critic = PathFollowCritic(self._default_config())
        traj = _make_trajectories([1.0], [0.0])
        costs = np.zeros(1)

        # No path_handler in data
        critic.score(costs, traj, {}, {})
        self.assertEqual(costs[0], 0.0)

        # path_handler with no path set
        ph = MockPathHandler(None, None)
        critic.score(costs, traj, {}, {'path_handler': ph})
        self.assertEqual(costs[0], 0.0)

    def test_target_index_clamped_to_path_end(self):
        """When furthest + offset exceeds path, target clamps to last point."""
        cx = np.linspace(0, 2, 20).tolist()
        cy = [0.0] * 20
        # furthest=18, offset=6 → 24 > 19, should clamp to 19
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=18)
        # remaining = (20 - 18) * 0.1 = 0.2 < 1.4 → would deactivate
        # So use low threshold
        critic = PathFollowCritic(self._default_config(
            offset_from_furthest=6, threshold_to_consider=0.0))

        target_x = cx[-1]  # last point
        traj = _make_trajectories([target_x, 0.0], [0.0, 0.0])
        costs = np.zeros(2)
        critic.score(costs, traj, {}, {'path_handler': ph})

        # Traj A at path end → near zero cost
        self.assertAlmostEqual(costs[0], 0.0, places=1)
        self.assertGreater(costs[1], 0.0)

    def test_weight_and_power(self):
        """Verify weight and power scaling."""
        cx = np.linspace(0, 10, 100).tolist()
        cy = [0.0] * 100
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=0)

        # weight=3, power=2
        critic = PathFollowCritic(self._default_config(
            cost_weight=3.0, cost_power=2))
        target_x = cx[6]
        dist = 2.0  # endpoint 2m from target
        traj = _make_trajectories([target_x + dist], [0.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {'path_handler': ph})

        expected = (dist * 3.0) ** 2
        self.assertAlmostEqual(costs[0], expected, places=2)


if __name__ == '__main__':
    unittest.main()
