"""Unit tests for PathAlignCritic."""

import sys
import os
import unittest
import numpy as np
from scipy.spatial import KDTree

# Ensure package is importable without ROS2 install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.path_align_critic import PathAlignCritic


class MockPathHandler:
    """Minimal PathHandler stub with KDTree for PathAlignCritic."""

    def __init__(self, cx, cy, ds=0.1, furthest_reached_idx=0):
        self.cx = cx
        self.cy = cy
        self.ds = ds
        self.furthest_reached_idx = furthest_reached_idx
        if cx is not None and cy is not None:
            path_array = np.column_stack([cx, cy])
            self.kdtree = KDTree(path_array)
        else:
            self.kdtree = None

    def is_path_set(self):
        return self.cx is not None


class MockCostmap:
    """Minimal CostmapBridge stub with configurable get_cost."""

    def __init__(self, cost_fn=None, is_valid=True):
        self.is_valid = is_valid
        self._cost_fn = cost_fn or (lambda x, y: np.zeros_like(x, dtype=np.float32))
        # Simulate a large costmap so all points are "in bounds"
        self.width = 1000
        self.height = 1000
        self.origin_x = -50.0
        self.origin_y = -50.0
        self.resolution = 0.1

    def get_cost(self, wx, wy):
        return self._cost_fn(wx, wy)

    def world_to_grid(self, wx, wy):
        gx = ((wx - self.origin_x) / self.resolution).astype(np.intp)
        gy = ((wy - self.origin_y) / self.resolution).astype(np.intp)
        return gx, gy


def _make_trajectories(x_endpoints, y_endpoints, T=20):
    """Build trajectory dict linearly interpolating from origin to endpoints."""
    K = len(x_endpoints)
    x = np.zeros((K, T))
    y = np.zeros((K, T))
    for k in range(K):
        x[k] = np.linspace(0.0, x_endpoints[k], T)
        y[k] = np.linspace(0.0, y_endpoints[k], T)
    return {'x': x, 'y': y, 'yaw': np.zeros((K, T))}


def _default_config(**overrides):
    cfg = {
        'cost_weight': 10.0,
        'cost_power': 1,
        'max_path_occupancy_ratio': 0.07,
        'threshold_to_consider': 0.5,
        'trajectory_point_step': 4,
        'offset_from_furthest': 20,
    }
    cfg.update(overrides)
    return cfg


class TestPathAlignCritic(unittest.TestCase):
    """Tests for PathAlignCritic."""

    def _make_x_axis_path(self, length=10.0, ds=0.1):
        """Path along x-axis from 0 to length."""
        n = int(length / ds) + 1
        cx = np.linspace(0, length, n)
        cy = np.zeros(n)
        return cx, cy

    # --- Test 1: On-path trajectory gets zero/near-zero cost ---
    def test_on_path_zero_cost(self):
        """Trajectory exactly on path should get near-zero cost."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        critic = PathAlignCritic(_default_config())
        # Trajectory along x-axis (on the path)
        traj = _make_trajectories([3.0], [0.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {'path_handler': ph})

        # Small nonzero due to path discretization (ds=0.1), but very low
        self.assertLess(costs[0], 1.0)

    # --- Test 2: Laterally offset trajectory gets proportional cost ---
    def test_lateral_offset_proportional_cost(self):
        """Trajectory offset 1m in y should get much higher cost than on-path."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        critic = PathAlignCritic(_default_config())
        # Two trajectories: one on path, one offset 1m laterally
        traj = _make_trajectories([3.0, 3.0], [0.0, 1.0])
        costs = np.zeros(2)
        critic.score(costs, traj, {}, {'path_handler': ph})

        # Offset trajectory should cost much more than on-path
        self.assertGreater(costs[1], costs[0])
        # Mean lateral distance for offset traj is ~0.5 (linearly from 0→1)
        # so cost ≈ 0.5 * 10.0 = 5.0 roughly
        self.assertGreater(costs[1], 2.0)

    # --- Test 3: Auto-disable when path >7% occupied (CRITICAL) ---
    def test_auto_disable_occupied_path(self):
        """Critic should not add cost when >7% of path ahead is occupied."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        # Costmap returns high cost for 20% of points (>> 7%)
        def occupied_cost(wx, wy):
            costs = np.zeros_like(wx, dtype=np.float32)
            # Mark 20% of points as occupied
            n = len(costs)
            costs[:n // 5] = 100.0
            return costs

        costmap = MockCostmap(cost_fn=occupied_cost)
        critic = PathAlignCritic(_default_config())

        # Trajectory offset from path — would normally get penalised
        traj = _make_trajectories([3.0], [2.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph, 'costmap': costmap})

        self.assertEqual(costs[0], 0.0,
                         "Should auto-disable when path is occupied")

    # --- Test 4: Re-enable when path clears ---
    def test_reenable_when_path_clears(self):
        """Critic should add cost when costmap shows path is clear."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        # Costmap returns all zeros (clear)
        costmap = MockCostmap()
        critic = PathAlignCritic(_default_config())

        traj = _make_trajectories([3.0], [2.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {
            'path_handler': ph, 'costmap': costmap})

        self.assertGreater(costs[0], 0.0,
                           "Should add cost when path is clear")

    # --- Test 5: No path / no costmap graceful no-op ---
    def test_no_path_graceful_noop(self):
        """Missing path_handler → costs unchanged."""
        critic = PathAlignCritic(_default_config())
        traj = _make_trajectories([1.0], [1.0])
        costs = np.zeros(1)

        # No path_handler at all
        critic.score(costs, traj, {}, {})
        self.assertEqual(costs[0], 0.0)

        # path_handler with no path set
        ph = MockPathHandler(None, None)
        critic.score(costs, traj, {}, {'path_handler': ph})
        self.assertEqual(costs[0], 0.0)

    def test_no_costmap_still_scores(self):
        """Missing costmap → critic still scores (no auto-disable check)."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        critic = PathAlignCritic(_default_config())
        traj = _make_trajectories([3.0], [2.0])
        costs = np.zeros(1)
        # No costmap in data
        critic.score(costs, traj, {}, {'path_handler': ph})

        self.assertGreater(costs[0], 0.0,
                           "Should score without costmap")

    # --- Test 6: threshold_to_consider deactivation ---
    def test_threshold_to_consider_deactivation(self):
        """Critic inactive when remaining path < threshold."""
        cx, cy = self._make_x_axis_path(3.0, 0.1)
        # furthest=25 → remaining = (31 - 25) * 0.1 = 0.6 > default 0.5
        # Set threshold higher to trigger deactivation
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=28)
        # remaining = (31 - 28) * 0.1 = 0.3 < 0.5

        critic = PathAlignCritic(_default_config())
        traj = _make_trajectories([2.0], [1.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {'path_handler': ph})

        self.assertEqual(costs[0], 0.0,
                         "Should deactivate near goal")

    # --- Test 7: offset_from_furthest guard ---
    def test_offset_from_furthest_guard(self):
        """Critic inactive when furthest_reached_idx < offset_from_furthest."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        # furthest=5 < default offset_from_furthest=20
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=5)

        critic = PathAlignCritic(_default_config())
        traj = _make_trajectories([3.0], [2.0])
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {'path_handler': ph})

        self.assertEqual(costs[0], 0.0,
                         "Should not activate before offset_from_furthest")

    # --- Test 8: Weight and power scaling ---
    def test_weight_and_power(self):
        """Verify _apply_weight applies correctly."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        # Use weight=5, power=2
        critic = PathAlignCritic(_default_config(
            cost_weight=5.0, cost_power=2, trajectory_point_step=1))

        # All trajectory points at y=1.0 (constant lateral offset)
        K, T = 1, 20
        traj = {
            'x': np.tile(np.linspace(2.0, 4.0, T), (K, 1)),
            'y': np.ones((K, T)) * 1.0,
            'yaw': np.zeros((K, T)),
        }
        costs = np.zeros(1)
        critic.score(costs, traj, {}, {'path_handler': ph})

        # All traj points are 1.0m from path → avg_dist = 1.0
        # _apply_weight: (1.0 * 5.0) ** 2 = 25.0
        self.assertAlmostEqual(costs[0], 25.0, places=1)

    # --- Test 9: trajectory_point_step subsampling ---
    def test_trajectory_point_step_subsampling(self):
        """Different step values should still produce consistent cost direction."""
        cx, cy = self._make_x_axis_path(10.0, 0.1)
        ph = MockPathHandler(cx, cy, ds=0.1, furthest_reached_idx=25)

        traj = _make_trajectories([3.0], [1.0], T=20)

        # Step=1 (every point)
        critic1 = PathAlignCritic(_default_config(trajectory_point_step=1))
        costs1 = np.zeros(1)
        critic1.score(costs1, traj, {}, {'path_handler': ph})

        # Step=4 (every 4th point)
        critic4 = PathAlignCritic(_default_config(trajectory_point_step=4))
        costs4 = np.zeros(1)
        critic4.score(costs4, traj, {}, {'path_handler': ph})

        # Both should produce positive costs
        self.assertGreater(costs1[0], 0.0)
        self.assertGreater(costs4[0], 0.0)

        # With different subsampling, costs may differ slightly but should
        # be in the same ballpark for smooth trajectories
        ratio = costs1[0] / costs4[0]
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 2.0)


if __name__ == '__main__':
    unittest.main()
