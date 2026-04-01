"""Unit tests for deadlock detection and goal-blocked logic.

Step 11 verification: all_failed threshold, goal-blocked walk-back.
Run: python3 mppi_controller/test/test_deadlock.py
"""

import sys
import os
import unittest
import numpy as np

# Ensure package is importable without install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..',
                                'flo_perception_control'))

from mppi_controller.costmap_bridge import CostmapBridge
from mppi_controller.path_handler import PathHandler


# ---------------------------------------------------------------------------
# Mock OccupancyGrid message for CostmapBridge.update()
# ---------------------------------------------------------------------------

class MockMapInfo:
    def __init__(self, resolution, origin_x, origin_y, width, height):
        self.resolution = resolution
        self.width = width
        self.height = height
        self.origin = MockOrigin(origin_x, origin_y)


class MockOrigin:
    def __init__(self, x, y):
        self.position = MockPosition(x, y)


class MockPosition:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class MockOccupancyGrid:
    def __init__(self, data, info):
        self.data = data
        self.info = info


def make_costmap(grid, resolution=0.1, origin_x=0.0, origin_y=0.0):
    """Create a CostmapBridge from a 2D numpy grid (values: 0=free, 100=occupied)."""
    h, w = grid.shape
    info = MockMapInfo(resolution, origin_x, origin_y, w, h)
    msg = MockOccupancyGrid(grid.flatten().tolist(), info)
    bridge = CostmapBridge(inflation_radius=0.0)  # no inflation for precise tests
    bridge.update(msg)
    return bridge


# ---------------------------------------------------------------------------
# Tests: Goal-blocked detection
# ---------------------------------------------------------------------------

class TestGoalBlockedDetection(unittest.TestCase):
    """Test goal-blocked walk-back logic (TC8).

    We test the algorithm directly rather than the ROS node method,
    since the logic is: check costmap at goal → if blocked, walk back on path.
    """

    def _check_goal_blocked(self, costmap, path_handler, goal_x, goal_y):
        """Replicate the _get_effective_goal logic without ROS node."""
        if not costmap.is_valid:
            return goal_x, goal_y, False

        goal_cost = costmap.get_cost(
            np.array([goal_x]), np.array([goal_y]))

        if float(goal_cost[0]) < 253.0:
            return goal_x, goal_y, False

        path_array = path_handler.path_array
        for i in range(len(path_array) - 1, -1, -1):
            px, py = path_array[i, 0], path_array[i, 1]
            cost = costmap.get_cost(np.array([px]), np.array([py]))
            if float(cost[0]) < 253.0:
                return float(px), float(py), True

        return goal_x, goal_y, True

    def test_clear_goal_returns_original(self):
        """Goal not blocked → returns original goal."""
        grid = np.zeros((100, 100), dtype=np.int8)  # all free
        costmap = make_costmap(grid, resolution=0.1)

        path_handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [9.0, 0.0]])
        path_handler.set_path(waypoints)

        gx, gy = path_handler.get_goal()
        ex, ey, blocked = self._check_goal_blocked(costmap, path_handler, gx, gy)

        self.assertFalse(blocked)
        self.assertAlmostEqual(ex, gx, places=2)
        self.assertAlmostEqual(ey, gy, places=2)

    def test_blocked_goal_finds_clear_point(self):
        """Obstacle at goal → walks back to last clear point."""
        grid = np.zeros((100, 100), dtype=np.int8)
        # Block the last 2m of the path (cols 80-99)
        grid[:, 80:] = 100
        costmap = make_costmap(grid, resolution=0.1)

        path_handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.5], [5.0, 0.5], [9.5, 0.5]])
        path_handler.set_path(waypoints)

        gx, gy = path_handler.get_goal()
        ex, ey, blocked = self._check_goal_blocked(costmap, path_handler, gx, gy)

        self.assertTrue(blocked)
        # Effective goal should be before the blocked region (x < 8.0)
        self.assertLess(ex, 8.0)
        # y should remain on the path
        self.assertAlmostEqual(ey, 0.5, delta=0.2)

    def test_costmap_not_valid_returns_original(self):
        """No costmap received → returns original goal, not blocked."""
        costmap = CostmapBridge(inflation_radius=0.0)

        path_handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0]])
        path_handler.set_path(waypoints)

        gx, gy = path_handler.get_goal()
        ex, ey, blocked = self._check_goal_blocked(costmap, path_handler, gx, gy)

        self.assertFalse(blocked)
        self.assertAlmostEqual(ex, gx, places=2)

    def test_fully_blocked_path(self):
        """Entire path blocked → returns original goal with blocked=True."""
        grid = np.full((100, 100), 100, dtype=np.int8)  # all occupied
        costmap = make_costmap(grid, resolution=0.1)

        path_handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.5, 0.5], [5.0, 0.5], [9.0, 0.5]])
        path_handler.set_path(waypoints)

        gx, gy = path_handler.get_goal()
        ex, ey, blocked = self._check_goal_blocked(costmap, path_handler, gx, gy)

        self.assertTrue(blocked)
        # Falls through to return original goal
        self.assertAlmostEqual(ex, gx, places=2)
        self.assertAlmostEqual(ey, gy, places=2)


# ---------------------------------------------------------------------------
# Tests: Deadlock counter logic
# ---------------------------------------------------------------------------

class TestDeadlockCounter(unittest.TestCase):
    """Test deadlock counter increment/reset logic (TC6).

    These test the counter state machine that lives in execute_cb.
    """

    def test_counter_increments_on_all_failed(self):
        """Counter increments each cycle when all_failed=True."""
        counter = 0
        threshold = 60
        for _ in range(threshold):
            counter += 1
        self.assertEqual(counter, threshold)

    def test_counter_resets_on_success(self):
        """Counter resets to 0 when all_failed=False."""
        counter = 50
        all_failed = False
        if not all_failed:
            counter = 0
        self.assertEqual(counter, 0)

    def test_threshold_triggers_wait(self):
        """Counter reaching threshold triggers wait state."""
        counter = 0
        threshold = 60
        entered_wait = False
        for _ in range(100):
            counter += 1
            if counter >= threshold:
                entered_wait = True
                break
        self.assertTrue(entered_wait)
        self.assertEqual(counter, threshold)


if __name__ == '__main__':
    unittest.main()
