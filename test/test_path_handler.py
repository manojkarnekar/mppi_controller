#!/usr/bin/env python3
"""Unit tests for PathHandler (Step 5 verification).

Run: python3 mppi_controller/test/test_path_handler.py
"""

import sys
import os
import unittest
import numpy as np

# Allow running from workspace root — add mppi_controller and
# flo_perception_control to sys.path so imports resolve without ROS sourced.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..',
                                'flo_perception_control'))

from mppi_controller.path_handler import PathHandler


class TestPathHandlerSplineOutput(unittest.TestCase):
    """Test 1: Spline output matches cubic_spline_planner expectations."""

    def setUp(self):
        self.handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        self.handler.set_path(waypoints)

    def test_spline_start_end(self):
        """cx should start near 0 and end near 10."""
        self.assertAlmostEqual(self.handler.cx[0], 0.0, places=1)
        self.assertAlmostEqual(self.handler.cx[-1], 10.0, delta=0.15)

    def test_spline_yaw_straight(self):
        """cyaw should be approximately 0 for a straight line."""
        yaw_arr = np.array(self.handler.cyaw)
        np.testing.assert_allclose(yaw_arr, 0.0, atol=0.05)

    def test_spline_curvature_straight(self):
        """ck should be approximately 0 for a straight line."""
        ck_arr = np.array(self.handler.ck)
        np.testing.assert_allclose(ck_arr, 0.0, atol=0.05)

    def test_spline_point_count(self):
        """10m path at ds=0.1 should produce ~100 points."""
        n = len(self.handler.cx)
        self.assertGreater(n, 90)
        self.assertLess(n, 110)

    def test_point_spacing(self):
        """Consecutive points should be spaced approximately ds apart."""
        diffs = np.diff(self.handler.path_array, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        np.testing.assert_allclose(dists, 0.1, atol=0.02)


class TestKDTreeQuery(unittest.TestCase):
    """Test 2: KDTree nearest-point queries."""

    def setUp(self):
        self.handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        self.handler.set_path(waypoints)

    def test_nearest_point(self):
        """Query (3.0, 0.5) — nearest should be near x=3.0 on x-axis."""
        idx = self.handler.get_nearest_idx(3.0, 0.5)
        nearest_x = self.handler.cx[idx]
        self.assertAlmostEqual(nearest_x, 3.0, delta=0.15)

    def test_nearest_at_start(self):
        idx = self.handler.get_nearest_idx(0.0, 0.0)
        self.assertEqual(idx, 0)

    def test_nearest_at_end(self):
        idx = self.handler.get_nearest_idx(10.0, 0.0)
        self.assertEqual(idx, len(self.handler.cx) - 1)


class TestFurthestReached(unittest.TestCase):
    """Test 3: furthest_reached_idx only advances."""

    def setUp(self):
        self.handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        self.handler.set_path(waypoints)

    def test_advances_forward(self):
        self.handler.update_furthest_reached(2.0, 0.0)
        idx_at_2 = self.handler.furthest_reached_idx
        self.assertGreater(idx_at_2, 0)

        self.handler.update_furthest_reached(5.0, 0.0)
        idx_at_5 = self.handler.furthest_reached_idx
        self.assertGreater(idx_at_5, idx_at_2)

    def test_does_not_regress(self):
        self.handler.update_furthest_reached(5.0, 0.0)
        idx_at_5 = self.handler.furthest_reached_idx

        self.handler.update_furthest_reached(3.0, 0.0)
        self.assertEqual(self.handler.furthest_reached_idx, idx_at_5)


class TestLocalPathExtraction(unittest.TestCase):
    """Test 4: Local path extraction."""

    def setUp(self):
        self.handler = PathHandler({
            'ds': 0.1,
            'lookbehind_points': 5,
            'lookahead_points': 100,
        })
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        self.handler.set_path(waypoints)

    def test_local_path_at_midpoint(self):
        cx, cy, cyaw = self.handler.get_local_path(5.0, 0.0)
        # Should include lookbehind points before robot
        self.assertLessEqual(cx[0], 5.0)
        # Should extend ahead of robot
        self.assertGreater(cx[-1], 5.0)

    def test_local_path_at_start(self):
        """At start, lookbehind is clamped to 0."""
        cx, cy, cyaw = self.handler.get_local_path(0.0, 0.0)
        self.assertAlmostEqual(cx[0], 0.0, delta=0.15)

    def test_local_path_length_capped(self):
        """Local path should not exceed lookbehind + lookahead points."""
        cx, cy, cyaw = self.handler.get_local_path(5.0, 0.0)
        max_len = self.handler.lookbehind_points + self.handler.lookahead_points
        self.assertLessEqual(len(cx), max_len)


class TestPathLengthAndGoal(unittest.TestCase):
    """Test 5: get_path_length and get_goal."""

    def setUp(self):
        self.handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        self.handler.set_path(waypoints)

    def test_path_length(self):
        length = self.handler.get_path_length()
        self.assertAlmostEqual(length, 10.0, delta=0.5)

    def test_goal(self):
        gx, gy = self.handler.get_goal()
        self.assertAlmostEqual(gx, 10.0, delta=0.15)
        self.assertAlmostEqual(gy, 0.0, delta=0.15)


class TestIsPathSet(unittest.TestCase):
    """Test 6: is_path_set guard."""

    def test_false_before_set(self):
        handler = PathHandler({})
        self.assertFalse(handler.is_path_set())

    def test_true_after_set(self):
        handler = PathHandler({'ds': 0.1})
        waypoints = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        handler.set_path(waypoints)
        self.assertTrue(handler.is_path_set())


if __name__ == '__main__':
    unittest.main()
