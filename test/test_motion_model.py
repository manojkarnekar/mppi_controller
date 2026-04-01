#!/usr/bin/env python3
"""Unit tests for motion models (Step 3 verification).

Run: python3 mppi_controller/test/test_motion_model.py
"""

import sys
import os
import unittest
import numpy as np

# Allow running from workspace root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.motion_models import UnicycleModel, BicycleModel


class TestUnicycleModel(unittest.TestCase):

    def setUp(self):
        self.config = {
            'vx_max': 0.5,
            'vx_min': -0.1,
            'wz_max': 1.0,
            'ax_max': 0.5,
            'ax_min': -0.5,
            'az_max': 1.5,
        }
        self.model = UnicycleModel(self.config)
        self.dt = 0.05

    def test_straight_line(self):
        """Test 1: K=1, T=56, v=0.5, w=0.0 → straight line along x."""
        K, T = 1, 56
        vx = np.full((K, T), 0.5)
        wz = np.zeros((K, T))

        self.model.apply_constraints(vx, wz, self.dt)
        x, y, yaw = self.model.predict(vx, wz, (0.0, 0.0, 0.0), self.dt)

        expected_x = 0.5 * 56 * 0.05  # 1.4m
        self.assertAlmostEqual(x[0, -1], expected_x, places=5)
        self.assertAlmostEqual(y[0, -1], 0.0, places=5)
        self.assertAlmostEqual(yaw[0, -1], 0.0, places=5)

    def test_pure_rotation(self):
        """Test 2: K=1, T=56, v=0.0, w=1.0 → rotate in place."""
        K, T = 1, 56
        vx = np.zeros((K, T))
        wz = np.full((K, T), 1.0)

        self.model.apply_constraints(vx, wz, self.dt)
        x, y, yaw = self.model.predict(vx, wz, (0.0, 0.0, 0.0), self.dt)

        expected_yaw = 1.0 * 56 * 0.05  # 2.8 rad
        self.assertAlmostEqual(x[0, -1], 0.0, places=5)
        self.assertAlmostEqual(y[0, -1], 0.0, places=5)
        self.assertAlmostEqual(yaw[0, -1], expected_yaw, places=5)

    def test_circular_arc(self):
        """Test 3: K=1, T=56, v=0.5, w=0.5 → circle with radius v/w = 1.0m."""
        K, T = 1, 56
        vx = np.full((K, T), 0.5)
        wz = np.full((K, T), 0.5)

        self.model.apply_constraints(vx, wz, self.dt)
        x, y, yaw = self.model.predict(vx, wz, (0.0, 0.0, 0.0), self.dt)

        # For a unicycle turning left (w > 0), the center of the turning circle
        # is at (0, R) where R = v/w = 1.0m from the initial position.
        R = 0.5 / 0.5  # 1.0m
        center_x = 0.0
        center_y = R

        distances = np.sqrt((x[0] - center_x)**2 + (y[0] - center_y)**2)
        # Euler integration introduces some drift; allow 5% tolerance
        np.testing.assert_allclose(distances, R, rtol=0.05,
                                   err_msg="Points should be ~1.0m from turning center")

    def test_batch_shapes_no_nan(self):
        """Test 4: K=1000, T=56, random inputs → correct shapes, no NaN/Inf."""
        K, T = 1000, 56
        rng = np.random.default_rng(42)
        vx = rng.uniform(-0.1, 0.5, (K, T))
        wz = rng.uniform(-1.0, 1.0, (K, T))

        self.model.apply_constraints(vx, wz, self.dt)
        x, y, yaw = self.model.predict(vx, wz, (1.0, 2.0, 0.5), self.dt)

        self.assertEqual(x.shape, (K, T))
        self.assertEqual(y.shape, (K, T))
        self.assertEqual(yaw.shape, (K, T))
        self.assertFalse(np.any(np.isnan(x)))
        self.assertFalse(np.any(np.isnan(y)))
        self.assertFalse(np.any(np.isnan(yaw)))
        self.assertFalse(np.any(np.isinf(x)))
        self.assertFalse(np.any(np.isinf(y)))
        self.assertFalse(np.any(np.isinf(yaw)))

    def test_velocity_constraints(self):
        """Test 5: Inputs exceeding velocity limits are clamped."""
        K, T = 5, 10
        vx = np.full((K, T), 1.0)   # exceeds vx_max=0.5
        wz = np.full((K, T), 2.0)   # exceeds wz_max=1.0

        self.model.apply_constraints(vx, wz, self.dt)

        np.testing.assert_array_less(vx, self.config['vx_max'] + 1e-10)
        np.testing.assert_array_less(wz, self.config['wz_max'] + 1e-10)

        # Test negative limits
        vx_neg = np.full((K, T), -0.5)  # exceeds vx_min=-0.1
        wz_neg = np.full((K, T), -2.0)  # exceeds -wz_max=-1.0

        self.model.apply_constraints(vx_neg, wz_neg, self.dt)

        self.assertTrue(np.all(vx_neg >= self.config['vx_min'] - 1e-10))
        self.assertTrue(np.all(wz_neg >= -self.config['wz_max'] - 1e-10))

    def test_acceleration_constraints(self):
        """Test 6: Step input is ramp-limited by acceleration constraints."""
        K, T = 1, 20
        # Step from 0 to 0.5 at t=0→t=1
        vx = np.zeros((K, T))
        vx[:, 0] = 0.0
        vx[:, 1:] = 0.5  # big jump at t=1
        wz = np.zeros((K, T))

        self.model.apply_constraints(vx, wz, self.dt)

        # Max delta per step = ax_max * dt = 0.5 * 0.05 = 0.025
        max_dv = self.config['ax_max'] * self.dt  # 0.025
        self.assertAlmostEqual(vx[0, 1], max_dv, places=10,
                               msg="First step should be clamped to ax_max*dt")

        # Check ramp builds up correctly
        for t in range(2, T):
            dv = vx[0, t] - vx[0, t - 1]
            self.assertLessEqual(dv, max_dv + 1e-10,
                                 msg=f"Acceleration at t={t} exceeds limit")

        # After enough steps, should reach 0.5 (or be limited by it)
        # Steps to reach 0.5 from 0: 0.5 / 0.025 = 20 steps
        # With T=20, the last value should be 0.025 * 19 = 0.475 (hasn't quite reached 0.5)
        expected_final = min(0.025 * 19, 0.5)
        self.assertAlmostEqual(vx[0, -1], expected_final, places=5)

        # Also test angular acceleration
        wz2 = np.zeros((K, T))
        wz2[:, 1:] = 1.0  # big angular jump
        vx2 = np.zeros((K, T))
        self.model.apply_constraints(vx2, wz2, self.dt)

        max_dw = self.config['az_max'] * self.dt  # 0.075
        self.assertAlmostEqual(wz2[0, 1], max_dw, places=10,
                               msg="Angular acceleration should be limited")


class TestBicycleModelStub(unittest.TestCase):

    def test_predict_raises(self):
        """Test 7: BicycleModel raises NotImplementedError."""
        model = BicycleModel()
        with self.assertRaises(NotImplementedError):
            model.predict(np.zeros((1, 10)), np.zeros((1, 10)), (0, 0, 0), 0.05)

    def test_apply_constraints_raises(self):
        """BicycleModel.apply_constraints raises NotImplementedError."""
        model = BicycleModel()
        with self.assertRaises(NotImplementedError):
            model.apply_constraints(np.zeros((1, 10)), np.zeros((1, 10)), 0.05)


if __name__ == '__main__':
    unittest.main(verbosity=2)
