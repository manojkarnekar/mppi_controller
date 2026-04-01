#!/usr/bin/env python3
"""Unit tests for CostmapBridge.

Verifies:
  1. world_to_grid conversion is correct
  2. get_cost returns correct values for free / occupied / out-of-bounds
  3. get_cost handles intermediate (faded inflation) values
  4. get_cost handles unknown (-1) cells
  5. (K, T) batch lookup returns correct shape and values
  6. is_valid flag works before and after update
"""

import numpy as np
import sys
import os

# Allow importing mppi_controller from the source tree without colcon install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.costmap_bridge import CostmapBridge


class MockMapInfo:
    """Mimics nav_msgs/MapMetaData."""
    def __init__(self, resolution, width, height, origin_x, origin_y):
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
    """Mimics nav_msgs/OccupancyGrid."""
    def __init__(self, data, info):
        self.data = data
        self.info = info


def make_grid(width, height, resolution, origin_x, origin_y, fill=0):
    """Create a mock OccupancyGrid filled with a single value."""
    data = [fill] * (width * height)
    info = MockMapInfo(resolution, width, height, origin_x, origin_y)
    return MockOccupancyGrid(data, info)


def test_is_valid():
    bridge = CostmapBridge()
    assert not bridge.is_valid, "Should be invalid before any update"
    grid = make_grid(10, 10, 0.05, 0.0, 0.0)
    bridge.update(grid)
    assert bridge.is_valid, "Should be valid after update"
    print("PASS: test_is_valid")


def test_world_to_grid():
    bridge = CostmapBridge()
    grid = make_grid(100, 100, 0.05, -2.5, -2.5)
    bridge.update(grid)

    # Origin (-2.5, -2.5) → grid (0, 0)
    gx, gy = bridge.world_to_grid(np.array([-2.5]), np.array([-2.5]))
    assert gx[0] == 0 and gy[0] == 0, f"Origin should map to (0,0), got ({gx[0]},{gy[0]})"

    # Point at (0.0, 0.0) → grid (50, 50)
    gx, gy = bridge.world_to_grid(np.array([0.0]), np.array([0.0]))
    assert gx[0] == 50 and gy[0] == 50, f"Center should map to (50,50), got ({gx[0]},{gy[0]})"

    # Point at (2.45, 2.45) → grid (99, 99)
    gx, gy = bridge.world_to_grid(np.array([2.45]), np.array([2.45]))
    assert gx[0] == 99 and gy[0] == 99, f"Far corner should map to (99,99), got ({gx[0]},{gy[0]})"

    print("PASS: test_world_to_grid")


def test_free_space():
    bridge = CostmapBridge()
    grid = make_grid(100, 100, 0.05, -2.5, -2.5, fill=0)
    bridge.update(grid)

    wx = np.array([0.0, 1.0, -1.0])
    wy = np.array([0.0, 1.0, -1.0])
    costs = bridge.get_cost(wx, wy)
    assert np.all(costs == 0.0), f"Free space should have 0 cost, got {costs}"
    print("PASS: test_free_space")


def test_occupied_space():
    bridge = CostmapBridge()
    # Create grid with obstacle at center
    width, height = 100, 100
    data = [0] * (width * height)
    # Place occupied cells around center (row 50, col 50)
    for r in range(48, 53):
        for c in range(48, 53):
            data[r * width + c] = 100

    info = MockMapInfo(0.05, width, height, -2.5, -2.5)
    grid = MockOccupancyGrid(data, info)
    bridge.update(grid)

    # Query center (should be occupied → 254)
    wx = np.array([0.0])
    wy = np.array([0.0])
    costs = bridge.get_cost(wx, wy)
    assert costs[0] == 254.0, f"Occupied cell should have cost 254, got {costs[0]}"

    # Query far corner (should be free → 0)
    wx = np.array([2.0])
    wy = np.array([2.0])
    costs = bridge.get_cost(wx, wy)
    assert costs[0] == 0.0, f"Free cell should have cost 0, got {costs[0]}"

    print("PASS: test_occupied_space")


def test_out_of_bounds():
    bridge = CostmapBridge()
    grid = make_grid(100, 100, 0.05, -2.5, -2.5, fill=100)
    bridge.update(grid)

    # Query outside grid bounds
    wx = np.array([10.0, -10.0, 0.0])
    wy = np.array([0.0, 0.0, 10.0])
    costs = bridge.get_cost(wx, wy)
    assert np.all(costs == 0.0), f"Out-of-bounds should be 0, got {costs}"
    print("PASS: test_out_of_bounds")


def test_unknown_cells():
    bridge = CostmapBridge()
    # Fill with -1 (unknown)
    width, height = 100, 100
    data = [-1] * (width * height)
    info = MockMapInfo(0.05, width, height, -2.5, -2.5)
    grid = MockOccupancyGrid(data, info)
    bridge.update(grid)

    wx = np.array([0.0])
    wy = np.array([0.0])
    costs = bridge.get_cost(wx, wy)
    assert costs[0] == 0.0, f"Unknown (-1) should map to 0 cost, got {costs[0]}"
    print("PASS: test_unknown_cells")


def test_intermediate_values():
    """Test faded inflation values (Fix 6 in obstacle tracker produces 1-99)."""
    bridge = CostmapBridge()
    width, height = 100, 100
    data = [0] * (width * height)

    # Place intermediate values
    data[50 * width + 50] = 50   # half-faded
    data[50 * width + 51] = 99   # nearly full

    info = MockMapInfo(0.05, width, height, -2.5, -2.5)
    grid = MockOccupancyGrid(data, info)
    bridge.update(grid)

    # Cell at (50, 50) → world (0.0, 0.0)
    costs = bridge.get_cost(np.array([0.0]), np.array([0.0]))
    expected = 50 * 2.54  # = 127.0
    assert abs(costs[0] - expected) < 0.1, f"Expected ~{expected}, got {costs[0]}"

    # Cell at col=51, row=50 → world center = origin + (col+0.5)*res
    # Use 0.06 to land solidly in col=51: (0.06+2.5)/0.05 = 51.2
    costs = bridge.get_cost(np.array([0.06]), np.array([0.0]))
    expected = 99 * 2.54  # = 251.46
    assert abs(costs[0] - expected) < 0.1, f"Expected ~{expected}, got {costs[0]}"

    print("PASS: test_intermediate_values")


def test_batch_lookup():
    """Test (K, T) shaped batch lookup."""
    bridge = CostmapBridge()
    width, height = 200, 200
    data = [0] * (width * height)
    # Obstacle block: rows 90-110, cols 90-110
    for r in range(90, 111):
        for c in range(90, 111):
            data[r * width + c] = 100

    info = MockMapInfo(0.05, width, height, -5.0, -5.0)
    grid = MockOccupancyGrid(data, info)
    bridge.update(grid)

    K, T = 1000, 56
    # Random trajectories in the grid range
    rng = np.random.default_rng(42)
    wx = rng.uniform(-5.0, 5.0, size=(K, T)).astype(np.float64)
    wy = rng.uniform(-5.0, 5.0, size=(K, T)).astype(np.float64)

    costs = bridge.get_cost(wx, wy)
    assert costs.shape == (K, T), f"Shape mismatch: expected ({K},{T}), got {costs.shape}"
    assert costs.dtype == np.float32, f"Dtype should be float32, got {costs.dtype}"

    # Verify some costs are 254 (trajectories passing through obstacle) and some are 0
    assert np.any(costs == 254.0), "Some trajectories should hit obstacle"
    assert np.any(costs == 0.0), "Some trajectories should be in free space"

    print("PASS: test_batch_lookup")


def test_no_costmap():
    """get_cost before any update should return zeros."""
    bridge = CostmapBridge()
    wx = np.array([0.0, 1.0])
    wy = np.array([0.0, 1.0])
    costs = bridge.get_cost(wx, wy)
    assert np.all(costs == 0.0), f"No costmap should return zeros, got {costs}"
    print("PASS: test_no_costmap")


if __name__ == '__main__':
    test_is_valid()
    test_world_to_grid()
    test_free_space()
    test_occupied_space()
    test_out_of_bounds()
    test_unknown_cells()
    test_intermediate_values()
    test_batch_lookup()
    test_no_costmap()
    print("\n=== ALL TESTS PASSED ===")
