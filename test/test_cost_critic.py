#!/usr/bin/env python3
"""Unit tests for CostCritic.

Verifies:
  1. Collision detection — lethal cells → collision_cost
  2. Near-collision scoring — cells >= 253 get critical_cost boost
  3. Free space scoring — all free → zero cost added
  4. trajectory_point_step sampling — subsampling affects result
  5. No costmap graceful no-op — costs unchanged
  6. Weight and power application — _apply_weight scales correctly
  7. Disabled critic — no-op when enabled=False
"""

import numpy as np
import sys
import os

# Allow importing mppi_controller from the source tree without colcon install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mppi_controller.critics.cost_critic import CostCritic
from mppi_controller.costmap_bridge import CostmapBridge


# ── Mock helpers (same pattern as test_costmap_bridge.py) ──────────────


class MockMapInfo:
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
    def __init__(self, data, info):
        self.data = data
        self.info = info


def make_costmap(width, height, resolution, origin_x, origin_y, fill=0):
    """Create a CostmapBridge loaded with a mock grid."""
    data = [fill] * (width * height)
    info = MockMapInfo(resolution, width, height, origin_x, origin_y)
    msg = MockOccupancyGrid(data, info)
    bridge = CostmapBridge()
    bridge.update(msg)
    return bridge, data


def make_costmap_with_data(width, height, resolution, origin_x, origin_y, data):
    """Create a CostmapBridge with specific data array."""
    info = MockMapInfo(resolution, width, height, origin_x, origin_y)
    msg = MockOccupancyGrid(data, info)
    bridge = CostmapBridge()
    bridge.update(msg)
    return bridge


def make_trajectories(K, T, x_vals, y_vals):
    """Create trajectories dict. x_vals/y_vals are (K, T) arrays or broadcastable."""
    x = np.broadcast_to(np.asarray(x_vals, dtype=np.float64), (K, T)).copy()
    y = np.broadcast_to(np.asarray(y_vals, dtype=np.float64), (K, T)).copy()
    yaw = np.zeros((K, T), dtype=np.float64)
    return {'x': x, 'y': y, 'yaw': yaw}


# ── Tests ──────────────────────────────────────────────────────────────


def test_collision_detection():
    """Trajectories through lethal cells get high cost (proportional scoring)."""
    W, H, res = 100, 100, 0.05
    ox, oy = -2.5, -2.5

    data = [0] * (W * H)
    # Place lethal obstacle at center: rows 48-52, cols 48-52
    for r in range(48, 53):
        for c in range(48, 53):
            data[r * W + c] = 100  # → cost 254 (lethal)

    costmap = make_costmap_with_data(W, H, res, ox, oy, data)

    critic = CostCritic({'cost_weight': 1.0, 'trajectory_point_step': 1})
    K, T = 4, 10

    # Trajectory 0-1: through obstacle center (0.0, 0.0)
    # Trajectory 2-3: far from obstacle (2.0, 2.0)
    x = np.zeros((K, T))
    y = np.zeros((K, T))
    x[0, :] = np.linspace(-0.1, 0.1, T)  # passes through center
    y[0, :] = 0.0
    x[1, :] = 0.0
    y[1, :] = np.linspace(-0.1, 0.1, T)  # passes through center
    x[2, :] = 2.0  # free space
    y[2, :] = 2.0
    x[3, :] = -2.0  # free space
    y[3, :] = -2.0

    traj = {'x': x, 'y': y, 'yaw': np.zeros((K, T))}
    costs = np.zeros(K)
    critic.score(costs, traj, {}, {'costmap': costmap})

    # Proportional scoring: collision trajectories get high cost from
    # near_collision boost (critical_cost=300 for cells>=253, i.e. lethal 254)
    assert costs[0] > 100, f"Traj 0 should have high cost, got {costs[0]}"
    assert costs[1] > 100, f"Traj 1 should have high cost, got {costs[1]}"
    assert costs[2] == 0.0, f"Traj 2 should be free, got {costs[2]}"
    assert costs[3] == 0.0, f"Traj 3 should be free, got {costs[3]}"
    # Collision trajectories should cost much more than free ones
    assert costs[0] > 10 * max(costs[2], costs[3] + 1)

    print("PASS: test_collision_detection")


def test_near_collision_scoring():
    """Cells with cost >= near_collision_cost get critical_cost boost."""
    W, H, res = 100, 100, 0.05
    ox, oy = -2.5, -2.5

    data = [0] * (W * H)
    # Place near-collision cells at col=50 (world x=0.0): value 100 → cost 254
    # Actually we need value that maps to >= 253 but < 254
    # cost = value * 2.54, so value=100 → 254 (lethal, not near-collision)
    # For near-collision (253): need value where val*2.54 >= 253 → val >= 99.6 → val=100 is lethal
    # value=99 → 99*2.54 = 251.46 (below 253, normal)
    # So near_collision_cost=253 means only value=100 hits it — but 100 maps to 254 (lethal).
    # Use a lower near_collision_cost threshold to test the boost.
    # With near_collision_cost=200: value=79 → 79*2.54=200.66 (above 200) → gets boost
    # value=78 → 78*2.54=198.12 (below 200) → proportional
    near_collision_cost = 200.0
    critical_cost = 500.0

    # Row 50, col 50: value=79 → cost 200.66 (above threshold)
    data[50 * W + 50] = 79
    # Row 50, col 60: value=78 → cost 198.12 (below threshold)
    data[50 * W + 60] = 78

    costmap = make_costmap_with_data(W, H, res, ox, oy, data)

    critic = CostCritic({
        'cost_weight': 1.0,
        'trajectory_point_step': 1,
        'near_collision_cost': near_collision_cost,
        'critical_cost': critical_cost,
    })

    # Trajectory through col=50, row=50 (world x=0.0, y=0.0) — single point
    K, T = 2, 1
    x = np.array([[0.0], [0.5]])  # col 50 and col 60
    y = np.array([[0.0], [0.0]])  # row 50

    traj = {'x': x, 'y': y, 'yaw': np.zeros((K, T))}
    costs = np.zeros(K)
    critic.score(costs, traj, {}, {'costmap': costmap})

    # Traj 0: cost=200.66 >= 200 → boosted to critical_cost=500, avg=500/1=500
    assert costs[0] == 500.0, f"Near-collision should get critical_cost, got {costs[0]}"

    # Traj 1: col=60, row=50, cost=198.12 < 200 → proportional, avg=198.12/1=198.12
    assert abs(costs[1] - 198.12) < 0.5, f"Below threshold should be proportional, got {costs[1]}"

    print("PASS: test_near_collision_scoring")


def test_free_space():
    """All trajectory points in free space → zero cost."""
    costmap, _ = make_costmap(100, 100, 0.05, -2.5, -2.5, fill=0)
    critic = CostCritic({'cost_weight': 1.0, 'trajectory_point_step': 1})

    K, T = 10, 20
    traj = make_trajectories(K, T, 1.0, 1.0)
    costs = np.zeros(K)
    critic.score(costs, traj, {}, {'costmap': costmap})

    assert np.all(costs == 0.0), f"Free space should have 0 cost, got {costs}"
    print("PASS: test_free_space")


def test_trajectory_point_step():
    """Subsampling via trajectory_point_step changes which points are evaluated."""
    W, H, res = 100, 100, 0.05
    ox, oy = -2.5, -2.5

    data = [0] * (W * H)
    # Place obstacle at row=50, col=50 (world x=0.0, y=0.0)
    data[50 * W + 50] = 100

    costmap = make_costmap_with_data(W, H, res, ox, oy, data)

    K, T = 1, 4
    # Trajectory points: indices 0,1,2,3
    # Index 1 at world (0.0, 0.0) → col=50, row=50 → hits obstacle
    # Other points in free space
    x = np.array([[-1.0, 0.0, 1.0, 2.0]])
    y = np.array([[-1.0, 0.0, 1.0, 2.0]])

    traj = {'x': x, 'y': y, 'yaw': np.zeros((K, T))}

    # step=1: samples all points → hits obstacle at index 1 → high cost
    critic1 = CostCritic({'cost_weight': 1.0, 'trajectory_point_step': 1})
    costs1 = np.zeros(K)
    critic1.score(costs1, traj, {}, {'costmap': costmap})
    assert costs1[0] > 0, f"step=1 should detect collision, got {costs1[0]}"

    # step=2: samples indices [0, 2] → skips index 1 → misses obstacle
    critic2 = CostCritic({'cost_weight': 1.0, 'trajectory_point_step': 2})
    costs2 = np.zeros(K)
    critic2.score(costs2, traj, {}, {'costmap': costmap})
    assert costs2[0] == 0.0, f"step=2 should miss obstacle at index 1, got {costs2[0]}"

    print("PASS: test_trajectory_point_step")


def test_no_costmap_graceful():
    """No costmap or invalid costmap → costs unchanged."""
    critic = CostCritic({'cost_weight': 1.0})
    K, T = 5, 10
    traj = make_trajectories(K, T, 0.0, 0.0)

    # No costmap in data
    costs = np.ones(K) * 42.0
    critic.score(costs, traj, {}, {})
    assert np.all(costs == 42.0), f"No costmap should leave costs unchanged, got {costs}"

    # costmap=None
    costs = np.ones(K) * 42.0
    critic.score(costs, traj, {}, {'costmap': None})
    assert np.all(costs == 42.0), f"None costmap should leave costs unchanged, got {costs}"

    # Invalid costmap (no update called)
    bridge = CostmapBridge()
    costs = np.ones(K) * 42.0
    critic.score(costs, traj, {}, {'costmap': bridge})
    assert np.all(costs == 42.0), f"Invalid costmap should leave costs unchanged, got {costs}"

    print("PASS: test_no_costmap_graceful")


def test_weight_and_power():
    """Verify _apply_weight correctly scales raw costs."""
    W, H, res = 100, 100, 0.05
    ox, oy = -2.5, -2.5

    data = [0] * (W * H)
    # Place mild cost at row=50, col=50: value=50 → cost=127.0
    data[50 * W + 50] = 50
    costmap = make_costmap_with_data(W, H, res, ox, oy, data)

    K, T = 1, 1
    x = np.array([[0.0]])  # col 50
    y = np.array([[0.0]])  # row 50
    traj = {'x': x, 'y': y, 'yaw': np.zeros((K, T))}

    # Test weight only (power=1)
    critic = CostCritic({'cost_weight': 2.0, 'cost_power': 1, 'trajectory_point_step': 1})
    costs = np.zeros(K)
    critic.score(costs, traj, {}, {'costmap': costmap})
    expected = 127.0 * 2.0  # raw=127/1, weight=2
    assert abs(costs[0] - expected) < 0.5, f"Weight=2: expected ~{expected}, got {costs[0]}"

    # Test weight + power
    critic2 = CostCritic({'cost_weight': 2.0, 'cost_power': 2, 'trajectory_point_step': 1})
    costs2 = np.zeros(K)
    critic2.score(costs2, traj, {}, {'costmap': costmap})
    expected2 = (127.0 * 2.0) ** 2
    assert abs(costs2[0] - expected2) < 1.0, f"Power=2: expected ~{expected2}, got {costs2[0]}"

    print("PASS: test_weight_and_power")


def test_disabled_critic():
    """Disabled critic should not modify costs."""
    costmap, _ = make_costmap(100, 100, 0.05, -2.5, -2.5, fill=100)
    critic = CostCritic({'enabled': False, 'cost_weight': 1.0})

    K, T = 3, 10
    traj = make_trajectories(K, T, 0.0, 0.0)
    costs = np.ones(K) * 7.0
    critic.score(costs, traj, {}, {'costmap': costmap})

    assert np.all(costs == 7.0), f"Disabled critic should not change costs, got {costs}"
    print("PASS: test_disabled_critic")


if __name__ == '__main__':
    test_collision_detection()
    test_near_collision_scoring()
    test_free_space()
    test_trajectory_point_step()
    test_no_costmap_graceful()
    test_weight_and_power()
    test_disabled_critic()
    print("\n=== ALL TESTS PASSED ===")
