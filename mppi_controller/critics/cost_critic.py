"""CostCritic — penalises trajectories passing through or near obstacles.

Uses CostmapBridge for vectorised cost lookups against the /obstacle_submap.
With costmap inflation enabled, costs are proportional to obstacle proximity
providing a smooth repulsion gradient for MPPI.

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class CostCritic(BaseCritic):
    """Penalise trajectories that pass through or near costmap obstacles.

    Config keys (in addition to BaseCritic common keys):
        critical_cost (300.0): replacement cost for near-collision cells
        collision_cost (1e6): cost assigned when any point hits lethal cell
        collision_margin_distance (0.1): safety margin in meters
        near_collision_cost (253): threshold above which cells get critical_cost
        trajectory_point_step (2): subsample every N'th trajectory point
        near_goal_distance (0.5): disable repulsion within this distance of goal
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('CostCritic', config, logger)
        self.critical_cost = config.get('critical_cost', 300.0)
        self.collision_cost = config.get('collision_cost', 1e6)
        self.near_collision_cost = config.get('near_collision_cost', 253)
        self.trajectory_point_step = config.get('trajectory_point_step', 2)
        self.near_goal_distance = config.get('near_goal_distance', 0.5)

    def score(self, costs, trajectories, state, data):
        """Add obstacle repulsion costs to the shared costs array.

        Args:
            costs: (K,) accumulated costs — modified in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict with 'costmap' (CostmapBridge), optionally 'goal_xy'
        """
        if not self.enabled:
            return

        costmap = data.get('costmap')
        if costmap is None or not costmap.is_valid:
            return

        # Subsample trajectory points: (K, T')
        step = max(1, self.trajectory_point_step)
        x = trajectories['x'][:, ::step]
        y = trajectories['y'][:, ::step]

        # Vectorised cost lookup → (K, T')
        cell_costs = costmap.get_cost(x, y)

        # 1. Kill trajectories with ANY lethal collision (cost >= 254 = obstacle)
        max_per_traj = np.max(cell_costs, axis=1)  # (K,)
        has_collision = max_per_traj >= 254.0
        costs[has_collision] += self.collision_cost

        # 2. For all trajectories, add repulsion cost from inflation gradient.
        #    Normalize by 254.0 (max costmap value) so raw is in 0-1 range,
        #    matching Nav2's CostCritic formula. Without this, raw costs of
        #    0-254 × weight overwhelm all other critics.
        n_sampled = cell_costs.shape[1]
        raw = np.sum(cell_costs, axis=1) / max(n_sampled, 1) / 254.0  # (K,)

        costs += self._apply_weight(raw)
