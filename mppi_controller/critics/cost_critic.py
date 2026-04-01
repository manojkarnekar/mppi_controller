"""CostCritic — penalises trajectories passing through or near obstacles.

Uses CostmapBridge for vectorised cost lookups against the /obstacle_submap.
With costmap inflation enabled, costs are proportional to obstacle proximity
providing a smooth repulsion gradient for MPPI.

Footprint-aware: checks multiple points across the robot width at each
trajectory step, not just the center. Critical for wide robots (>0.5m).

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class CostCritic(BaseCritic):
    """Penalise trajectories that pass through or near costmap obstacles.

    Config keys (in addition to BaseCritic common keys):
        critical_cost (300.0): replacement cost for near-collision cells
        collision_cost (1e6): cost assigned when any point hits lethal cell
        near_collision_cost (253): threshold above which cells get critical_cost
        trajectory_point_step (1): subsample every N'th trajectory point
        near_goal_distance (0.5): disable repulsion within this distance of goal
        robot_radius (0.475): half-width of robot in meters — used for
                              footprint checking. Set to actual robot_width/2.
        footprint_points (3): number of points sampled across robot width.
                              1 = center only (old behavior)
                              3 = left edge, center, right edge (recommended)
                              5 = finer sampling for very wide robots
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('CostCritic', config, logger)
        self.critical_cost = config.get('critical_cost', 300.0)
        self.collision_cost = config.get('collision_cost', 1e6)
        self.near_collision_cost = config.get('near_collision_cost', 253)
        self.trajectory_point_step = config.get('trajectory_point_step', 1)
        self.near_goal_distance = config.get('near_goal_distance', 0.5)

        # Footprint parameters
        self.robot_radius = config.get('robot_radius', 0.475)  # 95cm wide / 2
        self.footprint_points = config.get('footprint_points', 3)

        # Pre-compute lateral offsets across robot width
        # e.g. for radius=0.475, footprint_points=3: [-0.475, 0.0, 0.475]
        if self.footprint_points <= 1:
            self._lateral_offsets = np.array([0.0])
        else:
            self._lateral_offsets = np.linspace(
                -self.robot_radius, self.robot_radius, self.footprint_points)

    def score(self, costs, trajectories, state, data):
        """Add obstacle repulsion costs to the shared costs array.

        Checks multiple points across the robot footprint at each trajectory
        step — left edge, center, right edge — so wide robots don't clip
        obstacles that their center point misses.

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
        cx = trajectories['x'][:, ::step]   # (K, T')
        cy = trajectories['y'][:, ::step]   # (K, T')
        yaw = trajectories['yaw'][:, ::step] # (K, T') — needed for footprint rotation

        K, Tp = cx.shape

        # Accumulate worst-case cost across all footprint sample points
        # Shape: (K, T') — max cost seen at any footprint point per (traj, timestep)
        worst_cell_costs = np.zeros((K, Tp), dtype=np.float32)

        for lateral_offset in self._lateral_offsets:
            if lateral_offset == 0.0:
                # Center point — no offset needed
                fx = cx
                fy = cy
            else:
                # Rotate lateral offset by heading yaw to get world-frame offset
                # perpendicular to robot heading: left/right of travel direction
                # sin(yaw) for x-component, -cos(yaw) for y-component (perpendicular)
                fx = cx + lateral_offset * (-np.sin(yaw))  # (K, T')
                fy = cy + lateral_offset * np.cos(yaw)     # (K, T')

            cell_costs = costmap.get_cost(fx, fy)  # (K, T')
            np.maximum(worst_cell_costs, cell_costs, out=worst_cell_costs)

        # 1. Kill trajectories where ANY footprint point hits lethal cell (>=254)
        max_per_traj = np.max(worst_cell_costs, axis=1)  # (K,)
        has_collision = max_per_traj >= 254.0
        costs[has_collision] += self.collision_cost

        # 2. Repulsion gradient from inflation field — normalized to 0-1 range
        #    Uses worst-case cost across footprint so wide robot gets full repulsion
        n_sampled = worst_cell_costs.shape[1]
        raw = np.sum(worst_cell_costs, axis=1) / max(n_sampled, 1) / 254.0  # (K,)

        costs += self._apply_weight(raw)