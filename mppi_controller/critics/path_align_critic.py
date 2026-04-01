"""PathAlignCritic — penalises lateral deviation from the reference path.

Auto-disables when the path ahead is occupied by obstacles (>7% of path
points in costmap obstacles), letting CostCritic repulsion + PathFollowCritic
forward pull naturally guide the robot around.  Re-enables when the path
clears, pulling the robot back on-path.

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class PathAlignCritic(BaseCritic):
    """Penalise trajectories that deviate laterally from the reference path.

    Config keys (in addition to BaseCritic common keys):
        max_path_occupancy_ratio (0.07): disable when this fraction blocked
        threshold_to_consider (0.5): min remaining path length (m) to activate
        trajectory_point_step (4): subsample every N'th trajectory point
        offset_from_furthest (20): min reached path index before activation
        use_path_orientations (False): reserved for future yaw-based scoring
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('PathAlignCritic', config, logger)
        self.max_path_occupancy_ratio = config.get(
            'max_path_occupancy_ratio', 0.07)
        self.threshold_to_consider = config.get('threshold_to_consider', 0.5)
        self.trajectory_point_step = config.get('trajectory_point_step', 4)
        self.offset_from_furthest = config.get('offset_from_furthest', 20)
        self.use_path_orientations = config.get('use_path_orientations', False)
        # How many path points ahead to check for occupancy (auto-disable).
        # Default 40 at ds=0.1 = 4m lookahead for obstacle detection.
        self.lookahead_check_dist = config.get('lookahead_check_dist', 40)

    def score(self, costs, trajectories, state, data):
        """Add lateral-deviation costs to the shared costs array.

        Args:
            costs: (K,) accumulated costs — modified in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict with 'path_handler' (PathHandler),
                  optionally 'costmap' (CostmapBridge)
        """
        if not self.enabled:
            return

        path_handler = data.get('path_handler')
        if path_handler is None or not path_handler.is_path_set():
            return

        path_len = len(path_handler.cx)

        # Don't activate until robot has progressed enough
        if path_handler.furthest_reached_idx < self.offset_from_furthest:
            return

        # Check remaining path length — deactivate near goal
        remaining = (path_len - path_handler.furthest_reached_idx) \
            * path_handler.ds
        if remaining < self.threshold_to_consider:
            return

        # --- Auto-disable: check if LOCAL path ahead is occupied ---
        # Only check path points within the costmap bounds, not the entire
        # remaining path. Otherwise, out-of-bounds points (cost=0) dilute the
        # ratio and the critic never disables for distant obstacles.
        costmap = data.get('costmap')
        if costmap is not None and costmap.is_valid:
            # Check the next lookahead_check_dist path points from furthest
            # reached — roughly matching the MPPI prediction horizon range.
            lookahead_check_pts = min(
                self.lookahead_check_dist,
                path_len - path_handler.furthest_reached_idx)
            start_idx = path_handler.furthest_reached_idx
            end_idx = start_idx + lookahead_check_pts
            path_x = np.array(path_handler.cx[start_idx:end_idx])
            path_y = np.array(path_handler.cy[start_idx:end_idx])
            if len(path_x) > 0:
                path_costs = costmap.get_cost(path_x, path_y)
                # Only count points that are actually inside the costmap
                gx, gy = costmap.world_to_grid(path_x, path_y)
                in_bounds = ((gx >= 0) & (gx < costmap.width) &
                             (gy >= 0) & (gy < costmap.height))
                if np.sum(in_bounds) > 0:
                    bounded_costs = path_costs[in_bounds]
                    invalid_count = int(np.sum(bounded_costs > 0))
                    total = len(bounded_costs)
                    if total > 0 and invalid_count > 2:
                        if (invalid_count / total) > \
                                self.max_path_occupancy_ratio:
                            return  # Path occupied — let robot deviate

        # --- Score lateral deviation ---
        step = max(1, self.trajectory_point_step)
        tx = trajectories['x'][:, ::step]  # (K, T')
        ty = trajectories['y'][:, ::step]

        # Flatten for KDTree query, then reshape
        K, Tp = tx.shape
        points = np.column_stack([tx.ravel(), ty.ravel()])  # (K*T', 2)
        dists, _ = path_handler.kdtree.query(points)  # (K*T',)
        dists = dists.reshape(K, Tp)  # (K, T')

        avg_dist = np.mean(dists, axis=1)  # (K,)
        costs += self._apply_weight(avg_dist)
