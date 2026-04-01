"""PathFollowCritic — rewards trajectories making forward progress along the path.

Measures Euclidean distance from each trajectory's endpoint to a target point
ahead on the reference path. Acts as the "carrot" pulling the robot forward.

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class PathFollowCritic(BaseCritic):
    """Penalise trajectories whose endpoints are far from the forward target.

    Config keys (in addition to BaseCritic common keys):
        offset_from_furthest (6): path indices ahead of furthest reached
        threshold_to_consider (1.4): min remaining path length (m) to activate
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('PathFollowCritic', config, logger)
        self.offset_from_furthest = config.get('offset_from_furthest', 6)
        self.threshold_to_consider = config.get('threshold_to_consider', 1.4)

    def score(self, costs, trajectories, state, data):
        """Add forward-progress costs to the shared costs array.

        Args:
            costs: (K,) accumulated costs — modified in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict with 'path_handler' (PathHandler)
        """
        if not self.enabled:
            return

        path_handler = data.get('path_handler')
        if path_handler is None or not path_handler.is_path_set():
            return

        # Check remaining path length — deactivate near goal
        path_len = len(path_handler.cx)
        remaining = (path_len - path_handler.furthest_reached_idx) * path_handler.ds
        if remaining < self.threshold_to_consider:
            return

        # Target point: furthest_reached + offset, clamped to path end
        target_idx = min(
            path_handler.furthest_reached_idx + self.offset_from_furthest,
            path_len - 1)

        # Skip collision points — find first free point past the obstacle.
        # This is the key Nav2 pattern: the "carrot" must be PAST the obstacle,
        # not ON it, so the robot is pulled around rather than into it.
        costmap = data.get('costmap')
        if costmap is not None and costmap.is_valid:
            for i in range(target_idx, path_len):
                cost_val = costmap.get_cost(
                    np.array([path_handler.cx[i]]),
                    np.array([path_handler.cy[i]])
                )
                if cost_val[0] < 254.0:  # Not lethal
                    target_idx = i
                    break
            else:
                target_idx = path_len - 1  # Fallback to path end

        tx = path_handler.cx[target_idx]
        ty = path_handler.cy[target_idx]

        # Endpoint of each trajectory: (K,)
        ex = trajectories['x'][:, -1]
        ey = trajectories['y'][:, -1]

        # Euclidean distance to target — vectorised over K
        dist = np.hypot(ex - tx, ey - ty)  # (K,)

        costs += self._apply_weight(dist)
