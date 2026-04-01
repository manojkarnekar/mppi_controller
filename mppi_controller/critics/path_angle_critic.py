"""PathAngleCritic — penalises heading deviation from path direction.

Penalises trajectories whose final heading deviates from the direction
toward a target point on the path. Small deviations within a dead zone
(max_angle_to_furthest) are ignored.

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class PathAngleCritic(BaseCritic):
    """Penalise trajectories misaligned with path direction.

    Config keys (in addition to BaseCritic common keys):
        offset_from_furthest (4): path indices ahead to compute target
        threshold_to_consider (0.5): min remaining path length (m) to activate
        max_angle_to_furthest (0.785): dead zone angle (rad, ~45 deg)
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('PathAngleCritic', config, logger)
        self.offset_from_furthest = config.get('offset_from_furthest', 4)
        self.threshold_to_consider = config.get('threshold_to_consider', 0.5)
        self.max_angle_to_furthest = config.get('max_angle_to_furthest', 0.785)

    def score(self, costs, trajectories, state, data):
        """Add heading-deviation costs.

        Args:
            costs: (K,) accumulated costs — modified in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict with 'path_handler' (PathHandler),
                  'robot_state' (x, y, yaw)
        """
        if not self.enabled:
            return

        path_handler = data.get('path_handler')
        if path_handler is None or not path_handler.is_path_set():
            return

        # Check remaining path length
        path_len = len(path_handler.cx)
        remaining = (path_len - path_handler.furthest_reached_idx) \
            * path_handler.ds
        if remaining < self.threshold_to_consider:
            return

        # Target point on path
        target_idx = min(
            path_handler.furthest_reached_idx + self.offset_from_furthest,
            path_len - 1)
        tx = path_handler.cx[target_idx]
        ty = path_handler.cy[target_idx]

        # Robot position from state
        robot_state = data.get('robot_state')
        if robot_state is None:
            return
        rx, ry, _ = robot_state

        # Direction from robot to target
        path_tangent_yaw = np.arctan2(ty - ry, tx - rx)

        # Final heading of each trajectory
        traj_yaw = trajectories['yaw'][:, -1]  # (K,)

        # Angle difference wrapped to [-pi, pi]
        angle_diff = traj_yaw - path_tangent_yaw
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi

        # Dead zone: no penalty within max_angle_to_furthest
        penalty = np.maximum(np.abs(angle_diff) - self.max_angle_to_furthest,
                             0.0)  # (K,)

        costs += self._apply_weight(penalty)
