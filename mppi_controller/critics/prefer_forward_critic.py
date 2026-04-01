"""PreferForwardCritic — discourages backward motion.

Penalises trajectories with negative linear velocity.
Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class PreferForwardCritic(BaseCritic):
    """Penalise trajectories with backward (negative vx) motion.

    Config keys (in addition to BaseCritic common keys):
        threshold_to_consider (0.5): min remaining path length (m) to activate
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('PreferForwardCritic', config, logger)
        self.threshold_to_consider = config.get('threshold_to_consider', 0.5)

    def score(self, costs, trajectories, state, data):
        """Add backward-motion penalty costs.

        Args:
            costs: (K,) accumulated costs — modified in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict with optionally 'path_handler' (PathHandler)
        """
        if not self.enabled:
            return

        path_handler = data.get('path_handler')
        if path_handler is not None and path_handler.is_path_set():
            path_len = len(path_handler.cx)
            remaining = (path_len - path_handler.furthest_reached_idx) \
                * path_handler.ds
            if remaining < self.threshold_to_consider:
                return

        vx = state['vx']  # (K, T)
        backward_penalty = np.maximum(-vx, 0.0)  # (K, T)
        raw = np.mean(backward_penalty, axis=1)  # (K,)
        costs += self._apply_weight(raw)
