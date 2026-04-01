"""SmoothnessCritic — penalises angular velocity changes between timesteps.

Encourages the optimizer to prefer trajectories with consistent steering
rather than oscillatory left-right wobble.

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class SmoothnessCritic(BaseCritic):
    """Penalise angular velocity changes (delta_wz) between timesteps.

    Computes the mean absolute change in wz between consecutive timesteps
    for each of the K trajectories, weighted by cost_weight.

    Config keys (in addition to BaseCritic common keys):
        None beyond the standard enabled/cost_weight/cost_power.
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('SmoothnessCritic', config, logger)

    def score(self, costs, trajectories, state, data):
        if not self.enabled:
            return

        wz = state['wz']  # (K, T)

        # Delta angular velocity between consecutive timesteps
        delta_wz = np.diff(wz, axis=1)  # (K, T-1)

        # Mean absolute change per trajectory
        raw_costs = np.mean(np.abs(delta_wz), axis=1)  # (K,)

        costs += self._apply_weight(raw_costs)
