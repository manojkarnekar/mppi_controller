"""ConstraintCritic — soft penalty for velocity bound violations.

Mostly redundant with hard clamp in motion model, but serves as gradient
signal near limits. Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class ConstraintCritic(BaseCritic):
    """Penalise trajectories that exceed velocity bounds.

    Config keys (in addition to BaseCritic common keys):
        vx_max (0.5): maximum forward velocity
        vx_min (-0.1): minimum (most negative) velocity
        wz_max (1.0): maximum angular velocity magnitude
    """

    def __init__(self, config: dict, logger=None):
        super().__init__('ConstraintCritic', config, logger)
        self.vx_max = config.get('vx_max', 0.5)
        self.vx_min = config.get('vx_min', -0.1)
        self.wz_max = config.get('wz_max', 1.0)

    def score(self, costs, trajectories, state, data):
        """Add velocity constraint violation costs.

        Args:
            costs: (K,) accumulated costs — modified in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict (unused by this critic)
        """
        if not self.enabled:
            return

        vx = state['vx']  # (K, T)
        wz = state['wz']  # (K, T)

        # Penalty for exceeding vx bounds
        penalty_vx = np.maximum(vx - self.vx_max, 0.0) + \
            np.maximum(self.vx_min - vx, 0.0)  # (K, T)

        # Penalty for exceeding wz bounds
        penalty_wz = np.maximum(np.abs(wz) - self.wz_max, 0.0)  # (K, T)

        raw = np.mean(penalty_vx + penalty_wz, axis=1)  # (K,)
        costs += self._apply_weight(raw)
