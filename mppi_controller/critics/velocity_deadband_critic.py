"""VelocityDeadbandCritic — penalises velocities in BLDC motor deadband.

Disabled by default (sim). Uses cost-based approach instead of
pure_pursuit's failed hard snap-up logic.

Pure numpy — no ROS2 dependencies.
"""

import numpy as np
from .base_critic import BaseCritic


class VelocityDeadbandCritic(BaseCritic):
    """Penalise velocities within the BLDC motor deadband.

    Config keys (in addition to BaseCritic common keys):
        deadband_velocities ([0.106, 0.0, 0.206]): [vx, vy, wz] deadbands
    """

    def __init__(self, config: dict, logger=None):
        # Default to disabled — only used on hardware with BLDC motors
        if 'enabled' not in config:
            config = dict(config)
            config['enabled'] = False
        super().__init__('VelocityDeadbandCritic', config, logger)
        db = config.get('deadband_velocities', [0.106, 0.0, 0.206])
        self.deadband_vx = db[0]
        self.deadband_wz = db[2]

    def score(self, costs, trajectories, state, data):
        """Add deadband violation costs.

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

        # Penalise |vx| < deadband (but not zero — stopped robot is OK)
        penalty_vx = np.maximum(self.deadband_vx - np.abs(vx), 0.0)  # (K, T)
        penalty_wz = np.maximum(self.deadband_wz - np.abs(wz), 0.0)  # (K, T)

        # Mask: only penalise when at least one velocity is nonzero
        mask = (vx != 0.0) | (wz != 0.0)  # (K, T)

        raw = np.mean((penalty_vx + penalty_wz) * mask, axis=1)  # (K,)
        costs += self._apply_weight(raw)
