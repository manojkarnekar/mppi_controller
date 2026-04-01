"""Base critic abstract class for MPPI cost evaluation.

Pure numpy — no ROS2 dependencies. Each critic adds its cost contribution
to the shared costs array in-place.
"""

from abc import ABC, abstractmethod


class BaseCritic(ABC):
    """Abstract base for all MPPI critics.

    Subclasses implement score() which adds cost to the shared (K,) array.

    Config keys (common to all critics):
        enabled (True): whether this critic is active
        cost_weight (1.0): multiplier applied to raw costs
        cost_power (1): exponent applied after weighting
    """

    def __init__(self, name: str, config: dict, logger=None):
        self.name = name
        self.logger = logger
        self.enabled = config.get('enabled', True)
        self.cost_weight = config.get('cost_weight', 1.0)
        self.cost_power = config.get('cost_power', 1)

    @abstractmethod
    def score(self, costs, trajectories, state, data):
        """Add this critic's cost to costs in-place.

        Args:
            costs: (K,) accumulated costs array — modify in place
            trajectories: dict with 'x', 'y', 'yaw' each (K, T)
            state: dict with 'vx', 'wz' each (K, T)
            data: dict with 'path', 'costmap', 'robot_state', etc.
        """
        pass

    def _apply_weight(self, raw_costs):
        """Apply weight and power to raw costs.

        Args:
            raw_costs: (K,) array of raw critic costs

        Returns:
            (K,) weighted (and optionally exponentiated) costs
        """
        if self.cost_power > 1:
            return (raw_costs * self.cost_weight) ** self.cost_power
        return raw_costs * self.cost_weight
