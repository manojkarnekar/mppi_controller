"""CostmapBridge — converts ROS2 OccupancyGrid to numpy cost array.

Subscribes to /obstacle_submap (nav_msgs/OccupancyGrid) from the
ObstacleTracker and provides fast vectorised cost lookups for MPPI
trajectory scoring.

OccupancyGrid value mapping:
    0   → cost 0.0   (free space)
    100 → cost 254.0 (lethal/occupied)
    1-99 → proportional (fading inflation from tracker Fix 6)
    -1  → cost 0.0   (unknown, treated as free)

When inflation_radius > 0, an exponential-decay cost field is computed
around obstacles so that MPPI gets a smooth gradient for steering —
critical when the raw costmap is binary (0 or 100).
"""

import numpy as np
from scipy.ndimage import distance_transform_edt


class CostmapBridge:
    """Caches the latest OccupancyGrid as a numpy array with metadata
    and provides vectorised world-to-cost lookups for (K, T) trajectory arrays."""

    def __init__(self, inflation_radius: float = 0.0):
        """
        Args:
            inflation_radius: meters. If > 0, apply exponential-decay
                inflation around obstacles. 0 disables (raw costmap only).
        """
        self.data: np.ndarray | None = None
        self._inflated: np.ndarray | None = None
        self.resolution: float = 0.05
        self.origin_x: float = 0.0
        self.origin_y: float = 0.0
        self.width: int = 0
        self.height: int = 0
        self.inflation_radius = inflation_radius

    @property
    def is_valid(self) -> bool:
        """True if at least one costmap has been received."""
        return self.data is not None

    def update(self, msg) -> None:
        """Cache latest costmap as numpy array with metadata.

        Args:
            msg: nav_msgs/OccupancyGrid message
        """
        self.data = np.array(msg.data, dtype=np.int8).reshape(
            msg.info.height, msg.info.width)
        self.resolution = msg.info.resolution
        self.origin_x = msg.info.origin.position.x
        self.origin_y = msg.info.origin.position.y
        self.width = msg.info.width
        self.height = msg.info.height

        if self.inflation_radius > 0:
            self._compute_inflation()
        else:
            self._inflated = None

    def _compute_inflation(self):
        """Compute exponential-decay inflation field around obstacles.

        Creates a smooth gradient from 254 at obstacle cells to ~0 at
        inflation_radius distance. This gives MPPI a repulsion signal
        BEFORE trajectories actually hit the obstacle.
        """
        obstacle_mask = (self.data >= 100)  # OccupancyGrid 100 = occupied

        if not np.any(obstacle_mask):
            self._inflated = np.zeros(
                (self.height, self.width), dtype=np.float32)
            return

        # Distance in grid cells from nearest obstacle
        dist_cells = distance_transform_edt(~obstacle_mask)
        dist_m = dist_cells * self.resolution

        # Exponential decay: 254 at obstacle, decaying with radius
        inflated = 254.0 * np.exp(-dist_m / self.inflation_radius)

        # Keep lethal cells at full cost
        inflated[obstacle_mask] = 254.0

        # Floor tiny values to zero for efficiency
        inflated[inflated < 1.0] = 0.0

        self._inflated = inflated.astype(np.float32)

    def world_to_grid(self, wx: np.ndarray, wy: np.ndarray):
        """Convert world coordinates to grid indices. Vectorised for (K, T) arrays.

        Args:
            wx: world x coordinates, any shape
            wy: world y coordinates, same shape as wx

        Returns:
            (gx, gy): integer grid column and row indices, same shape as input
        """
        gx = ((wx - self.origin_x) / self.resolution).astype(np.intp)
        gy = ((wy - self.origin_y) / self.resolution).astype(np.intp)
        return gx, gy

    def get_cost(self, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """Lookup cost at world coordinates.

        Args:
            wx: world x coordinates, any shape (e.g. (K, T))
            wy: world y coordinates, same shape as wx

        Returns:
            costs: float32 array, same shape as input.
                   Out-of-bounds → 0 (free).
                   If inflation enabled: smooth 0-254 from inflated field.
                   If no inflation: OccupancyGrid 0→0, 100→254, -1→0.
        """
        if self.data is None:
            return np.zeros_like(wx, dtype=np.float32)

        gx, gy = self.world_to_grid(wx, wy)

        valid = (gx >= 0) & (gx < self.width) & (gy >= 0) & (gy < self.height)

        costs = np.zeros_like(wx, dtype=np.float32)

        if self._inflated is not None:
            # Use pre-computed inflated field (already float32 0-254)
            costs[valid] = self._inflated[gy[valid], gx[valid]]
        else:
            # Raw costmap mapping
            raw = self.data[gy[valid], gx[valid]]
            costs[valid] = np.where(
                raw == 100, 254.0,
                np.where(raw < 0, 0.0, raw.astype(np.float32) * 2.54))

        return costs
