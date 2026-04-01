"""PathHandler — wraps cubic_spline_planner and manages reference path state.

Interpolates waypoints into a smooth spline, provides KDTree-based
nearest-point queries, tracks forward progress, and extracts local path windows.
"""

import numpy as np
from scipy.spatial import KDTree

# Import the existing cubic spline planner from flo_perception_control.
# In a sourced ROS2 workspace this resolves via dist-packages.
# Tests add a sys.path fallback for standalone execution.
from flo_perception_control import cubic_spline_planner


class PathHandler:
    """Reference-path manager for the MPPI optimizer."""

    def __init__(self, config: dict):
        self.ds = config.get('ds', 0.1)
        self.lookbehind_points = config.get('lookbehind_points', 5)
        self.lookahead_points = config.get('lookahead_points', 100)

        # State — populated by set_path()
        self.cx = None
        self.cy = None
        self.cyaw = None
        self.ck = None
        self.path_array = None  # (M, 2) numpy array
        self.kdtree = None
        self.furthest_reached_idx = 0

    def set_path(self, waypoints: np.ndarray):
        """Interpolate (N, 2) waypoints into a smooth cubic spline.

        Args:
            waypoints: (N, 2) array of [x, y] waypoints.
        """
        ax = waypoints[:, 0].tolist()
        ay = waypoints[:, 1].tolist()
        self.cx, self.cy, self.cyaw, self.ck, _ = \
            cubic_spline_planner.calc_spline_course(ax, ay, ds=self.ds)
        self.path_array = np.column_stack([self.cx, self.cy])
        self.kdtree = KDTree(self.path_array)
        self.furthest_reached_idx = 0

    def update_furthest_reached(self, robot_x: float, robot_y: float):
        """Advance the furthest-reached index (never goes backwards).

        Args:
            robot_x: Robot x position in the path frame.
            robot_y: Robot y position in the path frame.
        """
        _, idx = self.kdtree.query([robot_x, robot_y])
        if idx > self.furthest_reached_idx:
            self.furthest_reached_idx = idx

    def get_local_path(self, robot_x: float, robot_y: float):
        """Return the path window around the robot's current position.

        Args:
            robot_x: Robot x position.
            robot_y: Robot y position.

        Returns:
            Tuple of (cx, cy, cyaw) numpy arrays for the local window.
        """
        _, nearest_idx = self.kdtree.query([robot_x, robot_y])
        start = max(nearest_idx - self.lookbehind_points, 0)
        end = min(start + self.lookbehind_points + self.lookahead_points,
                  len(self.cx))
        return (np.array(self.cx[start:end]),
                np.array(self.cy[start:end]),
                np.array(self.cyaw[start:end]))

    def get_nearest_idx(self, robot_x: float, robot_y: float) -> int:
        """Return the index of the nearest path point to the robot."""
        _, idx = self.kdtree.query([robot_x, robot_y])
        return int(idx)

    def get_path_length(self) -> float:
        """Total path length in meters (approximate)."""
        return len(self.cx) * self.ds

    def get_goal(self):
        """Final path point (x, y)."""
        return self.cx[-1], self.cy[-1]

    def is_path_set(self) -> bool:
        """True if set_path() has been called successfully."""
        return self.cx is not None
